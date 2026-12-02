// M2/M3 demo: detect vehicles, track them with ByteTrack, overlay id + velocity, and optionally flag wrong-way ones.
//   track_demo <source> <model.onnx> [--show] [--whole] [--wrongway fx,fy | --wrongway fx,fy,gx,gy,x1,y1,x2,y2]
// source: a video file, a stream URL (rtsp://, http://...m3u8, MJPEG), or a camera index.
// Writes tracked.mp4 by default; --show displays the live feed instead (q / Esc quits).
// --whole feeds the detector the whole frame in one pass instead of two overlapping halves (to compare).
// --wrongway runs the wrong-way analyzer: one legal flow direction fx,fy for the whole image, or two zones split by
//   the line (x1,y1)->(x2,y2): flow f on its left as seen on screen, flow g on its right (e.g. two carriageways).
#include "bytetrack.hpp"
#include "detector.hpp"
#include "frame_grabber.hpp"
#include "wrongway.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static Box to_box(const cv::Rect& r) {
    return {float(r.x), float(r.y), float(r.width), float(r.height)};
}
static cv::Rect to_rect(const Box& b) {
    return {int(b.x), int(b.y), int(b.w), int(b.h)};
}

#ifdef _WIN32
#define WW_POPEN _popen
#define WW_PCLOSE _pclose
#define WW_DEVNULL "nul"
#else
#define WW_POPEN popen
#define WW_PCLOSE pclose
#define WW_DEVNULL "/dev/null"
#endif

// Runs a shell command and returns its first stdout line, trimmed; empty on failure.
static std::string first_line_of(const std::string& cmd) {
    const std::unique_ptr<FILE, int (*)(FILE*)> pipe(WW_POPEN(cmd.c_str(), "r"), WW_PCLOSE);
    char                                        buf[4096];
    if (!pipe || !std::fgets(buf, sizeof buf, pipe.get()))
        return {};
    std::string line = buf;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
        line.pop_back();
    return line;
}

// A YouTube page is not a stream: ask yt-dlp for the HLS manifest behind it (first
// line = best video). Needs yt-dlp on PATH; the URL it returns expires after ~6 h.
static std::string resolve_youtube(const std::string& url) {
    // `url` goes through a shell: refuse anything outside a plain URL charset.
    const bool safe = url.rfind("http", 0) == 0 && std::all_of(url.begin(), url.end(), [](unsigned char c) {
                          return std::isalnum(c) || std::string_view(":/?=&._-%").find(c) != std::string_view::npos;
                      });
    if (!safe)
        throw std::runtime_error("resolve_youtube: URL contains characters not allowed in a shell command");
    // Native first; on Windows fall back to a yt-dlp living inside WSL.
    for (const char* tool : {"yt-dlp", "wsl yt-dlp"}) {
        const std::string line = first_line_of(std::string(tool) + " -g \"" + url + "\" 2>" WW_DEVNULL);
        if (line.rfind("https://", 0) == 0)
            return line;
    }
    std::fprintf(stderr, "error: could not resolve %s (yt-dlp not found natively or in WSL)\n", url.c_str());
    return {};
}

// Holds a loop to a fixed cadence without drift. Processing time is absorbed:
// wait() sleeps only for what is left of the period. If we fall behind, we skip
// ahead instead of rushing to catch up.
struct Pacer {
    using clock = std::chrono::steady_clock;
    clock::duration   period;
    clock::time_point next = clock::now();

    explicit Pacer(double fps)
        : period(std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(1.0 / fps))) {}

    // speed 1.0 = nominal fps; 1.1 plays 10% faster, 0.9 slower.
    void wait(double speed = 1.0) {
        next += std::chrono::duration_cast<clock::duration>(period / speed);
        if (const auto now = clock::now(); next < now)
            next = now;
        std::this_thread::sleep_until(next);
    }
};

// cv::VideoCapture already abstracts file / URL / camera behind one read(); the
// two things it does not do are parse "0" as camera 0 and unwrap a YouTube page.
static cv::VideoCapture open_source(const std::string& source) {
    if (std::ranges::all_of(source, [](unsigned char c) { return std::isdigit(c) != 0; }))
        return cv::VideoCapture(std::stoi(source));
    // FFmpeg's HLS demuxer starts 3 segments behind the live edge by default (10-20 s
    // of catch-up burst). OpenCV only exposes FFmpeg options through this env var.
    // ponytail: _putenv is process-global; fine for a CLI that opens one source.
#ifdef _WIN32
    _putenv("OPENCV_FFMPEG_CAPTURE_OPTIONS=live_start_index;-1");
#else
    setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "live_start_index;-1", 0);
#endif
    if (source.find("youtube.com/") != std::string::npos || source.find("youtu.be/") != std::string::npos)
        return cv::VideoCapture(resolve_youtube(source));
    return cv::VideoCapture(source);
}

// Comma-separated numbers following `flag`, e.g. "--wrongway 0.6,-0.8" -> {0.6, -0.8}; empty if the flag is absent.
static std::vector<double> numbers_after(int argc, char** argv, std::string_view flag) {
    std::vector<double> out;
    for (int i = 3; i + 1 < argc; ++i) {
        if (flag != argv[i])
            continue;
        const std::string s = argv[i + 1];
        for (std::size_t pos = 0;;) {
            const std::size_t comma = s.find(',', pos);
            out.push_back(std::stod(s.substr(pos, comma - pos)));
            if (comma == std::string::npos)
                break;
            pos = comma + 1;
        }
    }
    return out;
}

// One WrongWayDetector per zone. Two zones are split by a line; a track belongs to the zone its box centre is in.
// ponytail: two half-planes cover a two-carriageway road; per-lane polygons or a learned flow field when that is not
// enough (docs/TECHNICAL.md 8.6).
struct WrongWayZones {
    std::vector<WrongWayDetector> det;  // 1 zone, or 2 split by the line a -> b
    Vec2                          a, b;

    static WrongWayZones from_args(const std::vector<double>& v) {
        WrongWayZones  z;
        WrongWayConfig cfg;
        cfg.expected_flow = {v[0], v[1]};
        z.det.emplace_back(cfg);
        if (v.size() == 8) {
            cfg.expected_flow = {v[2], v[3]};
            z.det.emplace_back(cfg);
            z.a = {v[4], v[5]};
            z.b = {v[6], v[7]};
        }
        return z;
    }
    // 0 = left of a -> b on screen (negative cross product with y pointing down), 1 = right.
    [[nodiscard]] std::size_t zone_of(Vec2 p) const {
        if (det.size() == 1)
            return 0;
        const double cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        return cross < 0 ? 0 : 1;
    }
    // Runs every zone's detector on its own tracks; returns the ids newly flagged this frame.
    std::vector<WrongWayEvent> analyze(const std::vector<STrack>& tracks) {
        std::vector<WrongWayEvent> events;
        for (std::size_t z = 0; z < det.size(); ++z) {
            auto in_zone = tracks | std::views::filter([&](const STrack& t) { return zone_of(t.box().center()) == z; });
            for (const WrongWayEvent& e : det[z].analyze(in_zone))
                events.push_back(e);
        }
        return events;
    }
};

// Confirmed tracks only: green box, blue velocity arrow, yellow id; a flagged wrong-way track is red and labelled.
static void draw_tracks(cv::Mat& frame, const std::vector<STrack>& tracks,
                        const std::unordered_set<std::uint32_t>& wrong_way) {
    for (const auto& t : tracks) {
        if (t.state != TrackState::Tracked)
            continue;
        const Box        b     = t.box();
        const cv::Rect   box   = to_rect(b);
        const Vec2       c     = b.center();
        const Vec2       v     = t.velocity();
        const bool       wrong = wrong_way.contains(t.id);
        const cv::Scalar color = wrong ? cv::Scalar{0, 0, 255} : cv::Scalar{0, 255, 0};
        cv::rectangle(frame, box, color, wrong ? 3 : 2);
        cv::arrowedLine(frame, {int(c.x), int(c.y)}, {int(c.x + v.x * 5), int(c.y + v.y * 5)}, {255, 0, 0}, 2);
        const std::string label = wrong ? std::to_string(t.id) + " WRONG WAY" : std::to_string(t.id);
        cv::putText(frame, label, {box.x, box.y - 6}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    wrong ? color : cv::Scalar{0, 255, 255}, 2);
    }
}

// Red banner while a flagged vehicle is still being tracked.
static void draw_alert(cv::Mat& frame, const std::vector<STrack>& tracks,
                       const std::unordered_set<std::uint32_t>& wrong_way) {
    for (const auto& t : tracks)
        if (t.state == TrackState::Tracked && wrong_way.contains(t.id)) {
            cv::rectangle(frame, {0, 0, frame.cols, 34}, {0, 0, 200}, cv::FILLED);
            cv::putText(frame, "WRONG-WAY VEHICLE: track " + std::to_string(t.id), {10, 24}, cv::FONT_HERSHEY_SIMPLEX,
                        0.75, {255, 255, 255}, 2);
            return;
        }
}

static void draw_buffer_level(cv::Mat& frame, const FrameGrabber& src) {
    const std::string text = "buffer: " + std::to_string(src.queued()) + "/" + std::to_string(src.capacity());
    cv::putText(frame, text, {10, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 255}, 2);
}

// Display pace relative to nominal fps. A file plays at 1.0. For a live feed the
// nominal fps is only approximate (this stream says 30, delivers ~28), so steer by
// buffer level instead: at target -> nominal, emptying -> slower, filling -> faster,
// within +-30% so the eye does not notice. The buffer then settles wherever the
// true rate puts it, keeping a cushion against the next segment burst.
static double playback_speed(const FrameGrabber& src) {
    if (!src.live())
        return 1.0;
    return std::clamp(double(src.queued()) / double(src.prefill()), 0.7, 1.3);
}

// Periodic health line on stderr: processing rate vs source rate, buffer level.
struct StatsReporter {
    using clock              = std::chrono::steady_clock;
    clock::time_point t0     = clock::now();
    std::uint64_t     frames = 0;

    void tick(std::uint64_t frame_id, const FrameGrabber& src) {
        const auto now = clock::now();
        if (now - t0 < std::chrono::seconds(5))
            return;
        const double secs = std::chrono::duration<double>(now - t0).count();
        std::fprintf(stderr, "[stats] %.1f fps processed (source %.0f)  buffer %zu/%zu\n",
                     double(frame_id - frames) / secs, src.fps(), src.queued(), src.capacity());
        t0     = now;
        frames = frame_id;
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <video|url|camera-index> <model.onnx> [--show] [--whole]"
                     " [--wrongway fx,fy | --wrongway fx,fy,gx,gy,x1,y1,x2,y2]\n",
                     argv[0]);
        return 1;
    }
    const auto has_flag = [&](std::string_view flag) {
        return std::any_of(argv + 3, argv + argc, [&](const char* arg) { return flag == arg; });
    };
    const bool show = has_flag("--show");

    const std::vector<double> ww_args = numbers_after(argc, argv, "--wrongway");
    if (!ww_args.empty() && ww_args.size() != 2 && ww_args.size() != 8) {
        std::fprintf(stderr, "error: --wrongway takes 2 numbers (fx,fy) or 8 (fx,fy,gx,gy,x1,y1,x2,y2)\n");
        return 1;
    }
    std::optional<WrongWayZones> wrong_way_zones;  // empty: analyzer off
    if (!ww_args.empty())
        wrong_way_zones = WrongWayZones::from_args(ww_args);
    std::unordered_set<std::uint32_t> wrong_way;  // ids flagged so far

    const cv::VideoCapture cap = open_source(argv[1]);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "error: cannot open %s\n", argv[1]);
        return 1;
    }
    FrameGrabber src(cap);  // live sources: jitter-buffered, drops counted
    if (src.live())
        std::fprintf(stderr, "[source] live stream @ %.0f fps, buffering %zu frames before start (max %zu)\n",
                     src.fps(), src.prefill(), src.capacity());
    else
        std::fprintf(stderr, "[source] file @ %.0f fps\n", src.fps());

    // Emit low-confidence detections too (down to 0.1): ByteTrack's second stage
    // relies on them. The tracker's high/low thresholds do the actual splitting.
    // --whole: one pass on the whole frame instead of two overlapping halves (to compare).
    DetectorYOLOv5 det(argv[2], /*conf=*/0.1f, 0.45f, 640, /*split=*/!has_flag("--whole"));
    ByteTracker    tracker;  // defaults are reasonable for pixel-space highway video

    constexpr const char* kWindow = "wrongway-denm";
    if (show)
        cv::namedWindow(kWindow, cv::WINDOW_FULLSCREEN);  // the one and only window; imshow reuses it by name

    // Display runs at the source's rhythm, not the detector's: a file is replayed at
    // its own fps; a live feed is drained from the jitter buffer at its fps.
    const double fps = src.fps();
    Pacer        pacer(fps);

    cv::VideoWriter        out;  // opened lazily on the first frame: live sources report size/fps late or as 0
    cv::Mat                frame;
    std::uint64_t          id = 0;
    std::vector<Detection> dets;
    StatsReporter          stats;
    const char*            why = "end of stream";  // why the loop ended, for the summary line
    std::unordered_map<std::uint32_t, int> life;   // frames each track spent confirmed, for the summary line

    while (src.read(frame)) {
        stats.tick(id, src);

        const Detections detected = det.detect(frame, id++);
        dets.clear();
        for (const auto& it : detected.items)
            dets.push_back({to_box(it.box), it.score});
        tracker.update(dets);
        if (wrong_way_zones)
            for (const WrongWayEvent& e : wrong_way_zones->analyze(tracker.tracks)) {
                wrong_way.insert(e.track_id);
                std::fprintf(stderr,
                             "[wrong-way] frame %llu: track %u at (%.0f, %.0f) px, velocity (%.1f, %.1f) px/frame\n",
                             (unsigned long long)(id - 1), e.track_id, e.pos.x, e.pos.y, e.vel.x, e.vel.y);
            }
        for (const auto& t : tracker.tracks)
            if (t.state == TrackState::Tracked)
                ++life[t.id];
        draw_tracks(frame, tracker.tracks, wrong_way);
        draw_alert(frame, tracker.tracks, wrong_way);

        if (!show) {
            if (!out.isOpened())
                out.open("tracked.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, frame.size());
            out.write(frame);
            continue;
        }

        if (src.live())
            draw_buffer_level(frame, src);
        // A window closed with [x] is gone for good; without this check the next
        // imshow would silently open a second one.
        if (cv::getWindowProperty(kWindow, cv::WND_PROP_VISIBLE) < 1) {
            why = "window closed";
            break;
        }
        pacer.wait(playback_speed(src));
        cv::imshow(kWindow, frame);
        const int key = cv::waitKey(1);
        if (key == 'q' || key == 27) {
            why = "key";
            break;
        }
    }
    if (show)
        cv::destroyAllWindows();
    // Summary for comparing detector settings on one source: the same road holds the same vehicles, so a better
    // detector should give about as many tracks, each living longer; many more or shorter tracks mean broken ones.
    std::vector<int> lives;
    long long        boxes = 0;
    for (const auto& kv : life) {
        lives.push_back(kv.second);
        boxes += kv.second;
    }
    std::ranges::sort(lives);
    std::printf(
        "tracked %llu frames (%s): %zu confirmed tracks, median life %d frames, %lld under 10 frames, "
        "%.1f tracked vehicles per frame, %zu tracks in memory\n",
        (unsigned long long)id, why, lives.size(), lives.empty() ? 0 : lives[lives.size() / 2],
        (long long)std::ranges::count_if(lives, [](int n) { return n < 10; }), id ? double(boxes) / double(id) : 0.0,
        tracker.tracks.size());
    if (wrong_way_zones)
        std::printf("wrong-way: %zu vehicle(s) flagged\n", wrong_way.size());
    return 0;
}
