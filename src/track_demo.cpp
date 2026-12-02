// M2 demo: detect vehicles, track them with ByteTrack, overlay id + velocity.
//   track_demo <source> <model.onnx> [--show] [--whole]
// source: a video file, a stream URL (rtsp://, http://...m3u8, MJPEG), or a camera index.
// Writes tracked.mp4 by default; --show displays the live feed instead (q / Esc quits).
// --whole feeds the detector the whole frame in one pass instead of two overlapping halves (to compare).
#include "bytetrack.hpp"
#include "detector.hpp"
#include "frame_grabber.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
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

// Confirmed tracks only: green box, blue velocity arrow, yellow id.
static void draw_tracks(cv::Mat& frame, const std::vector<STrack>& tracks) {
    for (const auto& t : tracks) {
        if (t.state != TrackState::Tracked)
            continue;
        const Box      b   = t.box();
        const cv::Rect box = to_rect(b);
        const Vec2     c   = b.center();
        const Vec2     v   = t.velocity();
        cv::rectangle(frame, box, {0, 255, 0}, 2);
        cv::arrowedLine(frame, {int(c.x), int(c.y)}, {int(c.x + v.x * 5), int(c.y + v.y * 5)}, {255, 0, 0}, 2);
        cv::putText(frame, std::to_string(t.id), {box.x, box.y - 6}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 255}, 2);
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
        std::fprintf(stderr, "usage: %s <video|url|camera-index> <model.onnx> [--show] [--whole]\n", argv[0]);
        return 1;
    }
    const auto has_flag = [&](std::string_view flag) {
        return std::any_of(argv + 3, argv + argc, [&](const char* arg) { return flag == arg; });
    };
    const bool show = has_flag("--show");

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
        for (const auto& t : tracker.tracks)
            if (t.state == TrackState::Tracked)
                ++life[t.id];
        draw_tracks(frame, tracker.tracks);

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
    std::printf("tracked %llu frames (%s): %zu confirmed tracks, median life %d frames, %lld under 10 frames, "
                "%.1f tracked vehicles per frame, %zu tracks in memory\n",
                (unsigned long long)id, why, lives.size(), lives.empty() ? 0 : lives[lives.size() / 2],
                (long long)std::ranges::count_if(lives, [](int n) { return n < 10; }),
                id ? double(boxes) / double(id) : 0.0, tracker.tracks.size());
    return 0;
}
