#pragma once
#include "bounded_queue.hpp"
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <cstddef>
#include <thread>
#include <utility>

// Frame source that keeps a live stream smooth and bounded.
//
// HLS/RTSP deliver in bursts (a whole segment decodes at once). A background
// thread reads into a jitter buffer sized in seconds of video; read() waits
// until `prefill_s` seconds are banked before handing out the first frame, then
// the consumer drains it at the source fps (see Pacer in track_demo). When the
// buffer is full the reader waits, so the surplus stays compressed inside
// FFmpeg instead of being decoded and dropped. A file is read synchronously:
// there is nothing to keep up with.
class FrameGrabber {
public:
    explicit FrameGrabber(cv::VideoCapture cap, double buffer_s = 3.0, double prefill_s = 2.0)
        : cap_(std::move(cap)),
          live_(is_live(cap_)),
          fps_(cap_.get(cv::CAP_PROP_FPS) > 0 ? cap_.get(cv::CAP_PROP_FPS) : 30.0),
          queue_(std::size_t(buffer_s * fps_) + 1, std::size_t(prefill_s * fps_)) {
        // ponytail: 3 s of 720p30 is ~250 MB of raw frames. Fine on a desktop; on a
        // Jetson shrink buffer_s or keep frames encoded.
        if (live_)
            reader_ = std::jthread([this](std::stop_token st) {
                cv::Mat f;
                while (!st.stop_requested() && cap_.read(f) && queue_.push(f.clone()))  // clone: read() reuses f
                    ;
                queue_.close();
            });
    }
    // close() first so a reader blocked in push() wakes up; then reader_ joins.
    // ponytail: a reader stalled in cap_.read() on a dead network holds the join
    // until FFmpeg's own timeout fires. Fine for a demo; a daemon would release cap_ first.
    ~FrameGrabber() { queue_.close(); }

    // Next frame to process; false at end of stream. For a live source this blocks
    // through the initial prefill.
    bool read(cv::Mat& out) {
        if (!live_)
            return cap_.read(out);
        std::optional<cv::Mat> f = queue_.pop();
        if (!f)
            return false;
        out = std::move(*f);
        return true;
    }

    [[nodiscard]] bool        live() const noexcept { return live_; }
    [[nodiscard]] double      fps() const noexcept { return fps_; }
    [[nodiscard]] std::size_t queued() const { return queue_.size(); }
    [[nodiscard]] std::size_t prefill() const noexcept { return queue_.prefill(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return queue_.capacity(); }

private:
    // Files know their length; streams and cameras report 0 (or nonsense negatives).
    static bool is_live(cv::VideoCapture& cap) { return cap.get(cv::CAP_PROP_FRAME_COUNT) <= 0; }

    cv::VideoCapture      cap_;
    bool                  live_;
    double                fps_;
    BoundedQueue<cv::Mat> queue_;
    std::jthread          reader_;  // declared last: joined first on destruction, while queue_/cap_ still exist
};
