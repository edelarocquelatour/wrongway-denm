// M1 demo: run the detector over a video and write an annotated copy.
//   ./build/detect_demo <video> <model.onnx> [--whole]
// Produces annotated.mp4 (green boxes, red ground points) and prints totals.
// --whole: feed the whole frame in one pass instead of two overlapping halves (to compare).
#include "detector.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <cstdio>
#include <string_view>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <video> <model.onnx> [--whole]\n", argv[0]);
        return 1;
    }

    cv::VideoCapture cap(argv[1]);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "error: cannot open %s\n", argv[1]);
        return 1;
    }
    const bool     whole = argc > 3 && std::string_view(argv[3]) == "--whole";  // one pass on the whole frame
    DetectorYOLOv5 det(argv[2], 0.35f, 0.45f, 640, /*split=*/!whole);

    const int       w   = int(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int       h   = int(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double    fps = cap.get(cv::CAP_PROP_FPS);
    cv::VideoWriter out("annotated.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, {w, h});

    cv::Mat       frame;
    std::uint64_t id    = 0;
    long          total = 0;
    while (cap.read(frame)) {
        const Detections d = det.detect(frame, id++);
        total += long(d.items.size());
        for (const auto& it : d.items) {
            cv::rectangle(frame, it.box, {0, 255, 0}, 2);
            const Vec2 g = it.ground();
            cv::circle(frame, {int(g.x), int(g.y)}, 4, {0, 0, 255}, -1);
        }
        out.write(frame);
    }
    std::printf("processed %llu frames, %ld total vehicle detections\n", (unsigned long long)id, total);
    return 0;
}
