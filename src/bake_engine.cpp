// Prebake: build the TensorRT engine for a model once so the demos start instantly.
//   bake_engine <model.onnx> [width height]
// Runs one blank frame through the detector; TensorRT compiles the engine (minutes)
// and writes it to <model dir>/trt_cache/. Delete that folder to force a rebuild
// (needed after a TensorRT / ORT / driver upgrade or a GPU change).
#include "detector.hpp"
#include <chrono>
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.onnx> [width height]\n", argv[0]);
        return 1;
    }
    const int w = argc > 3 ? std::stoi(argv[2]) : 1280;
    const int h = argc > 3 ? std::stoi(argv[3]) : 720;

    const auto     t0 = std::chrono::steady_clock::now();
    DetectorYOLOv5 det(argv[1]);
    det.detect(cv::Mat::zeros(h, w, CV_8UC3), 0);
    const auto t1 = std::chrono::steady_clock::now();

    // A second frame shows steady-state latency, i.e. what the demos will see.
    det.detect(cv::Mat::zeros(h, w, CV_8UC3), 1);
    const auto t2 = std::chrono::steady_clock::now();

    using ms = std::chrono::duration<double, std::milli>;
    std::printf("provider: %s\nfirst frame (incl. engine build/load): %.0f ms\nsteady-state frame: %.1f ms\n",
                det.provider(), ms(t1 - t0).count(), ms(t2 - t1).count());
    return 0;
}
