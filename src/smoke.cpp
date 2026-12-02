// M0 toolchain smoke test: open a video and report its properties + frame count.
// Proves OpenCV (with video I/O) is installed and linking before anything else.
//   ./build/smoke <path-to-highway-video>
#include <opencv2/videoio.hpp>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <video>\n", argv[0]);
        return 1;
    }

    cv::VideoCapture cap(argv[1]);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "error: could not open %s\n", argv[1]);
        return 1;
    }

    const int    w   = int(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int    h   = int(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = cap.get(cv::CAP_PROP_FPS);
    std::printf("opened %dx%d @ %.1f fps\n", w, h, fps);

    cv::Mat frame;
    int     n = 0;
    while (cap.read(frame))
        ++n;
    std::printf("read %d frames\n", n);
    return 0;
}
