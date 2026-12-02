#pragma once
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>  // blobFromImage (preprocessing) + NMSBoxes
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "types.hpp"  // Vec2 (ground points feed the tracker)

struct BoxDetection {
    cv::Rect           box;  // in original-frame pixels
    float              score;
    int                cls;  // COCO class id
    [[nodiscard]] Vec2 ground() const noexcept { return {box.x + box.width * 0.5, double(box.y + box.height)}; }
};

struct Detections {
    std::vector<BoxDetection> items;
    std::uint64_t             frame_id = 0;
};

// YOLOv5 (ONNX export, output [1, N, 85]) vehicle detector on ONNX Runtime.
class DetectorYOLOv5 {
public:
    // conf: min confidence (objectness x class score). nms: IoU for NMS.
    // Vehicle COCO classes kept: car=2, motorcycle=3, bus=5, truck=7.
    // split: feed the frame as two overlapping halves instead of whole (see detect()); costs a second forward pass.
    explicit DetectorYOLOv5(const std::string& onnx_path, float conf = 0.35f, float nms = 0.45f, int input = 640,
                            bool split = true)
        : conf_(conf), nms_(nms), input_(input), split_(split), env_(ORT_LOGGING_LEVEL_WARNING, "wrongway") {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        provider_ = pick_provider(opts, onnx_path);
        std::fprintf(stderr, "[detector] execution provider: %s\n", provider_);

        // ORTCHAR_T is wchar_t on Windows, char elsewhere. ponytail: byte-wise widen, ASCII paths only.
        const std::basic_string<ORTCHAR_T> path(onnx_path.begin(), onnx_path.end());
        session_ = Ort::Session(env_, path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        in_name_  = session_.GetInputNameAllocated(0, alloc).get();
        out_name_ = session_.GetOutputNameAllocated(0, alloc).get();
    }

    [[nodiscard]] const char* provider() const noexcept { return provider_; }

    // With split, the frame is fed as two halves that overlap by a fifth of its width, each at full input size:
    // far vehicles get ~1.7x more pixels across. Measured offline (yolov5n, DETRAC): vehicles of
    // 16-24 model pixels found 65% -> 94%, all sizes 81% -> 95%.
    Detections detect(const cv::Mat& frame, std::uint64_t id) {
        const int             w = frame.cols, h = frame.rows;
        std::vector<cv::Rect> strips{{0, 0, w, h}};
        if (split_)
            strips = {{0, 0, w * 3 / 5, h}, {w * 2 / 5, 0, w - w * 2 / 5, h}};

        std::vector<cv::Rect> boxes;
        std::vector<float>    scores;
        std::vector<int>      classes;
        for (const cv::Rect& strip : strips) {
            cv::Mat     blob    = preprocess(frame(strip));
            const auto  outputs = run(blob);
            const float margin  = 2.0f * float(strip.width) / float(input_);  // two model pixels, in frame pixels
            for (const BoxDetection& d : decode(outputs[0], strip).items) {
                // A vehicle cut by a seam is left to the other half, which sees it whole.
                // ponytail: one wider than the overlap is cut in both halves and lost; add a whole-frame pass
                // (third strip, no seam) if near, wide vehicles go missing.
                const bool cut = (strip.x > 0 && float(d.box.x - strip.x) < margin) ||
                                 (strip.br().x < w && float(strip.br().x - d.box.br().x) < margin);
                if (cut)
                    continue;
                boxes.push_back(d.box);
                scores.push_back(d.score);
                classes.push_back(d.cls);
            }
        }

        // The same vehicle seen in both halves: keep the more confident box. (No-op with a single strip.)
        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, conf_, nms_, keep);
        Detections out;
        out.frame_id = id;
        out.items.reserve(keep.size());
        for (const int i : keep)
            out.items.push_back({boxes[i], scores[i], classes[i]});
        return out;
    }

private:
    // YOLOv5 output row layout: [cx, cy, w, h, objectness, class_0 .. class_79], all in input_ space.
    static constexpr int kObjectness = 4;
    static constexpr int kFirstClass = 5;

    // COCO vehicle classes: car=2, motorcycle=3, bus=5, truck=7.
    static bool is_vehicle(int cls) noexcept { return cls == 2 || cls == 3 || cls == 5 || cls == 7; }

    // BGR->RGB, 0..1, resized to input_ x input_, as NCHW float32.
    // ponytail: plain resize distorts aspect ratio; letterbox is the upgrade if recall matters.
    cv::Mat preprocess(const cv::Mat& frame) const {
        cv::Mat blob;
        cv::dnn::blobFromImage(frame, blob, 1.0 / 255.0, {input_, input_}, cv::Scalar(), /*swapRB=*/true,
                               /*crop=*/false);
        return blob;
    }

    // One forward pass. `blob` is wrapped, not copied, so it must outlive the call.
    std::vector<Ort::Value> run(cv::Mat& blob) {
        const std::array<int64_t, 4> shape{1, 3, input_, input_};
        Ort::Value                   input =
            Ort::Value::CreateTensor<float>(mem_, blob.ptr<float>(), blob.total(), shape.data(), shape.size());
        const char* in_names[]  = {in_name_.c_str()};
        const char* out_names[] = {out_name_.c_str()};
        return session_.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
    }

    // Best class of one row and its score.
    static std::pair<int, float> best_class(const float* row, int feat) noexcept {
        int   cls  = 0;
        float best = 0.0f;
        for (int c = kFirstClass; c < feat; ++c)
            if (row[c] > best) {
                best = row[c];
                cls  = c - kFirstClass;
            }
        return {cls, best};
    }

    // Filter rows by confidence and class, map boxes from the strip the model saw back to frame pixels, NMS.
    Detections decode(const Ort::Value& output, cv::Rect strip) const {
        const float* data  = output.GetTensorData<float>();
        const auto   shape = output.GetTensorTypeAndShapeInfo().GetShape();  // [1, 25200, 85]
        if (shape.size() != 3 || shape[2] < kFirstClass)
            throw std::runtime_error("DetectorYOLOv5: unexpected output shape, need [1, N, >=5] (YOLOv5 export)");
        const int num  = int(shape[1]);
        const int feat = int(shape[2]);

        const float sx = float(strip.width) / input_;
        const float sy = float(strip.height) / input_;

        std::vector<cv::Rect> boxes;
        std::vector<float>    scores;
        std::vector<int>      classes;
        for (int i = 0; i < num; ++i) {
            const float* row = data + std::size_t(i) * feat;
            const float  obj = row[kObjectness];
            if (obj < conf_)
                continue;
            const auto [cls, cls_score] = best_class(row, feat);
            const float score           = obj * cls_score;
            if (score < conf_ || !is_vehicle(cls))
                continue;

            const float cx = row[0], cy = row[1], w = row[2], h = row[3];
            boxes.emplace_back(strip.x + int((cx - w / 2) * sx), strip.y + int((cy - h / 2) * sy), int(w * sx),
                               int(h * sy));
            scores.push_back(score);
            classes.push_back(cls);
        }

        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, conf_, nms_, keep);
        Detections out;
        out.items.reserve(keep.size());
        for (const int i : keep)
            out.items.push_back({boxes[i], scores[i], classes[i]});
        return out;
    }

    // Best available EP: TensorRT (with CUDA as fallback for unsupported nodes) > CUDA > CPU.
    // Each provider DLL is loaded on demand; a missing DLL (no cuDNN, no TensorRT) throws
    // and we fall through. TensorRT compiles an engine on first use (minutes); it is cached
    // in <model dir>/trt_cache so later runs start instantly — bake_engine fills it.
    static const char* pick_provider(Ort::SessionOptions& opts, const std::string& onnx_path) {
        try {
            const std::string cache = (std::filesystem::path(onnx_path).parent_path() / "trt_cache").string();
            std::filesystem::create_directories(cache);
            const char* keys[]   = {"trt_engine_cache_enable", "trt_engine_cache_path", "trt_timing_cache_enable",
                                    "trt_timing_cache_path", "trt_fp16_enable"};
            const char* values[] = {"1", cache.c_str(), "1", cache.c_str(), "1"};

            const OrtApi&                 api = Ort::GetApi();
            OrtTensorRTProviderOptionsV2* trt = nullptr;
            Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&trt));
            std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)> guard(
                trt, api.ReleaseTensorRTProviderOptions);
            Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(trt, keys, values, std::size(keys)));
            opts.AppendExecutionProvider_TensorRT_V2(*trt);
            opts.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
            return "TensorRT (fp16, cache: trt_cache/)";
        } catch (const Ort::Exception& e) {
            std::fprintf(stderr, "[detector] TensorRT unavailable: %s\n", e.what());
        }
        try {
            opts.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
            return "CUDA";
        } catch (const Ort::Exception& e) {
            std::fprintf(stderr, "[detector] CUDA unavailable: %s\n", e.what());
        }
        return "CPU";
    }

    float           conf_, nms_;
    int             input_;
    bool            split_;
    const char*     provider_ = "CPU";
    Ort::Env        env_;
    Ort::Session    session_{nullptr};
    Ort::MemoryInfo mem_ = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::string     in_name_, out_name_;
};
