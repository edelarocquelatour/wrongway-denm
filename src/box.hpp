#pragma once
#include "types.hpp"
#include <algorithm>

// Centre / aspect-ratio / height form of a box: the Kalman measurement space.
struct Xyah {
    double cx, cy, a, h;
};

// Axis-aligned box in top-left / width-height form (pixels).
struct Box {
    float x = 0, y = 0, w = 0, h = 0;

    [[nodiscard]] constexpr Vec2 center() const noexcept { return {x + w * 0.5, y + h * 0.5}; }

    [[nodiscard]] constexpr Xyah to_xyah() const noexcept {
        return {x + w * 0.5, y + h * 0.5, h > 0 ? double(w) / h : 0.0, h};
    }
    [[nodiscard]] static constexpr Box from_xyah(Xyah s) noexcept {
        const float ww = float(s.a * s.h);
        return {float(s.cx - ww * 0.5), float(s.cy - s.h * 0.5), ww, float(s.h)};
    }
};

// Intersection-over-union of two boxes (0 = disjoint, 1 = identical).
[[nodiscard]] inline double iou(const Box& A, const Box& B) noexcept {
    const float ix1 = std::max(A.x, B.x), iy1 = std::max(A.y, B.y);
    const float ix2 = std::min(A.x + A.w, B.x + B.w), iy2 = std::min(A.y + A.h, B.y + B.h);
    const float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);
    const float inter = iw * ih;
    const float uni   = A.w * A.h + B.w * B.h - inter;
    return uni > 0 ? double(inter) / uni : 0.0;
}

