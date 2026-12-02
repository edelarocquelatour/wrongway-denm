#pragma once
#include <cmath>

// 2D vector (pixels or pixels/frame) with the arithmetic the tracker needs.
struct Vec2 {
    double x = 0.0;
    double y = 0.0;

    constexpr Vec2   operator+(Vec2 o) const noexcept { return {x + o.x, y + o.y}; }
    constexpr Vec2   operator-(Vec2 o) const noexcept { return {x - o.x, y - o.y}; }
    constexpr Vec2   operator*(double s) const noexcept { return {x * s, y * s}; }
    constexpr double dot(Vec2 o) const noexcept { return x * o.x + y * o.y; }

    // Euclidean length.
    [[nodiscard]] double norm() const noexcept { return std::hypot(x, y); }
};

// Lifecycle of a track. Lives here (not in bytetrack.hpp) so consumers such as
// the wrong-way analyzer can depend on it without pulling in the tracker.
enum class TrackState { Tentative, Tracked, Lost };
