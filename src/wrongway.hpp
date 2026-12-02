#pragma once
#include "box.hpp"    // Box
#include "types.hpp"  // Vec2, TrackState
#include <cmath>
#include <concepts>
#include <cstdint>
#include <numbers>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// What the analyzer needs from a track: identity, lifecycle, motion, and the
// confidence of the detection that last updated it. STrack satisfies this; so
// does a small struct in a test. Keeps this header independent of bytetrack.hpp.
template <class T>
concept TrackLike = requires(const T& t) {
    { t.id } -> std::convertible_to<std::uint32_t>;
    { t.state } -> std::convertible_to<TrackState>;
    { t.score } -> std::convertible_to<float>;
    { t.velocity() } -> std::same_as<Vec2>;
    { t.box() } -> std::same_as<Box>;
};

struct WrongWayConfig {
    Vec2   expected_flow    = {1.0, 0.0};  // direction of legitimate traffic (any length)
    double min_speed        = 2.0;         // px/frame; ignore near-stationary tracks
    double angle_thresh_deg = 120.0;       // velocity must oppose flow beyond this angle
    int    persist_frames   = 5;           // consecutive opposing frames before flagging
    // Only frames updated by a confident detection count as evidence. ByteTrack lets
    // low-score boxes keep a track alive; a wrong low-score match (e.g. one box around
    // two vehicles) also drags the Kalman velocity. On UA-DETRAC that produced exactly
    // persist_frames of fake opposing motion (docs/TECHNICAL.md 8.7). Default = ByteTrack's high_thresh.
    float min_score = 0.5f;
};

struct WrongWayEvent {
    std::uint32_t track_id;
    Vec2          pos;
    Vec2          vel;
};

// Flags confirmed tracks whose velocity opposes the expected flow for
// persist_frames consecutive frames. Each track id fires at most once.
class WrongWayDetector {
public:
    explicit WrongWayDetector(WrongWayConfig cfg = {}) noexcept : cfg_(cfg) {}

    // Call once per frame with the current tracks (any state; only Tracked
    // ones are judged). Returns the tracks newly flagged this frame.
    // R&& rather than const R&: views such as std::views::filter (one detector per
    // zone) are not iterable through a const reference.
    template <std::ranges::input_range R>
        requires TrackLike<std::ranges::range_value_t<R>>
    std::vector<WrongWayEvent> analyze(R&& tracks) {
        std::vector<WrongWayEvent> events;
        const double               flow_norm = cfg_.expected_flow.norm();
        if (flow_norm <= 0)
            return events;  // no flow configured: nothing to judge against
        const Vec2   fn        = cfg_.expected_flow * (1.0 / flow_norm);
        const double cos_limit = std::cos(cfg_.angle_thresh_deg * std::numbers::pi / 180.0);

        std::unordered_set<std::uint32_t> alive;
        for (const auto& t : tracks) {
            alive.insert(t.id);
            // Not judged this frame, counter kept (not reset): a short occlusion or a
            // low-confidence stretch neither breaks a real streak nor adds to it.
            if (t.state != TrackState::Tracked || t.score < cfg_.min_score)
                continue;

            const Vec2   v     = t.velocity();
            const double speed = v.norm();
            int&         n     = counters_[t.id];
            if (speed < cfg_.min_speed) {  // too slow to judge direction
                n = 0;
                continue;
            }
            const double cosang = v.dot(fn) / speed;  // fn is unit length
            n                   = cosang < cos_limit ? n + 1 : 0;
            if (n >= cfg_.persist_frames && flagged_.insert(t.id).second)
                events.push_back({t.id, t.box().center(), v});
        }

        // Ids are monotonic, so a dead id never returns: drop its bookkeeping.
        std::erase_if(counters_, [&](const auto& kv) { return !alive.contains(kv.first); });
        std::erase_if(flagged_, [&](std::uint32_t id) { return !alive.contains(id); });
        return events;
    }

private:
    WrongWayConfig                         cfg_;
    std::unordered_map<std::uint32_t, int> counters_;  // track id -> consecutive opposing frames
    std::unordered_set<std::uint32_t>      flagged_;   // ids already reported
};
