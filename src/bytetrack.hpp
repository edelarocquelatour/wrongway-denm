#pragma once
#include "assignment.hpp"
#include "box.hpp"
#include "kalman.hpp"
#include <cstdint>
#include <ranges>
#include <vector>

// ---- Box-state Kalman glue --------------------------------------------------
// State: [cx, cy, aspect, height, vcx, vcy, vaspect, vheight]; measure [cx, cy, a, h].
inline Kalman<8, 4> make_box_kf(double dt = 1.0, double q = 1.0, double r = 10.0) noexcept {
    Kalman<8, 4> kf;
    kf.F = Mat<8, 8>::identity();
    for (int i = 0; i < 4; ++i)
        kf.F(i, i + 4) = dt;  // position += velocity * dt
    for (int i = 0; i < 4; ++i)
        kf.H(i, i) = 1.0;  // measure the first 4 components
    for (int i = 0; i < 8; ++i)
        kf.Q(i, i) = q;
    for (int i = 0; i < 4; ++i)
        kf.R(i, i) = r;
    for (int i = 0; i < 8; ++i)
        kf.P(i, i) = 1000.0;  // uninformative prior
    return kf;
}
inline Mat<4, 1> box_meas(const Box& b) noexcept {
    const Xyah s = b.to_xyah();
    Mat<4, 1>  z;
    z(0, 0) = s.cx;
    z(1, 0) = s.cy;
    z(2, 0) = s.a;
    z(3, 0) = s.h;
    return z;
}
inline void set_state_box(Kalman<8, 4>& kf, const Box& b) noexcept {
    const Mat<4, 1> z = box_meas(b);
    for (int i = 0; i < 4; ++i)
        kf.x(i, 0) = z(i, 0);
}
[[nodiscard]] inline Box get_state_box(const Kalman<8, 4>& kf) noexcept {
    return Box::from_xyah({kf.x(0, 0), kf.x(1, 0), kf.x(2, 0), kf.x(3, 0)});
}

// One detection handed to the tracker (from the YOLO detector).
struct Detection {
    Box   box;
    float score = 0.f;
};

// ---- ByteTrack --------------------------------------------------------------
struct STrack {
    Kalman<8, 4>  kf                = make_box_kf();
    std::uint32_t id                = 0;
    TrackState    state             = TrackState::Tentative;
    float         score             = 0.f;
    int           hits              = 0;  // total matched updates
    int           time_since_update = 0;  // frames since last matched
    int           age               = 0;

    [[nodiscard]] Box  box() const noexcept { return get_state_box(kf); }
    [[nodiscard]] Vec2 velocity() const noexcept { return {kf.x(4, 0), kf.x(5, 0)}; }  // centre velocity

    void predict() noexcept {
        kf.predict();
        ++age;
        ++time_since_update;
    }

    // A Tentative track is confirmed after n_init hits; a Lost track that
    // matches again is re-confirmed immediately.
    void update(const Box& b, float sc, int n_init) noexcept {
        kf.update(box_meas(b));
        score             = sc;
        time_since_update = 0;
        ++hits;
        if (state == TrackState::Lost || (state == TrackState::Tentative && hits >= n_init))
            state = TrackState::Tracked;
    }
};

struct ByteTrackParams {
    float  high_thresh   = 0.5f;  // detections >= this go to stage 1
    float  low_thresh    = 0.1f;  // in [low, high) go to stage 2
    float  match_thresh  = 0.8f;  // max (1 - IoU) accepted as a match
    int    max_time_lost = 30;    // frames a Lost track survives
    int    n_init        = 3;     // hits before a Tentative track is confirmed
    double dt = 1.0, q = 1.0, r = 10.0;
};

// Two-stage IoU association (Zhang et al., "ByteTrack", 2022): high-confidence
// detections match against every track; low-confidence ones only recover
// confirmed tracks that stage 1 left unmatched, so occlusion-dimmed boxes keep
// their id instead of spawning a new one.
class ByteTracker {
public:
    explicit ByteTracker(ByteTrackParams p = {}) noexcept : p_(p) {}
    std::vector<STrack> tracks;

    void update(const std::vector<Detection>& dets) {
        for (auto& track : tracks)
            track.predict();

        const auto [highs, lows] = split_by_confidence(dets);
        const auto iou_cost      = [](const STrack& t, const Detection& d) { return 1 - iou(t.box(), d.box); };

        // Stage 1: all tracks vs high-confidence detections.
        const Assignment stage1 = linear_assignment(cost_matrix(tracks, highs, iou_cost), p_.match_thresh);
        for (const auto& [t, d] : stage1.matches)
            tracks[t].update(highs[d].box, highs[d].score, p_.n_init);

        // Stage 2: confirmed tracks that stage 1 left unmatched vs low-confidence detections.
        std::vector<int> leftover;  // indices into `tracks`
        for (const int row : stage1.unmatched_rows)
            if (tracks[row].state == TrackState::Tracked)
                leftover.push_back(row);
        const auto leftover_tracks =  // view, no STrack copies
            leftover | std::views::transform([&](int i) -> const STrack& { return tracks[i]; });
        const Assignment stage2 = linear_assignment(cost_matrix(leftover_tracks, lows, iou_cost), p_.match_thresh);
        for (const auto& [t, d] : stage2.matches)
            tracks[leftover[t]].update(lows[d].box, lows[d].score, p_.n_init);
        for (const int row : stage2.unmatched_rows)
            tracks[leftover[row]].state = TrackState::Lost;

        // Births: only high-confidence detections may start a track.
        for (const int d : stage1.unmatched_cols)
            tracks.push_back(new_track(highs[d]));

        // A Lost track gets max_time_lost frames to come back. An unconfirmed one must hit on every frame:
        // left alone it would wait at its birth spot and be confirmed by unrelated objects passing there.
        std::erase_if(tracks, [&](const STrack& s) {
            return (s.state == TrackState::Lost && s.time_since_update > p_.max_time_lost) ||
                   (s.state == TrackState::Tentative && s.time_since_update > 0);
        });
    }

private:
    struct Split {
        std::vector<Detection> highs, lows;
    };
    Split split_by_confidence(const std::vector<Detection>& dets) const {
        Split out;
        for (const auto& det : dets) {
            if (det.score >= p_.high_thresh)
                out.highs.push_back(det);
            else if (det.score >= p_.low_thresh)
                out.lows.push_back(det);
        }
        return out;
    }

    STrack new_track(const Detection& det) {
        STrack s;
        s.id = next_id_++;
        s.kf = make_box_kf(p_.dt, p_.q, p_.r);
        set_state_box(s.kf, det.box);
        s.score = det.score;
        s.hits  = 1;
        return s;
    }

    ByteTrackParams p_;
    std::uint32_t   next_id_ = 0;
};
