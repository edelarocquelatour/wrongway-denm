// Acceptance test: a track moving against the flow is flagged after persist_frames
// (once), a track moving with the flow never is, a slow track is never judged.
#undef NDEBUG  // asserts are the test; keep them in Release builds too
#include "wrongway.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

// Minimal TrackLike: no Kalman filter needed to exercise the analyzer.
struct FakeTrack {
    std::uint32_t      id;
    TrackState         state;
    Vec2               pos, vel;
    [[nodiscard]] Vec2 velocity() const { return vel; }
    [[nodiscard]] Box  box() const { return {float(pos.x - 10), float(pos.y - 10), 20, 20}; }
};
static_assert(TrackLike<FakeTrack>);

static FakeTrack make_track(std::uint32_t id, Vec2 pos, Vec2 vel) {
    return {id, TrackState::Tracked, pos, vel};
}

int main() {
    WrongWayConfig cfg;
    cfg.expected_flow    = {1, 0};  // legitimate traffic moves +x
    cfg.min_speed        = 1.0;
    cfg.angle_thresh_deg = 120.0;
    cfg.persist_frames   = 3;
    WrongWayDetector det(cfg);

    std::vector<FakeTrack> tracks = {
        make_track(1, {100, 100}, {5, 0}),     // with the flow
        make_track(2, {200, 100}, {-5, 0}),    // against the flow
        make_track(3, {300, 100}, {-0.5, 0}),  // against, but below min_speed: ignored
    };
    tracks.push_back({4, TrackState::Tentative, {400, 100}, {-5, 0}});  // not confirmed: ignored

    std::vector<WrongWayEvent> ev;
    for (int f = 0; f < 2; ++f) {
        ev = det.analyze(tracks);
        assert(ev.empty());  // not persistent yet
    }
    ev = det.analyze(tracks);  // 3rd opposing frame
    assert(ev.size() == 1 && ev[0].track_id == 2);
    assert(ev[0].pos.x == 200 && ev[0].vel.x == -5);

    assert(det.analyze(tracks).empty());  // fires once, not repeatedly

    // Interrupting the streak resets the counter.
    WrongWayDetector       det2(cfg);
    std::vector<FakeTrack> one = {make_track(9, {0, 0}, {-5, 0})};
    det2.analyze(one);
    det2.analyze(one);
    one[0].vel = {5, 0};
    det2.analyze(one);  // streak broken
    one[0].vel = {-5, 0};
    det2.analyze(one);
    det2.analyze(one);
    assert(det2.analyze(one).size() == 1);  // needs 3 fresh opposing frames

    std::puts("wrongway: OK");
    return 0;
}
