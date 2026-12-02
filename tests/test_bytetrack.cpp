// Acceptance tests for ByteTracker.
#undef NDEBUG  // asserts are the test; keep them in Release builds too
#include "bytetrack.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static int tracked_count(const ByteTracker& t) {
    int n = 0;
    for (const auto& s : t.tracks)
        if (s.state == TrackState::Tracked)
            ++n;
    return n;
}

// Two well-separated objects moving right at high confidence must yield exactly
// two confirmed tracks with stable, distinct ids (no churn, no loss).
static void two_objects_stable_ids() {
    ByteTracker   tr;  // defaults: n_init = 3
    std::uint32_t idA = 0, idB = 0;

    for (int f = 0; f < 15; ++f) {
        const std::vector<Detection> dets = {
            {{100.f + f * 5.f, 100, 40, 40}, 0.9f},  // object A
            {{400.f + f * 5.f, 100, 40, 40}, 0.9f},  // object B (never overlaps A)
        };
        tr.update(dets);

        if (f == 6) {  // after warm-up
            assert(tracked_count(tr) == 2);
            for (const auto& s : tr.tracks) {
                if (s.state != TrackState::Tracked)
                    continue;
                if (std::fabs(s.box().center().x - (120.f + f * 5.f)) < 60)
                    idA = s.id;
                else
                    idB = s.id;
            }
            assert(idA != idB);
        }
        if (f > 6)
            assert(tracked_count(tr) == 2);  // no churn, no loss
    }

    bool foundA = false, foundB = false;
    for (const auto& s : tr.tracks) {
        if (s.id == idA)
            foundA = true;
        if (s.id == idB)
            foundB = true;
    }
    assert(foundA && foundB);  // ids stable to the end
}

// Stage 2: a confirmed track whose detection drops to low confidence keeps its
// id (recovered from the low set) instead of going Lost and being reborn.
static void low_confidence_recovery() {
    ByteTracker tr;
    for (int f = 0; f < 5; ++f)
        tr.update({{{100.f + f * 5.f, 100, 40, 40}, 0.9f}});
    assert(tracked_count(tr) == 1);
    const std::uint32_t id = tr.tracks[0].id;

    for (int f = 5; f < 10; ++f)
        tr.update({{{100.f + f * 5.f, 100, 40, 40}, 0.2f}});  // low, but > low_thresh
    assert(tr.tracks.size() == 1 && tr.tracks[0].id == id && tr.tracks[0].state == TrackState::Tracked);

    // Low-confidence detections never start a track.
    tr.update({{{800, 100, 40, 40}, 0.2f}});
    assert(tr.tracks.size() == 1);
}

// A track that stops being detected goes Lost and is dropped after max_time_lost.
static void lost_then_removed() {
    ByteTrackParams p;
    p.max_time_lost = 3;
    ByteTracker tr(p);
    for (int f = 0; f < 5; ++f)
        tr.update({{{100.f + f * 5.f, 100, 40, 40}, 0.9f}});
    assert(tracked_count(tr) == 1);

    tr.update({});
    assert(tr.tracks.size() == 1 && tr.tracks[0].state == TrackState::Lost);
    for (int f = 0; f < p.max_time_lost; ++f)
        tr.update({});
    assert(tr.tracks.empty());
}

// An unconfirmed track that misses a frame is dropped. Otherwise it waits at its birth spot forever
// and gets confirmed by unrelated objects passing there later.
static void unconfirmed_expires() {
    ByteTracker tr;  // n_init = 3
    tr.update({{{100, 100, 40, 40}, 0.9f}});
    assert(tr.tracks.size() == 1 && tr.tracks[0].state == TrackState::Tentative);
    tr.update({});  // missed before being confirmed
    assert(tr.tracks.empty());

    // Three sightings at one spot with gaps between them are three strangers, not one vehicle.
    for (int f = 0; f < 3; ++f) {
        tr.update({{{100, 100, 40, 40}, 0.9f}});
        tr.update({});
    }
    assert(tracked_count(tr) == 0 && tr.tracks.empty());
}

int main() {
    two_objects_stable_ids();
    low_confidence_recovery();
    lost_then_removed();
    unconfirmed_expires();
    std::puts("bytetrack: OK");
    return 0;
}
