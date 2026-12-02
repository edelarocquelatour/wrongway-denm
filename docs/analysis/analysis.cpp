// Numerical evidence for docs/TECHNICAL.md. Every number in that document's "measured" boxes is printed by
// this program, which runs the real headers (the header-only core: no OpenCV, no ONNX Runtime):
//
//   g++ -std=c++20 -O2 -Wall -Wextra -I src docs/analysis/analysis.cpp -o analysis && ./analysis
//   cl /std:c++20 /O2 /EHsc /W4 /external:anglebrackets /external:W0 /I src docs\analysis\analysis.cpp && analysis.exe
//
// Fixed seeds, so the output is identical run to run with one standard library (timings aside). Across libraries
// it is not: mt19937_64 is fully specified, but the <random> distributions are implementation-defined, so libstdc++
// (GCC) and the MSVC STL draw different samples. Sections A, C, D are deterministic and agree exactly; B and E are
// independent replications. TECHNICAL.md quotes GCC 11 and reports the MSVC run where it matters.
#include "bytetrack.hpp"
#include "wrongway.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <vector>

using Rng                  = std::mt19937_64;
constexpr double kInf      = std::numeric_limits<double>::infinity();
constexpr double kGate     = 0.8;  // ByteTrackParams::match_thresh
constexpr int    kFps      = 25;   // UA-DETRAC frame rate, for converting frames to seconds
constexpr int    kHorizon  = 250;  // frames per Monte Carlo track: 10 s at 25 fps
constexpr int    kTrials   = 1000;

// ---- helpers ---------------------------------------------------------------------------------------------------
static CostMatrix iou_costs(const std::vector<Box>& rows, const std::vector<Box>& cols) {
    return cost_matrix(rows, cols, [](const Box& a, const Box& b) { return 1 - iou(a, b); });
}
static double total_cost(const Assignment& a, const CostMatrix& c) {
    double s = 0;
    for (const auto& [i, j] : a.matches)
        s += c(i, j);
    return s;
}
// Gated objective: sum over matched pairs of (L - c_ij). Maximising it is exactly lap.lapjv(cost_limit = L),
// which charges L/2 for every unmatched row and column (see TECHNICAL.md section 5.3).
static double gain(const Assignment& a, const CostMatrix& c, double L) {
    double s = 0;
    for (const auto& [i, j] : a.matches)
        s += L - c(i, j);
    return s;
}

// Exhaustive search over matchings. min_size: the matching must pair min(R, C) rows (unconstrained problem);
// otherwise any size is allowed and only pairs with c < L count (gated problem, maximise gain).
static double brute_min_full(const CostMatrix& c) {
    const int         need = std::min(c.rows, c.cols);
    double            best = kInf;
    std::vector<char> used(std::size_t(c.cols));
    std::function<void(int, int, double)> rec = [&](int r, int k, double acc) {
        if (r == c.rows) {
            if (k == need)
                best = std::min(best, acc);
            return;
        }
        if (c.rows - r - 1 >= need - k)  // skipping row r still leaves enough rows to reach `need`
            rec(r + 1, k, acc);
        for (int j = 0; j < c.cols; ++j)
            if (!used[std::size_t(j)]) {
                used[std::size_t(j)] = 1;
                rec(r + 1, k + 1, acc + c(r, j));
                used[std::size_t(j)] = 0;
            }
    };
    rec(0, 0, 0.0);
    return best;
}
static double brute_max_gain(const CostMatrix& c, double L) {
    double            best = 0;
    std::vector<char> used(std::size_t(c.cols));
    std::function<void(int, double)> rec = [&](int r, double acc) {
        if (r == c.rows) {
            best = std::max(best, acc);
            return;
        }
        rec(r + 1, acc);
        for (int j = 0; j < c.cols; ++j)
            if (!used[std::size_t(j)] && c(r, j) < L) {
                used[std::size_t(j)] = 1;
                rec(r + 1, acc + L - c(r, j));
                used[std::size_t(j)] = 0;
            }
    };
    rec(0, 0.0);
    return best;
}

// ---- A. Hungarian optimality -------------------------------------------------------------------------------------
static void section_a() {
    Rng                                    g(1);
    std::uniform_int_distribution<int>     dim(1, 7);
    std::uniform_real_distribution<double> u(0, 1);
    int                                    trials = 20000, wrong = 0;
    double                                 worst  = 0;
    for (int t = 0; t < trials; ++t) {
        CostMatrix c(dim(g), dim(g));
        for (double& v : c.data)
            v = u(g);
        const double got = total_cost(linear_assignment(c, kInf), c);
        const double opt = brute_min_full(c);
        worst            = std::max(worst, got - opt);
        wrong += got > opt + 1e-9;
    }
    std::printf("## A. Hungarian vs brute force\n\n");
    std::printf("| random matrices | sizes | suboptimal results | worst excess cost |\n|---|---|---|---|\n");
    std::printf("| %d | 1x1 .. 7x7, rectangular included | %d | %.3g |\n\n", trials, wrong, worst);
}

// ---- B. Gating after the solve vs gating inside it ----------------------------------------------------------------
// Dense traffic: vehicles packed along a short stretch so neighbours overlap; tracks are predictions (true box +
// error), detections are noisy, some vehicles are missed and some clutter boxes appear next to a vehicle.
struct Scene {
    std::vector<Box> tracks, dets;
};
static Scene dense_scene(Rng& g) {
    std::uniform_int_distribution<int>     count(2, 6);
    std::uniform_real_distribution<double> ux(0, 300), uy(0, 50), size(40, 90), u(0, 1), off(-35, 35);
    std::normal_distribution<double>       pred(0, 6), meas(0, 4);
    Scene                                  s;
    const int                              n = count(g);
    for (int k = 0; k < n; ++k) {
        const double x = ux(g), y = uy(g), w = size(g), h = size(g) * 0.7;
        s.tracks.push_back({float(x + pred(g)), float(y + pred(g)), float(w), float(h)});
        if (u(g) < 0.85)
            s.dets.push_back({float(x + meas(g)), float(y + meas(g)), float(w + meas(g)), float(h + meas(g))});
        if (u(g) < 0.3)
            s.dets.push_back({float(x + off(g)), float(y + off(g)), float(w), float(h)});
    }
    if (s.dets.size() > 7)
        s.dets.resize(7);
    return s;
}

static void print_assignment(const char* name, const Assignment& a, const CostMatrix& c) {
    std::printf("  %-26s", name);
    for (const auto& [i, j] : a.matches)
        std::printf(" track%d<->det%d (c=%.2f)", i, j, c(i, j));
    std::printf("   gain = %.2f\n", gain(a, c, kGate));
}

// The gating used before the fix, kept as the comparison baseline: solve the unclamped problem, then drop the pairs at
// or above the gate. Same padding and solver as linear_assignment; only the clamp to min(c, L) is missing.
static Assignment gate_after_solve(const CostMatrix& c, double L) {
    const int           n = std::max(c.rows, c.cols);
    std::vector<double> padded(std::size_t(n) * n, 1e9);
    for (int i = 0; i < c.rows; ++i)
        for (int j = 0; j < c.cols; ++j)
            padded[std::size_t(i) * n + j] = c(i, j);
    const std::vector<int> col_for_row = hungarian_square(padded, n);
    Assignment             out;
    for (int i = 0; i < c.rows; ++i)
        if (const int j = col_for_row[std::size_t(i)]; j < c.cols && c(i, j) < L)
            out.matches.push_back({i, j});
    return out;
}

static void section_b() {
    std::printf("## B. Gating inside the solve (linear_assignment) vs after it (pre-fix baseline)\n\n");
    CostMatrix ex(2, 2);
    ex(0, 0) = 0.0;
    ex(0, 1) = 0.45;
    ex(1, 0) = 0.45;
    ex(1, 1) = 1.0;
    std::printf("Counterexample, L = %.1f, c = [[0.00, 0.45], [0.45, 1.00]]:\n\n```\n", kGate);
    print_assignment("gate after solve (old):", gate_after_solve(ex, kGate), ex);
    print_assignment("linear_assignment:", linear_assignment(ex, kGate), ex);
    std::printf("  exhaustive optimum gain     = %.2f\n```\n\n", brute_max_gain(ex, kGate));

    Rng g(2);
    int trials = 50000, old_worse = 0, new_worse = 0, nonempty = 0;
    for (int t = 0; t < trials; ++t) {
        const Scene      s = dense_scene(g);
        const CostMatrix c = iou_costs(s.tracks, s.dets);
        if (c.rows == 0 || c.cols == 0)
            continue;
        ++nonempty;
        const double opt = brute_max_gain(c, kGate);
        old_worse += gain(gate_after_solve(c, kGate), c, kGate) < opt - 1e-9;
        new_worse += gain(linear_assignment(c, kGate), c, kGate) < opt - 1e-9;
    }
    std::printf("Dense-traffic scenes (2-6 overlapping vehicles, 15%% missed, 30%% clutter), %d with at least one "
                "track and one detection:\n\n",
                nonempty);
    std::printf("| method | scenes below the gated optimum |\n|---|---|\n");
    std::printf("| gate after solve (pre-fix baseline) | %d (%.2f%%) |\n", old_worse, 100.0 * old_worse / nonempty);
    std::printf("| linear_assignment: gate inside, min(c, L) | %d (%.2f%%) |\n\n", new_worse,
                100.0 * new_worse / nonempty);
}

// ---- C. Kalman filter: steady state of the box model --------------------------------------------------------------
static void section_c() {
    Kalman<8, 4> kf = make_box_kf();  // dt = 1, q = 1, r = 10: the values ByteTracker uses
    Mat<4, 1>    z;
    Mat<8, 4>    K;
    for (int k = 0; k < 2000; ++k) {  // the Riccati recursion does not depend on z
        kf.predict();
        K = kf.P * kf.H.transpose() * inverse_of(kf.H * kf.P * kf.H.transpose() + kf.R);
        kf.update(z);
    }
    const Mat<8, 8> P_post = kf.P;
    kf.predict();
    const Mat<8, 8> P_prior = kf.P;

    // Noise gain: run the steady-state filter on a unit impulse in cx and sum the squared velocity response.
    // For white measurement noise of std sigma_z, the velocity estimate then has std = sigma_z * sqrt(sum).
    double vel_sq = 0, pos_sq = 0;
    {
        Kalman<8, 4> f = kf;  // keeps the converged P, so the gain stays at its steady value
        for (double& v : f.x.a)
            v = 0;
        for (int k = 0; k < 400; ++k) {
            Mat<4, 1> zi;
            zi(0, 0) = k == 0 ? 1.0 : 0.0;
            if (k > 0)
                f.predict();
            f.update(zi);
            vel_sq += f.x(4, 0) * f.x(4, 0);
            pos_sq += f.x(0, 0) * f.x(0, 0);
        }
    }
    std::printf("## C. Box Kalman filter in steady state (dt = 1 frame, q = 1, r = 10)\n\n");
    std::printf("| quantity | value |\n|---|---|\n");
    std::printf("| position gain alpha = K[cx, cx] | %.4f |\n", K(0, 0));
    std::printf("| velocity gain beta = K[vcx, cx] (per frame) | %.4f |\n", K(4, 0));
    std::printf("| cross-coupling K[cy, cx] (exactly decoupled if 0) | %.2g |\n", K(1, 0));
    std::printf("| prior std of cx (px) | %.3f |\n", std::sqrt(P_prior(0, 0)));
    std::printf("| posterior std of cx (px) | %.3f |\n", std::sqrt(P_post(0, 0)));
    std::printf("| posterior std of vcx (px/frame) | %.3f |\n", std::sqrt(P_post(4, 4)));
    std::printf("| noise gain on position: std(cx_hat) / sigma_z | %.3f |\n", std::sqrt(pos_sq));
    std::printf("| noise gain on velocity: std(vcx_hat) / sigma_z (per frame) | %.3f |\n\n", std::sqrt(vel_sq));
}

// ---- D. Velocity convergence of a new track -----------------------------------------------------------------------
static void section_d() {
    std::printf("## D. Velocity estimate of a new track (noiseless detections, true velocity -5 px/frame)\n\n");
    std::printf("| frame | detections so far | state | vcx estimate | error |\n|---|---|---|---|---|\n");
    ByteTracker tr;
    for (int f = 0; f < 12; ++f) {
        tr.update({{{float(500 - 5 * f), 100, 60, 40}, 0.9f}});
        const STrack& s     = tr.tracks.at(0);
        const char*   state = s.state == TrackState::Tracked ? "Tracked" : "Tentative";
        std::printf("| %d | %d | %s | %.3f | %.1f%% |\n", f, f + 1, state, s.velocity().x,
                    100.0 * std::fabs(s.velocity().x + 5) / 5);
    }
    std::printf("\n");
}

// ---- E. Wrong-way detector: Monte Carlo ---------------------------------------------------------------------------
struct McResult {
    double flagged;    // fraction of tracks flagged within the horizon
    double median_s;   // median latency (s) from first detection to the event, over flagged tracks
    double p95_s;
};
// One vehicle, always detected (score 0.9), centre and size jittered by N(0, sigma) px every frame, constant
// velocity `vx` px/frame along x. Expected flow is +x. Runs the real ByteTracker + WrongWayDetector (defaults).
static McResult run_mc(double vx, double sigma, std::uint64_t seed) {
    Rng                              g(seed);
    std::normal_distribution<double> n(0, sigma);
    std::vector<double>              lat;
    int                              flagged = 0;
    for (int t = 0; t < kTrials; ++t) {
        ByteTracker      tr;
        WrongWayDetector ww;
        for (int f = 0; f < kHorizon; ++f) {
            const double cx = 480 + vx * f + n(g), cy = 300 + n(g), w = 60 + n(g), h = 40 + n(g);
            tr.update({{{float(cx - w / 2), float(cy - h / 2), float(w), float(h)}, 0.9f}});
            if (!ww.analyze(tr.tracks).empty()) {
                ++flagged;
                lat.push_back(double(f) / kFps);
                break;
            }
        }
    }
    std::ranges::sort(lat);
    const auto q = [&](double p) { return lat.empty() ? NAN : lat[std::size_t(p * double(lat.size() - 1))]; };
    return {double(flagged) / kTrials, q(0.5), q(0.95)};
}

static void section_e() {
    const WrongWayConfig cfg;
    std::printf("## E. Wrong-way detector Monte Carlo (defaults: min_speed %.0f px/frame, angle %.0f deg, "
                "persist %d frames; %d tracks per cell, %d frames = %d s each)\n\n",
                cfg.min_speed, cfg.angle_thresh_deg, cfg.persist_frames, kTrials, kHorizon, kHorizon / kFps);
    const double sigmas[] = {1, 2, 4};
    const double speeds[] = {0, 0.5, 1, 2, 3, 5, 10, 20};

    std::printf("False alarms: vehicle moving WITH the flow (or stopped), fraction of tracks ever flagged:\n\n");
    std::printf("| speed (px/frame) | sigma 1 px | sigma 2 px | sigma 4 px |\n|---|---|---|---|\n");
    for (const double s : speeds) {
        std::printf("| %g |", s);
        for (const double sg : sigmas)
            std::printf(" %.3f |", run_mc(+s, sg, 100 + std::uint64_t(s * 10) + std::uint64_t(sg)).flagged);
        std::printf("\n");
    }
    std::printf("\nDetections: vehicle moving AGAINST the flow, fraction flagged / median latency / p95 latency "
                "(seconds from first detection, %d fps):\n\n",
                kFps);
    std::printf("| speed (px/frame) | sigma 1 px | sigma 2 px | sigma 4 px |\n|---|---|---|---|\n");
    for (const double s : speeds) {
        if (s == 0)
            continue;
        std::printf("| %g |", s);
        for (const double sg : sigmas) {
            const McResult r = run_mc(-s, sg, 900 + std::uint64_t(s * 10) + std::uint64_t(sg));
            if (r.flagged == 0)
                std::printf(" 0 / - / - |");
            else
                std::printf(" %.3f / %.2f / %.2f |", r.flagged, r.median_s, r.p95_s);
        }
        std::printf("\n");
    }
    std::printf("\n");
}

// ---- F. Cost per frame --------------------------------------------------------------------------------------------
static void section_f() {
    using clock = std::chrono::steady_clock;
    Rng                              g(3);
    std::normal_distribution<double> n(0, 2);
    constexpr int                    lanes = 20, frames = 20000;
    ByteTracker                      tr;
    WrongWayDetector                 ww;
    double                           t_track = 0, t_ww = 0;
    std::vector<Detection>           dets;
    for (int f = 0; f < frames; ++f) {
        dets.clear();
        for (int k = 0; k < lanes; ++k)  // 20 vehicles in separate lanes, wrapping around a 1000 px road
            dets.push_back({{float(std::fmod(37.0 * k + 6.0 * f, 1000.0) + n(g)), float(50 * k + n(g)), 60, 40},
                            0.9f});
        const auto t0 = clock::now();
        tr.update(dets);
        const auto t1 = clock::now();
        (void)ww.analyze(tr.tracks);
        const auto t2 = clock::now();
        t_track += std::chrono::duration<double, std::micro>(t1 - t0).count();
        t_ww += std::chrono::duration<double, std::micro>(t2 - t1).count();
    }
    std::printf("## F. CPU cost per frame, 20 tracked vehicles (%d frames; timing, not reproducible to the us)\n\n",
                frames);
    std::printf("| stage | mean per frame |\n|---|---|\n");
    std::printf("| ByteTracker::update | %.1f us |\n| WrongWayDetector::analyze | %.1f us |\n\n", t_track / frames,
                t_ww / frames);
}

int main() {
    section_a();
    section_b();
    section_c();
    section_d();
    section_e();
    section_f();
}
