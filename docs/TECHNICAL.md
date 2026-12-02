# wrongway-denm: technical description

How the pipeline turns roadside video into wrong-way events, why each stage is built the way it is, what it
guarantees, and where it breaks. Every equation names the lines that implement it. Every number marked
**measured** is printed by [analysis/analysis.cpp](analysis/analysis.cpp) (section letter given), which runs the real
headers with fixed seeds, or comes from a demo run that is named. Random sections are quoted from a GCC 11 build. A
second build with MSVC draws different samples (the `<random>` distributions are implementation-defined), so it serves
as an independent replication, reported where it changes a conclusion.

**Contents**

1. [Problem](#1-problem)
2. [System overview](#2-system-overview)
3. [Detection](#3-detection)
4. [Boxes and IoU](#4-boxes-and-iou)
5. [State estimation: the Kalman filter](#5-state-estimation-the-kalman-filter)
6. [Data association: the assignment problem](#6-data-association-the-assignment-problem)
7. [ByteTrack](#7-bytetrack)
8. [The wrong-way decision](#8-the-wrong-way-decision)
9. [Real time and concurrency](#9-real-time-and-concurrency)
10. [Performance budget](#10-performance-budget)
11. [Verification](#11-verification)
12. [Known limitations and deviations](#12-known-limitations-and-deviations)
13. [Roadmap: M4 DENM and M5 CARLA](#13-roadmap-m4-denm-and-m5-carla)
14. [References](#14-references)

---

## 1. Problem

**Input.** Video from a fixed roadside camera (a file, an RTSP/HLS stream or a local camera). There is no
calibration, no lane map and no labels.

**Output.** For every vehicle moving against the legal direction of traffic, one event carrying its track id,
image position and image velocity. Today that event is the end of the pipeline (M3). Milestone M4 turns it into an
ETSI DENM broadcast so vehicles downstream are warned before they can see the offender.

**What "good" means**, in decreasing order of importance for a safety warning:

| Property | Why | Where it is set |
|---|---|---|
| Few false alarms | A warning that cries wolf gets ignored or disabled | speed gate, angle threshold, persistence (§8) |
| Low latency | At 130 km/h a vehicle covers 36 m per second | `n_init`, `persist_frames`, buffering (§8.3, §9) |
| Real time | The decision must keep up with the camera | detector cost dominates (§10) |
| Stable identities | Every identity switch restarts the evidence count | tracker (§5 to §7) |

**Coordinates and notation.** Image pixels, $`x`$ to the right, $`y`$ down. Time is the frame index $`k`$; one frame lasts
$`\Delta t = 1/\text{fps}`$ (40 ms on UA-DETRAC). Velocities are in pixels per frame unless stated otherwise. A box
is $`(x, y, w, h)`$, meaning top-left corner and size, or $`(c_x, c_y, a, h)`$, meaning centre, aspect ratio $`a = w/h`$
and height.

---

## 2. System overview

![Pipeline](01_pipeline_overview.svg)

| Stage | File | Input → output | Cost per frame (measured) |
|---|---|---|---|
| Input | `frame_grabber.hpp`, `bounded_queue.hpp` | source → `cv::Mat` | negligible for files |
| Detection (M1) | `detector.hpp` | frame → boxes with scores ≥ 0.1 | TensorRT fp16: 4.8 ms per 640×640 pass; CPU: 51 ms (README) |
| Tracking (M2) | `bytetrack.hpp`, `assignment.hpp`, `kalman.hpp` | boxes → tracks with ids and velocities | 35 µs for 20 vehicles (**measured**, F) |
| Wrong-way (M3) | `wrongway.hpp` | tracks → events | 0.8 µs (**measured**, F) |
| V2X (M4) | planned | events → DENM over UDP | n/a |

The core (math, geometry, association, tracking, analysis) is header-only C++20 with no third-party dependency.
That is what makes every algorithm unit-testable and lets [analysis.cpp](analysis/analysis.cpp) run it in
isolation. Only detection, input and the demos touch OpenCV and ONNX Runtime. The type-level view is in
[02_classes.svg](02_classes.svg) and one frame end to end is in
[03_sequence_frame_to_denm.svg](03_sequence_frame_to_denm.svg).

> The wrong-way analyzer runs in `track_demo --wrongway` (§8.7, §8.8), with one detector per zone of the image.
> Turning its events into DENMs is M4.

---

## 3. Detection

`DetectorYOLOv5` (`detector.hpp`) runs a YOLOv5n model exported to ONNX on ONNX Runtime, and keeps vehicles only.

### 3.1 What the network outputs

For a 640×640 input, YOLOv5 predicts at strides 8, 16 and 32, with 3 anchors per cell:

```math
N = 3\,(80^2 + 40^2 + 20^2) = 3 \times 8400 = 25200 \text{ candidate rows,}
```

each $`[c_x, c_y, w, h, p_\text{obj}, p_0, \dots, p_{79}]`$ in input pixels (the `[1, 25200, 85]` tensor checked at
`detector.hpp:137-139`). The confidence of a row is

```math
s = p_\text{obj} \cdot \max_c p_c ,
```

and its class is the argmax (`detector.hpp:151-157`). Rows are rejected when $`p_\text{obj}`$ is below the threshold
*before* the 80 class scores are scanned. This is exact, not a heuristic: $`\max_c p_c \le 1 \Rightarrow s \le p_\text{obj}`$, so a row that fails on objectness cannot pass on $`s`$. Only COCO classes car (2), motorcycle (3),
bus (5) and truck (7) are kept.

### 3.2 Preprocessing and the cost of not letterboxing

Each input region is resized straight to 640×640 (`detector.hpp:105-110`), with no letterbox. On a 960×540 frame
the two axes are scaled differently, $`s_x = 640/960 = 0.667`$ and $`s_y = 640/540 = 1.185`$, so the network sees
vehicles squeezed horizontally to $`s_x/s_y = 0.56`$ of their true aspect ratio. Boxes are mapped back by the exact
inverse of the resize, so geometry is not biased. The distortion only costs recall, because YOLOv5 was trained on
undistorted images. The `int()` truncations at `detector.hpp:160-161` bias boxes by at most one pixel, which is
negligible next to detector jitter.

### 3.3 Two overlapping strips

![Two-strip detection](figures/split_strips.svg)

Far vehicles are small, and small objects are where YOLOv5n fails first. With `split = true` (the default), the frame
is processed as two strips $`[0, \tfrac35 w)`$ and $`[\tfrac25 w, w)`$ that overlap by $`w/5`$
(`detector.hpp:59-61`). Each strip is resized to 640×640 on its own, so the horizontal scale becomes
$`640/576 = 1.11`$ instead of $`0.667`$:

- **Resolution.** Every vehicle gets $`\tfrac{1.11}{0.667} = \tfrac53 \approx 1.67`$ times more model pixels
  horizontally, at the price of a second forward pass.
- **Aspect.** The strip's distortion is $`1.11/1.185 = 0.94`$ instead of $`0.56`$, so the strips are close to
  undistorted, a side benefit.
- **Measured effect** (offline study, yolov5n, DETRAC, quoted in `detector.hpp:54-56`; the analysis script is
  not part of this repository): recall on vehicles 16 to 24 model pixels across rose from 65 % to 94 %, and over all
  sizes from 81 % to 95 %. *Methodology caveat:* the study had no ground truth. Its "truth" was the confident
  detections of a larger reference model on the untouched frame, so these are recall figures relative to that
  model, not absolute recall.

**Seam rule.** A box within $`m`$ = 2 model pixels of an *inner* seam ($`m = 2 \cdot 576/640 = 1.8`$ frame pixels) is
dropped from that strip (`detector.hpp:69-77`), because the vehicle is cut there and the other strip sees it whole.
Duplicates from the overlap are then removed by a second NMS over both strips (`detector.hpp:86`).

**Failure mode, exactly.** Strip A keeps a vehicle spanning $`[x_1, x_2]`$ iff $`x_2 < \tfrac35 w - m`$; strip B keeps
it iff $`x_1 > \tfrac25 w + m`$. The vehicle is lost by both iff it covers the whole band
$`[\tfrac25 w + m,\ \tfrac35 w - m]`$, which needs a width of at least $`w/5 - 2m = 188`$ px at $`w = 960`$. Near trucks
and buses crossing the image centre can reach that. The documented upgrade (`detector.hpp:72-73`) is a third,
whole-frame pass.

### 3.4 Non-maximum suppression

`cv::dnn::NMSBoxes` is greedy and **class-agnostic**: a car box and a truck box with IoU > 0.45 suppress each other.
For a vehicle detector that is intended, because one vehicle often gets two class hypotheses.

### 3.5 Execution provider and numerics

`pick_provider` (`detector.hpp:179-206`) appends TensorRT (fp16, engine cached in `assets/trt_cache/`), then CUDA,
then falls back to CPU. Each failure is caught and logged, so the binary runs anywhere. fp16 and a different ONNX
Runtime version change the scores of borderline boxes slightly. That is why the same video gives 361 confirmed
tracks with TensorRT on Windows and 363 with the Linux CPU build (README, *Expected result*), while tracks per frame
(17.1) do not move.

---

## 4. Boxes and IoU

`box.hpp`. The detector speaks top-left/size; the Kalman filter speaks $`(c_x, c_y, a, h)`$, because centre motion is
smooth while corners also move when the box changes size. The conversions `to_xyah` and `from_xyah` are exact
inverses (`tests/test_box.cpp`).

**Intersection over union** (`box.hpp:26-33`):

```math
\mathrm{IoU}(A,B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A\cap B|}{|A| + |B| - |A \cap B|} \in [0, 1].
```

It is symmetric and scale-invariant: it compares boxes relative to their own size, which suits a scene where
vehicles range from 15 to 300 px. Its complement $`d_J = 1 - \mathrm{IoU}`$ is the Jaccard distance, a true
metric (it satisfies the triangle inequality [Kosub 2019]). It is the association cost in §6.

**What the gate means geometrically.** The tracker accepts a pair when $`1 - \mathrm{IoU} < 0.8`$, i.e.
$`\mathrm{IoU} > 0.2`$. For two boxes of equal size $`w \times h`$ offset by $`(d_x, d_y)`$, with
$`\rho = (1 - d_x/w)(1 - d_y/h)`$,

```math
\mathrm{IoU} = \frac{\rho}{2 - \rho} > 0.2 \iff \rho > \tfrac13 .
```

With a purely horizontal offset that is $`d_x < \tfrac23 w`$. So **a track keeps its detection as long as the Kalman
prediction is off by less than two thirds of the box width.** IoU is compared with the *predicted* box, not the last
one, so this tolerance bounds the prediction error, not the motion. A small far vehicle moving faster than its own
width per frame is still matched, provided its velocity estimate is good (§5.5).

The weakness: IoU is exactly 0 for any two disjoint boxes, so it carries no notion of "nearly matched". When a
prediction misses entirely, the track is lost and a new id is born. That happens at low frame rate or under sudden
acceleration.

---

## 5. State estimation: the Kalman filter

`kalman.hpp` (generic filter), `bytetrack.hpp:11-25` (the box model).

### 5.1 Model

Each track carries a state and a covariance:

```math
\mathbf x = [c_x,\ c_y,\ a,\ h,\ \dot c_x,\ \dot c_y,\ \dot a,\ \dot h]^\top \in \mathbb R^8,
\qquad \mathbf z = [c_x,\ c_y,\ a,\ h]^\top \in \mathbb R^4 .
```

It is a constant-velocity model with additive Gaussian noise:

```math
\mathbf x_{k} = F\,\mathbf x_{k-1} + \mathbf w_k,\quad \mathbf w_k \sim \mathcal N(0, Q), \qquad
\mathbf z_k = H\,\mathbf x_k + \mathbf v_k,\quad \mathbf v_k \sim \mathcal N(0, R),
```

```math
F = \begin{bmatrix} I_4 & \Delta t\, I_4 \\ 0 & I_4 \end{bmatrix},\quad
H = \begin{bmatrix} I_4 & 0 \end{bmatrix},\quad
Q = q\,I_8,\quad R = r\,I_4,\quad P_0 = 1000\, I_8 ,
```

with $`\Delta t = 1`$ frame, $`q = 1`$ and $`r = 10`$ (`ByteTrackParams`, `bytetrack.hpp:87`). A new track starts at
$`\mathbf x_0 = [\mathbf z_0, \mathbf 0]`$: the first detection, zero velocity, and a prior so wide ($`P_0 = 1000`$,
i.e. a 31 px standard deviation) that the first measurements override it.

### 5.2 Predict and update

These are the standard equations [Kalman 1960], implemented literally in `kalman.hpp:17-27`:

```math
\begin{aligned}
\text{predict:}\quad & \hat{\mathbf x}^- = F \hat{\mathbf x}, \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & \mathbf y = \mathbf z - H\hat{\mathbf x}^-, \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& \hat{\mathbf x} = \hat{\mathbf x}^- + K \mathbf y, \qquad P = (I - K H)\, P^- .
\end{aligned}
```

**Why it works.** If the prior is $`\mathcal N(\hat{\mathbf x}^-, P^-)`$ and the model holds, then
$`(\mathbf x, \mathbf z)`$ is jointly Gaussian, and the update is exactly the conditional mean and covariance of
$`\mathbf x`$ given $`\mathbf z`$. Among all linear estimators it minimises the expected squared error, which is
equivalent to choosing $`K`$ to minimise $`\mathrm{tr} P`$. The innovation $`\mathbf y`$ is what the measurement
says that the prediction did not, and $`K`$ weights it by the ratio of prediction uncertainty to total uncertainty.

### 5.3 Two structural facts about this particular model

**(a) It is four identical, independent filters.** Reorder the state as $`(c_x, \dot c_x), (c_y, \dot c_y), (a, \dot a), (h, \dot h)`$. Then $`F`$, $`H`$, $`Q`$, $`R`$ and $`P_0`$ are all block-diagonal with the *same* 2×2 (or 1×1)
block, so the recursion never couples the blocks. The 8-state filter is four copies of one 2-state filter, each with
the same gain. Measured: the cross-gain $`K[c_y, c_x]`$ is exactly 0 (C).

**(b) Only $`q/r`$ matters.** Scale $`Q`$, $`R`$ and $`P_0`$ by $`\lambda > 0`$. By induction every $`P^-`$ and $`S`$ scale by
$`\lambda`$, so $`K = \lambda P^- H^\top (\lambda S)^{-1}`$ is unchanged. The estimates therefore depend on $`q/r = 0.1`$ only, not on $`q`$ and $`r`$ separately. The covariances themselves are only meaningful in pixels if $`r`$ really is
the measurement variance in px² (here, a 3.2 px measurement standard deviation).

Together, (a) and (b) say that in steady state the tracker behaves as an **α-β filter** [Bar-Shalom et al. 2001]
applied to each of $`c_x, c_y, a, h`$:

| Steady state, $`q = 1`$, $`r = 10`$ (**measured**, C) | value |
|---|---|
| position gain $`\alpha = K[c_x, c_x]`$ | 0.578 |
| velocity gain $`\beta = K[\dot c_x, c_x]`$ (per frame) | 0.205 |
| velocity noise gain: $`\mathrm{std}(\hat{\dot c}_x) / \sigma_z`$ | 0.235 per frame |
| position noise gain: $`\mathrm{std}(\hat c_x) / \sigma_z`$ | 0.688 |

The noise gains are computed from the impulse response of the steady-state filter, so they hold for white
measurement noise of any standard deviation $`\sigma_z`$. With a typical 2 px box jitter, the velocity estimate
jitters by about $`0.235 \times 2 = 0.47`$ px/frame. That number drives the wrong-way false-alarm analysis in §8.4.

### 5.4 Where this model deviates from the reference

DeepSORT and ByteTrack [Wojke et al. 2017, Zhang et al. 2022] use the same state, but make the noise standard
deviations **proportional to the box height** (weights 1/20 for position and 1/160 for velocity, with tiny values for
the aspect ratio). This project uses constant $`q`$ and $`r`$ in pixels for all eight components. Consequences:

1. Near (large) and far (small) vehicles get the same smoothing in pixels, so far vehicles are relatively noisier.
2. The aspect ratio, a dimensionless number near 1.5, gets the same $`q/r`$ as positions in pixels. By fact (b) its
   estimates are still smoothed sensibly (same α, β), but its covariance entries are meaningless.
3. Neither matters today because **no code reads $`P`$**: gating is by IoU, not Mahalanobis distance. It becomes a
   real defect as soon as something consumes the uncertainty, such as Mahalanobis gating or an uncertainty-aware
   wrong-way test. Height-scaled noise is the fix.

$`Q = qI`$ also adds independent noise to position and velocity, where the textbook discretised
white-noise-acceleration model correlates them. Treat it as a tuning knob, not a physical model.

### 5.5 How fast a new track learns its velocity

Wrong-way decisions read the velocity, so its transient matters. Noiseless detections of a vehicle moving at −5
px/frame (**measured**, D):

| frame | detections | state | $`\hat{\dot c}_x`$ | error |
|---|---|---|---|---|
| 0 | 1 | Tentative | 0.000 | 100 % |
| 1 | 2 | Tentative | −2.486 | 50 % |
| 2 | 3 | **Tracked** | −4.902 | **2.0 %** |
| 3 | 4 | Tracked | −4.974 | 0.5 % |
| 6 | 7 | Tracked | −4.999 | 0.0 % |

Because $`P_0 = 1000 \gg r = 10`$, the first two measurements almost fully determine position and velocity, close to
a finite difference. The velocity is within 2 % by the third detection, **the same frame at which `n_init = 3`
confirms the track**. A track is never judged by the wrong-way analyzer (which only reads `Tracked` tracks) with a
velocity that is still converging. The two parameters are consistent by construction.

### 5.6 Numerics

- $`S`$ is 4×4 and symmetric positive definite whenever $`R \succ 0`$ (it is $`H P^- H^\top + R`$ with $`P^- \succeq 0`$),
  so it is always invertible. `inverse_of` (`mat.hpp:70-108`) uses Gauss-Jordan elimination with partial
  pivoting and throws if a pivot falls below $`10^{-12}`$, which this model cannot reach. A Cholesky solve would exploit
  symmetry and be cheaper; at 4×4 it does not matter.
- The covariance update uses the short form $`(I - KH)P^-`$, which can drift from symmetry under round-off. The
  Joseph form $`(I-KH)P^-(I-KH)^\top + K R K^\top`$ is the robust alternative. With doubles, 8×8 matrices and tracks
  that live seconds, the drift is negligible.

---

## 6. Data association: the assignment problem

`assignment.hpp`. Each frame, $`R`$ predicted tracks must be paired with $`C`$ detections, at most one to one, at minimum
total cost $`c_{ij} = 1 - \mathrm{IoU}(\text{track}_i, \text{det}_j)`$.

### 6.1 Formulation

For the square case:

```math
\min_{x}\ \sum_{i,j} c_{ij} x_{ij}
\quad\text{s.t.}\quad \sum_j x_{ij} = 1\ \forall i,\qquad \sum_i x_{ij} = 1\ \forall j,\qquad x_{ij} \in \{0,1\}.
```

The constraint matrix is the incidence matrix of a bipartite graph, which is totally unimodular. So the LP
relaxation ($`x_{ij} \ge 0`$) already has an integral optimum, and LP duality applies:

```math
\max_{u, v}\ \sum_i u_i + \sum_j v_j \quad\text{s.t.}\quad u_i + v_j \le c_{ij} .
```

By complementary slackness, a perfect matching that uses only *tight* edges ($`u_i + v_j = c_{ij}`$) under feasible
potentials is optimal.

### 6.2 The algorithm

`hungarian_square` (`assignment.hpp:52-112`) is the Kuhn-Munkres method in its shortest-augmenting-path form with
potentials [Kuhn 1955, Munkres 1957, Jonker & Volgenant 1987]. It adds rows one at a time. For each new row it runs
a Dijkstra-like search over columns using the *reduced costs* $`\bar c_{ij} = c_{ij} - u_i - v_j \ge 0`$
(`min_reduced`, `assignment.hpp:74-86`). Each step shifts the potentials by the smallest reduced cost $`\delta`$
(`assignment.hpp:88-95`). That keeps every $`\bar c_{ij} \ge 0`$ (dual feasibility) and makes one more edge tight.
When the search reaches a free column, the path is flipped (`assignment.hpp:100-104`). The matching then has one
more row, and every matched edge is still tight.

**Cost.** Each of $`n`$ phases runs at most $`n`$ relaxation steps of $`O(n)`$, so $`O(n^3)`$ in total.

**Rectangular inputs** are padded to $`n = \max(R, C)`$ with a constant $`\text{BIG} = 10^9`$ (`assignment.hpp:137-144`).
Exactly $`|R - C|`$ padded cells must be used whatever the matching, so their total cost is constant and the optimum
on the real block is unchanged. With real costs in $`[0, 1]`$, doubles keep about $`10^{-7}`$ absolute precision next
to $`n \cdot 10^9`$, which is ample.

**Measured** (A): on 20,000 random matrices from 1×1 to 7×7, rectangular included, the result equals the
exhaustive optimum in every case (worst excess cost 0).

### 6.3 Gating inside the solve (a bug found and fixed by this analysis)

A pair with $`c_{ij} \ge L`$ ($`L`$ = `match_thresh` = 0.8, i.e. IoU ≤ 0.2) must not be matched. Its row and column are
reported unmatched instead. There are two ways to do this, and they give different answers.

**The correct objective** is the one optimised by `lap.lapjv(cost_limit = L)` in the reference ByteTrack. It
charges $`L/2`$ for every unmatched row and every unmatched column, so over partial matchings $`M`$ restricted to pairs
with $`c_{ij} < L`$ it maximises

```math
G(M) = \sum_{(i,j)\in M} (L - c_{ij}) .
```

Leaving a pair unmatched costs $`L`$, so a pair is worth matching iff $`c_{ij} < L`$.

**Proposition.** Let $`c' = \min(c, L)`$ elementwise. Any min-cost perfect matching $`\pi^\ast`$ of $`c'`$, with the pairs
where $`c \ge L`$ removed, maximises $`G`$.

*Proof.* For any perfect matching $`\pi`$, let $`M(\pi)`$ be its pairs with $`c < L`$. Then
$`\sum_i c'_{i\pi(i)} = \sum_{M(\pi)} c + L\,(n - |M(\pi)|) = nL - G(M(\pi))`$. Conversely, any admissible $`M`$ extends
to a perfect $`\pi`$ whose extra pairs cost at most $`L`$ under $`c'`$, so
$`\sum c'_\pi \le nL - G(M)`$. Hence $`\min_\pi \sum c'_\pi = nL - \max_M G(M)`$, and the minimiser yields a maximiser. ∎

**The implementation** follows the proposition: it clamps every cost to $`L`$ while building the padded matrix
(`assignment.hpp:144`), solves, and then reports the pairs with $`c \ge L`$ as unmatched (`assignment.hpp:152`).

**The bug it replaced.** The first version solved the *unclamped* problem and only then dropped the pairs above the
gate. An inadmissible pair can then steer the solver. With $`L = 0.8`$ and

```math
c = \begin{bmatrix} 0.00 & 0.45 \\ 0.45 & 1.00 \end{bmatrix}
```

the unclamped optimum is the anti-diagonal (total 0.90 < 1.00), so the old code swapped two identities at IoU 0.55. The
gated optimum keeps the **perfect** match track 0 ↔ det 0 (IoU = 1) and leaves track 1 and det 1 unmatched.
**Measured** (B):

| | gain $`G`$ |
|---|---|
| gate after the solve (old code) | 0.70 (track0↔det1, track1↔det0) |
| `linear_assignment`, gate inside | 0.80 (track0↔det0) |
| exhaustive optimum | 0.80 |

Over 49,879 synthetic dense-traffic scenes (2 to 6 overlapping vehicles, 15 % missed detections, 30 % clutter), the
old code landed below the gated optimum in **1.20 %** of scenes (MSVC replication: 1.11 %). The current
`linear_assignment` reaches it in **all** of them, in both runs. `analysis.cpp` keeps the old behaviour as
`gate_after_solve` so this comparison stays reproducible, and `tests/test_assign.cpp` pins the counterexample. That
test fails on the old line and passes on the fix.

**Effect on real footage.** On `detrac_MVI_40241.mp4` the fix changes one association decision. With TensorRT
(deterministic: three runs gave identical output), confirmed tracks go 360 → 361 and tracks shorter than 10 frames
13 → 14; median life (117 frames) and tracks per frame (17.1) are unchanged. The Linux CPU build, whose boxes differ
slightly (§3.5), gives exactly the same result as before (363 tracks). The situation the fix addresses is rare on
this clip, as the 1.2 % figure suggests. The proxy metrics cannot say whether that one decision got better. Only
ground truth can (§11.3), which is why the argument for the fix rests on the proof and the controlled measurement,
not on this run.

---

## 7. ByteTrack

`bytetrack.hpp:94-163`, after [Zhang et al. 2022].

### 7.1 The idea

Detector confidence drops when a vehicle is partly occluded or motion-blurred, which is exactly when a tracker needs
the detection most. There are two naive policies. Discarding low-score boxes loses tracks during occlusions.
Treating them like any other box lets clutter start false tracks. ByteTrack separates the two uses:

- **high-confidence** detections (score ≥ 0.5) may match any track and may **start** tracks;
- **low-confidence** detections (0.1 ≤ score < 0.5) may only **continue** an already confirmed track that found
  nothing better.

### 7.2 One update, step by step

1. Predict every track forward one frame (`bytetrack.hpp:100-101`).
2. Split detections by score (`bytetrack.hpp:140-149`).
3. **Stage 1.** Every track (Tentative, Tracked or Lost) against high detections, with cost $`1 - \mathrm{IoU}`$
   and gate 0.8 (`bytetrack.hpp:107-109`). Matched tracks get a Kalman update.
4. **Stage 2.** *Tracked* tracks left over from stage 1 against low detections, with the same cost and gate
   (`bytetrack.hpp:112-120`). Tracked tracks still unmatched become **Lost** (`bytetrack.hpp:121-122`).
5. **Births.** High detections left over from stage 1 start new Tentative tracks (`bytetrack.hpp:125-126`).
6. **Deaths.** Remove Lost tracks unmatched for more than `max_time_lost` frames, and Tentative tracks that missed
   this frame (`bytetrack.hpp:130-133`).

### 7.3 Track lifecycle

![State machines](04_track_and_wrongway_states.svg)

| State | Enters when | Leaves when |
|---|---|---|
| Tentative | a high detection matches nothing | confirmed after `n_init` = 3 hits; **deleted at the first miss** |
| Tracked | confirmed, or a Lost track re-matched | unmatched in both stages → Lost |
| Lost | Tracked and unmatched | re-matched in stage 1 → Tracked; deleted after 30 frames (1.2 s at 25 fps) |

Two choices here are deliberate:

- **A Tentative track dies at its first miss.** Otherwise it would wait at its birth spot and be "confirmed" by
  unrelated vehicles passing later (`tests/test_bytetrack.cpp`, `unconfirmed_expires`).
- **Lost tracks coast.** They keep being predicted at constant velocity, so a vehicle that reappears after an
  occlusion is matched where it should now be, not where it vanished. Lost tracks take part in stage 1 only, so a
  low-confidence box can continue a track but cannot resurrect one.

### 7.4 Parameters

| Parameter | Value | Unit | Meaning |
|---|---|---|---|
| `high_thresh` | 0.5 | score | stage-1 detections and births |
| `low_thresh` | 0.1 | score | lower bound of stage-2 detections (the detector is run at 0.1 for this reason, `track_demo.cpp:184`) |
| `match_thresh` | 0.8 | $`1-\mathrm{IoU}`$ | gate: IoU must exceed 0.2 (§4) |
| `n_init` | 3 | frames | hits to confirm; matches the velocity transient (§5.5) |
| `max_time_lost` | 30 | frames | coasting horizon |
| `q`, `r` | 1, 10 | px² | only $`q/r`$ matters (§5.3) |

### 7.5 Deviations from the reference implementation

Compared with the reference `byte_tracker.py`: (i) stage 2 reuses the 0.8 gate, where the reference is stricter
(IoU > 0.5); (ii) unconfirmed tracks are matched in stage 1 together with confirmed ones, instead of in a separate
third step; (iii) births use `high_thresh` directly, where the reference demands a margin above it; (iv) there is no
removal of duplicate tracks between the Tracked and Lost sets. Gating now matches the reference objective (§6.3). Each is a small, local change if measurement on annotated data (§11.3) shows it matters.

---

## 8. The wrong-way decision

`wrongway.hpp`.

### 8.1 The criterion

![Wrong-way criterion](figures/wrongway_criterion.svg)

Let $`\mathbf v`$ be a track's Kalman centre velocity and $`\hat{\mathbf f} = \mathbf f / \lVert\mathbf f\rVert`$ the
unit expected flow (normalised at `wrongway.hpp:57-60`). A frame is **opposing** iff

```math
\lVert\mathbf v\rVert \ge v_\text{min} \quad\text{and}\quad \cos\theta = \frac{\mathbf v \cdot \hat{\mathbf f}}{\lVert\mathbf v\rVert} < \cos\theta_0 ,
```

with $`v_\text{min}`$ = 2 px/frame and $`\theta_0`$ = 120° (`wrongway.hpp:74-79`). Geometrically, the velocity must lie
outside the disk of radius $`v_\text{min}`$ and inside the cone of half-angle $`180° - \theta_0 = 60°`$ around
$`-\hat{\mathbf f}`$.

- **Speed gate.** The direction of a near-zero vector is pure noise (§8.4), so slow tracks are not judged at all.
  Their counter is reset.
- **Angle margin.** $`\theta_0 = 120°`$, not 90°, so a vehicle changing lanes or turning across the flow is not
  "opposing". It has to be pointing at least 60° *into* the oncoming direction.

### 8.2 Persistence

Per track id there is a counter $`n`$, updated on every frame where the track is Tracked:

```math
n_k = \begin{cases} n_{k-1} + 1 & \text{opposing} \\ 0 & \text{otherwise} \end{cases}
```

An event fires on the first frame where $`n_k \ge N`$, with $`N`$ = `persist_frames` = 5 (`wrongway.hpp:79-81`).
Each id fires at most once (`flagged_`). Frames where the track is Tentative or Lost, or was updated by a
low-confidence detection (score < 0.5, see §8.7), are skipped, so **the counter is kept, not reset**: a short
occlusion does not break a streak, and a wrong low-score match cannot build one (`wrongway.hpp:68`). Bookkeeping
is erased when the track disappears (`wrongway.hpp:85-86`).

### 8.3 Latency, in closed form

Count frames from the first detection ($`k = 0`$). The track is confirmed at $`k = n_\text{init} - 1`$, the analyzer
judges it from then on, and it needs $`N`$ consecutive opposing frames. The earliest event is therefore at

```math
k^\ast = (n_\text{init} - 1) + (N - 1) = 2 + 4 = 6 \text{ frames} = 0.24 \text{ s at 25 fps},
```

provided the velocity estimate already passes the speed gate at confirmation. By §5.5 it is at 98 % of its true value
there, so this holds whenever the true speed is above about $`v_\text{min}/0.98 \approx 2.05`$ px/frame. At 130 km/h,
0.24 s is 8.7 m of travel.

### 8.4 False alarms: why a model is not enough

Take a **stopped** vehicle with box jitter $`\sigma_z`$ per frame. By §5.3 its velocity estimate is approximately
$`\mathcal N(0, \sigma_v^2 I)`$ with $`\sigma_v = 0.235\,\sigma_z`$. The speed is then Rayleigh-distributed and the
direction uniform, so the per-frame probability of an opposing frame is

```math
p = P(\lVert\mathbf v\rVert \ge v_\text{min}) \cdot \frac{2 \cdot 60°}{360°} = \tfrac13\, e^{-v_\text{min}^2 / 2\sigma_v^2} .
```

At $`\sigma_z = 4`$ px: $`\sigma_v = 0.94`$, $`p = 0.035`$. If frames were independent, a 5-frame streak would occur with
probability $`p^5 \approx 5 \times 10^{-8}`$ per frame, about $`1.2 \times 10^{-5}`$ over a 10 s track. The Monte Carlo
below **measures 1 in 1,000** (GCC) and **6 in 1,000** (MSVC replication). Pooled, that is 7 in 2,000 = 0.35 %, with a
95 % Clopper-Pearson interval of 0.14 % to 0.72 %: **about 285 times the independence estimate**, and even the lower
bound is over 100 times above it. The independence assumption fails because the α-β velocity estimate is strongly
autocorrelated: its memory, about $`1/\beta \approx 5`$ frames, is the same length as the streak it is supposed to
break. This is why the parameters below are checked by simulation and not by the formula.

**What 0.35 % means on a road.** A jam of 20 stopped vehicles is 12,000 track-seconds per 10 minutes, or 1,200
ten-second windows, so at 4 px of jitter that is about **four false events per 10 minutes**. At 2 px jitter none were
observed in 2,000 runs. Box jitter on stationary traffic is therefore a parameter to measure on real footage before
trusting the defaults. The structural fixes are a world-space speed gate (§8.6), and a test on *net displacement* over
the persistence window instead of on instantaneous velocity, since noise does not accumulate displacement in one
direction.

### 8.5 Monte Carlo of the real tracker and analyzer

**Setup** (E): one vehicle per run, detected on every frame with score 0.9, constant velocity along $`x`$, centre and
size jittered by $`\mathcal N(0, \sigma^2)`$ independently per frame. The real `ByteTracker` and `WrongWayDetector` run
with default parameters and expected flow $`+x`$. Each cell is 1,000 runs of 250 frames (10 s at 25 fps).

**False alarms**: vehicles moving *with* the flow, or stopped, as the fraction of runs ever flagged:

| speed (px/frame) | σ = 1 px | σ = 2 px | σ = 4 px |
|---|---|---|---|
| 0 (stopped) | 0 | 0 | 0.001 (MSVC: 0.006) |
| 0.5 | 0 | 0 | 0.001 (MSVC: 0) |
| 1, 2, 3, 5, 10, 20 | 0 | 0 | 0 |

**Detection**: vehicles moving *against* the flow, as fraction flagged / median latency / 95th-percentile latency
(seconds from the first detection):

| speed (px/frame) | σ = 1 px | σ = 2 px | σ = 4 px |
|---|---|---|---|
| 0.5 | 0 | 0 | 0.017 / 4.40 / 9.48 |
| 1 | 0 | 0.002 / 0.24 / 0.24 | 0.203 / 3.52 / 9.36 |
| 2 | 1.000 / 0.92 / 3.20 | 1.000 / 0.80 / 2.68 | 1.000 / 0.68 / 2.28 |
| 3 | 1.000 / 0.24 / 0.32 | 1.000 / 0.24 / 0.40 | 1.000 / 0.32 / 0.56 |
| 5 | 1.000 / 0.24 / 0.24 | 1.000 / 0.24 / 0.28 | 1.000 / 0.24 / 0.32 |
| 10 | 1.000 / 0.24 / 0.24 | 1.000 / 0.24 / 0.24 | 1.000 / 0.24 / 0.28 |
| 20 | 1.000 / 0.24 / 0.24 | 1.000 / 0.24 / 0.24 | 1.000 / 0.24 / 0.24 |

**Reading.**

- Above 3 px/frame the detector is at its closed-form minimum of 0.24 s (§8.3) and fires on every run.
- **At $`v_\text{min}`$ (2 px/frame)** the speed estimate straddles the gate, so latency grows to around 1 s with a
  long tail. More jitter flags *sooner* here, because noise pushes the estimate over the gate more often.
- **Below 1 px/frame a wrong-way vehicle is not reported**, by design: the gate trades these for false alarms on
  stationary traffic, which stay rare but not negligible at 4 px jitter (§8.4).
- **Replication.** The MSVC run agrees with this table within sampling noise. The cells built on a handful of events
  (0.5 and 1 px/frame at σ = 4) move the most; their latencies rest on 10 to 230 events and are only indicative.
- **Assumptions**, all optimistic: every frame is detected, jitter is white and Gaussian, there is no identity
  switch, and motion is straight. Real footage violates each one. §11.3 lists what is needed to measure on it.

### 8.6 The pixel-space problem

The decision is made in image pixels. That is the largest limitation of the current analyzer, for two reasons.

**1. Speed in pixels is not speed.** For a pinhole camera looking along the road, a vehicle at depth $`Z`$ moving at
$`V`$ m/s along the road crosses roughly $`f\,V\,Y/Z^2`$ pixels per second, where $`f`$ is the focal length and $`Y`$ the
camera height. It falls off as $`1/Z^2`$, so the same wrong-way driver is "fast" near the camera and "below
$`v_\text{min}`$" far away, exactly where an early warning would be most valuable. §8.5 shows below-gate vehicles are
not reported.

**2. One flow vector does not fit a scene.** Lanes converge towards a vanishing point, so the legal image direction
varies across the frame. Two carriageways flow in opposite directions: on the demo clip, a single
`expected_flow` would flag one entire carriageway.

**Done: zones.** `track_demo --wrongway` takes either one flow or two flows split by a line, and runs one
`WrongWayDetector` per zone on a `std::views::filter` of the tracks (`track_demo.cpp:137-171`). Two half-planes
cover a two-carriageway road (§8.7, §8.8); per-lane polygons are the generalisation.

**Fix (M4).** A ground-plane homography $`\mathbf X \sim \mathcal H\,\mathbf x`$, estimated once from four or more
image-to-map point pairs, maps the box's ground point (bottom centre, `BoxDetection::ground()`) to metres. Then the
speed gate becomes km/h, independent of distance, and $`\mathcal H`$ also provides the WGS-84 `eventPosition` the DENM
needs. The expected direction can also be learned instead of configured: a flow field taken as the median velocity
of tracks per grid cell over a calibration period, which needs no manual annotation. §8.8 measures what the
pixel-space gate costs today: 1.5 s of a visible wrong-way car.

### 8.7 On real footage: a false alarm, diagnosed

`track_demo --wrongway` on the unmodified UA-DETRAC clip (two zones split by the central hedge, each flow the median
direction of its carriageway's traffic) is a false-alarm test: the clip has no wrong-way driver. The first version
flagged **one** of its 361 vehicles, track 7 at frame 73. Its trace, printed by a temporary debug build:

| frame | box (px) | detection score | Kalman velocity (px/frame) |
|---|---|---|---|
| 54 to 68 | 24–28 × 16–21 | 0.11 to 0.46 | ≈ (+1.0, −0.5): legal, away from the camera |
| **69** | **40 × 28** | 0.15 | (−1.34, +1.88) |
| 70 | 44 × 31 | 0.31 | (−1.32, +3.78) |
| 71 | 47 × 31 | 0.19 | (−2.07, +2.67) |
| 72 | 37 × 28 | 0.26 | (−3.30, +1.97) |
| 73 (flagged) | 30 × 25 | 0.31 | (−2.93, +0.96) |
| 74 to 77 | 27 × 23 → 23 × 19 | 0.43 to 0.60 | back to legal |

A small, far car was matched in ByteTrack's second stage to **low-confidence** boxes that were suddenly much larger:
for five frames the detector drew one box around this car and the dark SUV beside it. The box centre jumped, the
Kalman velocity swung against the flow, and the glitch lasted exactly the $`N = 5`$ frames the persistence filter
needs.

**The fix follows from what the second stage is for.** Low-confidence detections may keep a track *alive*, but they
are not *evidence* for a safety alarm. The analyzer judges a frame only if the detection that updated the track
scored at least `min_score` = 0.5, ByteTrack's own high threshold (`wrongway.hpp:34, 68`). Low-confidence frames are
skipped without resetting the counter, like Lost frames, so they neither raise an alarm nor break a real streak
(both pinned in `tests/test_wrongway.cpp`). After the fix the same run flags **0 of 361** vehicles, and the
tracking output is unchanged.

### 8.8 In simulation: a wrong-way driver in CARLA

No public dataset contains a wrong-way driver, so the positive case comes from CARLA 0.10
([scripts/carla_wrongway.py](../scripts/carla_wrongway.py)). The script finds a straight two-way avenue in Town10HD and
mounts a 960×540 camera on a gantry 8 m above it. It runs autopilot traffic for 4 s, then drives a taxi down the inner
lane against the traffic at 40 km/h. The zone line and both flows are not tuned by hand: they are the projection of
the map's lane geometry into the camera. The simulator also gives what real footage cannot, the taxi's true image
position and pixel height on every frame.

Result (TensorRT, seed 7): **one event, the taxi, and none on the legal traffic.** The flagged box is 10 px from the
taxi's true projected centre. The latency against ground truth:

| frame | event | taxi height | true image speed |
|---|---|---|---|
| 100 | enters the view, 80 m away | 9 px | ≈ 0.3 px/frame |
| 193 | 16 px tall, detectable | 16 px | **0.98 px/frame**, below the 2 px/frame gate |
| 231 | crosses the speed gate | 24 px | 2.06 px/frame |
| **249** | **flagged** | 31 px | 3.58 px/frame |

From 231 to 249 (0.72 s) is the filter at work: the Kalman velocity catching up (§5.5) plus the $`N = 5`$ persistence
frames. From 193 to 231 (**1.5 s**) is lost to nothing but the pixel-space speed gate: the taxi is visible and
tracked, but its image motion is too slow to judge, exactly the $`1/Z^2`$ effect of §8.6. That is the strongest
argument for the world-space gate: the taxi's true speed, 40 km/h, is far above any sensible gate in km/h, so it
would be judged much earlier.

---

## 9. Real time and concurrency

`frame_grabber.hpp`, `bounded_queue.hpp`, `latest_slot.hpp`, `track_demo.cpp`.

**Files** are read synchronously in the main thread (`frame_grabber.hpp:43-44`). There is no deadline, so every
frame is processed whatever the speed.

**Live sources** (HLS, RTSP, cameras) deliver in bursts: HLS hands over a whole segment at once. A reader thread
(`frame_grabber.hpp:28-33`) decodes into a `BoundedQueue` sized in seconds of video. At 25 fps that is capacity
$`\lfloor 3 \cdot 25 \rfloor + 1 = 76`$ frames (about 118 MB at 960×540×3 bytes) and a prefill of 50 frames.

- **Backpressure.** `push` blocks when the queue is full (`bounded_queue.hpp:27`), so surplus video stays
  *compressed* inside FFmpeg instead of being decoded and thrown away.
- **Prefill.** `pop` hands nothing out until 2 s are banked (`bounded_queue.hpp:52`), a cushion against the next
  burst.
- **Pacing.** The `Pacer` keeps a drift-free schedule (`next += period`, never `now + period`;
  `track_demo.cpp:84-89`). Playback speed is a proportional controller on queue length, clamped to ±30 %
  (`track_demo.cpp:135-139`), so the buffer settles wherever the source's true rate puts it.
- **Shutdown** is ordered: the destructor closes the queue first (waking a blocked `push`), then `reader_`, declared
  last, is destroyed first and joins while `queue_` and `cap_` still exist (`frame_grabber.hpp:35-38, 66`).

**The trade-off, quantified.** By Little's law [Little 1961], a queue holding $`L`$ items drained at $`\lambda`$ items per
second delays each item by $`W = L / \lambda`$. With 50 frames at 25 fps that is **2 s of added latency**, more than
eight times the 0.24 s decision latency of §8.3. For watching a stream smoothly that is the right choice. For a
roadside safety unit it is not: freshness beats smoothness. `LatestSlot` (`latest_slot.hpp`) is the primitive for
that case. The producer overwrites, the consumer takes the newest, so $`W \le`$ 1 frame and drops are counted. It is
implemented and tested but not yet used. An RSU build should use it.

---

## 10. Performance budget

RTX 4070 Ti SUPER, yolov5n at 640×640, 960×540 input.

| Stage | Cost | Source |
|---|---|---|
| Detector, TensorRT fp16 | 4.8 ms per pass (2 passes per frame with `split`) | README measurement |
| Detector, CPU | 51 ms | README measurement |
| ByteTracker, 20 vehicles | 35 µs | **measured** (F) |
| WrongWayDetector, 20 vehicles | 0.8 µs | **measured** (F) |
| Whole `track_demo` loop, TensorRT, split, writing MP4 | 55 to 60 frames/s processed | `[stats]` lines of an `msvc-release` run on `detrac_MVI_40241.mp4` |

Detection is three orders of magnitude more expensive than everything after it. Optimising the tracker is pointless.
Every gain is in the detector: input size, `split` on or off, a model better suited to small objects, or batching
the two strips into one call.

---

## 11. Verification

### 11.1 Unit tests (CTest, 6 executables, plain `assert`s kept on in Release)

| Test | What it establishes |
|---|---|
| `test_box` | IoU values; `to_xyah`/`from_xyah` round trip; `inverse_of(M)·M = I` with pivoting exercised; Kalman predict moves the centre by the velocity |
| `test_assign` | optimal square case; rectangular padding; gating rejects a forced poor pair; gating inside the solve (the §6.3 counterexample); degenerate 0×C and R×0; `cost_matrix` on vectors and views |
| `test_bytetrack` | stable distinct ids for two objects; stage-2 recovery keeps the id; low scores never start a track; Lost → removed after `max_time_lost`; Tentative dies at its first miss |
| `test_wrongway` | flagged after exactly `persist_frames`, once; with-flow, slow and Tentative tracks never flagged; an interrupted streak restarts from zero; low-confidence frames neither raise an alarm nor break a streak |
| `test_bounded_queue`, `test_latest_slot` | blocking, prefill, close and drop semantics across threads |

### 11.2 Analysis program

[analysis/analysis.cpp](analysis/analysis.cpp) backs every **measured** number in this document: Hungarian vs brute
force (A), gating (B), Kalman steady state (C) and transient (D), wrong-way Monte Carlo (E), and cost (F). Its
seeds are fixed, so the output is reproducible with a given standard library. A, C and D are deterministic and
identical under GCC and MSVC; B and E use implementation-defined `<random>` distributions, so each library gives an
independent replication.

```bash
g++ -std=c++20 -O2 -I src docs/analysis/analysis.cpp -o analysis && ./analysis
```

### 11.3 Not yet verified

- **Tracking accuracy on ground truth.** UA-DETRAC ships XML annotations with track ids. HOTA and IDF1
  [Luiten et al. 2021] on its test split, for example with TrackEval, would replace the proxy metrics printed by
  `track_demo` (confirmed tracks, median life).
- **Wrong-way positives on real footage.** No public dataset has them. The CARLA scenario (§8.8) provides a
  positive with ground truth, and the unmodified UA-DETRAC clip a 361-vehicle false-alarm test (§8.7). One scenario
  and one clip are evidence, not statistics: many seeds, speeds, maps and weather conditions in CARLA, and more
  real clips, are needed before quoting rates.

---

## 12. Known limitations and deviations

| # | Issue | Effect | Fix | Section |
|---|---|---|---|---|
| 1 | Velocity-based test on stopped traffic | ~0.35 % of stopped vehicles per 10 s flagged at 4 px jitter | net-displacement test, world-space gate | §8.4 |
| 2 | Speed gate in px/frame | far wrong-way vehicles below 2 px/frame are never reported; in CARLA it delayed the alarm by 1.5 s | ground-plane homography, gate in km/h | §8.6, §8.8 |
| 3 | Zones are half-planes split by one line | enough for two carriageways, not for junctions or curves | per-lane polygons or a learned flow field | §8.6 |
| 4 | Event fires once, never clears | no DENM repetition or cancellation | lifecycle with hysteresis (diagram 06) | §13 |
| 5 | Fixed-variance Kalman noise | harmless today; wrong once $`P`$ is used | height-scaled noise | §5.4 |
| 6 | Live input buffered 2 s | +2 s glass-to-glass latency | `LatestSlot` for an RSU | §9 |
| 7 | Wide vehicles across the split seams | lost (≥ 188 px at 960 px width) | third whole-frame pass | §3.3 |
| 8 | No letterbox | aspect distortion 0.56 on the whole frame (0.94 per strip) | letterbox | §3.2 |

**Fixed:** gating after the assignment, which gave a worse assignment in 1.1 to 1.2 % of dense scenes (§6.3); a
false alarm on real footage from low-confidence matches (§8.7); the analyzer is now wired into `track_demo` (§2).

---

## 13. Roadmap: M4 DENM and M5 CARLA

### 13.1 M4: from event to DENM

![M4 event lifecycle](06_m4_event_lifecycle.svg)

A Decentralized Environmental Notification Message [ETSI EN 302 637-3] announces an *event* with a lifetime, not a
detection. The analyzer therefore needs a per-track lifecycle instead of today's fire-once flag:

- **Raise** after $`N`$ opposing frames (as today). Create a new `actionID` (`originatingStationID`,
  `sequenceNumber`). Set `causeCode` 14 *wrongWayDriving* [ETSI TS 102 894-2], `stationType` *roadSideUnit*, and
  `eventPosition` in WGS-84 through the homography of §8.6.
- **Repeat** the same `actionID` at a fixed interval while the event lasts, with an updated position. Receivers
  treat it as the same event, not a new one.
- **Clear** after $`M > N`$ aligned frames, or when the track is removed. Send the same `actionID` with
  `termination = isCancellation`.
- **Hysteresis** ($`M > N`$) stops a borderline track from blinking on and off. Blinking would flood receivers with
  new events, each of which a driver-facing system must handle.

Encoding: ASN.1 UPER from the ETSI modules (asn1c-generated, ignored by git). Transport: UDP for the demo; a real
deployment goes through the ITS-G5 or C-V2X stack of an RSU.

### 13.2 M5: does it save time?

Stage 1 is done (§8.8): the roadside camera, the wrong-way driver and the ground truth. Stage 2 adds an ego vehicle
downstream and out of sight, and runs the scenario twice, with DENM off and on. The ego brakes on reception of the DENM. The metric is the
minimum time-to-collision and whether a collision happens, from the simulator's ground truth (diagram 05). The
claim to support is a number: the warning time the DENM buys, against the 0.24 s plus network latency the pipeline
costs.

---

## 14. References

Each entry was checked against the publisher or the source, and DOIs are given where they exist.

**Papers, books and standards**

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan. *Estimation with Applications to Tracking and Navigation: Theory,
  Algorithms and Software.* Wiley, 2001. Ch. 6, *Estimation for Kinematic Models* (steady-state filters for
  kinematic models, i.e. α-β filters). doi:10.1002/0471221279
- A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft. Simple online and realtime tracking (SORT). *Proc. IEEE ICIP*,
  2016, pp. 3464–3468. doi:10.1109/ICIP.2016.7533003
- C. J. Clopper, E. S. Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial.
  *Biometrika* 26(4), 1934, pp. 404–413. doi:10.1093/biomet/26.4.404
- ETSI EN 302 637-3 V1.3.1 (2019-04). Intelligent Transport Systems (ITS); Vehicular Communications; Basic Set of
  Applications; Part 3: Specifications of Decentralized Environmental Notification Basic Service.
- ETSI TS 102 894-2 V1.3.1 (2018-08). Intelligent Transport Systems (ITS); Users and applications requirements;
  Part 2: Applications and facilities layer common data dictionary. (`CauseCodeType` value 14 = *wrongWayDriving*.)
- G. Jocher. *YOLOv5 by Ultralytics*, v7.0, 2022. doi:10.5281/zenodo.3908559, github.com/ultralytics/yolov5
- R. Jonker, A. Volgenant. A shortest augmenting path algorithm for dense and sparse linear assignment problems.
  *Computing* 38, 1987, pp. 325–340. doi:10.1007/BF02278710
- R. E. Kalman. A new approach to linear filtering and prediction problems. *Transactions of the ASME, Journal of
  Basic Engineering* 82 (Series D), 1960, pp. 35–45. doi:10.1115/1.3662552
- S. Kosub. A note on the triangle inequality for the Jaccard distance. *Pattern Recognition Letters* 120, 2019,
  pp. 36–38. doi:10.1016/j.patrec.2018.12.007
- H. W. Kuhn. The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2(1–2), 1955,
  pp. 83–97. doi:10.1002/nav.3800020109
- J. D. C. Little. A proof for the queuing formula: L = λW. *Operations Research* 9(3), 1961, pp. 383–387.
  doi:10.1287/opre.9.3.383
- J. Luiten, A. Ošep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe. HOTA: A higher order metric for
  evaluating multi-object tracking. *International Journal of Computer Vision* 129, 2021, pp. 548–578.
  doi:10.1007/s11263-020-01375-2
- J. Munkres. Algorithms for the assignment and transportation problems. *Journal of the Society for Industrial
  and Applied Mathematics* 5(1), 1957, pp. 32–38. doi:10.1137/0105003
- L. Wen, D. Du, Z. Cai, Z. Lei, M.-C. Chang, H. Qi, J. Lim, M.-H. Yang, S. Lyu. UA-DETRAC: A new benchmark and
  protocol for multi-object detection and tracking. *Computer Vision and Image Understanding* 193, 2020, 102907.
  doi:10.1016/j.cviu.2020.102907
- N. Wojke, A. Bewley, D. Paulus. Simple online and realtime tracking with a deep association metric (DeepSORT).
  *Proc. IEEE ICIP*, 2017, pp. 3645–3649. doi:10.1109/ICIP.2017.8296962
- Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, X. Wang. ByteTrack: Multi-object tracking
  by associating every detection box. *ECCV 2022*, LNCS 13682, pp. 1–21. doi:10.1007/978-3-031-20047-2_1

**Source code quoted in this document**

- ByteTrack reference implementation, github.com/FoundationVision/ByteTrack: `yolox/tracker/matching.py`
  (`lap.lapjv(extend_cost=True, cost_limit=thresh)`) and `yolox/tracker/byte_tracker.py` (stage-2 threshold 0.5,
  unconfirmed tracks matched separately at 0.7, births at `track_thresh + 0.1`, `remove_duplicate_stracks`). §6.3, §7.5.
- `lap`, github.com/gatagat/lap: `_lapjv_cpp/_lapjv.pyx` fills the extended matrix with `cost_limit / 2`, so each
  unmatched row and column costs L/2. §6.3.
- DeepSORT, github.com/nwojke/deep_sort: `deep_sort/kalman_filter.py` (noise weights 1/20 for position and 1/160 for
  velocity, scaled by box height; 1e-2 and 1e-5 for the aspect ratio). ByteTrack's `kalman_filter.py` uses the same
  weights. §5.4.
