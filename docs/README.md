# wrongway-denm docs

**Start with [TECHNICAL.md](TECHNICAL.md)**: the full technical description. It covers the maths of every stage
(detection, Kalman filter, Hungarian assignment, ByteTrack, the wrong-way criterion), proofs, measured behaviour,
known limitations and the M4/M5 roadmap.

| File | What |
|---|---|
| [TECHNICAL.md](TECHNICAL.md) | Technical description, with equations tied to source lines |
| [analysis/analysis.cpp](analysis/analysis.cpp) | Prints every number marked **measured** in TECHNICAL.md, by running the real headers |
| [01_pipeline_overview](01_pipeline_overview.svg) | Data flow and threads of `track_demo`. Dashed = planned (M4) |
| [02_classes](02_classes.svg) | Every type in `src/`, plus the planned `v2x` package |
| [03_sequence_frame_to_denm](03_sequence_frame_to_denm.svg) | One frame end to end, including both detection strips and both ByteTrack stages |
| [04_track_and_wrongway_states](04_track_and_wrongway_states.svg) | `STrack` lifecycle and today's per-track wrong-way counter |
| [05_carla_demo](05_carla_demo.svg) | M5: CARLA deployment for the with/without-DENM comparison |
| [06_m4_event_lifecycle](06_m4_event_lifecycle.svg) | M4 (planned): event lifecycle with hysteresis, mapped to DENM repetition and cancellation |
| [figures/split_strips.svg](figures/split_strips.svg) | Geometry of the two-strip detector |
| [figures/wrongway_criterion.svg](figures/wrongway_criterion.svg) | The wrong-way criterion in velocity space |

Diagram sources are the `.mdpuml` files next to the SVGs. Re-render after editing:

```bash
java -jar C:\tools\plantuml\plantuml.jar -tsvg docs\*.mdpuml
```

In Visual Studio, the PlantUML Editor extension (Vincent Dagpin) previews `.mdpuml` directly. It needs `JAVA_HOME`
set before Visual Studio starts (Render Type = Local).

## Milestones vs code

| Milestone | State | Files |
|---|---|---|
| M0 smoke | done | `smoke.cpp` |
| M1 detect | done | `detector.hpp`, `detect_demo.cpp` → `annotated.mp4` |
| M2 track | done | `bytetrack.hpp`, `assignment.hpp`, `kalman.hpp`, `track_demo.cpp` → `tracked.mp4` |
| M3 wrong-way | done: `track_demo --wrongway` (zones, confident frames only) | `wrongway.hpp`, `track_demo.cpp`, `tests/test_wrongway.cpp` |
| M4 DENM | planned (design: TECHNICAL.md §13.1, diagram 06) | `denm.hpp` (asn1c-generated ETSI DENM, UPER), `udp.hpp`, `wrongway_demo.cpp` |
| M5 CARLA | stage 1 done: wrong-way driver + ground truth (TECHNICAL.md §8.8); DENM on vs. off next (§13.2, diagram 05) | `scripts/carla_wrongway.py` |
