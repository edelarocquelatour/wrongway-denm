# wrongway-denm

Roadside wrong-way vehicle detection: YOLOv5 (ONNX Runtime) → ByteTrack → wrong-way analyzer → DENM (planned).
Header-only C++20 core with no dependencies; OpenCV and ONNX Runtime are only used by the demo executables.

![track_demo on UA-DETRAC MVI_40241: track IDs and velocity arrows on both carriageways](docs/demo.gif)

*`track_demo` on a UA-DETRAC highway clip: YOLOv5n + ByteTrack, stable IDs, Kalman velocity arrows, ~60 fps on an
RTX 4070 Ti SUPER (TensorRT fp16).*

## Status

Work in progress. Detection and tracking run end to end; V2X output is next.

| Milestone | State |
|---|---|
| M1 detect: YOLOv5 on ONNX Runtime (TensorRT > CUDA > CPU fallback) | done |
| M2 track: ByteTrack (two-stage IoU association, Kalman) | done |
| M3 wrong-way analyzer (`TrackLike` concept, persistence filter) | done, unit-tested; not yet wired into a demo |
| M4 DENM: ETSI EN 302 637-3 encoding + UDP broadcast | planned |
| M5 CARLA scenario: DENM on vs. off, time-to-collision | planned |

**How it works, and why:** [docs/TECHNICAL.md](docs/TECHNICAL.md) has the maths of every stage, tied to the source
lines, with proofs, measured behaviour (backed by [docs/analysis](docs/analysis/analysis.cpp)), known limitations
and the M4/M5 design. Diagrams: [docs/](docs/README.md).

```
src/types.hpp       Vec2, TrackState
src/box.hpp         Box, Xyah, iou()
src/mat.hpp         Mat<R,C>, inverse_of()
src/kalman.hpp      Kalman<N,M>
src/assignment.hpp  CostMatrix, cost_matrix(), linear_assignment()  (Hungarian, gated)
src/bytetrack.hpp   STrack, ByteTracker
src/wrongway.hpp    WrongWayDetector (TrackLike concept)
src/detector.hpp    DetectorYOLOv5 (OpenCV + ONNX Runtime)
src/*_demo.cpp      smoke, detect_demo, track_demo
tests/              one assert-based executable per header, run by CTest
docs/               PlantUML diagrams + milestone status
```

## Reproduce the demo

Tested on Windows 11 (MSVC 14.51, RTX 4070 Ti SUPER) and Ubuntu 22.04 under WSL2 (GCC 11, CPU only).
Models, videos and GPU libraries are not in the repo; each step below says where to get them.

### 1. Toolchain

**Windows**: Visual Studio 2022 or later with *Desktop development with C++* (brings MSVC, CMake and Ninja), and
vcpkg. OpenCV is not installed by hand: [vcpkg.json](vcpkg.json) pins it (4.12.0) and the first configure builds it
(30–60 min once, then cached).

```powershell
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
setx VCPKG_ROOT C:\vcpkg        # the presets read it; open a new terminal afterwards
```

**Linux (Ubuntu 22.04)**:

```bash
sudo apt install build-essential cmake ninja-build libopencv-dev unzip ffmpeg   # OpenCV 4.5.4
```

### 2. ONNX Runtime

The official GitHub release archives were unreachable when this was written, so these steps take the same binaries
from Microsoft's NuGet packages. On Windows the GPU package also runs on CPU, so it is the only one you need.

**Windows** (PowerShell; ORT 1.26.0 → `C:\onnxruntime`):

```powershell
curl.exe -L -o ort.nupkg https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.26.0/microsoft.ml.onnxruntime.gpu.windows.1.26.0.nupkg
$tar = "$env:SystemRoot\System32\tar.exe"      # Windows' bsdtar reads zips; Git's GNU tar does not
New-Item -ItemType Directory -Force C:\onnxruntime\include, C:\onnxruntime\lib | Out-Null
& $tar -xf ort.nupkg -C C:\onnxruntime\include --strip-components=3 buildTransitive/native/include
& $tar -xf ort.nupkg -C C:\onnxruntime\lib     --strip-components=3 runtimes/win-x64/native
```

**Linux** (ORT 1.17.1 → `~/onnxruntime-linux-x64-1.17.1`):

```bash
curl -L -o ort.nupkg https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.17.1/microsoft.ml.onnxruntime.1.17.1.nupkg
R=~/onnxruntime-linux-x64-1.17.1 && mkdir -p $R/include $R/lib
unzip -q -j ort.nupkg 'build/native/include/*'          -d $R/include
unzip -q -j ort.nupkg 'runtimes/linux-x64/native/*'     -d $R/lib
mv $R/lib/libonnxruntime.so $R/lib/libonnxruntime.so.1.17.1 && ln -s libonnxruntime.so.1.17.1 $R/lib/libonnxruntime.so
```

Elsewhere: `-DONNXRUNTIME_ROOT=<dir containing include/ and lib/>`.

### 3. GPU libraries (optional, Windows)

Skip this and everything runs on CPU. For CUDA / TensorRT you need an NVIDIA driver, the CUDA 12.x toolkit on PATH
(tested with 12.8), and cuDNN 9 + TensorRT 10 DLLs in `third_party/cuda/`:
[third_party/README.md](third_party/README.md) has the commands. CMake copies them next to the executables.

### 4. Build and test

On Windows run this from **Developer PowerShell for VS** (or *x64 Native Tools Command Prompt*), or just open the
folder in Visual Studio. In a plain terminal Ninja cannot find the compiler or its headers (`cannot open include
file 'stdbool.h'`).

```bash
cmake --preset msvc-release          # Linux: linux-release
cmake --build --preset msvc-release
ctest --preset msvc-release          # 6 tests
```

Other presets: `msvc-debug`, `msvc-asan`, `linux-debug`, `linux-asan`. Warnings are errors (`-DWRONGWAY_WERROR=OFF`
to relax); the `*-asan` presets add ASan (+UBSan on GCC/Clang).

### 5. Model

Export YOLOv5n to ONNX from the upstream repo (AGPL-3.0, kept outside this project), at the commit used here:

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
git checkout 35b48237
pip install -r requirements.txt onnx
python export.py --weights yolov5n.pt --include onnx --imgsz 640   # downloads yolov5n.pt, writes yolov5n.onnx
```

Copy `yolov5n.onnx` to `assets/`. The detector expects YOLOv5's `[1, 25200, 85]` output; YOLOv8 exports do not fit.

### 6. Video

The demo uses sequence `MVI_40241` of [UA-DETRAC](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig)
(Wen et al., *CVIU* 2020; research use). It needs a free Kaggle account: either click *Download* on that page, or
create a token under Kaggle → *Settings* → *API* (saved as `~/.kaggle/access_token`) and use curl. The archive is
9.9 GB; only one sequence is extracted.

```bash
curl -L -H "Authorization: Bearer $(cat ~/.kaggle/access_token)" -o ua-detrac.zip \
     https://www.kaggle.com/api/v1/datasets/download/bratjay/ua-detrac-orig
unzip -q ua-detrac.zip 'DETRAC-Images/DETRAC-Images/MVI_40241/*'
ffmpeg -framerate 25 -i DETRAC-Images/DETRAC-Images/MVI_40241/img%05d.jpg \
       -c:v libx264 -crf 18 -pix_fmt yuv420p assets/detrac_MVI_40241.mp4
```

Any fixed roadside clip works too; only the comparison below assumes this one.

### 7. Run

On Linux the binaries are in `build/linux-release/`.

```bash
build/msvc-release/bake_engine assets/yolov5n.onnx                                  # GPU only, once: TensorRT engine (~5 min)
build/msvc-release/track_demo  assets/detrac_MVI_40241.mp4 assets/yolov5n.onnx        # -> tracked.mp4
build/msvc-release/track_demo  assets/detrac_MVI_40241.mp4 assets/yolov5n.onnx --show # live window (q quits)
build/msvc-release/track_demo  "$(yt-dlp -g https://www.youtube.com/watch?v=z545k7Tcb5o | head -1)" assets/yolov5n.onnx --show
build/msvc-release/detect_demo assets/detrac_MVI_40241.mp4 assets/yolov5n.onnx        # -> annotated.mp4
```

The detector picks the best execution provider it can load (TensorRT fp16 > CUDA > CPU) and prints it on stderr.
The TensorRT engine is cached in `assets/trt_cache/` (per model, per GPU). Measured with yolov5n @ 640 on an
RTX 4070 Ti SUPER: CPU 51 ms/frame, TensorRT 4.8 ms/frame.

**Expected result.** `track_demo` on `detrac_MVI_40241.mp4` ends with:

```
tracked 2320 frames (end of stream): 361 confirmed tracks, median life 117 frames, 14 under 10 frames, 17.1 tracked vehicles per frame, 23 tracks in memory
```

That is TensorRT fp16 on Windows. The Linux CPU build (ORT 1.17.1) gives 363 confirmed tracks and a median life of
116 frames: fp16 rounding shifts a few borderline detections. Tracks per frame (17.1) and the video look the same.

## Conventions

- Formatting is `.clang-format` (4 spaces, 120 cols); run `clang-format -i src/* tests/*` before committing.
- `clang-tidy -p build/msvc-debug tests/*.cpp` lints the core headers through the test translation units.
- Tests are plain `assert`s with `#undef NDEBUG` so they also bite in Release. No framework until one is needed.
- Deliberate shortcuts are marked `// ponytail:` with the upgrade path.

## License

MIT, see [LICENSE](LICENSE). Model weights and datasets keep their own licences (YOLOv5: AGPL-3.0; UA-DETRAC: research use).
