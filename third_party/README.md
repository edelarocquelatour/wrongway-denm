# third_party — runtime DLLs not on PATH

Everything here is git-ignored (`*.dll`) and copied next to the executables by the
`runtime_dlls` CMake target. Re-create it from the sources below.

| Path | What | Source | Pin |
|---|---|---|---|
| `opencv_videoio_ffmpeg4120_64.dll` | OpenCV 4.12 FFmpeg videoio plugin (HLS/RTSP input) | `https://raw.githubusercontent.com/opencv/opencv_3rdparty/ea9240e39bc0d6a69d2b1f0ba4513bdc7612a41e/ffmpeg/opencv_videoio_ffmpeg_64.dll` (rename) | md5 `e5c6936240201064b15bcecf1816e8f4` — the build OpenCV 4.12.0 pins |
| `cuda/cudnn*.dll` | cuDNN 9 (ORT CUDA + TensorRT EPs) | wheel `nvidia-cudnn-cu12==9.26.0.51` (pypi.org), `nvidia/cudnn/bin/*.dll` | ORT 1.26 needs cuDNN 9.x |
| `cuda/nvinfer_10.dll`, `nvinfer_plugin_10.dll`, `nvonnxparser_10.dll`, `nvinfer_builder_resource_sm89_10.dll` | TensorRT 10 (ORT TensorRT EP) | wheel `tensorrt-cu12-libs==10.14.1.48` (pypi.nvidia.com), `tensorrt_libs/*.dll` | ORT 1.26 Windows CI builds against TensorRT 10.14.1.48 |

Only the `sm89` builder resource (Ada: RTX 40xx) was extracted; the wheel also ships `sm75/80/86/90/120` + `ptx`
(~250–630 MB each). On a different GPU, extract the matching one or the engine build fails.

CUDA 12.8 itself (`cudart64_12`, `cublas64_12`, `cufft64_11`) comes from the installed
toolkit on PATH; ONNX Runtime 1.26 (`C:/onnxruntime`) provides the provider DLLs.

Re-create everything from PowerShell in `third_party/` (~2 GB of downloads; the wheels are zips, so nothing is
installed). `$tar` is Windows' own bsdtar, which reads zips; Git's GNU `tar` would not, hence the full path.

```powershell
cd third_party
$tar = "$env:SystemRoot\System32\tar.exe"

# OpenCV FFmpeg plugin (only needed for HLS/RTSP/URL sources; local .mp4 files use Media Foundation)
curl.exe -L -o opencv_videoio_ffmpeg4120_64.dll https://raw.githubusercontent.com/opencv/opencv_3rdparty/ea9240e39bc0d6a69d2b1f0ba4513bdc7612a41e/ffmpeg/opencv_videoio_ffmpeg_64.dll
(Get-FileHash -Algorithm MD5 opencv_videoio_ffmpeg4120_64.dll).Hash   # expect E5C6936240201064B15BCECF1816E8F4

# cuDNN 9 + TensorRT 10 (for the CUDA / TensorRT execution providers)
pip download --no-deps --only-binary=:all: --extra-index-url https://pypi.nvidia.com -d wheels nvidia-cudnn-cu12==9.26.0.51 tensorrt-cu12-libs==10.14.1.48
New-Item -ItemType Directory -Force cuda | Out-Null
& $tar -xf (Get-Item wheels\nvidia_cudnn_cu12-*.whl) -C cuda --strip-components=3 nvidia/cudnn/bin
$sm = 'sm' + ((nvidia-smi --query-gpu=compute_cap --format=csv,noheader) -replace '\.', '')   # RTX 40xx -> sm89
& $tar -xf (Get-Item wheels\tensorrt_cu12_libs-*.whl) -C cuda --strip-components=1 tensorrt_libs/nvinfer_10.dll tensorrt_libs/nvinfer_plugin_10.dll tensorrt_libs/nvonnxparser_10.dll "tensorrt_libs/nvinfer_builder_resource_${sm}_10.dll"
Remove-Item -Recurse wheels
```

The wheel ships builder resources for `sm75` (RTX 20xx), `sm80` (A100), `sm86` (RTX 30xx), `sm89` (RTX 40xx),
`sm90` (H100) and `sm120` (RTX 50xx); the `$sm` line picks yours.

## TensorRT engine cache

The detector caches compiled TensorRT engines in `<model dir>/trt_cache/` (i.e. `assets/trt_cache/`).
Run `bake_engine assets/yolov5n.onnx` once after any TensorRT / ONNX Runtime / driver / GPU change;
delete the folder to force a rebuild.
