cmake_minimum_required(VERSION 3.21)
project(wrongway_denm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # feeds clang-tidy / IDEs

option(WRONGWAY_WERROR   "Treat warnings as errors"                            ON)
option(WRONGWAY_SANITIZE "Build with AddressSanitizer (+UBSan on GCC/Clang)"   OFF)

# One warning level for the whole project. Third-party headers come in as
# SYSTEM includes via their imported targets, so they do not trip these.
if(MSVC)
  add_compile_options(/W4 /permissive- /Zc:__cplusplus /external:anglebrackets /external:W0)
  if(WRONGWAY_WERROR)
    add_compile_options(/WX)
  endif()
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wshadow)
  if(WRONGWAY_WERROR)
    add_compile_options(-Werror)
  endif()
endif()

if(WRONGWAY_SANITIZE)
  if(MSVC)
    add_compile_options(/fsanitize=address)
  else()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
  endif()
endif()

# --- core: the header-only tracking library (no OpenCV / ORT) -----------------
add_library(core INTERFACE)
target_include_directories(core INTERFACE src)

# --- third-party ---------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn videoio highgui)

# ONNX Runtime ships as a prebuilt archive. Override at configure time:
#   cmake -B build -DONNXRUNTIME_ROOT=<root>   (root contains include/ and lib/)
if(WIN32)
  set(ONNXRUNTIME_ROOT "C:/onnxruntime" CACHE PATH "ONNX Runtime root")
else()
  set(ONNXRUNTIME_ROOT "$ENV{HOME}/onnxruntime-linux-x64-1.17.1" CACHE PATH "ONNX Runtime root")
endif()
find_library(ONNXRUNTIME_LIB onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
add_library(onnxruntime INTERFACE)
target_include_directories(onnxruntime SYSTEM INTERFACE ${ONNXRUNTIME_ROOT}/include)
target_link_libraries(onnxruntime INTERFACE ${ONNXRUNTIME_LIB})

# --- executables ---------------------------------------------------------------
add_executable(smoke src/smoke.cpp)
target_link_libraries(smoke PRIVATE opencv_videoio)

add_executable(detect_demo src/detect_demo.cpp)
add_executable(track_demo  src/track_demo.cpp)
add_executable(bake_engine src/bake_engine.cpp)   # one-off TensorRT engine prebake
foreach(t detect_demo track_demo bake_engine)
  target_link_libraries(${t} PRIVATE core onnxruntime ${OpenCV_LIBS})
  set_target_properties(${t} PROPERTIES BUILD_RPATH ${ONNXRUNTIME_ROOT}/lib)
  if(WIN32)   # no rpath on Windows: put the DLLs next to the exe.
    # ORT loads onnxruntime_providers_{shared,cuda}.dll from the same folder as
    # onnxruntime.dll, so copy every provider DLL the package ships (CPU-only
    # packages just have the core DLL). copy_if_different: the 300 MB CUDA DLL copies once.
    file(GLOB ONNXRUNTIME_DLLS ${ONNXRUNTIME_ROOT}/lib/onnxruntime*.dll)
    add_custom_command(TARGET ${t} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${ONNXRUNTIME_DLLS} $<TARGET_FILE_DIR:${t}>)
  endif()
endforeach()

# Runtime DLLs that are not on PATH, copied next to the executables (all targets
# share one output dir, so one copy step on one target is enough). See third_party/README.md
# for what is in there and where it came from:
#   third_party/opencv_videoio_ffmpeg4120_64.dll  OpenCV's FFmpeg plugin -> HLS/RTSP sources
#   third_party/cuda/*.dll                        cuDNN 9 + TensorRT 10 -> CUDA / TensorRT EPs
# ponytail: `vcpkg install opencv4[ffmpeg]` is the proper fix for the first one; this avoids a 1 h rebuild.
file(GLOB_RECURSE THIRD_PARTY_DLLS ${CMAKE_SOURCE_DIR}/third_party/*.dll)
if(WIN32 AND THIRD_PARTY_DLLS)
  add_custom_target(runtime_dlls COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${THIRD_PARTY_DLLS} $<TARGET_FILE_DIR:track_demo> COMMENT "Copying third_party DLLs")
  foreach(t smoke detect_demo track_demo bake_engine)
    add_dependencies(${t} runtime_dlls)
  endforeach()
endif()

# --- tests: plain assert-based executables, no framework -----------------------
enable_testing()
foreach(t assign box bytetrack wrongway bounded_queue latest_slot)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} PRIVATE core)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()
