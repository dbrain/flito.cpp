cmake_minimum_required(VERSION 3.24)
project(flito LANGUAGES C CXX)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# sm_86 also runs on sm_89: RTX 30 and 40. sm_120: RTX 50. Measured on an RTX 3060 and an RTX 5060 Ti.
set(CMAKE_CUDA_ARCHITECTURES "86;120" CACHE STRING "CUDA architectures")
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
set(ZLIB_USE_STATIC_LIBS ON)
find_package(ZLIB REQUIRED)
find_library(JPEG_LIBRARY NAMES libjpeg.a jpeg REQUIRED)

option(FLITO_GGML_CUDA "ggml's own CUDA kernels, minutes to build: only flito-mesh and flito-check use them" ON)
set(GGML_CUDA ${FLITO_GGML_CUDA} CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml)

add_library(flito STATIC
    src/gpu.cpp src/weights.cpp src/graph.cpp src/image.cpp src/png.cpp src/generator.cpp
    src/voxel_structure.cpp src/voxel_queries.cpp src/mesh_queries.cpp src/mesh_clean.cpp src/glb.cpp
    src/occupancy.cu src/splats.cu src/mesh_upsample.cu src/fill.cu src/flexicubes.cu
    src/pipeline.cpp src/lowpoly.cpp src/texture.cu src/gltf.cpp src/game_asset.cpp src/jpeg.cpp
    thirdparty/xatlas.cpp thirdparty/meshoptimizer/src/simplifier.cpp thirdparty/meshoptimizer/src/allocator.cpp
    src/gpu_weights.cpp src/networks.cu src/rmbg.cu src/ben3.cu src/matte.cpp src/rig.cu src/rig_mesh.cpp src/motion_net.cu src/motion.cpp src/hands.cpp src/clips.cpp src/humanoid.cpp src/grip.cpp src/crawl.cpp src/parts.cpp src/facing.cpp src/attention_32.cu src/attention_64.cu src/attention_128.cu src/half_gemm.cu
    src/tokenizer.cpp src/draw.cpp src/text_net.cu src/draw_net.cu src/draw_decoder.cu)
# FlashAttention's kernels, without PyTorch: src/shim stands in for the three headers they include from it.
set(FA thirdparty/flash_attention/csrc)
set_source_files_properties(src/attention_32.cu src/attention_64.cu src/attention_128.cu src/half_gemm.cu PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/src/shim;${CMAKE_SOURCE_DIR}/${FA}/flash_attn/src;${CMAKE_SOURCE_DIR}/${FA}/flash_attn;${CMAKE_SOURCE_DIR}/${FA}/cutlass/include"
    COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;-w")
target_include_directories(flito PUBLIC src PRIVATE thirdparty/meshoptimizer/src)
target_include_directories(flito SYSTEM PUBLIC thirdparty) # json.hpp, httplib.h, xatlas.h
set_source_files_properties(thirdparty/xatlas.cpp PROPERTIES COMPILE_OPTIONS -w)
target_link_libraries(flito PUBLIC ggml CUDA::cudart_static CUDA::cublas CUDA::cufft CUDA::nvml OpenMP::OpenMP_CXX ZLIB::ZLIB ${JPEG_LIBRARY})
target_compile_options(flito PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_executable(flito-cli src/main.cpp)
set_target_properties(flito-cli PROPERTIES OUTPUT_NAME flito)
target_link_libraries(flito-cli PRIVATE flito)
add_executable(flito-server src/server.cpp)
target_link_libraries(flito-server PRIVATE flito)
if (FLITO_GGML_CUDA)
    add_executable(flito-mesh src/mesh_main.cpp)
    target_link_libraries(flito-mesh PRIVATE flito)
    add_executable(flito-check src/check_main.cpp)
    target_link_libraries(flito-check PRIVATE flito)
endif()
add_executable(flito-rig-check src/rig_check_main.cpp)
target_link_libraries(flito-rig-check PRIVATE flito)
add_executable(flito-motion-check src/motion_check_main.cpp)
target_link_libraries(flito-motion-check PRIVATE flito)
add_executable(flito-matte-check src/matte_check_main.cpp)
target_link_libraries(flito-matte-check PRIVATE flito)
add_executable(flito-draw src/draw_main.cpp)
target_link_libraries(flito-draw PRIVATE flito)
add_executable(flito-parts src/parts_main.cpp)
target_link_libraries(flito-parts PRIVATE flito)
add_executable(flito-quantize src/quantize_main.cpp)
target_link_libraries(flito-quantize PRIVATE ggml OpenMP::OpenMP_CXX)
add_executable(npy-compare src/npy_compare.cpp)
