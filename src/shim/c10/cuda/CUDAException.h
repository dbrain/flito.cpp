#pragma once
#include "gpu.hpp"
#define C10_CUDA_CHECK(x) CUDA_CHECK(x)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() CUDA_CHECK(cudaGetLastError())
