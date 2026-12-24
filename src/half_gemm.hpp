// Matrix product on tensor cores that add up in half precision, for RTX 40 and later: see half_gemm.cu.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// out [rows][cols] = x [rows][in] * w [cols][in] transposed. False, and nothing done, if the sizes do not suit it.
bool half_gemm(const half * w, const half * x, half * out, int rows, int in, int cols, int stride, cudaStream_t stream);
bool half_gemm(const half * w, const half * x, float * out, int rows, int in, int cols, int stride, cudaStream_t stream);
