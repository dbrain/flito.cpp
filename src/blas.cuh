#pragma once
#include "gpu_weights.hpp"
#include <cublas_v2.h>
#include <stdexcept>
#include <string>

inline void blas_check(cublasStatus_t s) { if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status " + std::to_string((int) s)); }

struct Blas {
    cublasHandle_t h;
    Blas()  { blas_check(cublasCreate(&h)); }
    ~Blas() { cublasDestroy(h); }
};

// y = w * x with w as cuBLAS op says; x has w's type, half (on tensor cores) or float.
inline void conv_gemm(cublasHandle_t h, cublasOperation_t op, int out, int rows, int in, const GpuWeights::Tensor & w, size_t w_offset,
                      const void * x, float * y, int stride) {
    const bool half_type = w.type == GGML_TYPE_F16;
    const cudaDataType t = half_type ? CUDA_R_16F : CUDA_R_32F;
    const float one = 1, zero = 0;
    blas_check(cublasGemmEx(h, op, CUBLAS_OP_N, out, rows, in, &one, (const char *) w.p + w_offset * (half_type ? 2 : 4), t,
                            op == CUBLAS_OP_T ? in : out, x, t, in, &zero, y, CUDA_R_32F, stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

inline const float * weight(const GpuWeights & w, const std::string & name, std::initializer_list<int64_t> ne) { return w.f32(name, ne); }
