// ggml's quantized matrices, expanded to half on the GPU right before they are used. That takes a small part of the time of the
// matmul that follows and lets weights stay compressed in RAM, on the way to the GPU and in its memory.
#pragma once
#include "ggml.h"
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace {

struct Q8_0   { half d; int8_t q[32]; };
struct Q3K    { uint8_t high[32], q[64], scales[12]; half d; };
struct Q4K    { half d, dmin; uint8_t scales[12], q[128]; };
struct Q5K    { half d, dmin; uint8_t scales[12], high[32], q[128]; };
struct Q6K    { uint8_t low[128], high[64]; int8_t scales[16]; half d; };
struct IQ4XS  { half d; uint16_t scales_h; uint8_t scales_l[4], q[128]; };
static_assert(sizeof(Q8_0) == 34 && sizeof(Q3K) == 110 && sizeof(Q4K) == 144 && sizeof(Q5K) == 176 && sizeof(Q6K) == 210 && sizeof(IQ4XS) == 136, "unexpected padding");

// Q4_K and Q5_K: 8 groups of 32 values, each with a scale and a minimum of 6 bits
__device__ void scale_and_min(const uint8_t * s, int group, int & scale, int & least) {
    if (group < 4) { scale = s[group] & 63; least = s[group + 4] & 63; }
    else {
        const int j = group - 4;
        scale = (s[j + 8] & 15) | s[j] >> 6 << 4;
        least = s[j + 8] >> 4 | s[j + 4] >> 6 << 4;
    }
}
__device__ int nibble(const uint8_t * q, int i) { return i % 64 < 32 ? q[i / 64 * 32 + i % 32] & 15 : q[i / 64 * 32 + i % 32] >> 4; }

// value i of a block
__device__ float value(const Q8_0 & b, int i) { return __half2float(b.d) * b.q[i]; }
__device__ float value(const Q3K & b, int i) { // 16 groups of 16 values
    const int group = i / 16, low = group < 8 ? b.scales[group] & 15 : b.scales[group - 8] >> 4;
    const int scale = (low | (b.scales[8 + group % 4] >> group / 4 * 2 & 3) << 4) - 32;
    const int q = (b.q[i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3) - (b.high[i % 32] >> i / 32 & 1 ? 0 : 4);
    return __half2float(b.d) * scale * q;
}
__device__ float value(const Q4K & b, int i) {
    int scale, least;
    scale_and_min(b.scales, i / 32, scale, least);
    return __half2float(b.d) * scale * nibble(b.q, i) - __half2float(b.dmin) * least;
}
__device__ float value(const Q5K & b, int i) {
    int scale, least;
    scale_and_min(b.scales, i / 32, scale, least);
    return __half2float(b.d) * scale * (nibble(b.q, i) + ((b.high[i % 32] >> i / 32 & 1) << 4)) - __half2float(b.dmin) * least;
}
__device__ float value(const Q6K & b, int i) {
    const int at = i / 128 * 64 + i % 64, high = b.high[i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3;
    const int low = i % 128 < 64 ? b.low[at] & 15 : b.low[at] >> 4;
    return __half2float(b.d) * b.scales[i / 16] * ((low | high << 4) - 32);
}
__device__ float value(const IQ4XS & b, int i) {
    static const __device__ int8_t levels[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    const int group = i / 32, low = group % 2 ? b.scales_l[group / 2] >> 4 : b.scales_l[group / 2] & 15;
    const int scale = (low | (b.scales_h >> 2 * group & 3) << 4) - 32, byte = b.q[group * 16 + i % 16];
    return __half2float(b.d) * scale * levels[i % 32 < 16 ? byte & 15 : byte >> 4];
}

template <class B> __global__ void expand_kernel(const B * x, int per_block, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) out[e] = __float2half(value(x[e / per_block], (int) (e % per_block)));
}
void expand(ggml_type type, const void * x, half * out, size_t n, cudaStream_t s) {
    const unsigned grid = (unsigned) ((n + 255) / 256);
    switch (type) {
        case GGML_TYPE_Q8_0:   expand_kernel<<<grid, 256, 0, s>>>((const Q8_0 *) x, 32, out, n); break;
        case GGML_TYPE_Q3_K:   expand_kernel<<<grid, 256, 0, s>>>((const Q3K *) x, 256, out, n); break;
        case GGML_TYPE_Q4_K:   expand_kernel<<<grid, 256, 0, s>>>((const Q4K *) x, 256, out, n); break;
        case GGML_TYPE_Q5_K:   expand_kernel<<<grid, 256, 0, s>>>((const Q5K *) x, 256, out, n); break;
        case GGML_TYPE_Q6_K:   expand_kernel<<<grid, 256, 0, s>>>((const Q6K *) x, 256, out, n); break;
        case GGML_TYPE_IQ4_XS: expand_kernel<<<grid, 256, 0, s>>>((const IQ4XS *) x, 256, out, n); break;
        default: throw std::runtime_error(std::string("weights of type ") + ggml_type_name(type) + " are not supported");
    }
}

} // namespace
