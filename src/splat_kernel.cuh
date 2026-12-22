#pragma once
#include "voxel_queries.hpp"

constexpr int PER_VOXEL = 64, SH = 48;

__device__ static float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// shape row: [64][offset 3, quaternion 4, scale 3]; color row: [64][opacity, sh 48]
__global__ static void splat_kernel(const float * shape, const float * color, const Voxel * voxels, int n, float offset_scale, float scale_max,
                             float scale_min, float opacity_bias, float * xyz, float * scale, float * rot, float * opacity, float * sh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Voxel v = voxels[i / PER_VOXEL];
    const float center[3] = { (v.x + 0.5f) / 32 - 1, (v.y + 0.5f) / 32 - 1, (v.z + 0.5f) / 32 - 1 };
    const float * s = shape + (size_t) i * 10, * c = color + (size_t) i * (1 + SH);
    float len = 0;
    for (int k = 0; k < 4; k++) len += s[3 + k] * s[3 + k];
    len = fmaxf(sqrtf(len), 1e-12f);
    for (int k = 0; k < 3; k++) {
        xyz[i * 3 + k] = (sigmoid(s[k]) * 2 - 1) * offset_scale + center[k];
        const float m = sigmoid(s[7 + k]) * scale_max;
        scale[i * 3 + k] = sqrtf(m * m + scale_min * scale_min);
    }
    for (int k = 0; k < 4; k++) rot[i * 4 + k] = s[3 + k] / len;
    opacity[i] = sigmoid(c[0] + opacity_bias);
    for (int k = 0; k < SH; k++) sh[(size_t) i * SH + k] = c[1 + k];
}

// Same, but only what SplatColors keeps.
__global__ static void splat_color_kernel(const float * shape, const float * color, const Voxel * voxels, int n, float offset_scale, float scale_max,
                                          float scale_min, float opacity_bias, float * out_shape, float * out_color) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Voxel v = voxels[i / PER_VOXEL];
    const float center[3] = { (v.x + 0.5f) / 32 - 1, (v.y + 0.5f) / 32 - 1, (v.z + 0.5f) / 32 - 1 };
    const float * s = shape + (size_t) i * 10, * c = color + (size_t) i * (1 + SH);
    float len = 0;
    for (int k = 0; k < 4; k++) len += s[3 + k] * s[3 + k];
    len = fmaxf(sqrtf(len), 1e-12f);
    out_shape += (size_t) i * 10; out_color += (size_t) i * 4;
    for (int k = 0; k < 3; k++) {
        out_shape[k] = (sigmoid(s[k]) * 2 - 1) * offset_scale + center[k];
        const float m = sigmoid(s[7 + k]) * scale_max;
        out_shape[3 + k] = sqrtf(m * m + scale_min * scale_min);
        out_color[k] = fminf(fmaxf(c[1 + k] * 0.28209479177387814f + 0.5f, 0.0f), 1.0f);
    }
    for (int k = 0; k < 4; k++) out_shape[6 + k] = s[3 + k] / len;
    out_color[3] = sigmoid(c[0] + opacity_bias);
}
