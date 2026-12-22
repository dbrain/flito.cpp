// TRELLIS's sparse-structure decoder: 16^3 x 8 -> 64^3 logits. Channels-last; a convolution is a gather of the 27
// neighbours in chunks and one GEMM, so it needs no im2col buffer of the whole volume.
#include "occupancy.hpp"
#include "blas.cuh"
#include <cuda_fp16.h>
#include <algorithm>

namespace {

constexpr size_t GATHER_BYTES = 64ull << 20;

inline __device__ void store(float v, float & o) { o = v; }
inline __device__ void store(float v, half & o) { o = __float2half(v); }

// out row = [tap][channel]. Four values at a time; every channel count is a multiple of 4.
template <class T> __global__ void gather_kernel(const T * x, int res, int channels, int first, T * out) {
    struct alignas(sizeof(T) * 4) Four { T v[4]; };
    __shared__ int rows[27];
    const int t = threadIdx.x, i = first + blockIdx.x, d = i / (res * res), h = i / res % res, w = i % res;
    if (t < 27) {
        const int a = d + t / 9 - 1, b = h + t / 3 % 3 - 1, c = w + t % 3 - 1;
        rows[t] = a < 0 || b < 0 || c < 0 || a >= res || b >= res || c >= res ? -1 : (a * res + b) * res + c;
    }
    __syncthreads();
    const int per = channels / 4;
    const Four * from = (const Four *) x;
    Four * to = (Four *) out + (size_t) blockIdx.x * 27 * per;
    for (int e = t; e < 27 * per; e += blockDim.x) {
        const int r = rows[e / per];
        to[e] = r < 0 ? Four {} : from[(size_t) r * per + e % per];
    }
}

// y = silu(layer_norm(x)) over the channels of each cell. One block per cell.
template <class Out> __global__ void norm_silu_kernel(const float * x, Out * y, int channels, const float * weight, const float * bias) {
    constexpr int T = 32;
    __shared__ float part[T];
    x += (size_t) blockIdx.x * channels; y += (size_t) blockIdx.x * channels;
    const int t = threadIdx.x;
    float stat[2] = { 0, 0 }; // mean, variance
    for (int pass = 0; pass < 2; pass++) {
        float s = 0;
        for (int c = t; c < channels; c += T) { const float v = x[c] - stat[0]; s += pass ? v * v : v; }
        part[t] = s;
        __syncthreads();
        for (int k = T / 2; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
        stat[pass] = part[0] / channels;
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(stat[1] + 1e-5f);
    for (int c = t; c < channels; c += T) {
        const float v = (x[c] - stat[0]) * inv * weight[c] + bias[c];
        store(v / (1.0f + expf(-v)), y[c]);
    }
}

__global__ void add_kernel(float * x, const float * y, size_t n, int channels, const float * bias) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) x[e] += (y ? y[e] : 0.0f) + (bias ? bias[e % channels] : 0.0f);
}

// 2x pixel shuffle in 3D: channel c * 8 + 4 a + 2 b + e of cell (d, h, w) -> channel c of cell (2 d + a, 2 h + b, 2 w + e)
__global__ void shuffle_kernel(const float * x, float * y, int res, int channels) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x, r2 = 2 * res, n = r2 * r2 * r2 * channels;
    if (e >= n) return;
    const int c = e % channels, i = e / channels, d = i / (r2 * r2), h = i / r2 % r2, w = i % r2;
    y[e] = x[(size_t) (((d >> 1) * res + (h >> 1)) * res + (w >> 1)) * channels * 8 + c * 8 + ((d & 1) << 2 | (h & 1) << 1 | (w & 1))];
}

template <class T> __global__ void copy_kernel(const float * x, T * y, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) store(x[e], y[e]);
}

unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }

// T: how the convolutions' inputs are stored, the type of their weights
template <class T> struct Decoder {
    const GpuWeights & w;
    Blas blas;
    DeviceArray<T> scratch { GATHER_BYTES / sizeof(T) };
    DeviceArray<float> x;
    int res = 16, channels = 8;

    DeviceArray<float> conv(const std::string & name, const T * in, int out) {
        const int n = res * res * res, k = 27 * channels, chunk = (int) std::min<size_t>(n, scratch.n / k);
        const GpuWeights::Tensor kernel = w.get(name + ".weight", { 3, 3, 3, (int64_t) channels * out });
        if (!kernel.arranged || kernel.type != (sizeof(T) == 2 ? GGML_TYPE_F16 : GGML_TYPE_F32)) throw std::runtime_error("occupancy decoder: weights not arranged, or of mixed types");
        DeviceArray<float> y((size_t) n * out);
        for (int i = 0; i < n; i += chunk) {
            const int m = std::min(chunk, n - i);
            gather_kernel<<<m, 256>>>(in, res, channels, i, scratch.p);
            conv_gemm(blas.h, CUBLAS_OP_N, out, m, k, kernel, 0, scratch, y + (size_t) i * out, out);
        }
        add_kernel<<<blocks(y.n), 256>>>(y, nullptr, y.n, out, weight(w, name + ".bias", { out }));
        return y;
    }
    DeviceArray<T> norm_silu(const std::string & name, const DeviceArray<float> & in) {
        DeviceArray<T> out(in.n);
        norm_silu_kernel<<<res * res * res, 32>>>(in, out.p, channels, weight(w, name + ".weight", { channels }), weight(w, name + ".bias", { channels }));
        return out;
    }
    DeviceArray<T> stored(const DeviceArray<float> & in) {
        DeviceArray<T> out(in.n);
        copy_kernel<<<blocks(in.n), 256>>>(in, out.p, in.n);
        return out;
    }
    void res_block(const std::string & p) {
        DeviceArray<float> h = conv(p + ".conv1", norm_silu(p + ".norm1", x), channels);
        h = conv(p + ".conv2", norm_silu(p + ".norm2", h), channels);
        add_kernel<<<blocks(x.n), 256>>>(x, h, x.n, channels, nullptr);
    }
    void upsample(const std::string & p, int out) {
        DeviceArray<float> h = conv(p + ".conv", stored(x), out * 8), y(h.n);
        shuffle_kernel<<<blocks(y.n), 256>>>(h, y, res, out);
        x = std::move(y);
        res *= 2;
        channels = out;
    }
    std::vector<float> run(const std::vector<float> & structure, const std::function<void()> & started) {
        if (structure.size() != (size_t) res * res * res * channels) throw std::runtime_error("occupancy decoder: wrong input size");
        x = DeviceArray<float>(structure.size());
        x.upload(structure.data());
        if (started) started();
        x = conv("conv_in", stored(x), 512);
        channels = 512;
        res_block("mid_blocks.0"); res_block("mid_blocks.1");
        res_block("blocks.0"); res_block("blocks.1"); upsample("blocks.2", 128);
        res_block("blocks.3"); res_block("blocks.4"); upsample("blocks.5", 32);
        res_block("blocks.6"); res_block("blocks.7");
        const DeviceArray<float> y = conv("conv_out", norm_silu("norm_out", x), 1);
        CUDA_CHECK(cudaGetLastError());
        std::vector<float> out(y.n);
        y.download(out.data());
        return out;
    }
};

} // namespace

std::vector<float> occupancy_logits(const GpuWeights & occ, const std::vector<float> & structure, const std::function<void()> & started) {
    if (occ.get("conv_in.weight").type == GGML_TYPE_F16) return Decoder<half> { occ }.run(structure, started);
    return Decoder<float> { occ }.run(structure, started);
}
