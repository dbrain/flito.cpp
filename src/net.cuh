// Building blocks of the CUDA networks: norms, activations, matmuls in half precision, attention. Included by .cu files only.
#pragma once
#include "attention.hpp"
#include "blas.cuh"
#include "half_gemm.hpp"
#include "quants.cuh"
#include "voxel_queries.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>

namespace {

constexpr int CHUNK = 4864; // rows per matmul: bounds the scratch memory, still large enough for full speed

enum Act { NONE, SILU, GELU_TANH, GELU_ERF, LEAKY, RELU };

inline __device__ float load(float v) { return v; }
inline __device__ float load(half v) { return __half2float(v); }
inline __device__ void store(float v, float & o) { o = v; }
inline __device__ void store(float v, half & o) { o = __float2half(v); }

// y = norm(x + pre) * weight + post, one block per row. RMS norm, or layer norm when Center. order: row of x for each row.
template <bool Center, class In, class Out>
__global__ void norm_kernel(const In * x, const int * order, Out * y, int dim, const float * pre, const float * weight, const float * post, float eps) {
    constexpr int T = 128;
    __shared__ float part[T];
    const int row = blockIdx.x, t = threadIdx.x;
    x += (size_t) (order ? order[row] : row) * dim;
    y += (size_t) row * dim;
    float mean = 0, power = 0;
    for (int pass = Center ? 0 : 1; pass < 2; pass++) {
        float s = 0;
        for (int c = t; c < dim; c += T) { const float v = load(x[c]) + (pre ? pre[c] : 0.0f) - mean; s += pass ? v * v : v; }
        part[t] = s;
        __syncthreads();
        for (int k = T / 2; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
        (pass ? power : mean) = part[0] / dim;
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(power + eps);
    for (int c = t; c < dim; c += T)
        store((load(x[c]) + (pre ? pre[c] : 0.0f) - mean) * inv * (weight ? weight[c] : 1.0f) + (post ? post[c] : 0.0f), y[c]);
}

template <class In, class Out> __global__ void act_kernel(const In * x, Out * y, size_t n, int dim, const float * bias, int act) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    float v = load(x[e]) + (bias ? bias[e % dim] : 0.0f);
    if (act == SILU) v = v / (1.0f + expf(-v));
    if (act == GELU_TANH) v = 0.5f * v * (1.0f + tanhf(0.79788456080286535588f * (v + 0.044715f * v * v * v)));
    if (act == GELU_ERF) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    if (act == LEAKY) v = v > 0 ? v : 0.01f * v;
    if (act == RELU) v = v > 0 ? v : 0;
    store(v, y[e]);
}

// x rows are [gate, up], each 'half_dim' wide: y = silu(gate) * up
__global__ void swiglu_kernel(const half * x, half * y, size_t n, int half_dim, const float * bias) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const size_t row = e / half_dim;
    const int c = e % half_dim;
    x += row * 2 * half_dim;
    const float g = load(x[c]) + (bias ? bias[c] : 0.0f), u = load(x[half_dim + c]) + (bias ? bias[half_dim + c] : 0.0f);
    y[e] = __float2half(g / (1.0f + expf(-g)) * u);
}

// x[order[row]] += (y + bias) * scale
template <class In> __global__ void residual_kernel(float * x, const int * order, const In * y, size_t n, int dim, const float * bias, const float * scale) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const size_t row = e / dim;
    const int c = e % dim;
    x[(order ? (size_t) order[row] : row) * dim + c] += (load(y[e]) + (bias ? bias[c] : 0.0f)) * (scale ? scale[c] : 1.0f);
}

// The three below handle rows of up to MAX_ROW values, one block per row, reading memory once.
constexpr int MAX_ROW = 2048;
__device__ float inverse_rms(float sum, float * part, int dim, float eps) { // sum: this thread's share of the squares
    const int t = threadIdx.x;
    part[t] = sum;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
    return 1.0f / sqrtf(part[0] / dim + eps);
}
// x = rms_norm(x + bias) * weight
__global__ void rms_in_place_kernel(half * x, int dim, const float * bias, const float * weight, float eps) {
    __shared__ float part[128], value[MAX_ROW];
    x += (size_t) blockIdx.x * dim;
    float s = 0;
    for (int c = threadIdx.x; c < dim; c += 128) { const float v = load(x[c]) + (bias ? bias[c] : 0.0f); value[c] = v; s += v * v; }
    const float inv = inverse_rms(s, part, dim, eps);
    for (int c = threadIdx.x; c < dim; c += 128) store(value[c] * inv * weight[c], x[c]);
}
// x += (y + bias) * scale; out = rms_norm(x) * weight, the input of the next layer. No out: only the first.
__global__ void residual_norm_kernel(float * x, const half * y, half * out, int dim, const float * bias, const float * scale, const float * weight, float eps) {
    __shared__ float part[128], value[MAX_ROW];
    x += (size_t) blockIdx.x * dim; y += (size_t) blockIdx.x * dim;
    float s = 0;
    for (int c = threadIdx.x; c < dim; c += 128) {
        const float v = x[c] + (load(y[c]) + (bias ? bias[c] : 0.0f)) * scale[c];
        x[c] = value[c] = v;
        s += v * v;
    }
    if (!out) return;
    const float inv = inverse_rms(s, part, dim, eps);
    out += (size_t) blockIdx.x * dim;
    for (int c = threadIdx.x; c < dim; c += 128) store(value[c] * inv * weight[c], out[c]);
}
// gate = silu(gate) * up
__global__ void gate_kernel(half * gate, const half * up, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const float g = load(gate[e]);
    store(g / (1.0f + expf(-g)) * load(up[e]), gate[e]);
}

// Row: a position, the sines of its coordinates times each factor, the cosines
__global__ void fourier_kernel(const float3 * p, int n, const float * factor, int freqs, half * out) {
    const int width = 3 + 6 * freqs;
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t) n * width) return;
    const float3 q = p[e / width];
    const int c = e % width;
    auto axis = [&](int a) { return a == 0 ? q.x : a == 1 ? q.y : q.z; };
    if (c < 3) { store(axis(c), out[e]); return; }
    const int f = (c - 3) % (3 * freqs);
    const float angle = axis(f / freqs) * factor[f % freqs];
    store(c - 3 < 3 * freqs ? sinf(angle) : cosf(angle), out[e]);
}

unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }

// Which rows attend to each other: 'order' lists the voxels window by window, 'start' where each window begins.
struct Windows {
    DeviceArray<int> order, start;
    int count = 0, longest = 0;
    Windows(const std::vector<Voxel> & voxels, int shift) {
        std::map<std::array<int, 3>, std::vector<int>> cells;
        for (size_t i = 0; i < voxels.size(); i++)
            cells[{ (voxels[i].x + shift) >> 3, (voxels[i].y + shift) >> 3, (voxels[i].z + shift) >> 3 }].push_back((int) i);
        std::vector<int> o, s { 0 };
        for (auto & c : cells) {
            o.insert(o.end(), c.second.begin(), c.second.end());
            s.push_back((int) o.size());
            longest = std::max(longest, (int) c.second.size());
        }
        count = (int) cells.size();
        order = DeviceArray<int>(o.size()); order.upload(o.data());
        start = DeviceArray<int>(s.size()); start.upload(s.data());
    }
};

template <class T> struct Span { T * p = nullptr; size_t n = 0; operator T *() const { return p; } };

// FLITO_PROFILE=1: waits for the GPU after every kind of work and adds the time up. Slower overall.
struct Profile {
    const bool on = getenv("FLITO_PROFILE") != nullptr;
    std::map<std::string, double> ms;
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void mark(const char * what, cudaStream_t s) {
        if (!on) return;
        cudaStreamSynchronize(s);
        const auto now = std::chrono::steady_clock::now();
        ms[what] += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
    }
    ~Profile() { for (auto & m : ms) printf("    %-10s %8.1f ms\n", m.first.c_str(), m.second); }
};

void attention(int head_dim, const AttentionArgs & a, cudaStream_t s) {
    (head_dim == 32 ? attention_32 : head_dim == 64 ? attention_64 : head_dim == 128 ? attention_128 : throw std::runtime_error("no attention kernel for this head size"))(a, s);
}

struct Net {
    Profile profile;
    const GpuWeights * w; // component the names refer to
    cudaStream_t stream;
    Blas blas;
    int dim;              // width of the residual stream
    int heads = 1;
    DeviceArray<half>  own;
    Span<half> h;               // matmul input of a chunk
    Span<half> y;               // matmul output of a chunk
    DeviceArray<half>  q, k, v; // whole sequences
    DeviceArray<float> lse, bias; // bias: see attend
    DeviceArray<half>  expanded;  // the quantized matrix in use

    // widest: columns of the widest matmul input and output. 0 and 0: the caller sets h and y.
    Net(const GpuWeights & weights, int d, int widest_in, int widest_out)
        : w(&weights), stream(weights.stream()), dim(d), own((size_t) CHUNK * (widest_in + widest_out)), bias(d) {
        h = { own.p, (size_t) CHUNK * widest_in };
        y = { own.p + h.n, (size_t) CHUNK * widest_out };
        blas_check(cublasSetStream(blas.h, stream));
    }

    const float * vec(const std::string & n) const { return w->f32(n); }
    const float * vec_or_null(const std::string & n) const { return w->has(n) ? w->f32(n) : nullptr; }

    // out row = weight * x row, for half x and half or quantized weight, half or float out; stride: columns between rows of out
    template <class Out> int matmul(const std::string & name, const half * x, Out * out, int rows, int stride = 0) {
        GpuWeights::Tensor t = w->get(name + ".weight");
        const bool rough = ggml_is_quantized(t.type), half_sums = gpu_likes_half_sums();
        if (rough) {
            const size_t n = (size_t) t.ne[0] * t.ne[1];
            if (expanded.n < n) expanded = DeviceArray<half>(n);
            expand(t.type, t.p, expanded, n, stream);
            profile.mark("expand", stream);
            t.p = expanded; t.type = GGML_TYPE_F16;
        }
        if (t.type != GGML_TYPE_F16) throw std::runtime_error(name + ".weight must be F16: convert with --type f16");
        const int in = (int) t.ne[0], cols = (int) t.ne[1];
        const float one = 1, zero = 0;
        // cuBLAS's all-half sums are faster still. Their error is nothing next to that of quantized weights.
        if (half_sums && !t.arranged && !(rough && sizeof(Out) == 2) && half_gemm((const half *) t.p, x, out, rows, in, cols, stride ? stride : cols, stream)) {
            profile.mark("matmul", stream);
            return cols;
        }
        if (half_sums && rough && sizeof(Out) == 2) { // the error of all-half sums is nothing next to that of the quantization
            const half one16 = __float2half(1.0f), zero16 = __float2half(0.0f);
            blas_check(cublasGemmEx(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, in, &one16, t.p, CUDA_R_16F, in, x, CUDA_R_16F, in, &zero16, out, CUDA_R_16F, stride ? stride : cols, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
            profile.mark("matmul", stream);
            return cols;
        }
        blas_check(cublasGemmEx(blas.h, t.arranged ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, in, &one, t.p, CUDA_R_16F, t.arranged ? cols : in, x, CUDA_R_16F, in, &zero,
                                out, sizeof(Out) == 2 ? CUDA_R_16F : CUDA_R_32F, stride ? stride : cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        profile.mark("matmul", stream);
        return cols;
    }
    // Same in float32, for the few F32 weights; patch embeddings are convolutions stored as [c][y][x] rows
    int matmul32(const std::string & name, const float * x, float * out, int rows) {
        const GpuWeights::Tensor t = w->get(name + ".weight");
        if (t.type != GGML_TYPE_F32) throw std::runtime_error(name + ".weight must be F32");
        const bool conv = t.ne[3] > 1;
        const int in = (int) (conv ? t.ne[0] * t.ne[1] * t.ne[2] : t.ne[0]), cols = (int) (conv ? t.ne[3] : t.ne[1]);
        const float one = 1, zero = 0;
        blas_check(cublasSgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, in, &one, (const float *) t.p, in, x, in, &zero, out, cols));
        return cols;
    }
    template <bool Center, class In, class Out>
    void norm(const In * x, const int * order, Out * out, int rows, int cols, const float * pre, const float * weight, const float * post, float eps) {
        norm_kernel<Center><<<rows, 128, 0, stream>>>(x, order, out, cols, pre, weight, post, eps);
        profile.mark("norm", stream);
    }
    template <class In, class Out> void layer_norm(const std::string & n, const In * x, const int * order, Out * out, int rows, int cols, float eps) {
        norm<true>(x, order, out, rows, cols, nullptr, vec(n + ".weight"), vec(n + ".bias"), eps);
    }
    template <class In, class Out> void act(const In * x, Out * out, int rows, int cols, const float * bias, Act a) {
        const size_t n = (size_t) rows * cols;
        act_kernel<<<blocks(n), 256, 0, stream>>>(x, out, n, cols, bias, a);
        profile.mark("act", stream);
    }
    void swiglu(const half * x, half * out, int rows, int cols, const float * bias) {
        const size_t n = (size_t) rows * cols;
        swiglu_kernel<<<blocks(n), 256, 0, stream>>>(x, out, n, cols, bias);
        profile.mark("swiglu", stream);
    }
    template <class In> void residual(float * x, int first, const int * order, const In * add, int rows, const float * bias, const float * scale) {
        const size_t n = (size_t) rows * dim;
        residual_kernel<<<blocks(n), 256, 0, stream>>>(order ? x : x + (size_t) first * dim, order ? order + first : nullptr, add, n, dim, bias, scale);
        profile.mark("residual", stream);
    }
    template <class F> static void chunks(int n, F f) { for (int i = 0; i < n; i += CHUNK) f(i, std::min(CHUNK, n - i)); }

    // Allocates q, k, v for attention of up to nq queries and nk keys, 'inner' wide.
    void reserve(int nq, int nk, int inner) {
        q = DeviceArray<half>((size_t) nq * inner);
        k = DeviceArray<half>((size_t) nk * inner);
        v = DeviceArray<half>((size_t) nk * inner);
        lse = DeviceArray<float>((size_t) heads * nq);
    }
    // q or k: project the prepared chunk in h, add the bias and RMS-normalize if the network does.
    void project(const std::string & p, const char * to, const char * norm_name, DeviceArray<half> & out, int first, int rows) {
        const int cols = (int) w->get(p + to + ".weight").ne[1];
        const std::string n = p + norm_name + ".weight";
        const float * b = vec_or_null(p + to + ".bias");
        half * o = out + (size_t) first * cols;
        const bool normed = w->has(n);
        if (!normed && !b) { matmul(p + to, h, o, rows); return; }
        matmul(p + to, h, y.p, rows);
        if (normed) norm<false>(y.p, nullptr, o, rows, cols, b, vec(n), nullptr, 1e-8f);
        else        act(y.p, o, rows, cols, b, NONE);
    }
    void project_v(const std::string & name, int first, int rows) { matmul(name, h, v + (size_t) first * w->get(name + ".weight").ne[1], rows); }
    // Attention weights sum to 1, so a bias on v is the same as adding it to the result, and adds the constant W_out * bias
    // to the output projection. Returns the output projection's bias with that included.
    const float * output_bias(const std::string & v_name, const std::string & out_name) {
        const float * vb = vec_or_null(v_name + ".bias"), * ob = vec_or_null(out_name + ".bias");
        if (!vb) return ob;
        act(vb, h.p, 1, (int) w->get(out_name + ".weight").ne[0], nullptr, NONE);
        matmul(out_name, h, bias.p, 1);
        if (ob) act(bias.p, bias.p, 1, dim, ob, NONE);
        return bias;
    }
    struct Names { const char * q = "to_q", * k = "to_k", * v = "to_v", * out = "to_out.0"; };

    // x += scale * attention(prepare(x)). prepare(first, rows) fills h with normalized rows of x. With context, k and v
    // come from 'context_rows' prepared by the second function instead.
    template <class P, class C>
    void attend(const std::string & p, float * x, int n, const Windows * win, const float * scale, P prepare, int context_rows, C context, Names names = {}) {
        chunks(n, [&](int i, int m) {
            prepare(i, m);
            project(p, names.q, "norm_q", q, i, m);
            if (!context_rows) { project(p, names.k, "norm_k", k, i, m); project_v(p + names.v, i, m); }
        });
        chunks(context_rows, [&](int i, int m) { context(i, m); project(p, names.k, "norm_k", k, i, m); project_v(p + names.v, i, m); });
        const int inner = (int) w->get(p + names.q + ".weight").ne[1], d = inner / heads;
        AttentionArgs a { q.p, k.p, v.p, q.p, heads, n, context_rows ? context_rows : n };
        if (win) { a.start = win->start; a.windows = win->count; a.longest = win->longest; }
        a.lse = lse;
        a.normed = w->has(p + "norm_q.weight") && w->has(p + "norm_k.weight");
        attention(d, a, stream);
        profile.mark("attention", stream);
        const float * b = output_bias(p + names.v, p + names.out);
        chunks(n, [&](int i, int m) {
            matmul(p + names.out, q + (size_t) i * inner, y.p, m);
            residual(x, i, win ? win->order.p : nullptr, y.p, m, b, scale);
        });
    }
    // Packed SwiGLU: proj_in gives [gate, up]
    template <class P> void ff_swiglu(const std::string & p, float * x, int n, P prepare) {
        chunks(n, [&](int i, int m) {
            prepare(i, m);
            const int cols = matmul(p + ".proj_in", h, y.p, m);
            swiglu(y.p, h, m, cols / 2, vec_or_null(p + ".proj_in.bias"));
            matmul(p + ".proj_out", h, y.p, m);
            residual(x, i, nullptr, y.p, m, vec_or_null(p + ".proj_out.bias"), nullptr);
        });
    }
    template <class P> void ff_gelu(const std::string & p, float * x, int n, Act a, const float * scale, P prepare) {
        chunks(n, [&](int i, int m) {
            prepare(i, m);
            const int cols = matmul(p + ".fc1", h, y.p, m);
            act(y.p, h.p, m, cols, vec(p + ".fc1.bias"), a);
            matmul(p + ".fc2", h, y.p, m);
            residual(x, i, nullptr, y.p, m, vec(p + ".fc2.bias"), scale);
        });
    }
    // LayerNorm, SwiGLU, LayerNorm, Linear, for up to CHUNK rows. out may be x.
    void output_head(const std::string & p, const float * x, float * out, int rows) {
        layer_norm(p + ".norm_in", x, nullptr, h.p, rows, dim, 1e-6f);
        matmul(p + ".mlp.proj_in", h, y.p, rows);
        swiglu(y.p, h, rows, dim, vec_or_null(p + ".mlp.proj_in.bias"));
        matmul(p + ".mlp.proj_out", h, y.p, rows);
        act(y.p, y.p, rows, dim, vec_or_null(p + ".mlp.proj_out.bias"), NONE);
        layer_norm(p + ".norm_out", y.p, nullptr, h.p, rows, dim, 1e-6f);
        const int cols = matmul(p + ".proj_out", h, out, rows);
        act(out, out, rows, cols, vec(p + ".proj_out.bias"), NONE);
    }
    void finish() { CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaStreamSynchronize(stream)); }
};

DeviceArray<float> on_gpu(const std::vector<float> & v) { DeviceArray<float> d(v.size()); d.upload(v.data()); return d; }

} // namespace
