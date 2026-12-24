#include "motion.hpp"
#include "net.cuh"
#include <random>

namespace {

constexpr int MAX_LEN = 64, ROWS = 2048;

// Attention inside short sequences: sequence s has the rows first(s) + i * stride, i < len. One block per sequence and head,
// one thread per query. Halves are converted once: that is slow next to the arithmetic.
struct Sequences { int len, stride, inner, outer_stride; }; // see first
struct Positions { const float * cos = nullptr, * sin = nullptr; }; // [len][64]
constexpr int D = 64;
__device__ void norm_and_turn(float * x, const float * weight, const float * cos_, const float * sin_) { // RMS norm, then rotary embedding
    float sum = 0;
    for (int d = 0; d < D; d++) sum += x[d] * x[d];
    const float inv = 1.0f / sqrtf(sum / D + 1e-6f);
    for (int d = 0; d < D / 2; d++) {
        const int e = d + D / 2;
        const float a = x[d] * inv * weight[d], b = x[e] * inv * weight[e];
        x[d] = a * cos_[d] - b * sin_[d];
        x[e] = b * cos_[e] + a * sin_[e];
    }
}
__global__ void sequence_kernel(const half * qkv, half * out, Sequences at, int heads, const float * qkv_bias, const float * q_weight, const float * k_weight,
                                Positions rope, const float * bias, float scale) {
    __shared__ float k[MAX_LEN * D], v[MAX_LEN * D];
    const int t = threadIdx.x, head = blockIdx.x, s = blockIdx.y, len = at.len, C = heads * D;
    const size_t first = (size_t) (s / at.inner) * at.outer_stride + (at.stride == 1 ? (size_t) (s % at.inner) * len : s % at.inner), row = first + (size_t) t * at.stride;
    float q[D];
    if (t < len) {
        const half * in = qkv + row * 3 * C + head * D;
        auto read = [&](int part, int d) { return __half2float(in[part * C + d]) + (qkv_bias ? qkv_bias[part * C + head * D + d] : 0.0f); };
        const float * c = rope.cos + t * D, * n = rope.sin + t * D;
        for (int d = 0; d < D; d++) v[t * D + d] = read(2, d);
        for (int d = 0; d < D; d++) q[d] = read(1, d);
        if (k_weight) norm_and_turn(q, k_weight, c, n);
        for (int d = 0; d < D; d++) k[t * D + d] = q[d];
        for (int d = 0; d < D; d++) q[d] = read(0, d);
        if (q_weight) norm_and_turn(q, q_weight, c, n);
        for (int d = 0; d < D; d++) q[d] *= scale;
    }
    __syncthreads();
    if (t >= len) return;
    if (bias) bias += ((size_t) head * len + t) * len;
    float sum[D], top = -1e30f, total = 0; // top: of the scores so far; the sums are relative to exp(top)
    for (int d = 0; d < D; d++) sum[d] = 0;
    for (int j = 0; j < len; j++) {
        float x = bias ? bias[j] : 0.0f;
        for (int d = 0; d < D; d++) x += q[d] * k[j * D + d];
        if (x > top) {
            const float f = expf(top - x);
            for (int d = 0; d < D; d++) sum[d] *= f;
            total *= f;
            top = x;
        }
        const float w = expf(x - top);
        total += w;
        for (int d = 0; d < D; d++) sum[d] += w * v[j * D + d];
    }
    out += row * C + head * D;
    for (int d = 0; d < D; d++) out[d] = __float2half(sum[d] / total);
}

// nn.MultiheadAttention with few queries: q [groups][nq][512], k and v [groups][stride][512], of which the first nk count; 4 heads
__global__ void query_kernel(const half * q, const half * k, const half * v, int nq, int nk, int stride, const float * bias, half * out) {
    constexpr int D = 128, C = 512; // heads twice as wide as elsewhere
    __shared__ float part[D], mine[D];
    float score[MAX_LEN];
    const int t = threadIdx.x, head = blockIdx.x, group = blockIdx.y / nq, i = blockIdx.y;
    mine[t] = __half2float(q[(size_t) i * C + head * D + t]) + bias[head * D + t];
    k += (size_t) group * stride * C + head * D; v += (size_t) group * stride * C + head * D;
    float top = -1e30f, sum = 0, x = 0;
    for (int j = 0; j < nk; j++) {
        part[t] = mine[t] * (__half2float(k[j * C + t]) + bias[C + head * D + t]);
        __syncthreads();
        for (int s = D / 2; s > 0; s >>= 1) { if (t < s) part[t] += part[t + s]; __syncthreads(); }
        score[j] = part[0] * 0.08838834764831845f; // 1 / sqrt(128)
        top = fmaxf(top, score[j]);
        __syncthreads();
    }
    for (int j = 0; j < nk; j++) sum += score[j] = expf(score[j] - top);
    for (int j = 0; j < nk; j++) x += score[j] / sum * (__half2float(v[j * C + t]) + bias[2 * C + head * D + t]);
    out[(size_t) i * C + head * D + t] = __float2half(x);
}

// y = rms_norm(x) * weight * (1 + scale) + shift. mod: [2][...][dim]; the first 'per_half' rows take the first entry.
__global__ void modulated_norm_kernel(const float * x, int first, int per_half, int dim, const float * weight, const float * mod, int mod_stride, half * y) {
    __shared__ float part[128];
    const int t = threadIdx.x, row = first + blockIdx.x;
    x += (size_t) row * dim; y += (size_t) blockIdx.x * dim;
    if (mod) mod += (size_t) (row / per_half) * mod_stride;
    float s = 0;
    for (int c = t; c < dim; c += 128) s += x[c] * x[c];
    part[t] = s;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
    const float inv = 1.0f / sqrtf(part[0] / dim + 1e-6f);
    for (int c = t; c < dim; c += 128) {
        float v = x[c] * inv * (weight ? weight[c] : 1.0f);
        if (mod) v = v * (1.0f + mod[dim + c]) + mod[c];
        y[c] = __float2half(v);
    }
}
// x += (y + bias) * gate
template <class In> __global__ void gated_kernel(float * x, const In * y, int first, size_t n, int per_half, int dim, const float * bias, const float * gate, int mod_stride) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int row = first + (int) (e / dim), c = e % dim;
    x[(size_t) row * dim + c] += (load(y[e]) + (bias ? bias[c] : 0.0f)) * (gate ? gate[(size_t) (row / per_half) * mod_stride + c] : 1.0f);
}
// Both halves of the batch: the rest pose as frame 0, then the embedded frames, each plus what is known of its joint
__global__ void tokens_kernel(const float * rest, const float * frames, const float * joint, int joints, int rows, int dim, float * x) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x, n = (size_t) rows * dim;
    if (e >= n) return;
    const float v = (e < (size_t) joints * dim ? rest[e] : frames[e - (size_t) joints * dim]) + joint[e % ((size_t) joints * dim)];
    x[e] = v;
    x[n + e] = v;
}
// v = without + guidance * (with - without), skipping frame 0; y = x + step * v
__global__ void step_kernel(const float * x, const float * with_, const float * without, int n, float guidance, float step, float * y) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) y[e] = (x ? x[e] : 0.0f) + step * (without[e] + guidance * (with_[e] - without[e]));
}
// x += a * v + b * before
__global__ void advance_kernel(float * x, const float * v, const float * before, int n, float a, float b) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) x[e] += a * v[e] + (b != 0 ? b * before[e] : 0.0f);
}
// rows of joint 0, one per frame
__global__ void root_rows_kernel(const half * x, int joints, int dim, int frames, half * y) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < frames * dim) y[e] = x[(size_t) (e / dim) * joints * dim + e % dim];
}
__global__ void put_root_kernel(const float * from, int joints, int dim, int frames, float * x) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < frames * dim) x[(size_t) (e / dim) * joints * dim + e % dim] = from[e];
}

// rows of [a, b], packed to gelu(a) * b
__global__ void t5_gate_kernel(const half * x, half * y, int n, int width) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n * width) return;
    const half * row = x + (size_t) (e / width) * 2 * width;
    const float a = load(row[e % width]), b = load(row[width + e % width]);
    store(0.5f * a * (1.0f + tanhf(0.79788456080286535588f * (a + 0.044715f * a * a * a))) * b, y[e]);
}

// Small layers on the CPU
struct Host {
    std::unordered_map<std::string, ggml_tensor *> t;
    const float * f32(const std::string & n) const {
        const auto i = t.find(n);
        if (i == t.end() || i->second->type != GGML_TYPE_F32) throw std::runtime_error("the motion model lacks " + n);
        return (const float *) i->second->data;
    }
    std::vector<float> linear(const std::string & n, const std::vector<float> & x) const {
        const float * w = f32(n + ".weight"), * b = f32(n + ".bias");
        std::vector<float> y(t.at(n + ".weight")->ne[1]);
        for (size_t o = 0; o < y.size(); o++) { y[o] = b[o]; for (size_t i = 0; i < x.size(); i++) y[o] += w[o * x.size() + i] * x[i]; }
        return y;
    }
};
std::vector<float> gelu(std::vector<float> v) { for (float & x : v) x = 0.5f * x * (1 + std::erf(x * (float) M_SQRT1_2)); return v; }

// Eigenvectors of a symmetric matrix, by ascending eigenvalue: Jacobi's method
std::vector<std::vector<double>> eigenvectors(std::vector<double> a, int n) {
    std::vector<double> v((size_t) n * n);
    for (int i = 0; i < n; i++) v[i * n + i] = 1;
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0;
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
        if (off < 1e-22) break;
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
            if (std::fabs(a[p * n + q]) < 1e-300) continue;
            const double h = (a[q * n + q] - a[p * n + p]) / (2 * a[p * n + q]), t = (h >= 0 ? 1 : -1) / (std::fabs(h) + std::sqrt(h * h + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < n; k++) { const double x = a[k * n + p], y = a[k * n + q]; a[k * n + p] = c * x - s * y; a[k * n + q] = s * x + c * y; }
            for (int k = 0; k < n; k++) { const double x = a[p * n + k], y = a[q * n + k]; a[p * n + k] = c * x - s * y; a[q * n + k] = s * x + c * y; }
            for (int k = 0; k < n; k++) { const double x = v[k * n + p], y = v[k * n + q]; v[k * n + p] = c * x - s * y; v[k * n + q] = s * x + c * y; }
        }
    }
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int x, int y) { return a[x * n + x] < a[y * n + y]; });
    std::vector<std::vector<double>> r;
    for (int i : order) { std::vector<double> e(n); for (int k = 0; k < n; k++) e[k] = v[k * n + i]; r.push_back(e); }
    return r;
}

} // namespace

struct MotionNet::State {
    const Weights & file;
    Host host;
    GpuWeights w;
    Net net;
    int dim, layers, heads, frames, joints, rows, mlp;
    DeviceArray<float> spatial_cos, spatial_sin, time_cos, time_sin, bias, joint, rest, pooled;
    DeviceArray<float> x, embedded, out;
    DeviceArray<half> qkv, attended;
    half * gated;

    State(const Weights & f, const MotionSkeleton & s) : file(f), host { f.tensors("motion") }, w(f, "motion"), net(w, f.i32("motion.dim"), 0, 0) {
        dim = file.i32("motion.dim"); layers = file.i32("motion.layers"); heads = file.i32("motion.heads"); frames = file.i32("motion.frames");
        joints = (int) s.rest.size();
        if (joints < 5 || joints > MAX_LEN) throw CannotAnimate("a skeleton of " + std::to_string(joints) + " joints cannot be animated, only 5 to 64");
        if (dim != heads * 64 || dim != 512 || frames + 1 > MAX_LEN) throw std::runtime_error("this motion model has other dimensions");
        rows = (frames + 1) * joints;
        mlp = (int) w.get("blocks.0.mlp.w3.weight").ne[0];
        net.own = DeviceArray<half>((size_t) ROWS * (dim + 3 * mlp));
        net.h = { net.own.p, (size_t) ROWS * dim };
        net.y = { net.own.p + net.h.n, (size_t) ROWS * 2 * mlp };
        gated = net.y.p + net.y.n;
        x = DeviceArray<float>((size_t) 2 * rows * dim);
        embedded = DeviceArray<float>((size_t) frames * joints * dim);
        out = DeviceArray<float>((size_t) 2 * rows * MOTION_CHANNELS);
        qkv = DeviceArray<half>((size_t) 2 * rows * 3 * dim);
        attended = DeviceArray<half>((size_t) 2 * rows * dim);
        topology(s);
        rest_pose(s);
        net.finish();
    }

    void topology(const MotionSkeleton & s) {
        const int n = joints, K = file.i32("motion.eigenvectors");
        std::vector<double> lap((size_t) n * n);
        std::vector<int> degree(n), hops((size_t) n * n, 5), kids(n);
        for (int i = 1; i < n; i++) { degree[i]++; degree[s.parents[i]]++; kids[s.parents[i]]++; }
        for (int i = 0; i < n; i++) lap[i * n + i] = degree[i] > 0;
        for (int i = 1; i < n; i++) { const int p = s.parents[i]; lap[i * n + p] = lap[p * n + i] = -1 / std::sqrt((double) degree[i] * degree[p]); }
        for (int i = 0; i < n; i++) { // parents come first, so distances to earlier joints are known
            hops[i * n + i] = 0;
            for (int j = 0; j < i; j++) hops[i * n + j] = hops[j * n + i] = std::min(5, hops[s.parents[i] * n + j] + 1);
        }
        const auto vectors = eigenvectors(lap, n);
        std::vector<float> c((size_t) n * 64), si((size_t) n * 64);
        for (int j = 0; j < n; j++) {
            std::vector<float> all;
            for (int k = 1; k <= K; k++) {
                const float v = k < n ? (float) vectors[k][j] : 0;
                const std::string p = "rope_j.spectral_encoder.phi.";
                const std::vector<float> a = host.linear(p + "2", gelu(host.linear(p + "0", { v }))), b = host.linear(p + "2", gelu(host.linear(p + "0", { -v })));
                for (size_t i = 0; i < a.size(); i++) all.push_back(a[i] + b[i]);
            }
            const std::vector<float> angle = host.linear("rope_j.spectral_encoder.rho.2", gelu(host.linear("rope_j.spectral_encoder.rho.0", all)));
            for (int i = 0; i < 64; i++) { c[j * 64 + i] = std::cos(angle[i % 32]); si[j * 64 + i] = std::sin(angle[i % 32]); }
        }
        spatial_cos = on_gpu(c); spatial_sin = on_gpu(si);
        const float base = ((int) (8 * (frames + 1) / M_PI) / 100 + 1) * 100;
        c.resize((size_t) (frames + 1) * 64); si.resize(c.size());
        for (int f = 0; f <= frames; f++) for (int i = 0; i < 64; i++) { const float a = f / std::pow(base, (i % 32) / 32.0f); c[f * 64 + i] = std::cos(a); si[f * 64 + i] = std::sin(a); }
        time_cos = on_gpu(c); time_sin = on_gpu(si);

        std::vector<float> all;
        for (int b = 0; b < layers; b++) {
            const std::string p = "blocks." + std::to_string(b) + ".s_attn.graph_";
            auto table = [&](const std::string & name, int count) { // [count][heads]
                const float * e = host.f32(p + name + "_embedding.weight"), scale = *host.f32(p + name + "_scale");
                std::vector<std::vector<float>> r;
                for (int i = 0; i < count; i++) { r.push_back(host.linear(p + name + "_proj", std::vector<float>(e + i * dim / 4, e + (i + 1) * dim / 4))); for (float & v : r.back()) v *= scale; }
                return r;
            };
            const auto far = table("dist", 6), rel = table("rel", 6);
            for (int h = 0; h < heads; h++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
                const int pi = s.parents[i], pj = s.parents[j];
                const int r = i == j ? (kids[i] ? 0 : 5) : pj == i ? 2 : pi == j ? 1 : pi >= 0 && pi == pj ? 3 : 4;
                all.push_back(far[hops[i * n + j]][h] + rel[r][h]);
            }
        }
        bias = on_gpu(all);
    }

    // Linear, SiLU, Linear on rows [m][in]
    template <class Out> void two_layers(const std::string & n, const float * in, int m, int width, Out * to) {
        net.act(in, net.h.p, m, width, nullptr, NONE);
        two_layers(n, net.h.p, m, to);
    }
    template <class Out> void two_layers(const std::string & n, const half * in, int m, Out * to) {
        const int mid = net.matmul(n + ".0", in, net.y.p, m);
        half * hidden = net.y.p + (size_t) m * mid;
        net.act(net.y.p, hidden, m, mid, net.vec(n + ".0.bias"), SILU);
        const int cols = net.matmul(n + ".2", hidden, to, m);
        net.act(to, to, m, cols, net.vec(n + ".2.bias"), NONE);
    }
    // q, k or v of an nn.MultiheadAttention; its bias is added in query_kernel
    void in_proj(const std::string & n, int part, const half * in, int m, half * to) {
        const GpuWeights::Tensor t = w.get(n + ".in_proj_weight", { dim, 3 * dim });
        const float one = 1, zero = 0;
        blas_check(cublasGemmEx(net.blas.h, CUBLAS_OP_T, CUBLAS_OP_N, dim, m, dim, &one, (const half *) t.p + (size_t) part * dim * dim, CUDA_R_16F, dim,
                                in, CUDA_R_16F, dim, &zero, to, CUDA_R_16F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    void rest_pose(const MotionSkeleton & s) {
        const float * mean = host.f32("mean"), * sd = host.f32("std");
        std::vector<float> f, parent;
        for (int j = 0; j < joints; j++) for (int c = 0; c < MOTION_CHANNELS; c++) {
            const int k = (j ? MOTION_CHANNELS : 0) + c;
            f.push_back(((c < 3 ? s.rest[j][c] : c == 3 || c == 7 ? 1.0f : 0.0f) - mean[k]) / sd[k]);
        }
        for (int j = 0; j < joints; j++) for (int c = 0; c < MOTION_CHANNELS; c++) parent.push_back(f[(size_t) std::max(s.parents[j], 0) * MOTION_CHANNELS + c]);
        const DeviceArray<float> own = on_gpu(f), above = on_gpu(parent);
        rest = DeviceArray<float>((size_t) joints * dim);
        {
            DeviceArray<float> a((size_t) joints * dim), b((size_t) joints * dim), both((size_t) joints * 2 * dim), root(dim);
            two_layers("input_layer.joint_tpos_embedder", own.p, joints, MOTION_CHANNELS, a.p);
            two_layers("input_layer.parent_tpos_embedder", above.p, joints, MOTION_CHANNELS, b.p);
            CUDA_CHECK(cudaMemcpy2DAsync(both, 8 * dim, a, 4 * dim, 4 * dim, joints, cudaMemcpyDeviceToDevice, net.stream));
            CUDA_CHECK(cudaMemcpy2DAsync(both + dim, 8 * dim, b, 4 * dim, 4 * dim, joints, cudaMemcpyDeviceToDevice, net.stream));
            two_layers("input_layer.tpos_fuse", both.p, joints, 2 * dim, rest.p);
            two_layers("input_layer.root_tpos_embedder", own.p, 1, MOTION_CHANNELS, root.p);
            CUDA_CHECK(cudaMemcpyAsync(rest, root, dim * 4, cudaMemcpyDeviceToDevice, net.stream));
            net.finish();
        }
        // Its summary: a few learned queries look at all joints
        const int nq = file.i32("motion.queries");
        const std::string p = "tpos_pool.pool.";
        DeviceArray<half> q((size_t) nq * dim), k((size_t) joints * dim), v((size_t) joints * dim), a((size_t) nq * dim);
        DeviceArray<float> queries((size_t) nq * dim), mean_query(dim);
        CUDA_CHECK(cudaMemcpyAsync(queries, w.f32(p + "queries"), queries.n * 4, cudaMemcpyDeviceToDevice, net.stream));
        net.norm<false>(queries.p, nullptr, net.h.p, nq, dim, nullptr, net.vec(p + "norm_q.weight"), nullptr, 1e-6f);
        in_proj(p + "cross_attn", 0, net.h, nq, q);
        net.norm<false>(rest.p, nullptr, net.h.p, joints, dim, nullptr, net.vec(p + "norm_kv.weight"), nullptr, 1e-6f);
        in_proj(p + "cross_attn", 1, net.h, joints, k);
        in_proj(p + "cross_attn", 2, net.h, joints, v);
        query_kernel<<<dim3(4, nq), 128, 0, net.stream>>>(q, k, v, nq, joints, joints, w.f32(p + "cross_attn.in_proj_bias"), a);
        net.matmul(p + "cross_attn.out_proj", a, net.y.p, nq);
        net.residual(queries, 0, nullptr, net.y.p, nq, net.vec(p + "cross_attn.out_proj.bias"), nullptr);
        net.norm<false>(queries.p, nullptr, net.h.p, nq, dim, nullptr, net.vec(p + "norm_ff.weight"), nullptr, 1e-6f);
        const int wide = net.matmul(p + "ffn.w12", net.h, net.y.p, nq);
        net.swiglu(net.y.p, gated, nq, wide / 2, net.vec(p + "ffn.w12.bias"));
        net.matmul(p + "ffn.w3", gated, net.y.p, nq);
        net.residual(queries, 0, nullptr, net.y.p, nq, net.vec(p + "ffn.w3.bias"), nullptr);
        net.finish();
        std::vector<float> host_queries(queries.n), average(dim);
        queries.download(host_queries.data());
        for (int i = 0; i < nq; i++) for (int c = 0; c < dim; c++) average[c] += host_queries[(size_t) i * dim + c] / nq;
        mean_query.upload(average.data());
        net.norm<false>(mean_query.p, nullptr, net.h.p, 1, dim, nullptr, net.vec(p + "norm_out.weight"), nullptr, 1e-6f);
        pooled = DeviceArray<float>(dim);
        net.matmul(p + "out_proj", net.h, pooled.p, 1);
        net.act(pooled.p, pooled.p, 1, dim, net.vec(p + "out_proj.bias"), NONE);

        // What a joint is called and how deep it sits
        const std::vector<std::string> known = file.strings("motion.labels");
        const float * table = host.f32("label_embeddings");
        const int width = (int) host.t.at("label_embeddings")->ne[0], deepest = file.i32("motion.max_depth");
        std::vector<float> names;
        std::vector<int> depth(joints);
        for (int j = 0; j < joints; j++) {
            const size_t i = std::find(known.begin(), known.end(), s.labels[j]) - known.begin();
            names.insert(names.end(), table + (i < known.size() ? i : 0) * width, table + ((i < known.size() ? i : 0) + 1) * width);
            if (j) depth[j] = std::min(depth[s.parents[j]] + 1, deepest);
        }
        const DeviceArray<float> names_gpu = on_gpu(names);
        const half * depths = (const half *) w.get("depth_embedding.weight").p;
        joint = DeviceArray<float>((size_t) joints * dim);
        if ((size_t) joints * width > net.h.n) throw std::runtime_error("too many joints");
        net.act(names_gpu.p, net.h.p, joints, width, nullptr, NONE);
        net.matmul("joint_name_embedder", net.h, joint.p, joints);
        net.act(joint.p, joint.p, joints, dim, net.vec("joint_name_embedder.bias"), NONE);
        for (int j = 0; j < joints; j++) net.residual(joint, j, nullptr, depths + (size_t) depth[j] * dim, 1, nullptr, nullptr);
        net.finish();
    }

    // The modulation of every layer at every time: [times][2][layers][9 * dim], then the final layer's [times][2][2 * dim]
    struct Modulation { std::vector<DeviceArray<float>> layer; DeviceArray<float> last; };
    Modulation modulation(const std::vector<float> & caption, const std::vector<float> & times) {
        const int n = 2 * (int) times.size(), width = (int) caption.size();
        if (n > ROWS / 4) throw std::runtime_error("too many steps");
        std::vector<float> wave((size_t) n * 256), text((size_t) n * width);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 128; j++) { const float a = times[i / 2] * std::exp(-std::log(10000.0f) * j / 128); wave[i * 256 + j] = std::cos(a); wave[i * 256 + 128 + j] = std::sin(a); }
            if (i % 2 == 0) std::copy(caption.begin(), caption.end(), &text[(size_t) i * width]);
        }
        DeviceArray<float> y((size_t) n * dim), waves = on_gpu(wave), texts = on_gpu(text);
        two_layers("time_embedder.mlp", waves.p, n, 256, y.p);
        net.act(texts.p, net.h.p, n, width, nullptr, NONE);
        net.matmul("cond_embedder", net.h, net.y.p, n);
        net.residual(y, 0, nullptr, net.y.p, n, net.vec("cond_embedder.bias"), nullptr);
        for (int i = 0; i < n; i++) net.residual(y, i, nullptr, pooled.p, 1, nullptr, nullptr);
        DeviceArray<half> driver((size_t) n * dim);
        net.act(y.p, driver.p, n, dim, nullptr, SILU);
        Modulation m;
        for (int b = 0; b <= layers; b++) {
            const std::string p = b < layers ? "blocks." + std::to_string(b) + ".ada" : "final_layer.ada";
            DeviceArray<float> a((size_t) n * (b < layers ? 9 : 2) * dim);
            const int cols = net.matmul(p, driver, a.p, n);
            net.act(a.p, a.p, n, cols, net.vec(p + ".bias"), NONE);
            if (b < layers) m.layer.push_back(std::move(a)); else m.last = std::move(a);
        }
        net.finish();
        return m;
    }

    template <class F> void in_rows(int n, F f) { for (int i = 0; i < n; i += ROWS) f(i, std::min(ROWS, n - i)); }

    // The network, on state [frames][joints][12], at modulation 'i'. Leaves both outputs, with and without prompt, in 'out'.
    void run(const float * state, const Modulation & mod, int i) {
        in_rows(frames * joints, [&](int first, int m) { two_layers("input_layer.joint_x_embedder", state + (size_t) first * MOTION_CHANNELS, m, MOTION_CHANNELS, embedded + (size_t) first * dim); });
        {
            DeviceArray<float> root((size_t) frames * MOTION_CHANNELS), root_out((size_t) frames * dim);
            CUDA_CHECK(cudaMemcpy2DAsync(root, MOTION_CHANNELS * 4, state, (size_t) joints * MOTION_CHANNELS * 4, MOTION_CHANNELS * 4, frames, cudaMemcpyDeviceToDevice, net.stream));
            two_layers("input_layer.root_x_embedder", root.p, frames, MOTION_CHANNELS, root_out.p);
            put_root_kernel<<<blocks(frames * dim), 256, 0, net.stream>>>(root_out, joints, dim, frames, embedded);
        }
        tokens_kernel<<<blocks((size_t) rows * dim), 256, 0, net.stream>>>(rest, embedded, joint, joints, rows, dim, x);
        const int all = 2 * rows, stride = 9 * dim;
        for (int b = 0; b < layers; b++) {
            const std::string p = "blocks." + std::to_string(b) + ".";
            const float * m = mod.layer[b] + (size_t) i * 2 * stride;
            for (const bool space : { true, false }) {
                const std::string a = p + (space ? "s_attn." : "t_attn.");
                const float * mine = m + (space ? 0 : 3) * dim;
                in_rows(all, [&](int first, int n) {
                    modulated_norm_kernel<<<n, 128, 0, net.stream>>>(x, first, rows, dim, net.vec(p + (space ? "norm_s.weight" : "norm_t.weight")), mine, stride, net.h);
                    net.matmul(a + "qkv", net.h, qkv + (size_t) first * 3 * dim, n);
                });
                const Sequences at = space ? Sequences { joints, 1, 2 * (frames + 1), 0 } : Sequences { frames + 1, joints, joints, rows };
                sequence_kernel<<<dim3(heads, space ? 2 * (frames + 1) : 2 * joints), MAX_LEN, 0, net.stream>>>(qkv, attended, at, heads, net.vec(a + "qkv.bias"), net.vec(a + "q_norm.weight"), net.vec(a + "k_norm.weight"),
                    space ? Positions { spatial_cos, spatial_sin } : Positions { time_cos, time_sin }, space ? bias + (size_t) b * heads * joints * joints : nullptr, 0.125f);
                net.profile.mark(space ? "joints" : "frames", net.stream);
                in_rows(all, [&](int first, int n) {
                    net.matmul(a + "proj", attended + (size_t) first * dim, net.y.p, n);
                    gated_kernel<<<blocks((size_t) n * dim), 256, 0, net.stream>>>(x, net.y.p, first, (size_t) n * dim, rows, dim, net.vec(a + "proj.bias"), mine + 2 * dim, stride);
                });
            }
            in_rows(all, [&](int first, int n) {
                modulated_norm_kernel<<<n, 128, 0, net.stream>>>(x, first, rows, dim, net.vec(p + "norm_mlp.weight"), m + 6 * dim, stride, net.h);
                net.matmul(p + "mlp.w12", net.h, net.y.p, n);
                net.swiglu(net.y.p, gated, n, mlp, net.vec(p + "mlp.w12.bias"));
                net.matmul(p + "mlp.w3", gated, net.h.p, n);
                gated_kernel<<<blocks((size_t) n * dim), 256, 0, net.stream>>>(x, net.h.p, first, (size_t) n * dim, rows, dim, net.vec(p + "mlp.w3.bias"), m + 8 * dim, stride);
            });
        }
        // Every joint through the output layers; the root's row first gathers from the other joints of its frame
        const std::string f = "final_layer.";
        const int groups = 2 * (frames + 1);
        half * normed = attended;
        modulated_norm_kernel<<<all, 128, 0, net.stream>>>(x, 0, rows, dim, net.vec(f + "norm_final.weight"), mod.last + (size_t) i * 4 * dim, 2 * dim, normed);
        in_rows(all, [&](int first, int n) { two_layers(f + "joint_out", normed + (size_t) first * dim, n, out + (size_t) first * MOTION_CHANNELS); });
        DeviceArray<half> root((size_t) groups * dim), q((size_t) groups * dim);
        half * k = qkv, * v = qkv + (size_t) all * dim;
        root_rows_kernel<<<blocks((size_t) groups * dim), 256, 0, net.stream>>>(normed, joints, dim, groups, root);
        net.norm<false>(root.p, nullptr, net.h.p, groups, dim, nullptr, net.vec(f + "root_cross_norm_q.weight"), nullptr, 1e-6f);
        in_proj(f + "root_cross_attn", 0, net.h, groups, q);
        in_rows(all, [&](int first, int n) {
            net.norm<false>(normed + (size_t) first * dim, nullptr, net.h.p, n, dim, nullptr, net.vec(f + "root_cross_norm_kv.weight"), nullptr, 1e-6f);
            in_proj(f + "root_cross_attn", 1, net.h, n, k + (size_t) first * dim);
            in_proj(f + "root_cross_attn", 2, normed + (size_t) first * dim, n, v + (size_t) first * dim);
        });
        query_kernel<<<dim3(4, groups), 128, 0, net.stream>>>(q, k + dim, v + dim, 1, joints - 1, joints, w.f32(f + "root_cross_attn.in_proj_bias"), net.h);
        net.matmul(f + "root_cross_attn.out_proj", net.h, q.p, groups);
        add_to_half(root, q, (size_t) groups * dim, net.vec(f + "root_cross_attn.out_proj.bias"));
        DeviceArray<float> root_out((size_t) groups * MOTION_CHANNELS);
        two_layers(f + "root_out", root.p, groups, root_out.p);
        put_root_kernel<<<blocks((size_t) groups * MOTION_CHANNELS), 256, 0, net.stream>>>(root_out, joints, MOTION_CHANNELS, groups, out);
        net.profile.mark("output", net.stream);
    }
    void add_to_half(half * x_, const half * y, size_t n, const float * b);
    void step(const float * from, float guidance, float h, float * to) {
        const int n = frames * joints * MOTION_CHANNELS, skip = joints * MOTION_CHANNELS;
        step_kernel<<<blocks(n), 256, 0, net.stream>>>(from, out + skip, out + (size_t) rows * MOTION_CHANNELS + skip, n, guidance, h, to);
    }
};

namespace {
__global__ void add_half_kernel(half * x, const half * y, size_t n, int dim, const float * bias) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) x[e] = __float2half(__half2float(x[e]) + __half2float(y[e]) + bias[e % dim]);
}
}
void MotionNet::State::add_to_half(half * x_, const half * y, size_t n, const float * b) { add_half_kernel<<<blocks(n), 256, 0, net.stream>>>(x_, y, n, dim, b); }

MotionNet::MotionNet(const Weights & file, const MotionSkeleton & s) : s_(std::make_unique<State>(file, s)) {}
MotionNet::~MotionNet() = default;
int MotionNet::frames() const { return s_->frames; }

std::vector<float> MotionNet::velocity(const std::vector<float> & caption, const std::vector<float> & x, float t, float guidance) {
    const State::Modulation m = s_->modulation(caption, { t });
    DeviceArray<float> state = on_gpu(x), v(x.size());
    s_->run(state, m, 0);
    s_->step(nullptr, guidance, 1, v);
    s_->net.finish();
    std::vector<float> r(x.size());
    v.download(r.data());
    return r;
}

std::vector<float> MotionNet::sample(const std::vector<float> & caption, std::vector<float> x, int steps, float guidance) {
    if (x.size() != (size_t) s_->frames * s_->joints * MOTION_CHANNELS) throw std::runtime_error("motion noise of another size");
    std::vector<float> times;
    for (int i = 0; i <= steps; i++) times.push_back(std::pow((float) i / steps, 1.6f)); // most of the curve is at the start
    const State::Modulation m = s_->modulation(caption, { times.begin(), times.end() - 1 });
    DeviceArray<float> state = on_gpu(x), v(x.size()), before(x.size());
    for (int i = 0; i < steps; i++) { // Adams-Bashforth: a line through this velocity and the one before
        s_->run(state, m, i);
        s_->step(nullptr, guidance, 1, v);
        const float h = times[i + 1] - times[i], ahead = i ? h / (2 * (times[i] - times[i - 1])) : 0;
        advance_kernel<<<blocks(x.size()), 256, 0, s_->net.stream>>>(state, v, before, (int) x.size(), h * (1 + ahead), -h * ahead);
        std::swap(v, before);
    }
    s_->net.finish();
    state.download(x.data());
    return x;
}

std::vector<std::vector<float>> encode_prompts(const Weights & file, const std::vector<std::string> & prompts) {
    const int dim = file.i32("text.dim"), layers = file.i32("text.layers"), heads = file.i32("text.heads");
    const auto vocab = file.tensors("vocab");
    const ggml_fp16_t * table = (const ggml_fp16_t *) vocab.at("embedding")->data;
    const float * far = (const float *) vocab.at("distance")->data; // [32 buckets][heads]
    GpuWeights w(file, "text", "blocks");
    Net net(w, dim, 0, 0);
    net.wide = true;
    const int ff = (int) file.tensors("text").at("blocks.0.down.weight")->ne[0];
    struct Text { int n; DeviceArray<float> x, bias; };
    std::vector<Text> texts;
    int longest = 0;
    for (const std::string & prompt : prompts) {
        const std::vector<int> ids = tokenize(file, prompt);
        const int n = (int) ids.size();
        std::vector<float> in((size_t) n * dim), bias((size_t) heads * n * n);
        for (int i = 0; i < n; i++) ggml_fp16_to_fp32_row(table + (size_t) ids[i] * dim, &in[(size_t) i * dim], dim);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            const int d = std::abs(j - i), b = (j > i ? 16 : 0) + (d < 8 ? d : std::min(15, 8 + (int) (std::log(d / 8.0f) / std::log(16.0f) * 8)));
            for (int h = 0; h < heads; h++) bias[((size_t) h * n + i) * n + j] = far[b * heads + h];
        }
        texts.push_back({ n, on_gpu(in), on_gpu(bias) });
        longest = std::max(longest, n);
    }
    net.own = DeviceArray<half>((size_t) longest * (dim + std::max(2 * ff, 3 * dim)));
    net.h = { net.own.p, (size_t) longest * dim };
    net.y = { net.h.p + net.h.n, (size_t) longest * std::max(2 * ff, 3 * dim) };
    DeviceArray<float> add((size_t) longest * dim); // T5's outputs can leave half's range
    DeviceArray<half> gated((size_t) longest * ff);
    for (int l = 0; l < layers; l++) {
        w.enter(l);
        const std::string p = "blocks." + std::to_string(l) + ".";
        for (Text & t : texts) {
            const int n = t.n;
            net.norm<false>(t.x.p, nullptr, net.h.p, n, dim, nullptr, net.vec(p + "norm1.weight"), nullptr, 1e-6f);
            net.matmul(p + "qkv", net.h, net.y.p, n);
            sequence_kernel<<<dim3(heads, 1), MAX_LEN, 0, net.stream>>>(net.y, net.h, Sequences { n, 1, 1, 0 }, heads, nullptr, nullptr, nullptr, Positions {}, t.bias, 1.0f);
            net.matmul(p + "out", net.h, add.p, n);
            net.residual(t.x, 0, nullptr, add.p, n, nullptr, nullptr);
            net.norm<false>(t.x.p, nullptr, net.h.p, n, dim, nullptr, net.vec(p + "norm2.weight"), nullptr, 1e-6f);
            net.matmul(p + "gate", net.h, net.y.p, n);
            t5_gate_kernel<<<blocks((size_t) n * ff), 256, 0, net.stream>>>(net.y, gated, n, ff);
            net.matmul(p + "down", gated, add.p, n);
            net.residual(t.x, 0, nullptr, add.p, n, nullptr, nullptr);
        }
        w.leave(l);
    }
    std::vector<std::vector<float>> r;
    for (Text & t : texts) {
        net.norm<false>(t.x.p, nullptr, t.x.p, t.n, dim, nullptr, net.vec("norm.weight"), nullptr, 1e-6f);
        net.finish();
        std::vector<float> all(t.x.n), mean(dim);
        t.x.download(all.data());
        for (size_t i = 0; i < all.size(); i++) mean[i % dim] += all[i] / t.n;
        for (float v : mean) if (!std::isfinite(v)) throw std::runtime_error("the text encoder overflowed");
        r.push_back(std::move(mean));
    }
    return r;
}
