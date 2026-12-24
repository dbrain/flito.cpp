// Ported from RigAnything, https://github.com/Isabella98Liu/RigAnything, Copyright (c) 2025, Adobe Inc. and its licensors. All rights
// reserved. This file is under the Adobe Research License, licenses/RigAnything.txt: noncommercial research purposes only.
#include "rig.hpp"
#include "net.cuh"
#include <random>

namespace {

constexpr int DIM = 1024, HEADS = 64, HEAD = 16, POINTS = 1024, JOINTS = 64, STEPS = 50, KEYS = POINTS + JOINTS;

// [n][64 heads][16] -> [n][64][32], zeros behind each head: FlashAttention has no kernel for heads this small
__global__ void widen_kernel(const half * x, half * y, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const half z = __float2half(0.0f);
    y[e / HEAD * 2 * HEAD + e % HEAD] = x[e];
    y[e / HEAD * 2 * HEAD + e % HEAD + HEAD] = z;
}
__global__ void narrow_kernel(const half * x, half * y, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) y[e] = x[e / HEAD * 2 * HEAD + e % HEAD];
}
// [POINTS][64][16] -> [64][KEYS][16], the order in which one query reads it
__global__ void cache_kernel(const half * x, half * cache) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= POINTS * DIM) return;
    const int row = e / DIM, head = e % DIM / HEAD, c = e % HEAD;
    cache[((size_t) head * KEYS + row) * HEAD + c] = x[e];
}

// What a matrix-vector product does before and after. Pointers may be null.
struct Pre  { const float * weight = nullptr, * bias = nullptr, * shift = nullptr, * scale = nullptr; float eps = 0; }; // eps: layer norm first
struct Post { const float * bias = nullptr, * gate = nullptr; int act = NONE; bool add = false; };                     // add: y += gate * result
struct Parts { const float * p[4] = {}; };                                                                             // the vector in pieces of DIM

// y = W x for one vector, everything around it included. W: half [out][in], in a multiple of 64. A block does 8 rows, a
// warp each; every block repeats the norm, which is cheaper than another kernel.
__global__ void matvec_kernel(Parts x, int in, const half * w, int out, Pre pre, Post post, float * y) {
    __shared__ float v[4 * DIM], part[256];
    const int t = threadIdx.x;
    float s = 0;
    for (int c = t; c < in; c += 256) { v[c] = x.p[c / DIM][c % DIM]; s += v[c]; }
    if (pre.eps > 0) {
        float mean = 0;
        for (int pass = 0; pass < 2; pass++) {
            part[t] = s;
            __syncthreads();
            for (int k = 128; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
            const float r = part[0] / in;
            __syncthreads();
            if (pass == 0) {
                mean = r; s = 0;
                for (int c = t; c < in; c += 256) { v[c] -= mean; s += v[c] * v[c]; }
            } else {
                const float inv = 1.0f / sqrtf(r + pre.eps);
                for (int c = t; c < in; c += 256) {
                    float z = v[c] * inv;
                    if (pre.weight) z *= pre.weight[c];
                    if (pre.bias) z += pre.bias[c];
                    if (pre.scale) z = z * (1.0f + pre.scale[c]) + pre.shift[c];
                    v[c] = z;
                }
            }
        }
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + t / 32, lane = t % 32;
    if (row >= out) return;
    const half2 * r = (const half2 *) (w + (size_t) row * in);
    float sum = 0;
    for (int c = lane; c < in / 2; c += 32) { const float2 q = __half22float2(r[c]); sum += q.x * v[2 * c] + q.y * v[2 * c + 1]; }
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if (lane) return;
    if (post.bias) sum += post.bias[row];
    if (post.act == SILU) sum = sum / (1.0f + expf(-sum));
    if (post.act == GELU_ERF) sum = 0.5f * sum * (1.0f + erff(sum * 0.70710678118654752440f));
    if (post.act == LEAKY) sum = sum > 0 ? sum : 0.01f * sum;
    if (post.gate) sum *= post.gate[row];
    y[row] = post.add ? y[row] + sum : sum;
}

// Attention of one new token to all before it and itself; its key and value join the cache at 'at'. One block per head.
__global__ void attend_one_kernel(const float * qkv, half * keys, half * values, int at, float * out) {
    __shared__ float q[HEAD], score[KEYS], part[128];
    const int h = blockIdx.x, t = threadIdx.x, n = at + 1;
    keys += (size_t) h * KEYS * HEAD; values += (size_t) h * KEYS * HEAD;
    if (t < HEAD) {
        q[t] = qkv[h * HEAD + t];
        keys[at * HEAD + t] = __float2half(qkv[DIM + h * HEAD + t]);
        values[at * HEAD + t] = __float2half(qkv[2 * DIM + h * HEAD + t]);
    }
    __syncthreads();
    float top = -1e30f;
    for (int k = t; k < n; k += 128) {
        float s = 0;
        for (int c = 0; c < HEAD; c++) s += q[c] * __half2float(keys[k * HEAD + c]);
        score[k] = s * 0.25f;
        top = fmaxf(top, score[k]);
    }
    part[t] = top;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (t < k) part[t] = fmaxf(part[t], part[t + k]); __syncthreads(); }
    top = part[0];
    __syncthreads();
    float sum = 0;
    for (int k = t; k < n; k += 128) { score[k] = expf(score[k] - top); sum += score[k]; }
    part[t] = sum;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
    const float inv = 1.0f / part[0];
    __syncthreads();
    // 8 threads per value channel
    const int c = t % HEAD, g = t / HEAD;
    float v = 0;
    for (int k = g; k < n; k += 8) v += score[k] * __half2float(values[k * HEAD + c]);
    part[t] = v;
    __syncthreads();
    if (g == 0) {
        for (int i = 1; i < 8; i++) v += part[i * HEAD + c];
        out[h * HEAD + c] = v * inv;
    }
}

// Diffusion schedule of one step, and that step's end: noise estimate -> the point a step earlier
struct Step { float recip, recipm1, x0, xt, min_log, max_log, noisy; };
__global__ void denoise_kernel(const float * out, const float * noise, Step s, float * x) {
    const int c = threadIdx.x;
    const float x0 = s.recip * x[c] - s.recipm1 * out[c], f = (out[3 + c] + 1) / 2;
    x[c] = s.x0 * x0 + s.xt * x[c] + s.noisy * expf(0.5f * (f * s.max_log + (1 - f) * s.min_log)) * noise[c];
}
// y = W x + b for a point
__global__ void lift_kernel(const float * x, const half * w, int out, const float * bias, int act, float * y) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= out) return;
    float v = bias ? bias[r] : 0.0f;
    for (int c = 0; c < 3; c++) v += __half2float(w[r * 3 + c]) * x[c];
    y[r] = act == LEAKY && v < 0 ? 0.01f * v : v;
}
// rows[j] = silu(times[j] + c)
__global__ void condition_kernel(const float * times, const float * c, half * rows) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= STEPS * DIM) return;
    const float v = times[e] + c[e % DIM];
    rows[e] = __float2half(v / (1.0f + expf(-v)));
}
// rows[j] = layer_norm([a, all[j]]) * weight
__global__ void pair_kernel(const float * a, const float * all, const float * weight, half * rows) {
    __shared__ float part[128];
    const int t = threadIdx.x;
    const float * b = all + (size_t) blockIdx.x * DIM;
    float mean = 0, power = 0;
    for (int pass = 0; pass < 2; pass++) {
        float s = 0;
        for (int c = t; c < 2 * DIM; c += 128) { const float v = (c < DIM ? a[c] : b[c - DIM]) - mean; s += pass ? v * v : v; }
        part[t] = s;
        __syncthreads();
        for (int k = 64; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
        (pass ? power : mean) = part[0] / (2 * DIM);
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(power + 1e-5f);
    rows += (size_t) blockIdx.x * 2 * DIM;
    for (int c = t; c < 2 * DIM; c += 128) rows[c] = __float2half(((c < DIM ? a[c] : b[c - DIM]) - mean) * inv * weight[c]);
}
// logits[v][j] = sum over c of w[c] * leaky(a[v][c] + b[j][c]): a two-layer network on [vertex, joint], with the first
// layer split into its two halves
__global__ void skin_kernel(const half * a, const half * b, const half * w, int joints, float * logits) {
    __shared__ float av[DIM], part[128];
    const int t = threadIdx.x, v = blockIdx.x;
    for (int c = t; c < DIM; c += 128) av[c] = __half2float(a[(size_t) v * DIM + c]);
    __syncthreads();
    for (int j = 0; j < joints; j++) {
        float s = 0;
        for (int c = t; c < DIM; c += 128) {
            const float z = av[c] + __half2float(b[j * DIM + c]);
            s += __half2float(w[c]) * (z > 0 ? z : 0.01f * z);
        }
        for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
        if (t % 32 == 0) part[t / 32] = s;
        __syncthreads();
        if (t == 0) logits[(size_t) v * joints + j] = part[0] + part[1] + part[2] + part[3];
        __syncthreads();
    }
}

std::vector<Step> schedule(std::vector<float> * times) {
    auto bar = [](double t) { const double c = std::cos((t + 0.008) / 1.008 * M_PI / 2); return c * c; };
    std::vector<double> all(1000);
    double p = 1;
    for (int i = 0; i < 1000; i++) all[i] = p *= 1 - std::min(1 - bar((i + 1) / 1000.0) / bar(i / 1000.0), 0.999);
    std::vector<Step> s(STEPS);
    std::vector<double> beta(STEPS), cum(STEPS), before(STEPS), log_var(STEPS);
    for (int i = 0; i < STEPS; i++) {
        const int t = (int) std::nearbyint(i * 999.0 / (STEPS - 1));
        times->push_back((float) t);
        before[i] = i ? cum[i - 1] : 1.0;
        beta[i] = 1 - all[t] / before[i];
        cum[i] = all[t];
        log_var[i] = i ? std::log(beta[i] * (1 - before[i]) / (1 - cum[i])) : 0;
    }
    log_var[0] = log_var[1];
    for (int i = 0; i < STEPS; i++)
        s[i] = { (float) std::sqrt(1 / cum[i]), (float) std::sqrt(1 / cum[i] - 1), (float) (beta[i] * std::sqrt(before[i]) / (1 - cum[i])),
                 (float) ((1 - before[i]) * std::sqrt(1 - beta[i]) / (1 - cum[i])), (float) log_var[i], (float) std::log(beta[i]), i ? 1.0f : 0.0f };
    return s;
}

} // namespace

RigNoise::RigNoise(uint64_t seed) : v((size_t) JOINTS * (STEPS + 1) * 3) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal;
    for (float & x : v) x = normal(rng);
}

RigResult run_rig(const Weights & file, const RigCloud & cloud, const RigCloud & vertices, const RigNoise & noise, bool keep_tokens) {
    if (file.i32("rig.dim") != DIM || file.i32("rig.head_dim") != HEAD || file.i32("rig.points") != POINTS || file.i32("rig.joints") != JOINTS)
        throw std::runtime_error("this rig model has other dimensions");
    if (cloud.points.size() != POINTS) throw std::runtime_error("the rig needs 1024 surface points");
    const int layers = file.i32("rig.layers"), blocks_ = file.i32("rig.diffusion_blocks"), n = (int) vertices.points.size();
    GpuWeights w(file, "rig");
    Net net(w, DIM, 0, 0);
    const cudaStream_t s = net.stream;
    const size_t cache = (size_t) HEADS * KEYS * HEAD;
    DeviceArray<half, false> keys, values, skin((size_t) n * DIM); // skin: vertex half of the skinning network. Not from the pool,
                                                                    // which grows by 32 MiB at a time and cannot shrink around what stays
    auto split = [&](const half * x, int rows, int half_, half * out) { // one half of its first layer
        const GpuWeights::Tensor t = w.get("skinning_mlp.0.weight", { 2 * DIM, DIM });
        const float one = 1, zero = 0;
        blas_check(cublasGemmEx(net.blas.h, CUBLAS_OP_T, CUBLAS_OP_N, DIM, rows, DIM, &one, (const half *) t.p + half_ * DIM, CUDA_R_16F, 2 * DIM,
                                x, CUDA_R_16F, DIM, &zero, out, CUDA_R_16F, DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    {
        // Points only see their own group of 1024, never the joints. The last group is the cloud, whose keys and values the joints use.
        DeviceArray<float> x((size_t) POINTS * DIM), lse((size_t) POINTS * HEADS);
        DeviceArray<half> h((size_t) POINTS * DIM), y((size_t) POINTS * 4 * DIM), q((size_t) POINTS * 2 * DIM), k((size_t) POINTS * 2 * DIM), v((size_t) POINTS * 2 * DIM);
        for (int first = 0; first < n + POINTS; first += POINTS) {
            const bool last_group = first >= n;
            const RigCloud & from = last_group ? cloud : vertices;
            const int begin = last_group ? 0 : first, m = last_group ? POINTS : std::min(POINTS, n - first), size = m * DIM;
            if (last_group) { keys = DeviceArray<half, false>(layers * cache); values = DeviceArray<half, false>(layers * cache); }
            std::vector<float> in((size_t) m * 6);
            for (int i = 0; i < m; i++) for (int c = 0; c < 3; c++) { in[i * 6 + c] = from.points[begin + i][c]; in[i * 6 + 3 + c] = from.normals[begin + i][c]; }
            DeviceArray<float> in_gpu = on_gpu(in);
            net.act(in_gpu.p, h.p, m, 6, nullptr, NONE);
            net.matmul("pc_tokenizer.0", h, y.p, m);
            net.act(y.p, h.p, m, 512, nullptr, LEAKY);
            net.matmul("pc_tokenizer.2", h, y.p, m);
            net.norm<true>(y.p, nullptr, x.p, m, DIM, nullptr, net.vec("input_norm.weight"), nullptr, 1e-5f);
            for (int b = 0; b < layers; b++) {
                const std::string p = "blocks." + std::to_string(b) + ".";
                net.norm<true>(x.p, nullptr, h.p, m, DIM, nullptr, net.vec(p + "norm1.weight"), nullptr, 1e-5f);
                const GpuWeights::Tensor qkv = w.get(p + "attn.to_qkv.weight", { DIM, 3 * DIM });
                int part = 0;
                for (half * to : { q.p, k.p, v.p }) {
                    const float one = 1, zero = 0;
                    blas_check(cublasGemmEx(net.blas.h, CUBLAS_OP_T, CUBLAS_OP_N, DIM, m, DIM, &one, (const half *) qkv.p + (size_t) part * DIM * DIM, CUDA_R_16F, DIM,
                                            h.p, CUDA_R_16F, DIM, &zero, y.p, CUDA_R_16F, DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    widen_kernel<<<blocks(size), 256, 0, s>>>(y, to, size);
                    if (last_group && part) cache_kernel<<<blocks(POINTS * DIM), 256, 0, s>>>(y, (part == 1 ? keys : values) + b * cache);
                    part++;
                }
                AttentionArgs a { q.p, k.p, v.p, q.p, HEADS, m, m };
                a.lse = lse;
                a.scale = 0.25f; // 1 / sqrt(16)
                attention_32(a, s);
                narrow_kernel<<<blocks(size), 256, 0, s>>>(q, h, size);
                net.matmul(p + "attn.fc", h, y.p, m);
                net.residual(x, 0, nullptr, y.p, m, nullptr, nullptr);
                net.norm<true>(x.p, nullptr, h.p, m, DIM, nullptr, net.vec(p + "norm2.weight"), nullptr, 1e-5f);
                net.matmul(p + "mlp.mlp.0", h, y.p, m);
                net.act(y.p, y.p, m, 4 * DIM, nullptr, GELU_ERF);
                net.matmul(p + "mlp.mlp.2", y, h.p, m);
                net.residual(x, 0, nullptr, h.p, m, nullptr, nullptr);
            }
            if (last_group) break;
            net.act(x.p, h.p, m, DIM, nullptr, NONE);
            split(h, m, 0, skin + (size_t) first * DIM);
        }
        net.finish();
        if (net.profile.on) net.profile.mark("points", s);
    }
    trim_gpu_pool(); // the arrays above are gone and make room for the rest of the weights
    const GpuWeights more(file, "rig_joints");
    CUDA_CHECK(cudaStreamSynchronize(more.stream()));
    net.w = &more;

    auto mat = [&](const std::string & name, Parts x, float * y, Pre pre = {}, Post post = {}) {
        const GpuWeights::Tensor t = more.get(name + ".weight");
        const int in = (int) t.ne[0], out = (int) t.ne[1];
        matvec_kernel<<<(out + 7) / 8, 256, 0, s>>>(x, in, (const half *) t.p, out, pre, post, y);
    };
    std::vector<float> times;
    const std::vector<Step> steps = schedule(&times);
    std::vector<float> waves((size_t) STEPS * 256), index((size_t) JOINTS * DIM);
    for (int i = 0; i < STEPS; i++) for (int j = 0; j < 128; j++) {
        const float a = times[i] * std::exp(-std::log(10000.0f) * j / 128);
        waves[i * 256 + j] = std::cos(a); waves[i * 256 + 128 + j] = std::sin(a);
    }
    for (int i = 0; i < JOINTS; i++) for (int j = 0; j < DIM; j++) {
        const double a = i / std::pow(10000.0, 2.0 * (j / 2) / DIM);
        index[(size_t) i * DIM + j] = (float) (j % 2 ? std::cos(a) : std::sin(a));
    }
    DeviceArray<float> index_gpu = on_gpu(index), noise_gpu = on_gpu(noise.v), time((size_t) STEPS * DIM), modulation((size_t) STEPS * (blocks_ * 3 + 2) * DIM);
    DeviceArray<half> rows((size_t) JOINTS * 2 * DIM), wide((size_t) JOINTS * DIM);
    DeviceArray<float> x(DIM), t1(4 * DIM), t2(4 * DIM), token(DIM), last((size_t) (JOINTS + 1) * DIM), place((size_t) JOINTS * DIM), fused((size_t) JOINTS * DIM), out(6), score(JOINTS + 3);
    {
        DeviceArray<float> waves_gpu = on_gpu(waves);
        net.act(waves_gpu.p, rows.p, STEPS, 256, nullptr, NONE);
        net.matmul("diff.time_embed.mlp.0", rows, wide.p, STEPS);
        net.act(wide.p, wide.p, STEPS, DIM, net.vec("diff.time_embed.mlp.0.bias"), SILU);
        net.matmul("diff.time_embed.mlp.2", wide, time.p, STEPS);
        net.act(time.p, time.p, STEPS, DIM, net.vec("diff.time_embed.mlp.2.bias"), NONE);
        net.finish();
    }
    // Everything the loop needs, looked up once
    struct Block { const half * qkv, * fc, * fc1, * fc2; const float * norm1, * norm2; };
    std::vector<Block> layer(layers);
    auto weights_of = [&](const std::string & name) { return (const half *) (w.has(name) ? w : more).get(name).p; };
    for (int b = 0; b < layers; b++) {
        const std::string p = "blocks." + std::to_string(b) + ".";
        layer[b] = { weights_of(p + "attn.to_qkv.weight"), weights_of(p + "attn.fc.weight"), weights_of(p + "mlp.mlp.0.weight"), weights_of(p + "mlp.mlp.2.weight"),
                     w.f32(p + "norm1.weight"), w.f32(p + "norm2.weight") };
    }
    struct Diff { const half * up, * down; const float * norm, * norm_bias, * up_bias, * down_bias; };
    std::vector<Diff> diff(blocks_);
    for (int b = 0; b < blocks_; b++) {
        const std::string p = "diff.res_blocks." + std::to_string(b) + ".";
        diff[b] = { weights_of(p + "mlp.0.weight"), weights_of(p + "mlp.2.weight"), net.vec(p + "in_ln.weight"), net.vec(p + "in_ln.bias"), net.vec(p + "mlp.0.bias"), net.vec(p + "mlp.2.bias") };
    }
    const half * in_proj = weights_of("diff.input_proj.weight"), * out_proj = weights_of("diff.final_layer.linear.weight"), * lift1 = weights_of("joint_tokenizer.0.weight");
    const float * in_bias = net.vec("diff.input_proj.bias"), * out_bias = net.vec("diff.final_layer.linear.bias");

    RigResult r;
    CUDA_CHECK(cudaMemcpyAsync(token, more.f32("start_token"), DIM * 4, cudaMemcpyDeviceToDevice, s));
    while (r.joints.size() < JOINTS) {
        const int i = (int) r.joints.size();
        float * z = last + (size_t) i * DIM;
        norm_kernel<true><<<1, 128, 0, s>>>(token.p, nullptr, z, DIM, nullptr, w.f32("input_norm.weight"), nullptr, 1e-5f);
        for (int b = 0; b < layers; b++) {
            const Block & l = layer[b];
            matvec_kernel<<<3 * DIM / 8, 256, 0, s>>>(Parts { { z } }, DIM, l.qkv, 3 * DIM, Pre { l.norm1, nullptr, nullptr, nullptr, 1e-5f }, Post {}, t1);
            attend_one_kernel<<<HEADS, 128, 0, s>>>(t1, keys + b * cache, values + b * cache, POINTS + i, t2);
            matvec_kernel<<<DIM / 8, 256, 0, s>>>(Parts { { t2 } }, DIM, l.fc, DIM, Pre {}, Post { nullptr, nullptr, NONE, true }, z);
            matvec_kernel<<<4 * DIM / 8, 256, 0, s>>>(Parts { { z } }, DIM, l.fc1, 4 * DIM, Pre { l.norm2, nullptr, nullptr, nullptr, 1e-5f }, Post { nullptr, nullptr, GELU_ERF, false }, t1);
            matvec_kernel<<<DIM / 8, 256, 0, s>>>(Parts { { t1, t1 + DIM, t1 + 2 * DIM, t1 + 3 * DIM } }, 4 * DIM, l.fc2, DIM, Pre {}, Post { nullptr, nullptr, NONE, true }, z);
        }
        net.profile.mark("token", s);

        // Where the joint is: 50 denoising steps. How each step modulates the network is known before the first.
        mat("diff.cond_embed", { { z } }, t1, {}, { net.vec("diff.cond_embed.bias") });
        condition_kernel<<<blocks(STEPS * DIM), 256, 0, s>>>(time, t1, rows);
        std::vector<const float *> mod(blocks_ + 1);
        float * to = modulation;
        for (int b = 0; b <= blocks_; b++) {
            const std::string p = b < blocks_ ? "diff.res_blocks." + std::to_string(b) + ".ada." : "diff.final_layer.ada.";
            const int cols = net.matmul(p.substr(0, p.size() - 1), rows, to, STEPS);
            net.act(to, to, STEPS, cols, net.vec(p + "bias"), NONE);
            mod[b] = to;
            to += (size_t) STEPS * cols;
        }
        net.profile.mark("modulation", s);
        const float * dice = noise_gpu + (size_t) i * (STEPS + 1) * 3;
        float * at = score + JOINTS;
        CUDA_CHECK(cudaMemcpyAsync(at, dice, 12, cudaMemcpyDeviceToDevice, s));
        for (int k = STEPS - 1; k >= 0; k--) {
            lift_kernel<<<DIM / 256, 256, 0, s>>>(at, in_proj, DIM, in_bias, NONE, x);
            for (int b = 0; b < blocks_; b++) {
                const float * m = mod[b] + (size_t) k * 3 * DIM;
                const Diff & d = diff[b];
                matvec_kernel<<<DIM / 8, 256, 0, s>>>(Parts { { x } }, DIM, d.up, DIM, Pre { d.norm, d.norm_bias, m, m + DIM, 1e-6f }, Post { d.up_bias, nullptr, SILU, false }, t1);
                matvec_kernel<<<DIM / 8, 256, 0, s>>>(Parts { { t1 } }, DIM, d.down, DIM, Pre {}, Post { d.down_bias, m + 2 * DIM, NONE, true }, x);
            }
            const float * m = mod[blocks_] + (size_t) k * 2 * DIM;
            matvec_kernel<<<1, 256, 0, s>>>(Parts { { x } }, DIM, out_proj, 6, Pre { nullptr, nullptr, m, m + DIM, 1e-6f }, Post { out_bias }, out);
            denoise_kernel<<<1, 3, 0, s>>>(out, dice + (STEPS - k) * 3, steps[k], at);
        }
        net.profile.mark("denoise", s);

        // Its parent: scores against all joints so far and itself
        float * here = place + (size_t) i * DIM, * mine = fused + (size_t) i * DIM;
        const float * number = index_gpu + (size_t) i * DIM;
        lift_kernel<<<2, 256, 0, s>>>(at, lift1, 512, nullptr, LEAKY, t1);
        mat("joint_tokenizer.2", { { t1 } }, here);
        mat("joint_fuse_mlp.0", { { z, number, here } }, t1, {}, { nullptr, nullptr, LEAKY });
        mat("joint_fuse_mlp.2", { { t1, t1 + DIM } }, mine);
        pair_kernel<<<i + 1, 128, 0, s>>>(mine, fused, net.vec("parents_decoder.0.weight"), rows);
        net.matmul("parents_decoder.1", rows, wide.p, i + 1);
        net.act(wide.p, wide.p, i + 1, DIM, nullptr, LEAKY);
        net.matmul("parents_decoder.3", wide, score.p, i + 1);
        net.finish();
        float back[JOINTS + 3];
        score.download(back);
        const int parent = (int) (std::max_element(back, back + i + 1) - back);
        net.profile.mark("parent", s);
        if (parent == i && i > 0) break; // a second root means the skeleton is complete
        for (int c = 0; c < 3; c++) if (!std::isfinite(back[JOINTS + c])) throw std::runtime_error("the rig network diverged");
        r.joints.push_back({ back[JOINTS], back[JOINTS + 1], back[JOINTS + 2] });
        r.parents.push_back(parent);
        mat("joint_mlp.0", { { number, here, index_gpu + (size_t) parent * DIM, place + (size_t) parent * DIM } }, t1, {}, { nullptr, nullptr, LEAKY });
        mat("joint_mlp.2", { { t1, t1 + DIM } }, token);
    }

    const int joints = (int) r.joints.size();
    if (keep_tokens) { r.tokens.resize(last.n); last.download(r.tokens.data()); r.tokens.resize((size_t) std::min(joints + 1, JOINTS) * DIM); }
    net.act(fused.p, rows.p, joints, DIM, nullptr, NONE);
    split(rows, joints, 1, wide);
    DeviceArray<float> logits((size_t) n * joints);
    skin_kernel<<<n, 128, 0, s>>>(skin, wide, weights_of("skinning_mlp.2.weight"), joints, logits);
    net.finish();
    r.logits.resize(logits.n);
    logits.download(r.logits.data());
    net.profile.mark("skin", s);
    return r;
}
