// Qwen3.5-9B as a text encoder: three blocks of four mix the tokens with a gated DeltaNet, a recurrence, and one with attention.
#include "draw.hpp"
#include "net.cuh"

namespace {

constexpr int HEADS = 32, KEY_HEADS = 16, D = 128;             // DeltaNet
constexpr int A_HEADS = 16, A_KEYS = 4, A_D = 256, TURNED = 64; // attention; the rotary embedding turns the first TURNED values of a head

// Causal convolution over the last 4 tokens, each channel by itself, then SiLU
__global__ void recent_kernel(const half * x, int dim, const float * weight, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int row = e / dim, c = e % dim;
    float v = 0;
    for (int j = 0; j < 4; j++) if (row + j >= 3) v += weight[c * 4 + j] * load(x[(size_t) (row + j - 3) * dim + c]);
    store(v / (1.0f + expf(-v)), out[e]);
}

__device__ float total(float * part) { // of what 128 threads put there
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (threadIdx.x < k) part[threadIdx.x] += part[threadIdx.x + k]; __syncthreads(); }
    const float s = part[0];
    __syncthreads();
    return s;
}
// One head per block. Every token decays the state, corrects what it holds for the token's key towards its value, and reads it
// with the query: S = decay * S; S += beta * key (value - key S); out = query S. Then RMS norm, times silu(gate).
__global__ void delta_kernel(const half * qkv, const half * gate, const float * alpha, const float * beta, const float * a, const float * dt,
                             const float * weight, int n, float * state, half * out) {
    __shared__ float part[D], q[D], k[D];
    const int t = threadIdx.x, head = blockIdx.x, key = head % KEY_HEADS;
    state += head * D * D;
    for (int i = 0; i < D; i++) state[i * D + t] = 0;
    for (int row = 0; row < n; row++) {
        const half * x = qkv + (size_t) row * (2 * KEY_HEADS + HEADS) * D;
        const float qt = load(x[key * D + t]), kt = load(x[(KEY_HEADS + key) * D + t]), vt = load(x[(2 * KEY_HEADS + head) * D + t]);
        part[t] = qt * qt;
        q[t] = qt / fmaxf(sqrtf(total(part)), 1e-6f);
        part[t] = kt * kt;
        k[t] = kt / fmaxf(sqrtf(total(part)), 1e-6f);
        __syncthreads();
        const float decay = expf(a[head] * log1pf(expf(alpha[row * HEADS + head] + dt[head]))), rate = 1.0f / (1.0f + expf(-beta[row * HEADS + head]));
        float held = 0, r = 0;
        for (int i = 0; i < D; i++) held += k[i] * state[i * D + t];
        const float change = rate * (vt - held * decay);
        for (int i = 0; i < D; i++) {
            const float s = state[i * D + t] * decay + k[i] * change;
            state[i * D + t] = s;
            r += q[i] * s;
        }
        r *= 0.08838834764831845f; // 1 / sqrt(D)
        part[t] = r * r;
        const float inv = 1.0f / sqrtf(total(part) / D + 1e-6f), g = load(gate[((size_t) row * HEADS + head) * D + t]);
        store(r * inv * weight[t] * g / (1.0f + expf(-g)), out[((size_t) row * HEADS + head) * D + t]);
    }
}

// RMS norm and rotary embedding of one head of one row per block; stride: values between heads
__global__ void turn_kernel(half * x, int heads, int stride, const float * weight) {
    __shared__ float part[A_D], v[A_D];
    const int t = threadIdx.x, row = blockIdx.x / heads;
    x += (size_t) blockIdx.x * stride;
    const float mine = load(x[t]), inv = inverse_rms(mine * mine, part, A_D, 1e-6f);
    v[t] = mine * inv * weight[t];
    __syncthreads();
    float r = v[t];
    if (t < TURNED) {
        const int half_way = TURNED / 2, i = t % half_way;
        const float angle = row * powf(1e7f, -(float) i / half_way), s = sinf(angle), c = cosf(angle);
        r = t < half_way ? r * c - v[t + half_way] * s : r * c + v[i] * s;
    }
    store(r, x[t]);
}
// One head of one token per block, looking at the tokens up to itself. q rows: per head the query, then the gate of its result.
__global__ void causal_kernel(const half * q, const half * k, const half * v, half * out) {
    __shared__ float query[A_D], part[A_D], score[DRAW_TOKENS];
    const int t = threadIdx.x, head = blockIdx.x, row = blockIdx.y, from = head / (A_HEADS / A_KEYS);
    q += ((size_t) row * A_HEADS + head) * 2 * A_D;
    k += from * A_D; v += from * A_D;
    query[t] = load(q[t]);
    __syncthreads();
    float top = -1e30f, sum = 0;
    for (int j = t; j <= row; j += A_D) {
        float s = 0;
        for (int d = 0; d < A_D; d++) s += query[d] * load(k[(size_t) j * A_KEYS * A_D + d]);
        score[j] = s / 16.0f;
        top = fmaxf(top, score[j]);
    }
    part[t] = top;
    __syncthreads();
    for (int i = A_D / 2; i > 0; i >>= 1) { if (t < i) part[t] = fmaxf(part[t], part[t + i]); __syncthreads(); }
    top = part[0];
    __syncthreads();
    for (int j = t; j <= row; j += A_D) sum += score[j] = expf(score[j] - top);
    part[t] = sum;
    __syncthreads();
    for (int i = A_D / 2; i > 0; i >>= 1) { if (t < i) part[t] += part[t + i]; __syncthreads(); }
    float r = 0;
    for (int j = 0; j <= row; j++) r += score[j] * load(v[(size_t) j * A_KEYS * A_D + t]);
    store(r / part[0] / (1.0f + expf(-load(q[A_D + t]))), out[((size_t) row * A_HEADS + head) * A_D + t]);
}

} // namespace

DeviceArray<half> read_prompt(const Weights & file, const std::vector<int> & tokens) {
    const int n = (int) tokens.size(), dim = DRAW_CONTEXT;
    if (n < 1 || n > DRAW_TOKENS) throw std::runtime_error("the prompt is too long: " + std::to_string(n) + " tokens, at most " + std::to_string(DRAW_TOKENS));
    const ggml_tensor * table = file.tensors("vocab").at("embedding");
    std::vector<float> rows((size_t) n * dim);
    for (int i = 0; i < n; i++) ggml_get_type_traits(table->type)->to_float((const char *) table->data + tokens[i] * ggml_row_size(table->type, dim), &rows[(size_t) i * dim], dim);

    GpuWeights w(file, "text", "blocks");
    const int hidden = (int) w.get("blocks.0.ffn_up.weight").ne[1];
    Net net(w, dim, 0, 0);
    net.own = DeviceArray<half>((size_t) n * (3 * hidden));
    net.h = { net.own.p, (size_t) n * hidden };
    half * a = net.own + (size_t) n * hidden, * b = a + (size_t) n * hidden;
    DeviceArray<float> x = on_gpu(rows), y((size_t) n * dim), alpha((size_t) n * HEADS), beta((size_t) n * HEADS), state((size_t) HEADS * D * D);
    const int layers = 32;
    for (int i = 0; i < layers; i++) {
        w.enter(i);
        const std::string p = "blocks." + std::to_string(i) + ".";
        net.norm<false>(x.p, nullptr, net.h.p, n, dim, nullptr, net.vec(p + "attn_norm.weight"), nullptr, 1e-6f);
        if (w.has(p + "attn_qkv.weight")) {
            const int cols = net.matmul(p + "attn_qkv", net.h, a, n);
            recent_kernel<<<blocks((size_t) n * cols), 256, 0, net.stream>>>(a, cols, w.f32(p + "ssm_conv1d.weight", { 4, cols }), b, (size_t) n * cols);
            net.matmul(p + "attn_gate", net.h, a, n);
            net.matmul(p + "ssm_alpha", net.h, alpha.p, n);
            net.matmul(p + "ssm_beta", net.h, beta.p, n);
            delta_kernel<<<HEADS, D, 0, net.stream>>>(b, a, alpha, beta, net.vec(p + "ssm_a"), net.vec(p + "ssm_dt.bias"), net.vec(p + "ssm_norm.weight"), n, state, net.h);
            net.profile.mark("delta", net.stream);
            net.matmul(p + "ssm_out", net.h, y.p, n);
        } else {
            half * k = b, * v = b + (size_t) n * A_KEYS * A_D;
            net.matmul(p + "attn_q", net.h, a, n);
            net.matmul(p + "attn_k", net.h, k, n);
            net.matmul(p + "attn_v", net.h, v, n);
            turn_kernel<<<n * A_HEADS, A_D, 0, net.stream>>>(a, A_HEADS, 2 * A_D, net.vec(p + "attn_q_norm.weight"));
            turn_kernel<<<n * A_KEYS, A_D, 0, net.stream>>>(k, A_KEYS, A_D, net.vec(p + "attn_k_norm.weight"));
            causal_kernel<<<dim3(A_HEADS, n), A_D, 0, net.stream>>>(a, k, v, net.h);
            net.profile.mark("attention", net.stream);
            net.matmul(p + "attn_output", net.h, y.p, n);
        }
        net.residual(x, 0, nullptr, y.p, n, nullptr, nullptr);
        net.norm<false>(x.p, nullptr, net.h.p, n, dim, nullptr, net.vec(p + "ffn_norm.weight"), nullptr, 1e-6f);
        net.matmul(p + "ffn_gate", net.h, a, n);
        net.matmul(p + "ffn_up", net.h, b, n);
        gate_kernel<<<blocks((size_t) n * hidden), 256, 0, net.stream>>>(a, b, (size_t) n * hidden);
        net.matmul(p + "ffn_down", a, y.p, n);
        net.residual(x, 0, nullptr, y.p, n, nullptr, nullptr);
        w.leave(i);
    }
    DeviceArray<half> out((size_t) n * dim);
    net.norm<false>(x.p, nullptr, out.p, n, dim, nullptr, net.vec("output_norm.weight"), nullptr, 1e-6f);
    net.finish();
    return out;
}
