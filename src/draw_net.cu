#include "draw.hpp"
#include "net.cuh"
#include "torch_randn.hpp"
#include <sstream>

namespace {

constexpr int DIM = 3072, HIDDEN = 8192, HEADS = 24, D = 128;
// Rows that go through a block's wide layers at a time: two pieces, as each expands the weights anew; the text is one
int piece_of(int rows) { return std::max(DRAW_TOKENS, (rows + 1) / 2); }

// y = rms_norm(x) * weight * (1 + scale) + shift, one block per row
template <class Out> __global__ void modulated_norm_kernel(const float * x, Out * y, int dim, const float * weight, const float * scale, const float * shift) {
    __shared__ float part[128];
    x += (size_t) blockIdx.x * dim; y += (size_t) blockIdx.x * dim;
    float s = 0;
    for (int c = threadIdx.x; c < dim; c += 128) s += x[c] * x[c];
    const float inv = inverse_rms(s, part, dim, 1e-6f);
    for (int c = threadIdx.x; c < dim; c += 128) store(x[c] * inv * weight[c] * (scale ? 1.0f + scale[c] : 1.0f) + (shift ? shift[c] : 0.0f), y[c]);
}
// RMS norm of one head of one row per block, then turned by the row's angles: turns has 64 sines and 64 cosines for each row
__global__ void turn_kernel(half * x, const float * weight, const float * turns) {
    __shared__ float part[D], v[D];
    const int t = threadIdx.x, i = t % 64;
    x += (size_t) blockIdx.x * D; turns += (size_t) (blockIdx.x / HEADS) * D;
    const float mine = load(x[t]), inv = inverse_rms(mine * mine, part, D, 1e-6f);
    v[t] = mine * inv * weight[t];
    __syncthreads();
    store(t < 64 ? v[t] * turns[64 + i] - v[t + 64] * turns[i] : v[t] * turns[64 + i] + v[i] * turns[i], x[t]);
}
// up = 25 tanh(up / 25) * 4 tanh(gate / 4) * sigmoid(gate). Rows of up and of gate are 'stride' values apart.
__global__ void situ_kernel(const half * up, const half * gate, int stride, const float * up_bias, const float * gate_bias, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const size_t at = e / HIDDEN * stride + e % HIDDEN;
    const int c = e % HIDDEN;
    const float u = load(up[at]) + (up_bias ? up_bias[c] : 0.0f), g = load(gate[at]) + (gate_bias ? gate_bias[c] : 0.0f);
    store(25.0f * tanhf(u / 25.0f) * 4.0f * tanhf(g / 4.0f) / (1.0f + expf(-g)), out[e]);
}
// Columns first .. first + cols of x
__global__ void columns_kernel(const half * x, int stride, int first, int cols, const float * bias, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) store(load(x[e / cols * stride + first + e % cols]) + (bias ? bias[first + e % cols] : 0.0f), out[e]);
}

// Sines and cosines for the image's patches, then the text's tokens. Four coordinates, 16 frequencies each: always 0; the token's
// place in the text, or the text's length for the image; row and column from the image's centre.
std::vector<float> make_turns(int side, int tokens) {
    std::vector<float> r;
    auto row = [&](const float (&at)[4]) {
        for (int cosine = 0; cosine < 2; cosine++) for (float a : at) for (int f = 0; f < 16; f++) {
            const float angle = a * (1.0f / std::pow(10000.0f, f / 16.0f));
            r.push_back(cosine ? std::cos(angle) : std::sin(angle));
        }
    };
    for (int y = 0; y < side; y++) for (int x = 0; x < side; x++) row({ 0, (float) tokens, y - (side - 1) / 2.0f, x - (side - 1) / 2.0f });
    for (int i = 0; i < tokens; i++) row({ 0, (float) i, 0, 0 });
    return r;
}

template <class F> void in_pieces(int n, F f) { for (int i = 0, p = piece_of(n); i < n; i += p) f((size_t) i, std::min(p, n - i)); }

struct Painter {
    Net net;
    DeviceArray<float> y; // matmul results that may be too large for half
    half * big;           // [rows][2 * HIDDEN]
    Painter(const GpuWeights & w, int rows) : net(w, DIM, 0, 0), y((size_t) std::min(rows, piece_of(rows)) * DIM) {
        net.heads = HEADS;
        const size_t piece = std::min(rows, piece_of(rows));
        net.own = DeviceArray<half>(piece * 3 * HIDDEN);
        net.h = { net.own.p, piece * HIDDEN };
        big = net.own + net.h.n;
        net.reserve(rows, rows, DIM);
    }
    void attend(const std::string & p, const float * turns, int n) { // q, k and v are filled; leaves the result in q
        turn_kernel<<<n * HEADS, D, 0, net.stream>>>(net.q, net.vec(p + "q_norm.weight"), turns);
        turn_kernel<<<n * HEADS, D, 0, net.stream>>>(net.k, net.vec(p + "k_norm.weight"), turns);
        net.profile.mark("turn", net.stream);
        AttentionArgs a { net.q.p, net.k.p, net.v.p, net.q.p, HEADS, n, n };
        a.lse = net.lse;
        a.normed = true;
        attention_128(a, net.stream);
        net.profile.mark("attention", net.stream);
    }
    void norm(const float * x, half * out, int n, const float * weight, const float * scale, const float * shift) {
        modulated_norm_kernel<<<n, 128, 0, net.stream>>>(x, out, DIM, weight, scale, shift);
        net.profile.mark("norm", net.stream);
    }
    void situ(const half * up, const half * gate, int stride, const float * up_bias, const float * gate_bias, int n) {
        situ_kernel<<<blocks((size_t) n * HIDDEN), 256, 0, net.stream>>>(up, gate, stride, up_bias, gate_bias, net.h, (size_t) n * HIDDEN);
        net.profile.mark("situ", net.stream);
    }
};

// The prompt's features, projected and refined by two blocks of their own
DeviceArray<float> refine(const Weights & file, const half * prompt, int n, const float * turns) {
    GpuWeights w(file, "refine");
    Painter p(w, n);
    Net & net = p.net;
    DeviceArray<float> x((size_t) n * DIM);
    net.matmul("proj", prompt, x.p, n);
    net.act(x.p, x.p, n, DIM, net.vec("proj.bias"), NONE);
    for (int b = 0; b < 2; b++) {
        const std::string at = "blocks." + std::to_string(b) + ".";
        p.norm(x, net.h, n, net.vec(at + "norm1.weight"), nullptr, nullptr);
        net.matmul(at + "qkv", net.h, p.big, n);
        half * to[3] = { net.q, net.k, net.v };
        for (int i = 0; i < 3; i++) columns_kernel<<<blocks((size_t) n * DIM), 256, 0, net.stream>>>(p.big, 3 * DIM, i * DIM, DIM, net.vec(at + "qkv.bias"), to[i], (size_t) n * DIM);
        p.attend(at, turns, n);
        net.matmul(at + "proj", net.q, p.y.p, n);
        net.residual(x, 0, nullptr, p.y.p, n, net.vec(at + "proj.bias"), nullptr);
        p.norm(x, net.h, n, net.vec(at + "norm2.weight"), nullptr, nullptr);
        half * up = p.big, * gate = p.big + (size_t) n * HIDDEN;
        net.matmul(at + "ffn_up", net.h, up, n);
        net.matmul(at + "ffn_gate", net.h, gate, n);
        p.situ(up, gate, HIDDEN, net.vec(at + "ffn_up.bias"), net.vec(at + "ffn_gate.bias"), n);
        net.matmul(at + "ffn_down", net.h, p.y.p, n);
        net.residual(x, 0, nullptr, p.y.p, n, net.vec(at + "ffn_down.bias"), nullptr);
    }
    net.finish();
    return x;
}

} // namespace

std::vector<float> draw_latents(const Weights & file, DeviceArray<half> prompt, int tokens, const DrawOptions & o) {
    const int side = o.side / 16, patches = side * side, n = patches + tokens;
    std::vector<float> sigmas;
    { std::istringstream s(file.text("moss.sigmas")); for (float v; s >> v;) sigmas.push_back(v); }
    const int steps = (int) sigmas.size();
    sigmas.push_back(0);

    std::vector<float> latents((size_t) patches * DRAW_CHANNELS);
    { // the noise is drawn channel by channel, as PyTorch would
        const std::vector<float> noise = trandn::Generator(o.seed).randn(latents.size());
        for (int i = 0; i < patches; i++) for (int c = 0; c < DRAW_CHANNELS; c++) latents[(size_t) i * DRAW_CHANNELS + c] = noise[(size_t) c * patches + i];
    }
    const DeviceArray<float> turns = on_gpu(make_turns(side, tokens));
    const DeviceArray<float> text = refine(file, prompt, tokens, turns + (size_t) patches * D);
    prompt.reset();

    // Everything else is uploaded before the weights, which would hold it up on their way over.
    DeviceArray<half> waves((size_t) steps * 256);
    DeviceArray<float> lengths((size_t) steps * DRAW_CHANNELS), z = on_gpu(latents);
    {
        std::vector<half> t;
        std::vector<float> l;
        for (int step = 0; step < steps; step++) {
            for (int i = 0; i < 256; i++) {
                const double angle = sigmas[step] * 1000.0 * std::pow(10000.0, -(i % 128) / 128.0);
                t.push_back(__float2half((float) (i < 128 ? std::cos(angle) : std::sin(angle))));
            }
            l.insert(l.end(), DRAW_CHANNELS, sigmas[step + 1] - sigmas[step]);
        }
        waves.upload(t.data());
        lengths.upload(l.data());
    }
    GpuWeights w(file, "moss", "layers", steps, o.blocks);
    int layers = 0;
    while (w.has("layers." + std::to_string(layers) + ".norm1.weight")) layers++;
    Painter p(w, n);
    Net & net = p.net;
    DeviceArray<float> x((size_t) n * DIM), change(latents.size()), time(DIM), mod(6 * DIM), head(2 * DIM);
    for (int step = 0; step < steps; step++) {
        net.matmul("time_embedding.0", waves + step * 256, time.p, 1);
        net.act(time.p, net.h.p, 1, DIM, net.vec("time_embedding.0.bias"), SILU);
        net.matmul("time_embedding.2", net.h, time.p, 1);
        net.act(time.p, net.h.p, 1, DIM, net.vec("time_embedding.2.bias"), NONE);
        net.matmul("shared_block_modulation", net.h, mod.p, 1);
        net.act(mod.p, mod.p, 1, 6 * DIM, net.vec("shared_block_modulation.bias"), NONE);
        net.matmul("video_head_modulation", net.h, head.p, 1);
        net.act(head.p, head.p, 1, 2 * DIM, net.vec("video_head_modulation.bias"), NONE);
        const float * shift_a = mod, * scale_a = mod + DIM, * gate_a = mod + 2 * DIM, * shift_f = mod + 3 * DIM, * scale_f = mod + 4 * DIM, * gate_f = mod + 5 * DIM;

        net.act(z.p, net.h.p, patches, DRAW_CHANNELS, nullptr, NONE);
        net.matmul("video_embedder", net.h, x.p, patches);
        net.act(x.p, x.p, patches, DIM, net.vec("video_embedder.bias"), NONE);
        CUDA_CHECK(cudaMemcpyAsync(x + (size_t) patches * DIM, text, text.n * 4, cudaMemcpyDeviceToDevice, net.stream));
        for (int b = 0; b < layers; b++) {
            w.enter(b);
            const std::string at = "layers." + std::to_string(b) + ".";
            in_pieces(n, [&](size_t i, int m) {
                p.norm(x + i * DIM, net.h, m, net.vec(at + "norm1.weight"), scale_a, shift_a);
                net.matmul(at + "proj.q", net.h, net.q + i * DIM, m);
                net.matmul(at + "proj.k", net.h, net.k + i * DIM, m);
                net.matmul(at + "proj.v", net.h, net.v + i * DIM, m);
            });
            p.attend(at, turns, n);
            in_pieces(n, [&](size_t i, int m) {
                net.matmul(at + "proj.o", net.q + i * DIM, p.y.p, m);
                net.residual(x + i * DIM, 0, nullptr, p.y.p, m, nullptr, gate_a);
                p.norm(x + i * DIM, net.h, m, net.vec(at + "norm2.weight"), scale_f, shift_f);
                net.matmul(at + "proj.ffn_up_gate", net.h, p.big, m);
                p.situ(p.big, p.big + HIDDEN, 2 * HIDDEN, nullptr, nullptr, m);
                net.matmul(at + "proj.ffn_down", net.h, p.y.p, m);
                net.residual(x + i * DIM, 0, nullptr, p.y.p, m, nullptr, gate_f);
            });
            w.leave(b);
        }
        in_pieces(patches, [&](size_t i, int m) {
            p.norm(x + i * DIM, net.h, m, net.vec("final_norm_video.weight"), head + DIM, head);
            net.matmul("final_linear_video", net.h, change + i * DRAW_CHANNELS, m);
        });
        residual_kernel<<<blocks(z.n), 256, 0, net.stream>>>(z.p, (const int *) nullptr, change.p, z.n, DRAW_CHANNELS, (const float *) nullptr, lengths + step * DRAW_CHANNELS);
    }
    net.finish();
    z.download(latents.data());
    return latents;
}
