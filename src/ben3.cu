// BEN3 on CUDA: a DINOv3 ViT-B/16 encoder and a DPT head. The head's last layers run at full size with 64 channels, so they go
// over the image in strips.
#include "matte.hpp"
#include "maps.cuh"

namespace {

constexpr int DIM = 768, HEADS = 12, HEAD = 64, PATCH = 16, GRID = MATTE_SIZE / PATCH, PATCHES = GRID * GRID;
constexpr int EXTRA = 5, TOKENS = EXTRA + PATCHES; // a class token and four registers come first
constexpr int USED[] = { 1, 4, 7, 10 };            // blocks whose output the head reads; there is nothing after the last

// y = x + bias, then rotary embedding of the patches' rows: a quarter of a head each for sin and cos of y and x
__global__ void rotary_kernel(const half * x, const float * bias, half * y, int n) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x; // a pair of channels, HEAD / 2 apart
    if (e >= n * DIM / 2) return;
    const int row = e / (DIM / 2), pair = e % (DIM / 2), head = pair / (HEAD / 2), c = pair % (HEAD / 2);
    const int a = head * HEAD + c, b = a + HEAD / 2;
    x += (size_t) row * DIM; y += (size_t) row * DIM;
    const float p = __half2float(x[a]) + (bias ? bias[a] : 0.0f), q = __half2float(x[b]) + (bias ? bias[b] : 0.0f);
    float sin_ = 0, cos_ = 1;
    if (row >= EXTRA) {
        const int patch = row - EXTRA, k = c % 16;
        const float at = 2 * ((c < 16 ? patch / GRID : patch % GRID) + 0.5f) / GRID - 1;
        sincosf(2 * (float) M_PI * at * powf(100.0f, -k / 16.0f), &sin_, &cos_);
    }
    y[a] = __float2half(p * cos_ - q * sin_);
    y[b] = __float2half(q * cos_ + p * sin_);
}

// Transposed convolution without overlap: x rows are [k][k][dim], the k x k output pixels of each input pixel
__global__ void unfold_kernel(const half * x, int side, int k, int dim, const float * bias, int first, size_t n, half * out) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int width = k * k * dim, row = first + e / width, c = e % width, tap = c / dim;
    const size_t y = row / side * k + tap / k, z = row % side * k + tap % k;
    out[(y * side * k + z) * dim + c % dim] = __float2half(__half2float(x[e]) + bias[c % dim]);
}
// Transposed convolution with a kernel of 4, stride 2 and padding 1: adds up what the input pixels gave. x: [pixels][4][4][dim] for
// input rows from 'base' on, out: output rows from 'first' on, after ReLU.
__global__ void overlap_kernel(const half * x, int side, int base, int dim, const float * bias, int first, size_t n, half * out) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int c = e % dim, pixel = e / dim, y = first + pixel / (2 * side), z = pixel % (2 * side);
    float v = bias[c];
    for (int ky = (y + 1) % 2; ky < 4; ky += 2) for (int kx = (z + 1) % 2; kx < 4; kx += 2) {
        const int iy = (y + 1 - ky) / 2, ix = (z + 1 - kx) / 2;
        if (y + 1 < ky || z + 1 < kx || iy >= side || ix >= side) continue;
        v += __half2float(x[(((size_t) (iy - base) * side + ix) * 16 + ky * 4 + kx) * dim + c]);
    }
    out[e] = __float2half(v > 0 ? v : 0);
}
__global__ void add_kernel(half * x, const half * y, const float * bias, int dim, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) x[e] = __float2half(__half2float(x[e]) + __half2float(y[e]) + (bias ? bias[e % dim] : 0.0f));
}
__global__ void sigmoid_kernel(float * x, const float * bias, int n) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) x[e] = 1.0f / (1.0f + expf(-x[e] - bias[0]));
}

struct Features { DeviceArray<half> x[4]; };

Features encode(const Weights & file, const float * image) {
    GpuWeights w(file, "vit", "blocks");
    Net net(w, DIM, 0, 0);
    net.heads = HEADS;
    net.own = DeviceArray<half>((size_t) 2 * TOKENS * 4 * DIM);
    net.h = { net.own.p, net.own.n / 2 };
    net.y = { net.h.p + net.h.n, net.h.n };
    net.reserve(TOKENS, TOKENS, DIM);
    const cudaStream_t s = net.stream;
    DeviceArray<float> x((size_t) TOKENS * DIM);
    patch_kernel<<<blocks((size_t) PATCHES * PATCH * PATCH * 3), 256, 0, s>>>(image, MATTE_SIZE, PATCH, net.h, (size_t) PATCHES * PATCH * PATCH * 3);
    net.matmul("patch", net.h, x + EXTRA * DIM, PATCHES);
    net.act(x + EXTRA * DIM, x + EXTRA * DIM, PATCHES, DIM, net.vec("patch.bias"), NONE);
    CUDA_CHECK(cudaMemcpyAsync(x, net.vec("extra"), EXTRA * DIM * 4, cudaMemcpyDeviceToDevice, s));
    Features out;
    for (int b = 0, taken = 0; taken < 4; b++) {
        w.enter(b);
        const std::string p = "blocks." + std::to_string(b) + ".";
        net.layer_norm(p + "norm1", x.p, nullptr, net.h.p, TOKENS, DIM, 1e-5f);
        for (const bool key : { false, true }) {
            const std::string n = p + (key ? "k" : "q");
            net.matmul(n, net.h, net.y.p, TOKENS);
            rotary_kernel<<<blocks((size_t) TOKENS * DIM / 2), 256, 0, s>>>(net.y, net.vec_or_null(n + ".bias"), key ? net.k : net.q, TOKENS);
        }
        net.project_v(p + "v", 0, TOKENS);
        AttentionArgs a { net.q.p, net.k.p, net.v.p, net.q.p, HEADS, TOKENS, TOKENS };
        a.lse = net.lse;
        attention(HEAD, a, s);
        net.profile.mark("attention", s);
        const float * bias = net.output_bias(p + "v", p + "out");
        net.matmul(p + "out", net.q, net.y.p, TOKENS);
        net.residual(x, 0, nullptr, net.y.p, TOKENS, bias, net.vec(p + "scale1"));
        net.ff_gelu(p + "mlp", x, TOKENS, GELU_ERF, net.vec(p + "scale2"), [&](int i, int m) { net.layer_norm(p + "norm2", x + (size_t) i * DIM, nullptr, net.h.p, m, DIM, 1e-5f); });
        w.leave(b);
        if (b != USED[taken]) continue;
        out.x[taken] = DeviceArray<half>((size_t) PATCHES * DIM);
        net.act(x + EXTRA * DIM, out.x[taken++].p, PATCHES, DIM, nullptr, NONE);
    }
    net.finish();
    return out;
}

struct Head : Maps {
    static constexpr int C = 256;
    Head(const Weights & file) : Maps(file, "dpt") { corners = false; }

    // x += conv2(relu(conv1(relu(x))))
    void residual(const std::string & p, DeviceArray<half> & x, int side) {
        const DeviceArray<half> t = conv(p + "conv1", x, Window { side, 0, 3, 1, 0, true }, 0, side * side, RELU);
        conv(p + "conv2", t, side, 3, [&](int i, int m, int cols) {
            add_kernel<<<blocks((size_t) m * cols), 256, 0, s>>>(x + (size_t) i * cols, net.y, net.vec(p + "conv2.bias"), cols, (size_t) m * cols);
        });
    }
    // k: how much larger the map gets by a transposed convolution
    DeviceArray<half> stage(int i, DeviceArray<half> & feature, int k) {
        const std::string n = std::to_string(i);
        DeviceArray<half> x = conv("project" + n, feature, GRID, 1, NONE);
        feature.reset();
        int side = GRID;
        if (k > 1) {
            const std::string up = "enlarge" + n;
            const int dim = (int) w.get(up + ".bias").ne[0];
            DeviceArray<half> large((size_t) PATCHES * k * k * dim);
            in_chunks(PATCHES, (int) std::min<size_t>(ROWS, net.y.n / (k * k * dim)), [&](int first, int m) {
                const int cols = net.matmul(up, x + (size_t) first * dim, net.y.p, m);
                unfold_kernel<<<blocks((size_t) m * cols), 256, 0, s>>>(net.y, GRID, k, dim, net.vec(up + ".bias"), first, (size_t) m * cols, large);
            });
            x = std::move(large);
            side *= k;
        } else if (i == 3) {
            x = conv("shrink3", x, Window { GRID, 0, 3, 2 }, 0, PATCHES / 4, NONE);
            side /= 2;
        }
        return conv("enter" + n, x, side, 3, NONE);
    }

    std::vector<float> run(Features & f) {
        // From the coarsest map to the finest
        DeviceArray<half> x = stage(3, f.x[3], 1);
        int side = GRID / 2;
        for (int i = 3; ; i--) {
            const std::string p = "fuse" + std::to_string(i) + ".";
            if (i < 3) {
                DeviceArray<half> y = stage(i, f.x[i], i == 0 ? 4 : i == 1 ? 2 : 1);
                residual(p + "in.", y, side);
                add_kernel<<<blocks(x.n), 256, 0, s>>>(x, y, nullptr, C, x.n);
            }
            residual(p + "out.", x, side);
            if (i == 0) break;
            DeviceArray<half> next((size_t) 4 * side * side * C);
            in_chunks(4 * side * side, ROWS, [&](int first, int m) {
                resize(x.p, side, C, first, m, 2 * side, nullptr, nullptr, net.h, C);
                net.matmul(p + "last", net.h, net.y.p, m);
                net.act(net.y.p, next + (size_t) first * C, m, C, net.vec(p + "last.bias"), NONE);
            });
            x = std::move(next);
            side *= 2;
        }

        // Three masks are on offer, and a small network says which is best. It reads the mean of the next map, which is the mean
        // of this one through that map's linear layer: doubling the size does not change a mean.
        mean_kernel<<<C, 128, 0, s>>>(x, side * side, C, net.h);
        DeviceArray<half> t(C);
        net.matmul("fuse0.last", net.h, net.y.p, 1);
        net.act(net.y.p, t.p, 1, C, net.vec("fuse0.last.bias"), NONE);
        const int middle = net.matmul("choose1", t, net.y.p, 1);
        net.act(net.y.p, net.h.p, 1, middle, net.vec("choose1.bias"), RELU);
        DeviceArray<float> votes(3);
        net.matmul("choose2", net.h, votes.p, 1);
        net.act(votes.p, votes.p, 1, 3, net.vec("choose2.bias"), NONE);
        net.finish();
        float v[3];
        votes.download(v);
        const std::string mask = "mask" + std::to_string(std::max_element(v, v + 3) - v) + ".";

        const int S = MATTE_SIZE, H = S / 2, STRIP = 64;
        DeviceArray<float> out((size_t) S * S);
        for (int first = 0; first < S; first += STRIP) { // rows of the output; each layer before needs a few more on both sides
            struct Range { int a, b; };
            auto grown = [](Range r, int by, int limit) { return Range { std::max(r.a - by, 0), std::min(r.b + by, limit) }; };
            const Range r5 = { first, first + STRIP }, r4 = grown(r5, 1, S), r3 = grown(r4, 1, S);
            const Range r2 = { std::max(r3.a - 2, 0) / 2, std::min(r3.b / 2 + 1, H) }, r1 = grown(r2, 1, H);
            DeviceArray<half> a((size_t) (r1.b - r1.a) * H * C);
            in_chunks((r1.b - r1.a) * H, ROWS, [&](int i, int m) {
                resize(x.p, side, C, r1.a * H + i, m, H, nullptr, nullptr, net.h, C);
                net.matmul("fuse0.last", net.h, net.y.p, m);
                net.act(net.y.p, a + (size_t) i * C, m, C, net.vec("fuse0.last.bias"), NONE);
            });
            const DeviceArray<half> b = conv("narrow", a, Window { H, 0, 3, 1, r1.a }, r2.a * H, r2.b * H, NONE);
            a.reset();
            const int wide = channels("double"), dim = wide / 16, in = channels("narrow");
            DeviceArray<half> c((size_t) (r2.b - r2.a) * H * wide), d((size_t) (r3.b - r3.a) * S * dim);
            in_chunks((r2.b - r2.a) * H, ROWS, [&](int i, int m) { net.matmul("double", b + (size_t) i * in, c + (size_t) i * wide, m); });
            overlap_kernel<<<blocks(d.n), 256, 0, s>>>(c, H, r2.a, dim, net.vec("double.bias"), r3.a, d.n, d);
            net.profile.mark("overlap", s);
            c.reset();
            const DeviceArray<half> e = conv("smooth", d, Window { S, 0, 3, 1, r3.a }, r4.a * S, r4.b * S, RELU);
            conv(mask + "conv1", e, Window { S, 0, 3, 1, r4.a }, r5.a * S, r5.b * S, [&](int i, int m, int cols) {
                net.act(net.y.p, net.y.p, m, cols, net.vec(mask + "conv1.bias"), RELU);
                net.matmul(mask + "conv2", net.y, out + i, m);
            });
        }
        sigmoid_kernel<<<blocks(out.n), 256, 0, s>>>(out, net.vec(mask + "conv2.bias"), (int) out.n);
        net.finish();
        std::vector<float> r(out.n);
        out.download(r.data());
        return r;
    }
};

} // namespace

std::vector<float> ben3_mask(const Weights & file, const std::vector<float> & rgb) {
    const DeviceArray<float> image = on_gpu(rgb);
    Features f = encode(file, image);
    trim_gpu_pool();
    return Head(file).run(f);
}
