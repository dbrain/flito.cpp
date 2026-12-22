// RMBG-2.0 on CUDA. Maps are half [pixels][channels], so every convolution is a gather of its window into rows and one matmul.
// The encoder sees the image twice, at full and at half size: both go through each block together.
#include "matte.hpp"
#include "maps.cuh"

namespace {

constexpr int WINDOW = 12, CELLS = WINDOW * WINDOW, NEAR = (2 * WINDOW - 1) * (2 * WINDOW - 1), HEAD = 32;
static_assert(ROWS % CELLS == 0);

// Layer norm of a row put together from 'parts' rows of x, each dim wide. Zeros if order says -1.
__global__ void gather_norm_kernel(const float * x, const int * order, int parts, int dim, half * out, const float * weight, const float * bias) {
    constexpr int T = 128;
    __shared__ float part[T], value[WIDEST];
    const int t = threadIdx.x, width = parts * dim;
    order += (size_t) blockIdx.x * parts;
    out += (size_t) blockIdx.x * width;
    if (order[0] < 0) { for (int c = t; c < width; c += T) out[c] = __float2half(0); return; }
    float s = 0;
    for (int c = t; c < width; c += T) s += value[c] = x[(size_t) order[c / dim] * dim + c % dim];
    auto total = [&] {
        part[t] = s;
        __syncthreads();
        for (int k = T / 2; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
        const float r = part[0] / width;
        __syncthreads();
        return r;
    };
    const float mean = total();
    s = 0;
    for (int c = t; c < width; c += T) { const float v = value[c] - mean; s += v * v; }
    const float inv = 1.0f / sqrtf(total() + 1e-5f);
    for (int c = t; c < width; c += T) out[c] = __float2half((value[c] - mean) * inv * weight[c] + bias[c]);
}

// x[order[row]] += y + bias, except where order says -1
__global__ void scatter_kernel(float * x, const int * order, const half * y, size_t n, int dim, const float * bias) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n || order[e / dim] < 0) return;
    x[(size_t) order[e / dim] * dim + e % dim] += __half2float(y[e]) + bias[e % dim];
}

// One window and head per block, one query per thread. Rows of qkv are [q, k, v]. near: [heads][NEAR], added to the scores by
// distance. zone: cells of different zones do not see each other; null: all do.
__global__ void window_kernel(const half * qkv, half * out, int heads, const float * qkv_bias, const float * near, const uint8_t * zone) {
    __shared__ float k[CELLS * HEAD], v[CELLS * HEAD], close[NEAR];
    __shared__ uint8_t zones[CELLS];
    const int t = threadIdx.x, head = blockIdx.x, C = heads * HEAD;
    const size_t row = (size_t) blockIdx.y * CELLS + t;
    qkv += row * 3 * C + head * HEAD;
    qkv_bias += head * HEAD;
    float q[HEAD], sum[HEAD];
    for (int d = 0; d < HEAD; d++) {
        q[d] = (__half2float(qkv[d]) + qkv_bias[d]) * 0.17677669529663687f; // 1 / sqrt(HEAD)
        k[t * HEAD + d] = __half2float(qkv[C + d]) + qkv_bias[C + d];
        v[t * HEAD + d] = __half2float(qkv[2 * C + d]) + qkv_bias[2 * C + d];
        sum[d] = 0;
    }
    for (int i = t; i < NEAR; i += CELLS) close[i] = near[head * NEAR + i];
    zones[t] = zone ? zone[row] : 0;
    __syncthreads();
    float top = -1e30f, total = 0; // of the scores so far; what is summed up is relative to exp(top)
    const int mine = zones[t], y = t / WINDOW, x = t % WINDOW;
    for (int j = 0; j < CELLS; j++) {
        if (zones[j] != mine) continue;
        float s = close[(y - j / WINDOW + WINDOW - 1) * (2 * WINDOW - 1) + x - j % WINDOW + WINDOW - 1];
        for (int d = 0; d < HEAD; d++) s += q[d] * k[j * HEAD + d];
        if (s > top) {
            const float f = expf(top - s);
            for (int d = 0; d < HEAD; d++) sum[d] *= f;
            total *= f;
            top = s;
        }
        const float w = expf(s - top);
        total += w;
        for (int d = 0; d < HEAD; d++) sum[d] += w * v[j * HEAD + d];
    }
    out += row * C + head * HEAD;
    for (int d = 0; d < HEAD; d++) out[d] = __float2half(sum[d] / total);
}

// The image cut into tiles of side x side: pixel p of the map has p of every tile, all red first
__global__ void tiles_kernel(const float * image, int side, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int across = MATTE_SIZE / side, width = 3 * across * across, row = e / width, c = e % width, tile = c % (across * across);
    const int y = tile / across * side + row / side, x = tile % across * side + row % side;
    out[e] = __float2half(image[((size_t) y * MATTE_SIZE + x) * 3 + c / (across * across)]);
}

// Rows of the k x k pixels around each one, every one moved by its offset (y, x) and scaled by its modulator, for 64 channels
__global__ void moved_kernel(const half * x, int side, int k, int first, const float * offset, const float * offset_bias,
                             const float * modulator, const float * modulator_bias, half * out) {
    constexpr int D = 64;
    const int c = threadIdx.x, row = first + blockIdx.x, taps = k * k;
    offset += (size_t) blockIdx.x * 2 * taps;
    modulator += (size_t) blockIdx.x * taps;
    out += (size_t) blockIdx.x * taps * D;
    for (int i = 0; i < taps; i++) {
        const float y = row / side + i / k - k / 2 + offset[2 * i] + offset_bias[2 * i], px = row % side + i % k - k / 2 + offset[2 * i + 1] + offset_bias[2 * i + 1];
        const float fy = floorf(y), fx = floorf(px);
        float v = 0;
        if (fy >= -1 && fx >= -1 && fy < side && fx < side) for (int j = 0; j < 4; j++) {
            const int iy = (int) fy + j / 2, ix = (int) fx + j % 2;
            if (iy < 0 || ix < 0 || iy >= side || ix >= side) continue;
            v += (j / 2 ? y - fy : 1 - y + fy) * (j % 2 ? px - fx : 1 - px + fx) * __half2float(x[((size_t) iy * side + ix) * D + c]);
        }
        out[i * D + c] = __float2half(v * 2.0f / (1.0f + expf(-modulator[i] - modulator_bias[i])));
    }
}

// x row *= sigmoid(gate + bias)
__global__ void sigmoid_gate_kernel(half * x, const float * gate, const float * bias, int dim, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) x[e] = __float2half(__half2float(x[e]) / (1.0f + expf(-gate[e / dim] - bias[0])));
}

// The output: the decoder's map enlarged, plus two convolutions of the full image that are one table by now
__global__ void output_kernel(const float * low, int side, const float * image, const float * taps, const float * bias1, const float * bias2, float * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, S = MATTE_SIZE;
    if (e >= S * S) return;
    const int y = e / S, x = e % S;
    float v = resized(low, side, 1, e, S, 0, true) + bias2[0];
    for (int i = 0; i < 9; i++) {
        const int py = y + i / 3 - 1, px = x + i % 3 - 1;
        if (py < 0 || px < 0 || py >= S || px >= S) continue;
        v += bias1[i];
        for (int j = 0; j < 9; j++) {
            const int qy = py + j / 3 - 1, qx = px + j % 3 - 1;
            if (qy < 0 || qx < 0 || qy >= S || qx >= S) continue;
            for (int c = 0; c < 3; c++) v += taps[i * 27 + j * 3 + c] * image[((size_t) qy * S + qx) * 3 + c];
        }
    }
    out[e] = 1.0f / (1.0f + expf(-v));
}

int squares(int side) { return side * side + side * side / 4; } // pixels of a map at full and at half size

// Which pixel is in which cell of which window, for both sizes; -1 fills windows up at the edge.
struct Cells {
    DeviceArray<int> order;
    DeviceArray<uint8_t> zone;
    int rows = 0;
    Cells(int side, int shift) {
        std::vector<int> o;
        std::vector<uint8_t> z;
        for (int s = side, base = 0; s >= side / 2; base += s * s, s /= 2) {
            const int padded = (s + WINDOW - 1) / WINDOW * WINDOW;
            for (int w = 0; w < padded * padded / CELLS; w++) for (int c = 0; c < CELLS; c++) {
                const int y = w / (padded / WINDOW) * WINDOW + c / WINDOW, x = w % (padded / WINDOW) * WINDOW + c % WINDOW;
                const int py = (y + shift) % padded, px = (x + shift) % padded;
                o.push_back(py < s && px < s ? base + py * s + px : -1);
                z.push_back(shift ? (y >= padded - shift) * 2 + (x >= padded - shift) : 0);
            }
        }
        rows = (int) o.size();
        order = DeviceArray<int>(rows); order.upload(o.data());
        if (shift) { zone = DeviceArray<uint8_t>(rows); zone.upload(z.data()); }
    }
};

struct Features { DeviceArray<half> x[4]; }; // after each stage: 256, 128, 64, 32 pixels wide, then the same at half size

Features encode(const Weights & file, const float * image) {
    GpuWeights w(file, "swin", "blocks");
    int dim = file.i32("swin.dim"), side = MATTE_SIZE / 4;
    Net net(w, dim, 0, 0);
    net.own = DeviceArray<half>((size_t) 2 * ROWS * WIDEST);
    net.h = { net.own.p, (size_t) ROWS * WIDEST };
    net.y = { net.h.p + net.h.n, net.h.n };
    cudaStream_t s = net.stream;
    DeviceArray<float> x((size_t) squares(side) * dim);
    {
        const size_t half_size = (size_t) MATTE_SIZE * MATTE_SIZE / 4 * 3;
        DeviceArray<float> low(half_size);
        resize_kernel<<<blocks(half_size), 256, 0, s>>>(image, MATTE_SIZE, 3, 0, MATTE_SIZE / 2, true, (const half *) nullptr, (const float *) nullptr, low.p, 3, half_size);
        float * to = x;
        for (int size : { MATTE_SIZE, MATTE_SIZE / 2 }) {
            const int n = size / 4 * (size / 4);
            DeviceArray<half> patches((size_t) n * 48);
            patch_kernel<<<blocks(patches.n), 256, 0, s>>>(size == MATTE_SIZE ? image : low.p, size, 4, patches, patches.n);
            in_chunks(n, ROWS, [&](int i, int m) {
                net.matmul("patch", patches + (size_t) i * 48, net.y.p, m);
                net.act(net.y.p, net.y.p, m, dim, net.vec("patch.bias"), NONE);
                net.layer_norm("patch_norm", net.y.p, nullptr, to + (size_t) i * dim, m, dim, 1e-5f);
            });
            to += (size_t) n * dim;
        }
        net.finish();
    }
    Features out;
    int step = 0;
    for (int stage = 0; stage < 4; stage++) {
        const std::string norm = "out_norm." + std::to_string(stage);
        const int depth = stage == 2 ? 18 : 2;
        if (stage) { // four pixels become one, twice as wide
            w.enter(step);
            const std::string p = "blocks." + std::to_string(step) + ".";
            std::vector<int> four;
            for (int from = side, base = 0; from >= side / 2; base += from * from, from /= 2)
                for (int y = 0; y < from; y += 2) for (int z = 0; z < from; z += 2) for (int k = 0; k < 4; k++) four.push_back(base + (y + k % 2) * from + z + k / 2);
            DeviceArray<int> order(four.size());
            order.upload(four.data());
            side /= 2;
            DeviceArray<float> next((size_t) squares(side) * 2 * dim);
            in_chunks(squares(side), ROWS, [&](int i, int m) {
                gather_norm_kernel<<<m, 128, 0, s>>>(x, order + (size_t) i * 4, 4, dim, net.h, net.vec(p + "merge_norm.weight"), net.vec(p + "merge_norm.bias"));
                net.matmul(p + "merge", net.h, next + (size_t) i * 2 * dim, m);
            });
            net.finish();
            x = std::move(next);
            dim *= 2;
        }
        const Cells cells[2] = { { side, 0 }, { side, WINDOW / 2 } };
        net.dim = dim;
        for (int b = 0; b < depth; b++) {
            if (b || !stage) w.enter(step);
            std::string p = "blocks." + std::to_string(step) + ".";
            const Cells & at = cells[b % 2];
            in_chunks(at.rows, ROWS, [&](int i, int m) {
                gather_norm_kernel<<<m, 128, 0, s>>>(x, at.order + i, 1, dim, net.h, net.vec(p + "norm.weight"), net.vec(p + "norm.bias"));
                net.profile.mark("norm", s);
                net.matmul(p + "qkv", net.h, net.y.p, m);
                window_kernel<<<dim3(dim / HEAD, m / CELLS), CELLS, 0, s>>>(net.y, net.h, dim / HEAD, net.vec(p + "qkv.bias"), net.vec(p + "near"), at.zone.p ? at.zone + i : nullptr);
                net.profile.mark("attention", s);
                net.matmul(p + "proj", net.h, net.y.p, m);
                scatter_kernel<<<blocks((size_t) m * dim), 256, 0, s>>>(x, at.order + i, net.y, (size_t) m * dim, dim, net.vec(p + "proj.bias"));
                net.profile.mark("residual", s);
            });
            w.leave(step++);
            w.enter(step);
            p = "blocks." + std::to_string(step) + ".";
            in_chunks(squares(side), ROWS, [&](int i, int m) {
                net.layer_norm(p + "norm", x + (size_t) i * dim, nullptr, net.h.p, m, dim, 1e-5f);
                net.matmul(p + "fc1", net.h, net.y.p, m);
                net.act(net.y.p, net.h.p, m, 4 * dim, net.vec(p + "fc1.bias"), GELU_ERF);
                net.matmul(p + "fc2", net.h, net.y.p, m);
                net.residual(x, i, nullptr, net.y.p, m, net.vec(p + "fc2.bias"), nullptr);
            });
            w.leave(step++);
        }
        out.x[stage] = DeviceArray<half>((size_t) squares(side) * dim);
        net.layer_norm(norm, x.p, nullptr, out.x[stage].p, squares(side), dim, 1e-5f);
        net.finish(); // the windows' lists go
    }
    return out;
}

struct Decoder : Maps {
    const float * image;
    Decoder(const Weights & file, const float * rgb) : Maps(file, "matte"), image(rgb) {}

    // Everything of a decoder block up to its last convolution: 64 channels
    DeviceArray<half> block(const std::string & p, const half * in, int side) {
        constexpr int D = 64;
        const int n = side * side;
        const DeviceArray<half> x = conv(p + "conv_in", in, side, 3, RELU);
        // The layer that joins the five branches is linear, so each branch adds its share right away. The last branch is the
        // same for all pixels and goes into the bias.
        const GpuWeights::Tensor join = w.get(p + "join.weight");
        const int branch = (int) join.ne[0] / 5;
        auto add = [&](int which, const half * from, float * to, int rows, float keep) {
            const float one = 1;
            blas_check(cublasGemmEx(net.blas.h, CUBLAS_OP_T, CUBLAS_OP_N, D, rows, branch, &one, (const half *) join.p + which * branch, CUDA_R_16F, 5 * branch,
                                    from, CUDA_R_16F, branch, &keep, to, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            net.profile.mark("matmul", s);
        };
        DeviceArray<float> sum((size_t) n * D), bias(D), offset((size_t) ROWS * 98), modulator((size_t) ROWS * 49);
        mean_kernel<<<D, 128, 0, s>>>(x, n, D, net.h);
        net.matmul(p + "mean", net.h, net.y.p, 1);
        net.act(net.y.p, net.h.p, 1, branch, net.vec(p + "mean.bias"), RELU);
        add(4, net.h, bias, 1, 0);
        net.act(bias.p, bias.p, 1, D, net.vec(p + "join.bias"), NONE);
        const int kernels[] = { 1, 1, 3, 7 };
        for (int b = 0; b < 4; b++) {
            const std::string q = p + "deform." + std::to_string(b) + ".";
            const int k = kernels[b], width = k * k * D;
            in_chunks(n, (int) std::min<size_t>(ROWS, net.h.n / width), [&](int i, int m) {
                around(x, side, D, k, i, m);
                net.matmul(q + "offset", net.h, offset.p, m);
                net.matmul(q + "modulator", net.h, modulator.p, m);
                moved_kernel<<<m, D, 0, s>>>(x, side, k, i, offset, net.vec(q + "offset.bias"), modulator, net.vec(q + "modulator.bias"), net.h);
                net.profile.mark("deform", s);
                net.matmul(q + "conv", net.h, net.y.p, m);
                net.act(net.y.p, net.y.p, m, branch, net.vec(q + "conv.bias"), RELU);
                add(b, net.y, sum + (size_t) i * D, m, b ? 1 : 0);
            });
        }
        DeviceArray<half> out((size_t) n * D);
        net.act(sum.p, out.p, n, D, bias, RELU);
        return out;
    }

    std::vector<float> run(Features & f, int dim) {
        const int sides[] = { MATTE_SIZE / 4, MATTE_SIZE / 8, MATTE_SIZE / 16, MATTE_SIZE / 32 };
        int side = sides[3], width = 0;
        for (int i = 0; i < 4; i++) width += 2 * dim << i;
        DeviceArray<half> x((size_t) side * side * width);
        for (int i = 0, at = 0; i < 4; i++) { // every stage's map, then its half-size version, brought to this size
            const int d = dim << i, full = sides[i];
            resize(f.x[i].p, full, d, 0, side * side, side, nullptr, nullptr, x + at, width);
            DeviceArray<half> low((size_t) full * full * d);
            resize(f.x[i] + (size_t) full * full * d, full / 2, d, 0, full * full, full, nullptr, nullptr, low, d);
            resize(low.p, full, d, 0, side * side, side, nullptr, nullptr, x + at + d, width);
            at += 2 * d;
        }
        x = conv("squeeze.conv_out", block("squeeze.", x, side), side, 3, NONE);
        DeviceArray<half> above; // the block before's result
        for (int b = 4; b >= 1; b--) {
            const std::string n = std::to_string(b), next = std::to_string(b + 1), p = "block" + n + ".";
            const int from = side;
            side = sides[b - 1];
            const DeviceArray<half> & under = b == 4 ? x : above;
            const int main = (int) (under.n / ((size_t) from * from)), extra = channels("image" + n + ".conv2");
            DeviceArray<half> in((size_t) side * side * (main + extra));
            if (b == 4) resize(under.p, from, main, 0, side * side, side, nullptr, nullptr, in, main + extra);
            else {
                const half * low = f.x[b - 1] + (size_t) side * side * main / 2;
                in_chunks(side * side, ROWS, [&](int i, int m) {
                    resize(f.x[b - 1].p, side, main / 2, i, m, side, nullptr, nullptr, net.h, main);
                    resize(low, side / 2, main / 2, i, m, side, nullptr, nullptr, net.h + main / 2, main);
                    net.matmul("side" + next, net.h, net.y.p, m);
                    resize(under.p, from, main, i, m, side, net.y, net.vec("side" + next + ".bias"), in + (size_t) i * (main + extra), main + extra);
                });
                f.x[b - 1].reset();
            }
            {
                DeviceArray<half> tiles((size_t) MATTE_SIZE * MATTE_SIZE * 3);
                tiles_kernel<<<blocks(tiles.n), 256, 0, s>>>(image, side, tiles, tiles.n);
                const DeviceArray<half> t = conv("image" + n + ".conv1", tiles, side, 3, NONE);
                conv("image" + n + ".conv2", t, side, 3, [&](int i, int m, int cols) {
                    resize((const half *) nullptr, 0, cols, 0, m, 0, net.y, net.vec("image" + n + ".conv2.bias"), in + (size_t) i * (main + extra) + main, main + extra);
                });
            }
            x.reset();
            above = block(p, in, side);
            in.reset();
            if (b == 1) break;
            above = conv(p + "conv_out", above, side, 3, NONE);
            const DeviceArray<half> g = conv("gate" + n + ".conv1", above, side, 3, RELU);
            DeviceArray<float> gate((size_t) side * side);
            net.matmul("gate" + n + ".conv2", g, gate.p, side * side);
            sigmoid_gate_kernel<<<blocks(above.n), 256, 0, s>>>(above, gate, net.vec("gate" + n + ".conv2.bias"), channels(p + "conv_out"), above.n);
        }
        DeviceArray<float> low((size_t) side * side), out((size_t) MATTE_SIZE * MATTE_SIZE);
        conv("block1.conv_out", above, side, 3, [&](int i, int m, int cols) {
            net.act(net.y.p, net.y.p, m, cols, net.vec("block1.conv_out.bias"), NONE);
            net.matmul("head", net.y, low + i, m);
        });
        output_kernel<<<blocks(out.n), 256, 0, s>>>(low, side, image, net.vec("full.taps"), net.vec("full.bias1"), net.vec("full.bias2"), out);
        net.finish();
        std::vector<float> mask(out.n);
        out.download(mask.data());
        return mask;
    }
};

} // namespace

std::vector<float> rmbg_mask(const Weights & file, const std::vector<float> & rgb) {
    const DeviceArray<float> image = on_gpu(rgb);
    Features f = encode(file, image);
    return Decoder(file, image).run(f, file.i32("swin.dim"));
}
