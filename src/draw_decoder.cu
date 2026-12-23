#include "draw.hpp"
#include "maps.cuh"

namespace {

constexpr int GROUPS = 32;

// One block per group of channels
__global__ void group_kernel(const half * x, int pixels, int dim, float * mean, float * inv) {
    __shared__ float a[256], b[256];
    const int t = threadIdx.x, wide = dim / GROUPS;
    const size_t n = (size_t) pixels * wide;
    float s = 0, q = 0;
    for (size_t i = t; i < n; i += 256) { const float v = load(x[i / wide * dim + blockIdx.x * wide + i % wide]); s += v; q += v * v; }
    a[t] = s; b[t] = q;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (t < k) { a[t] += a[t + k]; b[t] += b[t + k]; } __syncthreads(); }
    if (t) return;
    const float m = a[0] / n;
    mean[blockIdx.x] = m;
    inv[blockIdx.x] = 1.0f / sqrtf(b[0] / n - m * m + 1e-6f);
}
__global__ void group_norm_kernel(const half * x, half * out, size_t n, int dim, const float * mean, const float * inv, const float * weight, const float * bias, bool silu) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int c = e % dim, g = c / (dim / GROUPS);
    const float v = (load(x[e]) - mean[g]) * inv[g] * weight[c] + bias[c];
    store(silu ? v / (1.0f + expf(-v)) : v, out[e]);
}
// Rows 'first' and on of the map at twice the size
__global__ void double_kernel(const half * x, int side, int dim, int first, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int row = e / dim, py = (first + row / (2 * side)) / 2, px = row % (2 * side) / 2;
    out[e] = x[((size_t) py * side + px) * dim + e % dim];
}
__global__ void softmax_kernel(float * x, half * out, int n) {
    __shared__ float part[128];
    const int t = threadIdx.x;
    x += (size_t) blockIdx.x * n; out += (size_t) blockIdx.x * n;
    float top = -1e30f, sum = 0;
    for (int i = t; i < n; i += 128) top = fmaxf(top, x[i]);
    part[t] = top;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (t < k) part[t] = fmaxf(part[t], part[t + k]); __syncthreads(); }
    top = part[0];
    __syncthreads();
    for (int i = t; i < n; i += 128) sum += x[i] = expf(x[i] - top);
    part[t] = sum;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (t < k) part[t] += part[t + k]; __syncthreads(); }
    for (int i = t; i < n; i += 128) store(x[i] / part[0], out[i]);
}

__global__ void add_kernel(half * to, const half * x, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) store(load(to[e]) + load(x[e]), to[e]);
}

struct Decoder : Maps {
    DeviceArray<float> mean { GROUPS }, inv { GROUPS };
    explicit Decoder(const Weights & file) : Maps(file, "vae") {}

    void measure(const std::string & name, const half * x, int side) { // for normed_rows
        group_kernel<<<GROUPS, 256, 0, s>>>(x, side * side, (int) w.get(name + ".weight").ne[0], mean, inv);
        net.profile.mark("group norm", s);
    }
    void normed_rows(const std::string & name, const half * x, size_t pixels, bool silu, half * out) {
        const int dim = (int) w.get(name + ".weight").ne[0];
        group_norm_kernel<<<blocks(pixels * dim), 256, 0, s>>>(x, out, pixels * dim, dim, mean, inv, net.vec(name + ".weight"), net.vec(name + ".bias"), silu);
        net.profile.mark("group norm", s);
    }
    // A 3 x 3 convolution of a map that is made strip by strip, as whole ones are what takes the memory: fill(row, rows, to).
    // onto: add to what out holds
    template <class F> void conv_strips(const std::string & name, int side, half * out, bool onto, F fill) {
        constexpr int STRIP = 64;
        const int dim = (int) w.get(name + ".weight").ne[0] / 9, cols = channels(name);
        DeviceArray<half> part((size_t) std::min(side, STRIP + 2) * side * dim);
        in_chunks(side, STRIP, [&](int y, int rows) {
            const int from = std::max(0, y - 1), to = std::min(side, y + rows + 1);
            fill(from, to - from, part.p);
            conv(name, part, Window { side, 0, 3, 1, from }, y * side, (y + rows) * side,
                 [&](int i, int m, int) {
                     half * to = out + (size_t) i * cols;
                     net.act(net.y.p, onto ? net.h.p : to, m, cols, net.vec_or_null(name + ".bias"), NONE);
                     if (onto) add(to, net.h, (size_t) m * cols);
                 });
        });
    }
    void normed_conv(const std::string & norm, const std::string & name, const half * x, int side, half * out, bool onto = false) {
        const size_t line = (size_t) side * w.get(norm + ".weight").ne[0];
        measure(norm, x, side);
        conv_strips(name, side, out, onto, [&](int row, int rows, half * to) { normed_rows(norm, x + row * line, (size_t) rows * side, true, to); });
    }
    void doubled_conv(const std::string & name, const half * x, int side, half * out) {
        const int dim = (int) w.get(name + ".weight").ne[0] / 9;
        conv_strips(name, 2 * side, out, false, [&](int row, int rows, half * to) {
            const size_t n = (size_t) rows * 2 * side * dim;
            double_kernel<<<blocks(n), 256, 0, s>>>(x, side, dim, row, to, n);
        });
    }
    DeviceArray<half> map(const std::string & name, int side) { return DeviceArray<half>((size_t) side * side * channels(name)); } // for what a layer makes
    void add(half * to, const half * x, size_t n) { add_kernel<<<blocks(n), 256, 0, s>>>(to, x, n); }
    DeviceArray<half> resnet(const std::string & name, DeviceArray<half> x, int side) {
        DeviceArray<half> h = map(name + ".conv1", side);
        normed_conv(name + ".norm1", name + ".conv1", x, side, h);
        if (const std::string cut = name + ".conv_shortcut"; w.has(cut + ".weight")) { // in place: it makes fewer channels than it reads
            const int cols = channels(cut);
            conv(cut, x, side, 1, [&](int i, int m, int) { net.act(net.y.p, x + (size_t) i * cols, m, cols, net.vec_or_null(cut + ".bias"), NONE); });
            x.n = (size_t) side * side * cols;
        }
        normed_conv(name + ".norm2", name + ".conv2", h, side, x, true);
        return x;
    }
    void attend(const std::string & name, DeviceArray<half> & x, int side) { // one head
        const int n = side * side, dim = channels(name + ".to_q"), rows = 512;
        DeviceArray<half> h(x.n);
        measure(name + ".group_norm", x, side);
        normed_rows(name + ".group_norm", x, n, false, h);
        const DeviceArray<half> q = conv(name + ".to_q", h, side, 1, NONE), k = conv(name + ".to_k", h, side, 1, NONE), v = conv(name + ".to_v", h, side, 1, NONE);
        DeviceArray<half> r((size_t) n * dim), share((size_t) rows * n);
        DeviceArray<float> score((size_t) rows * n);
        const float scale = 1.0f / std::sqrt((float) dim), one = 1, zero = 0;
        in_chunks(n, rows, [&](int i, int m) {
            blas_check(cublasGemmEx(net.blas.h, CUBLAS_OP_T, CUBLAS_OP_N, n, m, dim, &scale, k.p, CUDA_R_16F, dim, q + (size_t) i * dim, CUDA_R_16F, dim, &zero,
                                    score.p, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            softmax_kernel<<<m, 128, 0, s>>>(score, share, n);
            blas_check(cublasGemmEx(net.blas.h, CUBLAS_OP_N, CUBLAS_OP_N, dim, m, n, &one, v.p, CUDA_R_16F, dim, share.p, CUDA_R_16F, n, &zero,
                                    r + (size_t) i * dim, CUDA_R_16F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        });
        r = conv(name + ".to_out.0", r, side, 1, NONE);
        add(x, r, x.n);
    }
};

} // namespace

Image decode_latents(const Weights & file, const std::vector<float> & latents, int size) {
    const int from = size / 16;
    int side = 2 * from;
    Decoder d(file);
    std::vector<float> scale(DRAW_CHANNELS), shift(DRAW_CHANNELS);
    auto host = file.tensors("vae");
    memcpy(scale.data(), host.at("latent_std")->data, DRAW_CHANNELS * 4);
    memcpy(shift.data(), host.at("latent_mean")->data, DRAW_CHANNELS * 4);
    std::vector<float> z((size_t) side * side * 32); // the 128 channels are 32 of 2 x 2 pixels
    for (int y = 0; y < side; y++) for (int x = 0; x < side; x++) for (int c = 0; c < 32; c++) {
        const int k = c * 4 + y % 2 * 2 + x % 2;
        z[((size_t) y * side + x) * 32 + c] = latents[((size_t) (y / 2) * from + x / 2) * DRAW_CHANNELS + k] * scale[k] + shift[k];
    }
    DeviceArray<half> x(z.size());
    { const DeviceArray<float> f = on_gpu(z); d.net.act(f.p, x.p, side * side, 32, nullptr, NONE); }
    if (d.w.has("post_quant_conv.weight")) x = d.conv("post_quant_conv", x, side, 1, NONE);
    x = d.conv("conv_in", x, side, 3, NONE);
    x = d.resnet("mid_block.resnets.0", std::move(x), side);
    d.attend("mid_block.attentions.0", x, side);
    x = d.resnet("mid_block.resnets.1", std::move(x), side);
    for (int b = 0; b < 4; b++) {
        const std::string p = "up_blocks." + std::to_string(b) + ".";
        for (int i = 0; i < 3; i++) x = d.resnet(p + "resnets." + std::to_string(i), std::move(x), side);
        if (!d.w.has(p + "upsamplers.0.conv.weight")) continue;
        DeviceArray<half> twice = d.map(p + "upsamplers.0.conv", 2 * side);
        d.doubled_conv(p + "upsamplers.0.conv", x, side, twice);
        x = std::move(twice);
        side *= 2;
        d.net.finish();
        trim_gpu_pool(); // what the smaller maps leave behind does not fit the larger ones
    }
    DeviceArray<half> last = d.map("conv_out", side);
    d.normed_conv("conv_norm_out", "conv_out", x, side, last);
    std::vector<half> rgb(last.n);
    d.net.finish();
    last.download(rgb.data());
    Image r { side, side, std::vector<unsigned char>((size_t) side * side * 4, 255) };
    for (size_t i = 0; i < (size_t) side * side; i++) for (int c = 0; c < 3; c++) {
        const float v = __half2float(rgb[i * 3 + c]) * 0.5f + 0.5f;
        r.rgba[i * 4 + c] = (unsigned char) std::lround(std::clamp(v, 0.0f, 1.0f) * 255);
    }
    return r;
}
