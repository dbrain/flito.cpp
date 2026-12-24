// Convolutional networks for matting. A map is half [pixels][channels], so a convolution is a gather of each pixel's window into
// a row, and one matmul: weights are [out][y][x][in]. Included by .cu files only.
#pragma once
#include "net.cuh"

namespace {

constexpr int ROWS = 33 * 144;  // most rows per matmul
constexpr int WIDEST = 3072;    // columns that ROWS rows may have; wider ones go in fewer rows

template <class F> void in_chunks(int n, int most, F f) { for (int i = 0; i < n; i += most) f(i, std::min(most, n - i)); }

// Rows of p x p pixels of the image, [y][x][3]
__global__ void patch_kernel(const float * image, int side, int p, half * out, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int width = p * p * 3, row = e / width, c = e % width, across = side / p;
    const int y = row / across * p + c / (3 * p), x = row % across * p + c / 3 % p;
    out[e] = __float2half(image[((size_t) y * side + x) * 3 + c % 3]);
}

// How a gather sees a map. x holds the rows of pixels from 'base' on; stride: pixels between outputs; relu: of what is read.
struct Window { int side, dim, k, stride = 1, base = 0; bool relu = false; };
// Rows of the k x k pixels around output pixels 'first' and on, [y][x][dim], zero outside of the map
__global__ void around_kernel(const half * x, Window w, int first, half * out) { // a block: one row
    const int across = w.side / w.stride, row = first + blockIdx.x, y = row / across * w.stride - w.k / 2, z = row % across * w.stride - w.k / 2;
    out += (size_t) blockIdx.x * w.k * w.k * w.dim;
    for (int i = 0; i < w.k; i++) for (int j = 0; j < w.k; j++, out += w.dim) {
        const int py = y + i, px = z + j;
        const bool inside = py >= 0 && px >= 0 && py < w.side && px < w.side;
        const half * from = x + ((size_t) (py - w.base) * w.side + px) * w.dim;
        for (int c = threadIdx.x; c < w.dim; c += blockDim.x) {
            const half v = inside ? from[c] : __ushort_as_half(0);
            out[c] = w.relu && (__half_as_ushort(v) & 0x8000) ? __ushort_as_half(0) : v;
        }
    }
}

// Bilinear. corners: the corner pixels' centres of both maps lie on each other; otherwise the maps' edges do.
struct Between { int a, b; float f; };
__device__ Between between(int i, int from, int to, bool corners) {
    const float p = corners ? (float) i * (from - 1) / (to - 1) : fminf(fmaxf((i + 0.5f) * from / to - 0.5f, 0.0f), from - 1.0f);
    const int a = min((int) p, from - 1);
    return { a, min(a + 1, from - 1), p - a };
}
template <class T> __device__ float resized(const T * x, int from, int dim, int row, int to, int c, bool corners) {
    const Between y = between(row / to, from, to, corners), z = between(row % to, from, to, corners);
    auto at = [&](int j, int i) { return load(x[((size_t) j * from + i) * dim + c]); };
    return (at(y.a, z.a) * (1 - z.f) + at(y.a, z.b) * z.f) * (1 - y.f) + (at(y.b, z.a) * (1 - z.f) + at(y.b, z.b) * z.f) * y.f;
}
// out row = resized x + add + bias; either may be missing. stride: columns between rows of out
template <class T, class O>
__global__ void resize_kernel(const T * x, int from, int dim, int first, int to, bool corners, const half * add, const float * bias, O * out, int stride, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int row = e / dim, c = e % dim;
    store((x ? resized(x, from, dim, first + row, to, c, corners) : 0.0f) + (add ? __half2float(add[e]) : 0.0f) + (bias ? bias[c] : 0.0f), out[(size_t) row * stride + c]);
}

// Mean of each column, one per block
__global__ void mean_kernel(const half * x, int n, int dim, half * out) {
    __shared__ float part[128];
    float s = 0;
    for (int i = threadIdx.x; i < n; i += 128) s += __half2float(x[(size_t) i * dim + blockIdx.x]);
    part[threadIdx.x] = s;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) { if (threadIdx.x < k) part[threadIdx.x] += part[threadIdx.x + k]; __syncthreads(); }
    if (threadIdx.x == 0) out[blockIdx.x] = __float2half(part[0] / n);
}

struct Maps {
    GpuWeights w;
    Net net;
    cudaStream_t s;
    bool corners = true; // how resize works
    Maps(const Weights & file, const std::string & component) : w(file, component), net(w, 64, 0, 0), s(net.stream) {
        net.own = DeviceArray<half>((size_t) 2 * ROWS * WIDEST);
        net.h = { net.own.p, (size_t) ROWS * WIDEST };
        net.y = { net.h.p + net.h.n, net.h.n };
    }
    int channels(const std::string & name) const { return (int) w.get(name + ".weight").ne[1]; }

    void around(const half * x, Window at, int first, int rows) {
        around_kernel<<<rows, std::min(128, (at.dim + 31) / 32 * 32), 0, s>>>(x, at, first, net.h);
        net.profile.mark("gather", s);
    }
    void around(const half * x, int side, int dim, int k, int first, int rows) { around(x, Window { side, dim, k }, first, rows); }

    // f(first, rows, columns) gets each piece of output pixels from .. to in net.y, without the bias. at.dim is filled in.
    template <class F> void conv(const std::string & name, const half * x, Window at, int from, int to, F f) {
        const int width = (int) w.get(name + ".weight").ne[0];
        at.dim = width / (at.k * at.k);
        in_chunks(to - from, (int) std::min<size_t>(ROWS, net.h.n / width), [&](int i, int m) {
            const half * in = x + (size_t) (from + i - at.base * at.side) * width;
            if (at.k > 1 || at.relu) { around(x, at, from + i, m); in = net.h; }
            f(from + i, m, net.matmul(name, in, net.y.p, m));
        });
    }
    template <class F> void conv(const std::string & name, const half * x, int side, int k, F f) { conv(name, x, Window { side, 0, k }, 0, side * side, f); }
    // The output pixels from .. to, with bias if the layer has one
    DeviceArray<half> conv(const std::string & name, const half * x, Window at, int from, int to, Act a) {
        const int cols = channels(name);
        DeviceArray<half> out((size_t) (to - from) * cols);
        conv(name, x, at, from, to, [&](int i, int m, int) { net.act(net.y.p, out + (size_t) (i - from) * cols, m, cols, net.vec_or_null(name + ".bias"), a); });
        return out;
    }
    DeviceArray<half> conv(const std::string & name, const half * x, int side, int k, Act a) { return conv(name, x, Window { side, 0, k }, 0, side * side, a); }

    template <class T> void resize(const T * x, int from, int dim, int first, int rows, int to, const half * add, const float * bias, half * out, int stride) {
        const size_t n = (size_t) rows * dim;
        resize_kernel<<<blocks(n), 256, 0, s>>>(x, from, dim, first, to, corners, add, bias, out, stride, n);
        net.profile.mark("resize", s);
    }
};

} // namespace
