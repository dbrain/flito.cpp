// The mesh decoder's two subdivide blocks: GroupNorm, SiLU, split into 8 children, two sparse 3x3x3 convolutions.
//
// A sparse convolution is a gather of the neighbours' features followed by one GEMM, in chunks. Two things keep it small:
//  - no neighbour table: see VoxelTree.
//  - conv1 reads the parents directly. The children it runs on are copies, so the 27 taps see only 8 different parents,
//    and the converter has already summed the weights of the taps that share one (27 -> 8 columns of work).
#include "voxel_index.cuh"
#include "blas.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

namespace {

constexpr int GROUPS = 32, STAT_ROWS = 1024;
constexpr size_t GATHER_BYTES = 32ull << 20;

inline __device__ float load(float v) { return v; }
inline __device__ float load(half v) { return __half2float(v); }
inline __device__ void store(float v, float & o) { o = v; }
inline __device__ void store(float v, half & o) { o = __float2half(v); }

// Sum and sum of squares of each group over STAT_ROWS rows; the host adds the parts up in double.
template <class T> __global__ void group_stats_kernel(const T * x, int n, int channels, float2 * out) {
    __shared__ float2 part[256];
    const int row0 = blockIdx.x * STAT_ROWS, rows = min(STAT_ROWS, n - row0), per = channels / GROUPS, group = blockIdx.y;
    float s = 0, q = 0;
    for (int e = threadIdx.x; e < rows * per; e += 256) {
        const float v = load(x[(size_t) (row0 + e / per) * channels + group * per + e % per]);
        s += v; q += v * v;
    }
    part[threadIdx.x] = make_float2(s, q);
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (threadIdx.x < w) { part[threadIdx.x].x += part[threadIdx.x + w].x; part[threadIdx.x].y += part[threadIdx.x + w].y; }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x * GROUPS + group] = part[0];
}

// y = silu(x * scale[c] + shift[c])
template <class T> __global__ void norm_silu_kernel(const T * x, T * y, int n, int channels, const float * scale, const float * shift) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t) n * channels) return;
    const int c = e % channels;
    const float v = load(x[e]) * scale[c] + shift[c];
    store(v / (1.0f + expf(-v)), y[e]);
}

template <class T> void group_norm_silu(const T * x, T * y, int n, int channels, const float * weight, const float * bias) {
    const int parts = (n + STAT_ROWS - 1) / STAT_ROWS;
    DeviceArray<float2> stats((size_t) parts * GROUPS);
    group_stats_kernel<<<dim3(parts, GROUPS), 256>>>(x, n, channels, stats);
    std::vector<float2> h(stats.n);
    stats.download(h.data());
    std::vector<float> w(channels), b(channels);
    CUDA_CHECK(cudaMemcpy(w.data(), weight, channels * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), bias,   channels * 4, cudaMemcpyDeviceToHost));
    const double count = (double) n * (channels / GROUPS);
    for (int g = 0; g < GROUPS; g++) {
        double s = 0, q = 0;
        for (int p = 0; p < parts; p++) { s += h[p * GROUPS + g].x; q += h[p * GROUPS + g].y; }
        const double mean = s / count, inv = 1.0 / std::sqrt(std::max(q / count - mean * mean, 0.0) + 1e-5);
        for (int c = g * channels / GROUPS; c < (g + 1) * channels / GROUPS; c++) {
            const double k = w[c] * inv;
            w[c] = (float) k;
            b[c] = (float) (b[c] - mean * k);
        }
    }
    DeviceArray<float> scale(channels), shift(channels);
    scale.upload(w.data()); shift.upload(b.data());
    norm_silu_kernel<<<(unsigned) (((size_t) n * channels + 255) / 256), 256>>>(x, y, n, channels, scale, shift);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // scale and shift go out of scope
}

// One block per voxel. octant < 0: the 27 neighbours at 'level'. octant 0..7: the 8 parents that child octant reads.
template <class T> __global__ void gather_kernel(VoxelTree tree, int level, int octant, const T * x, int channels, int first, T * out) {
    __shared__ int rows[27];
    const int taps = octant < 0 ? 27 : 8, t = threadIdx.x;
    const int3 p = tree.coord(level, first + blockIdx.x);
    if (t < taps) {
        rows[t] = octant < 0 ? tree.find(level, p.x + t / 9 - 1, p.y + t / 3 % 3 - 1, p.z + t % 3 - 1)
                             : tree.find(level, p.x + (t >> 2) - 1 + (octant >> 2), p.y + (t >> 1 & 1) - 1 + (octant >> 1 & 1),
                                                p.z + (t & 1) - 1 + (octant & 1));
    }
    __syncthreads();
    struct alignas(sizeof(T) * 4) Four { T v[4]; }; // channel counts are multiples of 4
    const int per = channels / 4;
    const Four * from = (const Four *) x;
    Four * to = (Four *) out + (size_t) blockIdx.x * taps * per;
    for (int e = t; e < taps * per; e += blockDim.x) {
        const int r = rows[e / per];
        to[e] = r < 0 ? Four {} : from[(size_t) r * per + e % per];
    }
}

template <class T> constexpr cudaDataType TYPE = sizeof(T) == 2 ? CUDA_R_16F : CUDA_R_32F;

template <class In, class Out>
void gemm(cublasHandle_t h, cublasOperation_t op, int out, int rows, int in, const In * w, int ldw, const In * x, Out * y, int stride) {
    const float one = 1, zero = 0;
    blas_check(cublasGemmEx(h, op, CUBLAS_OP_N, out, rows, in, &one, w, TYPE<In>, ldw, x, TYPE<In>, in, &zero, y, TYPE<Out>, stride,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// Sparse convolution of the n voxels of 'level'. out row i goes to out + i * stride.
template <class T>
void convolve(cublasHandle_t blas, VoxelTree tree, int level, int octant, const T * x, int n, int in, int channels,
              const T * weight, T * out, int stride, DeviceArray<T> & scratch) {
    const int k = (octant < 0 ? 27 : 8) * in, chunk = (int) std::min<size_t>(n, scratch.n / k);
    for (int i = 0; i < n; i += chunk) {
        const int m = std::min(chunk, n - i);
        gather_kernel<<<m, 256>>>(tree, level, octant, x, in, i, scratch.p);
        gemm(blas, CUBLAS_OP_N, channels, m, k, weight, channels, scratch.p, out + (size_t) i * stride, stride);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class T> __global__ void add_kernel(T * x, int n, int channels, const float * bias, const float * parent, const float * parent_bias) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t) n * channels) return;
    const int c = e % channels;
    float v = bias[c];
    if (parent) v += parent[(e / channels >> 3) * channels + c] + parent_bias[c];
    store(load(x[e]) + v, x[e]);
}
template <class T> void add(T * x, int n, int channels, const float * bias, const float * parent = nullptr, const float * parent_bias = nullptr) {
    add_kernel<<<(unsigned) (((size_t) n * channels + 255) / 256), 256>>>(x, n, channels, bias, parent, parent_bias);
}

template <class T> __global__ void copy_kernel(const float * x, T * y, size_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) store(x[e], y[e]);
}
template <class T> DeviceArray<T> converted(const float * x, size_t n) {
    DeviceArray<T> y(n);
    copy_kernel<<<(unsigned) ((n + 255) / 256), 256>>>(x, y.p, n);
    return y;
}

// The last convolution and the output layer in one go, a chunk of voxels at a time. The features in between stay in float
// (the SDF is a small difference of large terms) and are never stored for the whole model.
template <class T>
DeviceArray<T> project(cublasHandle_t blas, const GpuWeights & w, VoxelTree tree, const DeviceArray<T> & x, const float * skip, const T * conv,
                       const float * bias, const float * skip_bias, int n, DeviceArray<T> & scratch) {
    constexpr int WIDTH = 64;
    const float * out = weight(w, "proj_out.weight", { WIDTH, 101 }), * out_bias = w.f32("proj_out.bias"); // only the first FC_CHANNELS rows are used
    const int chunk = (int) std::min<size_t>(n, scratch.n / (27 * WIDTH) / 8 * 8); // whole parents
    DeviceArray<T> feats((size_t) n * FC_CHANNELS);
    DeviceArray<float> y((size_t) chunk * WIDTH), z((size_t) chunk * FC_CHANNELS);
    for (int i = 0; i < n; i += chunk) {
        const int m = std::min(chunk, n - i);
        gather_kernel<<<m, 256>>>(tree, 2, -1, x.p, WIDTH, i, scratch.p);
        gemm(blas, CUBLAS_OP_N, WIDTH, m, 27 * WIDTH, conv, WIDTH, scratch.p, y.p, WIDTH);
        add(y.p, m, WIDTH, bias, skip + (size_t) i / 8 * WIDTH, skip_bias);
        gemm(blas, CUBLAS_OP_T, FC_CHANNELS, m, WIDTH, out, WIDTH, y.p, z.p, FC_CHANNELS);
        add(z.p, m, FC_CHANNELS, out_bias);
        copy_kernel<<<(unsigned) (((size_t) m * FC_CHANNELS + 255) / 256), 256>>>(z, feats + (size_t) i * FC_CHANNELS, (size_t) m * FC_CHANNELS);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return feats;
}

// T: how features and convolution inputs are stored; the convolution weights must have the same type.
template <class T> DeviceArray<T> upsample(const GpuWeights & w, DeviceArray<float> queries, const std::vector<Voxel> & voxels) {
    Blas blas;
    VoxelTreeOwner owner(voxels);
    const VoxelTree tree = owner.view();
    DeviceArray<T> scratch(GATHER_BYTES / sizeof(T)), x = converted<T>(queries, queries.n);
    CUDA_CHECK(cudaDeviceSynchronize());
    queries.reset();
    auto conv = [&](const std::string & name, std::initializer_list<int64_t> ne) {
        const GpuWeights::Tensor t = w.get(name, ne);
        if (t.type != (sizeof(T) == 2 ? GGML_TYPE_F16 : GGML_TYPE_F32)) throw std::runtime_error("the mesh decoder's convolutions must share one type");
        return (const T *) t.p;
    };
    const int widths[3] = { 512, 128, 64 };
    int n = (int) voxels.size();
    for (int b = 0; b < 2; b++) {
        const std::string p = "upsample." + std::to_string(b) + ".";
        const int in = widths[b], out = widths[b + 1];
        DeviceArray<float> skip((size_t) n * out);
        const DeviceArray<T> skip_weight = converted<T>(weight(w, p + "skip.weight", { in, out }), (size_t) in * out);
        gemm(blas.h, CUBLAS_OP_T, out, n, in, skip_weight.p, in, x.p, skip.p, out);
        group_norm_silu(x.p, x.p, n, in, weight(w, p + "norm1.weight", { in }), weight(w, p + "norm1.bias", { in }));

        DeviceArray<T> h((size_t) n * 8 * out);
        const T * w1 = conv(p + "conv1.weight", { out, 8 * in, 8 });
        for (int o = 0; o < 8; o++)
            convolve(blas.h, tree, b, o, x.p, n, in, out, w1 + (size_t) o * 8 * in * out, h + o * out, 8 * out, scratch);
        CUDA_CHECK(cudaDeviceSynchronize());
        x.reset();
        n *= 8;
        add(h.p, n, out, weight(w, p + "conv1.bias", { out }));
        group_norm_silu(h.p, h.p, n, out, weight(w, p + "norm2.weight", { out }), weight(w, p + "norm2.bias", { out }));

        if (b == 1) return project(blas.h, w, tree, h, skip, conv(p + "conv2.weight", { out, 27 * out }), weight(w, p + "conv2.bias", { out }),
                                   weight(w, p + "skip.bias", { out }), n, scratch);
        DeviceArray<T> y((size_t) n * out);
        convolve(blas.h, tree, b + 1, -1, h.p, n, out, out, conv(p + "conv2.weight", { out, 27 * out }), y.p, out, scratch);
        add(y.p, n, out, weight(w, p + "conv2.bias", { out }), skip, weight(w, p + "skip.bias", { out }));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        x = std::move(y);
    }
    return {};
}

} // namespace

Features mesh_upsample(const GpuWeights & w, DeviceArray<float> queries, const std::vector<Voxel> & voxels) {
    CUDA_CHECK(cudaStreamSynchronize(w.stream())); // the upload: this works on the default stream
    Features f;
    if (w.get("upsample.0.conv1.weight").type == GGML_TYPE_F16) {
        DeviceArray<half> h = upsample<half>(w, std::move(queries), voxels);
        static_assert(sizeof(half) == 2);
        std::swap((void *&) f.f16.p, (void *&) h.p); std::swap(f.f16.n, h.n);
    } else f.f32 = upsample<float>(w, std::move(queries), voxels);
    return f;
}
