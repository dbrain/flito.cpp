// Bakes the low-poly model's textures.
//  - Colour comes from the splats around each texel, weighted by how much each covers it.
//  - Where the photo sees the surface head-on and unoccluded, the photo replaces it. The camera is fitted by silhouette first:
//    the generator does not promise one.
//  - The splats' colours are a bit off the photo's. The difference is learnt where both exist and applied to the rest, so
//    that the seam does not show.
//  - The normal map holds the full mesh's normals relative to the low-poly's.
// The photo looks along -x: image right = +y, image up = +z.
#include "model.hpp"
#include "jpeg.hpp"
#include <cuda_fp16.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <cmath>
#include <random>

namespace {

struct Half4 { half x, y, z, w; };
inline __device__ Half4 pack(float x, float y, float z, float w) { return { __float2half(x), __float2half(y), __float2half(z), __float2half(w) }; }
inline __device__ float4 unpack(Half4 h) { return make_float4(__half2float(h.x), __half2float(h.y), __half2float(h.z), __half2float(h.w)); }

unsigned blocks(size_t n, int per = 256) { return (unsigned) ((n + per - 1) / per); }
template <class T> thrust::device_ptr<T> dev(T * p) { return thrust::device_pointer_cast(p); }

inline __host__ __device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline __host__ __device__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline __host__ __device__ float3 operator*(float3 a, float k) { return make_float3(a.x * k, a.y * k, a.z * k); }
inline __host__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline __host__ __device__ float3 cross(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline __host__ __device__ float3 unit(float3 a) { const float n = dot(a, a); return n > 1e-24f ? a * (1.0f / sqrtf(n)) : make_float3(0, 0, 0); }
inline __host__ __device__ float clamp(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
inline __host__ __device__ float smooth(float v, float a, float b) { const float t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
template <class T> DeviceArray<T> to_gpu(const void * p, size_t n) { DeviceArray<T> d(n); d.upload((const T *) p); return d; }

// ---- points in a hash-free grid over the [-1, 1] box, sorted by cell

struct Points {
    static constexpr int G = 128;
    const float3 * p;     // sorted by cell
    const int    * id;    // original index
    const int    * start; // [G^3 + 1]
    __device__ static int cell(float v) { return min(max((int) floorf((v + 1) * (G / 2)), 0), G - 1); }
    // f(sorted index, distance squared) for every point in the 27 cells around q
    template <class F> __device__ void around(float3 q, F f) const {
        const int x = cell(q.x), y = cell(q.y), z = cell(q.z);
        for (int a = max(x - 1, 0); a <= min(x + 1, G - 1); a++) for (int b = max(y - 1, 0); b <= min(y + 1, G - 1); b++) {
            const int row = (a * G + b) * G;
            for (int i = start[row + max(z - 1, 0)]; i < start[row + min(z + 1, G - 1) + 1]; i++) { const float3 d = p[i] - q; f(i, dot(d, d)); }
        }
    }
};
__global__ void cell_kernel(const float * p, int stride, int n, int * cell) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p += (size_t) i * stride;
    cell[i] = (Points::cell(p[0]) * Points::G + Points::cell(p[1])) * Points::G + Points::cell(p[2]);
}
__global__ void reorder_kernel(const float * p, int stride, const int * id, const int * cell, int n, float3 * out, int * start) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float * s = p + (size_t) id[i] * stride; out[i] = make_float3(s[0], s[1], s[2]); }
    if (i > n) return;
    const int from = i ? cell[i - 1] + 1 : 0, to = i < n ? cell[i] : Points::G * Points::G * Points::G;
    for (int c = from; c <= to; c++) start[c] = i; // cells that begin here; the empty ones before it too
}
struct PointsOwner {
    DeviceArray<float3> p;
    DeviceArray<int> id, start { (size_t) Points::G * Points::G * Points::G + 1 };
    PointsOwner(const float * points, int stride, int n) : p(n), id(n) {
        DeviceArray<int> cell(n);
        cell_kernel<<<blocks(n), 256>>>(points, stride, n, cell);
        thrust::sequence(thrust::device, dev(id.p), dev(id.p) + n);
        thrust::sort_by_key(thrust::device, dev(cell.p), dev(cell.p) + n, dev(id.p));
        reorder_kernel<<<blocks((size_t) n + 1), 256>>>(points, stride, id, cell, n, p, start);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    Points view() const { return { p, id, start }; }
};

// ---- colour of places without splats: the caps that closed the model, and what they uncover

// Sums of the splats' (rgb, 1) * opacity on grids of 32^3, 16^3, ... 1.
struct Haze {
    static constexpr int TOP = 32, LEVELS = 6;
    const float4 * level[LEVELS];
    __device__ float3 at(float3 p) const { // the finest level that knows something here, fading into the next
        float3 sum = make_float3(0, 0, 0);
        float left = 1;
        for (int l = 0; l < LEVELS && left > 0.01f; l++) {
            const int g = TOP >> l;
            const float x = (p.x + 1) * g / 2 - 0.5f, y = (p.y + 1) * g / 2 - 0.5f, z = (p.z + 1) * g / 2 - 0.5f;
            const int a = (int) floorf(x), b = (int) floorf(y), c = (int) floorf(z);
            float4 s = make_float4(0, 0, 0, 0);
            for (int k = 0; k < 8; k++) {
                const int i = a + (k >> 2), j = b + (k >> 1 & 1), m = c + (k & 1);
                if ((unsigned) i >= (unsigned) g || (unsigned) j >= (unsigned) g || (unsigned) m >= (unsigned) g) continue;
                const float w = (k >> 2 ? x - a : 1 - (x - a)) * (k >> 1 & 1 ? y - b : 1 - (y - b)) * (k & 1 ? z - c : 1 - (z - c));
                const float4 v = level[l][(i * g + j) * g + m];
                s.x += v.x * w; s.y += v.y * w; s.z += v.z * w; s.w += v.w * w;
            }
            if (s.w < 1e-3f) continue;
            const float w = left * (l == LEVELS - 1 ? 1.0f : fminf(s.w / 8, 1.0f));
            sum = sum + make_float3(s.x, s.y, s.z) * (w / s.w);
            left -= w;
        }
        return sum * (1 / fmaxf(1 - left, 1e-3f));
    }
};
__global__ void haze_kernel(const float * shape, const float * color, int n, float * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float * p = shape + (size_t) i * 10, * c = color + (size_t) i * 4;
    auto cell = [](float v) { return min(max((int) floorf((v + 1) * (Haze::TOP / 2)), 0), Haze::TOP - 1); };
    out += (size_t) ((cell(p[0]) * Haze::TOP + cell(p[1])) * Haze::TOP + cell(p[2])) * 4;
    for (int k = 0; k < 3; k++) atomicAdd(out + k, c[k] * c[3]);
    atomicAdd(out + 3, c[3]);
}
__global__ void halve_kernel(const float4 * in, int g, float4 * out) { // g: side of out
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= g * g * g) return;
    const int x = e / (g * g) * 2, y = e / g % g * 2, z = e % g * 2;
    float4 s = make_float4(0, 0, 0, 0);
    for (int k = 0; k < 8; k++) { const float4 v = in[((x + (k >> 2)) * 2 * g + y + (k >> 1 & 1)) * 2 * g + z + (k & 1)]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
    out[e] = s;
}
struct HazeOwner {
    DeviceArray<float4> data { 32768 + 4096 + 512 + 64 + 8 + 1 };
    Haze h {};
    explicit HazeOwner(const SplatColors & s) {
        CUDA_CHECK(cudaMemset(data, 0, data.n * sizeof(float4)));
        size_t at = 0;
        for (int l = 0; l < Haze::LEVELS; l++) { const size_t g = Haze::TOP >> l; h.level[l] = data + at; at += g * g * g; }
        haze_kernel<<<blocks(s.n), 256>>>(s.shape, s.color, (int) s.n, (float *) h.level[0]);
        for (int l = 1; l < Haze::LEVELS; l++) { const int g = Haze::TOP >> l; halve_kernel<<<blocks((size_t) g * g * g), 256>>>(h.level[l - 1], g, (float4 *) h.level[l]); }
    }
};

// ---- triangles

inline __device__ float area2(float2 a, float2 b, float2 c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

// Pixel centres covered by each triangle; the nearest wins, then the lowest face number. One block per triangle.
__global__ void raster_kernel(const float2 * p, const float * z, const int3 * faces, int S, unsigned long long * out) {
    const int3 f = faces[blockIdx.x];
    const float2 a = p[f.x], b = p[f.y], c = p[f.z];
    const float area = area2(a, b, c);
    if (!(fabsf(area) > 1e-9f)) return;
    const int x0 = max((int) ceilf(fminf(a.x, fminf(b.x, c.x)) - 0.5f), 0), x1 = min((int) floorf(fmaxf(a.x, fmaxf(b.x, c.x)) - 0.5f), S - 1);
    const int y0 = max((int) ceilf(fminf(a.y, fminf(b.y, c.y)) - 0.5f), 0), y1 = min((int) floorf(fmaxf(a.y, fmaxf(b.y, c.y)) - 0.5f), S - 1);
    if (x1 < x0 || y1 < y0) return;
    const int w = x1 - x0 + 1, n = w * (y1 - y0 + 1);
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        const int x = x0 + e % w, y = y0 + e / w;
        const float2 q = make_float2(x + 0.5f, y + 0.5f);
        const float u = area2(q, b, c) / area, v = area2(a, q, c) / area, t = 1 - u - v;
        if (u < -1e-4f || v < -1e-4f || t < -1e-4f) continue;
        const float depth = z ? u * z[f.x] + v * z[f.y] + t * z[f.z] : 0.0f;
        atomicMin(out + (size_t) y * S + x, (unsigned long long) __float_as_uint(fmaxf(depth, 0.0f)) << 32 | blockIdx.x);
    }
}
constexpr unsigned long long EMPTY = ~0ull;
void raster(const float2 * p, const float * z, const DeviceArray<int3> & faces, int S, DeviceArray<unsigned long long> & out) {
    CUDA_CHECK(cudaMemset(out, 0xff, (size_t) S * S * 8));
    raster_kernel<<<(unsigned) faces.n, 128>>>(p, z, faces, S, out);
}

// ---- camera

constexpr float FOV = 2.5f; // the crop shows FOV units at a plane half a unit in front of the centre
struct Camera {
    float distance, scale, dx, dy; // the photo is scaled and shifted by these (shift as a share of the crop) to match the model
    __host__ __device__ float2 project(float3 p, float S) const {
        const float k = (distance - 0.5f) / FOV * S / (distance - p.x);
        return make_float2(p.y * k + S / 2, -p.z * k + S / 2);
    }
    __host__ __device__ float2 photo(float2 q, float S) const { return make_float2((q.x - S / 2) * scale + S / 2 + dx * S, (q.y - S / 2) * scale + S / 2 + dy * S); }
};
__global__ void project_kernel(const float3 * v, int n, Camera c, int S, float2 * p, float * z) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] = c.project(v[i], (float) S);
    z[i] = c.distance - v[i].x;
}

constexpr int Q = 384;      // silhouettes are compared at this size
constexpr float NEAR_FAR[] = { 1.8f, 2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 4.0f, 4.5f, 6.0f, 10.0f };
constexpr int DISTANCES = sizeof NEAR_FAR / 4;

__global__ void covered_kernel(const unsigned long long * r, uint8_t * mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Q * Q) mask[i] = r[i] != EMPTY;
}
__global__ void small_alpha_kernel(const uchar4 * photo, int S, float * out) { // area average
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q * Q) return;
    const int x = i % Q, y = i / Q, k = max(1, S / Q + 1);
    float s = 0;
    for (int a = 0; a < k; a++) for (int b = 0; b < k; b++)
        s += photo[(size_t) min((int) ((y + (a + 0.5f) / k) * S / Q), S - 1) * S + min((int) ((x + (b + 0.5f) / k) * S / Q), S - 1)].w;
    out[i] = s / (k * k * 255.0f);
}
struct Guess { int which; float scale, dx, dy; };
__global__ void overlap_kernel(const uint8_t * masks, const float * alpha, const Guess * guesses, int2 * out) { // one block per guess
    __shared__ int both[256], any[256];
    const int t = threadIdx.x;
    const Guess g = guesses[blockIdx.x];
    const uint8_t * m = masks + (size_t) g.which * Q * Q;
    int n = 0, u = 0;
    for (int i = t; i < Q * Q; i += 256) {
        const float x = (i % Q + 0.5f - Q / 2) * g.scale + Q / 2 + g.dx - 0.5f, y = (i / Q + 0.5f - Q / 2) * g.scale + Q / 2 + g.dy - 0.5f;
        const int a = (int) floorf(x), b = (int) floorf(y);
        const float fx = x - a, fy = y - b;
        auto at = [&](int c, int r) { return (unsigned) c < Q && (unsigned) r < Q ? alpha[r * Q + c] : 0.0f; };
        const bool p = (at(a, b) * (1 - fx) + at(a + 1, b) * fx) * (1 - fy) + (at(a, b + 1) * (1 - fx) + at(a + 1, b + 1) * fx) * fy > 0.5f;
        n += p && m[i]; u += p || m[i];
    }
    both[t] = n; any[t] = u;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (t < k) { both[t] += both[t + k]; any[t] += any[t + k]; } __syncthreads(); }
    if (!t) out[blockIdx.x] = make_int2(both[0], any[0]);
}

Camera fit_camera(const DeviceArray<float3> & v, const DeviceArray<int3> & faces, const DeviceArray<uchar4> & photo, int S, float * overlap) {
    DeviceArray<uint8_t> masks((size_t) DISTANCES * Q * Q);
    DeviceArray<float> alpha((size_t) Q * Q), z(v.n);
    DeviceArray<float2> p(v.n);
    DeviceArray<unsigned long long> r((size_t) Q * Q);
    small_alpha_kernel<<<blocks(Q * Q), 256>>>(photo, S, alpha);
    for (int d = 0; d < DISTANCES; d++) {
        project_kernel<<<blocks(v.n), 256>>>(v, (int) v.n, Camera { NEAR_FAR[d], 1, 0, 0 }, Q, p, z);
        raster(p, z, faces, Q, r);
        covered_kernel<<<blocks(Q * Q), 256>>>(r, masks + (size_t) d * Q * Q);
    }
    constexpr int MOST = 1024;
    DeviceArray<Guess> guess(MOST);
    DeviceArray<int2> count(MOST);
    struct Best { float iou = -1; Guess g {}; } best[DISTANCES];
    std::vector<Guess> todo;
    std::vector<int2> got(MOST);
    auto run = [&] { // scores 'todo'; true for each distance that improved
        std::array<bool, DISTANCES> better {};
        for (size_t i = 0; i < todo.size(); i += MOST) {
            const size_t n = std::min<size_t>(MOST, todo.size() - i);
            CUDA_CHECK(cudaMemcpy(guess, &todo[i], n * sizeof(Guess), cudaMemcpyHostToDevice));
            overlap_kernel<<<(unsigned) n, 256>>>(masks, alpha, guess, count);
            CUDA_CHECK(cudaMemcpy(got.data(), count, n * sizeof(int2), cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < n; k++) {
                const float iou = (float) got[k].x / std::max(1, got[k].y);
                Best & b = best[todo[i + k].which];
                if (iou > b.iou) { b = { iou, todo[i + k] }; better[todo[i + k].which] = true; }
            }
        }
        todo.clear();
        return better;
    };
    for (int d = 0; d < DISTANCES; d++) for (int i = 0; i < 45; i++) todo.push_back({ d, 0.7f + 0.02f * i, 0, 0 });
    run();
    for (auto [ds, dm] : { std::pair { 0.02f, 2.0f }, { 0.01f, 1.0f }, { 0.004f, 0.5f }, { 0.002f, 0.25f } }) {
        std::array<bool, DISTANCES> go;
        go.fill(true);
        for (int round = 0; round < 12; round++) {
            for (int d = 0; d < DISTANCES; d++) if (go[d])
                for (int i = 0; i < 27; i++) if (i != 13)
                    todo.push_back({ d, best[d].g.scale + ds * (i / 9 - 1), best[d].g.dx + dm * (i / 3 % 3 - 1), best[d].g.dy + dm * (i % 3 - 1) });
            if (todo.empty()) break;
            go = run();
        }
    }
    const Best * b = std::max_element(best, best + DISTANCES, [](const Best & x, const Best & y) { return x.iou < y.iou; });
    *overlap = b->iou;
    return { NEAR_FAR[b->g.which], b->g.scale, b->g.dx / Q, b->g.dy / Q };
}

// ---- images

template <int CH> __global__ void blur_kernel(const float * x, float * y, int S, int axis, float sigma) { // [S][S][CH], zero outside
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    const int r = (int) (3 * sigma), c = i % S, l = i / S;
    float s[CH] = {}, total = 0;
    for (int k = -r; k <= r; k++) {
        const float w = expf(-0.5f * k * k / (sigma * sigma));
        total += w;
        const int a = axis ? c : c + k, b = axis ? l + k : l;
        if ((unsigned) a >= (unsigned) S || (unsigned) b >= (unsigned) S) continue;
        for (int j = 0; j < CH; j++) s[j] += w * x[((size_t) b * S + a) * CH + j];
    }
    for (int j = 0; j < CH; j++) y[(size_t) i * CH + j] = s[j] / total;
}
// Smallest value within r along one axis. 'edge' counts for everything outside.
__global__ void erode_kernel(const float * x, float * y, int S, int axis, int r, float edge) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    const int c = i % S, l = i / S;
    float m = 1e9f;
    for (int k = -r; k <= r; k++) {
        const int a = axis ? c : c + k, b = axis ? l + k : l;
        m = fminf(m, (unsigned) a < (unsigned) S && (unsigned) b < (unsigned) S ? x[(size_t) b * S + a] : edge);
    }
    y[i] = m;
}
__global__ void opaque_kernel(const uchar4 * photo, int S, float * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S * S) out[i] = photo[i].w > 247 ? 1.0f : 0.0f;
}
__global__ void depth_kernel(const unsigned long long * r, int S, float * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S * S) out[i] = r[i] == EMPTY ? 9.0f : __uint_as_float((unsigned) (r[i] >> 32));
}

// ---- texels

struct Splat { Half4 color, turn; float3 narrow; }; // colour and opacity, rotation into its axes, 1 / size
__global__ void splat_kernel(const float * shape, const float * color, const int * id, int n, Splat * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float * h = shape + (size_t) id[i] * 10, * c = color + (size_t) id[i] * 4;
    out[i] = { pack(c[0], c[1], c[2], c[3]), pack(-h[7], -h[8], -h[9], h[6]),
               make_float3(1 / fmaxf(h[3], 0.002f), 1 / fmaxf(h[4], 0.002f), 1 / fmaxf(h[5], 0.002f)) };
}
__global__ void order_kernel(const float3 * in, const int * id, int n, float3 * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[id[i]];
}

struct Scene {
    int A;                        // atlas side
    const int    * face;          // [A * A] low-poly face of each texel, -1 outside
    const int3   * faces;
    const float3 * position, * normal;
    const float4 * tangent;
    const float2 * uv;
    Points full;                  // vertices of the full mesh
    const float3 * full_normal;   // in the order of 'full', like the next in the order of 'splats'
    Points splats;
    const Splat  * splat;
    Haze haze;
    // photo
    const uchar4 * photo;         // null: none
    const float  * solid;         // how safely inside the object a photo pixel is
    const float  * depth;         // [Z * Z] nearest surface around each pixel
    int S, Z;
    Camera camera;
};
struct Surface { float3 p, n, t; float sign; };
__device__ bool surface(const Scene & s, int texel, Surface & o) {
    const int f = s.face[texel];
    if (f < 0) return false;
    const int3 i = s.faces[f];
    const float A = (float) s.A;
    const float2 a = s.uv[i.x], b = s.uv[i.y], c = s.uv[i.z], q = make_float2((texel % s.A + 0.5f) / A, (texel / s.A + 0.5f) / A);
    const float area = area2(a, b, c), u = area2(q, b, c) / area, v = area2(a, q, c) / area, w = 1 - u - v;
    auto mix = [&](const float3 * x) { return x[i.x] * u + x[i.y] * v + x[i.z] * w; };
    o.p = mix(s.position);
    o.n = mix(s.normal);
    const float4 x = s.tangent[i.x], y = s.tangent[i.y], z = s.tangent[i.z];
    o.t = make_float3(x.x * u + y.x * v + z.x * w, x.y * u + y.y * v + z.y * w, x.z * u + y.z * v + z.z * w);
    o.sign = x.w;
    return true;
}
__device__ float3 splat_color(const Scene & s, float3 p) {
    float3 sum = make_float3(0, 0, 0), nearest = sum;
    float total = 0, best = 1e9f;
    s.splats.around(p, [&](int i, float d2) {
        if (d2 > 0.035f * 0.035f && d2 >= best) return;
        const Splat & g = s.splat[i];
        const float4 c = unpack(g.color);
        if (d2 < best && c.w > 0.3f) { best = d2; nearest = make_float3(c.x, c.y, c.z); }
        if (d2 > 0.035f * 0.035f) return;
        const float4 t = unpack(g.turn);
        const float3 d = p - s.splats.p[i], v = make_float3(t.x, t.y, t.z);
        const float3 r = d + cross(v, cross(v, d) + d * t.w) * 2.0f; // into the splat's axes
        const float x = r.x * g.narrow.x, y = r.y * g.narrow.y, z = r.z * g.narrow.z;
        const float w = c.w * expf(-0.5f * (x * x + y * y + z * z));
        sum = sum + make_float3(c.x, c.y, c.z) * w;
        total += w;
    });
    if (total > 1e-4f) nearest = sum * (1 / total);
    // Beyond a splat's usual reach the nearest one says little: fade to the neighbourhood's average.
    const float far = smooth(sqrtf(best), 0.006f, 0.014f);
    return far > 0 ? nearest * (1 - far) + s.haze.at(p) * far : nearest;
}
__device__ float bilinear(const float * x, int S, float2 q) {
    const float u = clamp(q.x - 0.5f, 0, S - 1.001f), v = clamp(q.y - 0.5f, 0, S - 1.001f);
    const int a = (int) u, b = (int) v;
    const float * r = x + (size_t) b * S + a;
    return (r[0] * (1 - (u - a)) + r[1] * (u - a)) * (1 - (v - b)) + (r[S] * (1 - (u - a)) + r[S + 1] * (u - a)) * (v - b);
}
__device__ float4 photo_at(const Scene & s, float2 q) { // straight colour, alpha
    const float u = clamp(q.x - 0.5f, 0, s.S - 1.001f), v = clamp(q.y - 0.5f, 0, s.S - 1.001f);
    const int a = (int) u, b = (int) v;
    float4 o = make_float4(0, 0, 0, 0);
    for (int k = 0; k < 4; k++) {
        const uchar4 c = s.photo[(size_t) (b + (k >> 1)) * s.S + a + (k & 1)];
        const float w = (k & 1 ? u - a : 1 - (u - a)) * (k >> 1 ? v - b : 1 - (v - b)) / 255.0f;
        o.x += c.x * w; o.y += c.y * w; o.z += c.z * w; o.w += c.w * w;
    }
    const float k = 1 / fmaxf(o.w, 1e-3f);
    return make_float4(fminf(o.x * k, 1), fminf(o.y * k, 1), fminf(o.z * k, 1), o.w);
}
// color: splat colour and the photo's weight. photo: its colour. normal: the texel of the normal map.
__global__ void texel_kernel(Scene s, Half4 * color, uchar4 * photo, uchar4 * normal) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= s.A * s.A) return;
    Surface o;
    if (!surface(s, e, o)) return;
    const float3 n = unit(o.n);
    // the full mesh next to this texel
    float3 fn = make_float3(0, 0, 0);
    float height = 0, total = 0, best = 1e9f;
    s.full.around(o.p, [&](int i, float d2) {
        const float3 m = s.full_normal[i];
        if (dot(m, n) < 0.1f) return;
        best = fminf(best, d2);
        const float w = expf(-d2 / (0.006f * 0.006f)) + 1e-9f;
        fn = fn + m * w;
        height += dot(s.full.p[i] - o.p, n) * w;
        total += w;
    });
    const bool found = total > 0 && best < 0.03f * 0.03f;
    const float3 p = found ? o.p + n * (height / total) : o.p;
    if (normal) {
        float3 l = make_float3(0, 0, 1);
        if (found) { // solve [t b n] l = fn, with t, b, n as a viewer interpolates them
            const float3 b = cross(o.n, o.t) * o.sign, bn = cross(b, o.n), nt = cross(o.n, o.t), tb = cross(o.t, b), g = unit(fn);
            const float det = dot(o.t, bn);
            if (fabsf(det) > 1e-6f) l = unit(make_float3(dot(g, bn) / det, dot(g, nt) / det, dot(g, tb) / det));
            if (!(l.z > 0)) l = make_float3(0, 0, 1);
        }
        auto byte = [](float v) { return (unsigned char) (clamp(v * 0.5f + 0.5f, 0, 1) * 255 + 0.5f); };
        normal[e] = make_uchar4(byte(l.x), byte(l.y), byte(l.z), 255);
    }
    const float3 c = splat_color(s, p);
    float w = 0;
    if (photo) {
        const float2 at = s.camera.project(o.p, (float) s.Z), in = s.camera.photo(s.camera.project(o.p, (float) s.S), (float) s.S);
        const float z = s.camera.distance - o.p.x, facing = dot(n, unit(make_float3(s.camera.distance, 0, 0) - o.p));
        const int a = (int) floorf(at.x), b = (int) floorf(at.y);
        if (facing > 0.2f && a >= 0 && b >= 0 && a < s.Z && b < s.Z && in.x > 0 && in.y > 0 && in.x < s.S && in.y < s.S) {
            const float hidden = smooth(z - s.depth[(size_t) b * s.Z + a], 0.02f, 0.045f);
            w = smooth(facing, 0.2f, 0.5f) * (1 - hidden) * smooth(bilinear(s.solid, s.S, in), 0.5f, 0.95f);
            const float4 q = photo_at(s, in);
            photo[e] = make_uchar4((unsigned char) (q.x * 255 + 0.5f), (unsigned char) (q.y * 255 + 0.5f), (unsigned char) (q.z * 255 + 0.5f), 255);
        }
    }
    color[e] = pack(c.x, c.y, c.z, w);
}

// ---- colour matching

constexpr int R = 512, SAMPLES = 2000; // the photo's plane is averaged on an R x R grid to learn from
constexpr int CELL = 10;               // splat rgb, photo rgb, position, count
__global__ void collect_kernel(Scene s, const Half4 * color, const uchar4 * photo, float * cells) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= s.A * s.A || s.face[e] < 0) return;
    const float4 c = unpack(color[e]);
    if (c.w <= 0.8f) return;
    Surface o;
    surface(s, e, o);
    const float2 q = s.camera.project(o.p, (float) R);
    float * x = cells + ((size_t) min(max((int) q.y, 0), R - 1) * R + min(max((int) q.x, 0), R - 1)) * CELL;
    const float v[CELL] = { c.x, c.y, c.z, photo[e].x / 255.0f, photo[e].y / 255.0f, photo[e].z / 255.0f, o.p.x, o.p.y, o.p.z, 1 };
    for (int k = 0; k < CELL; k++) atomicAdd(x + k, v[k]);
}
__global__ void mean_kernel(float * cells) { // sums -> means, count -> 0 or 1
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * R) return;
    float * x = cells + (size_t) i * CELL;
    if (x[CELL - 1] > 0) { const float k = 1 / x[CELL - 1]; for (int j = 0; j < CELL; j++) x[j] *= k; }
}
struct Sample { float3 color, change, place; };
__global__ void known_kernel(const float * cells, uint8_t * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R * R) out[i] = cells[(size_t) i * CELL + CELL - 1] > 0;
}
__global__ void sample_kernel(const float * cells, const float * blurred, const int * which, int n, Sample * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float * c = cells + (size_t) which[i] * CELL, * b = blurred + (size_t) which[i] * CELL;
    const float k = 1 / fmaxf(b[CELL - 1], 1e-4f);
    const float3 from = make_float3(b[0] * k, b[1] * k, b[2] * k), to = make_float3(b[3] * k, b[4] * k, b[5] * k);
    out[i] = { from, to - from, make_float3(c[6], c[7], c[8]) };
}
struct Match { float m[4][3]; }; // the change as an affine function of the colour, for colours far from every sample
constexpr float PLACE = 0.12f, NEAR = 0.045f, KNOWN = 0.12f;
__host__ __device__ float3 match( // how much to add to colour c at place p
    float3 c, float3 p, const Sample * samples, int n, const Match & m) {
    float3 sum = make_float3(0, 0, 0);
    float total = 1e-12f, nearest = 1e9f;
    for (int i = 0; i < n; i++) {
        const float3 a = c - samples[i].color, b = p - samples[i].place;
        const float d = dot(a, a) + PLACE * PLACE * dot(b, b);
        nearest = fminf(nearest, d);
        if (d > 16 * NEAR * NEAR) continue;
        const float w = expf(-0.5f * d / (NEAR * NEAR));
        sum = sum + samples[i].change * w;
        total += w;
    }
    const float known = expf(-0.5f * nearest / (KNOWN * KNOWN));
    const float3 far = make_float3(c.x * m.m[0][0] + c.y * m.m[1][0] + c.z * m.m[2][0] + m.m[3][0], c.x * m.m[0][1] + c.y * m.m[1][1] + c.z * m.m[2][1] + m.m[3][1],
                                   c.x * m.m[0][2] + c.y * m.m[1][2] + c.z * m.m[2][2] + m.m[3][2]);
    return (total > 1e-9f ? sum * (known / total) : make_float3(0, 0, 0)) + far * (1 - known);
}
// Ridge regression of change on (colour, 1)
Match affine(const std::vector<Sample> & s) {
    double a[4][7] = {};
    for (const Sample & x : s) {
        const double h[4] = { x.color.x, x.color.y, x.color.z, 1 }, y[3] = { x.change.x, x.change.y, x.change.z };
        for (int i = 0; i < 4; i++) { for (int j = 0; j < 4; j++) a[i][j] += h[i] * h[j]; for (int j = 0; j < 3; j++) a[i][4 + j] += h[i] * y[j]; }
    }
    for (int i = 0; i < 4; i++) a[i][i] += 0.02 * s.size() + 1e-9;
    for (int i = 0; i < 4; i++) { // positive definite, so no pivoting
        const double d = 1 / a[i][i];
        for (double & v : a[i]) v *= d;
        for (int j = 0; j < 4; j++) if (j != i) { const double k = a[j][i]; for (int l = 0; l < 7; l++) a[j][l] -= k * a[i][l]; }
    }
    Match m;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 3; j++) m.m[i][j] = (float) a[i][4 + j];
    return m;
}
// The change varies slowly, so it is worked out once for every 2 x 2 texels, for their mean colour and place.
__global__ void change_kernel(Scene s, const Half4 * color, const Sample * samples, int n, Match m, float3 * change) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, H = s.A / 2;
    if (e >= H * H) return;
    float3 c = make_float3(0, 0, 0), p = c;
    int k = 0;
    for (int i = 0; i < 4; i++) {
        const int t = (e / H * 2 + (i >> 1)) * s.A + e % H * 2 + (i & 1);
        Surface o;
        if (s.face[t] < 0) continue;
        const float4 v = unpack(color[t]);
        if (v.w >= 0.999f || !surface(s, t, o)) continue;
        c = c + make_float3(v.x, v.y, v.z); p = p + o.p; k++;
    }
    change[e] = k ? match(c * (1.0f / k), p * (1.0f / k), samples, n, m) : make_float3(0, 0, 0);
}
__global__ void compose_kernel(Scene s, const Half4 * color, const uchar4 * photo, const float3 * change, uchar4 * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= s.A * s.A || s.face[e] < 0) return;
    const float4 c = unpack(color[e]);
    float3 r = make_float3(c.x, c.y, c.z);
    if (change && c.w < 0.999f) {
        r = r + change[(size_t) (e / s.A / 2) * (s.A / 2) + e % s.A / 2];
        r = make_float3(clamp(r.x, 0, 1), clamp(r.y, 0, 1), clamp(r.z, 0, 1));
    }
    if (c.w > 0) r = r * (1 - c.w) + make_float3(photo[e].x, photo[e].y, photo[e].z) * (c.w / 255.0f);
    out[e] = make_uchar4((unsigned char) (clamp(r.x, 0, 1) * 255 + 0.5f), (unsigned char) (clamp(r.y, 0, 1) * 255 + 0.5f), (unsigned char) (clamp(r.z, 0, 1) * 255 + 0.5f), 255);
}

// ---- padding: every empty texel takes the value of about the nearest filled one (jump flooding)
__global__ void seed_kernel(const int * face, int A, int * at) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < A * A) at[e] = face[e] >= 0 ? e : -1;
}
__global__ void jump_kernel(const int * in, int A, int step, int * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= A * A) return;
    const int x = e % A, y = e / A;
    int best = in[e], d = best < 0 ? INT_MAX : (best % A - x) * (best % A - x) + (best / A - y) * (best / A - y);
    if (d) for (int i = 0; i < 9; i++) {
        const int a = x + (i % 3 - 1) * step, b = y + (i / 3 - 1) * step;
        if ((unsigned) a >= (unsigned) A || (unsigned) b >= (unsigned) A) continue;
        const int c = in[(size_t) b * A + a];
        if (c < 0) continue;
        const int k = (c % A - x) * (c % A - x) + (c / A - y) * (c / A - y);
        if (k < d) { d = k; best = c; }
    }
    out[e] = best;
}
__global__ void pack_kernel(const uchar4 * in, const int * at, int A, uint8_t * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= A * A) return;
    const uchar4 c = in[max(at[e], 0)];
    out[(size_t) e * 3] = c.x; out[(size_t) e * 3 + 1] = c.y; out[(size_t) e * 3 + 2] = c.z;
}

__global__ void face_kernel(const unsigned long long * r, int n, int * face) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) face[e] = r[e] == EMPTY ? -1 : (int) (unsigned) r[e];
}
__global__ void normal_kernel(const float3 * v, const int3 * faces, int n, float * out) { // area weighted sums
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int3 f = faces[i];
    const float3 c = cross(v[f.y] - v[f.x], v[f.z] - v[f.x]);
    for (const int k : { f.x, f.y, f.z }) { atomicAdd(out + 3 * k, c.x); atomicAdd(out + 3 * k + 1, c.y); atomicAdd(out + 3 * k + 2, c.z); }
}
__global__ void unit_kernel(float3 * v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = unit(v[i]);
}
__global__ void scale_uv_kernel(const float2 * uv, int n, float k, float2 * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = make_float2(uv[i].x * k, uv[i].y * k);
}
__global__ void share_kernel(const int * face, const Half4 * color, int n, int * counts) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n || face[e] < 0) return;
    atomicAdd(counts, 1);
    if (__half2float(color[e].w) > 0.5f) atomicAdd(counts + 1, 1);
}

} // namespace

Textures bake_textures(const Mesh & full, const LowPoly & low, const SplatColors & splats, const Photo & photo,
                       const TextureOptions & options, TextureReport * report) {
    const int A = options.atlas;
    const size_t texels = (size_t) A * A;
    TextureReport rep;
    static_assert(sizeof(float3) == 12 && sizeof(int3) == 12);
    const int n = (int) low.position.size();
    DeviceArray<float3> position = to_gpu<float3>(low.position.data(), n), normal = to_gpu<float3>(low.normal.data(), n);
    DeviceArray<float4> tangent = to_gpu<float4>(low.tangent.data(), n);
    DeviceArray<float2> uv = to_gpu<float2>(low.uv.data(), n);
    DeviceArray<int3> faces = to_gpu<int3>(low.faces.data(), low.faces.size());

    Scene s {};
    s.A = A; s.faces = faces; s.position = position; s.normal = normal; s.tangent = tangent; s.uv = uv;
    DeviceArray<int> face(texels);
    s.face = face;

    // camera, depth and the usable part of the photo
    DeviceArray<uchar4> pixels;
    DeviceArray<float> solid, depth;
    const bool use_photo = options.photo && photo.side > 0;
    if (use_photo) {
        s.S = photo.side;
        s.Z = 1536;
        pixels = to_gpu<uchar4>(photo.rgba.data(), (size_t) s.S * s.S);
        s.photo = pixels;
        s.camera = fit_camera(position, faces, pixels, s.S, &rep.overlap);
        rep.distance = s.camera.distance; rep.scale = s.camera.scale;
        {
            DeviceArray<unsigned long long> r((size_t) s.Z * s.Z);
            DeviceArray<float2> p(n);
            DeviceArray<float> z(n), t((size_t) s.Z * s.Z);
            project_kernel<<<blocks(n), 256>>>(position, n, s.camera, s.Z, p, z);
            raster(p, z, faces, s.Z, r);
            depth = DeviceArray<float>(t.n);
            depth_kernel<<<blocks(t.n), 256>>>(r, s.Z, depth);
            erode_kernel<<<blocks(t.n), 256>>>(depth, t, s.Z, 0, 4, 9.0f);
            erode_kernel<<<blocks(t.n), 256>>>(t, depth, s.Z, 1, 4, 9.0f);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        const size_t area = (size_t) s.S * s.S;
        DeviceArray<float> t(area);
        solid = DeviceArray<float>(area);
        const int reach = std::max(1, (int) std::lround(4.0 * s.S / 1536));
        const float sigma = std::max(0.7f, 2.0f * s.S / 1536);
        opaque_kernel<<<blocks(area), 256>>>(pixels, s.S, solid);
        erode_kernel<<<blocks(area), 256>>>(solid, t, s.S, 0, reach, 0.0f);
        erode_kernel<<<blocks(area), 256>>>(t, solid, s.S, 1, reach, 0.0f);
        blur_kernel<1><<<blocks(area), 256>>>(solid, t, s.S, 0, sigma);
        blur_kernel<1><<<blocks(area), 256>>>(t, solid, s.S, 1, sigma);
        CUDA_CHECK(cudaDeviceSynchronize());
        s.solid = solid; s.depth = depth;
    }

   { // which face each texel belongs to
        DeviceArray<unsigned long long> r(texels);
        DeviceArray<float2> p(n);
        scale_uv_kernel<<<blocks(n), 256>>>(uv, n, (float) A, p);
        raster(p, nullptr, faces, A, r);
        face_kernel<<<blocks(texels), 256>>>(r, (int) texels, face);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

   DeviceArray<Half4> color(texels);
    DeviceArray<uchar4> seen(use_photo ? texels : 0), bumps(options.normals ? texels : 0);
    {
        const int fn = (int) full.vertices.size();
        DeviceArray<float3> v = to_gpu<float3>(full.vertices.data(), fn), vn(fn);
        {
            DeviceArray<int3> f = to_gpu<int3>(full.faces.data(), full.faces.size());
            CUDA_CHECK(cudaMemset(vn, 0, vn.n * 12));
            normal_kernel<<<blocks(f.n), 256>>>(v, f, (int) f.n, (float *) vn.p);
            unit_kernel<<<blocks(fn), 256>>>(vn, fn);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        const PointsOwner points((const float *) v.p, 3, fn), centers(splats.shape, 10, (int) splats.n);
        v.reset();
        DeviceArray<float3> ordered(fn);
        order_kernel<<<blocks(fn), 256>>>(vn, points.id, fn, ordered);
        vn.reset();
        DeviceArray<Splat> packed(splats.n);
        splat_kernel<<<blocks(splats.n), 256>>>(splats.shape, splats.color, centers.id, (int) splats.n, packed);
        s.full = points.view(); s.full_normal = ordered;
        const HazeOwner haze(splats);
        s.haze = haze.h;
        s.splats = centers.view(); s.splat = packed;
       texel_kernel<<<blocks(texels), 256>>>(s, color, seen, bumps);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // learn the colour change
    std::vector<Sample> samples;
    if (use_photo) {
        DeviceArray<float> x((size_t) R * R * CELL), y(x.n), z(x.n);
        DeviceArray<uint8_t> known((size_t) R * R);
        CUDA_CHECK(cudaMemset(x, 0, x.n * 4));
        collect_kernel<<<blocks(texels), 256>>>(s, color, seen, x);
        mean_kernel<<<blocks(R * R), 256>>>(x);
        blur_kernel<CELL><<<blocks(R * R), 256>>>(x, y, R, 0, 3.0f);
        blur_kernel<CELL><<<blocks(R * R), 256>>>(y, z, R, 1, 3.0f);
        known_kernel<<<blocks(R * R), 256>>>(x, known);
        std::vector<uint8_t> is_known(known.n);
        known.download(is_known.data());
        std::vector<int> all, squares[2]; // cells; the same split into the squares of a checkerboard
        for (int i = 0; i < R * R; i++) if (is_known[i]) { all.push_back(i); squares[(i / R / 48 + i % R / 48) & 1].push_back(i); }
        std::mt19937 rng(0);
        auto pick = [&](const std::vector<int> & from, size_t n) {
            std::vector<int> o;
            std::sample(from.begin(), from.end(), std::back_inserter(o), n, rng);
            std::vector<Sample> r(o.size());
            if (o.empty()) return r;
            const DeviceArray<int> which = to_gpu<int>(o.data(), o.size());
            DeviceArray<Sample> d(o.size());
            sample_kernel<<<blocks(o.size()), 256>>>(x, z, which, (int) o.size(), d);
            d.download(r.data());
            return r;
        };
        if (report && all.size() > 1000) { // learn on the even squares of a checkerboard, test on the odd ones
            const std::vector<Sample> learn = pick(squares[0], SAMPLES / 2), test = pick(squares[1], 1000);
            const Match m = affine(learn);
            double before = 0, after = 0;
            for (const Sample & t : test) {
                const float3 want = t.color + t.change, d = t.color + match(t.color, t.place, learn.data(), (int) learn.size(), m) - want;
                before += std::fabs(t.change.x) + std::fabs(t.change.y) + std::fabs(t.change.z);
                after += std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z);
            }
            rep.color_error_before = (float) (before / test.size() / 3 * 255);
            rep.color_error = (float) (after / test.size() / 3 * 255);
        }
        samples = pick(all, SAMPLES);
        DeviceArray<int> counts(2);
        CUDA_CHECK(cudaMemset(counts, 0, 8));
        share_kernel<<<blocks(texels), 256>>>(face, color, (int) texels, counts);
        int k[2];
        counts.download(k);
        rep.photo_share = (float) k[1] / std::max(1, k[0]);
    }
   Textures out;
    {
        const DeviceArray<Sample> known = to_gpu<Sample>(samples.data(), samples.size());
        const Match m = samples.empty() ? Match {} : affine(samples);
        DeviceArray<uchar4> done(texels);
        DeviceArray<float3> change(samples.empty() ? 0 : texels / 4);
        if (change) change_kernel<<<blocks(change.n), 256>>>(s, color, known, (int) samples.size(), m, change);
        compose_kernel<<<blocks(texels), 256>>>(s, color, seen, change, done);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        color.reset(); seen.reset();
        DeviceArray<int> at(texels), next(texels);
        seed_kernel<<<blocks(texels), 256>>>(face, A, at);
        for (int step = 64; step > 0; step /= 2) { jump_kernel<<<blocks(texels), 256>>>(at, A, step, next); std::swap(at.p, next.p); }
        CUDA_CHECK(cudaDeviceSynchronize());
        next.reset();
        DeviceArray<uint8_t> packed(texels * 3);
        auto encode = [&](const DeviceArray<uchar4> & x, int quality) {
            pack_kernel<<<blocks(texels), 256>>>(x, at, A, packed);
            std::vector<uint8_t> rgb(packed.n);
            packed.download(rgb.data());
            return encode_jpeg(rgb.data(), A, A, quality);
        };
        out.color = encode(done, 95);
        if (options.normals) out.normal = encode(bumps, 92);
    }
    CUDA_CHECK(cudaGetLastError());
   if (report) *report = rep;
    return out;
}
