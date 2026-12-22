// The shells leak: they have gaps where a wall is thinner than a cell, and some models (a bust) are open at the base. So
// no flood fill. Instead:
//  1. Every air cell touching the wall counts the share of 64 rays that leave the model ("sky").
//  2. Walls whose air side sees less sky than a threshold are inner walls and are ignored.
//  3. Solve for the function that steps from 0 to 1 across the remaining, outer walls and is smooth elsewhere (a Poisson
//     problem; for a closed wall it is exactly the inside indicator). Above 1/2 is inside. Leaks hardly matter, and an
//     opening is closed by a smooth cap across its rim.
//  4. The strictest threshold is right for closed models and spares skirts and overhangs. If much of the surface is still
//     a thin wall with air on both sides, loosen it until that stops improving.
#include "fill.hpp"
#include <cufft.h>
#include <algorithm>
#include <cmath>

namespace {

constexpr int N = 257, P = 320, PAD = (P - N) / 2, RAYS = 64, THIN = 5; // P leaves room between periodic copies
constexpr float STEP = 0.9f, FIRST = 0.05f, LOOSEN = 0.05f, LAST = 0.35f, HOLLOW = 0.3f, GAIN = 0.02f;

void fft_check(cufftResult r) { if (r != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string((int) r)); }

// Coordinates below are on the padded P^3 grid.
struct Field {
    const float   * sdf;    // [257^3]
    const uint8_t * sky;    // [P^3] rays out of RAYS that escape, for air cells next to the wall
    const float   * inside; // [P][P][P + 2], or null before the first solve
    float base;             // its value far outside

    __device__ static bool in(int x, int y, int z) { return (unsigned) (x - PAD) < N && (unsigned) (y - PAD) < N && (unsigned) (z - PAD) < N; }
    __device__ static size_t at(int x, int y, int z) { return ((size_t) x * P + y) * P + z; }
    __device__ bool wall(int x, int y, int z) const { return in(x, y, z) && sdf[((x - PAD) * N + (y - PAD)) * N + (z - PAD)] < 0; }
    __device__ float chi(int x, int y, int z) const { return inside[((size_t) x * P + y) * (P + 2) + z] - base; }
    __device__ bool solid(int x, int y, int z) const { return in(x, y, z) && (wall(x, y, z) || chi(x, y, z) > 0.5f); }
};

static const __device__ int8_t SIDE[6][3] = { {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1} };

__device__ bool unpack(int3 & c) { // cell of this thread; false past the end or on the outermost layer
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    c = make_int3(e / (P * P), e / P % P, e % P);
    return e < P * P * P && c.x > 0 && c.y > 0 && c.z > 0 && c.x < P - 1 && c.y < P - 1 && c.z < P - 1;
}

__global__ void list_kernel(Field f, int * cells, int * count) { // cells null: only count
    int3 c;
    if (!unpack(c) || f.wall(c.x, c.y, c.z)) return;
    for (auto & s : SIDE) if (f.wall(c.x + s[0], c.y + s[1], c.z + s[2])) {
        const int i = atomicAdd(count, 1);
        if (cells) cells[i] = (c.x * P + c.y) * P + c.z;
        return;
    }
}

// The walls as one bit per cell, and which bricks of B^3 cells hold any. The rays read these instead of the field.
constexpr int B = 8, BRICKS = P / B;
__global__ void bits_kernel(Field f, unsigned * bits, uint8_t * brick) { // one thread per 32 cells along z
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= P * P * (P / 32)) return;
    const int x = w / (P * (P / 32)), y = w / (P / 32) % P, z = w % (P / 32) * 32;
    unsigned b = 0;
    for (int i = 0; i < 32; i++) b |= (unsigned) f.wall(x, y, z + i) << i;
    bits[w] = b;
    for (int i = 0; i < 32 / B; i++) if (b >> i * B & ((1u << B) - 1)) brick[(x / B * BRICKS + y / B) * BRICKS + z / B + i] = 1;
}

__global__ void sky_kernel(const unsigned * bits, const uint8_t * brick, const int * cells, int n, const float3 * rays, int3 lo, int3 hi, uint8_t * sky) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = cells[i], x = e / (P * P), y = e / P % P, z = e % P;
    int free = 0;
    for (int r = 0; r < RAYS; r++) {
        const float3 d = rays[r];
        for (int k = 1; ; k++) {
            const int a = (int) floorf(x + d.x * k + 0.5f), b = (int) floorf(y + d.y * k + 0.5f), c = (int) floorf(z + d.z * k + 0.5f);
            if (a < lo.x || b < lo.y || c < lo.z || a > hi.x || b > hi.y || c > hi.z) { free++; break; }
            if (!brick[(a / B * BRICKS + b / B) * BRICKS + c / B]) { // on to the last step that is surely still inside this brick
                auto left = [&](float from, float d, int cell) {
                    const float edge = d > 0 ? cell / B * B + B - 0.51f : cell / B * B - 0.49f;
                    return fabsf(d) < 1e-6f ? 1e6f : (edge - from) / d;
                };
                k = max(k, (int) floorf(fminf(left(x, d.x, a), fminf(left(y, d.y, b), left(z, d.z, c)))));
                continue;
            }
            if (bits[((size_t) a * P + b) * (P / 32) + c / 32] >> (c & 31) & 1) break;
        }
    }
    sky[e] = (uint8_t) free;
}

// Divergence of the wanted steps: +1 when entering the wall from its outer side.
__global__ void divergence_kernel(Field f, float threshold, float * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= P * P * P) return;
    int3 c;
    float v = 0;
    if (unpack(c)) {
        const bool in = f.wall(c.x, c.y, c.z);
        for (auto & s : SIDE) {
            const int x = c.x + s[0], y = c.y + s[1], z = c.z + s[2];
            if (f.wall(x, y, z) == in) continue;
            if (f.sky[in ? Field::at(x, y, z) : Field::at(c.x, c.y, c.z)] > threshold * RAYS) v += in ? -1.0f : 1.0f;
        }
    }
    out[(size_t) (e / P) * (P + 2) + e % P] = v;
}

__global__ void solve_kernel(cufftComplex * f) { // divide by the eigenvalues of the 7-point Laplacian
    constexpr int H = P / 2 + 1;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= P * P * H) return;
    const float w = 2.0f * 3.14159265358979f / P;
    const float s = 2 * cosf(w * (e / (P * H))) + 2 * cosf(w * (e / H % P)) + 2 * cosf(w * (e % H)) - 6;
    const float k = e ? 1.0f / (s * P * P * P) : 0.0f;
    f[e].x *= k; f[e].y *= k;
}

__global__ void thin_kernel(Field f, int * counts) { // [0] faces between solid and air, [1] those with air again within THIN cells
    int3 c;
    if (!unpack(c) || !f.solid(c.x, c.y, c.z)) return;
    int all = 0, thin = 0;
    for (auto & s : SIDE) {
        if (f.solid(c.x + s[0], c.y + s[1], c.z + s[2])) continue;
        all++;
        for (int k = 1; k <= THIN; k++) if (!f.solid(c.x - s[0] * k, c.y - s[1] * k, c.z - s[2] * k)) { thin++; break; }
    }
    if (all) atomicAdd(counts, all);
    if (thin) atomicAdd(counts + 1, thin);
}

// Filled cells get 1/2 - chi. So do their air neighbours that the decoder said nothing about, which puts the cap where chi
// is 1/2 instead of on the grid. Everything else keeps the decoder's value.
__global__ void apply_kernel(Field f, float * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N * N * N) return;
    const int x = e / (N * N) + PAD, y = e / N % N + PAD, z = e % N + PAD;
    const float old = f.sdf[e], chi = f.chi(x, y, z);
    float v = old;
    if (old >= 0) {
        bool cap = chi > 0.5f;
        if (!cap && old == 1.0f) for (auto & s : SIDE) {
            const int a = x + s[0], b = y + s[1], c = z + s[2];
            cap |= Field::in(a, b, c) && !f.wall(a, b, c) && f.chi(a, b, c) > 0.5f;
        }
        if (cap) v = chi > 0.5f ? fminf(0.5f - chi, -1e-6f) : fmaxf(0.5f - chi, 1e-6f);
    }
    out[e] = v;
}

unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }

struct Plan {
    cufftHandle h = 0;
    size_t bytes = 0; // of work area, which the plans share
    Plan(cufftType t) {
        fft_check(cufftCreate(&h));
        fft_check(cufftSetAutoAllocation(h, 0));
        fft_check(cufftMakePlan3d(h, P, P, P, t, &bytes));
    }
    ~Plan() { cufftDestroy(h); }
};

} // namespace

FillReport fill_solid(float * sdf, const std::vector<Voxel> & voxels) {
    constexpr size_t CELLS = (size_t) P * P * P;
    DeviceArray<uint8_t> sky(CELLS);
    CUDA_CHECK(cudaMemset(sky, 0, CELLS));
    Field f { sdf, sky, nullptr, 0 };
    {
        DeviceArray<int> count(1);
        auto list = [&](int * cells) {
            CUDA_CHECK(cudaMemset(count, 0, sizeof(int)));
            list_kernel<<<blocks(CELLS), 256>>>(f, cells, count);
            int n;
            count.download(&n);
            return n;
        };
        DeviceArray<int> cells(list(nullptr));
        const int n = list(cells);
        if (!n) return {};
        std::vector<float3> d(RAYS); // Fibonacci sphere
        for (int i = 0; i < RAYS; i++) {
            const double c = 1 - 2 * (i + 0.5) / RAYS, s = std::sqrt(1 - c * c), t = M_PI * (1 + std::sqrt(5.0)) * (i + 0.5);
            d[i] = make_float3((float) (std::cos(t) * s * STEP), (float) (std::sin(t) * s * STEP), (float) (c * STEP));
        }
        DeviceArray<float3> rays(RAYS);
        rays.upload(d.data());
        int3 lo = make_int3(64, 64, 64), hi = make_int3(0, 0, 0);
        for (const Voxel & v : voxels) {
            lo = make_int3(std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z));
            hi = make_int3(std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z));
        }
        lo = make_int3(lo.x * 4 + PAD - 1, lo.y * 4 + PAD - 1, lo.z * 4 + PAD - 1);
        hi = make_int3(hi.x * 4 + PAD + 5, hi.y * 4 + PAD + 5, hi.z * 4 + PAD + 5);
        DeviceArray<unsigned> bits(CELLS / 32);
        DeviceArray<uint8_t> brick((size_t) BRICKS * BRICKS * BRICKS);
        CUDA_CHECK(cudaMemset(brick, 0, brick.n));
        bits_kernel<<<blocks(bits.n), 256>>>(f, bits, brick);
        sky_kernel<<<blocks(n), 256>>>(bits, brick, cells, n, rays, lo, hi, sky);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    DeviceArray<float> chi((size_t) P * P * (P + 2)); // in-place real FFT layout
    Plan forward(CUFFT_R2C), backward(CUFFT_C2R);
    const DeviceArray<char> work(std::max(forward.bytes, backward.bytes));
    fft_check(cufftSetWorkArea(forward.h, work.p));
    fft_check(cufftSetWorkArea(backward.h, work.p));
    DeviceArray<int> counts(2);
    auto solve = [&](float threshold) { // returns the thin share
        divergence_kernel<<<blocks(CELLS), 256>>>(f, threshold, chi);
        fft_check(cufftExecR2C(forward.h, chi, (cufftComplex *) chi.p));
        solve_kernel<<<blocks((size_t) P * P * (P / 2 + 1)), 256>>>((cufftComplex *) chi.p);
        fft_check(cufftExecC2R(backward.h, (cufftComplex *) chi.p, chi));
        CUDA_CHECK(cudaMemcpy(&f.base, chi, sizeof(float), cudaMemcpyDeviceToHost));
        f.inside = chi;
        CUDA_CHECK(cudaMemset(counts, 0, 2 * sizeof(int)));
        thin_kernel<<<blocks(CELLS), 256>>>(f, counts);
        int c[2];
        counts.download(c);
        return (float) c[1] / std::max(1, c[0]);
    };
    FillReport r;
    r.threshold = FIRST;
    r.thin_before = r.thin_after = solve(FIRST);
    if (r.thin_before > HOLLOW) {
        for (int i = 1; FIRST + i * LOOSEN < LAST + 1e-3f; i++) {
            const float t = FIRST + i * LOOSEN, share = solve(t);
            // Early steps can stall before the big opening gives way, so only stop once most of the shell is gone.
            if (share > r.thin_after - GAIN && r.thin_after < HOLLOW) { solve(r.threshold); break; }
            r.threshold = t;
            r.thin_after = share;
        }
    }
    DeviceArray<float> out((size_t) N * N * N);
    apply_kernel<<<blocks(out.n), 256>>>(f, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(sdf, out, out.n * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    return r;
}
