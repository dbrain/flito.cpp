// FlexiCubes (Shen et al. 2023) on the 256^3 grid, inference only. A rewrite for CUDA of the PyTorch reference
// (https://github.com/nv-tlabs/FlexiCubes, NVIDIA, Apache-2.0), giving vertices in the same order.
//
// Corners shared by several voxels take the mean of their values. Outside the voxels the SDF is +1 and the weights are 0.
#include "voxel_index.cuh"
#include "flexicubes_tables.h"
#include <cuda_fp16.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform_reduce.h>

namespace {

constexpr int RES = 256, CORNERS = RES + 1;
constexpr int OFF_DEFORM = 8, OFF_BETA = 32, OFF_ALPHA = 44, OFF_GAMMA = 52;

static const __device__ int8_t EDGES[12][2] = { {0,1}, {1,5}, {4,5}, {0,4}, {2,3}, {3,7}, {6,7}, {2,6}, {2,0}, {3,1}, {7,5}, {6,4} };

struct Field {
    VoxelTree tree;
    const float * f32; // [n][FC_CHANNELS]; this or the next is null
    const half  * f16;

    __device__ float at(int row, int channel) const {
        const size_t i = (size_t) row * FC_CHANNELS + channel;
        return f16 ? __half2float(f16[i]) : f32[i];
    }

    __device__ float sdf(int x, int y, int z) const {
        float s = 0; int n = 0;
        for (int c = 0; c < 8; c++) {
            const int r = tree.find(2, x - (c & 1), y - (c >> 1 & 1), z - (c >> 2));
            if (r >= 0) { s += at(r, c) - 1.0f / RES; n++; }
        }
        return n ? s / n : 1.0f;
    }
    __device__ float3 position(int x, int y, int z) const {
        float3 d = make_float3(0, 0, 0); int n = 0;
        for (int c = 0; c < 8; c++) {
            const int r = tree.find(2, x - (c & 1), y - (c >> 1 & 1), z - (c >> 2));
            if (r < 0) continue;
            d.x += at(r, OFF_DEFORM + 3 * c); d.y += at(r, OFF_DEFORM + 3 * c + 1); d.z += at(r, OFF_DEFORM + 3 * c + 2); n++;
        }
        const float k = n ? 1.0f / n : 0.0f;
        auto place = [](int i, float o) { return ((float) i / RES - 0.5f + 1.0f / (RES * 2) * tanhf(o)) * 2.0f; };
        return make_float3(place(x, d.x * k), place(y, d.y * k), place(z, d.z * k));
    }
};

struct Grid {
    Field field;
    const float   * sdf;   // [257^3]
    const int     * cubes; // [S] flat index of each surface cube, ascending
    const int     * slot;  // [256^3] index into cubes, -1 elsewhere
    const uint8_t * cases; // [S]
    const int     * first; // [S] first dual vertex of each cube

    __device__ static int corner_id(int x, int y, int z) { return (x * CORNERS + y) * CORNERS + z; }
    __device__ static int3 cube(int flat) { return make_int3(flat >> 16, flat >> 8 & 255, flat & 255); }
    __device__ int slot_of(int x, int y, int z) const {
        return (unsigned) x < RES && (unsigned) y < RES && (unsigned) z < RES ? slot[(x << 16) | (y << 8) | z] : -1;
    }
    __device__ int raw_case(int3 c) const {
        int id = 0;
        for (int i = 0; i < 8; i++) id |= (sdf[corner_id(c.x + (i & 1), c.y + (i >> 1 & 1), c.z + (i >> 2))] < 0) << i;
        return id;
    }
    // Raw case, inverted where two cubes with cases C16 and C19 share an ambiguous face.
    __device__ int final_case(int3 c) const {
        const int id = raw_case(c);
        const int16_t * k = fc_check_table[id];
        if (k[0] != 1) return id;
        const int s = slot_of(c.x + k[1], c.y + k[2], c.z + k[3]);
        return s >= 0 && fc_check_table[raw_case(cube(cubes[s]))][0] == 1 ? k[4] : id;
    }
    __device__ float gamma(int s) const {
        const int3 c = cube(cubes[s]);
        const int r = field.tree.find(2, c.x, c.y, c.z);
        return (r < 0 ? 0.5f : 1.0f / (1.0f + expf(-field.at(r, OFF_GAMMA)))) * 0.99f + 0.005f;
    }
};

__global__ void sdf_kernel(Field f, float * out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < CORNERS * CORNERS * CORNERS) out[e] = f.sdf(e / (CORNERS * CORNERS), e / CORNERS % CORNERS, e % CORNERS);
}
// Where the object touches the end of the grid its surface is cut off, and the decoder leaves slivers along the edge. With
// the outermost corners empty the surface closes instead.
__global__ void trim_kernel(float * sdf, int layers) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= CORNERS * CORNERS * CORNERS) return;
    const int x = e / (CORNERS * CORNERS), y = e / CORNERS % CORNERS, z = e % CORNERS, last = CORNERS - 1;
    if (min(min(min(x, last - x), min(y, last - y)), min(z, last - z)) < layers) sdf[e] = 1.0f;
}
__global__ void slot_kernel(const int * cubes, int n, int * slot) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < n) slot[cubes[s]] = s;
}
__global__ void case_kernel(Grid g, int n, uint8_t * out) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < n) out[s] = (uint8_t) g.final_case(Grid::cube(g.cubes[s]));
}
__global__ void first_kernel(const uint8_t * cases, const int * rank, int n, int count, int base, int * first) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < n && fc_num_vd_table[cases[s]] == count) first[s] = base + rank[s] * count;
}

// Dual vertices of one cube: for each group of edges, the beta-weighted mean of the alpha-weighted zero crossings.
__global__ void vertex_kernel(Grid g, int n, float3 * out) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    const int3 c = Grid::cube(g.cubes[s]);
    const int id = g.cases[s], row = g.field.tree.find(2, c.x, c.y, c.z);
    float value[8]; float3 pos[8];
    for (int i = 0; i < 8; i++) {
        const int x = c.x + (i & 1), y = c.y + (i >> 1 & 1), z = c.z + (i >> 2);
        const float alpha = row < 0 ? 1.0f : tanhf(g.field.at(row, OFF_ALPHA + i)) * 0.99f + 1.0f;
        value[i] = g.sdf[Grid::corner_id(x, y, z)] * alpha;
        pos[i] = g.field.position(x, y, z);
    }
    for (int v = 0; v < fc_num_vd_table[id]; v++) {
        float3 sum = make_float3(0, 0, 0); float total = 0;
        for (int k = 0; k < 7; k++) {
            const int e = fc_dmc_table[id][v][k];
            if (e < 0) continue;
            const int a = EDGES[e][0], b = EDGES[e][1];
            const float wa = value[b], wb = -value[a], d = wa + wb;
            const float beta = row < 0 ? 1.0f : tanhf(g.field.at(row, OFF_BETA + e)) * 0.99f + 1.0f;
            sum.x += (pos[a].x * wa + pos[b].x * wb) / d * beta;
            sum.y += (pos[a].y * wa + pos[b].y * wb) / d * beta;
            sum.z += (pos[a].z * wa + pos[b].z * wb) / d * beta;
            total += beta;
        }
        out[g.first[s] + v] = make_float3(sum.x / total, sum.y / total, sum.z / total);
    }
}

// The four cubes around the grid edge that leaves a cube's lowest corner along 'axis', ascending, and that edge's number
// in each of them.
static const __device__ int8_t RING[3][4][4] = {
    { {0,-1,-1, 6}, {0,-1,0, 4}, {0,0,-1,  2}, {0,0,0, 0} },
    { {-1,0,-1,10}, {-1,0,0, 9}, {0,0,-1, 11}, {0,0,0, 8} },
    { {-1,-1,0, 5}, {-1,0,0, 1}, {0,-1,0,  7}, {0,0,0, 3} },
};

// Edge e = 3 * surface cube + axis gives a quad when it crosses the surface and all four cubes around it are on the grid.
struct HasQuad {
    Grid g;
    __device__ bool operator()(int e) const {
        const int3 c = Grid::cube(g.cubes[e / 3]);
        const int a = e % 3;
        const bool in0 = g.sdf[Grid::corner_id(c.x, c.y, c.z)] < 0;
        const bool in1 = g.sdf[Grid::corner_id(c.x + (a == 0), c.y + (a == 1), c.z + (a == 2))] < 0;
        if (in0 == in1) return false;
        for (int i = 0; i < 4; i++) if (g.slot_of(c.x + RING[a][i][0], c.y + RING[a][i][1], c.z + RING[a][i][2]) < 0) return false;
        return true;
    }
};

__global__ void quad_kernel(Grid g, const int * edges, int n, int3 * out) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    const int e = edges[q], a = e % 3;
    const int3 c = Grid::cube(g.cubes[e / 3]);
    int vd[4]; float gamma[4];
    for (int i = 0; i < 4; i++) {
        const int s = g.slot_of(c.x + RING[a][i][0], c.y + RING[a][i][1], c.z + RING[a][i][2]), id = g.cases[s];
        vd[i] = 0;
        for (int v = 0; v < fc_num_vd_table[id]; v++)
            for (int k = 0; k < 7; k++) if (fc_dmc_table[id][v][k] == RING[a][i][3]) vd[i] = g.first[s] + v;
        gamma[i] = g.gamma(s);
    }
    // Winding follows the sign at the edge's first end, which for y edges is the upper one (EDGES 8..11).
    const bool flip = !(g.sdf[Grid::corner_id(c.x, c.y + (a == 1), c.z)] < 0);
    static const __device__ int8_t order[2][4] = { {2,3,1,0}, {0,1,3,2} };
    static const __device__ int8_t split[2][6] = { {0,1,3,3,1,2}, {0,1,2,0,2,3} };
    const int8_t * o = order[flip];
    const int8_t * t = split[gamma[o[0]] * gamma[o[2]] > gamma[o[1]] * gamma[o[3]]];
    out[2 * q]     = make_int3(vd[o[t[0]]], vd[o[t[1]]], vd[o[t[2]]]);
    out[2 * q + 1] = make_int3(vd[o[t[3]]], vd[o[t[4]]], vd[o[t[5]]]);
}

struct OnSurface {
    const float * sdf;
    __device__ bool operator()(int flat) const {
        const int3 c = Grid::cube(flat);
        int in = 0;
        for (int i = 0; i < 8; i++) in += sdf[Grid::corner_id(c.x + (i & 1), c.y + (i >> 1 & 1), c.z + (i >> 2))] < 0;
        return in > 0 && in < 8;
    }
};
struct Emits {
    const uint8_t * cases; int count;
    __device__ int operator()(int s) const { return fc_num_vd_table[cases[s]] == count; }
};

template <class T> thrust::device_ptr<T> dev(T * p) { return thrust::device_pointer_cast(p); }
unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }

template <class Pred> DeviceArray<int> select(int n, Pred pred) {
    auto it = thrust::make_counting_iterator(0);
    DeviceArray<int> out(thrust::count_if(thrust::device, it, it + n, pred));
    if (out.n) thrust::copy_if(thrust::device, it, it + n, dev(out.p), pred);
    return out;
}

} // namespace

Mesh flexicubes(const Features & feats, const std::vector<Voxel> & voxels, FillReport * fill) {
    VoxelTreeOwner owner(voxels);
    const Field field { owner.view(), feats.f32, (const half *) feats.f16.p };
    DeviceArray<float> sdf((size_t) CORNERS * CORNERS * CORNERS);
    sdf_kernel<<<blocks(sdf.n), 256>>>(field, sdf);
    if (fill) {
        trim_kernel<<<blocks(sdf.n), 256>>>(sdf, 2); // one layer already closes the mesh, but leaves some slivers
        *fill = fill_solid(sdf, voxels);
    }

    DeviceArray<int> cubes = select(RES * RES * RES, OnSurface { sdf });
    Mesh mesh;
    if (!cubes.n) return mesh;
    const int n = (int) cubes.n;
    DeviceArray<int> slot((size_t) RES * RES * RES), first(n);
    DeviceArray<uint8_t> cases(n);
    CUDA_CHECK(cudaMemset(slot, 0xff, slot.n * sizeof(int)));
    slot_kernel<<<blocks(n), 256>>>(cubes, n, slot);
    const Grid g { field, sdf, cubes, slot, cases, first };
    case_kernel<<<blocks(n), 256>>>(g, n, cases);

    // The reference numbers the vertices of all cubes that emit one, then of those that emit two, and so on.
    int total = 0;
    {
        DeviceArray<int> rank(n);
        auto it = thrust::make_counting_iterator(0);
        for (int count = 1; count <= 4; count++) {
            Emits emits { cases, count };
            auto flags = thrust::make_transform_iterator(it, emits);
            thrust::exclusive_scan(thrust::device, flags, flags + n, dev(rank.p));
            first_kernel<<<blocks(n), 256>>>(cases, rank, n, count, total, first);
            total += count * (int) thrust::count_if(thrust::device, it, it + n, emits);
        }
    }
    DeviceArray<float3> vertices(total);
    vertex_kernel<<<blocks(n), 256>>>(g, n, vertices);

    DeviceArray<int> edges = select(3 * n, HasQuad { g });
    DeviceArray<int3> faces(2 * edges.n);
    if (edges.n) quad_kernel<<<blocks(edges.n), 256>>>(g, edges, (int) edges.n, faces);
    CUDA_CHECK(cudaGetLastError());

    static_assert(sizeof(float3) == 12 && sizeof(int3) == 12);
    mesh.vertices.resize(vertices.n);
    mesh.faces.resize(faces.n);
    vertices.download((float3 *) mesh.vertices.data());
    faces.download((int3 *) mesh.faces.data());
    return mesh;
}
