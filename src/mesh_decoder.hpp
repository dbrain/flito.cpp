// FLiTo mesh decoder: latent tokens + occupied 64^3 voxels -> FlexiCubes features at 256^3 -> triangles.
#pragma once
#include "fill.hpp"
#include "gpu_weights.hpp"
#include "voxel_queries.hpp"
#include <array>
#include <cstdint>
#include <vector>

struct Mesh {
    std::vector<std::array<float, 3>>   vertices;
    std::vector<std::array<int32_t, 3>> faces;
};

// Channels of proj_out that the mesh needs: 8 corner SDFs, 8 corner offsets (xyz), 12 beta, 8 alpha, 1 gamma. The last 48
// (corner colours and normals) are trained but unused by extract_mesh, so they are never computed.
constexpr int FC_CHANNELS = 53;

// ggml part: voxel queries through 6 blocks of cross attention + 2 windowed self attentions. Returns [n_voxels][512].
DeviceArray<float> mesh_queries(const Weights & file, const Component & w, ggml_backend_t backend,
                                const std::vector<float> & latents, const std::vector<Voxel> & voxels, Attn attn);

// [64 * n_voxels][FC_CHANNELS], half when the file's convolutions are f16, otherwise float. One of the two is empty.
struct Features { DeviceArray<unsigned short> f16; DeviceArray<float> f32; };

// CUDA part. Voxel i's descendants at 256^3 are rows 64 i .. 64 i + 63 (child = 4 x + 2 y + z, twice).
// voxels must be sorted by x, then y, then z.
Features mesh_upsample(const GpuWeights & w, DeviceArray<float> queries, const std::vector<Voxel> & voxels);

// fill: make hollow models solid first (see fill.hpp); the report is written there.
Mesh flexicubes(const Features & feats, const std::vector<Voxel> & voxels, FillReport * fill = nullptr);

// Drops connected pieces with less than 'share' of all faces, then unused vertices. Returns the number of pieces dropped.
int drop_flakes(Mesh & mesh, float share = 0.005f);
// Edges that do not have exactly one face on each side. 0 for a watertight mesh.
size_t open_edges(const Mesh & mesh);
