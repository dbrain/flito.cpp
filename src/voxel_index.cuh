// Implicit addressing of the sparse voxel tree. Only the 64^3 level needs a table: every occupied voxel has all of its
// descendants, so a descendant's row follows from its ancestor's row and the low bits of its coordinates.
#pragma once
#include <cuda_runtime.h>
#include "mesh_decoder.hpp"

constexpr int COARSE = 64;

struct VoxelTree {
    const int   * table;  // [64^3] row of the coarse voxel, -1 if empty
    const Voxel * coarse; // [n]

    // Row of voxel (x, y, z) on the (64 << level)^3 grid, or -1.
    __device__ int find(int level, int x, int y, int z) const {
        const int res = COARSE << level;
        if ((unsigned) x >= (unsigned) res || (unsigned) y >= (unsigned) res || (unsigned) z >= (unsigned) res) return -1;
        int row = table[((x >> level) * COARSE + (y >> level)) * COARSE + (z >> level)];
        if (row < 0) return -1;
        for (int l = level - 1; l >= 0; l--) row = row * 8 + ((x >> l & 1) << 2 | (y >> l & 1) << 1 | (z >> l & 1));
        return row;
    }
    __device__ int3 coord(int level, int row) const {
        const Voxel c = coarse[row >> (3 * level)];
        int3 r = make_int3(c.x, c.y, c.z);
        for (int l = level - 1; l >= 0; l--) {
            const int o = row >> (3 * l);
            r = make_int3(r.x * 2 + (o >> 2 & 1), r.y * 2 + (o >> 1 & 1), r.z * 2 + (o & 1));
        }
        return r;
    }
};

struct VoxelTreeOwner {
    DeviceArray<int> table;
    DeviceArray<Voxel> coarse;
    explicit VoxelTreeOwner(const std::vector<Voxel> & voxels) : table(COARSE * COARSE * COARSE), coarse(voxels.size()) {
        std::vector<int> t(table.n, -1);
        for (size_t i = 0; i < voxels.size(); i++) t[(voxels[i].x * COARSE + voxels[i].y) * COARSE + voxels[i].z] = (int) i;
        table.upload(t.data());
        coarse.upload(voxels.data());
    }
    VoxelTree view() const { return { table, coarse }; }
};
