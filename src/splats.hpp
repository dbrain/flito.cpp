// Latent tokens + occupied voxels -> 64 Gaussians per voxel.
#pragma once
#include "gpu.hpp"
#include "voxel_queries.hpp"

struct Splats {
    size_t n = 0;
    std::vector<float> xyz, scale, rotation, opacity, sh; // 3, 3, 4 (w first), 1 and 48 = [16][rgb] values per splat
};

// What baking a texture needs, on the GPU.
struct SplatColors {
    size_t n = 0;
    DeviceArray<float> shape; // [n][10]: xyz, scale 3, rotation 4 (w first)
    DeviceArray<float> color; // [n][4]: rgb seen head-on (the SH constant term), opacity
};

// latents are unnormalized.
Splats decode_splats(const Weights & file, const Component & gs, ggml_backend_t backend, const std::vector<float> & latents,
                     const std::vector<Voxel> & voxels, Attn attn);
void write_ply(const std::string & path, const Splats & s); // layout of the original 3D Gaussian Splatting code
