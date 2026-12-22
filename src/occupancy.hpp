// Latent tokens -> which voxels of the 64^3 grid the object touches.
#pragma once
#include "gpu_weights.hpp"
#include "voxel_queries.hpp"
#include <functional>

// "vox" (for splats) or "mvox" (for the mesh). latents are unnormalized. Returns [16^3][8], axes z, y, x, channels last.
std::vector<float> voxel_structure(const Weights & file, const Component & vox, const std::string & prefix, ggml_backend_t backend,
                                   const std::vector<float> & latents, Attn attn);

// TRELLIS's sparse-structure decoder, in CUDA. Returns 64^3 logits, axes z, y, x. started: called once the input is uploaded.
std::vector<float> occupancy_logits(const GpuWeights & occ, const std::vector<float> & structure, const std::function<void()> & started = nullptr);

std::vector<Voxel> occupied(const float * logits); // logit >= 0, sorted by x, then y, then z
