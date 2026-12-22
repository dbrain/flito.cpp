// FLiTo's networks on plain CUDA: half-precision weights and matmul inputs, float32 accumulation and residual streams.
// Weights are streamed from the file's host copy. generator.hpp, occupancy.hpp, ... hold the slow ggml versions of the same
// networks, which serve as the float32 reference.
#pragma once
#include "gpu_weights.hpp"
#include "mesh_decoder.hpp"
#include "occupancy.hpp"
#include "splats.hpp"
#include "voxel_queries.hpp"

// Weights on their way to the GPU. Every network loads its own unless it is given them. 'started' is called when a network's
// own uploads are under way and only waiting remains: the moment to load the next one's.
using Loaded = std::unique_ptr<GpuWeights>;
Loaded load_encoder  (const Weights & file);
Loaded load_generator(const Weights & file, int steps);
Loaded load_structure(const Weights & file, const std::string & prefix);
Loaded load_occupancy(const Weights & file);
Loaded load_mesh     (const Weights & file);
Loaded load_splats   (const Weights & file);

DeviceArray<float> fast_encode(const Weights & file, const std::vector<float> & rgba, Loaded w = nullptr);
std::vector<float> fast_generate(const Weights & file, DeviceArray<float> image_tokens, std::vector<float> noise, int steps, Loaded w = nullptr);
std::vector<float> fast_structure(const Weights & file, const std::string & prefix, const std::vector<float> & latents, Loaded w = nullptr,
                                  const std::function<void()> & started = nullptr);
std::vector<float> fast_occupancy(const Weights & file, const std::vector<float> & structure, Loaded w = nullptr, const std::function<void()> & started = nullptr);
Features fast_mesh_features(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels, Loaded w = nullptr);
Splats             fast_splats(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels);
SplatColors        fast_splat_colors(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels, Loaded w = nullptr);
