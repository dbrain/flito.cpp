// The trunk shared by the splat and mesh decoders: one query per occupied voxel, through blocks of cross attention to the
// latents and two windowed self attentions.
#pragma once
#include "graph.hpp"
#include <cstdint>

struct Voxel { int32_t x, y, z; };

// prefix: "gs" or "mesh", for the settings in the file. Returns [hidden_dim, n_voxels], not yet built.
ggml_tensor * voxel_queries(Graph & g, const Weights & file, const std::string & prefix, const std::vector<float> & latents,
                            const std::vector<Voxel> & voxels);

// [x, y, z] (optional), then sin and then cos of each coordinate times 2^linspace(0, max_log2, freqs), coordinate-major.
void fourier(const float p[3], int freqs, float max_log2, float * out);
