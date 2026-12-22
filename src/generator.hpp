// Image tokens and latent tokens.
#pragma once
#include "graph.hpp"
#include <cstdint>

constexpr int64_t LATENTS = 8192, LATENT_CHANNELS = 32;

// rgba from prepare_image. Returns [1374][5120]. enc = DINOv2-L with registers, adapt = FLiTo's image adapter.
std::vector<float> encode_image(const Weights & file, const Component & enc, const Component & adapt, ggml_backend_t backend,
                                const std::vector<float> & rgba, Attn attn);

// torch.randn on the CPU generator, so a seed means the same as in Python.
std::vector<float> make_noise(uint64_t seed);

// Mean-flow transformer over equal steps from 0 (noise) to 1. Returns normalized latents, [8192][32].
std::vector<float> generate(const Weights & file, const Component & dit, ggml_backend_t backend, const std::vector<float> & image_tokens,
                            std::vector<float> noise, int steps, Attn attn);
