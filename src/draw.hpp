// Text -> picture: MOSS-Image, a transformer that denoises 16 x 16 pixel patches, with Qwen3.5-9B reading the prompt and the
// FLUX.2 decoder turning its latents into pixels. The step-distilled weights need no guidance, so each step is one pass.
#pragma once
#include "gpu_weights.hpp"
#include "image.hpp"
#include "tokenizer.hpp"
#include <cuda_fp16.h>
#include <memory>

struct DrawOptions {
    int side = 512; // of the square picture, a multiple of 16
    uint64_t seed = 42;
    // Blocks of the transformer that are kept on the GPU, each about 75 MiB. 0: two, the rest streams from RAM at every step.
    int blocks = 0;
};

constexpr int DRAW_CONTEXT = 4096, DRAW_CHANNELS = 128, DRAW_TOKENS = 1024; // width of the text's features; latent channels; longest prompt

// Hidden states of the prompt, [tokens][4096]
DeviceArray<half> read_prompt(const Weights & file, const std::vector<int> & tokens);
// Normalized latents, [side / 16 squared][128]
std::vector<float> draw_latents(const Weights & file, DeviceArray<half> prompt, int tokens, const DrawOptions & options);
Image decode_latents(const Weights & file, const std::vector<float> & latents, int side);

std::vector<int> prompt_tokens(const Tokenizer & tokenizer, const std::string & prompt); // in the encoder's chat template
