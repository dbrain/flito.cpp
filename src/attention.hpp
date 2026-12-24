// FlashAttention 2 kernels: half inputs on tensor cores, float32 accumulation.
#pragma once
#include <cuda_runtime.h>

struct AttentionArgs {
    void * q, * k, * v; // half [rows][heads][head_dim]
    void * out;         // half, like q; may be q itself: a block reads its own rows of q once, before writing them
    int heads, nq, nk;
    // Windows: rows start[i] .. start[i + 1] only see each other. q and k then have the same rows. null: one sequence.
    int * start = nullptr;
    int windows = 1, longest = 0;
    float * lse;        // scratch, [heads * nq]
    float scale = 0;    // of q * k; 0: 1 / sqrt(head_dim)
    bool normed = false; // q and k are normalized, so that q * k before scaling fits half precision
};
void attention_32(const AttentionArgs & a, cudaStream_t stream);
void attention_64(const AttentionArgs & a, cudaStream_t stream);
void attention_128(const AttentionArgs & a, cudaStream_t stream);
