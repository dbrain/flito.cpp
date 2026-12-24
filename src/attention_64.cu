#include "attention.cuh"
// FlashAttention's own choice for 64 is 128 x 128 blocks. With the generator's 9662 tokens, 128 x 64 with the values kept in
// registers takes 12.8 instead of 13.9 ms on an RTX 3060, and 9.2 instead of 9.9 ms with half sums on an RTX 5060 Ti.
void attention_64(const AttentionArgs & a, cudaStream_t stream) {
    attention<64>(a, stream, [&](flash::Flash_fwd_params & p, cudaStream_t s) {
        if (a.normed && gpu_likes_half_sums()) run_kernel<HalfSumTraits<64, 128, 64, 4, true, true>>(p, s);
        else run_kernel<Flash_fwd_kernel_traits<64, 128, 64, 4, true, true, cutlass::half_t>>(p, s);
    });
}
