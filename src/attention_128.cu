#include "attention.cuh"
void attention_128(const AttentionArgs & a, cudaStream_t stream) {
    attention<128>(a, stream, [&](flash::Flash_fwd_params & p, cudaStream_t s) {
        if (a.normed && gpu_likes_half_sums()) run_kernel<HalfSumTraits<128, 128, 32, 4>>(p, s);
        else run_kernel<Flash_fwd_kernel_traits<128, 128, 32, 4, false, false, cutlass::half_t>>(p, s);
    });
}
