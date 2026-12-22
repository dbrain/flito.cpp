#include "attention.cuh"
// FlashAttention's own choice for 64 is 128 x 128 blocks. On the RTX 3060, with the generator's 9662 tokens, 128 x 64 with the
// values kept in registers takes 12.8 instead of 13.9 ms.
void attention_64(const AttentionArgs & a, cudaStream_t stream) {
    attention<64>(a, stream, [](flash::Flash_fwd_params & p, cudaStream_t s) {
        flash::run_flash_fwd<::Flash_fwd_kernel_traits<64, 128, 64, 4, /*Share_Q_K_smem=*/true, /*Force_double_buffer=*/false, cutlass::half_t>, false, false>(p, s);
    });
}
