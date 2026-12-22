#include "attention.cuh"
void attention_128(const AttentionArgs & a, cudaStream_t stream) {
    attention<128>(a, stream, [](flash::Flash_fwd_params & p, cudaStream_t s) { flash::run_mha_fwd_hdim128<cutlass::half_t, false>(p, s); });
}
