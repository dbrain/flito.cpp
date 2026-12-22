#include "attention.cuh"
void attention_32(const AttentionArgs & a, cudaStream_t stream) {
    attention<32>(a, stream, [](flash::Flash_fwd_params & p, cudaStream_t s) { flash::run_mha_fwd_hdim32<cutlass::half_t, false>(p, s); });
}
