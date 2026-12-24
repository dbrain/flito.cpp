#pragma once
#include "attention.hpp"
#include "gpu.hpp"
#include "namespace_config.h"
#include "kernel_traits.h"
#include "utils.h"

// Tensor cores of the RTX 40 and later are twice as fast when they add up in half precision. Here they do so over one block of
// keys at a time, at most 128 products; the sums over blocks and the softmax stay in float.
namespace flash {
template <int Warps> using MmaShape = Layout<Shape<Int<Warps>, _1, _1>>;
template <int Warps> using MmaTile  = Tile<Int<16 * Warps>, _16, _16>;
template <int Warps> struct HalfSums : TiledMMA<MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>, MmaShape<Warps>, MmaTile<Warps>> {
    using Fast = TiledMMA<MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>, MmaShape<Warps>, MmaTile<Warps>>;
};
// Overloads FlashAttention's gemm (utils.h), so it has to come before the kernel. acc += A * B
template <bool A_in_regs = false, bool B_in_regs = false, class Acc, class RA, class RB, class SA, class SB, int Warps, class CopyA, class CopyB, class ThrA, class ThrB>
__forceinline__ __device__ void gemm(Acc & acc, RA & a, RB & b, SA const & in_a, SB const & in_b, HalfSums<Warps>, CopyA copy_a, CopyB copy_b, ThrA thr_a, ThrB thr_b) {
    Tensor to_a = thr_a.retile_D(a);
    Tensor to_b = thr_b.retile_D(b);
    Tensor part = make_tensor<cutlass::half_t>(shape(acc));
    clear(part);
    #pragma unroll
    for (int i = 0; i < size<2>(a); i++) {
        if (!A_in_regs) cute::copy(copy_a, in_a(_, _, i), to_a(_, _, i));
        if (!B_in_regs) cute::copy(copy_b, in_b(_, _, i), to_b(_, _, i));
        cute::gemm(typename HalfSums<Warps>::Fast {}, a(_, _, i), b(_, _, i), part);
    }
    #pragma unroll
    for (int i = 0; i < size(acc); i++) acc(i) += (float) part(i);
}
} // namespace flash

#include "flash_fwd_launch_template.h"
#include <cmath>
#include <mutex>

template <int D, int M, int N, int Warps, bool Q_in_regs = false, bool Share = false> struct HalfSumTraits : Flash_fwd_kernel_traits<D, M, N, Warps, Q_in_regs, Share, cutlass::half_t> {
    using TiledMma = flash::HalfSums<Warps>;
};

template <int D, class Run> void attention(const AttentionArgs & a, cudaStream_t stream, Run run) {
    auto up = [](int n) { return (n + 127) / 128 * 128; };
    flash::Flash_fwd_params p {};
    p.q_ptr = a.q; p.k_ptr = a.k; p.v_ptr = a.v; p.o_ptr = a.out;
    p.q_row_stride = p.k_row_stride = p.v_row_stride = p.o_row_stride = a.heads * D;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = D;
    p.b = a.windows; p.h = p.h_k = a.heads; p.h_h_k_ratio = 1;
    p.d = p.d_rounded = D;
    p.seqlen_q = a.start ? a.longest : a.nq;
    p.seqlen_k = a.start ? a.longest : a.nk;
    p.seqlen_q_rounded = up(p.seqlen_q); p.seqlen_k_rounded = up(p.seqlen_k);
    p.total_q = a.nq;
    p.cu_seqlens_q = p.cu_seqlens_k = a.start;
    p.is_seqlens_k_cumulative = true;
    p.unpadded_lse = a.start != nullptr;
    p.softmax_lse_ptr = a.lse;
    p.scale_softmax = a.scale ? a.scale : 1.0f / std::sqrt((float) D);
    p.scale_softmax_log2 = p.scale_softmax * (float) M_LOG2E;
    p.p_dropout = 1.0f; p.p_dropout_in_uint8_t = 255; p.rp_dropout = 1.0f; p.scale_softmax_rp_dropout = p.scale_softmax;
    p.window_size_left = p.window_size_right = -1;
    run(p, stream);
}
// Only the combinations used here: FlashAttention's own launcher compiles dozens.
template <class Traits> void run_kernel(const flash::Flash_fwd_params & p, cudaStream_t s) {
    const bool even = !p.cu_seqlens_q && p.seqlen_q % Traits::kBlockM == 0 && p.seqlen_k % Traits::kBlockN == 0;
    const auto kernel = even ? flash::flash_fwd_kernel<Traits, false, false, false, false, true,  true, false, false>
                             : flash::flash_fwd_kernel<Traits, false, false, false, false, false, true, false, false>;
    static std::once_flag ready[2];
    std::call_once(ready[even], [&] { CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemSize)); });
    const dim3 grid((p.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM, p.b, p.h);
    kernel<<<grid, dim3(Traits::kNThreads), Traits::kSmemSize, s>>>(p);
}
