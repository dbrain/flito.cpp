#pragma once
#include "attention.hpp"
#include "namespace_config.h"
#include "flash_fwd_launch_template.h"
#include <cmath>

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
