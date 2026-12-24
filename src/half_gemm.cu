// cuBLAS adds up either in float, at half the speed the tensor cores of an RTX 40 or 50 can do, or all in half precision, which costs
// accuracy: the sums run over thousands of products. Here half precision only holds the sum of 64 products at a time. On an RTX 5060 Ti:
// float 49 TFLOPs, relative error of the result 3e-4 (that of storing it in half); this 65-70 and 3e-4; cuBLAS in half 88-92 and 2e-3.
#include "attention.cuh"
#include "half_gemm.hpp"

namespace half_sums {
constexpr int K = 64, STAGES = 2; // columns of x per step; steps in shared memory, one in use and one arriving

template <class T, class Out> __global__ void half_gemm_kernel(const cutlass::half_t * w, const cutlass::half_t * x, Out * out, int rows, int in, int cols, int stride) {
    constexpr int M = T::kBlockM, N = T::kBlockN;
    extern __shared__ char smem[];
    const int m = blockIdx.x * M, n = blockIdx.y * N, rows_left = rows - m, cols_left = cols - n;
    x += (int64_t) m * in; w += (int64_t) n * in; out += (int64_t) m * stride + n;

    cutlass::half_t * a = (cutlass::half_t *) smem, * b = a + STAGES * M * K;
    Tensor sA = make_tensor(make_smem_ptr(a), typename T::SmemLayoutQ {});
    Tensor sB = make_tensor(make_smem_ptr(b), typename T::SmemLayoutKV {});
    typename T::TiledMma mma;
    auto thr_mma = mma.get_thread_slice(threadIdx.x);
    Tensor rA = thr_mma.partition_fragment_A(sA);
    Tensor rB = thr_mma.partition_fragment_B(sB);
    Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<N>> {});
    clear(acc);

    typename T::GmemTiledCopyQKV load;
    auto thr_load = load.get_thread_slice(threadIdx.x);
    auto to_A = make_tiled_copy_A(typename T::SmemCopyAtom {}, mma);
    auto to_B = make_tiled_copy_B(typename T::SmemCopyAtom {}, mma);
    auto thr_A = to_A.get_thread_slice(threadIdx.x);
    auto thr_B = to_B.get_thread_slice(threadIdx.x);
    Tensor cA = thr_load.partition_S(make_identity_tensor(Shape<Int<M>, Int<K>> {}));
    Tensor cB = thr_load.partition_S(make_identity_tensor(Shape<Int<N>, Int<K>> {}));
    Tensor all = make_tensor<bool>(make_shape(size<2>(cA))); // not read: K divides the width
    auto fetch = [&](int k) {
        const int s = k % STAGES;
        Tensor gA = make_tensor(make_gmem_ptr(x + k * K), Shape<Int<M>, Int<K>> {}, make_stride(in, _1 {}));
        Tensor gB = make_tensor(make_gmem_ptr(w + k * K), Shape<Int<N>, Int<K>> {}, make_stride(in, _1 {}));
        Tensor dA = make_tensor(make_smem_ptr(a + s * M * K), typename T::SmemLayoutQ {});
        Tensor dB = make_tensor(make_smem_ptr(b + s * N * K), typename T::SmemLayoutKV {});
        Tensor tA = thr_load.partition_D(dA);
        Tensor tB = thr_load.partition_D(dB);
        flash::copy<false, true>(load, thr_load.partition_S(gA), tA, cA, all, rows_left);
        flash::copy<false, true>(load, thr_load.partition_S(gB), tB, cB, all, cols_left);
        cute::cp_async_fence();
    };
    const int pieces = in / K;
    fetch(0);
    if (pieces > 1) fetch(1); else cute::cp_async_fence();
    for (int k = 0; k < pieces; k++) {
        flash::cp_async_wait<STAGES - 1>();
        __syncthreads();
        const int s = k % STAGES;
        Tensor uA = make_tensor(make_smem_ptr(a + s * M * K), typename T::SmemLayoutQ {});
        Tensor uB = make_tensor(make_smem_ptr(b + s * N * K), typename T::SmemLayoutKV {});
        flash::gemm(acc, rA, rB, thr_A.partition_S(uA), thr_B.partition_S(uB), mma, to_A, to_B, thr_A, thr_B);
        __syncthreads();
        if (k + 2 < pieces) fetch(k + 2); else cute::cp_async_fence();
    }
    Tensor cC = thr_mma.partition_C(make_identity_tensor(Shape<Int<M>, Int<N>> {}));
    #pragma unroll
    for (int i = 0; i < size(acc); i++) {
        const int r = get<0>(cC(i)), c = get<1>(cC(i));
        if (r < rows_left && c < cols_left) out[(int64_t) r * stride + c] = Out(acc(i));
    }
}

template <class Out, class To> bool run(const half * w, const half * x, To * out, int rows, int in, int cols, int stride, cudaStream_t s) {
    using T = HalfSumTraits<K, 128, 64, 4>; // larger blocks and longer half sums are both slower
    if (in % K || in < K || (((size_t) w | (size_t) x) & 15)) return false;
    constexpr size_t memory = STAGES * (T::kBlockM + T::kBlockN) * K * 2;
    const auto kernel = half_gemm_kernel<T, Out>;
    static const bool ready = [&] { CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, memory)); return true; }();
    (void) ready;
    const dim3 grid((rows + T::kBlockM - 1) / T::kBlockM, (cols + T::kBlockN - 1) / T::kBlockN);
    kernel<<<grid, dim3(T::kNThreads), memory, s>>>((const cutlass::half_t *) w, (const cutlass::half_t *) x, (Out *) out, rows, in, cols, stride);
    return true;
}
} // namespace half_sums

bool half_gemm(const half * w, const half * x, half * out, int rows, int in, int cols, int stride, cudaStream_t s) { return half_sums::run<cutlass::half_t>(w, x, out, rows, in, cols, stride, s); }
bool half_gemm(const half * w, const half * x, float * out, int rows, int in, int cols, int stride, cudaStream_t s) { return half_sums::run<float>(w, x, out, rows, in, cols, stride, s); }
