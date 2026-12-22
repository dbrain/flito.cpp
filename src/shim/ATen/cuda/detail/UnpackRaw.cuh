#pragma once
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <tuple>
namespace at::cuda::philox {
__host__ __device__ inline std::tuple<uint64_t, uint64_t> unpack(at::PhiloxCudaState s) { return std::make_tuple(s.seed, s.offset); }
}
