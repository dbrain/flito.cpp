// Stand-ins for the three PyTorch headers FlashAttention includes. Only its forward pass without dropout is used here.
#pragma once
#include <cstdint>
namespace at {
struct PhiloxCudaState {
    uint64_t seed = 0, offset = 0;
};
}
