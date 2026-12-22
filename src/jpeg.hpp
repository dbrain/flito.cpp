// JPEG on the GPU (nvJPEG), 4:4:4.
#pragma once
#include "gpu.hpp"
#include <cstdint>
#include <future>
#include <memory>
#include <vector>

class JpegEncoder { // sets nvJPEG up in the background; its buffers go away with it
public:
    JpegEncoder();
    ~JpegEncoder();
    std::vector<uint8_t> encode(const uint8_t * rgb, int width, int height, int quality); // rgb: device, interleaved
private:
    struct State;
    std::future<std::unique_ptr<State>> starting_;
    std::unique_ptr<State> state_;
};
