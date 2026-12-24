// JPEG, 4:4:4, on all cores.
#pragma once
#include <cstdint>
#include <vector>

std::vector<uint8_t> encode_jpeg(const uint8_t * rgb, int width, int height, int quality); // interleaved rows
