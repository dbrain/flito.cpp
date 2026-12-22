// RGBA cut-out -> the 518 x 518 conditioning image, as FLiTo's demo prepares it, and the same crop at full size.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

constexpr int IMAGE_SIZE = 518;

struct Image { int width = 0, height = 0; std::vector<unsigned char> rgba; };
bool is_opaque(const Image & image); // no transparent pixel: nothing is cut out yet
Image load_image(const std::string & path);
Image decode_image(const void * bytes, size_t n);
std::vector<uint8_t> encode_png(const Image & image);

// [4][518][518] straight RGBA in [0, 1], the object centered and spanning 0.8 of the side.
std::vector<float> prepare_rgba(const Image & image);

// The same square crop in the photo's own resolution, or a whole fraction of it so that side <= most. Premultiplied RGBA8.
struct Photo { int side = 0; std::vector<uint8_t> rgba; };
Photo prepare_photo(const Image & image, int most = 2048);
