// Cuts the object out of a photo. Two networks can do it, and the GGUF says which it holds:
//   RMBG-2.0, a BiRefNet with a Swin-L encoder, and BEN3, a DPT head on DINOv3.
#pragma once
#include "image.hpp"
#include "weights.hpp"
#include <vector>

constexpr int MATTE_SIZE = 1024;

// rgb: [1024][1024][3], normalized as for ImageNet. Returns how much of each pixel is the object, [1024][1024] in [0, 1].
std::vector<float> matte_mask(const Weights & file, const std::vector<float> & rgb);
std::vector<float> rmbg_mask(const Weights & file, const std::vector<float> & rgb);
std::vector<float> ben3_mask(const Weights & file, const std::vector<float> & rgb);
std::string matte_name(const Weights & file); // "rmbg" or "ben3"

// Fills the image's transparency, and removes the background's colour from half-transparent pixels.
void cut_out(const Weights & file, Image & image);
