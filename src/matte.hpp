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

struct MatteOptions {
    bool invert = false;      // keep the background instead
    float sensitivity = 1;    // less drops what the network is unsure about, (0, 1]
    int offset = 0, blur = 0; // pixels: grows the mask, or shrinks it if negative; then softens it
    bool refine = true;       // remove the background's colour from half-transparent pixels
    enum class Result { Cutout, Color, Mask } result = Result::Cutout; // transparent, on `color`, or the mask itself in grey
    unsigned char color[3] = {};
};
// The networks see 1024 x 1024 whatever the image's size, so only time and RAM grow with it.
void cut_out(const Weights & file, Image & image, const MatteOptions & options = {});
// For a drawing on paper, without a network: takes away the paper around it but keeps what the outlines enclose, which the networks
// drop as background. Evens out the light on the paper and makes thin lines sturdier.
void cut_drawing(Image & image, const MatteOptions & options = {});
