// Image in, finished model out. What the command line and the server both run.
#pragma once
#include "model.hpp"
#include "motion.hpp"
#include "networks.hpp"

struct Models { const Weights * shape = nullptr, * matte = nullptr, * rig = nullptr, * motion = nullptr; }; // only 'shape' is always needed

struct PipelineOptions {
    int steps = 4;
    uint64_t seed = 42;
    int faces = 21000;
    std::vector<int> lods; // more models of the same object, with these many faces
    bool fill = true;
    bool cut_again = false; // matting even if the image has transparency
    bool rig = false;      // a skeleton and skinning weights
    uint64_t rig_seed = 42;
    std::vector<Prompt> animations; // each becomes a clip of the model; needs the rig
    MotionOptions motion;
    TextureOptions texture;
    std::string untextured; // also write the full mesh to this .glb
};
struct PipelineReport { std::string text; double seconds = 0, peak_gib = 0; std::vector<int> faces; int joints = 0; bool matted = false; Image cutout; }; // cutout: the image after matting, if there was any

// The model, then one per entry of options.lods, each a complete .glb.
std::vector<std::vector<uint8_t>> image_to_glb(const Models & models, VramMeter & meter, const Image & image, const PipelineOptions & options,
                                  PipelineReport * report = nullptr); // an image without transparency goes through matting first
