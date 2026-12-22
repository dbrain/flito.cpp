// RigAnything: a skeleton and skinning weights for any closed mesh.
#pragma once
#include "gpu_weights.hpp"
#include "model.hpp"

struct RigCloud { std::vector<std::array<float, 3>> points, normals; }; // in the network's box: centre 0, largest coordinate 1
struct RigNoise { std::vector<float> v; explicit RigNoise(uint64_t seed); }; // [joints][steps + 1][3]

struct RigResult {
    std::vector<std::array<float, 3>> joints; // like the cloud
    std::vector<int> parents;                 // the root is its own parent
    std::vector<float> logits;                // [vertices][joints], before the softmax
    std::vector<float> tokens;                // [joints + 1][dim], only if asked for
};
// cloud: 1024 surface points, from which the skeleton is made. vertices: the points that get skinning weights, in random order.
// Skeleton from the first model, skinning weights for all of them.
struct Rigged { Skeleton skeleton; std::vector<Skin> skins; };
Rigged rig_models(const Weights & file, const std::vector<LowPoly> & models, uint64_t seed);

RigResult run_rig(const Weights & file, const RigCloud & cloud, const RigCloud & vertices, const RigNoise & noise, bool keep_tokens = false);
