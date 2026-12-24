// Ported from RigAnything, https://github.com/Isabella98Liu/RigAnything, Copyright (c) 2025, Adobe Inc. and its licensors. All rights
// reserved. This file is under the Adobe Research License, licenses/RigAnything.txt: noncommercial research purposes only.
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
struct Welded;
struct Rig { // what the network makes of a model
    Skeleton skeleton;
    std::shared_ptr<const Welded> model;
    std::vector<int> scored;   // some of the model's vertices
    std::vector<float> scores; // [scored][joints]
};
Rig make_rig(const Weights & file, const Mesh & model, uint64_t seed);
// The rest needs no GPU: skinning weights for the vertices of that model, or of others of the same shape.
// labels: what each joint is, see parts.hpp.
std::vector<Skin> make_skins(const Rig & rig, const std::vector<std::string> & labels, const std::vector<const Mesh *> & models);

RigResult run_rig(const Weights & file, const RigCloud & cloud, const RigCloud & vertices, const RigNoise & noise, bool keep_tokens = false);
