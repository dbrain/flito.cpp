#include "game_asset.hpp"
#include "motion.hpp"
#include <algorithm>

using nlohmann::json;

static json limbs(const Skeleton & s) { // the first bone of each: Paperworld swings those
    const std::vector<std::string> label = label_joints(s);
    auto sided = [&](int j) { return !label[j].compare(0, 5, "Left ") || !label[j].compare(0, 6, "Right "); };
    auto has = [&](int j, const char * w) { return label[j].find(w) != std::string::npos; };
    json r = json::array();
    std::vector<std::string> seen;
    for (int j = 0; j < (int) label.size(); j++) {
        const int p = s.parents[j];
        std::string part;
        if (sided(j)) {
            if (has(j, "Shoulder") || (p != j && sided(p) && !has(p, "Shoulder"))) continue;
            part = has(j, "Arm") ? "arms" : has(j, "Wing") ? "wings" : "legs";
        } else if (label[j] == "Head" && (p == j || label[p] != "Head")) part = "head";
        else if (label[j] == "Tail" && (p == j || label[p] != "Tail")) part = "tail";
        else continue;
        r.push_back({ {"part", part}, {"label", label[j]}, {"instance", std::count(seen.begin(), seen.end(), part)}, {"bone", "Bone_" + std::to_string(j)}, {"joint", j},
                      {"motion", part == "head" ? "bob" : part == "wings" ? "flap" : "swing"}, {"source", "skeleton-shape"} });
        seen.push_back(part);
    }
    return r;
}

json make_game_assets(std::vector<Gltf> & models, const Skeleton * skeleton) {
    const char * CONTRACT = "paperworld-game-asset-v1", * ROOT = "GeneratedAssetRoot";
    const json & first = models.at(0).doc, & box = first["accessors"][first["meshes"][0]["primitives"][0]["attributes"]["POSITION"].get<int>()];
    const auto lo = box["min"].get<std::array<double, 3>>(), hi = box["max"].get<std::array<double, 3>>();
    std::array<double, 3> centre, size;
    for (int a = 0; a < 3; a++) { centre[a] = (lo[a] + hi[a]) / 2; size[a] = hi[a] - lo[a]; }
    const double scale = 1 / std::max({ size[0], size[1], size[2], 1e-8 });
    const std::array<double, 3> sides { size[2] * scale, size[1] * scale, size[0] * scale }, half { sides[0] / 2, sides[1] / 2, sides[2] / 2 };
    json rig = { {"present", false}, {"animation_policy", "none"} };
    if (skeleton) {
        const json parts = limbs(*skeleton);
        rig = { {"present", true}, {"version", "generic-index-v1"}, {"bone_name_pattern", "Bone_<joint_index>"}, {"semantic_profile", parts.empty() ? "none" : "limbs-by-shape-v1"},
                {"animation_policy", "procedural_or_retargeted_only"}, {"max_influences", 4}, {"weights", "normalised"}, {"semantic_mappings", parts}, {"motion_recipes", parts} };
    }
    // A quarter turn about y takes our front, +x, to -z.
    const double h = std::sqrt(0.5);
    const std::array<double, 3> move { -scale * centre[2], -scale * centre[1], scale * centre[0] };
    for (Gltf & g : models) {
        json & scene = g.doc["scenes"][0];
        json root = { {"name", ROOT}, {"translation", move}, {"rotation", { 0.0, h, 0.0, h }}, {"scale", { scale, scale, scale }}, {"children", scene["nodes"]},
                      {"extras", { {"asset_contract", CONTRACT}, {"coordinate_system", "glTF-2.0-right-handed-y-up"}, {"forward_axis", "-Z"}, {"unit", "metre"}, {"normalization", "largest_source_aabb_dimension_is_one"} }} };
        g.doc["nodes"].push_back(std::move(root));
        scene["nodes"] = json::array({ g.doc["nodes"].size() - 1 });
        g.doc["asset"]["extras"]["paperworld_asset"] = { {"contract", CONTRACT}, {"rig", rig} };
    }
    return { {"contract", CONTRACT}, {"format", "glTF-2.0-GLB"}, {"root_node", ROOT}, {"coordinate_system", { {"up", "+Y"}, {"forward", "-Z"}, {"unit", "metre"} }},
             {"normalization", { {"source_aabb_min", lo}, {"source_aabb_max", hi}, {"source_aabb_center", centre}, {"root_translation", move}, {"root_uniform_scale", scale}, {"normalized_aabb_dimensions", sides} }},
             {"rig", rig}, {"collision_hint", { {"kind", "aabb"}, {"center", { 0.0, 0.0, 0.0 }}, {"half_extents", half}, {"status", "suggested_unvalidated"} }},
             {"lod", { {"embedded", false}, {"policy", "ship separate plain GLBs selected by application distance"}, {"extensions", "none"} }}, {"portable_extensions", json::array()} };
}
