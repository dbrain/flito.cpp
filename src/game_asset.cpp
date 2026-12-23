#include "game_asset.hpp"
#include <algorithm>
#include <cmath>

using nlohmann::json;

// The bones that move. hinge is in the finished model's space; phase says where in the cycle a bone is, for parts that take turns.
static json moving(const Anatomy & a, double turn) {
    json r = json::array();
    for (const MovingBone & m : a.moving) {
        json b = { {"part", m.part}, {"label", m.label}, {"instance", m.instance}, {"bone", a.names[m.joint]}, {"joint", m.joint}, {"motion", m.motion},
                   {"source", m.from_sheet ? "sheet" : "skeleton-shape"} };
        if (m.phase >= 0) b["phase"] = m.phase;
        if (m.amount != 1) b["amount"] = m.amount;
        const double x = m.hinge[0], y = m.hinge[2], z = -m.hinge[1];
        if (x || y || z) b["hinge"] = { x * std::cos(turn) + z * std::sin(turn), y, z * std::cos(turn) - x * std::sin(turn) };
        r.push_back(std::move(b));
    }
    return r;
}

json make_game_assets(std::vector<Gltf> & models, const Anatomy * anatomy, float heading, const std::vector<Grip> & grips) {
    const char * CONTRACT = "paperworld-game-asset-v1", * ROOT = "GeneratedAssetRoot";
    const json & first = models.at(0).doc, & box = first["accessors"][first["meshes"][0]["primitives"][0]["attributes"]["POSITION"].get<int>()];
    const auto lo = box["min"].get<std::array<double, 3>>(), hi = box["max"].get<std::array<double, 3>>();
    // Turned about y so that the way it looks, +x if heading is 0, becomes -z
    const double turn = M_PI / 2 - heading;
    std::array<double, 3> low { 1e30, 1e30, 1e30 }, high { -1e30, -1e30, -1e30 }, centre, size;
    for (const auto & v : surface(models[0], Front::X).vertices) {
        const double x = v[0], y = v[2], z = -v[1];
        const std::array<double, 3> p { x * std::cos(turn) + z * std::sin(turn), y, z * std::cos(turn) - x * std::sin(turn) };
        for (int a = 0; a < 3; a++) { low[a] = std::min(low[a], p[a]); high[a] = std::max(high[a], p[a]); }
    }
    for (int a = 0; a < 3; a++) { centre[a] = (low[a] + high[a]) / 2; size[a] = high[a] - low[a]; }
    const double scale = 1 / std::max({ size[0], size[1], size[2], 1e-8 });
    const std::array<double, 3> sides { size[0] * scale, size[1] * scale, size[2] * scale }, half { sides[0] / 2, sides[1] / 2, sides[2] / 2 };
    json rig = { {"present", false}, {"animation_policy", "none"} };
    if (anatomy) {
        const json parts = moving(*anatomy, turn);
        rig = { {"present", true}, {"version", "named-bones-v1"}, {"bone_name_pattern", "<what it is>[ <number>]"}, {"bone_names", anatomy->names}, {"semantic_profile", parts.empty() ? "none" : anatomy->found ? "sheet-parts-v1" : "limbs-by-shape-v1"},
                {"animation_policy", "procedural_or_retargeted_only"}, {"max_influences", 4}, {"weights", "normalised"}, {"semantic_mappings", parts}, {"motion_recipes", parts} };
    }
    json hold;
    if (!anatomy) for (const Grip & g : grips) hold = { {"node", g.name}, {"handle_radius", g.radius * scale}, {"reach", g.reach * scale} };
    if (anatomy) {
        rig["grips"] = json::array();
        for (const Grip & g : grips) rig["grips"].push_back({ {"node", g.name}, {"bone", anatomy->names[g.joint]}, {"side", g.name == "Grip Left" ? "left" : "right"} });
    }
    const std::array<double, 3> move { -scale * centre[0], -scale * centre[1], -scale * centre[2] };
    for (Gltf & g : models) {
        json & scene = g.doc["scenes"][0];
        json root = { {"name", ROOT}, {"translation", move}, {"rotation", { 0.0, std::sin(turn / 2), 0.0, std::cos(turn / 2) }}, {"scale", { scale, scale, scale }}, {"children", scene["nodes"]},
                      {"extras", { {"asset_contract", CONTRACT}, {"coordinate_system", "glTF-2.0-right-handed-y-up"}, {"forward_axis", "-Z"}, {"unit", "metre"}, {"normalization", "largest_source_aabb_dimension_is_one"} }} };
        g.doc["nodes"].push_back(std::move(root));
        scene["nodes"] = json::array({ g.doc["nodes"].size() - 1 });
        g.doc["asset"]["extras"]["paperworld_asset"] = { {"contract", CONTRACT}, {"rig", rig} };
    }
    json manifest = { {"contract", CONTRACT}, {"format", "glTF-2.0-GLB"}, {"root_node", ROOT}, {"coordinate_system", { {"up", "+Y"}, {"forward", "-Z"}, {"unit", "metre"} }},
             {"normalization", { {"source_aabb_min", lo}, {"source_aabb_max", hi}, {"source_aabb_center", centre}, {"root_translation", move}, {"root_uniform_scale", scale}, {"normalized_aabb_dimensions", sides} }},
             {"rig", rig}, {"collision_hint", { {"kind", "aabb"}, {"center", { 0.0, 0.0, 0.0 }}, {"half_extents", half}, {"status", "suggested_unvalidated"} }},
             {"lod", { {"embedded", false}, {"policy", "ship separate plain GLBs selected by application distance"}, {"extensions", "none"} }}, {"portable_extensions", json::array()} };
    if (!hold.is_null()) manifest["hold"] = hold;
    return manifest;
}
