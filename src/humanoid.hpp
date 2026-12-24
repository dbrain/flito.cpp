// Two-legged bodies as Mixamo has them, which is what game engines and animation tools look for: its bone names and axes, no bone
// missing, and the model standing upright in a T-pose with the palms down. Clips made for such skeletons then fit.
#pragma once
#include "motion.hpp"
#include <optional>

struct Humanoid {
    using V3 = std::array<float, 3>;
    using Axes = std::array<V3, 3>;            // directions of x, y and z
    Skeleton skeleton;                         // looks along +x, stands on z = 0
    std::vector<std::string> names, labels;    // of its joints: "mixamorig:LeftArm", and "Left Upper Arm" as in parts.hpp
    std::vector<Axes> axes;                    // all 0 for a bone that Mixamo does not know, such as a tail's
    std::vector<int> joint;                    // for each joint of the skeleton it was made from: the one that has its surface now
    std::vector<Axes> turn;                    // for each of those joints: its surface at p goes to turn * (p - from) + to
    std::vector<V3> from, to;
    std::vector<std::string> added;            // bones that were missing. They hold no surface
    float webs = 0;                            // share of the surface that a T-pose stretches between arms and body
    bool arms_kept = false;                    // too much of it, so the arms are where they were

    // Where a point of the surface goes. direction: of a normal, say
    V3 moved(const std::array<uint16_t, 4> & joints, const std::array<float, 4> & weights, const V3 & p, bool direction = false) const;
    Skin moved(const Skin & skin) const;       // for the new joints
};
// How well a skeleton shows such a body: 0 not at all, 1 with both sides alike.
// surface: marks down arms outside of it; may be empty.
float likeness(const Skeleton & s, const std::vector<std::string> & labels, const std::vector<std::array<float, 3>> & surface = {});
// A long robe or gown hides the legs, and the rig network then makes none. This puts them in, if there are two arms and a head above;
// the surface below the hips is shared out between them. skins: of these surfaces.
bool give_legs(Skeleton & s, std::vector<std::string> & labels, std::vector<std::string> & names, const std::vector<const std::vector<std::array<float, 3>> *> & surfaces, std::vector<Skin> & skins);
// None if the body does not stand on two legs with two arms. skin: of the surface. heading: where it looks, give or take.
std::optional<Humanoid> humanoid(const Skeleton & s, const std::vector<std::string> & labels, const std::vector<std::string> & names, float heading,
                                 const Mesh & model, const Skin & skin);
