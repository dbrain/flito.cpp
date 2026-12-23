// Where a thing is held and where a hand holds it. Both are nodes with the same axes, so laying one over the other puts the thing
// into the hand: +y runs along the handle to the business end and out of the fist at the thumb, -z is where the thing points or
// cuts and where the fingers point, both at right angles.
#pragma once
#include "motion.hpp"

struct Grip {
    std::string name;
    int joint = -1; // that it moves with; -1: none, the whole model is one piece
    std::array<float, 3> at, up, ahead; // decoder's coordinates; up is +y and ahead is -z
    float radius = 0, reach = 0;        // of a held thing: how thick the handle is, and how far the business end is from the hand
};
std::vector<Grip> hand_grips(const std::vector<Hand> & hands);
// heading: where the business end is, as Anatomy::heading. Reads the outline as seen from the side.
Grip handle(const Mesh & thing, float heading);
// One arm holding something out in front with closed fingers, for each hand: "Hold Right", "Hold Left".
std::vector<Animation> hold_poses(const Skeleton & s, const std::vector<std::string> & labels, float heading, const std::vector<Hand> & hands);
