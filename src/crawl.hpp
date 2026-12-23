// Snakes and worms: the animation network leaves them nearly still, so their clips are computed.
#pragma once
#include "motion.hpp"
#include <optional>

using Turn = std::array<std::array<float, 3>, 3>; // a rotation, by rows
std::array<float, 3> operator*(const Turn & t, const std::array<float, 3> & v);

// Pictures show such a body from above, and the model comes out tilted by that much. The turn that lays a flat curve on the ground;
// none if the body lies already, or is not flat.
std::optional<Turn> lay_flat(const std::vector<std::array<float, 3>> & surface);
Skeleton turned(const Skeleton & s, const Turn & t);

// A body without limbs is a tube, so its bones can be read off the shape, evenly spaced from one end to the other. The rig network
// often leaves parts of a coiled one without any.
struct Tube {
    Skeleton skeleton;                         // a chain; the first joint is the root
    std::vector<float> place;                  // of each joint: how far along the body
    std::vector<std::array<float, 3>> surface; // and the same for the surface
    std::vector<float> along;
    void turn_round();                         // the other end becomes the first
    std::vector<Skin> skins(const std::vector<const Mesh *> & models) const;
};
std::optional<Tube> tube(const Mesh & model); // none if it touches itself, or is no tube

// line: the joints from head to tail. heading: where it goes, as Anatomy::heading. The prompt picks one of three motions: travelling
// along its own winding track, a strike, or else resting with the head up. All are on the ground and repeat without a jump.
// lay: applied to skeleton and surface already; the clips include it, for a model that is still tilted. floor: the lowest point of that model.
std::vector<Animation> crawl(const Skeleton & s, const std::vector<int> & line, float heading, const std::vector<std::array<float, 3>> & surface,
                             const std::vector<Prompt> & prompts, const Turn & lay, float floor);
