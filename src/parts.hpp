// What moves on a model: finds the parts that a character sheet lists on the skeleton, names the bones after them and says
// how Paperworld should move them.
#pragma once
#include "model.hpp"

struct Part { std::string name, motion; int count; }; // motion: "spin", "swing", "flap", "bob" or "none"

struct MovingBone { // a bone that Paperworld turns
    int joint;
    std::string part, label, motion; // part: the sheet's own word, if it had one
    int instance = 0;                // which of the parts of that name
    float phase = 0, amount = 1;     // of its cycle, 0 to 1; how far it swings compared with a single joint
    std::array<float, 3> hinge {};   // decoder's coordinates; 0 = what is usual for that motion
    bool from_sheet = false;
};
struct Anatomy {
    std::vector<std::string> labels; // what each joint is, such as "Left Forearm"; "Bone" where nothing tells
    std::vector<std::string> names;  // the same made unique, for the file
    std::vector<char> sheet;         // joints of wings and fins, whose surface is far from the bone and still belongs to it
    std::vector<MovingBone> moving;
    std::vector<int> crawls;         // for snakes and worms: the joints of the body from head to tail
    float heading = 0;               // radians about the up axis from the photo's side to where the creature looks, counterclockwise
    int wanted = 0, found = 0;       // of the parts that a skeleton can show
    float score = 0;                 // for comparing skeletons of the same model
    bool good = true;                // another skeleton would hardly show more of the parts
};
// surface: some points of the model, to tell a head from a tail; may be empty. facing: its heading, give or take, if that is known.
Anatomy study(const Skeleton & s, const std::vector<Part> & parts, const std::vector<std::array<float, 3>> & surface, const float * facing = nullptr);
