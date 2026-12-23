// UniMate: a text prompt -> two seconds of motion for any skeleton of 5 to 64 joints.
#pragma once
#include "gpu_weights.hpp"
#include "model.hpp"

// What each joint is, such as "Left Forearm", from the shape of the skeleton alone; "Bone" where that does not tell.
std::vector<std::string> label_joints(const Skeleton & s);

// The network's view of a skeleton, in its frame: x to the character's left, y up, z forward, 2 units from tip to tip.
struct MotionSkeleton {
    std::vector<std::array<float, 3>> rest;
    std::vector<int> parents;       // the root's is -1
    std::vector<std::string> labels;
    float scale = 1;                // decoder units * scale = these
    std::array<float, 3> origin {}; // subtracted before scaling
};
MotionSkeleton motion_skeleton(const Skeleton & s, const std::vector<std::string> & labels);

struct MotionOptions {
    int steps = 12;     // of the solver, one evaluation each
    float guidance = 3; // how closely the prompt is followed
    uint64_t seed = 42;
};
constexpr int MOTION_CHANNELS = 12; // position 3, rotation 6, velocity 3

class MotionNet { // keeps its weights on the GPU while it exists
public:
    MotionNet(const Weights & file, const MotionSkeleton & skeleton);
    ~MotionNet();
    // Normalized features [frames][joints][12]. noise: the same shape.
    std::vector<float> sample(const std::vector<float> & caption, std::vector<float> noise, int steps, float guidance);
    std::vector<float> velocity(const std::vector<float> & caption, const std::vector<float> & x, float t, float guidance); // one evaluation
    int frames() const;
private:
    struct State;
    std::unique_ptr<State> s_;
};
std::vector<std::vector<float>> encode_prompts(const Weights & file, const std::vector<std::string> & prompts); // flan-t5, averaged over the tokens
std::vector<int> tokenize(const Weights & file, const std::string & text);

Animation decode_motion(const Weights & file, const MotionSkeleton & s, const std::vector<float> & features, const std::string & name);
struct Prompt { std::string name, text; };

// How far a hand has to turn about its forearm for the clips to fit it: 0 if the thumb already is where they expect it.
struct HandTurn { int hand, forearm; std::array<float, 3> axis; float angle; };
std::vector<HandTurn> hand_turns(const Skeleton & s, const std::vector<std::string> & labels, float heading, const std::vector<std::array<float, 3>> & surface);
void turn_hands(Animation & a, const std::vector<HandTurn> & turns); // also keeps the wrists from bending too far
struct CannotAnimate : std::runtime_error { using std::runtime_error::runtime_error; }; // too few joints, such as a truck's, or too many
std::vector<Animation> animate(const Weights & file, const Skeleton & skeleton, const std::vector<std::string> & labels, float heading,
                               const std::vector<Prompt> & prompts, const MotionOptions & options); // heading: see parts.hpp
