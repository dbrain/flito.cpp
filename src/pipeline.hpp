// Image in, finished model out, or any one step of that. What the command line and the server both run.
#pragma once
#include "gltf.hpp"
#include "humanoid.hpp"
#include "motion.hpp"
#include "networks.hpp"
#include "parts.hpp"
#include <optional>

struct Models { const Weights * shape = nullptr, * matte = nullptr, * rig = nullptr, * motion = nullptr; }; // those the job needs

struct PipelineOptions {
    int steps = 4;
    uint64_t seed = 42;
    int faces = 21000;
    std::vector<int> lods; // more models of the same object, with these many faces
    bool fill = true;
    bool cut_again = false; // matting even if the image has transparency
    bool drawing = false;   // the image is a drawing on paper: matting with cut_drawing, which needs no model
    bool textured = true;   // else only the shape: no colours, no unwrap
    bool rig = false;       // a skeleton and skinning weights
    uint64_t rig_seed = 42;
    std::vector<Part> parts; // what the skeleton should have; with these it is made up to RIG_TRIES times and the best one kept
    static constexpr int RIG_TRIES = 6;
    std::optional<float> facing; // the way it looks in the image, as Anatomy::heading; what the shape says decides the rest
    bool humanoid = true;    // a body that stands on two legs gets Mixamo's bones and a T-pose, see humanoid.hpp
    bool as_pictured = false; // the model looks where the picture shows it, along +x for the viewer's side, instead of along +z
    bool limbless = false;  // a snake or a worm: gets a plain chain of bones and is laid on the ground. A rig mostly notices by itself
    std::vector<Prompt> animations; // each becomes a clip of the model; needs the rig
    MotionOptions motion;
    TextureOptions texture;
    bool held = false;       // something to hold, such as a sword: in one piece, without a skeleton, with a node "Grip" (grip.hpp)
    bool hold_poses = false; // clips "Hold Right" and "Hold Left" for the arms of a character
    std::string untextured; // also write the full mesh to this .glb
};
struct ClipReport { std::string name; float seconds; bool loops, still; }; // still: hardly moves, even after more tries
struct PipelineReport { std::string text; double seconds = 0, peak_gib = 0; std::vector<int> faces; Skeleton skeleton; Anatomy anatomy; float heading = 0; int rig_tries = 0; bool matted = false; Image cutout; std::string not_animated; std::vector<ClipReport> clips; std::vector<Grip> grips; bool humanoid = false; std::vector<std::string> added; bool arms_kept = false; }; // humanoid: it has Mixamo's bones, of which these were added. cutout: the image after matting, if there was any; not_animated: why the clips are missing

// The model, then one per entry of options.lods. An image without transparency goes through matting first.
std::vector<Gltf> image_to_model(const Models & models, VramMeter & meter, const Image & image, const PipelineOptions & options, PipelineReport * report = nullptr);

// Rigs and animates a model that already exists. Uses 'rig', 'rig_seed', 'parts', 'animations' and 'motion', 'hold_poses' of the options.
void move_model(const Models & models, VramMeter & meter, Gltf & model, Front front, const PipelineOptions & options, PipelineReport * report = nullptr);
