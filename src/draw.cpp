#include "draw.hpp"
#include <map>

static const std::map<std::string, const char *> POSES = {
    { "any",      "the complete subject shown once, in a calm natural pose, seen from a three-quarter angle that shows its full length and shape" },
    { "person",   "full body character reference, standing upright in a relaxed A-pose, facing the camera, both arms straight and held out diagonally away from the body, "
                  "hands open and empty, palms facing the camera, all fingers straight and spread wide apart, legs straight and apart, clear space between arms and torso and between the legs" },
    { "animal",   "full body creature reference, standing in a calm neutral pose, the whole body seen from the side at a slight angle, every limb straight, apart from the others and clearly visible" },
    { "limbless", "a stout thick-bodied figure of it, the complete body from the head at the left to the tail at the right, evenly thick, in two gentle S-shaped bends, no coils and no loops, seen from the side and slightly above" },
    { "object",   "the complete object, upright, seen from a three-quarter angle that shows its full length and shape" },
    { "vehicle",  "the complete vehicle seen exactly from the side in a level profile view, its front end pointing to the right, at rest and level, every part still and sharply defined, only the vehicle itself" },
    { "building", "the complete structure standing alone, from its base to its very top, seen from a distance at a slight angle" },
    { "none",     "" },
};
static const char * PLAIN = "the entire subject inside the frame from top to bottom with a wide empty margin all around, a single subject, plain flat light grey studio background, "
                            "completely empty and uniform, soft even lighting, crisp outline";

bool is_pose(const std::string & kind) { return POSES.count(kind) != 0; }
std::string posed_prompt(const std::string & prompt, const std::string & kind) { return kind == "none" ? prompt : prompt + ", " + POSES.at(kind) + ", " + PLAIN; }

std::vector<int> prompt_tokens(const Tokenizer & t, const std::string & prompt) {
    std::vector<int> r { t.special("<|im_start|>") };
    auto add = [&](const std::string & text) { const std::vector<int> v = t.encode(text); r.insert(r.end(), v.begin(), v.end()); };
    add("user\n");
    add(prompt);
    r.push_back(t.special("<|im_end|>"));
    add("\n");
    r.push_back(t.special("<|im_start|>"));
    add("assistant\n");
    r.push_back(t.special("<think>"));
    add("\n");
    return r;
}

Image Drawer::draw(VramMeter & meter, const std::string & prompt, const DrawOptions & o) {
    std::vector<int> tokens = prompt_tokens(tokenizer_, prompt);
    keep_gpu_pool();
    DeviceArray<half> text;
    if (tokens != tokens_) {
        Stage s(meter, "read prompt");
        tokens_.clear();
        text = read_prompt(file_, tokens);
        text_.resize(text.n);
        text.download(text_.data());
        tokens_ = std::move(tokens);
        trim_gpu_pool();
    } else {
        text = DeviceArray<half>(text_.size());
        text.upload(text_.data());
    }
    std::vector<float> latents;
    { Stage s(meter, "draw"); latents = draw_latents(file_, std::move(text), (int) tokens_.size(), o); trim_gpu_pool(); }
    Stage s(meter, "decode");
    Image r = decode_latents(file_, latents, o.side);
    trim_gpu_pool();
    return r;
}
