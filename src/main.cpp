// flito: image -> textured model, with a skeleton and animations if asked for, or any one of these steps.
#include "pipeline.hpp"
#include "draw.hpp"
#include "generator.hpp"
#include "matte.hpp"
#include <fstream>

static const char * USAGE =
    "usage: flito --model X.gguf --image photo.png --out model.glb [--matte MATTE.gguf] [--rig RIG.gguf] [--motion MOTION.gguf --animate NAME=PROMPT]...\n"
    "       flito --draw MOSS.gguf --prompt TEXT ... in place of --image, here and below; alone with --picture drawn.png it only draws\n"
    "       flito --matte MATTE.gguf --image photo.png --cutout cut.png          only cut out\n"
    "       flito --model X.gguf --image photo.png --out shape.glb --no-texture  only the shape\n"
    "       flito --rig RIG.gguf --glb model.glb --out rigged.glb                only a skeleton, for any model\n"
    "       flito --motion MOTION.gguf --glb rigged.glb --animate NAME=PROMPT --out moving.glb\n"
    "  [--steps 4] [--seed 42] [--cut-again] (matting even if the image has transparency) [--cutout cut.png] (also saves what matting made)\n"
    "  [--faces 21000] [--atlas 2048] [--no-photo] [--no-normal-map] [--hollow] [--full-mesh all_faces.glb] [--repeat N] [--keep all] (weights stay on the GPU in between)\n"
    "  [--pose any|person|animal|limbless|object|vehicle|building|none] (how --prompt is drawn) [--picture drawn.png] (also saves the drawing)\n"
    "  [--front x|z|-x|-z] (where the model of --glb looks; known if flito made it, else z)";

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, matte, rig, motion, image, glb, front, out, cutout, draw, prompt, pose = "any", picture;
    PipelineOptions o;
    int repeat = 1;
    keep::Stage kept = keep::NONE;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--model") model = next();
        else if (a == "--matte") matte = next();
        else if (a == "--cut-again") o.cut_again = true;
        else if (a == "--cutout") cutout = next();
        else if (a == "--rig") rig = next();
        else if (a == "--motion") motion = next();
        else if (a == "--animate") { const std::string p = next(); const size_t at = p.find('='); if (at == std::string::npos) throw std::runtime_error("--animate wants NAME=PROMPT"); o.animations.push_back({ p.substr(0, at), p.substr(at + 1) }); }
        else if (a == "--draw") draw = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--pose") { pose = next(); if (!is_pose(pose)) throw std::runtime_error("unknown pose " + pose); }
        else if (a == "--picture") picture = next();
        else if (a == "--image") image = next();
        else if (a == "--glb") glb = next();
        else if (a == "--front") { front = next(); front_named(front); }
        else if (a == "--out") out = next();
        else if (a == "--steps") o.steps = std::stoi(next());
        else if (a == "--seed") o.seed = o.rig_seed = o.motion.seed = std::stoull(next());
        else if (a == "--faces") o.faces = std::stoi(next());
        else if (a == "--atlas") o.texture.atlas = std::stoi(next());
        else if (a == "--no-texture") o.textured = false;
        else if (a == "--no-photo") o.texture.photo = false;
        else if (a == "--no-normal-map") o.texture.normals = false;
        else if (a == "--hollow") o.fill = false;
        else if (a == "--plain-skeleton") o.humanoid = false;
        else if (a == "--full-mesh") o.untextured = next();
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--keep") kept = next() == "all" ? keep::ALL : keep::NONE;
        else throw std::runtime_error("unknown option " + a + "\n" + USAGE);
    }
    if (prompt.empty() != draw.empty() || (!prompt.empty() && !(image + glb).empty())) throw std::runtime_error(USAGE);
    const bool only_draw = !prompt.empty() && out.empty() && cutout.empty() && !picture.empty();
    const bool only_cut = model.empty() && glb.empty() && !matte.empty() && !cutout.empty();
    if (!only_draw && (image + prompt).empty() == glb.empty()) throw std::runtime_error(USAGE);
    if (!only_draw && !only_cut && (out.empty() || (glb.empty() ? model : rig + motion).empty())) throw std::runtime_error(USAGE);
    if (o.texture.atlas < 256 || o.texture.atlas > 4096) throw std::runtime_error("--atlas must be 256 to 4096");
    if (!glb.empty() && !motion.empty() && o.animations.empty()) throw std::runtime_error("--motion with --glb needs --animate");
    VramMeter meter;
    keep::configure(0, kept, 0.6, [&] { return meter.free_gib(); });
    if (meter.free_gib() < 1.0) throw std::runtime_error("less than 1 GiB of VRAM free");
    std::vector<std::unique_ptr<Weights>> files;
    auto open = [&](const std::string & path) -> const Weights * {
        if (path.empty()) return nullptr;
        files.push_back(std::make_unique<Weights>(path));
        if (path == model) files.back()->arrange(!gpu_likes_half_sums());
        files.back()->pin();
        return files.back().get();
    };
    Models models;
    { Stage s(meter, "load"); models = { open(model), open(matte), open(rig), open(motion) }; }
    o.rig = !rig.empty();
    Image photo;
    if (!prompt.empty()) {
        const Weights * file = open(draw);
        DrawOptions d;
        d.seed = o.seed;
        photo = Drawer(*file).draw(meter, posed_prompt(prompt, pose), d);
        files.pop_back();
        if (!picture.empty()) write_file(picture, encode_png(photo, 3));
        if (only_draw) return 0;
        o.cut_again = true;
    } else if (!image.empty()) photo = load_image(image);
    if (only_cut) {
        Image cut = photo;
        { Stage s(meter, "matte"); keep_gpu_pool(); cut_out(*models.matte, cut); trim_gpu_pool(); }
        write_file(cutout, encode_png(cut));
        return 0;
    }
    std::string given;
    if (!glb.empty()) {
        std::ifstream f(glb, std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + glb);
        given.assign(std::istreambuf_iterator<char>(f), {});
    }
    for (int i = 0; i < repeat; i++) {
        PipelineReport r;
        Gltf g;
        if (glb.empty()) g = image_to_model(models, meter, photo, o, &r)[0];
        else {
            g = read_glb(given.data(), given.size());
            move_model(models, meter, g, front.empty() ? front_of(g) : front_named(front), o, &r);
            if (o.rig) { printf("  skeleton: %d tries, %zu joints, %s names%s", r.rig_tries, r.skeleton.joints.size(), r.arms_kept ? "arms as they were, Mixamo's" : r.humanoid ? "Mixamo's" : "plain", r.added.empty() ? "" : ", added"); for (const std::string & n : r.added) printf(" %s", n.c_str()); printf("\n"); }
        }
        const std::vector<uint8_t> bytes = glb_bytes(g);
        printf("%s  total %.2f s, peak %.2f GiB, %.1f MB\n", r.text.c_str(), r.seconds, r.peak_gib, bytes.size() / 1e6);
        if (i + 1 < repeat) continue;
        write_file(out, bytes);
        if (r.matted && !cutout.empty()) write_file(cutout, encode_png(r.cutout));
    }
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
