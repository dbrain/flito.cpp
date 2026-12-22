// flito: image -> textured model, with a skeleton and animations if asked for.
#include "pipeline.hpp"
#include "generator.hpp"

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, matte, rig, motion, image, out, cutout;
    PipelineOptions o;
    int repeat = 1;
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
        else if (a == "--image") image = next();
        else if (a == "--out") out = next();
        else if (a == "--steps") o.steps = std::stoi(next());
        else if (a == "--seed") o.seed = o.rig_seed = o.motion.seed = std::stoull(next());
        else if (a == "--faces") o.faces = std::stoi(next());
        else if (a == "--atlas") o.texture.atlas = std::stoi(next());
        else if (a == "--no-photo") o.texture.photo = false;
        else if (a == "--no-normal-map") o.texture.normals = false;
        else if (a == "--hollow") o.fill = false;
        else if (a == "--full-mesh") o.untextured = next();
        else if (a == "--repeat") repeat = std::stoi(next());
        else throw std::runtime_error("unknown option " + a + "\nusage: flito --model X.gguf --image photo.png --out model.glb [--matte MATTE.gguf] [--rig RIG.gguf] [--motion MOTION.gguf --animate NAME=PROMPT]... [--steps 4] [--seed 42]\n"
            "  [--cut-again] (matting even if the image has transparency) [--cutout cut.png] (also saves what matting made)\n"
            "  [--faces 21000] [--atlas 2048] [--no-photo] [--no-normal-map] [--hollow] [--full-mesh all_faces.glb] [--repeat N]");
    }
    if (model.empty() || image.empty() || out.empty()) throw std::runtime_error("--model, --image and --out are required");
    if (o.texture.atlas < 256 || o.texture.atlas > 4096) throw std::runtime_error("--atlas must be 256 to 4096");
    VramMeter meter;
    if (meter.free_gib() < 1.5) throw std::runtime_error("less than 1.5 GiB of VRAM free");
    Weights file(model);
    std::unique_ptr<Weights> matte_file, rig_file, motion_file;
    if (!matte.empty()) matte_file = std::make_unique<Weights>(matte);
    if (!rig.empty()) { rig_file = std::make_unique<Weights>(rig); o.rig = true; }
    if (!motion.empty()) motion_file = std::make_unique<Weights>(motion);
    { Stage s(meter, "arrange"); file.arrange(); }
    { Stage s(meter, "pin"); file.pin(); if (matte_file) matte_file->pin(); if (rig_file) rig_file->pin(); if (motion_file) motion_file->pin(); }
    const Models models { &file, matte_file.get(), rig_file.get(), motion_file.get() };
    const Image photo = load_image(image);
    for (int i = 0; i < repeat; i++) {
        PipelineReport r;
        const std::vector<uint8_t> glb = image_to_glb(models, meter, photo, o, &r)[0];
        printf("%s  total %.2f s, peak %.2f GiB, %.1f MB\n", r.text.c_str(), r.seconds, r.peak_gib, glb.size() / 1e6);
        if (i + 1 == repeat) write_file(out, glb);
        if (i + 1 == repeat && r.matted && !cutout.empty()) write_file(cutout, encode_png(r.cutout));
    }
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
