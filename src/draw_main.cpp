// flito-draw: only text -> picture, with the time and memory of each part.
#include "draw.hpp"
#include "model.hpp"
#include "gpu.hpp"

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, out;
    std::vector<std::string> prompts;
    DrawOptions o;
    int repeat = 1;
    bool show = false;
    keep::Stage kept = keep::NONE;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--draw") model = next();
        else if (a == "--prompt") prompts.push_back(next());
        else if (a == "--out") out = next();
        else if (a == "--side") o.side = std::stoi(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--blocks") o.blocks = std::stoi(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--tokens") show = true;
        else if (a == "--keep") kept = keep::parse(next());
        else throw std::runtime_error("unknown option " + a);
    }
    if (model.empty() || prompts.empty() || out.empty()) throw std::runtime_error("usage: flito-draw --draw MOSS.gguf --prompt TEXT [--prompt TEXT]... --out picture.png (a folder for several prompts) [--side 768] [--seed 42] [--blocks 0] [--repeat 1] [--keep none|text|draw] [--tokens]");
    VramMeter meter;
    keep::configure(0, kept, 0.6, [&] { return meter.free_gib(); });
    std::unique_ptr<Weights> file;
    { Stage s(meter, "load"); file = std::make_unique<Weights>(model); file->pin(); }
    if (show) { for (int t : prompt_tokens(Tokenizer(*file), prompts[0])) printf("%d ", t); printf("\n"); }
    for (size_t k = 0; k < prompts.size(); k++) for (int i = 0; i < repeat; i++) {
        Drawer drawer(*file); // a new one each time, or the prompt would not be read again
        Image picture;
        { Stage all(meter, "picture"); picture = drawer.draw(meter, prompts[k], o); }
        if (i + 1 == repeat) write_file(prompts.size() > 1 ? out + "/" + std::to_string(k) + ".png" : out, encode_png(picture, 3));
    }
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
