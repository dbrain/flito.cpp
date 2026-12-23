// flito-draw: only text -> picture, with the time and memory of each part.
#include "draw.hpp"
#include "model.hpp"
#include "gpu.hpp"

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, prompt, out;
    DrawOptions o;
    int repeat = 1;
    bool show = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--draw") model = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--out") out = next();
        else if (a == "--side") o.side = std::stoi(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--blocks") o.blocks = std::stoi(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--tokens") show = true;
        else throw std::runtime_error("unknown option " + a);
    }
    if (model.empty() || prompt.empty() || out.empty()) throw std::runtime_error("usage: flito-draw --draw MOSS.gguf --prompt TEXT --out picture.png [--side 512] [--seed 42] [--blocks 0] [--repeat 1] [--tokens]");
    VramMeter meter;
    std::unique_ptr<Weights> file;
    std::unique_ptr<Tokenizer> tokenizer;
    { Stage s(meter, "load"); file = std::make_unique<Weights>(model); file->pin(); }
    { Stage s(meter, "vocabulary"); tokenizer = std::make_unique<Tokenizer>(*file); }
    for (int i = 0; i < repeat; i++) {
        const std::vector<int> tokens = prompt_tokens(*tokenizer, prompt);
        if (show) { for (int t : tokens) printf("%d ", t); printf("\n"); }
        DeviceArray<half> text;
        std::vector<float> latents;
        Image picture;
        Stage all(meter, "picture");
        keep_gpu_pool();
        { Stage s(meter, "read"); text = read_prompt(*file, tokens); trim_gpu_pool(); }
        { Stage s(meter, "draw"); latents = draw_latents(*file, std::move(text), (int) tokens.size(), o); trim_gpu_pool(); }
        { Stage s(meter, "decode"); picture = decode_latents(*file, latents, o.side); trim_gpu_pool(); }
        if (i + 1 == repeat) write_file(out, encode_png(picture, 3));
    }
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
