// flito-matte-check: the matting network on golden input, compared with float32 Python.
#include "golden.hpp"
#include "matte.hpp"
#include "npy.hpp"

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: flito-matte-check MATTE.gguf GOLDEN_DIR...");
    VramMeter meter;
    Weights file(argv[1]);
    file.pin();
    keep_gpu_pool();
    bool ok = true;
    for (int a = 2; a < argc; a++) {
        const std::string dir = argv[a];
        const Npy in = npy_load(dir + "/input.npy"), want = npy_load(dir + "/mask.npy");
        const std::vector<float> rgb(in.f32(), in.f32() + in.size());
        printf("%s\n", dir.c_str());
        std::vector<float> mask;
        for (int i = 0; i < 2; i++) { Stage s(meter, "matte"); mask = matte_mask(file, rgb); }
        double sum = 0;
        size_t off = 0;
        for (size_t i = 0; i < mask.size(); i++) { const double d = std::fabs(mask[i] - want.f32()[i]); sum += d; off += !(d < 0.1); }
        const bool good = sum / mask.size() < 1e-3 && off < mask.size() / 1000;
        printf("  mean difference %.6f, %.4f%% of pixels differ by over 0.1  %s\n", sum / mask.size(), 100.0 * off / mask.size(), good ? "ok" : "FAIL");
        ok &= good;
    }
    printf(ok ? "ALL OK\n" : "FAILED\n");
    return ok ? 0 : 1;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
