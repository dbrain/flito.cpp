// flito-rig-check: the rig network on golden input (points, noise), compared with float32 Python.
#include "golden.hpp"
#include "npy.hpp"
#include "rig.hpp"

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: flito-rig-check RIG.gguf GOLDEN_DIR...");
    VramMeter meter;
    Weights file(argv[1]);
    file.pin();
    keep_gpu_pool();
    bool ok = true;
    for (int a = 2; a < argc; a++) {
        const std::string dir = argv[a];
        auto gold = [&](const char * n) { return npy_load(dir + "/" + n + ".npy"); };
        auto points = [](const Npy & n) { std::vector<std::array<float, 3>> v(n.shape[0]); memcpy(v.data(), n.f32(), v.size() * 12); return v; };
        const RigCloud cloud { points(gold("points")), points(gold("normals")) }, vertices { points(gold("full_points")), points(gold("full_normals")) };
        RigNoise noise(0);
        const Npy dice = gold("noise"), joints = gold("joints"), parents = gold("parents"), logits = gold("logits"), tokens = gold("tokens");
        noise.v.assign(dice.f32(), dice.f32() + dice.size());
        printf("%s\n", dir.c_str());
        RigResult r;
        for (int i = 0; i < 2; i++) { Stage s(meter, "rig"); r = run_rig(file, cloud, vertices, noise, true); }
        const size_t n = parents.size();
        size_t same = 0;
        double worst = 0;
        for (size_t j = 0; j < std::min(n, r.joints.size()); j++) {
            same += r.parents[j] == parents.i64()[j];
            for (int c = 0; c < 3; c++) worst = std::max(worst, (double) std::fabs(r.joints[j][c] - joints.f32()[j * 3 + c]));
        }
        printf("  joints %zu of %zu, same parent %zu, largest position error %.4f\n", r.joints.size(), n, same, worst);
        const bool shape = r.joints.size() == n;
        const Diff t = diff(std::min<int64_t>(1024, r.tokens.size()), [&](int64_t i) { return r.tokens[i]; }, [&](int64_t i) { return tokens.f32()[i]; });
        print_diff("first token", t);
        ok &= shape && same == n && t.cos > 0.999;
        if (!shape) continue;
        const Diff l = diff(logits.size(), [&](int64_t i) { return r.logits[i]; }, [&](int64_t i) { return logits.f32()[i]; });
        print_diff("skin logits", l);
        ok &= l.cos > 0.999;
    }
    printf("%s\n", ok ? "ALL OK" : "SOMETHING DIFFERS");
    return ok ? 0 : 1;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
