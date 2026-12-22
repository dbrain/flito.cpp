// flito-motion-check: the motion network and text encoder on golden input, compared with float32 Python.
#include "golden.hpp"
#include "json.hpp"
#include "motion.hpp"
#include <fstream>

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: flito-motion-check MOTION.gguf GOLDEN_DIR...");
    VramMeter meter;
    Weights file(argv[1]);
    file.pin();
    keep_gpu_pool();
    bool ok = true;
    auto vec = [](const Npy & a) { return std::vector<float>(a.f32(), a.f32() + a.size()); };
    auto check = [&](const char * name, const std::vector<float> & got, const std::vector<float> & want, double least) {
        if (got.size() != want.size()) throw std::runtime_error(std::string(name) + ": size differs from the golden");
        const Diff d = diff(want.size(), [&](int64_t i) { return got[i]; }, [&](int64_t i) { return want[i]; });
        print_diff(name, d);
        ok &= !d.bad && d.cos >= least;
    };
    for (int a = 2; a < argc; a++) {
        const std::string dir = argv[a];
        auto gold = [&](const std::string & n) { return npy_load(dir + "/" + n + ".npy"); };
        printf("%s\n", dir.c_str());
        const std::vector<float> joints = vec(gold("joints")), tpos = vec(gold("tpos"));
        const Npy parents = gold("parents");
        Skeleton s;
        for (int64_t j = 0; j < parents.size(); j++) {
            s.parents.push_back((int) parents.i64()[j]);
            s.joints.push_back({ joints[j * 3], -joints[j * 3 + 1], -joints[j * 3 + 2] });
        }
        const std::vector<std::string> mine = label_joints(s);
        std::vector<std::string> labels;
        for (const auto & l : nlohmann::json::parse(std::ifstream(dir + "/labels.json"))) labels.push_back(l.get<std::string>());
        size_t same = 0;
        std::string all;
        for (size_t j = 0; j < labels.size(); j++) { same += labels[j] == mine[j]; all += (j ? ", " : "") + mine[j]; }
        printf("  %zu of %zu labels as in Python; mine: %s\n", same, labels.size(), all.c_str());
        std::vector<float> caption;
        const std::vector<float> want = vec(gold("caption"));
        { Stage t(meter, "prompt"); caption = encode_prompts(file, { "An object walks forward." })[0]; }
        check("caption", caption, want, 0.9999);
        const MotionSkeleton m = motion_skeleton(s, labels);
        const std::vector<float> noise = vec(gold("noise"));
        std::vector<float> v, x;
        { Stage t(meter, "one evaluation"); MotionNet net(file, m); v = net.velocity(want, noise, 0.3f, 3); }
        check("velocity", v, vec(gold("v0")), 0.999);
        for (const int steps : { 50, 12 }) {
            { Stage t(meter, "motion"); MotionNet net(file, m); x = net.sample(want, noise, steps, 3); }
            check(steps == 50 ? "motion, 50" : "motion, 12", x, vec(gold("ref0")), steps == 50 ? 0.99 : 0.95); // an adaptive solver made the golden
        }
    }
    printf("%s\n", ok ? "ALL OK" : "SOMETHING DIFFERS");
    return ok ? 0 : 1;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
