// flito-check: every stage on its golden input, then the whole chain from the image, compared with the goldens.
#include "generator.hpp"
#include "ggml-cuda.h"
#include "glb.hpp"
#include "golden.hpp"
#include "image.hpp"
#include "networks.hpp"

static bool compare(const char * name, const std::vector<float> & got, const Npy & want, double min_cos) {
    if ((int64_t) got.size() != want.size()) throw std::runtime_error(std::string(name) + ": size differs from the golden");
    Diff d = diff(want.size(), [&](int64_t i) { return got[i]; }, [p = want.f32()](int64_t i) { return p[i]; });
    print_diff(name, d);
    const bool ok = !d.bad && d.cos >= min_cos;
    if (!ok) printf("  %-16s FAILED (want cos >= %g)\n", name, min_cos);
    return ok;
}
static double iou(const std::vector<float> & a, const float * b) {
    size_t both = 0, any = 0;
    for (size_t i = 0; i < a.size(); i++) { both += a[i] >= 0 && b[i] >= 0; any += a[i] >= 0 || b[i] >= 0; }
    return (double) both / any;
}

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, golden, image, out;
    bool fast = true;         // networks.hpp; otherwise the ggml versions
    Attn attn = Attn::flash;
    int steps = 4;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--model") model = next();
        else if (a == "--golden") golden = next();
        else if (a == "--image") image = next();
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--ggml") fast = false;
        else if (a == "--exact") { fast = false; attn = Attn::exact; }
        else if (a == "--out") out = next(); // prefix of .glb and .ply
        else throw std::runtime_error("unknown option " + a + "\nusage: flito-check --model X.gguf --golden DIR --image cutout.png [--steps N] [--ggml | --exact] [--out PREFIX]");
    }
    if (model.empty() || golden.empty() || image.empty()) throw std::runtime_error("--model, --golden and --image are required");
    VramMeter meter;
    if (meter.free_gib() < 4.0) throw std::runtime_error("less than 4 GiB of VRAM free");
    Weights file(model);
    file.arrange(fast && !gpu_likes_half_sums());
    file.pin();
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) throw std::runtime_error("no CUDA device");
    auto gold = [&](const char * n) { return npy_load(golden + "/" + n + ".npy"); };
    auto vec = [](const Npy & a) { return std::vector<float>(a.f32(), a.f32() + a.size()); };
    auto denorm = [&](std::vector<float> v) { for (float & x : v) x = x * file.f32("flito.latent_std") + file.f32("flito.latent_mean"); return v; };
    bool ok = true;

    auto encode = [&](const std::vector<float> & rgba) {
        Stage s(meter, "encode");
        if (fast) {
            const DeviceArray<float> d = fast_encode(file, rgba);
            std::vector<float> v(d.n);
            d.download(v.data());
            return v;
        }
        auto enc = file.load("enc", backend), adapt = file.load("adapt", backend);
        return encode_image(file, *enc, *adapt, backend, rgba, attn);
    };
    auto dit = [&](const std::vector<float> & tokens, std::vector<float> noise) {
        Stage s(meter, "generate");
        if (fast) {
            DeviceArray<float> t(tokens.size());
            t.upload(tokens.data());
            return fast_generate(file, std::move(t), std::move(noise), steps);
        }
        auto w = file.load("dit", backend);
        return generate(file, *w, backend, tokens, std::move(noise), steps, attn);
    };
    auto structure = [&](const char * prefix, const std::vector<float> & lat) {
        Stage s(meter, prefix);
        if (fast) return fast_structure(file, prefix, lat);
        auto w = file.load(prefix, backend);
        return voxel_structure(file, *w, prefix, backend, lat, attn);
    };
    auto logits = [&](const std::vector<float> & st) {
        Stage s(meter, "occupancy");
        return fast_occupancy(file, st);
    };
    auto splats = [&](const std::vector<float> & lat, const std::vector<Voxel> & v) {
        Stage s(meter, "splats");
        if (fast) return fast_splats(file, lat, v);
        auto w = file.load("gs", backend);
        return decode_splats(file, *w, backend, lat, v, attn);
    };
    auto mesh = [&](const std::vector<float> & lat, const std::vector<Voxel> & v) {
        Stage s(meter, "mesh");
        Features x;
        if (fast) x = fast_mesh_features(file, lat, v);
        else {
            DeviceArray<float> q = mesh_queries(file, *file.load("mesh", backend), backend, lat, v, attn);
            x = mesh_upsample(GpuWeights(file, "mesh", "blocks"), std::move(q), v);
        }
        return flexicubes(x, v);
    };
    auto last = [](const Npy & a) { // golden [1, 8, 16, 16, 16] -> channels last
        std::vector<float> v(a.size());
        for (int64_t i = 0; i < a.size(); i++) v[i % 4096 * 8 + i / 4096] = a.f32()[i];
        return v;
    };

    printf("each stage on golden input\n");
    const std::vector<float> rgba = prepare_rgba(load_image(image), true), noise = make_noise(42);
    ok &= compare("image", rgba, gold("cond_rgba"), 0.99999);
    ok &= compare("noise", noise, gold("noise"), 0.99999);
    ok &= compare("image tokens", encode(vec(gold("cond_rgba"))), gold("image_embeds"), 0.999);
    ok &= compare("latents", dit(vec(gold("image_embeds")), vec(gold("noise"))), gold("latents"), 0.97);
    const std::vector<float> lat = denorm(vec(gold("latents")));
    for (auto [prefix, name] : { std::pair { "vox", "splat" }, { "mvox", "mesh" } }) {
        const Npy st = gold((std::string(name) + "_structure").c_str()), lg = gold((std::string(name) + "_occ_logits").c_str());
        Npy want = st;
        const std::vector<float> channels_last = last(st);
        memcpy(want.raw.data(), channels_last.data(), want.raw.size());
        ok &= compare("structure", structure(prefix, lat), want, 0.999);
        const std::vector<float> got = logits(channels_last);
        ok &= compare("occupancy", got, lg, 0.9999);
        printf("  voxel IoU %.5f\n", iou(got, lg.f32()));
    }
    {
        const Splats s = splats(lat, occupied(gold("splat_occ_logits").f32()));
        ok &= compare("splat xyz", s.xyz, gold("gs_xyz"), 0.9999);
        ok &= compare("splat scale", s.scale, gold("gs_scales"), 0.999);
        ok &= compare("splat rotation", s.rotation, gold("gs_rotations"), 0.99);
        ok &= compare("splat opacity", s.opacity, gold("gs_opacities"), 0.999);
        ok &= compare("splat sh", s.sh, gold("gs_sh"), 0.999);
    }

    printf("whole chain from the image, %d steps\n", steps);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> x = dit(encode(prepare_rgba(load_image(image), true)), make_noise(42));
    ok &= compare("latents", x, gold("latents"), 0.95);
    x = denorm(std::move(x));
    const std::vector<float> splat_occ = logits(structure("vox", x)), mesh_occ = logits(structure("mvox", x));
    const Splats s = splats(x, occupied(splat_occ.data()));
    const Mesh m = mesh(x, occupied(mesh_occ.data()));
    printf("  total %.2f s; voxel IoU splat %.4f mesh %.4f; %zu splats\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
           iou(splat_occ, gold("splat_occ_logits").f32()), iou(mesh_occ, gold("mesh_occ_logits").f32()), s.n);
    surface_distance(m, golden_mesh(golden));
    if (!out.empty()) { write_glb(out + ".glb", m); write_ply(out + ".ply", s); }
    ggml_backend_free(backend);
    printf("%s\n", ok ? "ALL OK" : "SOMETHING FAILED");
    return ok ? 0 : 1;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
