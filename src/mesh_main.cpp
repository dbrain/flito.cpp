// flito-mesh: run the mesh decoder on saved latents and compare every step with the goldens.
#include "ggml-cuda.h"
#include "glb.hpp"
#include "golden.hpp"
#include "networks.hpp"

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, golden, out;
    bool exact = false;
    double budget = 2.0;
    int repeat = 1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--model") model = next();
        else if (a == "--golden") golden = next();
        else if (a == "--out") out = next();
        else if (a == "--exact") exact = true;
        else if (a == "--budget") budget = std::stod(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else throw std::runtime_error("unknown option " + a +
            "\nusage: flito-mesh --model X.gguf --golden DIR [--out mesh.glb] [--exact] [--budget GiB] [--repeat N]");
    }
    if (model.empty() || golden.empty()) throw std::runtime_error("--model and --golden are required");

    VramMeter meter;
    if (meter.free_gib() < budget) throw std::runtime_error("only " + std::to_string(meter.free_gib()) + " GiB of VRAM free, budget is " + std::to_string(budget));
    Weights weights(model);
    weights.pin();
    Npy lat = npy_load(golden + "/latents.npy");
    std::vector<float> latents(lat.f32(), lat.f32() + lat.size());
    for (float & v : latents) v = v * weights.f32("flito.latent_std") + weights.f32("flito.latent_mean");
    const std::vector<Voxel> voxels = occupied(npy_load(golden + "/mesh_occ_logits.npy").f32());
    printf("%s: %zu voxels\n", golden.c_str(), voxels.size());

    ggml_backend_t backend = exact ? ggml_backend_cuda_init(0) : nullptr;
    if (exact && !backend) throw std::runtime_error("no CUDA device");
    bool ok = true;

    { // FlexiCubes alone, on the golden features: must reproduce the golden mesh
        Npy f = npy_load(golden + "/mesh_feats.npy");
        const int64_t n = f.shape[0], c = f.shape[1];
        if (n != (int64_t) voxels.size() * 64) throw std::runtime_error("voxels do not match the golden features");
        std::vector<float> cut(n * FC_CHANNELS);
        for (int64_t i = 0; i < n; i++) memcpy(&cut[i * FC_CHANNELS], f.f32() + i * c, FC_CHANNELS * 4);
        Features feats;
        feats.f32 = DeviceArray<float>(cut.size());
        feats.f32.upload(cut.data());
        printf("FlexiCubes on golden features\n");
        Mesh m;
        { Stage s(meter, "flexicubes"); m = flexicubes(feats, voxels); }
        const bool same = same_mesh(m, golden_mesh(golden));
        printf("  %s\n", same ? "OK" : "MISMATCH");
        ok &= same;
    }

    for (int r = 0; r < repeat; r++) {
        printf("full decoder%s\n", exact ? ", exact attention in ggml" : "");
        const auto t0 = std::chrono::steady_clock::now();
        Features x;
        Mesh m;
        double peak = 0;
        {
            Stage s(meter, "features");
            if (exact) {
                DeviceArray<float> q = mesh_queries(weights, *weights.load("mesh", backend), backend, latents, voxels, Attn::exact);
                x = mesh_upsample(GpuWeights(weights, "mesh", "blocks"), std::move(q), voxels);
            } else x = fast_mesh_features(weights, latents, voxels);
        }
        peak = std::max(peak, meter.peak_gib());
        { Stage s(meter, "flexicubes"); m = flexicubes(x, voxels); }
        peak = std::max(peak, meter.peak_gib());
        printf("  total %.0f ms, peak %.2f GiB, CUDA context included\n",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), peak);
        if (r + 1 < repeat) continue;

        Npy f = npy_load(golden + "/mesh_feats.npy");
        const int64_t c = f.shape[1];
        std::vector<float> got(x.f16.n + x.f32.n);
        if (x.f32.n) x.f32.download(got.data());
        else {
            std::vector<ggml_fp16_t> h(got.size());
            x.f16.download(h.data());
            ggml_fp16_to_fp32_row(h.data(), got.data(), (int64_t) h.size());
        }
        const struct { const char * name; int a, b; } parts[] = { {"sdf", 0, 8}, {"offsets", 8, 32}, {"weights", 32, 53} };
        for (auto & p : parts) {
            const int k = p.b - p.a;
            Diff d = diff(f.shape[0] * k, [&](int64_t i) { return got[i / k * FC_CHANNELS + p.a + i % k]; },
                          [&, g = f.f32()](int64_t i) { return g[i / k * c + p.a + i % k]; });
            print_diff(p.name, d);
            ok &= !d.bad && d.cos > 0.999;
        }
        surface_distance(m, golden_mesh(golden));
        if (!out.empty()) write_glb(out, m);
    }
    if (backend) ggml_backend_free(backend);
    return ok ? 0 : 1;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
