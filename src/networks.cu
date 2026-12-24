#include "networks.hpp"
#include "net.cuh"
#include "image.hpp"
#include "splat_kernel.cuh"

namespace {

// Position embedding: fill(net, first, rows) writes rows of it to net.h.
struct Fourier {
    int freqs, width;
    DeviceArray<float3> p;
    DeviceArray<float> factor;
    Fourier(const std::vector<float3> & points, int f, float max_log2) : freqs(f), width(3 + 6 * f), p(points.size()), factor(f) {
        std::vector<float> k(f);
        for (int i = 0; i < f; i++) k[i] = std::exp2((float) i * (max_log2 / (float) (f - 1)));
        p.upload(points.data());
        factor.upload(k.data());
    }
    void fill(Net & net, int first, int rows) const {
        fourier_kernel<<<blocks((size_t) rows * width), 256, 0, net.stream>>>(p + first, rows, factor, freqs, net.h);
    }
};

// One query per voxel through the splat or mesh decoder's blocks. Returns [n][512].
DeviceArray<float> voxel_trunk(const Weights & file, const std::string & prefix, GpuWeights & w, Net & net, const std::vector<float> & latents,
                               const std::vector<Voxel> & voxels) {
    const int n = (int) voxels.size(), dim = net.dim, channels = file.i32(prefix + ".latent_channels"), n_latents = (int) latents.size() / channels;
    if (file.i32(prefix + ".num_self_attention") != 2) throw std::runtime_error("unsupported " + prefix + " decoder");
    net.heads = file.i32(prefix + ".num_attention_heads");
    net.reserve(n, std::max(n, n_latents), dim);

    std::vector<float3> centers(n);
    for (int i = 0; i < n; i++) centers[i] = make_float3((voxels[i].x + 0.5f) / 32.0f - 1.0f, (voxels[i].y + 0.5f) / 32.0f - 1.0f, (voxels[i].z + 0.5f) / 32.0f - 1.0f);
    DeviceArray<float> x((size_t) n * dim), lat = on_gpu(latents), projected(latents.size());
    {
        const Fourier position(centers, file.i32(prefix + ".num_pos_freqs"), file.f32(prefix + ".max_pos_freq_log2"));
        Net::chunks(n, [&](int i, int m) {
            position.fill(net, i, m);
            net.matmul("query_proj", net.h, net.y.p, m);
            float * out = x + (size_t) i * dim;
            net.act(net.y.p, out, m, dim, net.vec("query_proj.bias"), NONE);
            net.output_head("query_head", out, out, m);
        });
        net.finish();
    }
    const Windows windows[2] = { { voxels, 0 }, { voxels, 4 } };
    for (int b = 0; b < file.i32(prefix + ".num_layers"); b++) {
        w.enter(b);
        const std::string p = "blocks." + std::to_string(b) + ".", c = p + "cross_attn.";
        Net::chunks(n_latents, [&](int i, int m) {
            net.act(lat + (size_t) i * channels, net.h.p, m, channels, nullptr, NONE);
            net.matmul(p + "context_proj", net.h, projected + (size_t) i * channels, m);
        });
        net.attend(c, x, n, nullptr, nullptr,
            [&](int i, int m) { net.layer_norm(c + "norm_query_in", x + (size_t) i * dim, nullptr, net.h.p, m, dim, 1e-5f); }, n_latents,
            [&](int i, int m) { net.layer_norm(c + "norm_context_in", projected + (size_t) i * channels, nullptr, net.h.p, m, channels, 1e-5f); });
        net.ff_swiglu(p + "cross_ff", x, n, [&](int i, int m) { net.layer_norm(p + "cross_norm", x + (size_t) i * dim, nullptr, net.h.p, m, dim, 1e-6f); });
        for (int s = 0; s < 2; s++) {
            const std::string t = std::to_string(s);
            net.attend(p + "attns." + t + ".", x, n, &windows[s], nullptr,
                [&](int i, int m) { net.layer_norm(p + "norms1." + t, x.p, windows[s].order + i, net.h.p, m, dim, 1e-6f); }, 0, [](int, int) {});
            net.ff_swiglu(p + "ffs." + t, x, n, [&](int i, int m) { net.layer_norm(p + "norms2." + t, x + (size_t) i * dim, nullptr, net.h.p, m, dim, 1e-6f); });
        }
        w.leave(b);
    }
    net.finish();
    return x;
}

} // namespace

Loaded load_encoder  (const Weights & file)                             { return std::make_unique<GpuWeights>(file, "enc", "encoder.layer"); }
Loaded load_generator(const Weights & file, int steps)                  { return std::make_unique<GpuWeights>(file, "dit", "transformer_blocks", steps); }
Loaded load_structure(const Weights & file, const std::string & prefix) { return std::make_unique<GpuWeights>(file, prefix, "blocks"); }
Loaded load_occupancy(const Weights & file)                             { return std::make_unique<GpuWeights>(file, "occ"); }
Loaded load_mesh     (const Weights & file)                             { return std::make_unique<GpuWeights>(file, "mesh", "blocks"); }
Loaded load_splats   (const Weights & file)                             { return std::make_unique<GpuWeights>(file, "gs", "blocks"); }

DeviceArray<float> fast_encode(const Weights & file, const std::vector<float> & rgba, Loaded loaded) {
    if (!loaded) loaded = load_encoder(file);
    GpuWeights & w = *loaded;
    constexpr int P = 14, SIDE = IMAGE_SIZE / P, PATCHES = SIDE * SIDE, PIXELS = P * P, PREFIX = 5, N = PATCHES + PREFIX;
    const int dim = file.i32("enc.hidden_size"), layers = file.i32("enc.num_hidden_layers");
    static const float mean[3] = { 0.485f, 0.456f, 0.406f }, std_[3] = { 0.229f, 0.224f, 0.225f };
    std::vector<float> rgb((size_t) PATCHES * 3 * PIXELS), all((size_t) PATCHES * 4 * PIXELS); // patches as rows of (c, y, x)
    const size_t plane = (size_t) IMAGE_SIZE * IMAGE_SIZE;
    for (int i = 0; i < IMAGE_SIZE; i++) for (int j = 0; j < IMAGE_SIZE; j++) {
        const size_t at = (size_t) i * IMAGE_SIZE + j, patch = (i / P) * SIDE + j / P, in = (i % P) * P + j % P;
        const float a = rgba[3 * plane + at];
        for (int c = 0; c < 3; c++)
            rgb[(patch * 3 + c) * PIXELS + in] = all[(patch * 4 + c) * PIXELS + in] = (rgba[c * plane + at] * a - mean[c]) / std_[c];
        all[(patch * 4 + 3) * PIXELS + in] = a;
    }
    GpuWeights adapt(file, "adapt");
    Net net(w, dim, 4 * dim, 4 * dim);
    net.heads = file.i32("enc.num_attention_heads");
    net.reserve(N, N, dim);

    // [class, 4 registers, patches]; the position table has the class token and the patches
    DeviceArray<float> x((size_t) N * dim), rgb_gpu = on_gpu(rgb), all_gpu = on_gpu(all), taps((size_t) N * dim * 4), learned((size_t) N * dim);
    auto copy = [&](float * to, const float * from, int rows) { CUDA_CHECK(cudaMemcpyAsync(to, from, (size_t) rows * dim * 4, cudaMemcpyDeviceToDevice, net.stream)); };
    const float * pos = w.f32("embeddings.position_embeddings", { dim, PATCHES + 1 });
    copy(x, w.f32("embeddings.cls_token"), 1);
    net.residual(x, 0, nullptr, pos, 1, nullptr, nullptr);
    copy(x + dim, w.f32("embeddings.register_tokens"), PREFIX - 1);
    net.matmul32("embeddings.patch_embeddings.projection", rgb_gpu, x + (size_t) PREFIX * dim, PATCHES);
    net.residual(x, PREFIX, nullptr, pos + dim, PATCHES, net.vec("embeddings.patch_embeddings.projection.bias"), nullptr);

    int tap = 0;
    for (int b = 0; b < layers; b++) {
        w.enter(b);
        const std::string p = "encoder.layer." + std::to_string(b) + ".";
        // names relative to p: q, k, v and the output projection live in different sub-modules
        net.attend(p, x, N, nullptr, net.vec(p + "layer_scale1.lambda1"),
            [&](int i, int m) { net.layer_norm(p + "norm1", x + (size_t) i * dim, nullptr, net.h.p, m, dim, 1e-6f); }, 0, [](int, int) {},
            { "attention.attention.query", "attention.attention.key", "attention.attention.value", "attention.output.dense" });
        net.ff_gelu(p + "mlp", x, N, GELU_ERF, net.vec(p + "layer_scale2.lambda1"),
            [&](int i, int m) { net.layer_norm(p + "norm2", x + (size_t) i * dim, nullptr, net.h.p, m, dim, 1e-6f); });
        w.leave(b);
        if (b == 4 || b == 11 || b == 17 || b == 23)
            CUDA_CHECK(cudaMemcpy2DAsync(taps + tap++ * dim, 4 * dim * 4, x, dim * 4, dim * 4, N, cudaMemcpyDeviceToDevice, net.stream));
    }
    if (tap != 4) throw std::runtime_error("the image encoder has too few layers");
    net.w = &adapt;
    CUDA_CHECK(cudaStreamSynchronize(adapt.stream())); // its upload
    copy(learned, adapt.f32("prefix_tokens"), PREFIX);
    net.matmul32("patch_embed", all_gpu, learned + (size_t) PREFIX * dim, PATCHES);
    net.act(learned + (size_t) PREFIX * dim, learned + (size_t) PREFIX * dim, PATCHES, dim, net.vec("patch_embed.bias"), NONE);
    net.norm<true>(taps.p, nullptr, taps.p, N, 4 * dim, nullptr, nullptr, nullptr, 1e-5f);
    DeviceArray<float> out((size_t) N * 5 * dim);
    CUDA_CHECK(cudaMemcpy2DAsync(out, 5 * dim * 4, taps, 4 * dim * 4, 4 * dim * 4, N, cudaMemcpyDeviceToDevice, net.stream));
    CUDA_CHECK(cudaMemcpy2DAsync(out + 4 * dim, 5 * dim * 4, learned, dim * 4, dim * 4, N, cudaMemcpyDeviceToDevice, net.stream));
    net.finish();
    return out;
}

std::vector<float> fast_generate(const Weights & file, DeviceArray<float> image_tokens, std::vector<float> latents, int steps, Loaded loaded) {
    if (steps < 1) throw std::runtime_error("steps must be at least 1");
    const int dim = file.i32("dit.hidden_dim"), cond_dim = file.i32("dit.cond_channels"), channels = file.i32("dit.latent_channels");
    const int layers = file.i32("dit.num_layers"), repeat = file.i32("dit.num_time_tokens"), freqs = file.i32("dit.frequency_dim") / 2;
    const int ffn = file.i32("dit.ffn_inner_dim"), n_latents = (int) latents.size() / channels, n_cond = (int) image_tokens.n / cond_dim;
    const int n = n_latents + n_cond + 3 * repeat;
    if (dim > MAX_ROW) throw std::runtime_error("the generator is too wide");
    if (!loaded) loaded = load_generator(file, steps);
    GpuWeights & w = *loaded;
    Net net(w, dim, 0, 0);
    net.heads = file.i32("dit.num_attention_heads");
    net.lse = DeviceArray<float>((size_t) net.heads * n);

    // One piece of scratch memory, four times [n][dim]. Attention: q, k, v and the normalized input. Feed-forward: half the
    // rows at a time, gate and up in the first two parts, the result in the third, the input still in the fourth.
    const int half_n = (n + 1) / 2;
    const size_t part = (size_t) 2 * half_n * std::max(dim, (ffn + 1) / 2);
    DeviceArray<half> scratch(4 * part);
    half * const q = scratch, * const k = q + part, * const v = k + part, * const in = v + part;
    net.y = { q, 3 * part };
    net.h = { in, part };

    // The norm before attention runs together with the previous block's last addition, when its own block is not loaded yet.
    std::vector<float> first_norms((size_t) layers * dim);
    {
        const auto host = file.tensors("dit");
        for (int b = 0; b < layers; b++) {
            const ggml_tensor * t = host.at("transformer_blocks." + std::to_string(b) + ".norm1.weight");
            if (t->type != GGML_TYPE_F32 || t->ne[0] != dim) throw std::runtime_error("unexpected dit norm1.weight");
            std::copy_n((const float *) t->data, dim, &first_norms[(size_t) b * dim]);
        }
    }
    const DeviceArray<float> norm1 = on_gpu(first_norms);

    DeviceArray<float> cond((size_t) n_cond * dim), x((size_t) n * dim), lat = on_gpu(latents);
    {
        const DeviceArray<float> t = std::move(image_tokens);
        if ((size_t) n_cond * cond_dim > net.h.n) throw std::runtime_error("too many image tokens");
        Net::chunks(n_cond, [&](int i, int m) {
            net.act(t + (size_t) i * cond_dim, net.h.p, m, cond_dim, nullptr, NONE);
            net.matmul("cond_proj_in", net.h, net.y.p, m);
            net.act(net.y.p, net.h.p, m, dim, net.vec("cond_proj_in.bias"), GELU_TANH);
            net.matmul("cond_proj_out", net.h, net.y.p, m);
            net.act(net.y.p, cond + (size_t) i * dim, m, dim, net.vec("cond_proj_out.bias"), NONE);
        });
        net.finish();
    }
    std::vector<std::vector<float>> freq(3, std::vector<float>(freqs));
    for (int i = 0; i < 3; i++) CUDA_CHECK(cudaMemcpy(freq[i].data(), w.f32("time_embed." + std::to_string(i) + ".freqs"), freqs * 4, cudaMemcpyDeviceToHost));

    for (int s = 0; s < steps; s++) {
        const float t0 = (float) s / steps, t1 = (float) (s + 1) / steps, t[3] = { t0, t1, t1 - t0 };
        Net::chunks(n_latents, [&](int i, int m) {
            net.act(lat + (size_t) i * channels, net.h.p, m, channels, nullptr, NONE);
            net.matmul("latent_proj", net.h, net.y.p, m);
            net.act(net.y.p, x + (size_t) i * dim, m, dim, net.vec("latent_proj.bias"), NONE);
        });
        CUDA_CHECK(cudaMemcpyAsync(x + (size_t) n_latents * dim, cond, cond.n * 4, cudaMemcpyDeviceToDevice, net.stream));
        float * time = x + (size_t) (n_latents + n_cond) * dim;
        CUDA_CHECK(cudaMemcpyAsync(time, w.f32("time_pos_embed", { dim, 3 * repeat }), (size_t) 3 * repeat * dim * 4, cudaMemcpyDeviceToDevice, net.stream));
        for (int i = 0; i < 3; i++) {
            const std::string p = "time_embed." + std::to_string(i) + ".timestep_embedder.linear_";
            std::vector<float> f((size_t) repeat * 2 * freqs);
            for (int r = 0; r < repeat; r++) for (int j = 0; j < freqs; j++) {
                f[((size_t) r * 2) * freqs + j] = std::cos(t[i] * freq[i][j]);
                f[((size_t) r * 2 + 1) * freqs + j] = std::sin(t[i] * freq[i][j]);
            }
            const DeviceArray<float> wave = on_gpu(f);
            net.act(wave.p, net.h.p, repeat, 2 * freqs, nullptr, NONE);
            net.matmul(p + "1", net.h, net.y.p, repeat);
            net.act(net.y.p, net.h.p, repeat, dim, net.vec(p + "1.bias"), SILU);
            net.matmul(p + "2", net.h, net.y.p, repeat);
            net.residual(time, i * repeat, nullptr, net.y.p, repeat, net.vec(p + "2.bias"), nullptr);
            net.finish();
        }
        net.norm<false>(x.p, nullptr, in, n, dim, nullptr, norm1.p, nullptr, 1e-6f);
        for (int b = 0; b < layers; b++) {
            w.enter(b);
            net.profile.mark("weights", net.stream);
            const std::string p = "transformer_blocks." + std::to_string(b) + ".", a = p + "attn.";
            net.matmul(a + "to_q", in, q, n);
            net.matmul(a + "to_k", in, k, n);
            net.matmul(a + "to_v", in, v, n);
            for (auto [to, name] : { std::pair { q, "q" }, { k, "k" } })
                rms_in_place_kernel<<<n, 128, 0, net.stream>>>(to, dim, net.vec_or_null(a + "to_" + name + ".bias"), net.vec(a + "norm_" + name + ".weight"), 1e-8f);
            net.profile.mark("norm", net.stream);
            AttentionArgs args { q, k, v, q, net.heads, n, n };
            args.lse = net.lse;
            args.normed = true;
            attention(dim / net.heads, args, net.stream);
            net.profile.mark("attention", net.stream);
            const float * bias = net.output_bias(a + "to_v", a + "to_out.0");
            net.matmul(a + "to_out.0", q, k, n);
            residual_norm_kernel<<<n, 128, 0, net.stream>>>(x, k, in, dim, bias, net.vec(p + "attn_scale"), net.vec(p + "norm2.weight"), 1e-6f);
            net.profile.mark("residual", net.stream);
            for (int i = 0; i < n; i += half_n) {
                const int m = std::min(half_n, n - i);
                half * rows = in + (size_t) i * dim, * up = q + (size_t) m * ffn;
                net.matmul(p + "ff.gate_proj", rows, q, m);
                net.matmul(p + "ff.up_proj", rows, up, m);
                gate_kernel<<<blocks((size_t) m * ffn), 256, 0, net.stream>>>(q, up, (size_t) m * ffn);
                net.profile.mark("swiglu", net.stream);
                net.matmul(p + "ff.down_proj", q, v, m);
                residual_norm_kernel<<<m, 128, 0, net.stream>>>(x + (size_t) i * dim, v, b + 1 < layers ? rows : nullptr, dim, net.vec(p + "ff.down_proj.bias"),
                    net.vec(p + "ff_scale"), norm1 + (size_t) (b + 1 < layers ? b + 1 : 0) * dim, 1e-6f);
                net.profile.mark("residual", net.stream);
            }
            w.leave(b);
        }
        Net::chunks(n_latents, [&](int i, int m) {
            float * step_out = (float *) net.y.p, * normed = step_out + (size_t) CHUNK * channels; // y is large enough for both
            net.norm<false>(x + (size_t) i * dim, nullptr, normed, m, dim, nullptr, net.vec("norm_out.weight"), nullptr, 1e-6f);
            net.matmul32("proj_out", normed, step_out, m);
            net.act(step_out, step_out, m, channels, net.vec("proj_out.bias"), NONE);
            const float step = t1 - t0;
            blas_check(cublasSaxpy(net.blas.h, m * channels, &step, step_out, 1, lat + (size_t) i * channels, 1));
        });
    }
    net.finish();
    lat.download(latents.data());
    return latents;
}

std::vector<float> fast_structure(const Weights & file, const std::string & prefix, const std::vector<float> & latents, Loaded loaded, const std::function<void()> & started) {
    if (!loaded) loaded = load_structure(file, prefix);
    GpuWeights & w = *loaded;
    const int dim = file.i32(prefix + ".hidden_dim"), inner = file.i32(prefix + ".inner_dim"), res = file.i32(prefix + ".resolution"), n = res * res * res;
    const int channels = file.i32(prefix + ".latent_channels"), n_latents = (int) latents.size() / channels, freqs = dim / 4, embed = 3 + 6 * freqs;
    const int mlp = dim * file.i32(prefix + ".mlp_ratio");
    Net net(w, dim, std::max({ embed, inner, mlp }), std::max(inner, mlp));
    net.heads = file.i32(prefix + ".num_attention_heads");
    net.reserve(n, std::max(n, n_latents), inner);

    std::vector<float3> centers(n);
    auto center = [&](int k) { return (k + 0.5f) * (2.0f / res) - 1.0f; };
    for (int i = 0; i < n; i++) centers[i] = make_float3(center(i / (res * res)), center(i / res % res), center(i % res));
    const Fourier position(centers, freqs, std::log2((float) res) + 1.0f);
    DeviceArray<float> x((size_t) n * dim), tokens((size_t) n_latents * dim), lat = on_gpu(latents);
    auto linear = [&](const char * name, auto fill, float * out, int rows) {
        Net::chunks(rows, [&](int i, int m) {
            fill(i, m);
            net.matmul(name, net.h, net.y.p, m);
            net.act(net.y.p, out + (size_t) i * dim, m, dim, net.vec(std::string(name) + ".bias"), NONE);
        });
    };
    linear("proj_in", [&](int i, int m) { net.act(lat + (size_t) i * channels, net.h.p, m, channels, nullptr, NONE); }, tokens, n_latents);
    linear("pos_proj", [&](int i, int m) { position.fill(net, i, m); }, x, n);
    net.residual(x, 0, nullptr, w.f32("query_embed", { dim }), n, nullptr, nullptr);
    for (int b = 0; b < file.i32(prefix + ".num_layers"); b++) {
        w.enter(b);
        const std::string p = "blocks." + std::to_string(b) + ".", c = p + "cross_attn.";
        auto prepare = [&](const std::string & name, const float * from, float eps) {
            return [&net, name, from, eps, dim](int i, int m) { net.layer_norm(name, from + (size_t) i * dim, nullptr, net.h.p, m, dim, eps); };
        };
        net.attend(c, x, n, nullptr, nullptr, prepare(c + "norm_query_in", x, 1e-5f), n_latents, prepare(c + "norm_context_in", tokens, 1e-5f));
        net.ff_gelu(p + "cross_ff", x, n, GELU_TANH, nullptr, prepare(p + "cross_norm", x, 1e-6f));
        for (int s = 0; s < file.i32(prefix + ".num_self_attention"); s++) {
            const std::string t = std::to_string(s);
            net.attend(p + "attns." + t + ".", x, n, nullptr, nullptr, prepare(p + "norms1." + t, x, 1e-6f), 0, [](int, int) {});
            net.ff_gelu(p + "ffs." + t, x, n, GELU_TANH, nullptr, prepare(p + "norms2." + t, x, 1e-6f));
        }
        w.leave(b);
    }
    const int out_channels = file.i32(prefix + ".out_channels");
    DeviceArray<float> normed((size_t) n * dim), out((size_t) n * out_channels);
    net.layer_norm("norm_out", x.p, nullptr, normed.p, n, dim, 1e-6f);
    net.matmul32("proj_out", normed, out, n);
    net.act(out.p, out.p, n, out_channels, net.vec("proj_out.bias"), NONE);
    if (started) started();
    net.finish();
    std::vector<float> host(out.n);
    out.download(host.data());
    return host;
}

std::vector<float> fast_occupancy(const Weights & file, const std::vector<float> & structure, Loaded w, const std::function<void()> & started) {
    if (!w) w = load_occupancy(file);
    CUDA_CHECK(cudaStreamSynchronize(w->stream())); // the upload: the decoder works on the default stream
    return occupancy_logits(*w, structure, started);
}

Features fast_mesh_features(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels, Loaded loaded) {
    if (!loaded) loaded = load_mesh(file);
    GpuWeights & w = *loaded;
    const int dim = file.i32("mesh.hidden_dim"), wide = 2 * dim * file.i32("mesh.mlp_ratio");
    DeviceArray<float> x;
    {
        Net net(w, dim, wide / 2, wide);
        x = voxel_trunk(file, "mesh", w, net, latents, voxels);
    }
    w.release_blocks();
    return mesh_upsample(w, std::move(x), voxels);
}

// Runs the splat decoder and hands its output to 'each' in chunks: (first voxel, voxels, shape rows, color rows).
template <class F> static void splat_heads(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels, Loaded loaded, F each) {
    if (file.i32("gs.gaussians_per_voxel") != PER_VOXEL || file.i32("gs.sh_degree") != 3) throw std::runtime_error("splat decoder: unsupported settings");
    const int dim = file.i32("gs.hidden_dim"), wide = 2 * dim * file.i32("gs.mlp_ratio");
    if (!loaded) loaded = load_splats(file);
    GpuWeights & w = *loaded;
    Net net(w, dim, wide / 2, wide);
    DeviceArray<float> x = voxel_trunk(file, "gs", w, net, latents, voxels);
    net.q.reset(); net.k.reset(); net.v.reset();
    w.release_blocks();
    DeviceArray<float> shape((size_t) CHUNK * PER_VOXEL * 10), color((size_t) CHUNK * PER_VOXEL * (1 + SH));
    Net::chunks((int) voxels.size(), [&](int i, int m) {
        net.output_head("shape_head", x + (size_t) i * dim, shape, m);
        net.output_head("color_head", x + (size_t) i * dim, color, m);
        each(net, i, m, shape.p, color.p);
    });
    net.finish();
}

SplatColors fast_splat_colors(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels, Loaded loaded) {
    SplatColors s;
    s.n = voxels.size() * PER_VOXEL;
    s.shape = DeviceArray<float>(s.n * 10);
    s.color = DeviceArray<float>(s.n * 4);
    DeviceArray<Voxel> v(voxels.size());
    v.upload(voxels.data());
    splat_heads(file, latents, voxels, std::move(loaded), [&](Net & net, int i, int m, const float * shape, const float * color) {
        const size_t n = (size_t) m * PER_VOXEL, at = (size_t) i * PER_VOXEL;
        splat_color_kernel<<<blocks(n), 256, 0, net.stream>>>(shape, color, v + i, (int) n, file.f32("gs.offset_scale"), file.f32("gs.scale_max"),
            file.f32("gs.scale_min"), file.f32("gs.opacity_bias"), s.shape + at * 10, s.color + at * 4);
    });
    return s;
}

Splats fast_splats(const Weights & file, const std::vector<float> & latents, const std::vector<Voxel> & voxels) {
    Splats s;
    s.n = voxels.size() * PER_VOXEL;
    s.xyz.resize(s.n * 3); s.scale.resize(s.n * 3); s.rotation.resize(s.n * 4); s.opacity.resize(s.n); s.sh.resize(s.n * SH);
    DeviceArray<Voxel> v(voxels.size());
    v.upload(voxels.data());
    const size_t most = (size_t) CHUNK * PER_VOXEL;
    DeviceArray<float> xyz(most * 3), scale(most * 3), rot(most * 4), opacity(most), sh(most * SH);
    splat_heads(file, latents, voxels, nullptr, [&](Net & net, int i, int m, const float * shape, const float * color) {
        const size_t n = (size_t) m * PER_VOXEL, at = (size_t) i * PER_VOXEL;
        splat_kernel<<<blocks(n), 256, 0, net.stream>>>(shape, color, v + i, (int) n, file.f32("gs.offset_scale"), file.f32("gs.scale_max"),
            file.f32("gs.scale_min"), file.f32("gs.opacity_bias"), xyz, scale, rot, opacity, sh);
        net.finish();
        auto fetch = [&](std::vector<float> & to, const DeviceArray<float> & from, int per) {
            CUDA_CHECK(cudaMemcpy(to.data() + at * per, from, n * per * 4, cudaMemcpyDeviceToHost));
        };
        fetch(s.xyz, xyz, 3); fetch(s.scale, scale, 3); fetch(s.rotation, rot, 4); fetch(s.opacity, opacity, 1); fetch(s.sh, sh, SH);
    });
    return s;
}
