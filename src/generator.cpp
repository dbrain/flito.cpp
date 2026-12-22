#include "generator.hpp"
#include "image.hpp"
#include "torch_randn.hpp"
#include <cmath>

std::vector<float> make_noise(uint64_t seed) { return trandn::Generator(seed).randn(LATENTS * LATENT_CHANNELS); }

std::vector<float> encode_image(const Weights & file, const Component & enc, const Component & adapt, ggml_backend_t backend,
                                const std::vector<float> & rgba, Attn attn) {
    constexpr int P = 14, SIDE = IMAGE_SIZE / P;
    constexpr int64_t PATCHES = SIDE * SIDE, PIXELS = P * P;
    const int64_t dim = file.i32("enc.hidden_size");
    static const float mean[3] = { 0.485f, 0.456f, 0.406f }, std_[3] = { 0.229f, 0.224f, 0.225f };

    // Patches as rows of (c, y, x), the order of the convolution weights: patch embedding is then a plain matmul.
    std::vector<float> rgb(PATCHES * 3 * PIXELS), all(PATCHES * 4 * PIXELS);
    const size_t plane = (size_t) IMAGE_SIZE * IMAGE_SIZE;
    for (int y = 0; y < IMAGE_SIZE; y++) for (int x = 0; x < IMAGE_SIZE; x++) {
        const size_t at = (size_t) y * IMAGE_SIZE + x, patch = (y / P) * SIDE + x / P, in = (y % P) * P + x % P;
        const float a = rgba[3 * plane + at];
        for (int c = 0; c < 3; c++)
            rgb[(patch * 3 + c) * PIXELS + in] = all[(patch * 4 + c) * PIXELS + in] = (rgba[c * plane + at] * a - mean[c]) / std_[c];
        all[(patch * 4 + 3) * PIXELS + in] = a;
    }

    Graph g(backend, enc, attn);
    ggml_context * ctx = g.ctx;
    g.heads = file.i32("enc.num_attention_heads");
    auto embed = [&](const std::string & name, ggml_tensor * x) {
        ggml_tensor * w = g.w->get(name + ".weight");
        return ggml_add(ctx, ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]), x), g.w->get(name + ".bias"));
    };
    ggml_tensor * x = embed("embeddings.patch_embeddings.projection", g.input(GGML_TYPE_F32, { 3 * PIXELS, PATCHES, 1, 1 }, rgb));
    ggml_tensor * pos = enc.get("embeddings.position_embeddings"); // class token, then patches; stored for exactly this size
    GGML_ASSERT(pos->ne[1] == PATCHES + 1);
    ggml_tensor * cls = ggml_add(ctx, ggml_reshape_2d(ctx, enc.get("embeddings.cls_token"), dim, 1), ggml_view_2d(ctx, pos, dim, 1, pos->nb[1], 0));
    x = ggml_add(ctx, x, ggml_view_2d(ctx, pos, dim, PATCHES, pos->nb[1], pos->nb[1]));
    x = ggml_concat(ctx, ggml_concat(ctx, cls, ggml_reshape_2d(ctx, enc.get("embeddings.register_tokens"), dim, 4), 1), x, 1);

    ggml_tensor * taps = nullptr;
    const float eps = 1e-6f;
    for (int i = 0; i < 24; i++) {
        const std::string p = "encoder.layer." + std::to_string(i) + ".", a = p + "attention.attention.";
        ggml_tensor * h = g.layer_norm(p + "norm1", x, eps);
        h = g.attention(g.linear(a + "query", h), g.linear(a + "key", h), g.linear(a + "value", h), nullptr);
        x = ggml_add(ctx, x, ggml_mul(ctx, g.linear(p + "attention.output.dense", h), enc.get(p + "layer_scale1.lambda1")));
        h = g.linear(p + "mlp.fc2", ggml_gelu_erf(ctx, g.linear(p + "mlp.fc1", g.layer_norm(p + "norm2", x, eps))));
        x = ggml_add(ctx, x, ggml_mul(ctx, h, enc.get(p + "layer_scale2.lambda1")));
        if (i == 4 || i == 11 || i == 17 || i == 23) taps = taps ? ggml_concat(ctx, taps, x, 0) : x;
    }
    g.w = &adapt;
    ggml_tensor * learned = ggml_concat(ctx, adapt.get("prefix_tokens"), embed("patch_embed", g.input(GGML_TYPE_F32, { 4 * PIXELS, PATCHES, 1, 1 }, all)), 1);
    ggml_tensor * out = ggml_concat(ctx, ggml_norm(ctx, taps, 1e-5f), learned, 0);
    g.build({ out });
    g.run();
    return g.read(out);
}

std::vector<float> generate(const Weights & file, const Component & dit, ggml_backend_t backend, const std::vector<float> & image_tokens,
                            std::vector<float> x, int steps, Attn attn) {
    const int64_t dim = file.i32("dit.hidden_dim"), cond_dim = file.i32("dit.cond_channels");
    const int64_t repeat = file.i32("dit.num_time_tokens"), n_freqs = file.i32("dit.frequency_dim") / 2;
    if (steps < 1) throw std::runtime_error("steps must be at least 1");

    Graph g(backend, dit, attn);
    ggml_context * ctx = g.ctx;
    g.heads = file.i32("dit.num_attention_heads");
    const float eps = 1e-6f;

    ggml_tensor * time_in[3], * time = nullptr;
    std::vector<float> freqs[3];
    for (int i = 0; i < 3; i++) {
        const std::string p = "time_embed." + std::to_string(i) + ".";
        freqs[i].resize(n_freqs);
        ggml_backend_tensor_get(dit.get(p + "freqs"), freqs[i].data(), 0, n_freqs * sizeof(float));
        time_in[i] = g.input(GGML_TYPE_F32, { 2 * n_freqs, 1, 1, 1 }, std::vector<float>(2 * n_freqs));
        ggml_tensor * t = g.linear(p + "timestep_embedder.linear_2", ggml_silu(ctx, g.linear(p + "timestep_embedder.linear_1", time_in[i])));
        t = ggml_repeat_4d(ctx, t, dim, repeat, 1, 1);
        time = time ? ggml_concat(ctx, time, t, 1) : t;
    }
    time = ggml_add(ctx, time, dit.get("time_pos_embed"));
    ggml_tensor * cond = g.input(GGML_TYPE_F32, { cond_dim, (int64_t) image_tokens.size() / cond_dim, 1, 1 }, image_tokens);
    cond = g.linear("cond_proj_out", ggml_gelu(ctx, g.linear("cond_proj_in", cond)));
    ggml_tensor * latents = g.input(GGML_TYPE_F32, { LATENT_CHANNELS, LATENTS, 1, 1 }, x);
    ggml_tensor * h = ggml_concat(ctx, ggml_concat(ctx, g.linear("latent_proj", latents), cond, 1), time, 1);
    for (int i = 0; i < file.i32("dit.num_layers"); i++) {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        ggml_tensor * n = g.rms_norm(p + "norm1", h, eps);
        n = g.attention(g.rms_norm(p + "attn.norm_q", g.linear(p + "attn.to_q", n), 1e-8f), g.rms_norm(p + "attn.norm_k", g.linear(p + "attn.to_k", n), 1e-8f),
                        g.linear(p + "attn.to_v", n), nullptr);
        h = ggml_add(ctx, h, ggml_mul(ctx, g.linear(p + "attn.to_out.0", n), dit.get(p + "attn_scale")));
        n = g.rms_norm(p + "norm2", h, eps);
        n = g.linear(p + "ff.down_proj", ggml_swiglu_split(ctx, g.linear(p + "ff.gate_proj", n), g.linear(p + "ff.up_proj", n)));
        h = ggml_add(ctx, h, ggml_mul(ctx, n, dit.get(p + "ff_scale")));
    }
    h = ggml_cont(ctx, ggml_view_2d(ctx, h, dim, LATENTS, h->nb[1], 0));
    ggml_tensor * out = g.linear("proj_out", g.rms_norm("norm_out", h, eps));
    g.build({ out });

    for (int s = 0; s < steps; s++) {
        const float t0 = (float) s / steps, t1 = (float) (s + 1) / steps, t[3] = { t0, t1, t1 - t0 };
        for (int i = 0; i < 3; i++) {
            std::vector<float> f(2 * n_freqs);
            for (int64_t k = 0; k < n_freqs; k++) { f[k] = std::cos(t[i] * freqs[i][k]); f[n_freqs + k] = std::sin(t[i] * freqs[i][k]); }
            g.set(time_in[i], f);
        }
        g.set(latents, x);
        g.run();
        const std::vector<float> v = g.read(out);
        for (size_t i = 0; i < x.size(); i++) x[i] += (t1 - t0) * v[i];
    }
    return x;
}
