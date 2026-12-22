#include "occupancy.hpp"
#include <cmath>

std::vector<float> voxel_structure(const Weights & file, const Component & vox, const std::string & prefix, ggml_backend_t backend,
                                   const std::vector<float> & latents, Attn attn) {
    const int64_t dim = file.i32(prefix + ".hidden_dim"), res = file.i32(prefix + ".resolution"), n = res * res * res;
    const int64_t channels = file.i32(prefix + ".latent_channels");
    const int freqs = (int) dim / 4;
    const int64_t embed = 3 + 6 * freqs;
    Graph g(backend, vox, attn);
    ggml_context * ctx = g.ctx;
    g.heads = file.i32(prefix + ".num_attention_heads");

    std::vector<float> pos(n * embed);
    for (int64_t i = 0; i < n; i++) {
        auto center = [&](int64_t k) { return (k + 0.5f) * (2.0f / res) - 1.0f; };
        const float p[3] = { center(i / (res * res)), center(i / res % res), center(i % res) };
        fourier(p, freqs, std::log2((float) res) + 1.0f, &pos[i * embed]);
    }
    ggml_tensor * tokens = g.linear("proj_in", g.input(GGML_TYPE_F32, { channels, (int64_t) latents.size() / channels, 1, 1 }, latents));
    ggml_tensor * x = ggml_add(ctx, g.linear("pos_proj", g.input(GGML_TYPE_F32, { embed, n, 1, 1 }, pos)),
                               ggml_reshape_2d(ctx, vox.get("query_embed"), dim, n));
    auto attention = [&](const std::string & a, ggml_tensor * q, ggml_tensor * k) {
        return g.linear(a + ".to_out.0", g.attention(g.rms_norm(a + ".norm_q", g.linear(a + ".to_q", q), 1e-8f),
                                                     g.rms_norm(a + ".norm_k", g.linear(a + ".to_k", k), 1e-8f), g.linear(a + ".to_v", k), nullptr));
    };
    auto mlp = [&](const std::string & m, ggml_tensor * h) { return g.linear(m + ".fc2", ggml_gelu(ctx, g.linear(m + ".fc1", h))); };
    for (int b = 0; b < file.i32(prefix + ".num_layers"); b++) {
        const std::string p = "blocks." + std::to_string(b) + ".", c = p + "cross_attn";
        x = ggml_add(ctx, x, attention(c, g.layer_norm(c + ".norm_query_in", x, 1e-5f), g.layer_norm(c + ".norm_context_in", tokens, 1e-5f)));
        x = ggml_add(ctx, x, mlp(p + "cross_ff", g.layer_norm(p + "cross_norm", x, 1e-6f)));
        for (int s = 0; s < file.i32(prefix + ".num_self_attention"); s++) {
            const std::string i = std::to_string(s);
            ggml_tensor * h = g.layer_norm(p + "norms1." + i, x, 1e-6f);
            x = ggml_add(ctx, x, attention(p + "attns." + i, h, h));
            x = ggml_add(ctx, x, mlp(p + "ffs." + i, g.layer_norm(p + "norms2." + i, x, 1e-6f)));
        }
    }
    x = g.linear("proj_out", g.layer_norm("norm_out", x, 1e-6f));
    g.build({ x });
    g.run();
    return g.read(x);
}

std::vector<Voxel> occupied(const float * p) {
    std::vector<Voxel> v;
    for (int x = 0; x < 64; x++) for (int y = 0; y < 64; y++) for (int z = 0; z < 64; z++)
        if (p[(z * 64 + y) * 64 + x] >= 0) v.push_back({ x, y, z });
    return v;
}
