#include "voxel_queries.hpp"
#include <algorithm>
#include <cmath>
#include <map>

namespace {
// Voxels grouped into cubic windows of 8 voxels, offset by 'shift' voxels, padded to the longest one.
struct Windows {
    int64_t len = 0, count = 0;
    std::vector<int32_t> gather;     // [count * len] voxel of each slot (0 where padded)
    std::vector<int32_t> scatter;    // [n] slot of each voxel
    std::vector<ggml_fp16_t> mask;   // [count][len][len]: 0 or -inf over the keys

    Windows(const std::vector<Voxel> & voxels, int shift) {
        std::map<std::array<int, 3>, std::vector<int32_t>> cells;
        for (size_t i = 0; i < voxels.size(); i++)
            cells[{ (voxels[i].x + shift) >> 3, (voxels[i].y + shift) >> 3, (voxels[i].z + shift) >> 3 }].push_back((int32_t) i);
        count = (int64_t) cells.size();
        for (auto & c : cells) len = std::max<int64_t>(len, c.second.size());
        gather.assign(count * len, 0);
        scatter.resize(voxels.size());
        mask.assign(count * len * len, ggml_fp32_to_fp16(-INFINITY));
        int64_t k = 0;
        for (auto & c : cells) {
            for (size_t i = 0; i < c.second.size(); i++) {
                gather[k * len + i] = c.second[i];
                scatter[c.second[i]] = (int32_t) (k * len + i);
            }
            for (int64_t q = 0; q < len; q++) std::fill_n(&mask[(k * len + q) * len], c.second.size(), (ggml_fp16_t) 0);
            k++;
        }
    }
};

} // namespace

void fourier(const float p[3], int freqs, float max_log2, float * out) {
    for (int a = 0; a < 3; a++) {
        out[a] = p[a];
        for (int f = 0; f < freqs; f++) {
            const float angle = p[a] * std::exp2((float) f * (max_log2 / (float) (freqs - 1)));
            out[3 + a * freqs + f]             = std::sin(angle);
            out[3 + 3 * freqs + a * freqs + f] = std::cos(angle);
        }
    }
}

ggml_tensor * voxel_queries(Graph & g, const Weights & file, const std::string & prefix, const std::vector<float> & latents,
                            const std::vector<Voxel> & voxels) {
    ggml_context * ctx = g.ctx;
    const int64_t n = (int64_t) voxels.size(), dim = file.i32(prefix + ".hidden_dim"), channels = file.i32(prefix + ".latent_channels");
    const int layers = file.i32(prefix + ".num_layers"), freqs = file.i32(prefix + ".num_pos_freqs");
    const float max_log2 = file.f32(prefix + ".max_pos_freq_log2");
    GGML_ASSERT(file.i32(prefix + ".num_self_attention") == 2);
    g.heads = file.i32(prefix + ".num_attention_heads");

    const int64_t embed = 3 + 6 * freqs;
    std::vector<float> pos(n * embed);
    for (int64_t i = 0; i < n; i++) {
        const float p[3] = { (voxels[i].x + 0.5f) / 32.0f - 1.0f, (voxels[i].y + 0.5f) / 32.0f - 1.0f, (voxels[i].z + 0.5f) / 32.0f - 1.0f };
        fourier(p, freqs, max_log2, &pos[i * embed]);
    }
    ggml_tensor * x = g.output_head("query_head", g.linear("query_proj", g.input(GGML_TYPE_F32, { embed, n, 1, 1 }, pos)));

    ggml_tensor * lat = g.input(GGML_TYPE_F32, { channels, (int64_t) latents.size() / channels, 1, 1 }, latents);
    struct Partition { int64_t len, count; ggml_tensor * gather, * scatter, * mask; } parts[2];
    for (int s = 0; s < 2; s++) {
        Windows win(voxels, s * 4);
        parts[s] = { win.len, win.count, g.input(GGML_TYPE_I32, { win.count * win.len, 1, 1, 1 }, win.gather),
                     g.input(GGML_TYPE_I32, { n, 1, 1, 1 }, win.scatter),
                     g.input(GGML_TYPE_F16, { win.len, win.len, 1, win.count }, win.mask) };
    }

    for (int b = 0; b < layers; b++) {
        const std::string p = "blocks." + std::to_string(b) + ".", c = p + "cross_attn";
        ggml_tensor * q = g.layer_norm(c + ".norm_query_in", x, 1e-5f);
        ggml_tensor * k = g.layer_norm(c + ".norm_context_in", g.linear(p + "context_proj", lat), 1e-5f);
        ggml_tensor * r = g.attention(g.rms_norm(c + ".norm_q", g.linear(c + ".to_q", q), 1e-8f),
                                      g.rms_norm(c + ".norm_k", g.linear(c + ".to_k", k), 1e-8f), g.linear(c + ".to_v", k), nullptr);
        x = ggml_add(ctx, x, g.linear(c + ".to_out.0", r));
        x = ggml_add(ctx, x, g.swiglu(p + "cross_ff", g.layer_norm(p + "cross_norm", x, 1e-6f)));
        for (int s = 0; s < 2; s++) {
            const std::string i = std::to_string(s), a = p + "attns." + i;
            const Partition & part = parts[s];
            auto windowed = [&](ggml_tensor * t) {
                return ggml_reshape_4d(ctx, ggml_get_rows(ctx, t, part.gather), dim, part.len, 1, part.count);
            };
            ggml_tensor * h = g.layer_norm(p + "norms1." + i, x, 1e-6f);
            r = g.attention(windowed(g.rms_norm(a + ".norm_q", g.linear(a + ".to_q", h), 1e-8f)),
                            windowed(g.rms_norm(a + ".norm_k", g.linear(a + ".to_k", h), 1e-8f)), windowed(g.linear(a + ".to_v", h)), part.mask);
            r = ggml_get_rows(ctx, ggml_reshape_2d(ctx, r, dim, part.len * part.count), part.scatter);
            x = ggml_add(ctx, x, g.linear(a + ".to_out.0", r));
            x = ggml_add(ctx, x, g.swiglu(p + "ffs." + i, g.layer_norm(p + "norms2." + i, x, 1e-6f)));
        }
    }
    return x;
}
