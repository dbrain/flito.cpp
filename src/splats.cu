#include "splats.hpp"
#include "splat_kernel.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>

Splats decode_splats(const Weights & file, const Component & gs, ggml_backend_t backend, const std::vector<float> & latents,
                     const std::vector<Voxel> & voxels, Attn attn) {
    if (file.i32("gs.gaussians_per_voxel") != PER_VOXEL || file.i32("gs.sh_degree") != 3) throw std::runtime_error("splat decoder: unsupported settings");
    Graph g(backend, gs, attn);
    ggml_tensor * x = voxel_queries(g, file, "gs", latents, voxels);
    ggml_tensor * shape = g.output_head("shape_head", x), * color = g.output_head("color_head", x);
    g.build({ shape, color });
    g.run();
    ggml_backend_synchronize(backend);

    Splats s;
    s.n = voxels.size() * PER_VOXEL;
    DeviceArray<Voxel> v(voxels.size());
    v.upload(voxels.data());
    DeviceArray<float> xyz(s.n * 3), scale(s.n * 3), rot(s.n * 4), opacity(s.n), sh(s.n * SH);
    splat_kernel<<<(unsigned) ((s.n + 255) / 256), 256>>>((const float *) shape->data, (const float *) color->data, v, (int) s.n,
        file.f32("gs.offset_scale"), file.f32("gs.scale_max"), file.f32("gs.scale_min"), file.f32("gs.opacity_bias"), xyz, scale, rot, opacity, sh);
    CUDA_CHECK(cudaGetLastError());
    auto host = [](const DeviceArray<float> & d, std::vector<float> & h) { h.resize(d.n); d.download(h.data()); };
    host(xyz, s.xyz); host(scale, s.scale); host(rot, s.rotation); host(opacity, s.opacity); host(sh, s.sh);
    return s;
}

void write_ply(const std::string & path, const Splats & s) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex %zu\n", s.n);
    for (const char * p : { "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2" }) fprintf(f, "property float %s\n", p);
    for (int i = 0; i < SH - 3; i++) fprintf(f, "property float f_rest_%d\n", i);
    for (const char * p : { "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" }) fprintf(f, "property float %s\n", p);
    fprintf(f, "end_header\n");
    bool ok = true;
    for (size_t i = 0; i < s.n; i++) {
        float r[62] = {};
        const float * sh = &s.sh[i * SH];
        for (int k = 0; k < 3; k++) {
            r[k] = s.xyz[i * 3 + k];
            r[6 + k] = sh[k];
            for (int j = 1; j < 16; j++) r[9 + k * 15 + j - 1] = sh[j * 3 + k];
            r[55 + k] = std::log(s.scale[i * 3 + k]);
        }
        const float o = std::min(std::max(s.opacity[i], 1e-6f), 1 - 1e-6f);
        r[54] = std::log(o / (1 - o));
        for (int k = 0; k < 4; k++) r[58 + k] = s.rotation[i * 4 + k];
        ok &= fwrite(r, sizeof r, 1, f) == 1;
    }
    if (fclose(f) != 0 || !ok) throw std::runtime_error("short write to " + path);
}
