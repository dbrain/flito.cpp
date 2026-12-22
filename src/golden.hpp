// Comparing meshes with the goldens; for the test programs.
#pragma once
#include "mesh_decoder.hpp"
#include "npy.hpp"
#include <algorithm>

inline Mesh golden_mesh(const std::string & dir) {
    Npy v = npy_load(dir + "/mesh_vertices.npy"), f = npy_load(dir + "/mesh_faces.npy");
    Mesh m;
    m.vertices.resize(v.shape[0]); m.faces.resize(f.shape[0]);
    memcpy(m.vertices.data(), v.f32(), v.raw.size());
    for (int64_t i = 0; i < f.size(); i++) m.faces[i / 3][i % 3] = (int32_t) f.i64()[i];
    return m;
}

// Same vertex numbering expected: compares positions one by one and faces as a set.
inline bool same_mesh(const Mesh & a, const Mesh & b) {
    printf("  vertices %zu / %zu, faces %zu / %zu (ours / golden)\n", a.vertices.size(), b.vertices.size(), a.faces.size(), b.faces.size());
    if (a.vertices.size() != b.vertices.size() || a.faces.size() != b.faces.size()) return false;
    Diff d = diff((int64_t) a.vertices.size() * 3, [&](int64_t i) { return a.vertices[i / 3][i % 3]; }, [&](int64_t i) { return b.vertices[i / 3][i % 3]; });
    print_diff("vertices", d);
    auto key = [](const Mesh & m) {
        std::vector<std::array<int32_t, 3>> f = m.faces;
        for (auto & t : f) std::rotate(t.begin(), std::min_element(t.begin(), t.end()), t.end()); // keeps the winding
        std::sort(f.begin(), f.end());
        return f;
    };
    auto fa = key(a), fb = key(b);
    std::vector<std::array<int32_t, 3>> common;
    std::set_intersection(fa.begin(), fa.end(), fb.begin(), fb.end(), std::back_inserter(common));
    printf("  faces in common: %zu of %zu\n", common.size(), fb.size());
    return !d.bad && d.max_abs < 1e-3 && common.size() >= fb.size() * 0.9999;
}

// Distance from every 8th vertex of a to the nearest vertex of b.
inline void surface_distance(const Mesh & a, const Mesh & b) {
    constexpr int N = 128;
    auto cell = [](float v) { return std::clamp((int) ((v + 1) * 0.5f * N), 0, N - 1); };
    std::vector<std::vector<int>> grid(N * N * N);
    for (size_t i = 0; i < b.vertices.size(); i++)
        grid[(cell(b.vertices[i][0]) * N + cell(b.vertices[i][1])) * N + cell(b.vertices[i][2])].push_back((int) i);
    std::vector<float> d;
    for (size_t i = 0; i < a.vertices.size(); i += 8) {
        const auto & p = a.vertices[i];
        float best = 1e9f;
        for (int x = std::max(0, cell(p[0]) - 1); x <= std::min(N - 1, cell(p[0]) + 1); x++)
        for (int y = std::max(0, cell(p[1]) - 1); y <= std::min(N - 1, cell(p[1]) + 1); y++)
        for (int z = std::max(0, cell(p[2]) - 1); z <= std::min(N - 1, cell(p[2]) + 1); z++)
            for (int j : grid[(x * N + y) * N + z]) {
                const auto & q = b.vertices[j];
                best = std::min(best, (p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2]));
            }
        d.push_back(std::min(std::sqrt(best), 1.0f / N)); // only neighbouring cells are searched, so this is a floor beyond one cell
    }
    std::sort(d.begin(), d.end());
    printf("  vertices %zu / %zu, faces %zu / %zu (ours / golden)\n", a.vertices.size(), b.vertices.size(), a.faces.size(), b.faces.size());
    printf("  distance to the golden surface (box is 2 wide, a cell is 0.0078): median %.6f  p99 %.6f  max %.6f\n",
           d[d.size() / 2], d[d.size() * 99 / 100], d.back());
}
