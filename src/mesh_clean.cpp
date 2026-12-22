#include "mesh_decoder.hpp"
#include <algorithm>
#include <numeric>

int drop_flakes(Mesh & m, float share) {
    std::vector<int32_t> parent(m.vertices.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int32_t i) { while (parent[i] != i) i = parent[i] = parent[parent[i]]; return i; };
    for (auto & f : m.faces) { const int32_t a = root(f[0]); parent[root(f[1])] = a; parent[root(f[2])] = a; }
    std::vector<int32_t> faces(m.vertices.size(), 0);
    for (auto & f : m.faces) faces[root(f[0])]++;
    const double least = share * (double) m.faces.size();
    int dropped = 0;
    for (int32_t n : faces) dropped += n > 0 && n < least;

    std::vector<int32_t> renamed(m.vertices.size(), -1);
    Mesh out;
    for (auto & f : m.faces) {
        if (faces[root(f[0])] < least) continue;
        std::array<int32_t, 3> g;
        for (int k = 0; k < 3; k++) {
            int32_t & r = renamed[f[k]];
            if (r < 0) { r = (int32_t) out.vertices.size(); out.vertices.push_back(m.vertices[f[k]]); }
            g[k] = r;
        }
        out.faces.push_back(g);
    }
    m = std::move(out);
    return dropped;
}

size_t open_edges(const Mesh & m) {
    std::vector<uint64_t> e;
    e.reserve(m.faces.size() * 3);
    for (auto & f : m.faces) for (int k = 0; k < 3; k++) {
        const uint64_t a = f[k], b = f[(k + 1) % 3];
        e.push_back(a < b ? a << 33 | b << 1 : b << 33 | a << 1 | 1); // last bit: direction
    }
    std::sort(e.begin(), e.end());
    size_t open = 0;
    for (size_t i = 0, j; i < e.size(); i = j) {
        int along = 0, against = 0;
        for (j = i; j < e.size() && e[j] >> 1 == e[i] >> 1; j++) (e[j] & 1 ? against : along)++;
        open += along != against;
    }
    return open;
}
