#include "glb.hpp"
#include <algorithm>
#include <cstdio>

void write_glb(const std::string & path, const Mesh & m) {
    if (m.faces.empty()) throw std::runtime_error("empty mesh, not writing " + path);
    std::vector<std::array<float, 3>> v(m.vertices.size());
    std::array<float, 3> lo { 1e9f, 1e9f, 1e9f }, hi { -1e9f, -1e9f, -1e9f };
    for (size_t i = 0; i < v.size(); i++) {
        v[i] = { m.vertices[i][0], m.vertices[i][2], -m.vertices[i][1] };
        for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], v[i][a]); hi[a] = std::max(hi[a], v[i][a]); }
    }
    const uint32_t nv = v.size() * 12, nf = m.faces.size() * 12;
    char head[1024];
    int n = snprintf(head, sizeof head,
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"flito.cpp\"},\"buffers\":[{\"byteLength\":%u}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteLength\":%u,\"target\":34962},{\"buffer\":0,\"byteOffset\":%u,\"byteLength\":%u,\"target\":34963}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%.9g,%.9g,%.9g],\"max\":[%.9g,%.9g,%.9g]},"
        "{\"bufferView\":1,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1}]}],\"nodes\":[{\"mesh\":0}],\"scenes\":[{\"nodes\":[0]}],\"scene\":0}",
        nv + nf, nv, nv, nf, v.size(), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], m.faces.size() * 3);
    while (n % 4) head[n++] = ' ';
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint32_t a[5] = { 0x46546C67, 2, 28u + n + nv + nf, (uint32_t) n, 0x4E4F534A }, b[2] = { nv + nf, 0x004E4942 };
    bool ok = fwrite(a, 4, 5, f) == 5 && fwrite(head, 1, n, f) == (size_t) n && fwrite(b, 4, 2, f) == 2 &&
              fwrite(v.data(), 1, nv, f) == nv && fwrite(m.faces.data(), 1, nf, f) == nf;
    if (fclose(f) != 0 || !ok) throw std::runtime_error("short write to " + path);
}
