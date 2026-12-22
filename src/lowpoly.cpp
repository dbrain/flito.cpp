#include "model.hpp"
#include "meshoptimizer.h"
#include "xatlas.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <memory>

namespace {
using V3 = std::array<float, 3>;
V3 sub(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 unit(const V3 & a) { const float n = std::sqrt(dot(a, a)); return n > 1e-20f ? V3 { a[0] / n, a[1] / n, a[2] / n } : V3 { 0, 0, 0 }; }
void add(V3 & a, const V3 & b, float k) { for (int i = 0; i < 3; i++) a[i] += b[i] * k; }

template <class F> void parallel(int n, F f) { // f(0) ... f(n - 1), a thread each
    std::vector<std::thread> t;
    for (int i = 1; i < n; i++) t.emplace_back(f, i);
    f(0);
    for (std::thread & x : t) x.join();
}

// The mesh's triangles, or if there are far more than wanted, about SPARE times 'faces' of them: slabs of the mesh simplified
// side by side, their borders untouched. The rest is left to one pass over everything.
std::vector<unsigned> thinned(const Mesh & m, int faces) {
    constexpr int SPARE = 5, BINS = 1024;
    std::vector<unsigned> index(m.faces.size() * 3);
    memcpy(index.data(), m.faces.data(), index.size() * 4);
    const int slabs = (int) std::clamp(std::thread::hardware_concurrency(), 1u, 12u);
    if (slabs < 2 || m.faces.size() < (size_t) faces * SPARE * 3 / 2) return index;

    V3 lo = m.vertices[0], hi = lo;
    for (const V3 & v : m.vertices) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], v[k]); hi[k] = std::max(hi[k], v[k]); }
    int axis = 0;
    for (int k = 1; k < 3; k++) if (hi[k] - lo[k] > hi[axis] - lo[axis]) axis = k;
    auto bin = [&](const std::array<int32_t, 3> & f) { return std::min(BINS - 1, (int) ((m.vertices[f[0]][axis] - lo[axis]) / std::max(hi[axis] - lo[axis], 1e-9f) * BINS)); };
    std::vector<size_t> count(BINS, 0);
    for (auto & f : m.faces) count[bin(f)]++;
    std::vector<int> slab(BINS); // equally many faces in each
    size_t sum = 0;
    for (int b = 0; b < BINS; b++) { slab[b] = (int) std::min<size_t>(slabs - 1, sum * slabs / m.faces.size()); sum += count[b]; }

    std::vector<std::vector<unsigned>> part(slabs);
    parallel(slabs, [&](int s) {
        std::vector<int32_t> local(m.vertices.size(), -1);
        std::vector<unsigned> global, & i = part[s];
        std::vector<V3> v;
        for (auto & f : m.faces) if (slab[bin(f)] == s) for (int32_t g : f) {
            if (local[g] < 0) { local[g] = (int32_t) v.size(); v.push_back(m.vertices[g]); global.push_back((unsigned) g); }
            i.push_back((unsigned) local[g]);
        }
        if (i.empty()) return;
        const size_t want = (size_t) ((double) i.size() / 3 / m.faces.size() * faces * SPARE) * 3;
        i.resize(meshopt_simplify(i.data(), i.data(), i.size(), v[0].data(), v.size(), 12, want, 1.0f, meshopt_SimplifyLockBorder, nullptr));
        for (unsigned & x : i) x = global[x];
    });
    index.clear();
    for (auto & p : part) index.insert(index.end(), p.begin(), p.end());
    return index;
}

} // namespace

// Quadric simplification. Vertices move to the best place instead of staying on original ones. Keeps closed meshes closed.
Mesh simplify(const Mesh & m, int faces) {
    const auto t0 = std::chrono::steady_clock::now();
    Mesh out = m;
    std::vector<unsigned> index = thinned(m, faces);
    if (index.size() > (size_t) faces * 3) {
        const size_t n = meshopt_simplifyWithUpdate(index.data(), index.size(), out.vertices[0].data(), out.vertices.size(), 12, nullptr, 0,
                                                    nullptr, 0, nullptr, (size_t) faces * 3, 1.0f, 0, nullptr);
        index.resize(n);
    }
    std::vector<int32_t> renamed(m.vertices.size(), -1);
    Mesh r;
    for (size_t i = 0; i < index.size(); i += 3) {
        std::array<int32_t, 3> f;
        for (int k = 0; k < 3; k++) {
            int32_t & to = renamed[index[i + k]];
            if (to < 0) { to = (int32_t) r.vertices.size(); r.vertices.push_back(out.vertices[index[i + k]]); }
            f[k] = to;
        }
        r.faces.push_back(f);
    }
    if (r.faces.empty()) throw std::runtime_error("nothing left after simplifying");
    if (getenv("FLITO_PROFILE")) printf("    low poly: simplify   %6.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return r;
}

namespace {
std::vector<V3> vertex_normals(const Mesh & m) { // weighted by the angle at the vertex
    std::vector<V3> n(m.vertices.size(), V3 { 0, 0, 0 });
    for (auto & f : m.faces) {
        const V3 face = unit(cross(sub(m.vertices[f[1]], m.vertices[f[0]]), sub(m.vertices[f[2]], m.vertices[f[0]])));
        for (int k = 0; k < 3; k++) {
            const V3 a = unit(sub(m.vertices[f[(k + 1) % 3]], m.vertices[f[k]])), b = unit(sub(m.vertices[f[(k + 2) % 3]], m.vertices[f[k]]));
            add(n[f[k]], face, std::acos(std::min(1.0f, std::max(-1.0f, dot(a, b)))));
        }
    }
    for (V3 & v : n) { v = unit(v); if (v == V3 { 0, 0, 0 }) v = { 0, 0, 1 }; }
    return n;
}

void tangents(LowPoly & m) {
    std::vector<V3> t(m.position.size(), V3 { 0, 0, 0 }), b = t;
    for (auto & f : m.faces) {
        const V3 e1 = sub(m.position[f[1]], m.position[f[0]]), e2 = sub(m.position[f[2]], m.position[f[0]]);
        const float u1 = m.uv[f[1]][0] - m.uv[f[0]][0], v1 = m.uv[f[1]][1] - m.uv[f[0]][1], u2 = m.uv[f[2]][0] - m.uv[f[0]][0], v2 = m.uv[f[2]][1] - m.uv[f[0]][1];
        const float det = u1 * v2 - u2 * v1;
        if (std::fabs(det) < 1e-14f) continue;
        const V3 c = cross(e1, e2);
        const float area = std::sqrt(dot(c, c));
        V3 du, dv;
        for (int i = 0; i < 3; i++) { du[i] = (e1[i] * v2 - e2[i] * v1) / det; dv[i] = (e2[i] * u1 - e1[i] * u2) / det; }
        du = unit(du); dv = unit(dv);
        for (int k = 0; k < 3; k++) { add(t[f[k]], du, area); add(b[f[k]], dv, -area); } // v runs down, the bitangent up
    }
    m.tangent.resize(t.size());
    for (size_t i = 0; i < t.size(); i++) {
        const V3 & n = m.normal[i];
        V3 x = t[i];
        add(x, n, -dot(x, n));
        x = unit(x);
        if (x == V3 { 0, 0, 0 }) { x = std::fabs(n[0]) < 0.9f ? V3 { 1, 0, 0 } : V3 { 0, 1, 0 }; add(x, n, -dot(x, n)); x = unit(x); }
        m.tangent[i] = { x[0], x[1], x[2], dot(cross(n, x), b[i]) < 0 ? -1.0f : 1.0f };
    }
}
// Splits the faces into n equal, compact groups by halving along the longest axis.
std::vector<std::vector<int>> pieces(const Mesh & m, int n) {
    std::vector<V3> c(m.faces.size());
    std::vector<int> all(m.faces.size());
    for (size_t i = 0; i < c.size(); i++) {
        all[i] = (int) i;
        for (int k = 0; k < 3; k++) c[i][k] = m.vertices[m.faces[i][0]][k] + m.vertices[m.faces[i][1]][k] + m.vertices[m.faces[i][2]][k];
    }
    std::vector<std::vector<int>> out;
    std::function<void(int *, int *, int)> split = [&](int * a, int * b, int parts) {
        if (parts <= 1 || b - a < 64) { out.emplace_back(a, b); return; }
        V3 lo = c[*a], hi = lo;
        for (int * i = a; i < b; i++) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], c[*i][k]); hi[k] = std::max(hi[k], c[*i][k]); }
        int axis = 0;
        for (int k = 1; k < 3; k++) if (hi[k] - lo[k] > hi[axis] - lo[axis]) axis = k;
        int * mid = a + (b - a) * (ptrdiff_t) (parts / 2) / parts;
        std::nth_element(a, mid, b, [&](int x, int y) { return c[x][axis] < c[y][axis]; });
        split(a, mid, parts / 2);
        split(mid, b, parts - parts / 2);
    };
    split(all.data(), all.data() + all.size(), n);
    return out;
}
} // namespace

LowPoly unwrapped(const Mesh & m) {
    LowPoly r;
    r.position = m.vertices; r.faces = m.faces;
    r.normal = vertex_normals(m);
    r.of.resize(m.vertices.size());
    for (size_t i = 0; i < r.of.size(); i++) r.of[i] = (int32_t) i;
    r.vertices = m.vertices.size();
    r.open_edges = open_edges(m);
    return r;
}

LowPoly unwrap(const Mesh & m, int atlas) {
    const bool timed = getenv("FLITO_PROFILE");
    auto t0 = std::chrono::steady_clock::now();
    auto mark = [&](const char * what) {
        const auto t = std::chrono::steady_clock::now();
        if (timed) printf("    low poly: %-10s %6.1f ms\n", what, std::chrono::duration<double, std::milli>(t - t0).count());
        t0 = t;
    };
    const std::vector<V3> normals = vertex_normals(m);

    // xatlas grows the charts of one mesh on one thread, so it gets the model in pieces: many cores, few extra seams.
    const std::vector<std::vector<int>> parts = pieces(m, 2 * (int) std::clamp(std::thread::hardware_concurrency(), 1u, 12u)); // two per core: they differ in cost
    std::unique_ptr<xatlas::Atlas, void (*)(xatlas::Atlas *)> a(xatlas::Create(), xatlas::Destroy);
    std::vector<std::vector<int32_t>> global(parts.size()); // vertex of m for each vertex of a piece
    std::vector<int32_t> local(m.vertices.size(), -1);
    for (size_t p = 0; p < parts.size(); p++) {
        std::vector<V3> v, n;
        std::vector<uint32_t> index;
        for (int f : parts[p]) for (int32_t i : m.faces[f]) {
            if (local[i] < 0) { local[i] = (int32_t) v.size(); v.push_back(m.vertices[i]); n.push_back(normals[i]); global[p].push_back(i); }
            index.push_back((uint32_t) local[i]);
        }
        for (int32_t i : global[p]) local[i] = -1;
        xatlas::MeshDecl d;
        d.vertexCount = (uint32_t) v.size();
        d.vertexPositionData = v.data(); d.vertexPositionStride = 12;
        d.vertexNormalData = n.data(); d.vertexNormalStride = 12;
        d.indexCount = (uint32_t) index.size();
        d.indexData = index.data();
        d.indexFormat = xatlas::IndexFormat::UInt32;
        const xatlas::AddMeshError e = xatlas::AddMesh(a.get(), d, (uint32_t) parts.size());
        if (e != xatlas::AddMeshError::Success) throw std::runtime_error(std::string("xatlas: ") + xatlas::StringForEnum(e));
    }
    xatlas::PackOptions pack;
    pack.resolution = atlas / 2; // packing on every second texel is three times faster and wastes about 1% more
    pack.padding = std::max(1, atlas / 1024);
    mark("pieces");
    xatlas::ComputeCharts(a.get());
    mark("charts");
    xatlas::PackCharts(a.get(), pack);
    mark("pack");
    if (a->atlasCount != 1) throw std::runtime_error("the unwrap did not fit one atlas");

    LowPoly r;
    r.vertices = m.vertices.size();
    r.open_edges = open_edges(m);
    const float side = (float) std::max(a->width, a->height);
    for (uint32_t p = 0; p < a->meshCount; p++) {
        const xatlas::Mesh & x = a->meshes[p];
        const int first = (int) r.position.size();
        r.charts += (int) x.chartCount;
        for (uint32_t i = 0; i < x.vertexCount; i++) {
            const xatlas::Vertex & v = x.vertexArray[i];
            r.position.push_back(m.vertices[global[p][v.xref]]);
            r.normal.push_back(normals[global[p][v.xref]]);
            r.of.push_back(global[p][v.xref]);
            r.uv.push_back({ v.uv[0] / side, v.uv[1] / side });
        }
        for (uint32_t i = 0; i < x.indexCount; i += 3)
            r.faces.push_back({ first + (int) x.indexArray[i], first + (int) x.indexArray[i + 1], first + (int) x.indexArray[i + 2] });
    }
    double used = 0;
    for (auto & f : r.faces) used += std::fabs((r.uv[f[1]][0] - r.uv[f[0]][0]) * (r.uv[f[2]][1] - r.uv[f[0]][1]) - (r.uv[f[1]][1] - r.uv[f[0]][1]) * (r.uv[f[2]][0] - r.uv[f[0]][0])) / 2;
    r.atlas_used = (float) used;
    tangents(r);
    mark("rest");
    return r;
}
