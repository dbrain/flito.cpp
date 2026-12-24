#include "gltf.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

using nlohmann::json;
using V3d = std::array<double, 3>;
using Quat = std::array<double, 4>;  // x, y, z, w
using M4 = std::array<double, 16>;   // column by column

namespace {
constexpr int FLOAT = 5126, U8 = 5121, U16 = 5123, U32 = 5125, VERTICES = 34962, INDICES = 34963;

Quat times(const Quat & a, const Quat & b) {
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
             a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
Quat conj(const Quat & q) { return { -q[0], -q[1], -q[2], q[3] }; }
Quat unit(Quat q) { const double l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]); if (!(l > 1e-12)) return { 0, 0, 0, 1 }; for (double & c : q) c /= l; return q; }
V3d rotate(const Quat & q, const V3d & v) { const Quat r = times(times(q, { v[0], v[1], v[2], 0 }), conj(q)); return { r[0], r[1], r[2] }; }
Quat from_y(const V3d & d) { // the shortest turn from +y to d
    const double l = std::max(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-12), c = d[1] / l;
    if (c < -0.999999) return { 1, 0, 0, 0 };
    const double w = std::sqrt((1 + c) / 2);
    return { d[2] / l / (2 * w), 0, -d[0] / l / (2 * w), w };
}
M4 identity() { return { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 }; }
M4 times(const M4 & a, const M4 & b) {
    M4 r {};
    for (int c = 0; c < 4; c++) for (int k = 0; k < 4; k++) for (int i = 0; i < 4; i++) r[c * 4 + i] += a[k * 4 + i] * b[c * 4 + k];
    return r;
}
M4 matrix(const V3d & t, const Quat & q, const V3d & s) {
    M4 m = identity();
    for (int c = 0; c < 3; c++) { V3d e {}; e[c] = s[c]; const V3d r = rotate(q, e); for (int i = 0; i < 3; i++) m[c * 4 + i] = r[i]; m[12 + c] = t[c]; }
    return m;
}
V3d moved(const M4 & m, const V3d & p) { V3d r; for (int i = 0; i < 3; i++) r[i] = m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i]; return r; }
M4 inverse(const M4 & m) { // of an affine one
    M4 r = identity();
    auto a = [&](int i, int c) { return m[c * 4 + i]; };
    const double det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    if (!(std::fabs(det) > 1e-30)) throw std::runtime_error("a node of the model is scaled to nothing");
    for (int i = 0; i < 3; i++) for (int c = 0; c < 3; c++)
        r[c * 4 + i] = (a((c + 1) % 3, (i + 1) % 3) * a((c + 2) % 3, (i + 2) % 3) - a((c + 1) % 3, (i + 2) % 3) * a((c + 2) % 3, (i + 1) % 3)) / det;
    for (int i = 0; i < 3; i++) r[12 + i] = -(r[i] * m[12] + r[4 + i] * m[13] + r[8 + i] * m[14]);
    return r;
}
Quat rotation(const M4 & m) { // its scale left out
    double x[3][3];
    for (int c = 0; c < 3; c++) { const double l = std::max(std::sqrt(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]), 1e-30); for (int i = 0; i < 3; i++) x[i][c] = m[c * 4 + i] / l; }
    const double t = x[0][0] + x[1][1] + x[2][2];
    if (t > 0) return unit({ x[2][1] - x[1][2], x[0][2] - x[2][0], x[1][0] - x[0][1], 1 + t });
    const int i = x[0][0] > x[1][1] ? (x[0][0] > x[2][2] ? 0 : 2) : (x[1][1] > x[2][2] ? 1 : 2), j = (i + 1) % 3, k = (i + 2) % 3;
    Quat q;
    q[i] = 1 + x[i][i] - x[j][j] - x[k][k]; q[j] = x[j][i] + x[i][j]; q[k] = x[k][i] + x[i][k]; q[3] = x[k][j] - x[j][k];
    return unit(q);
}

// glTF is y up, the decoder z up and looking along +x.
V3d to_gl(const V3d & p, Front f) {
    switch (f) {
        case Front::X:      return { p[0], p[2], -p[1] };
        case Front::MinusX: return { -p[0], p[2], p[1] };
        case Front::MinusZ: return { -p[1], p[2], -p[0] };
        default:            return { p[1], p[2], p[0] };
    }
}
V3d to_gl(const std::array<float, 3> & p, Front f) { return to_gl(V3d { p[0], p[1], p[2] }, f); }
std::array<float, 3> floats(const V3d & v) { return { (float) v[0], (float) v[1], (float) v[2] }; }
std::array<float, 3> from_gl(const V3d & p, Front f) {
    switch (f) {
        case Front::X:      return { (float) p[0], (float) -p[2], (float) p[1] };
        case Front::MinusX: return { (float) -p[0], (float) p[2], (float) p[1] };
        case Front::MinusZ: return { (float) -p[2], (float) -p[0], (float) p[1] };
        default:            return { (float) p[2], (float) p[0], (float) p[1] };
    }
}

const json & at(const json & list, int64_t i, const char * what) {
    if (!list.is_array() || i < 0 || i >= (int64_t) list.size()) throw std::runtime_error(std::string("the model refers to a missing ") + what);
    return list[i];
}
const json & part(const json & o, const char * name) { static const json none = json::array(); const auto i = o.find(name); return i == o.end() ? none : *i; }

struct View { const uint8_t * data; size_t stride, count; int component; };
View view_of(const Gltf & g, int64_t accessor, const char * type, int width) {
    const json & a = at(part(g.doc, "accessors"), accessor, "accessor");
    if (a.contains("sparse") || !a.contains("bufferView")) throw std::runtime_error("sparse data in the model is not supported");
    if (a.at("type") != type) throw std::runtime_error("the model has an accessor of an unexpected type");
    const json & v = at(part(g.doc, "bufferViews"), a.at("bufferView").get<int64_t>(), "buffer view");
    const int component = a.at("componentType").get<int>(), size = component == U8 ? 1 : component == U16 ? 2 : component == U32 || component == FLOAT ? 4 : 0;
    if (!size) throw std::runtime_error("the model has data of an unsupported type");
    if (v.value("buffer", 0) != 0) throw std::runtime_error("the model's data is not all inside the file");
    const int64_t start = v.value("byteOffset", (int64_t) 0), length = v.at("byteLength").get<int64_t>(), offset = a.value("byteOffset", (int64_t) 0),
                  stride = v.value("byteStride", (int64_t) size * width), count = a.at("count").get<int64_t>(), total = (int64_t) g.bin.size();
    if (start < 0 || length < 0 || start > total || length > total - start || offset < 0 || offset > length || stride < size * width || stride > 4096 || count < 1 ||
        count > (int64_t) 1 << 28 || (count - 1) * stride + size * width > length - offset) throw std::runtime_error("the model's data is cut short");
    return { g.bin.data() + start + offset, (size_t) stride, (size_t) count, component };
}

struct Node { int parent = -1; bool seen = false; M4 world = identity(); };
std::vector<Node> tree(const Gltf & g) { // of the scene that is shown
    const json & nodes = part(g.doc, "nodes");
    std::vector<Node> r(nodes.size());
    std::vector<std::pair<int64_t, int>> open;
    const json & roots = part(at(part(g.doc, "scenes"), g.doc.value("scene", 0), "scene"), "nodes");
    for (auto i = roots.rbegin(); i != roots.rend(); ++i) open.push_back({ i->get<int64_t>(), -1 });
    while (!open.empty()) {
        const auto [i, parent] = open.back();
        open.pop_back();
        const json & n = at(nodes, i, "node");
        if (r[i].seen) throw std::runtime_error("the model's nodes do not form a tree");
        M4 m = identity();
        if (n.contains("matrix")) m = n["matrix"].get<M4>();
        else m = matrix(n.value("translation", V3d { 0, 0, 0 }), unit(n.value("rotation", Quat { 0, 0, 0, 1 })), n.value("scale", V3d { 1, 1, 1 }));
        r[i] = { parent, true, parent < 0 ? m : times(r[parent].world, m) };
        const json & c = part(n, "children");
        for (auto k = c.rbegin(); k != c.rend(); ++k) open.push_back({ k->get<int64_t>(), (int) i });
    }
    return r;
}
std::vector<int> mesh_nodes(const Gltf & g, const std::vector<Node> & t) {
    std::vector<int> r;
    for (size_t i = 0; i < t.size(); i++) if (t[i].seen && g.doc["nodes"][i].contains("mesh")) r.push_back((int) i);
    return r;
}

int add_accessor(Gltf & g, const void * p, size_t count, const char * type, int width, int component, int target) {
    g.bin.resize((g.bin.size() + 3) / 4 * 4);
    const size_t bytes = count * width * (component == U16 ? 2 : 4);
    json v = { {"buffer", 0}, {"byteOffset", g.bin.size()}, {"byteLength", bytes} };
    if (target) v["target"] = target;
    g.bin.insert(g.bin.end(), (const uint8_t *) p, (const uint8_t *) p + bytes);
    g.doc["bufferViews"].push_back(std::move(v));
    g.doc["accessors"].push_back({ {"bufferView", g.doc["bufferViews"].size() - 1}, {"componentType", component}, {"count", count}, {"type", type} });
    return (int) g.doc["accessors"].size() - 1;
}

struct Joints { std::vector<int> node; Skeleton skeleton; std::vector<Quat> rest, above; std::vector<M4> parent; std::vector<char> leaf; }; // rest turns in the world, of the joint and of the node above it
Joints joints_of(const Gltf & g, Front front) {
    if (!has_skeleton(g)) throw std::runtime_error("the model has no skeleton");
    const std::vector<Node> t = tree(g);
    std::vector<char> is(t.size());
    for (const json & s : g.doc["skins"]) for (const json & j : s.at("joints")) { at(g.doc["nodes"], j.get<int64_t>(), "node"); is[j.get<int64_t>()] = 1; }
    Joints r;
    // In the order of the skin's list, except that parents come before their children.
    std::vector<int> list, number(t.size(), -1);
    for (const json & s : g.doc["skins"]) for (const json & j : s["joints"]) {
        const int i = j.get<int>();
        if (!t[i].seen || !is[i]) continue;
        is[i] = 0;
        list.push_back(i);
    }
    for (int i : list) is[i] = 1;
    for (bool more = true; more;) {
        more = false;
        for (int & i : list) if (i >= 0) {
            int above = t[i].parent;
            while (above >= 0 && !is[above]) above = t[above].parent;
            if (above >= 0 && number[above] < 0) continue;
            number[i] = (int) r.node.size();
            r.node.push_back(i);
            r.skeleton.joints.push_back(from_gl({ t[i].world[12], t[i].world[13], t[i].world[14] }, front));
            r.skeleton.parents.push_back(above < 0 ? number[i] : number[above]);
            r.rest.push_back(rotation(t[i].world));
            r.parent.push_back(t[i].parent < 0 ? identity() : t[t[i].parent].world);
            r.above.push_back(rotation(r.parent.back()));
            i = -1;
            more = true;
        }
    }
    if (r.node.empty()) throw std::runtime_error("the model's skeleton is not part of its scene");
    r.leaf.assign(r.node.size(), 1);
    for (size_t i = 0; i < r.node.size(); i++) {
        if (r.skeleton.parents[i] == (int) i && i) throw std::runtime_error("the model's skeleton has more than one root");
        if (i) r.leaf[r.skeleton.parents[i]] = 0;
    }
    return r;
}
} // namespace

Gltf read_glb(const void * bytes, size_t n) try {
    const uint8_t * b = (const uint8_t *) bytes;
    auto word = [&](size_t o) { uint32_t v; memcpy(&v, b + o, 4); return v; };
    if (n < 20 || word(0) != 0x46546C67 || word(4) != 2) throw std::runtime_error("not a .glb file");
    Gltf g;
    bool have = false;
    for (size_t o = 12; o + 8 <= n;) {
        const size_t length = word(o), kind = word(o + 4);
        if (length > n - o - 8) throw std::runtime_error("the .glb file is cut short");
        if (kind == 0x4E4F534A && !have) { g.doc = json::parse(b + o + 8, b + o + 8 + length); have = true; }
        else if (kind == 0x004E4942 && g.bin.empty()) g.bin.assign(b + o + 8, b + o + 8 + length);
        o += 8 + (length + 3) / 4 * 4;
    }
    if (!g.doc.is_object() || g.doc.value("buffers", json::array()).size() != 1 || g.doc["buffers"][0].contains("uri")) throw std::runtime_error("the model's data is not all inside the file");
    for (const json & e : part(g.doc, "extensionsRequired")) {
        const std::string s = e.get<std::string>();
        if (s == "KHR_draco_mesh_compression" || s == "EXT_meshopt_compression" || s == "KHR_meshopt_compression" || s == "KHR_mesh_quantization") throw std::runtime_error("the model is compressed (" + s + "); save it without that");
    }
    return g;
} catch (const json::exception & e) { throw std::runtime_error(std::string("not a usable .glb file: ") + e.what()); }

std::vector<uint8_t> glb_bytes(const Gltf & g) {
    const size_t bin = (g.bin.size() + 3) / 4 * 4;
    json doc = g.doc;
    doc["buffers"][0]["byteLength"] = bin;
    std::string text = doc.dump(-1, ' ', false, json::error_handler_t::replace);
    text.resize((text.size() + 3) / 4 * 4, ' ');
    const uint32_t head[5] = { 0x46546C67, 2, (uint32_t) (28 + text.size() + bin), (uint32_t) text.size(), 0x4E4F534A }, mid[2] = { (uint32_t) bin, 0x004E4942 };
    std::vector<uint8_t> out(head[2]);
    memcpy(out.data(), head, 20);
    memcpy(out.data() + 20, text.data(), text.size());
    memcpy(out.data() + 20 + text.size(), mid, 8);
    memcpy(out.data() + 28 + text.size(), g.bin.data(), g.bin.size());
    return out;
}

Gltf model_gltf(const LowPoly & m, const Textures & t, Front front) {
    const bool color = !t.color.empty(), bumps = !t.normal.empty();
    Gltf g;
    g.doc["asset"] = { {"version", "2.0"}, {"generator", "flito.cpp"} };
    if (front == Front::Z) g.doc["asset"]["extras"]["forward_axis"] = "+Z";
    g.doc["scene"] = 0;
    g.doc["scenes"][0]["nodes"][0] = 0;
    g.doc["nodes"][0]["mesh"] = 0;
    g.doc["buffers"][0]["byteLength"] = 0;
    const size_t n = m.position.size();
    std::vector<std::array<float, 3>> p(n), nrm(n);
    std::array<float, 3> lo { 1e9f, 1e9f, 1e9f }, hi { -1e9f, -1e9f, -1e9f };
    for (size_t i = 0; i < n; i++) {
        p[i] = floats(to_gl(m.position[i], front));
        nrm[i] = floats(to_gl(m.normal[i], front));
        for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], p[i][a]); hi[a] = std::max(hi[a], p[i][a]); }
    }
    json attributes;
    attributes["POSITION"] = add_accessor(g, p.data(), n, "VEC3", 3, FLOAT, VERTICES);
    g.doc["accessors"].back()["min"] = lo; g.doc["accessors"].back()["max"] = hi;
    attributes["NORMAL"] = add_accessor(g, nrm.data(), n, "VEC3", 3, FLOAT, VERTICES);
    if (color) attributes["TEXCOORD_0"] = add_accessor(g, m.uv.data(), n, "VEC2", 2, FLOAT, VERTICES);
    if (bumps) {
        std::vector<std::array<float, 4>> tan(n);
        for (size_t i = 0; i < n; i++) { const auto v = floats(to_gl(std::array<float, 3> { m.tangent[i][0], m.tangent[i][1], m.tangent[i][2] }, front)); tan[i] = { v[0], v[1], v[2], m.tangent[i][3] }; }
        attributes["TANGENT"] = add_accessor(g, tan.data(), n, "VEC4", 4, FLOAT, VERTICES);
    }
    const int index = add_accessor(g, m.faces.data(), m.faces.size() * 3, "SCALAR", 1, U32, INDICES);
    json look = { {"metallicFactor", 0}, {"roughnessFactor", 1} }, material;
    auto picture = [&](const std::vector<uint8_t> & jpeg) {
        g.bin.resize((g.bin.size() + 3) / 4 * 4);
        g.doc["bufferViews"].push_back({ {"buffer", 0}, {"byteOffset", g.bin.size()}, {"byteLength", jpeg.size()} });
        g.bin.insert(g.bin.end(), jpeg.begin(), jpeg.end());
        g.doc["images"].push_back({ {"bufferView", g.doc["bufferViews"].size() - 1}, {"mimeType", "image/jpeg"} });
        g.doc["textures"].push_back({ {"source", g.doc["images"].size() - 1}, {"sampler", 0} });
        g.doc["samplers"][0] = { {"magFilter", 9729}, {"minFilter", 9987}, {"wrapS", 33071}, {"wrapT", 33071} };
        json r;
        r["index"] = g.doc["textures"].size() - 1;
        return r;
    };
    if (color) look["baseColorTexture"] = picture(t.color);
    if (bumps) material["normalTexture"] = picture(t.normal);
    material["pbrMetallicRoughness"] = look;
    g.doc["materials"][0] = material;
    g.doc["meshes"][0]["primitives"][0] = { {"attributes", attributes}, {"indices", index}, {"material", 0} };
    return g;
}

Front front_of(const Gltf & g) {
    const json asset = g.doc.value("asset", json::object());
    if (asset.value("generator", "") != "flito.cpp") return Front::Z;
    for (const json & n : part(g.doc, "nodes")) if (n.value("extras", json::object()).value("forward_axis", "") == "-Z") return Front::MinusZ; // game_asset.cpp turned it
    return asset.value("extras", json::object()).value("forward_axis", "") == "+Z" ? Front::Z : Front::X; // before December 2026
}
Front front_named(const std::string & name) {
    if (name == "x") return Front::X;
    if (name == "z") return Front::Z;
    if (name == "-x") return Front::MinusX;
    if (name == "-z") return Front::MinusZ;
    throw std::runtime_error("front must be x, z, -x or -z");
}
bool has_skeleton(const Gltf & g) { return !part(g.doc, "skins").empty(); }

Mesh surface(const Gltf & g, Front front) try {
    Mesh r;
    const std::vector<Node> t = tree(g);
    for (int i : mesh_nodes(g, t)) for (const json & p : at(part(g.doc, "meshes"), g.doc["nodes"][i]["mesh"].get<int64_t>(), "mesh").at("primitives")) {
        if (p.value("mode", 4) != 4) throw std::runtime_error("the model has something else than triangles");
        const View v = view_of(g, p.at("attributes").at("POSITION").get<int64_t>(), "VEC3", 3);
        if (v.component != FLOAT) throw std::runtime_error("the model's positions are not float32");
        const int32_t first = (int32_t) r.vertices.size();
        for (size_t k = 0; k < v.count; k++) {
            float f[3];
            memcpy(f, v.data + k * v.stride, 12);
            r.vertices.push_back(from_gl(moved(t[i].world, { f[0], f[1], f[2] }), front));
            for (float c : r.vertices.back()) if (!std::isfinite(c)) throw std::runtime_error("the model has a vertex at infinity");
        }
        std::vector<uint32_t> index;
        if (p.contains("indices")) {
            const View x = view_of(g, p["indices"].get<int64_t>(), "SCALAR", 1);
            if (x.component == FLOAT) throw std::runtime_error("the model has data of an unsupported type");
            for (size_t k = 0; k < x.count; k++) {
                uint32_t q = 0;
                memcpy(&q, x.data + k * x.stride, x.component == U8 ? 1 : x.component == U16 ? 2 : 4);
                if (q >= v.count) throw std::runtime_error("the model refers to a missing vertex");
                index.push_back(q);
            }
        } else for (size_t k = 0; k < v.count; k++) index.push_back((uint32_t) k);
        for (size_t k = 0; k + 2 < index.size(); k += 3) r.faces.push_back({ first + (int32_t) index[k], first + (int32_t) index[k + 1], first + (int32_t) index[k + 2] });
    }
    if (r.faces.empty()) throw std::runtime_error("the model has no surface");
    return r;
} catch (const json::exception & e) { throw std::runtime_error(std::string("not a usable .glb file: ") + e.what()); }

void add_skeleton(Gltf & g, Front front, const Skeleton & s, const std::vector<std::string> & names, const Skin & skin, const std::vector<std::array<std::array<float, 3>, 3>> & axes) {
    // +y runs along each bone, to its last child, if nothing else is asked for.
    const size_t n = s.joints.size();
    std::vector<V3d> where, along(n, { 0, 0, 0.1 });
    std::vector<Quat> turn;
    std::vector<M4> inverse_rest;
    for (auto & j : s.joints) where.push_back(to_gl(j, front));
    for (size_t i = 1; i < n; i++) if (s.parents[i] != (int) i) for (int a = 0; a < 3; a++) along[s.parents[i]][a] = where[i][a] - where[s.parents[i]][a];
    json & nodes = g.doc["nodes"];
    const std::vector<Node> t = tree(g);
    const std::vector<int> meshes = mesh_nodes(g, t);
    const size_t first = nodes.size(); // the bones, then the armature
    json top = json::array(), all = json::array();
    for (size_t i = 0; i < n; i++) {
        const size_t p = s.parents[i];
        turn.push_back(from_y(along[i]));
        if (i < axes.size() && axes[i] != std::array<std::array<float, 3>, 3> {}) {
            M4 m = identity();
            for (int c = 0; c < 3; c++) { const V3d v = to_gl(axes[i][c], front); for (int a = 0; a < 3; a++) m[c * 4 + a] = v[a]; }
            turn[i] = rotation(m);
        }
        const bool root = p == i;
        const Quat q = root ? turn[i] : times(conj(turn[p]), turn[i]);
        const V3d d = root ? where[i] : rotate(conj(turn[p]), { where[i][0] - where[p][0], where[i][1] - where[p][1], where[i][2] - where[p][2] });
        json bone = { {"name", names[i]}, {"translation", d}, {"rotation", q} }, children = json::array();
        for (size_t c = i + 1; c < n; c++) if (s.parents[c] == (int) i) children.push_back(first + c);
        if (!children.empty()) bone["children"] = children;
        nodes.push_back(bone);
        all.push_back(first + i);
        if (root) top.push_back(first + i);
        inverse_rest.push_back(inverse(matrix(where[i], turn[i], { 1, 1, 1 })));
    }
    nodes.push_back({ {"name", "armature"}, {"children", top}, {"extras", { {"rig_naming_contract", "named-bones-v1"} }} });
    g.doc["scenes"][g.doc.value("scene", 0)]["nodes"].push_back(first + n);

    std::map<M4, int> skins; // a mesh's place in the scene is part of its skin
    std::vector<char> used(g.doc["meshes"].size());
    size_t vertex = 0;
    for (int i : meshes) {
        int64_t mesh = nodes[i]["mesh"].get<int64_t>();
        if (used[mesh]) { // the same mesh in two places moves with other bones in each
            json copy = g.doc["meshes"][mesh];
            g.doc["meshes"].push_back(std::move(copy));
            nodes[i]["mesh"] = mesh = (int64_t) g.doc["meshes"].size() - 1;
            used.push_back(1);
        }
        used[mesh] = 1;
        for (json & p : g.doc["meshes"][mesh]["primitives"]) {
            const size_t count = g.doc["accessors"][p["attributes"]["POSITION"].get<int64_t>()]["count"].get<size_t>();
            p["attributes"]["JOINTS_0"] = add_accessor(g, skin.joints.data() + vertex, count, "VEC4", 4, U16, VERTICES);
            p["attributes"]["WEIGHTS_0"] = add_accessor(g, skin.weights.data() + vertex, count, "VEC4", 4, FLOAT, VERTICES);
            vertex += count;
        }
        const auto [k, is_new] = skins.try_emplace(t[i].world, (int) skins.size());
        if (is_new) {
            std::vector<std::array<float, 16>> bind;
            for (const M4 & r : inverse_rest) { const M4 m = times(r, t[i].world); std::array<float, 16> f; std::copy(m.begin(), m.end(), f.begin()); f[3] = f[7] = f[11] = 0; f[15] = 1; bind.push_back(f); }
            const int b = add_accessor(g, bind.data(), n, "MAT4", 16, FLOAT, 0);
            g.doc["skins"].push_back({ {"name", "armature"}, {"inverseBindMatrices", b}, {"skeleton", first + n}, {"joints", all} });
        }
        nodes[i]["skin"] = k->second;
    }
}

bool move_vertices(Gltf & g, Front front, const MoveVertex & to) {
    const std::vector<Node> t = tree(g);
    const std::vector<int> meshes = mesh_nodes(g, t);
    std::map<int64_t, int> uses;
    for (int i : meshes) for (const json & p : g.doc["meshes"][g.doc["nodes"][i]["mesh"].get<int64_t>()]["primitives"]) {
        if (p.contains("targets")) return false;
        for (const char * a : { "POSITION", "NORMAL", "TANGENT" }) if (p["attributes"].contains(a)) {
            const int64_t k = p["attributes"][a].get<int64_t>();
            if (uses[k]++ || view_of(g, k, a[0] == 'T' ? "VEC4" : "VEC3", a[0] == 'T' ? 4 : 3).component != FLOAT) return false;
        }
    }
    size_t first = 0;
    for (int i : meshes) {
        const M4 back = inverse(t[i].world);
        const Quat turn = rotation(t[i].world);
        for (const json & p : g.doc["meshes"][g.doc["nodes"][i]["mesh"].get<int64_t>()]["primitives"]) {
            size_t count = 0;
            for (const char * a : { "POSITION", "NORMAL", "TANGENT" }) if (p["attributes"].contains(a)) {
                const bool place = a[0] == 'P';
                const int64_t k = p["attributes"][a].get<int64_t>();
                const View v = view_of(g, k, a[0] == 'T' ? "VEC4" : "VEC3", a[0] == 'T' ? 4 : 3);
                std::array<float, 3> lo { 1e30f, 1e30f, 1e30f }, hi { -1e30f, -1e30f, -1e30f };
                count = v.count;
                for (size_t q = 0; q < v.count; q++) {
                    uint8_t * at = g.bin.data() + (v.data - g.bin.data()) + q * v.stride;
                    std::array<float, 3> f;
                    memcpy(f.data(), at, 12);
                    const V3d d { f[0], f[1], f[2] }, w = to_gl(to(first + q, from_gl(place ? moved(t[i].world, d) : rotate(turn, d), front), !place), front);
                    f = floats(place ? moved(back, w) : rotate(conj(turn), w));
                    for (int c = 0; c < 3; c++) { lo[c] = std::min(lo[c], f[c]); hi[c] = std::max(hi[c], f[c]); }
                    memcpy(at, f.data(), 12);
                }
                if (place) { g.doc["accessors"][k]["min"] = lo; g.doc["accessors"][k]["max"] = hi; }
            }
            first += count;
        }
    }
    return true;
}

Skeleton read_skeleton(const Gltf & g, Front front) try { return joints_of(g, front).skeleton; }
catch (const json::exception & e) { throw std::runtime_error(std::string("not a usable .glb file: ") + e.what()); }

void add_animations(Gltf & g, Front front, const std::vector<Animation> & animations) {
    const Joints s = joints_of(g, front);
    const size_t joints = s.node.size();
    for (int i : s.node) { // a node that moves has to say where it is part by part
        json & n = g.doc["nodes"][i];
        if (!n.contains("matrix")) continue;
        const M4 m = n["matrix"].get<M4>();
        V3d scale;
        for (int c = 0; c < 3; c++) scale[c] = std::sqrt(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
        n["translation"] = { m[12], m[13], m[14] }; n["rotation"] = rotation(m); n["scale"] = scale;
        n.erase("matrix");
    }
    json & clips = g.doc["animations"];
    if (!clips.is_array()) clips = json::array();
    const M4 into = inverse(s.parent[0]);
    for (const Animation & a : animations) {
        for (size_t i = clips.size(); i-- > 0;) if (clips[i].value("name", "") == a.name) clips.erase(i);
        std::vector<float> time;
        for (int f = 0; f < a.frames; f++) time.push_back(f / a.fps);
        const int clock = add_accessor(g, time.data(), time.size(), "SCALAR", 1, FLOAT, 0);
        g.doc["accessors"].back()["min"] = json::array({ 0 }); g.doc["accessors"].back()["max"] = json::array({ time.back() });
        json channels = json::array(), samplers = json::array();
        auto add = [&](int joint, const char * path, int output) {
            channels.push_back({ {"sampler", samplers.size()}, {"target", { {"node", s.node[joint]}, {"path", path} }} });
            samplers.push_back({ {"input", clock}, {"output", output} });
        };
        std::vector<std::array<float, 3>> move;
        for (const auto & p : a.root) { const V3d v = moved(into, to_gl(p, front)); move.push_back({ (float) v[0], (float) v[1], (float) v[2] }); }
        if (!a.partial) add(0, "translation", add_accessor(g, move.data(), move.size(), "VEC3", 3, FLOAT, 0));
        for (size_t i = 0; i < joints; i++) {
            if (s.leaf[i] && !g.doc["nodes"][s.node[i]].contains("children")) continue; // turns nothing
            if (a.partial && std::fabs(a.rotation[i][3]) > 0.9999f) continue;
            std::vector<std::array<float, 4>> turn;
            for (int f = 0; f < a.frames; f++) {
                const auto & r = a.rotation[(size_t) f * joints + i];
                const V3d axis = to_gl(V3d { r[0], r[1], r[2] }, front);
                const Quat k = times(conj(s.above[i]), times({ axis[0], axis[1], axis[2], r[3] }, s.rest[i]));
                std::array<float, 4> o { (float) k[0], (float) k[1], (float) k[2], (float) k[3] };
                if (f && o[0] * turn.back()[0] + o[1] * turn.back()[1] + o[2] * turn.back()[2] + o[3] * turn.back()[3] < 0) for (float & x : o) x = -x;
                turn.push_back(o);
            }
            add((int) i, "rotation", add_accessor(g, turn.data(), turn.size(), "VEC4", 4, FLOAT, 0));
        }
        clips.push_back({ {"name", a.name}, {"channels", channels}, {"samplers", samplers} });
    }
}

void add_grip(Gltf & g, Front front, const Grip & grip) {
    json & nodes = g.doc["nodes"];
    const int above = grip.joint < 0 ? -1 : joints_of(g, front).node.at(grip.joint);
    int own = -1;
    for (size_t i = 0; i < nodes.size(); i++) if (nodes[i].value("name", "") == grip.name) own = (int) i;
    const std::vector<Node> t = tree(g);
    const M4 into = above < 0 ? identity() : inverse(t[above].world);
    const Quat turn = above < 0 ? Quat { 0, 0, 0, 1 } : rotation(t[above].world);
    const V3d y = to_gl(grip.up, front), ahead = to_gl(grip.ahead, front), z { -ahead[0], -ahead[1], -ahead[2] },
              x { y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0] };
    M4 axes = identity();
    for (int i = 0; i < 3; i++) { axes[i] = x[i]; axes[4 + i] = y[i]; axes[8 + i] = z[i]; }
    const json node = { {"name", grip.name}, {"translation", moved(into, to_gl(grip.at, front))}, {"rotation", times(conj(turn), rotation(axes))} };
    if (own >= 0) { nodes[own] = node; return; }
    nodes.push_back(node);
    if (above < 0) g.doc["scenes"][g.doc.value("scene", 0)]["nodes"].push_back(nodes.size() - 1);
    else nodes[above]["children"].push_back(nodes.size() - 1);
}

Gltf clips_only(const Gltf & g, const std::vector<std::string> & names) {
    Gltf r;
    for (const char * part : { "asset", "scene", "scenes", "nodes" }) if (g.doc.contains(part)) r.doc[part] = g.doc[part];
    for (json & n : r.doc["nodes"]) { n.erase("mesh"); n.erase("skin"); n.erase("weights"); }
    r.doc["buffers"][0]["byteLength"] = 0;
    r.doc["animations"] = json::array();
    std::map<int64_t, int> moved_to;
    auto keep = [&](const json & which) {
        const int64_t i = which.get<int64_t>();
        const auto [k, is_new] = moved_to.try_emplace(i, 0);
        if (is_new) {
            json a = g.doc["accessors"][i], v = g.doc["bufferViews"][a["bufferView"].get<int64_t>()];
            const size_t from = v.value("byteOffset", (size_t) 0), bytes = v["byteLength"].get<size_t>();
            r.bin.resize((r.bin.size() + 3) / 4 * 4);
            v["byteOffset"] = r.bin.size();
            r.bin.insert(r.bin.end(), g.bin.begin() + from, g.bin.begin() + from + bytes);
            r.doc["bufferViews"].push_back(v);
            a["bufferView"] = r.doc["bufferViews"].size() - 1;
            r.doc["accessors"].push_back(a);
            k->second = (int) r.doc["accessors"].size() - 1;
        }
        return k->second;
    };
    for (const json & a : part(g.doc, "animations")) if (std::find(names.begin(), names.end(), a.value("name", "")) != names.end()) {
        json clip = a;
        for (json & s : clip["samplers"]) { s["input"] = keep(s["input"]); s["output"] = keep(s["output"]); }
        r.doc["animations"].push_back(std::move(clip));
    }
    return r;
}

void write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const bool ok = fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (fclose(f) != 0 || !ok) throw std::runtime_error("short write to " + path);
}
