#include "model.hpp"
#include <cstdarg>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>

static std::string format(const char * f, ...) {
    char b[512];
    va_list a;
    va_start(a, f);
    vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}

// glTF is y up, so (x, y, z) is stored as (x, z, -y).
using V3d = std::array<double, 3>;
using Quat = std::array<double, 4>; // x, y, z, w
static Quat times(const Quat & a, const Quat & b) {
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
             a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
static Quat conj(const Quat & q) { return { -q[0], -q[1], -q[2], q[3] }; }
static V3d rotate(const Quat & q, const V3d & v) { const Quat r = times(times(q, { v[0], v[1], v[2], 0 }), conj(q)); return { r[0], r[1], r[2] }; }
static Quat from_y(const V3d & d) { // the shortest turn from +y to d
    const double l = std::max(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-12), c = d[1] / l;
    if (c < -0.999999) return { 1, 0, 0, 0 };
    const double w = std::sqrt((1 + c) / 2);
    return { d[2] / l / (2 * w), 0, -d[0] / l / (2 * w), w };
}

// The bones as glTF nodes: +y runs along each bone, to its last child.
struct Bones {
    std::vector<V3d> at, local_at;
    std::vector<Quat> turn, local_turn;
    std::vector<std::array<float, 16>> inverse_bind;
    explicit Bones(const Skeleton & s) {
        const size_t n = s.joints.size();
        for (auto & j : s.joints) at.push_back({ j[0], j[2], -j[1] });
        std::vector<V3d> along(n, { 0, 0, 0.1 });
        for (size_t i = 1; i < n; i++) if (s.parents[i] != (int) i) for (int a = 0; a < 3; a++) along[s.parents[i]][a] = at[i][a] - at[s.parents[i]][a];
        for (size_t i = 0; i < n; i++) {
            const Quat q = from_y(along[i]), back = conj(q);
            const size_t p = s.parents[i];
            turn.push_back(q);
            local_turn.push_back(p == i ? q : times(conj(turn[p]), q));
            local_at.push_back(p == i ? at[i] : rotate(conj(turn[p]), { at[i][0] - at[p][0], at[i][1] - at[p][1], at[i][2] - at[p][2] }));
            std::array<float, 16> m {};
            for (int c = 0; c < 3; c++) { V3d e {}; e[c] = 1; const V3d r = rotate(back, e); for (int k = 0; k < 3; k++) m[c * 4 + k] = (float) r[k]; }
            const V3d t = rotate(back, { -at[i][0], -at[i][1], -at[i][2] });
            for (int k = 0; k < 3; k++) m[12 + k] = (float) t[k];
            m[15] = 1;
            inverse_bind.push_back(m);
        }
    }
};

std::vector<uint8_t> model_glb(const LowPoly & m, const Textures & t, const Skeleton * skeleton, const Skin * skin, const std::vector<Animation> & animations) {
    const bool bumps = !t.normal.empty();

    std::vector<uint8_t> bin;
    std::string views, accessors;
    int n_views = 0, n_accessors = 0;
    auto view = [&](const void * p, size_t n, int target) {
        bin.resize((bin.size() + 3) / 4 * 4);
        views += format("%s{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu", n_views ? "," : "", bin.size(), n);
        if (target) views += format(",\"target\":%d", target);
        views += "}";
        bin.insert(bin.end(), (const uint8_t *) p, (const uint8_t *) p + n);
        return n_views++;
    };
    auto accessor = [&](const void * p, size_t count, const char * type, int width, int component, int target, const std::string & extra = "") {
        const int v = view(p, count * width * 4, target);
        accessors += format("%s{\"bufferView\":%d,\"componentType\":%d,\"count\":%zu,\"type\":\"%s\"%s}", n_accessors ? "," : "", v, component, count, type, extra.c_str());
        return n_accessors++;
    };
    const size_t n = m.position.size();
    std::vector<std::array<float, 3>> p(n), nrm(n);
    std::vector<std::array<float, 4>> tan(n);
    std::array<float, 3> lo { 1e9f, 1e9f, 1e9f }, hi { -1e9f, -1e9f, -1e9f };
    for (size_t i = 0; i < n; i++) {
        p[i] = { m.position[i][0], m.position[i][2], -m.position[i][1] };
        nrm[i] = { m.normal[i][0], m.normal[i][2], -m.normal[i][1] };
        tan[i] = { m.tangent[i][0], m.tangent[i][2], -m.tangent[i][1], m.tangent[i][3] };
        for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], p[i][a]); hi[a] = std::max(hi[a], p[i][a]); }
    }
    std::string attributes = format("\"POSITION\":%d", accessor(p.data(), n, "VEC3", 3, 5126, 34962,
        format(",\"min\":[%.9g,%.9g,%.9g],\"max\":[%.9g,%.9g,%.9g]", lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])));
    attributes += format(",\"NORMAL\":%d", accessor(nrm.data(), n, "VEC3", 3, 5126, 34962));
    attributes += format(",\"TEXCOORD_0\":%d", accessor(m.uv.data(), n, "VEC2", 2, 5126, 34962));
    if (bumps) attributes += format(",\"TANGENT\":%d", accessor(tan.data(), n, "VEC4", 4, 5126, 34962));
    std::string bones, skins, moves, mesh_node = "{\"mesh\":0}", roots = "0";
    if (skeleton && skin) {
        const Bones b(*skeleton);
        const int joints = (int) b.at.size(), v = view(skin->joints.data(), n * 8, 34962);
        accessors += format(",{\"bufferView\":%d,\"componentType\":5123,\"count\":%zu,\"type\":\"VEC4\"}", v, n);
        attributes += format(",\"JOINTS_0\":%d", n_accessors++);
        attributes += format(",\"WEIGHTS_0\":%d", accessor(skin->weights.data(), n, "VEC4", 4, 5126, 34962));
        const int bind = accessor(b.inverse_bind.data(), joints, "MAT4", 16, 5126, 0);
        std::string all, top; // node 0 is the mesh, 1 .. joints the bones, then the armature
        for (int i = 0; i < joints; i++) {
            const V3d & p = b.local_at[i];
            const Quat & q = b.local_turn[i];
            std::string children;
            for (int c = i + 1; c < joints; c++) if (skeleton->parents[c] == i) children += (children.empty() ? "" : ",") + std::to_string(c + 1);
            bones += format(",{\"name\":\"Bone_%d\",\"translation\":[%.9g,%.9g,%.9g],\"rotation\":[%.9g,%.9g,%.9g,%.9g]", i, p[0], p[1], p[2], q[0], q[1], q[2], q[3])
                   + (children.empty() ? "" : ",\"children\":[" + children + "]") + "}";
            all += (i ? "," : "") + std::to_string(i + 1);
            if (skeleton->parents[i] == i) top += (top.empty() ? "" : ",") + std::to_string(i + 1);
        }
        bones += ",{\"name\":\"armature\",\"children\":[" + top + "],\"extras\":{\"rig_naming_contract\":\"generic-index-v1\",\"rig_bone_name_pattern\":\"Bone_<joint_index>\",\"rig_semantic_profile\":\"none\"}}";
        skins = format("\"skins\":[{\"name\":\"armature\",\"inverseBindMatrices\":%d,\"skeleton\":%d,\"joints\":[", bind, joints + 1) + all + "]}],";
        for (const Animation & a : animations) {
            std::vector<float> time;
            for (int f = 0; f < a.frames; f++) time.push_back(f / a.fps);
            const int clock = accessor(time.data(), time.size(), "SCALAR", 1, 5126, 0, format(",\"min\":[0],\"max\":[%.9g]", time.back()));
            std::string channels, samplers;
            int count = 0;
            auto add = [&](int joint, const char * path, int output) {
                channels += format("%s{\"sampler\":%d,\"target\":{\"node\":%d,\"path\":\"%s\"}}", count ? "," : "", count, joint + 1, path);
                samplers += format("%s{\"input\":%d,\"output\":%d}", count++ ? "," : "", clock, output);
            };
            std::vector<std::array<float, 3>> move;
            for (const auto & p : a.root) move.push_back({ p[0], p[2], -p[1] });
            add(0, "translation", accessor(move.data(), move.size(), "VEC3", 3, 5126, 0));
            for (int i = 0; i < joints; i++) {
                if (std::find(skeleton->parents.begin() + i + 1, skeleton->parents.end(), i) == skeleton->parents.end()) continue; // a leaf turns nothing
                std::vector<std::array<float, 4>> turn;
                for (int f = 0; f < a.frames; f++) {
                    const auto & r = a.rotation[(size_t) f * joints + i];
                    Quat k = times({ r[0], r[2], -r[1], r[3] }, b.turn[i]);
                    if (skeleton->parents[i] != i) k = times(conj(b.turn[skeleton->parents[i]]), k);
                    std::array<float, 4> o { (float) k[0], (float) k[1], (float) k[2], (float) k[3] };
                    if (f && o[0] * turn.back()[0] + o[1] * turn.back()[1] + o[2] * turn.back()[2] + o[3] * turn.back()[3] < 0) for (float & x : o) x = -x;
                    turn.push_back(o);
                }
                add(i, "rotation", accessor(turn.data(), turn.size(), "VEC4", 4, 5126, 0));
            }
            moves += (moves.empty() ? "" : ",") + ("{\"name\":\"" + a.name + "\",\"channels\":[") + channels + "],\"samplers\":[" + samplers + "]}";
        }
        if (!moves.empty()) moves = "\"animations\":[" + moves + "],";
        mesh_node = "{\"mesh\":0,\"skin\":0}";
        roots += format(",%d", joints + 1);
    }
    const int index = accessor(m.faces.data(), m.faces.size() * 3, "SCALAR", 1, 5125, 34963);
    std::string images = format("{\"bufferView\":%d,\"mimeType\":\"image/jpeg\"}", view(t.color.data(), t.color.size(), 0));
    if (bumps) images += format(",{\"bufferView\":%d,\"mimeType\":\"image/jpeg\"}", view(t.normal.data(), t.normal.size(), 0));
    bin.resize((bin.size() + 3) / 4 * 4);

    std::string json = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"flito.cpp\"},\"scene\":0,\"scenes\":[{\"nodes\":[" + roots + "]}],\"nodes\":[" + mesh_node + bones + "]," + skins + moves +
        "\"meshes\":[{\"primitives\":[{\"attributes\":{" + attributes + format("},\"indices\":%d,\"material\":0}]}],", index) +
        "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0,\"roughnessFactor\":1}" +
        (bumps ? ",\"normalTexture\":{\"index\":1}" : "") + "}],\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":33071,\"wrapT\":33071}],"
        "\"textures\":[{\"source\":0,\"sampler\":0}" + (bumps ? ",{\"source\":1,\"sampler\":0}" : "") + "],\"images\":[" + images + "],"
        "\"accessors\":[" + accessors + "],\"bufferViews\":[" + views + "]," + format("\"buffers\":[{\"byteLength\":%zu}]}", bin.size());
    json.resize((json.size() + 3) / 4 * 4, ' ');
    const uint32_t head[5] = { 0x46546C67, 2, (uint32_t) (28 + json.size() + bin.size()), (uint32_t) json.size(), 0x4E4F534A }, mid[2] = { (uint32_t) bin.size(), 0x004E4942 };
    std::vector<uint8_t> out(head[2]);
    memcpy(out.data(), head, 20);
    memcpy(out.data() + 20, json.data(), json.size());
    memcpy(out.data() + 20 + json.size(), mid, 8);
    memcpy(out.data() + 28 + json.size(), bin.data(), bin.size());
    return out;
}

void write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const bool ok = fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (fclose(f) != 0 || !ok) throw std::runtime_error("short write to " + path);
}
