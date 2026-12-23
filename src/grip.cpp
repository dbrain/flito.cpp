#include "grip.hpp"
#include <algorithm>
#include <cmath>
#include <queue>

using V3 = std::array<float, 3>;
using Q4 = std::array<float, 4>; // x y z w

static V3 operator+(const V3 & a, const V3 & b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
static V3 operator-(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static V3 operator*(const V3 & a, float s) { return { a[0] * s, a[1] * s, a[2] * s }; }
static float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
static V3 unit(const V3 & a) { return a * (1 / std::max(std::sqrt(dot(a, a)), 1e-9f)); }

std::vector<Grip> hand_grips(const std::vector<Hand> & hands) {
    std::vector<Grip> r;
    for (const Hand & h : hands) // a handle lies a little in front of the palm
        r.push_back({ h.left ? "Grip Left" : "Grip Right", h.hand, h.palm + h.out * (0.15f * h.width), h.thumb, h.along });
    return r;
}

Grip handle(const Mesh & m, float heading) {
    constexpr int N = 192;
    const V3 ahead { std::cos(heading), std::sin(heading), 0 }, side { -ahead[1], ahead[0], 0 };
    float lo[2] { 1e30f, 1e30f }, hi[2] { -1e30f, -1e30f };
    for (const V3 & v : m.vertices) { const float p[2] { dot(v, ahead), v[2] }; for (int a = 0; a < 2; a++) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); } }
    const float size = std::max({ hi[0] - lo[0], hi[1] - lo[1], 1e-9f }), cell = size / (N - 3);
    // The outline, filled
    std::vector<char> in(N * N);
    for (const auto & f : m.faces) {
        float p[3][2];
        for (int k = 0; k < 3; k++) { p[k][0] = (dot(m.vertices[f[k]], ahead) - lo[0]) / cell + 1; p[k][1] = (m.vertices[f[k]][2] - lo[1]) / cell + 1; in[(int) p[k][1] * N + (int) p[k][0]] = 1; }
        const float area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if (std::fabs(area) < 1e-6f) continue;
        for (int y = (int) std::min({ p[0][1], p[1][1], p[2][1] }); y <= (int) std::max({ p[0][1], p[1][1], p[2][1] }); y++)
            for (int x = (int) std::min({ p[0][0], p[1][0], p[2][0] }); x <= (int) std::max({ p[0][0], p[1][0], p[2][0] }); x++) {
                bool inside = true;
                for (int k = 0; k < 3; k++) { const float * a = p[k], * b = p[(k + 1) % 3]; inside &= ((b[0] - a[0]) * (y + 0.5f - a[1]) - (b[1] - a[1]) * (x + 0.5f - a[0])) * area >= 0; }
                if (inside) in[y * N + x] = 1;
            }
    }
    auto place = [&](float x, float y) { return ahead * (lo[0] + (x - 0.5f) * cell) + V3 { 0, 0, lo[1] + (y - 0.5f) * cell }; };
    float cx = 0, cy = 0, count = 0;
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) if (in[y * N + x]) { cx += x + 0.5f; cy += y + 0.5f; count++; }
    cx /= count; cy /= count;
    float x = cx, y = cy, dx = 0, dy = 1, width = 0; // the grip and which way the handle runs, in cells
    bool pointed = false;
    float fx = 1, fy = 0; // where it points or cuts
    const float wide = (hi[0] - lo[0]) / cell, tall = (hi[1] - lo[1]) / cell;
    if (tall > 1.3f * wide) { // a bow, or something standing up: held at half its height, where it is thickest
        const int half = (int) (tall / 2) + 1, near = std::max(1, (int) (0.05f * tall));
        std::vector<std::pair<int, float>> rows; // width and middle of the thickest part of each, which is not the string
        for (int v = half - near; v <= half + near; v++) {
            std::pair<int, float> row { 0, 0 };
            for (int u = 0, e; u < N; u = e + 1) {
                for (e = u; e < N && in[v * N + e];) e++;
                if (e - u > row.first) row = { e - u, (u + e) / 2.0f };
            }
            if (row.first) rows.push_back(row);
        }
        std::sort(rows.begin(), rows.end());
        if (!rows.empty()) { width = rows[rows.size() / 2].first; x = rows[rows.size() / 2].second; } // the usual one: an arrow makes some much wider
        y = half + 0.5f;
        if (std::fabs(x - cx) > 0.04f * tall) { fx = x > cx ? 1 : -1; pointed = true; } // away from the string
    } else { // from the end that is furthest back and down along the handle until it gets wider
        int start = -1;
        float most = -1e30f;
        for (int v = 0; v < N; v++) for (int u = 0; u < N; u++) if (in[v * N + u] && -(u - cx) - (v - cy) > most) { // the lower of two for a pistol
            // a blade that hangs down in front is no handle
            most = -(u - cx) - (v - cy); start = v * N + u;
        }
        std::vector<float> d(N * N, 1e30f);
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<>> open;
        open.push({ d[start] = 0, start });
        while (!open.empty()) {
            const auto [at, i] = open.top();
            open.pop();
            if (at > d[i]) continue;
            for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) {
                const int k = i + b * N + a;
                if (k < 0 || k >= N * N || !in[k]) continue;
                const float to = at + std::hypot((float) a, (float) b);
                if (to < d[k]) open.push({ d[k] = to, k });
            }
        }
        constexpr float STEP = 0.02f * N;
        struct Slice { float x = 0, y = 0, n = 0; };
        std::vector<Slice> slices;
        for (int i = 0; i < N * N; i++) if (in[i] && d[i] < 1e29f) {
            const size_t k = (size_t) (d[i] / STEP);
            if (slices.size() <= k) slices.resize(k + 1);
            slices[k].x += i % N + 0.5f; slices[k].y += i / N + 0.5f; slices[k].n++;
        }
        for (Slice & q : slices) if (q.n > 0) { q.x /= q.n; q.y /= q.n; q.n /= STEP; } // now its width
        std::vector<float> early;
        for (size_t k = 2; k < 8 && k < slices.size(); k++) early.push_back(slices[k].n);
        std::sort(early.begin(), early.end());
        const float usual = early.empty() ? slices[0].n : early[early.size() / 2];
        size_t end = 4;
        while (end + 1 < slices.size() && !(slices[end].n > 1.5f * usual && slices[end + 1].n > 1.5f * usual)) end++;
        const float run = std::min<float>(end + 1, slices.size()) / slices.size();
        const size_t at = std::min<size_t>(slices.size() - 1, (size_t) (std::min(run / 2, 0.12f + 0.15f * run) * slices.size()));
        const size_t before = at >= 2 ? at - 2 : 0, after = std::min(slices.size() - 1, std::min(std::max(at + 2, before + 1), std::max(end, at + 1)));
        x = slices[at].x; y = slices[at].y; width = slices[at].n;
        dx = slices[after].x - slices[before].x; dy = slices[after].y - slices[before].y;
        const float l = std::max(std::hypot(dx, dy), 1e-6f);
        dx /= l; dy /= l;
    }
    // Which way the rest of it lies beside the handle's line: an axe's blade, a pistol's barrel
    const float ox = cx - x, oy = cy - y, along = ox * dx + oy * dy, px = ox - dx * along, py = oy - dy * along;
    if (!pointed) {
        if (std::hypot(px, py) > 0.03f * N) { fx = px; fy = py; }
        else if (std::fabs(dy) > 0.7f) { fx = 1; fy = 0; }
        else { fx = 0; fy = -1; } // nothing sticks out, as on a sword: the edge below
    }
    const float skew = fx * dx + fy * dy;
    fx -= skew * dx; fy -= skew * dy;
    Grip g { "Grip", -1, place(x, y), unit(ahead * dx + V3 { 0, 0, dy }), unit(ahead * fx + V3 { 0, 0, fy }) };
    g.radius = width * cell / 2;
    // How deep inside: the middle of the handle's surface there
    float near = 0, deep[2] { 1e30f, -1e30f };
    for (float within = std::max(g.radius, 2 * cell); near == 0 && within < size; within *= 1.5f) for (const V3 & v : m.vertices) {
        const V3 o = v - g.at;
        if (std::hypot(dot(o, ahead), o[2]) > within) continue;
        near++;
        deep[0] = std::min(deep[0], dot(v, side)); deep[1] = std::max(deep[1], dot(v, side));
    }
    if (near > 0) g.at = g.at + side * ((deep[0] + deep[1]) / 2);
    for (const V3 & v : m.vertices) g.reach = std::max(g.reach, dot(v - g.at, g.up));
    return g;
}

static Q4 quat(const V3 & x, const V3 & y, const V3 & z) { // of the turn that takes the axes to these
    const float t = x[0] + y[1] + z[2];
    Q4 q;
    if (t > 0) q = { y[2] - z[1], z[0] - x[2], x[1] - y[0], 1 + t };
    else if (x[0] > y[1] && x[0] > z[2]) q = { 1 + x[0] - y[1] - z[2], x[1] + y[0], z[0] + x[2], y[2] - z[1] };
    else if (y[1] > z[2]) q = { x[1] + y[0], 1 - x[0] + y[1] - z[2], y[2] + z[1], z[0] - x[2] };
    else q = { z[0] + x[2], y[2] + z[1], 1 - x[0] - y[1] + z[2], x[1] - y[0] };
    const float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (float & c : q) c /= l;
    return q;
}
static Q4 times(const Q4 & a, const Q4 & b) {
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
             a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
static Q4 undo(const Q4 & q) { return { -q[0], -q[1], -q[2], q[3] }; }
static Q4 about(const V3 & axis, float angle) { const float s = std::sin(angle / 2); return { axis[0] * s, axis[1] * s, axis[2] * s, std::cos(angle / 2) }; }
static Q4 frame(const V3 & main, const V3 & second) { const V3 a = unit(main), b = unit(second - a * dot(second, a)); return quat(a, b, cross(a, b)); }

std::vector<Animation> hold_poses(const Skeleton & s, const std::vector<std::string> & labels, float heading, const std::vector<Hand> & hands) {
    const V3 ahead { std::cos(heading), std::sin(heading), 0 }, left { -ahead[1], ahead[0], 0 }, up { 0, 0, 1 };
    const size_t n = s.joints.size();
    std::vector<Animation> r;
    for (const Hand & h : hands) {
        const int elbow = h.forearm, shoulder = s.parents[elbow];
        if (!h.named || shoulder == elbow || s.parents[shoulder] == shoulder) continue;
        const V3 out = left * (h.left ? 1.0f : -1.0f), upper = unit(s.joints[elbow] - s.joints[shoulder]);
        Animation a;
        a.name = h.left ? "Hold Left" : "Hold Right";
        a.frames = 2;
        a.partial = true;
        a.root.assign(2, s.joints[0]);
        std::vector<Q4> pose(n, { 0, 0, 0, 1 });
        // The upper arm hangs down, the forearm points ahead with the thumb up
        const Q4 down = times(frame(up * -1 + out * 0.35f + ahead * 0.1f, ahead), undo(frame(upper, ahead - upper * dot(ahead, upper) + up * 0.01f)));
        const Q4 fore = times(frame(ahead + up * 0.05f + out * 0.1f, up), undo(frame(h.along, h.thumb)));
        pose[shoulder] = down;
        pose[elbow] = times(undo(down), fore);
        for (size_t j = h.hand + 1; j < n; j++) if (labels[j].find("Finger") != std::string::npos) {
            int k = (int) j;
            while (k != h.hand && s.parents[k] != k) k = s.parents[k];
            if (k == h.hand) pose[j] = labels[j].find("Thumb") != std::string::npos ? about(h.along, (h.left ? -1 : 1) * 0.5f) : about(unit(cross(h.along, h.out)), 1.0f);
        }
        for (int f = 0; f < 2; f++) a.rotation.insert(a.rotation.end(), pose.begin(), pose.end());
        r.push_back(std::move(a));
    }
    return r;
}
