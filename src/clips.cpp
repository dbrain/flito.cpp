#include "clips.hpp"
#include <algorithm>
#include <cmath>
#include <set>

using V3 = std::array<float, 3>;
using Q4 = std::array<float, 4>; // x y z w

static V3 operator+(const V3 & a, const V3 & b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
static V3 operator-(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static V3 operator*(const V3 & a, float s) { return { a[0] * s, a[1] * s, a[2] * s }; }
static float length(const V3 & a) { return std::hypot(a[0], a[1], a[2]); }
static Q4 times(const Q4 & a, const Q4 & b) {
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
             a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
static V3 rotate(const Q4 & q, const V3 & v) {
    const Q4 r = times(times(q, { v[0], v[1], v[2], 0 }), { -q[0], -q[1], -q[2], q[3] });
    return { r[0], r[1], r[2] };
}
static Q4 blend(const Q4 & a, Q4 b, float t) {
    float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) { d = -d; for (float & x : b) x = -x; }
    const float w = std::acos(std::min(d, 1.0f)), s = std::sin(w), u = s > 1e-4f ? std::sin((1 - t) * w) / s : 1 - t, v = s > 1e-4f ? std::sin(t * w) / s : t;
    Q4 r;
    float l = 0;
    for (int i = 0; i < 4; i++) { r[i] = a[i] * u + b[i] * v; l += r[i] * r[i]; }
    for (float & x : r) x /= std::sqrt(l);
    return r;
}
static float smooth(float t) { return t * t * (3 - 2 * t); }

static std::vector<V3> posed(const Animation & a, const Skeleton & s, int frame) { // the joints as seen from the root
    const size_t n = s.joints.size();
    std::vector<V3> p(n);
    std::vector<Q4> turn(n);
    for (size_t j = 0; j < n; j++) {
        const Q4 & own = a.rotation[frame * n + j];
        const size_t up = s.parents[j];
        turn[j] = up == j ? own : times(turn[up], own);
        if (up != j) p[j] = p[up] + rotate(turn[up], s.joints[j] - s.joints[up]);
    }
    return p;
}
static float size_of(const Skeleton & s) {
    V3 lo { 1e30f, 1e30f, 1e30f }, hi { -1e30f, -1e30f, -1e30f };
    for (const V3 & j : s.joints) for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], j[a]); hi[a] = std::max(hi[a], j[a]); }
    return std::max({ hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-9f });
}

float liveliness(const Animation & a, const Skeleton & s) {
    const size_t n = s.joints.size();
    std::vector<V3> lo(n, { 1e30f, 1e30f, 1e30f }), hi(n, { -1e30f, -1e30f, -1e30f });
    for (int f = 0; f < a.frames; f++) {
        const std::vector<V3> p = posed(a, s, f);
        for (size_t j = 0; j < n; j++) for (int c = 0; c < 3; c++) { lo[j][c] = std::min(lo[j][c], p[j][c]); hi[j][c] = std::max(hi[j][c], p[j][c]); }
    }
    float most = 0;
    for (size_t j = 0; j < n; j++) most = std::max({ most, hi[j][0] - lo[j][0], hi[j][1] - lo[j][1], hi[j][2] - lo[j][2] });
    return most / size_of(s);
}

float lean(const Animation & a, const Skeleton & s, int frame) {
    size_t top = 0;
    for (size_t j = 0; j < s.joints.size(); j++) if (s.joints[j][2] > s.joints[top][2]) top = j;
    const V3 rest = s.joints[top] - s.joints[0], now = posed(a, s, frame)[top];
    if (rest[2] < 0.2f * size_of(s)) return 0;
    return std::acos(std::clamp((rest[0] * now[0] + rest[1] * now[1] + rest[2] * now[2]) / std::max(length(rest) * length(now), 1e-12f), -1.0f, 1.0f)) * 180 / (float) M_PI;
}

// Takes out the way the clip covers over the ground between two frames, evenly
static void stay(Animation & a, int from, int to) {
    const V3 way = (a.root[to] - a.root[from]) * (1.0f / std::max(to - from, 1));
    for (int f = 0; f < a.frames; f++) for (int c = 0; c < 2; c++) a.root[f][c] -= way[c] * f;
}

void finish(Animation & a, const Skeleton & s, Ends ends) {
    const size_t n = s.joints.size();
    if (ends == Ends::Free || a.frames < 2) return;
    const float size = size_of(s);
    auto mix = [&](const V3 & root0, const Q4 * pose0, const V3 & root1, const Q4 * pose1, float t, std::vector<V3> & root, std::vector<Q4> & pose) {
        root.push_back(root0 * (1 - t) + root1 * t);
        for (size_t j = 0; j < n; j++) pose.push_back(blend(pose0[j], pose1[j], t));
    };
    std::vector<V3> root;
    std::vector<Q4> pose;
    if (ends == Ends::Rest) {
        constexpr int IN = 8, OUT = 12;
        stay(a, 0, a.frames - 1);
        const std::vector<Q4> still(n, { 0, 0, 0, 1 });
        const Q4 * first = a.rotation.data(), * last = first + (a.frames - 1) * n;
        for (int f = 0; f < IN; f++) mix(s.joints[0], still.data(), a.root.front(), first, smooth((float) f / IN), root, pose);
        root.insert(root.end(), a.root.begin(), a.root.end());
        pose.insert(pose.end(), a.rotation.begin(), a.rotation.end());
        for (int f = 1; f <= OUT; f++) mix(a.root.back(), last, s.joints[0], still.data(), smooth((float) f / OUT), root, pose);
    } else {
        // Cut where it comes back to about the same pose, and fade over the frames before the cut into those before the start
        constexpr int FADE = 8, SHORTEST = 24;
        if (a.frames < FADE + SHORTEST + 2) return;
        std::vector<std::vector<V3>> p;
        for (int f = 0; f < a.frames; f++) { p.push_back(posed(a, s, f)); for (V3 & v : p.back()) v[2] += a.root[f][2]; }
        float best = 1e30f;
        int from = FADE, to = a.frames - 1;
        for (int i = FADE; i + SHORTEST < a.frames; i++) for (int k = i + SHORTEST; k < a.frames; k++) {
            float apart = 0;
            for (size_t j = 0; j < n; j++) apart += length(p[i][j] - p[k][j]) + 2 * length((p[i][j] - p[i - 1][j]) - (p[k][j] - p[k - 1][j])); // where, and which way it is going
            apart = apart / n / size + 0.03f * (1 - (float) (k - i) / a.frames);
            if (apart < best) { best = apart; from = i; to = k; }
        }
        stay(a, from, to);
        for (int f = from; f < to; f++) {
            const int late = f - (to - FADE);
            const Q4 * now = a.rotation.data() + f * n;
            if (late < 0) mix(a.root[f], now, a.root[f], now, 0, root, pose);
            else mix(a.root[f], now, a.root[from - FADE + late], a.rotation.data() + (from - FADE + late) * n, smooth((late + 1.0f) / (FADE + 1)), root, pose);
        }
        root.push_back(root.front()); // the last frame shown is the first again
        for (size_t j = 0; j < n; j++) pose.push_back(pose[j]);
        const V3 off = s.joints[0] - root.front();
        for (V3 & r : root) { r[0] += off[0]; r[1] += off[1]; }
    }
    a.root = std::move(root);
    a.rotation = std::move(pose);
    a.frames = (int) a.root.size();
}

std::string caption(const std::string & text, bool person) {
    size_t from = text.find_first_not_of(" \t\r\n"), to = text.find_last_not_of(" \t\r\n.!");
    if (from == std::string::npos || to == std::string::npos || to < from) return text;
    std::string s = text.substr(from, to + 1 - from);
    if (s[0] >= 'A' && s[0] <= 'Z' && !(s.size() > 1 && s[1] >= 'A' && s[1] <= 'Z')) s[0] += 'a' - 'A';
    if (!person) return s;
    auto word = [&](size_t & at) { const size_t e = std::min(s.find(' ', at), s.size()); std::string w = s.substr(at, e - at); at = std::min(e + 1, s.size()); return w; };
    static const std::set<std::string> ARTICLES { "a", "an", "the" }, ANYONE { "it", "he", "she", "someone", "somebody" }, THINGS { "object", "character", "figure", "human", "humanoid" };
    size_t at = 0;
    const std::string first = word(at);
    if (ANYONE.count(first)) return "a person " + s.substr(at);
    if (!ARTICLES.count(first)) return first == "person" ? "a " + s : "a person " + s;
    if (THINGS.count(word(at)) && s.compare(at, 4, "walk") != 0) return "a person " + s.substr(at); // objects walk more upright than persons do
    return s;
}

bool stands_like_a_person(const Skeleton & s, const std::vector<std::string> & labels) {
    float shoulder = -1e30f, hip = -1e30f;
    for (size_t j = 0; j < labels.size(); j++) {
        if (labels[j].find("Upper Arm") != std::string::npos) shoulder = std::max(shoulder, s.joints[j][2]);
        if (labels[j].find("Thigh") != std::string::npos) hip = std::max(hip, s.joints[j][2]);
    }
    return hip > -1e29f && shoulder > hip + 0.1f * size_of(s);
}
