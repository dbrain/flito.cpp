// The geometry around the rig network: which points it sees, and smooth weights for every vertex from its raw scores.
#include "motion.hpp"
#include "rig.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <random>

using V3 = std::array<float, 3>;

static V3 sub(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
static float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static V3 unit(V3 a) { const float l = std::max(std::sqrt(dot(a, a)), 1e-12f); for (float & c : a) c /= l; return a; }
// RigAnything expects its up axis along -z. This is its own inverse.
static V3 turn(const V3 & p) { return { p[0], -p[1], -p[2] }; }

// The network groups vertices at random, and two groupings differ by as much as scoring only this many vertices and
// spreading the scores along the surface does.
static constexpr size_t SCORED = 4096;

struct Welded { // a model without its texture seams
    std::vector<V3> points, normals;
    std::vector<std::array<int, 3>> faces;
    std::vector<int> of;             // welded vertex of each model vertex
    std::vector<int> first, next;    // neighbours of i: next[first[i] .. first[i + 1])
    explicit Welded(const Mesh & m) {
        std::map<V3, int> seen;
        of.reserve(m.vertices.size());
        for (const V3 & p : m.vertices) {
            const auto [i, is_new] = seen.try_emplace(p, (int) points.size());
            if (is_new) points.push_back(turn(p));
            of.push_back(i->second);
        }
        normals.assign(points.size(), {});
        std::vector<std::pair<int, int>> edges;
        for (const auto & f : m.faces) {
            const std::array<int, 3> t { of[f[0]], of[f[1]], of[f[2]] };
            if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) continue;
            faces.push_back(t);
            const V3 n = unit(cross(sub(points[t[1]], points[t[0]]), sub(points[t[2]], points[t[0]])));
            for (int c = 0; c < 3; c++) {
                const int a = t[c], b = t[(c + 1) % 3];
                const V3 u = unit(sub(points[b], points[a])), v = unit(sub(points[t[(c + 2) % 3]], points[a]));
                const float angle = std::acos(std::clamp(dot(u, v), -1.0f, 1.0f));
                for (int k = 0; k < 3; k++) normals[a][k] += n[k] * angle;
                edges.push_back({ a, b }); edges.push_back({ b, a });
            }
        }
        for (V3 & n : normals) n = unit(n);
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        first.assign(points.size() + 1, 0);
        for (auto & e : edges) { first[e.first + 1]++; next.push_back(e.second); }
        std::partial_sum(first.begin(), first.end(), first.begin());
    }
};

namespace {
RigCloud sample_surface(const Welded & m, std::mt19937_64 & rng) { // evenly spread, like trimesh's sample_surface_even
    std::vector<double> area;
    double total = 0;
    for (const auto & f : m.faces) {
        const V3 c = cross(sub(m.points[f[1]], m.points[f[0]]), sub(m.points[f[2]], m.points[f[0]]));
        area.push_back(total += std::sqrt(dot(c, c)) / 2);
    }
    if (!(total > 0)) throw std::runtime_error("the model has no surface to rig");
    std::uniform_real_distribution<double> uniform;
    RigCloud r;
    const float apart = (float) (total / 3072);
    for (int tries = 0; r.points.size() < 1024; tries++) {
        const size_t i = std::min<size_t>(std::lower_bound(area.begin(), area.end(), uniform(rng) * total) - area.begin(), m.faces.size() - 1);
        float u = (float) uniform(rng), v = (float) uniform(rng);
        if (u + v > 1) { u = 1 - u; v = 1 - v; }
        const V3 a = m.points[m.faces[i][0]], b = sub(m.points[m.faces[i][1]], a), c = sub(m.points[m.faces[i][2]], a);
        const V3 p { a[0] + u * b[0] + v * c[0], a[1] + u * b[1] + v * c[1], a[2] + u * b[2] + v * c[2] };
        if (tries < 3072 && std::any_of(r.points.begin(), r.points.end(), [&](const V3 & q) { const V3 d = sub(p, q); return dot(d, d) < apart; })) continue;
        r.points.push_back(p);
        r.normals.push_back(unit(cross(b, c)));
    }
    return r;
}

// f(i, sum over the neighbours of i, their number), for all vertices
template <class F> void around(const Welded & m, const std::vector<float> & x, int joints, F f) {
    #pragma omp parallel
    {
        std::vector<float> sum(joints);
        #pragma omp for schedule(static)
        for (int i = 0; i < (int) m.points.size(); i++) {
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int e = m.first[i]; e < m.first[i + 1]; e++) {
                const float * from = &x[(size_t) m.next[e] * joints];
                for (int j = 0; j < joints; j++) sum[j] += from[j];
            }
            f(i, sum.data(), m.first[i + 1] - m.first[i]);
        }
    }
}
} // namespace

// The network gives everything near a limb to that limb: hair beside an arm, a sword beside a leg. Such parts are found by their
// distance to the limb's bones, in units of the limb's own thickness, and become rigid parts of what they hang from.
// weights: [vertices][joints], changed in place. joints: like m.points.
static void reattach(const Welded & m, const std::vector<V3> & joints, const std::vector<int> & parents, const std::vector<std::string> & labels, std::vector<float> & weights) {
    constexpr int SLICES = 4, SECTORS = 8;
    constexpr float FAR = 2.6f; // times the thickness
    const int n = (int) m.points.size(), count = (int) joints.size();
    // Limbs by number, -1 for the trunk and head
    std::vector<int> limb(count, -1);
    int limbs = 0;
    for (int j = 1; j < count; j++) {
        const std::string & l = labels[j];
        if (l == "Bone") return; // unknown build: no telling limbs from trunk
        if (l != "Tail" && l.compare(0, 5, "Left ") && l.compare(0, 6, "Right ")) continue;
        limb[j] = limb[parents[j]] >= 0 ? limb[parents[j]] : limbs++;
    }
    if (!limbs) return;
    struct Bone { V3 from, along; float length; int limb; std::array<float, SLICES> thickness; };
    std::vector<Bone> bones;
    std::vector<char> has_child(count);
    auto put = [&](const V3 & from, const V3 & to, int l) {
        const V3 d = sub(to, from);
        const float length = std::sqrt(dot(d, d));
        if (length > 1e-5f) bones.push_back({ from, { d[0] / length, d[1] / length, d[2] / length }, length, l, {} });
    };
    for (int j = 1; j < count; j++) if (limb[j] >= 0 && limb[parents[j]] >= 0) { put(joints[parents[j]], joints[j], limb[j]); has_child[parents[j]] = 1; }
    for (int j = 1; j < count; j++) if (limb[j] >= 0 && !has_child[j]) { // the flesh goes on behind the last joint
        const V3 d = sub(joints[j], joints[parents[j]]);
        put(joints[j], { joints[j][0] + 0.7f * d[0], joints[j][1] + 0.7f * d[1], joints[j][2] + 0.7f * d[2] }, limb[j]);
    }
    std::vector<int> owner(n);
    for (int i = 0; i < n; i++) owner[i] = (int) (std::max_element(&weights[(size_t) i * count], &weights[(size_t) i * count] + count) - &weights[(size_t) i * count]);
    struct Place { int bone = -1, slice = 0; float distance = 1e30f; V3 off {}; };
    auto nearest = [&](int i) {
        Place best;
        for (size_t b = 0; b < bones.size(); b++) if (bones[b].limb == limb[owner[i]]) {
            const V3 d = sub(m.points[i], bones[b].from);
            const float t = std::clamp(dot(d, bones[b].along), 0.0f, bones[b].length);
            const V3 off { d[0] - t * bones[b].along[0], d[1] - t * bones[b].along[1], d[2] - t * bones[b].along[2] };
            const float far = std::sqrt(dot(off, off));
            if (far < best.distance) best = { (int) b, std::min(SLICES - 1, (int) (t / bones[b].length * SLICES)), far, off };
        }
        return best;
    };
    std::vector<Place> place(n);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) if (limb[owner[i]] >= 0) place[i] = nearest(i);
    // Thickness: the nearest surface in each direction around the bone, the middle one of those
    std::vector<std::array<std::array<float, SECTORS>, SLICES>> around_bone(bones.size());
    for (auto & b : around_bone) for (auto & s : b) s.fill(1e30f);
    auto sector_of = [&](int i) {
        const V3 & a = bones[place[i].bone].along, side = unit(cross(a, std::fabs(a[0]) < 0.7f ? V3 { 1, 0, 0 } : V3 { 0, 1, 0 })), other = cross(a, side);
        return std::min(SECTORS - 1, (int) ((std::atan2(dot(place[i].off, other), dot(place[i].off, side)) / (2 * (float) M_PI) + 0.5f) * SECTORS));
    };
    for (int i = 0; i < n; i++) if (place[i].bone >= 0) {
        float & to = around_bone[place[i].bone][place[i].slice][sector_of(i)];
        to = std::min(to, place[i].distance);
    }
    std::vector<float> of_limb;
    std::vector<std::vector<float>> all(limbs);
    for (size_t b = 0; b < bones.size(); b++) for (int s = 0; s < SLICES; s++) {
        std::vector<float> seen;
        for (float v : around_bone[b][s]) if (v < 1e29f) seen.push_back(v);
        bones[b].thickness[s] = 0;
        if (seen.size() < 4) continue;
        std::nth_element(seen.begin(), seen.begin() + seen.size() / 2, seen.end());
        all[bones[b].limb].push_back(bones[b].thickness[s] = seen[seen.size() / 2]);
    }
    for (auto & v : all) { std::sort(v.begin(), v.end()); of_limb.push_back(v.empty() ? 0 : v[v.size() / 2]); }
    std::vector<char> loose(n);
    for (int i = 0; i < n; i++) if (place[i].bone >= 0) {
        const Bone & b = bones[place[i].bone];
        float t = of_limb[b.limb];
        for (int s = std::max(0, place[i].slice - 1); s <= std::min(SLICES - 1, place[i].slice + 1); s++) t = std::max(t, b.thickness[s]);
        loose[i] = t > 0 && place[i].distance > FAR * t;
    }
    // So is a small piece of a limb's surface that is cut off from the rest
    std::vector<char> done(n);
    std::vector<std::vector<std::vector<int>>> pieces(limbs);
    for (int i = 0; i < n; i++) if (limb[owner[i]] >= 0 && !loose[i] && !done[i]) {
        std::vector<int> part { i };
        done[i] = 1;
        for (size_t k = 0; k < part.size(); k++) for (int e = m.first[part[k]]; e < m.first[part[k] + 1]; e++) {
            const int v = m.next[e];
            if (limb[owner[v]] == limb[owner[i]] && !loose[v] && !done[v]) { done[v] = 1; part.push_back(v); }
        }
        pieces[limb[owner[i]]].push_back(std::move(part));
    }
    for (auto & of : pieces) {
        size_t largest = 0;
        for (auto & p : of) largest = std::max(largest, p.size());
        for (auto & p : of) if (p.size() < largest / 4) for (int v : p) loose[v] = 1;
    }
    // Connected loose parts, each to the joint it touches most. The trunk and head come first: what hangs from them may well lean
    // against a limb, but what a hand holds touches nothing else.
    std::vector<char> seen(n);
    for (int i = 0; i < n; i++) if (loose[i] && !seen[i]) {
        std::vector<int> part { i }, trunk(count), limb_touch(count);
        seen[i] = 1;
        for (size_t k = 0; k < part.size(); k++) for (int e = m.first[part[k]]; e < m.first[part[k] + 1]; e++) {
            const int v = m.next[e];
            if (!loose[v]) { (limb[owner[v]] < 0 ? trunk : limb_touch)[owner[v]]++; continue; }
            if (!seen[v]) { seen[v] = 1; part.push_back(v); }
        }
        const std::vector<int> & touch = std::accumulate(trunk.begin(), trunk.end(), 0) >= 3 ? trunk : limb_touch;
        const int to = (int) (std::max_element(touch.begin(), touch.end()) - touch.begin());
        if (getenv("FLITO_PROFILE") && part.size() > 20) printf("    loose part: %zu vertices of %s to %s\n", part.size(), labels[owner[i]].c_str(), labels[to].c_str());
        if (!touch[to]) continue;
        for (int v : part) { std::fill_n(&weights[(size_t) v * count], count, 0.0f); weights[(size_t) v * count + to] = 1; }
    }
}

// Scores of some vertices -> weights of all: spread the scores, keep the five best of each vertex, softmax, smooth.
static std::vector<float> make_weights(const Welded & m, const std::vector<int> & scored, const std::vector<float> & logits, const std::vector<V3> & at, const std::vector<int> & parents, const std::vector<std::string> & labels) {
    const int joints = (int) at.size();
    const int n = (int) m.points.size();
    std::vector<float> x((size_t) n * joints), y;
    std::vector<char> known(n), have(n);
    for (size_t k = 0; k < scored.size(); k++) {
        std::copy_n(&logits[k * joints], joints, &x[(size_t) scored[k] * joints]);
        known[scored[k]] = have[scored[k]] = 1;
    }
    if ((int) scored.size() < n) {
        std::vector<int> open, later;
        for (int i = 0; i < n; i++) if (!have[i]) open.push_back(i);
        while (!open.empty()) { // outward from the scored ones
            std::vector<int> done;
            later.clear();
            for (int i : open) {
                int count = 0;
                for (int e = m.first[i]; e < m.first[i + 1]; e++) if (have[m.next[e]]) {
                    count++;
                    for (int j = 0; j < joints; j++) x[(size_t) i * joints + j] += x[(size_t) m.next[e] * joints + j];
                }
                for (int j = 0; j < joints && count; j++) x[(size_t) i * joints + j] /= count;
                (count ? done : later).push_back(i);
            }
            for (int i : done) have[i] = 1;
            if (done.empty()) { // a loose part without any scored vertex: take the nearest one's
                for (int i : later) {
                    const int k = *std::min_element(scored.begin(), scored.end(), [&](int a, int b) { const V3 p = sub(m.points[a], m.points[i]), q = sub(m.points[b], m.points[i]); return dot(p, p) < dot(q, q); });
                    std::copy_n(&x[(size_t) k * joints], joints, &x[(size_t) i * joints]);
                }
                break;
            }
            open.swap(later);
        }
        for (int round = 0; round < 10; round++) {
            y = x;
            around(m, x, joints, [&](int i, const float * sum, int count) { if (!known[i] && count) for (int j = 0; j < joints; j++) y[(size_t) i * joints + j] = sum[j] / count; });
            x.swap(y);
        }
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        float * w = &x[(size_t) i * joints];
        std::vector<float> best(w, w + joints);
        const int k = std::min(5, joints);
        std::nth_element(best.begin(), best.begin() + k - 1, best.end(), std::greater<float>());
        const float least = best[k - 1], top = *std::max_element(w, w + joints);
        float sum = 0;
        for (int j = 0; j < joints; j++) sum += w[j] = w[j] >= least ? std::exp(w[j] - top) : 0;
        float kept = 0;
        for (int j = 0; j < joints; j++) { w[j] /= sum; if (w[j] < 0.068f) w[j] = 0; kept += w[j]; }
        for (int j = 0; j < joints; j++) w[j] /= kept;
    }
    if (!getenv("FLITO_KEEP_WEIGHTS")) reattach(m, at, parents, labels, x);
    y.resize(x.size());
    for (int round = 0; round < 10; round++) {
        around(m, x, joints, [&](int i, const float * sum, int count) {
            for (int j = 0; j < joints; j++) { const size_t at = (size_t) i * joints + j; y[at] = count ? 0.65f * x[at] + 0.35f * sum[j] / count : x[at]; }
        });
        x.swap(y);
    }
    return x;
}

static void four_best(const float * w, int joints, std::array<uint16_t, 4> & at, std::array<float, 4> & weight) {
    at = {}; weight = {};
    float sum = 0;
    std::vector<int> order(joints);
    std::iota(order.begin(), order.end(), 0);
    const int k = std::min(4, joints);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return w[a] > w[b]; });
    for (int i = 0; i < k; i++) { weight[i] = w[order[i]]; at[i] = weight[i] > 0 ? (uint16_t) order[i] : 0; sum += weight[i]; }
    for (float & v : weight) v /= sum;
}

Rig make_rig(const Weights & file, const Mesh & model, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Rig r;
    r.model = std::make_shared<const Welded>(model);
    const Welded & m = *r.model;
    RigCloud cloud = sample_surface(m, rng), vertices;
    V3 lo = cloud.points[0], hi = lo, centre;
    for (const V3 & p : cloud.points) for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); }
    float scale = 0;
    for (int a = 0; a < 3; a++) { centre[a] = (lo[a] + hi[a]) / 2; scale = std::max(scale, (hi[a] - lo[a]) / 2); }
    auto box = [&](V3 p) { for (int a = 0; a < 3; a++) p[a] = (p[a] - centre[a]) / scale; return p; };
    for (V3 & p : cloud.points) p = box(p);
    r.scored.resize(m.points.size());
    std::iota(r.scored.begin(), r.scored.end(), 0);
    std::shuffle(r.scored.begin(), r.scored.end(), rng);
    if (r.scored.size() > SCORED) r.scored.resize(SCORED);
    for (int i : r.scored) { vertices.points.push_back(box(m.points[i])); vertices.normals.push_back(m.normals[i]); }
    RigResult net = run_rig(file, cloud, vertices, RigNoise(rng()));
    r.scores = std::move(net.logits);
    r.skeleton.parents = std::move(net.parents);
    for (V3 p : net.joints) { for (int a = 0; a < 3; a++) p[a] = p[a] * scale + centre[a]; r.skeleton.joints.push_back(turn(p)); }
    return r;
}

std::vector<Skin> make_skins(const Rig & rig, const std::vector<const Mesh *> & models) {
    const auto t0 = std::chrono::steady_clock::now();
    const Welded & m = *rig.model;
    const int joints = (int) rig.skeleton.joints.size();
    std::vector<V3> at;
    for (const V3 & p : rig.skeleton.joints) at.push_back(turn(p));
    const std::vector<float> w = make_weights(m, rig.scored, rig.scores, at, rig.skeleton.parents, label_joints(rig.skeleton));
    std::vector<Skin> skins;
    for (const Mesh * model : models) {
        const Welded o(*model);
        std::vector<int> from(o.points.size());
        if (o.points == m.points) std::iota(from.begin(), from.end(), 0);
        else {
            // Another model takes the weights of the nearest vertex on a surface that faces the same way
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < o.points.size(); i++) {
                float best = 1e30f;
                for (size_t k = 0; k < m.points.size(); k++) {
                    const V3 d = sub(o.points[i], m.points[k]);
                    const float far = dot(d, d);
                    if (far < best && dot(o.normals[i], m.normals[k]) > 0.2f) { best = far; from[i] = (int) k; }
                }
            }
        }
        Skin s;
        s.joints.resize(o.of.size()); s.weights.resize(o.of.size());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < o.of.size(); i++) four_best(&w[(size_t) from[o.of[i]] * joints], joints, s.joints[i], s.weights[i]);
        skins.push_back(std::move(s));
    }
    if (getenv("FLITO_PROFILE")) printf("    skinning %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return skins;
}
