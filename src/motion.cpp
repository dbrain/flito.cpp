// Everything around the motion network: tokens, what each joint is, and turning its output into bone rotations.
#include "motion.hpp"
#include "clips.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

using V3 = std::array<float, 3>;
using Q4 = std::array<float, 4>; // x y z w

static V3 to_motion(const V3 & p)  { return { p[1], p[2], p[0] }; } // the decoder's front is +x and up +z, the network's +z and +y
static V3 to_decoder(const V3 & p) { return { p[2], p[0], p[1] }; }

// ---- tokens: sentencepiece's unigram model, for plain text

std::vector<int> tokenize(const Weights & file, const std::string & text) {
    static const std::string SPACE = "\xe2\x96\x81";
    const std::vector<std::string> pieces = file.strings("vocab.pieces");
    const float * scores = (const float *) file.tensors("vocab").at("scores")->data;
    std::unordered_map<std::string, int> id;
    size_t longest = 0;
    for (size_t i = 0; i < pieces.size(); i++) if (scores[i] > -1e8f) { id.emplace(pieces[i], (int) i); longest = std::max(longest, pieces[i].size()); }
    std::string s;
    bool gap = true;
    for (char c : text) {
        if ((unsigned char) c <= ' ') { gap = true; continue; }
        if (gap) s += SPACE;
        gap = false;
        s += c;
    }
    const float unknown = *std::min_element(scores, scores + pieces.size(), [](float a, float b) { return (a > -1e8f ? a : 0) < (b > -1e8f ? b : 0); }) - 10;
    std::vector<float> best(s.size() + 1, -1e30f);
    std::vector<std::pair<size_t, int>> from(s.size() + 1);
    best[0] = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (best[i] < -1e29f || ((unsigned char) s[i] & 0xC0) == 0x80) continue;
        size_t letter = 1;
        while (i + letter < s.size() && ((unsigned char) s[i + letter] & 0xC0) == 0x80) letter++;
        bool single = false;
        for (size_t n = 1; n <= longest && i + n <= s.size(); n++) {
            const auto p = id.find(s.substr(i, n));
            if (p == id.end()) continue;
            single |= n == letter;
            if (best[i] + scores[p->second] > best[i + n]) { best[i + n] = best[i] + scores[p->second]; from[i + n] = { i, p->second }; }
        }
        if (!single && best[i] + unknown > best[i + letter]) { best[i + letter] = best[i] + unknown; from[i + letter] = { i, 2 }; }
    }
    std::vector<int> r;
    for (size_t i = s.size(); i; i = from[i].first) r.push_back(from[i].second);
    std::reverse(r.begin(), r.end());
    if (r.empty()) throw std::runtime_error("empty prompt");
    if (r.size() > 63) r.resize(63);
    r.push_back(1); // end of sequence
    return r;
}

// ---- labels

namespace {
struct Tree {
    std::vector<V3> p;
    std::vector<int> parent, size;
    std::vector<std::vector<int>> kids;
    explicit Tree(const Skeleton & s) : parent(s.parents), size(s.joints.size(), 1), kids(s.joints.size()) {
        for (const V3 & j : s.joints) p.push_back(to_motion(j));
        parent[0] = -1;
        for (size_t i = p.size(); i-- > 1;) { size[parent[i]] += size[i]; }
        for (size_t i = 1; i < p.size(); i++) kids[parent[i]].push_back((int) i);
    }
    std::vector<int> below(int j) const { std::vector<int> r { j }; for (size_t i = 0; i < r.size(); i++) r.insert(r.end(), kids[r[i]].begin(), kids[r[i]].end()); return r; }
    std::vector<int> main_path(int j) const {
        std::vector<int> r { j };
        while (!kids[r.back()].empty()) r.push_back(*std::max_element(kids[r.back()].begin(), kids[r.back()].end(), [&](int a, int b) { return size[a] < size[b]; }));
        return r;
    }
    float lowest(int j) const { float y = 1e30f; for (int k : below(j)) y = std::min(y, p[k][1]); return y; }
    float highest(int j) const { float y = -1e30f; for (int k : below(j)) y = std::max(y, p[k][1]); return y; }
};
float gap(const V3 & a, const V3 & b) { return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }

struct Labels {
    const Tree & t;
    std::vector<std::string> out;
    explicit Labels(const Tree & tree) : t(tree), out(tree.p.size()) {}
    void leg(int root, const std::string & side) {
        const std::vector<int> path = t.main_path(root);
        static const char * names[] = { "Thigh", "Shin", "Foot", "Toe" };
        for (int j : t.below(root)) out[j] = side + "Toe";
        for (size_t i = 0; i < path.size(); i++) out[path[i]] = side + names[std::min<size_t>(i, 3)];
    }
    void fingers(int hand, const std::string & side) {
        const std::vector<int> & f = t.kids[hand];
        std::vector<int> order(f.begin(), f.end());
        static const char * names[] = { "Thumb Finger", "Index Finger", "Middle Finger", "Ring Finger", "Pinky Finger" };
        const bool named = f.size() >= 3 && f.size() <= 5;
        if (named) { // the thumb is set apart from the others, which follow by their distance to it
            auto apart = [&](int j) { V3 m {}; for (int k : f) if (k != j) for (int a = 0; a < 3; a++) m[a] += t.p[k][a] / (f.size() - 1); return gap(m, t.p[j]); };
            const int thumb = *std::max_element(f.begin(), f.end(), [&](int a, int b) { return apart(a) < apart(b); });
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return gap(t.p[a], t.p[thumb]) < gap(t.p[b], t.p[thumb]); });
        }
        for (size_t i = 0; i < order.size(); i++) for (int j : t.below(order[i])) out[j] = side + (named ? names[i] : "Finger");
    }
    void arm(int root, const std::string & side) {
        const std::vector<int> path = t.main_path(root);
        size_t hand = path.size() >= 4 ? 3 : path.size() - 1;
        for (size_t i = 2; i < path.size(); i++) if (t.kids[path[i]].size() >= 2) { hand = i; break; }
        for (int j : t.below(root)) out[j] = side + "Finger";
        static const char * names[] = { "Hand", "Forearm", "Upper Arm", "Shoulder" };
        for (size_t i = 0; i <= hand; i++) out[path[i]] = side + names[std::min<size_t>(hand - i, 3)];
        fingers(path[hand], side);
    }
    std::string side(int a, int b) const { // of limb a, seen against its counterpart b
        auto lateral = [&](int j) { float x = 0; const auto s = t.below(j); for (int k : s) x += t.p[k][0] / s.size(); return x; };
        return lateral(a) > lateral(b) ? "Left " : "Right ";
    }

    // Two legs, a spine, two arms and a head, told apart by how the skeleton branches and what points up. Works in any pose.
    bool biped() {
        if (t.kids[0].size() < 3) return false;
        const std::vector<int> & k = t.kids[0];
        const int up = *std::max_element(k.begin(), k.end(), [&](int a, int b) { return t.highest(a) < t.highest(b); });
        int chest = up;
        std::vector<int> spine { up };
        while (t.kids[chest].size() == 1) spine.push_back(chest = t.kids[chest][0]);
        if (t.kids[chest].size() < 3) return false;
        std::vector<int> legs;
        for (int j : k) if (j != up && t.main_path(j).size() >= 3) legs.push_back(j);
        std::sort(legs.begin(), legs.end(), [&](int a, int b) { return t.lowest(a) < t.lowest(b); });
        if (legs.size() < 2) return false;
        const float height = t.highest(0) - t.lowest(0);
        const float lean = std::hypot(t.p[chest][0] - t.p[0][0], t.p[chest][2] - t.p[0][2]);
        if (t.lowest(legs[1]) > t.p[0][1] - 0.1f * height || t.p[chest][1] - t.p[0][1] < 0.5f * lean) return false; // a dinosaur's back is level
        std::vector<int> limbs = t.kids[chest];
        // The arms are the two that mirror each other where they start, however they are held; the neck is what goes up most of the others
        int one = -1, two = -1, neck = -1;
        float least = 1e30f;
        for (size_t a = 0; a < limbs.size(); a++) for (size_t b = a + 1; b < limbs.size(); b++) {
            const std::vector<int> x = t.main_path(limbs[a]), y = t.main_path(limbs[b]);
            if (x.size() < 3 || y.size() < 3) continue;
            const V3 & c = t.p[chest], & u = t.p[x[0]], & v = t.p[y[0]];
            const float apart = std::hypot(u[0] - v[0], u[2] - v[2]), off = std::hypot(u[0] + v[0] - 2 * c[0], u[2] + v[2] - 2 * c[2]);
            int other = -1;
            for (int k : limbs) if (k != limbs[a] && k != limbs[b]) {
                auto rise = [&](int j) { return t.p[j][1] - c[1] - std::hypot(t.p[j][0] - c[0], t.p[j][2] - c[2]); };
                if (other < 0 || rise(k) > rise(other)) other = k;
            }
            const float cost = off / std::max(apart, 1e-6f) + std::fabs(u[1] - v[1]) / std::max(apart, 1e-6f) + std::fabs((float) x.size() - y.size()) / 4
                               - 0.5f * (t.p[t.main_path(other)[0]][1] - c[1]) / height;
            if (cost < least) { least = cost; one = limbs[a]; two = limbs[b]; neck = other; }
        }
        if (neck < 0) return false;
        limbs = { one, two };
        out[0] = "Hips";
        for (int j : spine) out[j] = "Spine";
        const std::vector<int> head = t.main_path(neck);
        for (int j : t.below(neck)) out[j] = "Head";
        if (head.size() > 1) out[head[0]] = "Neck";
        leg(legs[0], side(legs[0], legs[1])); leg(legs[1], side(legs[1], legs[0]));
        arm(limbs[0], side(limbs[0], limbs[1])); arm(limbs[1], side(limbs[1], limbs[0]));
        return true;
    }

    // Four legs on a level body, one pair at the root or near it and one further ahead
    bool quadruped() {
        const float height = t.highest(0) - t.lowest(0), floor = t.lowest(0);
        std::vector<std::vector<int>> pairs; // roots of limbs that hang from one joint and reach the floor
        std::vector<int> at;
        for (size_t j = 0; j < t.p.size(); j++) {
            std::vector<int> legs;
            for (int k : t.kids[j]) if (t.main_path(k).size() >= 3 && t.lowest(k) < floor + 0.15f * height && t.lowest(k) < t.p[j][1] - 0.2f * height) {
                bool branches = false; // a spine with legs further down is not a leg
                for (int b : t.main_path(k)) branches |= std::count_if(t.kids[b].begin(), t.kids[b].end(), [&](int c) { return t.main_path(c).size() >= 3; }) >= 2;
                if (!branches) legs.push_back(k);
            }
            if (legs.size() == 2) { pairs.push_back(legs); at.push_back((int) j); }
        }
        if (pairs.size() != 2) return false;
        const int front = t.p[at[0]][2] > t.p[at[1]][2] ? 0 : 1, back = 1 - front;
        auto line = [&](int j) { std::vector<int> r; for (; j >= 0; j = t.parent[j]) r.push_back(j); return r; };
        for (int j : line(at[front])) out[j] = "Spine";
        for (int j : line(at[back])) out[j] = "Spine";
        // the longest other branch of the front joint is neck and head, whatever else starts at the hips is the tail
        std::vector<int> others;
        for (int k : t.kids[at[front]]) if (k != pairs[front][0] && k != pairs[front][1] && out[k].empty()) others.push_back(k);
        if (!others.empty()) {
            const std::vector<int> neck = t.main_path(*std::max_element(others.begin(), others.end(), [&](int a, int b) { return t.p[t.main_path(a).back()][2] < t.p[t.main_path(b).back()][2]; }));
            for (int j : t.below(neck[0])) out[j] = "Head";
            for (size_t i = 0; i + 1 < neck.size() && i < 2; i++) out[neck[i]] = "Neck";
        }
        for (int j : line(at[back])) for (int k : t.kids[j]) if (out[k].empty() && k != pairs[back][0] && k != pairs[back][1] && t.p[t.main_path(k).back()][2] < t.p[j][2]) for (int b : t.below(k)) out[b] = "Tail";
        out[at[back]] = "Hips";
        for (int i = 0; i < 2; i++) { leg(pairs[back][i], side(pairs[back][i], pairs[back][1 - i])); arm(pairs[front][i], side(pairs[front][i], pairs[front][1 - i])); }
        return true;
    }
};
} // namespace

std::vector<std::string> label_joints(const Skeleton & s) {
    const Tree t(s);
    for (const bool upright : { true, false }) {
        Labels l(t);
        if (upright ? !l.biped() : !l.quadruped()) continue;
        for (std::string & n : l.out) if (n.empty()) n = "Bone";
        return l.out;
    }
    return std::vector<std::string>(s.joints.size(), "Bone");
}

// ---- the skeleton as the network wants it

MotionSkeleton motion_skeleton(const Skeleton & s, const std::vector<std::string> & labels) {
    const int n = (int) s.joints.size();
    MotionSkeleton m;
    m.labels = labels; m.parents = s.parents;
    m.parents.at(0) = -1;
    for (const V3 & j : s.joints) m.rest.push_back(to_motion(j));
    std::vector<float> d((size_t) n * n);
    float longest = 0;
    for (int i = 1; i < n; i++) for (int j = 0; j < i; j++) {
        const int p = m.parents[i];
        if (p < 0 || p >= i) throw std::runtime_error("the skeleton needs one root and parents before children");
        d[(size_t) i * n + j] = d[(size_t) j * n + i] = d[(size_t) p * n + j] + gap(m.rest[i], m.rest[p]);
        longest = std::max(longest, d[(size_t) i * n + j]);
    }
    if (!(longest > 0)) throw std::runtime_error("the skeleton has no extent");
    m.scale = 2 / longest;
    m.origin = { m.rest[0][0], 1e30f, m.rest[0][2] };
    for (const V3 & j : m.rest) m.origin[1] = std::min(m.origin[1], j[1]);
    for (V3 & j : m.rest) for (int a = 0; a < 3; a++) j[a] = (j[a] - m.origin[a]) * m.scale;
    return m;
}

// ---- the network's output

static Q4 from_six(const float * v) { // the first two columns of a rotation matrix, roughly
    float x[3], y[3], z[3], l = std::hypot(v[0], v[1], v[2]);
    if (!(l > 1e-6f)) return { 0, 0, 0, 1 };
    for (int a = 0; a < 3; a++) x[a] = v[a] / l;
    for (int a = 0; a < 3; a++) z[a] = x[(a + 1) % 3] * v[3 + (a + 2) % 3] - x[(a + 2) % 3] * v[3 + (a + 1) % 3];
    l = std::hypot(z[0], z[1], z[2]);
    if (!(l > 1e-6f)) return { 0, 0, 0, 1 };
    for (float & c : z) c /= l;
    for (int a = 0; a < 3; a++) y[a] = z[(a + 1) % 3] * x[(a + 2) % 3] - z[(a + 2) % 3] * x[(a + 1) % 3];
    const float w = std::sqrt(std::max(0.0f, 1 + x[0] + y[1] + z[2])) / 2, i = std::sqrt(std::max(0.0f, 1 + x[0] - y[1] - z[2])) / 2,
                j = std::sqrt(std::max(0.0f, 1 - x[0] + y[1] - z[2])) / 2, k = std::sqrt(std::max(0.0f, 1 - x[0] - y[1] + z[2])) / 2;
    if (w >= i && w >= j && w >= k) return { (y[2] - z[1]) / (4 * w), (z[0] - x[2]) / (4 * w), (x[1] - y[0]) / (4 * w), w };
    if (i >= j && i >= k) return { i, (x[1] + y[0]) / (4 * i), (z[0] + x[2]) / (4 * i), (y[2] - z[1]) / (4 * i) };
    if (j >= k) return { (x[1] + y[0]) / (4 * j), j, (y[2] + z[1]) / (4 * j), (z[0] - x[2]) / (4 * j) };
    return { (z[0] + x[2]) / (4 * k), (y[2] + z[1]) / (4 * k), k, (x[1] - y[0]) / (4 * k) };
}

Animation decode_motion(const Weights & file, const MotionSkeleton & s, const std::vector<float> & features, const std::string & name) {
    const auto t = file.tensors("motion");
    const float * mean = (const float *) t.at("mean")->data, * sd = (const float *) t.at("std")->data;
    const int n = (int) s.rest.size();
    Animation a;
    a.name = name;
    a.frames = (int) (features.size() / n / MOTION_CHANNELS);
    a.rotation.assign((size_t) a.frames * n, { 0, 0, 0, 1 });
    V3 at {};
    for (int f = 0; f < a.frames; f++) {
        auto value = [&](int frame, int j, int c) { const int k = (j ? MOTION_CHANNELS : 0) + c; return features[((size_t) frame * n + j) * MOTION_CHANNELS + c] * sd[k] + mean[k]; };
        auto turn = [&](int j) { float v[6]; for (int c = 0; c < 6; c++) v[c] = value(f, j, 3 + c); return from_six(v); };
        // Joint j's slot holds its parent's rotation, so a joint with several children has several estimates of its own
        std::vector<Q4> sum(n, Q4 {});
        for (int j = 1; j < n; j++) {
            const Q4 q = turn(j);
            Q4 & to = sum[s.parents[j]];
            const float sign = q[0] * to[0] + q[1] * to[1] + q[2] * to[2] + q[3] * to[3] < 0 ? -1 : 1;
            for (int c = 0; c < 4; c++) to[c] += sign * q[c];
        }
        for (int j = 0; j < n; j++) {
            const float l = std::sqrt(sum[j][0] * sum[j][0] + sum[j][1] * sum[j][1] + sum[j][2] * sum[j][2] + sum[j][3] * sum[j][3]);
            if (!(l > 0)) continue;
            const V3 v = to_decoder({ sum[j][0] / l, sum[j][1] / l, sum[j][2] / l });
            a.rotation[(size_t) f * n + j] = { v[0], v[1], v[2], sum[j][3] / l };
        }
        if (f) { // the root's own slot: the turn from where it looks to straight ahead; its velocity is measured after that turn
            const Q4 q = turn(0);
            const float v[3] = { value(f - 1, 0, 9), 0, value(f - 1, 0, 11) }, u[3] = { -q[0], -q[1], -q[2] }, w = q[3];
            float c[3], r[3];
            for (int i = 0; i < 3; i++) c[i] = u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3] + w * v[i];
            for (int i = 0; i < 3; i++) r[i] = v[i] + 2 * (u[(i + 1) % 3] * c[(i + 2) % 3] - u[(i + 2) % 3] * c[(i + 1) % 3]);
            at[0] += r[0]; at[2] += r[2];
        }
        at[1] = value(f, 0, 1);
        a.root.push_back(to_decoder({ at[0] / s.scale + s.origin[0], at[1] / s.scale + s.origin[1], at[2] / s.scale + s.origin[2] }));
    }
    return a;
}

static V3 turned(const V3 & p, float by) { const float c = std::cos(by), s = std::sin(by); return { c * p[0] - s * p[1], s * p[0] + c * p[1], p[2] }; }

std::vector<Animation> animate(const Weights & file, const Skeleton & skeleton, const std::vector<std::string> & labels, float heading, const std::vector<Prompt> & prompts, const MotionOptions & o) {
    // The network's cost grows with the joints and it knows little about fingers: they keep their pose, except for one at each
    // hand, whose slot holds the hand's own turn.
    std::vector<int> kept, as(labels.size(), -1);
    std::vector<char> has_finger(labels.size());
    Skeleton body;
    std::vector<std::string> names;
    for (size_t j = 0; j < labels.size(); j++) {
        const int p = skeleton.parents[j];
        if (labels[j].find("Finger") != std::string::npos) {
            if (as[p] < 0 || has_finger[p] || labels[p].find("Hand") == std::string::npos) continue;
            has_finger[p] = 1;
        } else if (j && as[p] < 0) continue;
        as[j] = (int) kept.size();
        kept.push_back((int) j);
        body.joints.push_back(turned(skeleton.joints[j], -heading)); // the network wants it to look ahead
        body.parents.push_back(j ? as[p] : 0);
        names.push_back(labels[j]);
    }
    const MotionSkeleton s = motion_skeleton(body, names);
    std::vector<std::string> texts;
    const bool person = stands_like_a_person(skeleton, labels);
    for (const Prompt & p : prompts) texts.push_back(caption(p.text, person));
    const std::vector<std::vector<float>> captions = encode_prompts(file, texts);
    trim_gpu_pool();
    MotionNet net(file, s);
    std::vector<Animation> r;
    for (size_t i = 0; i < prompts.size(); i++) {
        // Now and then the network makes a clip that stands still, or one of somebody lying down. Another try mostly helps; if they all
        // lie down, that is what was asked for.
        constexpr float ALIVE = 0.2f;
        std::vector<Animation> tries;
        std::vector<float> alive;
        std::vector<char> fallen;
        const bool walks = texts[i].find(" walk") != std::string::npos; // and not bent over
        for (int k = 0; k < o.tries; k++) {
            std::mt19937_64 rng(o.seed + i + 1000003ull * k);
            std::normal_distribution<float> normal;
            std::vector<float> noise((size_t) net.frames() * s.rest.size() * MOTION_CHANNELS);
            for (float & x : noise) x = normal(rng);
            tries.push_back(decode_motion(file, s, net.sample(captions[i], std::move(noise), o.steps, o.guidance), prompts[i].name));
            alive.push_back(liveliness(tries.back(), body));
            const Animation & a = tries.back();
            fallen.push_back(lean(a, body, 0) > 53 || (walks && std::min({ lean(a, body, a.frames / 4), lean(a, body, a.frames / 2), lean(a, body, a.frames * 3 / 4) }) > 18));
            if (alive.back() >= ALIVE && !fallen.back()) break;
        }
        const bool lying = std::count(fallen.begin(), fallen.end(), 1) > (int) tries.size() / 2;
        size_t best = 0;
        auto worth = [&](size_t k) { return std::min(alive[k], ALIVE) - (fallen[k] && !lying ? 1 : 0); };
        for (size_t k = 1; k < tries.size(); k++) if (worth(k) > worth(best)) best = k;
        Animation a = std::move(tries[best]);
        a.still = alive[best] < ALIVE / 2;
        std::vector<Q4> all((size_t) a.frames * labels.size(), { 0, 0, 0, 1 });
        for (int f = 0; f < a.frames; f++) for (size_t k = 0; k < kept.size(); k++) all[f * labels.size() + kept[k]] = a.rotation[f * kept.size() + k];
        for (Q4 & q : all) { const V3 v = turned({ q[0], q[1], q[2] }, heading); q = { v[0], v[1], v[2], q[3] }; }
        for (V3 & p : a.root) p = turned(p, heading);
        a.rotation = std::move(all);
        r.push_back(std::move(a));
    }
    return r;
}
