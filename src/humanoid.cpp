#include "humanoid.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>

using V3 = Humanoid::V3;
using Axes = Humanoid::Axes; // as a rotation: its columns

namespace {
const V3 AHEAD { 1, 0, 0 }, LEFT { 0, 1, 0 }, UP { 0, 0, 1 }, DOWN { 0, 0, -1 };
constexpr float DEGREE = (float) M_PI / 180, MOST_WEBS = 0.01f; // of the surface

V3 operator+(const V3 & a, const V3 & b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
V3 operator-(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
V3 operator*(const V3 & a, float s) { return { a[0] * s, a[1] * s, a[2] * s }; }
float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
float length(const V3 & a) { return std::sqrt(dot(a, a)); }
V3 unit(const V3 & a) { return a * (1 / std::max(length(a), 1e-9f)); }
V3 mix(const V3 & a, const V3 & b, float t) { return a + (b - a) * t; }

V3 operator*(const Axes & m, const V3 & v) { return m[0] * v[0] + m[1] * v[1] + m[2] * v[2]; }
Axes operator*(const Axes & a, const Axes & b) { return { a * b[0], a * b[1], a * b[2] }; }
Axes about(const V3 & axis, float angle) {
    const float c = std::cos(angle), s = std::sin(angle);
    Axes r;
    for (int i = 0; i < 3; i++) { V3 e {}; e[i] = 1; r[i] = e * c + cross(axis, e) * s + axis * (axis[i] * (1 - c)); }
    return r;
}
Axes shortest(const V3 & from, const V3 & to) { // turn between two directions
    const V3 a = unit(from), b = unit(to), n = cross(a, b);
    const float s = length(n), c = dot(a, b);
    if (s < 1e-6f) return c > 0 ? about(UP, 0) : about(unit(cross(a, std::fabs(a[2]) < 0.9f ? UP : AHEAD)), (float) M_PI);
    return about(n * (1 / s), std::atan2(s, c));
}
// The same direction, but no further than these angles from the up axis, to the front or back and to a side
V3 upright(const V3 & d, float sagittal, float lateral) {
    const float z = d[2] < 0 ? -1.0f : 1.0f, x = std::atan2(d[0], std::fabs(d[2])), y = std::atan2(d[1], std::fabs(d[2]));
    return unit({ std::tan(std::clamp(x, -sagittal, sagittal)), std::tan(std::clamp(y, -lateral, lateral)), z });
}

struct Arm { int upper, fore, hand; std::vector<int> shoulders; std::vector<std::vector<int>> fingers; };
struct Leg { int thigh, shin, foot, toe = -1; };

struct Reader {
    const Skeleton & s;
    const std::vector<std::string> & labels;
    std::vector<std::vector<int>> kids;
    Reader(const Skeleton & skeleton, const std::vector<std::string> & l) : s(skeleton), labels(l), kids(skeleton.joints.size()) {
        for (size_t j = 1; j < kids.size(); j++) if (s.parents[j] != (int) j) kids[s.parents[j]].push_back((int) j);
    }
    int up(int j) const { return s.parents[j] == j ? -1 : s.parents[j]; }
    int first(const std::string & label) const { const auto i = std::find(labels.begin(), labels.end(), label); return i == labels.end() ? -1 : (int) (i - labels.begin()); }
    std::vector<int> longest(int j) const {
        std::vector<int> best;
        for (int k : kids[j]) { std::vector<int> r = longest(k); if (r.size() > best.size()) best = std::move(r); }
        best.insert(best.begin(), j);
        return best;
    }
    std::vector<int> way_up(int j) const { std::vector<int> r; for (; j >= 0; j = up(j)) r.push_back(j); return r; }

    std::optional<Leg> leg(const std::string & side) const {
        Leg l { first(side + "Thigh"), first(side + "Shin"), first(side + "Foot") };
        if (l.thigh < 0 || l.shin < 0 || l.foot < 0 || up(l.shin) != l.thigh || up(l.foot) != l.shin) return {};
        const std::vector<int> rest = longest(l.foot);
        if (rest.size() > 1) l.toe = rest[1];
        return l;
    }
    std::optional<Arm> arm(const std::string & side) const {
        const int hand = first(side + "Hand");
        if (hand < 0 || up(hand) < 0 || up(up(hand)) < 0) return {};
        Arm a { up(up(hand)), up(hand), hand, {}, {} };
        if (labels[a.fore] != side + "Forearm" || labels[a.upper] != side + "Upper Arm") return {};
        for (int j = up(a.upper); j >= 0 && labels[j] == side + "Shoulder"; j = up(j)) a.shoulders.insert(a.shoulders.begin(), j);
        for (int f : kids[hand]) a.fingers.push_back(longest(f));
        return a;
    }
};
} // namespace

float likeness(const Skeleton & s, const std::vector<std::string> & labels, const std::vector<V3> & surface) {
    const Reader read(s, labels);
    const std::optional<Arm> a = read.arm("Left "), b = read.arm("Right ");
    const std::optional<Leg> l = read.leg("Left "), r = read.leg("Right ");
    if (!a || !b || !l || !r || read.first("Head") < 0) return 0;
    auto far = [&](int i, int j) { return length(s.joints[i] - s.joints[j]); };
    auto differ = [](float x, float y) { return std::fabs(x - y) / std::max(x + y, 1e-9f); };
    // An arm that starts at the spine lacks its first joint
    auto stub = [&](const Arm & x) { const int c = read.up(x.shoulders.empty() ? x.upper : x.shoulders[0]); return std::max(0.0f, 0.15f - far(c, x.upper) / std::max(far(x.upper, x.fore) + far(x.fore, x.hand), 1e-9f)) * 4; };
    float astray = 0;
    if (!surface.empty()) {
        float low = 1e30f, high = -1e30f;
        for (const V3 & p : surface) { low = std::min(low, p[2]); high = std::max(high, p[2]); }
        for (int j : { a->fore, a->hand, b->fore, b->hand }) {
            float d = 1e30f;
            for (const V3 & p : surface) { const V3 v = p - s.joints[j]; d = std::min(d, dot(v, v)); }
            astray += std::max(0.0f, std::sqrt(d) / (high - low) - 0.05f) * 10;
        }
        // If much of the arm lies beyond the joint called the hand, that is an elbow
        for (const auto & x : { *a, *b }) {
            float beyond = 0;
            for (const V3 & p : surface) {
                int nearest = 0;
                float d = 1e30f;
                for (size_t j = 0; j < s.joints.size(); j++) { const V3 v = p - s.joints[j]; if (dot(v, v) < d) { d = dot(v, v); nearest = (int) j; } }
                const std::vector<int> up = read.way_up(nearest);
                if (const V3 v = p - s.joints[x.hand]; std::find(up.begin(), up.end(), x.hand) != up.end() && dot(v, unit(s.joints[x.hand] - s.joints[x.fore])) > 0.8f * length(v)) beyond = std::max(beyond, length(p - s.joints[x.hand]));
            }
            astray += std::max(0.0f, 2 * beyond / std::max(far(x.upper, x.fore) + far(x.fore, x.hand), 1e-9f) - 1.1f);
        }
    }
    for (const auto & x : { *a, *b }) astray += std::max(0.0f, differ(far(x.upper, x.fore), far(x.fore, x.hand)) - 0.2f) * 2; // nobody's forearm is twice the upper arm
    V3 top = s.joints[a->upper] - s.joints[b->upper], low = s.joints[l->thigh] - s.joints[r->thigh];
    top[2] = low[2] = 0;
    astray += 1 - std::fabs(dot(unit(top), unit(low))); // hips and shoulders should be parallel
    const float off = astray + (a->shoulders.empty() != b->shoulders.empty() ? 0.3f : a->shoulders.empty() ? 0.1f : 0) + ((l->toe < 0) != (r->toe < 0) ? 0.05f : 0) + (a->fingers.size() != b->fingers.size() ? 0.05f : 0) + stub(*a) + stub(*b)
                    + differ(far(a->upper, a->fore), far(b->upper, b->fore)) + differ(far(a->fore, a->hand), far(b->fore, b->hand))
                    + differ(far(l->thigh, l->shin), far(r->thigh, r->shin)) + differ(far(l->shin, l->foot), far(r->shin, r->foot));
    return 1 / (1 + off);
}

bool give_legs(Skeleton & s, std::vector<std::string> & labels, std::vector<std::string> & names, const std::vector<const std::vector<V3> *> & surfaces, std::vector<Skin> & skins) {
    const int n = (int) s.joints.size();
    std::vector<std::vector<int>> next(n);
    for (int j = 0; j < n; j++) if (s.parents[j] != j) { next[j].push_back(s.parents[j]); next[s.parents[j]].push_back(j); }
    // From the joint where the arms part, whatever the network took for the root
    struct Branch { std::vector<int> path; int size; float low; };
    std::function<Branch(int, int)> follow = [&](int j, int from) {
        Branch r { {}, 1, s.joints[j][2] };
        for (int k : next[j]) if (k != from) { Branch b = follow(k, j); r.size += b.size; r.low = std::min(r.low, b.low); if (b.path.size() > r.path.size()) r.path = std::move(b.path); }
        r.path.insert(r.path.begin(), j);
        return r;
    };
    float floor = 1e30f, top = -1e30f;
    for (const V3 & p : *surfaces[0]) { floor = std::min(floor, p[2]); top = std::max(top, p[2]); }
    const float height = top - floor;
    int chest = -1, arm[2] {}, neck = -1, trunk = -1;
    float least = 0.5f;
    std::vector<Branch> of;
    for (int c = 0; c < n; c++) {
        if (next[c].size() < 4 || s.joints[c][2] < floor + 0.45f * height) continue;
        std::vector<Branch> b;
        for (int k : next[c]) b.push_back(follow(k, c));
        const int m = (int) b.size();
        for (int x = 0; x < m; x++) for (int y = x + 1; y < m; y++) {
            if (b[x].path.size() < 3 || b[y].path.size() < 3) continue;
            int u = -1, v = -1;
            auto end = [&](int k) { return s.joints[b[k].path.back()][2]; };
            for (int k = 0; k < m; k++) if (k != x && k != y) { if (u < 0 || end(k) > end(u)) u = k; if (v < 0 || end(k) < end(v)) v = k; } // the neck, the trunk
            if (u == v) continue;
            float cost = 1e30f;
            for (int i = 0; i < 2; i++) {
                const V3 p = s.joints[b[x].path[i]] - s.joints[c], q = s.joints[b[y].path[i]] - s.joints[c];
                cost = std::min(cost, (std::hypot(p[0] + q[0], p[1] + q[1]) + std::fabs(p[2] - q[2])) / std::max(std::hypot(p[0] - q[0], p[1] - q[1]), 1e-6f));
            }
            // Arms do not reach the ground, and they are longer than a penguin's wings
            auto is_arm = [&](const Branch & r) {
                float reach = 0;
                for (size_t i = 1; i < r.path.size(); i++) reach += length(s.joints[r.path[i]] - s.joints[r.path[i - 1]]);
                return r.low > floor + 0.25f * height && reach > 0.15f * height;
            };
            if (!is_arm(b[x]) || !is_arm(b[y])) continue;
            if (cost > least || s.joints[b[u].path.back()][2] < s.joints[c][2] || b[v].low > s.joints[c][2] - 0.1f * height) continue;
            least = cost; chest = c; arm[0] = x; arm[1] = y; neck = u; trunk = v; of = b;
        }
    }
    if (chest < 0) return false;
    const V3 c = s.joints[chest];
    V3 out = s.joints[of[arm[0]].path[0]] - s.joints[of[arm[1]].path[0]];
    out[2] = 0; out = unit(out);
    if (out[1] < 0) { std::swap(arm[0], arm[1]); out = out * -1; } // the picture shows the front
    // The hips are where a body of this size has them, on the way down
    const float shoulders = s.joints[of[arm[0]].path[of[arm[0]].path.size() >= 4 ? 1 : 0]][2], hip = floor + 0.62f * (shoulders - floor);
    V3 hips { c[0], c[1], hip };
    for (size_t i = 0; i < of[trunk].path.size(); i++) {
        const V3 b = s.joints[of[trunk].path[i]], a = i ? s.joints[of[trunk].path[i - 1]] : c;
        if (b[2] < hip && a[2] >= hip) { hips = mix(a, b, (a[2] - hip) / std::max(a[2] - b[2], 1e-6f)); break; }
    }
    Skeleton r;
    std::vector<std::string> l, words;
    std::vector<int> to(n, -1);
    auto add = [&](const std::string & label, int parent, const V3 & at, int old) {
        const int j = (int) l.size();
        l.push_back(label); r.joints.push_back(at); r.parents.push_back(parent < 0 ? j : parent);
        if (old >= 0) to[old] = j;
        return j;
    };
    const int root = add("Hips", -1, hips, -1);
    std::vector<int> spine;
    for (int j : of[trunk].path) if (s.joints[j][2] > hip + 0.04f * height) spine.insert(spine.begin(), j);
    int last = root;
    for (int j : spine) last = add("Spine", last, s.joints[j], j);
    const int up = add("Spine", last, c, chest);
    std::function<void(int, int, int, const std::function<std::string(int)> &, int)> copy = [&](int j, int from, int parent, const std::function<std::string(int)> & label, int depth) {
        const int k = add(label(j), parent, s.joints[j], j);
        for (int q : next[j]) if (q != from) copy(q, j, k, label, depth + 1);
    };
    copy(of[neck].path[0], chest, up, [&](int j) { return j == of[neck].path[0] && of[neck].path.size() > 1 ? "Neck" : "Head"; }, 0);
    for (int side = 0; side < 2; side++) {
        const std::string S = side ? "Right " : "Left ";
        const std::vector<int> & path = of[arm[side]].path;
        size_t hand = path.size() >= 4 ? 3 : 2;
        for (size_t i = 2; i < path.size(); i++) if (next[path[i]].size() >= 3) { hand = i; break; }
        copy(path[0], chest, up, [&](int j) {
            const size_t i = std::find(path.begin(), path.end(), j) - path.begin();
            static const char * parts[] = { "Hand", "Forearm", "Upper Arm", "Shoulder" };
            return S + (i <= hand ? parts[std::min<size_t>(hand - i, 3)] : "Finger");
        }, 0);
    }
    const float half = 0.3f * length(s.joints[of[arm[0]].path[1]] - s.joints[of[arm[1]].path[1]]) / 2 + 0.02f * height, ankle = floor + 0.05f * height, knee = (hip + ankle) / 2;
    const V3 ahead = cross(out, UP);
    int thigh[2], shin[2], foot[2];
    for (int side = 0; side < 2; side++) {
        const std::string S = side ? "Right " : "Left ";
        const V3 x = V3 { hips[0], hips[1], 0 } + out * (side ? -half : half);
        thigh[side] = add(S + "Thigh", root, { x[0], x[1], hip - 0.02f * height }, -1);
        shin[side] = add(S + "Shin", thigh[side], V3 { x[0], x[1], knee } + ahead * (0.005f * height), -1);
        foot[side] = add(S + "Foot", shin[side], { x[0], x[1], ankle }, -1);
        add(S + "Toe", foot[side], V3 { x[0], x[1], floor + 0.02f * height } + ahead * (0.07f * height), -1);
    }
    // What hung on the trunk below the hips, and on anything there, now hangs on the legs
    auto smooth = [](float t) { t = std::clamp(t, 0.0f, 1.0f); return t * t * (3 - 2 * t); };
    for (size_t m = 0; m < skins.size(); m++) for (size_t i = 0; i < skins[m].joints.size(); i++) {
        const V3 & p = (*surfaces[m])[i];
        std::map<int, float> w;
        for (int k = 0; k < 4; k++) if (const float x = skins[m].weights[i][k]; x > 0) {
            const int j = to[skins[m].joints[i][k]];
            if (j >= 0 && l[j] != "Spine") { w[j] += x; continue; }
            const float below = smooth((hip + 0.05f * height - p[2]) / (0.12f * height)), left = smooth(dot(p - hips, out) / (2.4f * half) + 0.5f), under = smooth((knee - p[2]) / (0.12f * height) + 0.5f);
            // above the hips the old bone, or the nearest that is left
            int above = j;
            if (j < 0) { above = root; for (int q = 0; q <= up; q++) if (std::fabs(r.joints[q][2] - p[2]) < std::fabs(r.joints[above][2] - p[2])) above = q; }
            if (below < 1) w[above] += x * (1 - below);
            for (int side = 0; side < 2; side++) {
                const float share = x * below * (side ? 1 - left : left);
                if (share * (1 - under) > 0) w[thigh[side]] += share * (1 - under);
                if (share * under > 0) w[shin[side]] += share * under;
            }
        }
        std::vector<std::pair<float, int>> order;
        for (const auto & [j, x] : w) order.push_back({ -x, j });
        std::sort(order.begin(), order.end());
        float sum = 0;
        for (size_t k = 0; k < order.size() && k < 4; k++) sum -= order[k].first;
        skins[m].joints[i] = {}; skins[m].weights[i] = {};
        for (size_t k = 0; k < order.size() && k < 4; k++) { skins[m].joints[i][k] = (uint16_t) order[k].second; skins[m].weights[i][k] = -order[k].first / sum; }
    }
    s = std::move(r); labels = l; names.clear();
    std::map<std::string, int> seen;
    for (const std::string & x : l) names.push_back(x + " " + std::to_string(++seen[x]));
    return true;
}

V3 Humanoid::moved(const std::array<uint16_t, 4> & joints, const std::array<float, 4> & weights, const V3 & p, bool direction) const {
    V3 r {};
    for (int k = 0; k < 4; k++) if (weights[k] > 0) {
        const int j = joints[k];
        r = r + (direction ? turn[j] * p : turn[j] * (p - from[j]) + to[j]) * weights[k];
    }
    return direction ? unit(r) : r;
}
Skin Humanoid::moved(const Skin & skin) const {
    Skin r;
    for (size_t i = 0; i < skin.joints.size(); i++) {
        std::array<uint16_t, 4> j {};
        std::array<float, 4> w {};
        int n = 0;
        for (int k = 0; k < 4; k++) if (skin.weights[i][k] > 0) { // two joints may have become one
            const uint16_t t = (uint16_t) joint[skin.joints[i][k]];
            int at = (int) (std::find(j.begin(), j.begin() + n, t) - j.begin());
            if (at == n) j[n++] = t;
            w[at] += skin.weights[i][k];
        }
        for (int a = 1; a < n; a++) for (int b = a; b > 0 && w[b] > w[b - 1]; b--) { std::swap(w[b], w[b - 1]); std::swap(j[b], j[b - 1]); }
        r.joints.push_back(j); r.weights.push_back(w);
    }
    return r;
}

std::optional<Humanoid> humanoid(const Skeleton & s, const std::vector<std::string> & labels, const std::vector<std::string> & names, float heading,
                                 const Mesh & model, const Skin & skin) {
    const std::vector<V3> & surface = model.vertices;
    const Reader read(s, labels);
    const std::vector<V3> & at = s.joints;
    const int n = (int) at.size(), hips = 0;
    std::array<std::optional<Arm>, 2> arms { read.arm("Left "), read.arm("Right ") };
    std::array<std::optional<Leg>, 2> legs { read.leg("Left "), read.leg("Right ") };
    if (n < 2 || !arms[0] || !arms[1] || !legs[0] || !legs[1] || read.up(legs[0]->thigh) != hips || read.up(legs[1]->thigh) != hips) return {};

    // The spine ends where the arms part
    std::vector<int> spine;
    {
        const std::vector<int> a = read.way_up(arms[0]->upper), b = read.way_up(arms[1]->upper);
        for (int j : a) if (std::find(b.begin(), b.end(), j) != b.end()) { spine = read.way_up(j); break; }
        std::reverse(spine.begin(), spine.end());
        spine.erase(spine.begin()); // the hips
    }
    if (spine.empty()) return {};
    const int chest = spine.back();
    int neck = -1, head = -1;
    for (int j = 0; j < n; j++) if (neck < 0 && labels[j] == "Neck") neck = j;
    for (int j = 0; j < n; j++) if (head < 0 && labels[j] == "Head") head = j;
    if (head < 0) return {};
    const V3 trunk = at[chest] - at[hips];
    if (dot(unit(trunk), UP) < std::cos(40 * DEGREE)) return {}; // a level back, such as a dinosaur's

    // Which way it looks: square to the line through the shoulders and through the hips, and to the side the toes and the knees are on
    V3 across = at[arms[0]->upper] - at[arms[1]->upper], below = at[legs[0]->thigh] - at[legs[1]->thigh];
    across[2] = below[2] = 0;
    if (length(across) < 0.02f * length(trunk)) return {};
    if (dot(unit(across), unit(below)) > 0.7f) across = across + below; // under a dress the legs may be anywhere
    V3 ahead = cross(unit(across), UP);
    float says = 0.6f * dot(ahead, { std::cos(heading), std::sin(heading), 0 }); // pictures rarely show a back
    for (const auto & l : legs) {
        const float size = length(at[l->shin] - at[l->thigh]) + length(at[l->foot] - at[l->shin]);
        float front = 0, behind = 0; // how far the foot reaches from the ankle
        for (size_t i = 0; i < surface.size(); i++) if (const int j = skin.joints[i][0]; j == l->foot || j == l->toe) { const float x = dot(surface[i] - at[l->foot], ahead); front = std::max(front, x); behind = std::max(behind, -x); }
        says += std::clamp((front - behind) / (0.15f * size), -1.0f, 1.0f);
        if (l->toe >= 0) says += std::clamp(dot(at[l->toe] - at[l->foot], ahead) / (0.15f * size), -0.5f, 0.5f);
        says += std::clamp(dot(at[l->shin] - mix(at[l->thigh], at[l->foot], 0.5f), ahead) / (0.15f * size), -0.15f, 0.15f);
    }
    if (says < 0) { std::swap(arms[0], arms[1]); std::swap(legs[0], legs[1]); ahead = ahead * -1; }
    if (dot(at[legs[0]->thigh] - at[legs[1]->thigh], cross(UP, ahead)) < 0) std::swap(legs[0], legs[1]);
    for (auto & l : legs) if (l->toe >= 0 && dot(at[l->toe] - at[l->foot], ahead) < 0) l->toe = -1; // some stray joint
    const float yaw = std::atan2(ahead[1], ahead[0]);
    const Axes square = about(UP, -yaw);

    // How far each part has to turn. What has no turn of its own goes along with what it hangs on
    std::vector<Axes> turn(n, square);
    std::vector<char> own(n);
    auto set = [&](int j, const Axes & t) { turn[j] = t; own[j] = 1; };
    const V3 back = square * (at[neck >= 0 ? neck : head] - at[hips]);
    const Axes torso = shortest(back, upright(back, 12 * DEGREE, 0)) * square;
    set(hips, torso);
    // Which side of a hand the thumb is on, from its shape
    std::vector<Hand> hands = find_hands(s, labels, yaw, surface);
    for (int side = 0; side < 2; side++) {
        const V3 out = LEFT * (side ? -1.0f : 1.0f);
        Arm & a = *arms[side];
        const Axes upper = shortest(torso * (at[a.fore] - at[a.upper]), out) * torso;
        Axes fore = shortest(upper * (at[a.hand] - at[a.fore]), out) * upper, hand = fore;
        V3 thumb {}, along = unit(at[a.hand] - at[a.fore]);
        bool flat = false;
        for (const Hand & h : hands) if (h.hand == a.hand) { thumb = h.thumb; flat = h.flat; }
        if (a.fingers.size() >= 2) {
            V3 tips {};
            for (const auto & f : a.fingers) tips = tips + (at[f.back()] - at[a.hand]) * (1.0f / a.fingers.size());
            if (dot(unit(tips), along) > 0.3f) along = unit(tips);
        }
        if (a.fingers.size() >= 3 && length(thumb) > 0.5f) {
            // The thumb starts closer to the wrist than the finger at the other end
            auto start = [&](const std::vector<int> & f) { return at[f[0]] - at[a.hand]; };
            const auto [lo, hi] = std::minmax_element(a.fingers.begin(), a.fingers.end(), [&](const auto & x, const auto & y) { return dot(start(x), thumb) < dot(start(y), thumb); });
            const float d = dot(start(*hi) - start(*lo), along), size = std::max(length(start(*hi)), length(start(*lo)));
            if (d > 0.25f * size) { thumb = thumb * -1; flat = true; }
            else if (d < -0.25f * size) flat = true;
        }
        hand = shortest(hand * along, out) * hand;
        if (flat) {
            const V3 t = hand * thumb;
            const float roll = std::atan2(dot(cross(t, AHEAD), out), dot(t, AHEAD));
            hand = about(out, roll) * hand;
            fore = about(out, roll / 2) * fore; // half of it is the forearm's, as in a real one
        }
        set(a.upper, upper); set(a.fore, fore); set(a.hand, hand);

        const Leg & l = *legs[side];
        auto hang = [&](const Axes & t, int from, int to) { const V3 d = t * (at[to] - at[from]); return shortest(d, d[2] < 0 ? upright(d, 4 * DEGREE, 7 * DEGREE) : DOWN) * t; };
        const Axes thigh = hang(torso, l.thigh, l.shin), shin = hang(thigh, l.shin, l.foot);
        set(l.thigh, thigh); set(l.shin, shin);
        const bool stood = dot(unit(at[l.foot] - at[l.shin]), DOWN) > std::cos(25 * DEGREE);
        Axes foot = stood ? square : shin;
        if (l.toe >= 0) {
            V3 d = foot * (at[l.toe] - at[l.foot]);
            const float out_by = std::atan2(d[1], d[0]), keep = std::clamp(out_by, -8 * DEGREE, 8 * DEGREE);
            if (std::fabs(out_by) < 100 * DEGREE) { foot = about(UP, keep - out_by) * foot; d = foot * (at[l.toe] - at[l.foot]); }
            const float drop = -std::atan2(d[2], std::hypot(d[0], d[1])), level = stood ? drop : 25 * DEGREE;
            foot = about(LEFT, level - drop) * foot;
        }
        set(l.foot, foot);
    }
    Humanoid r;
    r.from = at;
    std::vector<V3> posed;
    auto stand = [&] {
        r.to.resize(n); posed.clear();
        for (int j = 0; j < n; j++) {
            const int p = read.up(j);
            if (p >= 0 && !own[j]) turn[j] = turn[p];
            r.to[j] = p < 0 ? square * at[j] : r.to[p] + turn[p] * (at[j] - at[p]);
        }
        r.turn = turn;
        for (size_t i = 0; i < surface.size(); i++) posed.push_back(r.moved(skin.joints[i], skin.weights[i], surface[i]));
    };
    stand();
    // Arms that have grown together with the body cannot be lifted off it: skin would hang between them. They stay as they are, and
    // only their axes say how a T-pose would be.
    const std::vector<Axes> ideal = turn;
    const std::vector<V3> lifted = r.to;
    {
        float webs = 0, all = 0, low = 1e30f, high = -1e30f;
        for (const V3 & p : posed) { low = std::min(low, p[2]); high = std::max(high, p[2]); }
        for (const auto & f : model.faces) {
            float ratio = 0, longest = 0;
            for (int k = 0; k < 3; k++) {
                const int a = f[k], b = f[(k + 1) % 3];
                const float now = length(posed[a] - posed[b]);
                longest = std::max(longest, now); ratio = std::max(ratio, now / std::max(length(surface[a] - surface[b]), 1e-6f));
            }
            const float area = length(cross(posed[f[1]] - posed[f[0]], posed[f[2]] - posed[f[0]]));
            all += area;
            if (ratio > 3 && longest > 0.03f * (high - low)) webs += area;
        }
        r.webs = webs / std::max(all, 1e-9f);
        if (r.webs > MOST_WEBS) {
            for (const auto & a : arms) { std::vector<char> below(n); below[a->upper] = 1; for (int j = 0; j < n; j++) { if (read.up(j) >= 0 && below[read.up(j)]) below[j] = 1; if (below[j]) set(j, torso); } }
            r.arms_kept = true;
            stand();
        }
    }
    { // Penguins are deep and have short legs, dinosaurs have tiny arms
        V3 lo { 1e30f, 1e30f, 1e30f }, hi { -1e30f, -1e30f, -1e30f };
        for (const V3 & q : surface) { const V3 p = square * q; for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); } }
        const float height = hi[2] - lo[2];
        auto two = [&](int a, int b, int c) { return length(at[b] - at[a]) + length(at[c] - at[b]); };
        const float arm = std::min(two(arms[0]->upper, arms[0]->fore, arms[0]->hand), two(arms[1]->upper, arms[1]->fore, arms[1]->hand)),
                    leg = std::min(two(legs[0]->thigh, legs[0]->shin, legs[0]->foot), two(legs[1]->thigh, legs[1]->shin, legs[1]->foot));
        if (arm < 0.14f * height || (hi[0] - lo[0] > 0.42f * height && leg < 0.38f * height)) return {};
    }
    // Feet on the ground, in the middle
    V3 shift { -r.to[hips][0], -r.to[hips][1], 1e30f };
    for (const V3 & p : posed) shift[2] = std::min(shift[2], p[2]);
    shift[2] = posed.empty() ? 0 : -shift[2];
    for (V3 & p : r.to) p = p + shift;
    for (V3 & p : posed) p = p + shift;

    // The new skeleton
    r.joint.assign(n, -1);
    auto back_from = [](const Axes & t) { Axes r; for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) r[i][k] = t[k][i]; return r; };
    auto add = [&](const std::string & name, const std::string & label, int parent, const V3 & where, Axes axes, int old) {
        const int j = (int) r.names.size();
        if (old >= 0 && r.arms_kept) axes = turn[old] * (back_from(ideal[old]) * axes);
        r.names.push_back(name); r.labels.push_back(label); r.axes.push_back(axes);
        r.skeleton.joints.push_back(where); r.skeleton.parents.push_back(parent < 0 ? j : parent);
        if (old >= 0) r.joint[old] = j; else r.added.push_back(name);
        return j;
    };
    const std::string M = "mixamorig:";
    const std::vector<V3> & now = r.to;
    const Axes body { LEFT, UP, AHEAD };
    const int top = add(M + "Hips", "Hips", -1, now[hips], body, hips);
    int middle = -1;
    if (spine.size() >= 3) for (size_t i = 1; i + 1 < spine.size(); i++) {
        auto off = [&](int j) { return std::fabs(now[j][2] - (now[spine[0]][2] + now[chest][2]) / 2); };
        if (middle < 0 || off(spine[i]) < off(middle)) middle = spine[i];
    }
    const int one = spine.size() == 1 ? add(M + "Spine", "Spine", top, mix(now[hips], now[chest], 1 / 3.f), body, -1) : add(M + "Spine", "Spine", top, now[spine[0]], body, spine[0]);
    const int two = middle < 0 ? add(M + "Spine1", "Spine", one, spine.size() == 1 ? mix(now[hips], now[chest], 2 / 3.f) : mix(now[spine[0]], now[chest], 0.5f), body, -1) : add(M + "Spine1", "Spine", one, now[middle], body, middle);
    const int three = add(M + "Spine2", "Spine", two, now[chest], body, chest);
    for (size_t i = 0, last = one; i < spine.size(); i++) if (r.joint[spine[i]] < 0) r.joint[spine[i]] = (int) last; else last = r.joint[spine[i]]; // the whole torso turned as one, so nothing is lost
    const int throat = neck < 0 ? add(M + "Neck", "Neck", three, mix(now[chest], now[head], 0.6f), body, -1) : add(M + "Neck", "Neck", three, now[neck], body, neck);
    for (int j : read.way_up(head)) if (j != head && j != chest && r.joint[j] < 0) r.joint[j] = throat;
    add(M + "Head", "Head", throat, now[head], body, head);

    for (int side = 0; side < 2; side++) {
        const std::string S = side ? "Right" : "Left", L = S + " ";
        const V3 out = LEFT * (side ? -1.0f : 1.0f);
        const Axes arm { UP, out, cross(UP, out) };
        auto along = [&](const Axes & a, const V3 & d) { return length(d) > 1e-6f ? shortest(a[1], d) * a : a; };
        const Arm & a = *arms[side];
        const int shoulder = a.shoulders.empty() ? add(M + S + "Shoulder", L + "Shoulder", three, { now[a.upper][0], mix(now[chest], now[a.upper], 0.35f)[1], now[a.upper][2] }, arm, -1)
                                                 : add(M + S + "Shoulder", L + "Shoulder", three, now[a.shoulders[0]], arm, a.shoulders[0]);
        for (int j : a.shoulders) if (r.joint[j] < 0) r.joint[j] = shoulder;
        const int upper = add(M + S + "Arm", L + "Upper Arm", shoulder, now[a.upper], arm, a.upper), fore = add(M + S + "ForeArm", L + "Forearm", upper, now[a.fore], arm, a.fore),
                  hand = add(M + S + "Hand", L + "Hand", fore, now[a.hand], arm, a.hand);
        std::vector<std::vector<int>> f = a.fingers;
        auto place = [&](const std::vector<int> & x) { return x.size() > 1 ? mix(lifted[x[0]], lifted[x[1]], 0.5f) : lifted[x[0]]; };
        if (f.size() >= 2) { // the thumb is ahead of the others and closer to the wrist
            std::sort(f.begin(), f.end(), [&](const auto & x, const auto & y) { return place(x)[0] > place(y)[0]; });
            auto thumbness = [&](const auto & x) { return place(x)[0] - 0.5f * dot(place(x), out); };
            const auto t = std::max_element(f.begin(), f.end(), [&](const auto & x, const auto & y) { return thumbness(x) < thumbness(y); });
            std::rotate(f.begin(), t, t + 1);
        }
        static const char * FINGERS[] = { "Thumb", "Index", "Middle", "Ring", "Pinky" }, * WORDS[] = { "Thumb Finger", "Index Finger", "Middle Finger", "Ring Finger", "Pinky Finger" };
        for (size_t i = 0; i < f.size() && i < 5; i++) {
            const int which = f.size() == 1 ? 2 : f.size() == 2 && i ? 2 : (int) i; // a mitten moves with the middle finger
            for (size_t k = 0, p = hand; k < f[i].size() && k < 4; k++) {
                const V3 d = k + 1 < f[i].size() ? lifted[f[i][k + 1]] - lifted[f[i][k]] : lifted[f[i][k]] - lifted[k ? f[i][k - 1] : a.hand];
                p = add(M + S + "Hand" + FINGERS[which] + std::to_string(k + 1), L + (f.size() < 3 ? "Finger" : WORDS[which]), (int) p, now[f[i][k]], along(arm, d), f[i][k]);
            }
        }
        const Leg & l = *legs[side];
        const Axes leg { LEFT, DOWN, cross(LEFT, DOWN) }, sole { LEFT, AHEAD, DOWN };
        const int thigh = add(M + S + "UpLeg", L + "Thigh", top, now[l.thigh], along(leg, now[l.shin] - now[l.thigh]), l.thigh),
                  shin = add(M + S + "Leg", L + "Shin", thigh, now[l.shin], along(leg, now[l.foot] - now[l.shin]), l.shin), foot = add(M + S + "Foot", L + "Foot", shin, now[l.foot], sole, l.foot);
        if (l.toe >= 0) add(M + S + "ToeBase", L + "Toe", foot, now[l.toe], sole, l.toe);
        else {
            float front = now[l.foot][0], low = now[l.foot][2];
            for (size_t i = 0; i < posed.size(); i++) if (skin.joints[i][0] == l.foot) { front = std::max(front, posed[i][0]); low = std::min(low, posed[i][2]); }
            add(M + S + "ToeBase", L + "Toe", foot, { mix(now[l.foot], { front, 0, 0 }, 0.6f)[0], now[l.foot][1], mix(now[l.foot], { 0, 0, low }, 0.8f)[2] }, sole, -1);
        }
    }
    // Everything else keeps its name: hair, a tail, a second toe
    for (int j = 0; j < n; j++) if (r.joint[j] < 0) add(names[j], labels[j], r.joint[read.up(j)], now[j], {}, j);
    return r;
}
