#include "parts.hpp"
#include "motion.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

using V3 = std::array<float, 3>;

namespace {
V3 operator+(const V3 & a, const V3 & b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
V3 operator-(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
V3 operator*(const V3 & a, float s) { return { a[0] * s, a[1] * s, a[2] * s }; }
float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
float length(const V3 & a) { return std::sqrt(dot(a, a)); }
V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
V3 unit(const V3 & a) { return a * (1 / std::max(length(a), 1e-9f)); }
float share(float v) { return std::clamp(v, 0.0f, 1.0f); }

// Here x is the creature's left, y up and z ahead. heading turns the decoder's coordinates into that.
V3 into(const V3 & p, float heading) {
    const float c = std::cos(heading), s = std::sin(heading);
    return { -s * p[0] + c * p[1], p[2], c * p[0] + s * p[1] };
}
V3 out_of(const V3 & p, float heading) {
    const float c = std::cos(heading), s = std::sin(heading);
    return { -s * p[0] + c * p[2], c * p[0] + s * p[2], p[1] };
}

enum class Kind { Leg, Arm, Wing, Fin, Tail, Head, Tentacle, Body, Side, None };
struct Wish { Kind kind; int part, count, side, end; }; // side: 1 left, -1 right; end: 1 front, -1 back; 0 = not said

std::vector<std::string> words_of(const std::string & s) {
    std::vector<std::string> r(1);
    for (char c : s) if (std::isalpha((unsigned char) c)) r.back() += (char) std::tolower((unsigned char) c); else if (!r.back().empty()) r.emplace_back();
    if (r.back().empty()) r.pop_back();
    return r;
}
Wish understand(const Part & p, int index) {
    static const std::map<std::string, Kind> known {
        { "leg", Kind::Leg }, { "foot", Kind::Leg }, { "feet", Kind::Leg }, { "hoof", Kind::Leg }, { "hooves", Kind::Leg }, { "paw", Kind::Leg }, { "foreleg", Kind::Leg }, { "thigh", Kind::Leg },
        { "arm", Kind::Arm }, { "hand", Kind::Arm }, { "claw", Kind::Arm }, { "pincer", Kind::Arm }, { "fist", Kind::Arm }, { "forearm", Kind::Arm },
        { "wing", Kind::Wing }, { "fin", Kind::Fin }, { "flipper", Kind::Fin }, { "tail", Kind::Tail }, { "fluke", Kind::Tail }, { "head", Kind::Head }, { "neck", Kind::Head },
        { "tentacle", Kind::Tentacle }, { "tendril", Kind::Tentacle }, { "body", Kind::Body }, { "spine", Kind::Body }, { "torso", Kind::Body }, { "segment", Kind::Body }, { "coil", Kind::Body } };
    Wish w { Kind::None, index, p.count, 0, 0 };
    for (std::string s : words_of(p.name)) {
        if (s == "left") w.side = 1; else if (s == "right") w.side = -1;
        else if (s == "front" || s == "fore") w.end = 1; else if (s == "back" || s == "hind" || s == "rear") w.end = -1;
        if (s == "foreleg" || s == "forelegs") w.end = 1;
        auto i = known.find(s);
        if (i == known.end() && s.size() > 2 && s.back() == 's') i = known.find(s.substr(0, s.size() - 1));
        if (i != known.end() && w.kind != Kind::Tail) w.kind = i->second; // a tail fin is a tail
    }
    if (p.motion == "spin" || p.count < 1) w.kind = Kind::None; // what turns round is one piece with the rest here
    else if (w.kind == Kind::Arm && p.count > 2) w.kind = Kind::Tentacle;
    else if (w.kind == Kind::None && p.count == 2) w.kind = p.motion == "flap" ? Kind::Wing : p.motion == "swing" ? Kind::Side : Kind::None;
    return w;
}

struct Limb {
    int attach;            // the joint it hangs from
    std::vector<int> path; // from there to its end
    std::vector<int> all;  // with toes and the like
    bool backwards = false; // it holds the root, so its bones cannot be turned without the rest
    float reach = 0;
};

struct Body {
    std::vector<V3> at; // decoder's coordinates
    std::vector<int> parent;
    std::vector<std::vector<int>> kids;
    std::vector<float> reach;
    float size = 0;
    std::vector<Limb> limbs;
    std::vector<char> trunk;

    explicit Body(const Skeleton & s, const std::vector<V3> & surface) : at(s.joints), parent(s.parents), kids(at.size()), reach(at.size()), trunk(at.size(), 1) {
        V3 lo { 1e30f, 1e30f, 1e30f }, hi { -1e30f, -1e30f, -1e30f };
        for (const std::vector<V3> * list : { (const std::vector<V3> *) &at, &surface }) for (const V3 & p : *list) for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); }
        for (int a = 0; a < 3; a++) size = std::max(size, hi[a] - lo[a]);
        floor = lo[2];
        const int n = (int) at.size();
        parent[0] = -1;
        for (int i = 1; i < n; i++) kids[parent[i]].push_back(i);
        for (int i = n; i-- > 1;) reach[parent[i]] = std::max(reach[parent[i]], reach[i] + edge(i));
        find();
    }
    float floor = 0;
    float edge(int j) const { return parent[j] < 0 ? 0 : length(at[j] - at[parent[j]]); }
    std::vector<int> below(int j) const { std::vector<int> r { j }; for (size_t i = 0; i < r.size(); i++) r.insert(r.end(), kids[r[i]].begin(), kids[r[i]].end()); return r; }
    std::vector<int> longest(int j) const {
        std::vector<int> r { j };
        while (!kids[r.back()].empty()) r.push_back(*std::max_element(kids[r.back()].begin(), kids[r.back()].end(), [&](int a, int b) { return reach[a] + edge(a) < reach[b] + edge(b); }));
        return r;
    }
    bool matters(int j) const { // a branch that is more than a toe
        if (reach[j] + edge(j) < 0.09f * size) return false;
        if (at[parent[j]][2] > floor + 0.12f * size) return true;
        for (int k : below(j)) if (at[k][2] > floor + 0.12f * size) return true;
        return false;
    }
    // Whether everything from j on is one limb. run: how far it is from the last fork to j.
    bool single(int j, float run) const {
        std::vector<int> next;
        for (int k : kids[j]) if (matters(k)) next.push_back(k);
        if (next.empty()) return true;
        if (at[j][2] < floor + 0.15f * size) return true; // toes
        if (next.size() == 1) return single(next[0], run + edge(next[0]));
        for (int k : next) if (reach[k] + edge(k) > 0.6f * run || !single(k, edge(k))) return false; // else fingers
        return true;
    }
    void find() {
        std::vector<int> open { 0 };
        std::vector<int> count(at.size());
        while (!open.empty()) {
            const int j = open.back();
            open.pop_back();
            for (int k : kids[j]) if (matters(k)) count[j]++;
            for (int k : kids[j]) if (matters(k)) {
                if ((count[j] > 1 || forks(j)) && single(k, edge(k))) add({ j, longest(k), below(k), false, reach[k] + edge(k) });
                else open.push_back(k);
            }
        }
        // A root with one way on is an end as well
        std::vector<int> run;
        int j = 0;
        while (count[j] == 1 && trunk[j]) { run.push_back(j); for (int k : kids[j]) if (matters(k)) { j = k; break; } }
        if (!run.empty() && !limbs.empty() && count[j] > 1) {
            std::reverse(run.begin(), run.end());
            float far = 0;
            for (int i = j; i > 0; i = parent[i]) far += edge(i);
            if (far >= 0.09f * size) add({ j, run, run, true, far });
        }
    }
    bool forks(int j) const { // somewhere between the root and j
        for (; j >= 0; j = parent[j]) { int c = 0; for (int k : kids[j]) c += matters(k); if (c > 1) return true; }
        return false;
    }
    void add(Limb l) { for (int j : l.all) trunk[j] = 0; limbs.push_back(std::move(l)); }

    std::vector<int> way(int from, int to) const {
        std::vector<int> up, down;
        for (int j = from; j >= 0; j = parent[j]) up.push_back(j);
        for (int j = to; j >= 0; j = parent[j]) {
            const auto i = std::find(up.begin(), up.end(), j);
            if (i == up.end()) { down.push_back(j); continue; }
            up.erase(i + 1, up.end());
            break;
        }
        up.insert(up.end(), down.rbegin(), down.rend());
        return up;
    }
    std::vector<int> spine() const { // the longest way through the skeleton
        auto far = [&](int from) {
            std::vector<float> d(at.size(), -1);
            std::vector<int> open { from }, back(at.size(), -1);
            d[from] = 0;
            for (size_t i = 0; i < open.size(); i++) {
                const int j = open[i];
                auto go = [&](int k, float e) { if (d[k] < 0) { d[k] = d[j] + e; back[k] = j; open.push_back(k); } };
                for (int k : kids[j]) go(k, edge(k));
                if (parent[j] >= 0) go(parent[j], edge(j));
            }
            std::vector<int> r { (int) (std::max_element(d.begin(), d.end()) - d.begin()) };
            while (back[r.back()] >= 0) r.push_back(back[r.back()]);
            return r;
        };
        return far(far(0)[0]);
    }
    float all_length() const { float s = 0; for (size_t j = 1; j < at.size(); j++) s += edge((int) j); return s; }
    float along(const std::vector<int> & path) const { float s = 0; for (size_t i = 1; i < path.size(); i++) s += length(at[path[i]] - at[path[i - 1]]); return s; }
};

std::array<float, 2> thickness(const std::array<std::vector<V3>, 2> & near); // of two patches, each in its thinnest direction

// How thick the model is around each end of the path
std::array<float, 2> ends(const Body & b, const std::vector<int> & path, const std::vector<V3> & surface) {
    std::array<std::vector<V3>, 2> near;
    const size_t part = std::max<size_t>(1, path.size() / 5);
    for (const V3 & p : surface) {
        size_t best = 0;
        for (size_t i = 1; i < path.size(); i++) if (length(b.at[path[i]] - p) < length(b.at[path[best]] - p)) best = i;
        if (best < part) near[0].push_back(p); else if (best + part >= path.size()) near[1].push_back(p);
    }
    return thickness(near);
}
std::array<float, 2> thickness(const std::array<std::vector<V3>, 2> & near) {
    std::array<float, 2> r {};
    for (int e = 0; e < 2; e++) {
        if (near[e].size() < 8) continue;
        V3 mean {};
        for (const V3 & p : near[e]) mean = mean + p * (1.0f / near[e].size());
        float least = 1e30f;
        for (int i = 0; i < 200; i++) { // directions spread over half a sphere
            const float z = (i + 0.5f) / 200, a = i * 2.399963f, w = std::sqrt(1 - z * z);
            const V3 d { w * std::cos(a), w * std::sin(a), z };
            float s = 0;
            for (const V3 & p : near[e]) s += std::fabs(dot(p - mean, d));
            least = std::min(least, s / near[e].size());
        }
        r[e] = least;
    }
    return r;
}

// Which way a long body looks: along itself, with the thinner end behind. False if it is not long.
bool look_along(const std::vector<V3> & surface, float & heading) {
    if (surface.size() < 100) return false;
    float x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    for (const V3 & p : surface) { x += p[0] / surface.size(); y += p[1] / surface.size(); }
    for (const V3 & p : surface) { xx += (p[0] - x) * (p[0] - x); xy += (p[0] - x) * (p[1] - y); yy += (p[1] - y) * (p[1] - y); }
    const float mid = (xx + yy) / 2, off = std::hypot((xx - yy) / 2, xy);
    if (mid + off < 2.2f * (mid - off)) return false;
    heading = std::atan2(2 * xy, xx - yy) / 2;
    float lo = 1e30f, hi = -1e30f;
    for (const V3 & p : surface) { const float z = into(p, heading)[2]; lo = std::min(lo, z); hi = std::max(hi, z); }
    std::array<std::vector<V3>, 2> near;
    for (const V3 & p : surface) { const float z = (into(p, heading)[2] - lo) / (hi - lo); if (z > 0.8f) near[0].push_back(p); else if (z < 0.2f) near[1].push_back(p); }
    const auto t = thickness(near);
    if (t[0] < t[1]) heading += heading > 0 ? -(float) M_PI : (float) M_PI;
    return true;
}

struct Found { int wish, limb; float score; bool left; }; // limb of Body::limbs
struct Match { std::vector<Found> found; float score = 0, heading = 0; };

// Which limb is which, if the creature looks that way
Match match(const Body & b, const std::vector<Wish> & wishes, float heading) {
    const size_t n = b.limbs.size();
    const float E = b.size;
    std::vector<V3> base(n), tip(n), mean(n);
    std::vector<float> lowest(n), back(n, -1e30f); // how far behind the middle it gets
    V3 middle {};
    int joints = 0;
    float top = -1e30f;
    for (size_t j = 0; j < b.at.size(); j++) { const V3 p = into(b.at[j], heading); top = std::max(top, p[1]); if (b.trunk[j]) { middle = middle + p; joints++; } }
    if (!joints) { middle = into(b.at[0], heading); joints = 1; }
    middle = middle * (1.0f / joints);
    const float height = std::max(top - b.floor, 1e-6f);
    for (size_t i = 0; i < n; i++) {
        const Limb & l = b.limbs[i];
        base[i] = into(b.at[l.attach], heading);
        tip[i] = into(b.at[l.path.back()], heading);
        lowest[i] = 1e30f;
        for (int j : l.path) { const V3 p = into(b.at[j], heading); mean[i] = mean[i] + p * (1.0f / l.path.size()); lowest[i] = std::min(lowest[i], p[1]); back[i] = std::max(back[i], middle[2] - p[2]); }
    }
    int legs = 0;
    for (const Wish & w : wishes) if (w.kind == Kind::Leg) legs += w.count;
    auto leg = [&](int i) { return share(b.limbs[i].reach / (0.15f * E)) * share(1.5f - 4 * (lowest[i] - b.floor) / height) * share((base[i][1] - lowest[i]) / (0.12f * E)); };
    auto aside = [&](int i, float full) { return share(std::fabs((mean[i][0] + tip[i][0]) / 2 - middle[0]) / (full * E)); };
    auto fits = [&](Kind k, int i) -> float {
        const Limb & l = b.limbs[i];
        const V3 go = tip[i] - middle;
        switch (k) {
            case Kind::Leg: return legs > 4 ? share(l.reach / (0.3f * E)) * std::max(leg(i), 0.8f * aside(i, 0.1f)) : leg(i);
            case Kind::Wing: return aside(i, 0.12f) * (1 - 0.7f * leg(i)) * (0.5f + 0.35f * share(l.reach / (0.4f * E)) + 0.15f * share(0.5f - go[2] / (0.4f * E)));
            case Kind::Arm: case Kind::Side: return aside(i, 0.08f) * (1 - 0.7f * leg(i)) * (0.85f + 0.15f * share(0.5f + go[2] / (0.4f * E)));
            case Kind::Fin: return (1 - 0.6f * leg(i)) * (0.6f + 0.4f * aside(i, 0.1f));
            case Kind::Tentacle: return share(l.reach / (0.15f * E));
            case Kind::Tail: return share(back[i] / (0.12f * E)) * (0.7f + 0.3f * share(1 - std::fabs(go[0]) / (0.5f * E))) * (1 - 0.5f * leg(i)) * share(1.5f - (tip[i][1] - middle[1]) / (0.3f * height));
            case Kind::Head: return std::max(share((tip[i][1] - base[i][1]) / (0.08f * E)), 0.7f * share(go[2] / (0.12f * E))) * share(1.4f - std::fabs(go[0]) / (0.2f * E)) * (0.8f + 0.2f * share(go[2] / (0.15f * E))) * (1 - leg(i));
            default: return 0;
        }
    };
    auto alike = [&](Kind k, int i, int j) -> float { // mirrored
        const float x = mean[i][0] - middle[0], y = mean[j][0] - middle[0];
        if (k == Kind::Leg ? x * y >= 0 && std::fabs(x - y) < 0.05f * E : x * y >= 0) return 0;
        V3 a = mean[i], t = tip[i];
        a[0] = 2 * middle[0] - a[0]; t[0] = 2 * middle[0] - t[0];
        const float d = std::min(length(a - mean[j]), length(t - tip[j])) / (0.28f * E);
        return std::exp(-d * d);
    };
    Match r;
    r.heading = heading;
    std::vector<char> taken(n);
    for (const Kind kind : { Kind::Leg, Kind::Tail, Kind::Head, Kind::Wing, Kind::Arm, Kind::Tentacle, Kind::Fin, Kind::Side }) {
        int want = 0;
        for (const Wish & w : wishes) if (w.kind == kind) want += w.count;
        if (!want) continue;
        struct Got { int first; float second; bool left; };
        std::vector<Got> got;
        // Two chains of bones into one foot are one leg
        auto same = [&](int i, int j) { return length(tip[i] - tip[j]) < 0.08f * E; };
        auto near = [&](int i) { return std::any_of(got.begin(), got.end(), [&](const Got & g) { return same(i, g.first); }); };
        const bool in_pairs = kind == Kind::Leg || kind == Kind::Wing || kind == Kind::Arm || kind == Kind::Side || kind == Kind::Fin;
        if (in_pairs) while (want - (int) got.size() >= 2) {
            float best = 0.3f;
            int at[2] = { -1, -1 };
            for (size_t i = 0; i < n; i++) for (size_t j = i + 1; j < n; j++) if (!taken[i] && !taken[j] && !same((int) i, (int) j) && !near((int) i) && !near((int) j)) {
                const float a = b.limbs[i].reach, c = b.limbs[j].reach;
                const float s = std::min(fits(kind, i), fits(kind, j)) * alike(kind, i, j) * (0.6f + 0.4f * std::min(a, c) / std::max(a, c));
                if (s > best) { best = s; at[0] = (int) i; at[1] = (int) j; }
            }
            if (at[0] < 0) break;
            if (mean[at[0]][0] < mean[at[1]][0]) std::swap(at[0], at[1]);
            for (int i : at) { taken[i] = 1; got.push_back({ i, best, i == at[0] }); }
        }
        while ((int) got.size() < want) {
            float best = kind == Kind::Tentacle ? 0.6f : kind == Kind::Tail || kind == Kind::Head || kind == Kind::Fin ? 0.45f : kind == Kind::Leg && legs > 2 ? 0.55f : want == 1 ? 0.5f : 1e30f;
            int at = -1;
            for (size_t i = 0; i < n; i++) if (!taken[i] && fits(kind, i) > best && !near((int) i)) { best = fits(kind, i); at = (int) i; }
            if (at < 0) break;
            taken[at] = 1;
            got.push_back({ at, 0.6f * best, mean[at][0] > middle[0] });
        }
        if (kind == Kind::Leg) for (size_t i = 0; i < n; i++) if (!taken[i] && near((int) i)) taken[i] = 1;
        // Front to back, left before right, for those that are asked for by place
        std::stable_sort(got.begin(), got.end(), [&](auto & x, auto & y) { return mean[x.first][2] > mean[y.first][2]; });
        std::vector<int> left;
        for (size_t w = 0; w < wishes.size(); w++) left.push_back(wishes[w].kind == kind ? wishes[w].count : 0);
        for (size_t i = 0; i < got.size(); i++) {
            const bool front = i < got.size() / 2, is_left = got[i].left;
            int to = -1;
            for (int strict : { 1, 0 }) for (size_t w = 0; w < wishes.size() && to < 0; w++) if (left[w]) {
                if (wishes[w].side && (wishes[w].side > 0) != is_left) continue;
                if (strict && wishes[w].end && (wishes[w].end > 0) != front) continue;
                to = (int) w;
            }
            if (to < 0) continue;
            left[to]--;
            r.found.push_back({ to, got[i].first, got[i].second, is_left });
            r.score += got[i].second;
        }
    }
    return r;
}

std::string title(std::string s) { bool start = true; for (char & c : s) { if (start) c = (char) std::toupper((unsigned char) c); start = c == ' '; } return s; }
std::string singular(const Part & p) { // the last word of its name, as one of them; without what we say ourselves
    std::string r;
    for (std::string w : words_of(p.name)) {
        if (w == "left" || w == "right" || w == "front" || w == "fore" || w == "hind" || w == "back" || w == "rear") continue;
        if (w == "feet") w = "foot"; else if (w == "hooves") w = "hoof";
        else if (w.size() > 3 && w.back() == 's' && w[w.size() - 2] != 's') w.pop_back();
        r += (r.empty() ? "" : " ") + w;
    }
    return title(r.empty() ? "part" : r.substr(0, 40));
}
// Sideways for what lies flat, else to and fro
V3 wave_hinge(const V3 & along) { const V3 d = unit(along), up { 0, 1, 0 }, h = up - d * dot(up, d); return length(h) > 0.5f ? unit(h) : V3 { 0, 0, 1 }; }
} // namespace

static std::vector<std::string> unique_names(const std::vector<std::string> & labels) {
    std::map<std::string, int> total, seen;
    for (const std::string & l : labels) total[l]++;
    std::vector<std::string> r;
    for (const std::string & l : labels) r.push_back(total[l] > 1 ? l + " " + std::to_string(++seen[l]) : l);
    return r;
}

static void shape_only(const Skeleton & s, Anatomy & a, const std::set<std::string> & said) { // the first bone of each limb that label_joints knows
    auto sided = [&](int j) { return !a.labels[j].compare(0, 5, "Left ") || !a.labels[j].compare(0, 6, "Right "); };
    auto has = [&](int j, const char * w) { return a.labels[j].find(w) != std::string::npos; };
    std::map<std::string, int> seen;
    std::set<int> used;
    for (const MovingBone & m : a.moving) used.insert(m.joint);
    for (int j = 0; j < (int) a.labels.size(); j++) {
        const int p = s.parents[j];
        std::string part;
        if (sided(j)) {
            if (has(j, "Shoulder") || (p != j && sided(p) && !has(p, "Shoulder"))) continue;
            part = has(j, "Arm") ? "arms" : "legs";
        } else if (a.labels[j] == "Head" && (p == j || a.labels[p] != "Head")) part = "head";
        else if (a.labels[j] == "Tail" && (p == j || a.labels[p] != "Tail")) part = "tail";
        else continue;
        if (said.count(part) || used.count(j)) continue;
        MovingBone m { j, part, a.labels[j], part == "head" ? "bob" : "swing" };
        m.instance = seen[part]++;
        m.phase = -1;
        a.moving.push_back(m);
    }
}

// Four legs on a level body say which way it looks: from the hind pair to the front one. Tried along the body if the labels do not show at once.
static bool level_body(const Skeleton & s, std::vector<std::string> & labels, float & heading) {
    auto look = [&](const std::vector<std::string> & l, float & to) {
        int hips = -1, front = -1;
        for (size_t j = 0; j < l.size(); j++) { if (hips < 0 && l[j] == "Hips") hips = (int) j; if (front < 0 && l[j].find("Arm") != std::string::npos) front = (int) j; }
        if (hips < 0 || front < 0) return false;
        while (s.parents[front] != front && (!l[front].compare(0, 5, "Left ") || !l[front].compare(0, 6, "Right "))) front = s.parents[front];
        const V3 d = s.joints[front] - s.joints[hips];
        to = std::atan2(d[1], d[0]);
        return std::hypot(d[0], d[1]) > std::fabs(d[2]);
    };
    if (std::any_of(labels.begin(), labels.end(), [](const std::string & l) { return l != "Bone"; })) return look(labels, heading);
    float x = 0, y = 0, xx = 0, xy = 0, yy = 0, best = -1e30f;
    for (const V3 & p : s.joints) { x += p[0] / s.joints.size(); y += p[1] / s.joints.size(); }
    for (const V3 & p : s.joints) { xx += (p[0] - x) * (p[0] - x); xy += (p[0] - x) * (p[1] - y); yy += (p[1] - y) * (p[1] - y); }
    for (const float way : { 0.0f, (float) M_PI }) {
        const float w = std::atan2(2 * xy, xx - yy) / 2 + way, c = std::cos(w), k = std::sin(w);
        Skeleton t = s;
        for (V3 & p : t.joints) p = { p[0] * c + p[1] * k, p[1] * c - p[0] * k, p[2] };
        const std::vector<std::string> l = label_joints(t);
        float head = -1e30f, tail = -1e30f, to = 0;
        for (size_t j = 0; j < l.size(); j++) { if (l[j] == "Head") head = std::max(head, s.joints[j][2]); if (l[j] == "Tail") tail = std::max(tail, s.joints[j][2]); }
        if (!look(l, to) || head < -1e29f) continue;
        const float score = head - std::max(tail, s.joints[0][2]); // the head is held higher than the tail
        if (score > best) { best = score; labels = l; heading = to; }
    }
    return best > -1e29f;
}

Anatomy study(const Skeleton & s, const std::vector<Part> & parts, const std::vector<V3> & surface, const float * facing) {
    Anatomy a;
    a.labels = label_joints(s);
    float own_way = 0;
    const bool level = parts.empty() && !facing && level_body(s, a.labels, own_way);
    a.sheet.assign(s.joints.size(), 0);
    const bool shaped = std::any_of(a.labels.begin(), a.labels.end(), [](const std::string & l) { return l != "Bone"; });
    Body b(s, surface);
    std::vector<Wish> wishes;
    bool spins = false, has_limbs = false;
    std::set<std::string> said;
    for (size_t i = 0; i < parts.size(); i++) {
        const Wish w = understand(parts[i], (int) i);
        spins |= parts[i].motion == "spin";
        if (w.kind == Kind::None) continue;
        wishes.push_back(w);
        has_limbs |= w.kind == Kind::Leg || w.kind == Kind::Arm || w.kind == Kind::Wing || w.kind == Kind::Tentacle || w.kind == Kind::Side;
        if (w.kind == Kind::Leg) said.insert("legs");
        if (w.kind == Kind::Arm || w.kind == Kind::Wing || w.kind == Kind::Tentacle || w.kind == Kind::Side || w.kind == Kind::Fin) said.insert("arms");
        if (w.kind == Kind::Head) said.insert("head");
        if (w.kind == Kind::Tail) said.insert("tail");
    }

    for (const Wish & w : wishes) if (w.kind != Kind::Body || !has_limbs) a.wanted += w.kind == Kind::Tail || w.kind == Kind::Head || w.kind == Kind::Body ? 1 : w.count;

    std::vector<int> spine = b.spine();
    const float straight = b.along(spine) / std::max(b.all_length(), 1e-6f);
    // A fish: its skeleton is often a star, but its body runs from the front to the back
    float along = 0;
    const bool fish = !spins && !has_limbs && (straight <= 0.75f ? said.count("tail") > 0 : said.count("arms") > 0) && look_along(surface, along);
    if (fish) {
        int front = 0, back = 0;
        for (int j = 1; j < (int) b.at.size(); j++) { if (into(b.at[j], along)[2] > into(b.at[front], along)[2]) front = j; if (into(b.at[j], along)[2] < into(b.at[back], along)[2]) back = j; }
        spine = b.way(front, back);
    }
    const bool limbless = fish ? spine.size() >= 3 : !spins && !has_limbs && spine.size() >= 4 && (wishes.empty() ? parts.empty() && !shaped && straight > 0.8f : straight > 0.55f);
    if (limbless) {
        // From head to tail: the end that is higher, or else the thicker one, is the head
        std::vector<int> line = spine;
        const std::array<float, 2> thick = ends(b, line, surface);
        const float high = b.at[line.front()][2] - b.at[line.back()][2];
        const bool level = std::fabs(high) < 0.25f * b.size, thicker = std::max(thick[0], thick[1]) > 1.35f * std::min(thick[0], thick[1]);
        const bool turned = !level ? high < 0 : thicker ? thick[0] < thick[1] : b.at[line.front()][1] > b.at[line.back()][1]; // pictures mostly have it on the left
        if (turned && !fish) std::reverse(line.begin(), line.end());
        V3 ahead = b.at[line.front()] - b.at[line.back()];
        if (facing && ahead[0] * std::cos(*facing) + ahead[1] * std::sin(*facing) < 0) {
            std::reverse(line.begin(), line.end());
            ahead = { -ahead[0], -ahead[1], -ahead[2] };
            along += along > 0 ? -(float) M_PI : (float) M_PI;
        }
        if (fish) a.heading = along;
        else if (std::hypot(ahead[0], ahead[1]) > 0.4f * b.size) a.heading = std::atan2(ahead[1], ahead[0]);
        if (!fish) a.crawls = line;
        const size_t n = line.size();
        int tail = -1, head = -1;
        for (const Wish & w : wishes) { if (w.kind == Kind::Tail && tail < 0) tail = w.part; if (w.kind == Kind::Head && head < 0) head = w.part; a.found += w.kind == Kind::Body; }
        a.found += (tail >= 0) + (head >= 0);
        a.labels.assign(s.joints.size(), "Bone");
        std::vector<int> place(s.joints.size(), -1);
        for (size_t i = 0; i < n; i++) place[line[i]] = (int) i;
        for (size_t i = 0; i < n; i++) {
            const int j = line[i];
            const bool in_tail = tail >= 0 && i >= n - std::max<size_t>(1, n / 3), in_head = i == 0;
            a.labels[j] = in_tail ? "Tail" : in_head ? "Head" : "Spine";
            if (s.parents[j] == j) continue; // the root would turn all of it
            MovingBone m { j, in_tail ? parts[tail].name : "body", a.labels[j], "swing" };
            m.from_sheet = in_tail;
            // A wave that runs from head to tail. Bones on the head's side of the root turn what is before them, not behind.
            const int above = place[s.parents[j]];
            const bool forward = above > (int) i;
            m.phase = -1.2f * i / n + (forward ? 0.5f : 0);
            m.phase -= std::floor(m.phase);
            m.amount = std::min(1.6f, 8.0f / n) * (0.5f + 0.5f * i / n);
            const V3 bone = into(b.at[j] - b.at[s.parents[j]], a.heading);
            m.hinge = out_of(wave_hinge(bone), a.heading);
            m.instance = (int) i;
            a.moving.push_back(m);
        }
        for (size_t j = 1; j < a.labels.size(); j++) if (place[j] < 0 && a.labels[s.parents[j]] != "Bone") a.labels[j] = a.labels[s.parents[j]]; // a stub of what it hangs from
    }

    // The way it looks: where facing says or else at the camera, unless its limbs fit clearly better along its trunk
    const float usual = facing ? *facing : level ? own_way : 0;
    if (!limbless) a.heading = usual;
    Match best;
    if (!wishes.empty() && !limbless) {
        std::vector<float> ways { usual };
        std::vector<int> knots;
        for (const Limb & l : b.limbs) knots.push_back(l.attach);
        int from = -1, to = -1;
        float far = 0.08f * b.size;
        for (int i : knots) for (int j : knots) if (std::hypot(b.at[i][0] - b.at[j][0], b.at[i][1] - b.at[j][1]) > far) { far = std::hypot(b.at[i][0] - b.at[j][0], b.at[i][1] - b.at[j][1]); from = i; to = j; }
        int legs = 0;
        for (const Wish & w : wishes) if (w.kind == Kind::Leg) legs += w.count;
        if (from >= 0 && legs == 4) { const float w = std::atan2(b.at[to][1] - b.at[from][1], b.at[to][0] - b.at[from][0]); ways.push_back(w); ways.push_back(w > 0 ? w - (float) M_PI : w + (float) M_PI); }
        for (float w : ways) {
            if (facing && std::cos(w - usual) < 0.5f) continue;
            Match m = match(b, wishes, w);
            m.score += 0.2f * std::cos(w - usual); // one shows its face to the camera rather than its back
            if (m.score > best.score * (best.heading == usual ? 1.08f : 1) || best.found.empty()) best = m;
        }
        a.heading = best.heading;
    } else if (limbless) {
        std::vector<Wish> fins;
        for (const Wish & w : wishes) if (w.kind == Kind::Fin) fins.push_back(w);
        std::set<int> body(spine.begin(), spine.end());
        b.limbs.clear();
        for (int j : spine) for (int k : b.kids[j]) if (!body.count(k) && b.reach[k] + b.edge(k) > 0.09f * b.size) b.limbs.push_back({ j, b.longest(k), b.below(k), false, b.reach[k] + b.edge(k) });
        best = match(b, fins, a.heading);
        for (Found & f : best.found) f.wish = (int) (std::find_if(wishes.begin(), wishes.end(), [&](const Wish & w) { return w.part == fins[f.wish].part; }) - wishes.begin());
    }
    // Names, and how each part moves
    std::map<int, std::vector<const Found *>> of; // by wish
    for (const Found & f : best.found) of[f.wish].push_back(&f);
    int legs = 0;
    for (const auto & [w, list] : of) if (wishes[w].kind == Kind::Leg) legs += (int) list.size();
    float middle = 0;
    { int k = 0; for (size_t j = 0; j < b.at.size(); j++) if (b.trunk[j]) { middle += into(b.at[j], a.heading)[0]; k++; } middle /= std::max(k, 1); }
    a.score = best.score + (limbless ? straight : 0);
    a.found += (int) best.found.size();
    a.good = a.found >= a.wanted && (!limbless || fish || straight > 0.75f);
    for (const Found & f : best.found) if (wishes[f.wish].kind == Kind::Leg) { // a skeleton that jumps from one foot to the other
        bool sides[2] = {};
        for (int j : b.limbs[f.limb].all) { const float x = into(b.at[j], a.heading)[0] - middle; if (std::fabs(x) > 0.05f * b.size) sides[x > 0] = true; }
        if (sides[0] && sides[1] && legs <= 2) { a.good = false; a.score -= 1; }
    }

    std::vector<std::string> names(s.joints.size());
    for (const auto & [w, list] : of) {
        const Wish & wish = wishes[w];
        const Part & part = parts[wish.part];
        const std::string word = singular(part);
        std::map<bool, int> on_side;
        int left_total = 0, right_total = 0;
        std::vector<char> is_left;
        for (const Found * f : list) {
            is_left.push_back(f->left);
            (f->left ? left_total : right_total)++;
        }
        for (size_t i = 0; i < list.size(); i++) {
            const Limb & l = b.limbs[list[i]->limb];
            const bool centre = wish.kind == Kind::Tail || wish.kind == Kind::Head || (wish.kind == Kind::Fin && list.size() == 1);
            const std::string side = centre ? "" : is_left[i] ? "Left " : "Right ";
            const int nth = on_side[is_left[i]]++;
            std::string which;
            if (wish.kind == Kind::Leg && legs == 4 && (left_total == 2 || right_total == 2)) which = nth == 0 ? "Front " : "Hind ";
            else if (wish.end) which = wish.end > 0 ? "Front " : "Hind ";
            const std::string letter = (is_left[i] ? left_total : right_total) > 1 && which.empty() && !centre ? std::string(" ") + (char) ('A' + std::min(nth, 25)) : "";
            // Legs and arms that the shape told apart already keep their finer labels
            const bool finer = shaped && (wish.kind == Kind::Leg || wish.kind == Kind::Arm) && !limbless;
            static const char * leg_bones[] = { "Thigh", "Shin", "Foot", "Toe" }, * arm_bones[] = { "Upper Arm", "Forearm", "Hand", "Hand" };
            for (int j : l.all) {
                const std::string old = a.labels[j];
                const bool keep = finer && (old.find(wish.kind == Kind::Leg ? "Thigh" : "Arm") != std::string::npos || old.find("Shin") != std::string::npos || old.find("Foot") != std::string::npos || old.find("Toe") != std::string::npos ||
                                            old.find("Forearm") != std::string::npos || old.find("Hand") != std::string::npos || old.find("Finger") != std::string::npos || old.find("Shoulder") != std::string::npos);
                names[j] = side + which + word + letter;
                if (keep && legs <= 2) names[j].clear();
                if (keep) continue;
                // Only words that the motion network has learnt
                const size_t k = std::find(l.path.begin(), l.path.end(), j) - l.path.begin();
                switch (wish.kind) {
                    case Kind::Leg: a.labels[j] = side + leg_bones[std::min<size_t>(k, 3)]; break;
                    case Kind::Arm: a.labels[j] = side + arm_bones[std::min<size_t>(k, 3)]; break;
                    case Kind::Wing: a.labels[j] = side + "Wing"; break;
                    case Kind::Tail: a.labels[j] = "Tail"; break;
                    case Kind::Head: a.labels[j] = l.path.size() > 1 && k == 0 ? "Neck" : "Head"; break;
                    case Kind::Tentacle: a.labels[j] = "Tentacle"; break;
                    default: a.labels[j] = "Bone";
                }
            }
            if (wish.kind == Kind::Wing || wish.kind == Kind::Fin) for (int j : l.all) a.sheet[j] = 1;
            if (l.backwards) continue;

            MovingBone m { l.path[0], part.name, side + which + word + letter, part.motion };
            for (int j : l.path) if (wish.kind == Kind::Arm && a.labels[j] == side + "Upper Arm") { m.joint = j; break; } // rather than the shoulder
            if (wish.kind == Kind::Wing) for (int j : l.path) { // rather than a bone inside the body, which would bend with it
                m.joint = j;
                if (std::fabs(into(b.at[j], a.heading)[0] - middle) > 0.06f * b.size) break;
            }
            m.instance = (int) i;
            m.from_sheet = true;
            const V3 go = into(b.at[l.path.back()] - b.at[l.attach], a.heading);
            const float flat = std::hypot(go[0], go[2]);
            if (wish.kind == Kind::Tail || wish.kind == Kind::Tentacle) { // a wave from its root to its end
                const size_t n = l.path.size();
                for (size_t k = 0; k < n; k++) {
                    MovingBone t = m;
                    t.joint = l.path[k];
                    const V3 bone = into(b.at[l.path[k]] - b.at[k ? l.path[k - 1] : l.attach], a.heading), d = unit(bone);
                    t.hinge = out_of(wish.kind == Kind::Tail ? wave_hinge(bone) : std::hypot(d[0], d[2]) > 0.4f ? unit(cross({ 0, 1, 0 }, d)) : V3 { 1, 0, 0 }, a.heading);
                    t.phase = (wish.kind == Kind::Tail ? 0 : 0.37f * i) - 0.12f * k;
                    t.phase -= std::floor(t.phase);
                    t.amount = std::min(1.0f, 2.0f / n);
                    a.moving.push_back(t);
                }
                continue;
            }
            if (wish.kind == Kind::Leg) {
                const int row = legs == 4 && which == "Hind " ? 1 : nth;
                m.phase = (is_left[i] ? 0 : 0.5f) + 0.5f * (row % 2);
                if (flat > 1.2f * std::fabs(go[1]) || legs > 4) m.hinge = out_of({ 0, 1, 0 }, a.heading); // sprawling legs row
            } else if (wish.kind == Kind::Arm || wish.kind == Kind::Side) m.phase = is_left[i] ? 0.5f : 0;
            m.phase -= std::floor(m.phase);
            a.moving.push_back(m);
        }
    }
    if (!shaped && !best.found.empty() && !limbless) for (size_t j = 0; j < a.labels.size(); j++) if (b.trunk[j]) a.labels[j] = "Spine";
    if (!limbless && (parts.empty() || !wishes.empty())) shape_only(s, a, said);

    // Everything in the file has a name of its own
    std::vector<std::string> plain(s.joints.size());
    for (size_t j = 0; j < plain.size(); j++) plain[j] = names[j].empty() ? a.labels[j] : names[j];
    a.names = unique_names(plain);
    return a;
}
