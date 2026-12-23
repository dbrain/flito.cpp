#include "crawl.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <queue>

using V3 = std::array<float, 3>;
using Q4 = std::array<float, 4>; // x y z w

namespace {
constexpr float PI = (float) M_PI;
constexpr V3 UP { 0, 0, 1 };
V3 operator+(const V3 & a, const V3 & b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
V3 operator-(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
V3 operator*(const V3 & a, float s) { return { a[0] * s, a[1] * s, a[2] * s }; }
float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
float length(const V3 & a) { return std::sqrt(dot(a, a)); }
V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
V3 unit(const V3 & a) { return a * (1 / std::max(length(a), 1e-9f)); }
V3 across(const V3 & a, const V3 & axis) { return a - axis * dot(a, axis); }
float smooth(float from, float to, float x) { const float t = std::clamp((x - from) / (to - from), 0.0f, 1.0f); return t * t * (3 - 2 * t); }

Turn transposed(const Turn & t) { Turn r; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r[i][j] = t[j][i]; return r; }
Turn operator*(const Turn & a, const Turn & b) { Turn r {}; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i][j] += a[i][k] * b[k][j]; return r; }
Turn between(const V3 & a, const V3 & b) { // the shortest turn from one direction to another
    const V3 v = cross(a, b);
    const float c = dot(a, b), k = 1 / std::max(1 + c, 1e-6f);
    return { { { c + k * v[0] * v[0], k * v[0] * v[1] - v[2], k * v[0] * v[2] + v[1] },
               { k * v[0] * v[1] + v[2], c + k * v[1] * v[1], k * v[1] * v[2] - v[0] },
               { k * v[0] * v[2] - v[1], k * v[1] * v[2] + v[0], c + k * v[2] * v[2] } } };
}
Turn frame(const V3 & along, const V3 & up) { // its columns: along, to the left, up
    V3 u = across(up, along);
    if (length(u) < 1e-3f) u = across(std::fabs(along[0]) < 0.9f ? V3 { 1, 0, 0 } : V3 { 0, 1, 0 }, along);
    u = unit(u);
    return transposed({ along, cross(u, along), u });
}
Q4 quaternion(const Turn & m) {
    const float t = m[0][0] + m[1][1] + m[2][2];
    Q4 q;
    if (t > 0) q = { m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1 + t };
    else {
        int i = m[1][1] > m[0][0] ? 1 : 0;
        if (m[2][2] > m[i][i]) i = 2;
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        q[i] = 1 + m[i][i] - m[j][j] - m[k][k]; q[j] = m[j][i] + m[i][j]; q[k] = m[k][i] + m[i][k]; q[3] = m[k][j] - m[j][k];
    }
    const float n = 1 / std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (float & x : q) x *= n;
    return q;
}

struct Spread { V3 middle, normal; float thin = 1; }; // normal: across the plane that the points are closest to; thin: thickness to width
Spread spread(const std::vector<V3> & p) {
    Spread r { {}, UP };
    if (p.empty()) return r;
    for (const V3 & q : p) r.middle = r.middle + q * (1.0f / p.size());
    double m[3][3] {}, v[3][3] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
    for (const V3 & q : p) { const V3 d = q - r.middle; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) m[i][j] += (double) d[i] * d[j]; }
    for (int sweep = 0; sweep < 20; sweep++) for (int a = 0; a < 2; a++) for (int b = a + 1; b < 3; b++) { // Jacobi
        const double w = std::atan2(2 * m[a][b], m[b][b] - m[a][a]) / 2, c = std::cos(w), s = std::sin(w);
        for (int k = 0; k < 3; k++) { const double x = m[k][a], y = m[k][b]; m[k][a] = c * x - s * y; m[k][b] = s * x + c * y; }
        for (int k = 0; k < 3; k++) { const double x = m[a][k], y = m[b][k]; m[a][k] = c * x - s * y; m[b][k] = s * x + c * y; }
        for (int k = 0; k < 3; k++) { const double x = v[k][a], y = v[k][b]; v[k][a] = c * x - s * y; v[k][b] = s * x + c * y; }
    }
    int least = 0;
    for (int i = 1; i < 3; i++) if (m[i][i] < m[least][least]) least = i;
    const double second = std::min(m[(least + 1) % 3][(least + 1) % 3], m[(least + 2) % 3][(least + 2) % 3]);
    r.normal = { (float) v[0][least], (float) v[1][least], (float) v[2][least] };
    r.thin = (float) std::sqrt(std::max(m[least][least], 0.0) / std::max(second, 1e-12));
    return r;
}

enum class Move { Travel, Strike, Rest };
bool mentions(const std::string & text, std::initializer_list<const char *> words) { return std::any_of(words.begin(), words.end(), [&](const char * w) { return text.find(w) != std::string::npos; }); }
} // namespace

V3 operator*(const Turn & t, const V3 & v) { return { dot(t[0], v), dot(t[1], v), dot(t[2], v) }; }

std::optional<Turn> lay_flat(const std::vector<V3> & surface) {
    constexpr float LEAST = 4 * PI / 180, MOST = 65 * PI / 180; // beyond that it was drawn standing up
    Spread s = spread(surface);
    for (int round = 0; round < 5; round++) { // without a raised head
        std::vector<float> off;
        for (const V3 & p : surface) off.push_back(std::fabs(dot(p - s.middle, s.normal)));
        std::vector<float> sorted = off;
        const size_t most = sorted.size() * 85 / 100;
        if (!most) return {};
        std::nth_element(sorted.begin(), sorted.begin() + most, sorted.end());
        std::vector<V3> kept;
        for (size_t i = 0; i < off.size(); i++) if (off[i] <= sorted[most]) kept.push_back(surface[i]);
        s = spread(kept);
    }
    if (s.normal[2] < 0) s.normal = s.normal * -1;
    const float tilt = std::acos(std::clamp(s.normal[2], -1.0f, 1.0f));
    if (s.thin > 0.6f || tilt < LEAST || tilt > MOST) return {};
    return between(s.normal, UP);
}
std::optional<Tube> tube(const Mesh & model) {
    constexpr int SLICES = 64;
    // Vertices at the same place are one, or the texture's seams would be gaps
    std::map<V3, int> seen;
    std::vector<int> as;
    Tube r;
    for (const V3 & v : model.vertices) { const auto [i, is_new] = seen.try_emplace(v, (int) r.surface.size()); if (is_new) r.surface.push_back(v); as.push_back(i->second); }
    const int n = (int) r.surface.size();
    if (n < 100) return {};
    std::vector<std::vector<int>> next(n);
    for (const auto & f : model.faces) for (int i = 0; i < 3; i++) { const int a = as[f[i]], b = as[f[(i + 1) % 3]]; if (a != b) { next[a].push_back(b); next[b].push_back(a); } }
    auto distances = [&](int from) {
        std::vector<float> d(n, INFINITY);
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<>> open;
        open.push({ d[from] = 0, from });
        while (!open.empty()) {
            const auto [at, i] = open.top();
            open.pop();
            if (at > d[i]) continue;
            for (int k : next[i]) if (const float to = at + length(r.surface[k] - r.surface[i]); to < d[k]) open.push({ d[k] = to, k });
        }
        return d;
    };
    auto farthest = [&](const std::vector<float> & d) { int best = 0; float far = -1; for (int i = 0; i < n; i++) if (std::isfinite(d[i]) && d[i] > far) { far = d[i]; best = i; } return best; };
    std::vector<float> d = distances(0);
    int reached = (int) std::count_if(d.begin(), d.end(), [](float x) { return std::isfinite(x); });
    for (int from = 1; reached < n / 2 && from < n; from += std::max(1, n / 50)) { d = distances(from); reached = (int) std::count_if(d.begin(), d.end(), [](float x) { return std::isfinite(x); }); }
    if (reached < n / 2) return {};
    const std::vector<float> a = distances(farthest(d)), b = distances(farthest(a));

    // The middle of each slice
    std::vector<V3> middle(SLICES);
    std::vector<int> count(SLICES);
    auto slice = [&](int i) { return std::clamp(a[i] / std::max(a[i] + b[i], 1e-9f) * SLICES, 0.0f, SLICES - 0.001f); };
    for (int i = 0; i < n; i++) if (std::isfinite(a[i])) { const int k = (int) slice(i); middle[k] = middle[k] + r.surface[i]; count[k]++; }
    for (int k = 0; k < SLICES; k++) { if (!count[k]) return {}; middle[k] = middle[k] * (1.0f / count[k]); }
    std::vector<float> wide(SLICES);
    for (int i = 0; i < n; i++) if (std::isfinite(a[i])) { const int k = (int) slice(i); wide[k] += length(r.surface[i] - middle[k]) / count[k]; }
    std::vector<float> sorted = wide;
    std::sort(sorted.begin(), sorted.end());
    for (int round = 0; round < 3; round++) { const std::vector<V3> old = middle; for (int k = 1; k < SLICES - 1; k++) middle[k] = (old[k - 1] + old[k] * 2 + old[k + 1]) * 0.25f; }
    std::vector<float> run(SLICES);
    for (int k = 1; k < SLICES; k++) run[k] = run[k - 1] + length(middle[k] - middle[k - 1]);
    const float whole = run.back(), typical = sorted[SLICES / 2];
    if (whole < 6 * typical) return {};
    // A slice in two pieces goes through the body twice: it touches itself. One that is only wide may have had a large meal
    constexpr int COARSE = 24;
    std::vector<int> part(n);
    for (int i = 0; i < n; i++) part[i] = i;
    auto top = [&](int i) { while (part[i] != i) i = part[i] = part[part[i]]; return i; };
    auto coarse = [&](int i) { return (int) (slice(i) * COARSE / SLICES); };
    for (int i = 0; i < n; i++) if (std::isfinite(a[i])) for (int k : next[i]) if (coarse(i) == coarse(k)) part[top(i)] = top(k);
    std::vector<std::map<int, int>> pieces(COARSE);
    for (int i = 0; i < n; i++) if (std::isfinite(a[i])) pieces[coarse(i)][top(i)]++;
    int doubled = 0;
    for (const auto & p : pieces) {
        int most = 0, second = 0, all = 0;
        for (const auto & [id, size] : p) { all += size; if (size > most) { second = most; most = size; } else second = std::max(second, size); }
        doubled += second > all / 4;
    }
    if (doubled > 1) return {};

    const int joints = std::clamp((int) (whole / (1.2f * typical)), 10, 24);
    for (int j = 0; j < joints; j++) {
        const float at = whole * j / (joints - 1);
        int k = 1;
        while (k < SLICES - 1 && run[k] < at) k++;
        const float t = std::clamp((at - run[k - 1]) / std::max(run[k] - run[k - 1], 1e-9f), 0.0f, 1.0f);
        r.skeleton.joints.push_back(middle[k - 1] * (1 - t) + middle[k] * t);
        r.skeleton.parents.push_back(std::max(j - 1, 0));
        r.place.push_back(at);
    }
    std::vector<V3> kept;
    for (int i = 0; i < n; i++) if (std::isfinite(a[i])) {
        const float x = std::clamp(slice(i) - 0.5f, 0.0f, SLICES - 1.001f);
        const int k = (int) x;
        r.along.push_back(run[k] + (run[k + 1] - run[k]) * (x - k));
        kept.push_back(r.surface[i]);
    }
    r.surface = std::move(kept);
    return r;
}
void Tube::turn_round() {
    const float whole = place.back();
    std::reverse(skeleton.joints.begin(), skeleton.joints.end());
    for (float & x : along) x = whole - x;
}
std::vector<Skin> Tube::skins(const std::vector<const Mesh *> & models) const {
    std::map<V3, int> known;
    for (size_t i = 0; i < surface.size(); i++) known.emplace(surface[i], (int) i);
    const float step = place[1];
    const int bones = (int) place.size() - 1; // bone i goes from joint i to the next and turns with joint i
    std::vector<Skin> r;
    for (const Mesh * m : models) {
        Skin s;
        for (const V3 & v : m->vertices) {
            int at = -1;
            if (const auto i = known.find(v); i != known.end()) at = i->second;
            else { float best = INFINITY; for (size_t i = 0; i < surface.size(); i++) { const V3 d = surface[i] - v; if (const float x = dot(d, d); x < best) { best = x; at = (int) i; } } }
            const float x = std::clamp(along[at] / step - 0.5f, 0.0f, bones - 1.001f);
            const int k = (int) x;
            const float t = x - k;
            if (t < 0.5f) { s.joints.push_back({ (uint16_t) k, (uint16_t) (k + 1), 0, 0 }); s.weights.push_back({ 1 - t, t, 0, 0 }); }
            else { s.joints.push_back({ (uint16_t) (k + 1), (uint16_t) k, 0, 0 }); s.weights.push_back({ t, 1 - t, 0, 0 }); }
        }
        r.push_back(std::move(s));
    }
    return r;
}
Skeleton turned(const Skeleton & s, const Turn & t) { Skeleton r = s; for (V3 & j : r.joints) j = t * j; return r; }

std::vector<Animation> crawl(const Skeleton & s, const std::vector<int> & line, float heading, const std::vector<V3> & surface, const std::vector<Prompt> & prompts, const Turn & lay, float floor) {
    constexpr int FRAMES = 61; // the last is the first again
    const int n = (int) line.size(), joints = (int) s.joints.size();
    std::vector<V3> at;
    for (int j : line) at.push_back(s.joints[j]);
    std::vector<float> from_head(n);
    for (int i = 1; i < n; i++) from_head[i] = from_head[i - 1] + length(at[i] - at[i - 1]);
    const float whole = std::max(from_head.back(), 1e-6f);

    // Which side of each joint is its back: up in the middle of the body, and from there without twisting, also up a raised neck
    auto way = [&](int i) { return unit(at[std::max(i - 1, 0)] - at[std::min(i + 1, n - 1)]); };
    std::vector<V3> back(n);
    back[n / 2] = transposed(frame(way(n / 2), UP))[2];
    for (int i = n / 2 + 1; i < n; i++) back[i] = between(way(i - 1), way(i)) * back[i - 1];
    for (int i = n / 2; i-- > 0;) back[i] = between(way(i + 1), way(i)) * back[i + 1];
    // How high each joint is when the body lies on its belly
    std::vector<std::vector<float>> depth(n);
    for (const V3 & p : surface) {
        int best = 0;
        for (int i = 1; i < n; i++) if (length(p - at[i]) < length(p - at[best])) best = i;
        depth[best].push_back(-dot(p - at[best], back[best]));
    }
    std::vector<float> belly(n);
    for (int i = 0; i < n; i++) if (!depth[i].empty()) {
        const size_t k = depth[i].size() * 95 / 100;
        std::nth_element(depth[i].begin(), depth[i].begin() + k, depth[i].end());
        belly[i] = std::max(depth[i][k], 0.0f);
    }
    const float thick = *std::max_element(belly.begin(), belly.end());

    // Joints in the order that a turn is passed on. top: the one of the line that is closest to the root.
    std::vector<int> place(joints, -1);
    for (int i = 0; i < n; i++) place[line[i]] = i;
    int top = 0;
    for (int i = 0; i < n; i++) if (const int p = s.parents[line[i]]; p == line[i] || place[p] < 0) top = i;

    // The clip in which the line is at these places
    auto pose = [&](Animation & a, const std::vector<V3> & to) {
        std::vector<Turn> world(joints);
        std::vector<V3> now(joints);
        auto set = [&](int i) { // turns joint i of the line, whose place is known, toward the next ones
            const int j = line[i];
            const bool head = i > 0 && s.parents[line[i - 1]] == j, tail = i < n - 1 && s.parents[line[i + 1]] == j;
            V3 rest, aim;
            if (head && tail) { rest = at[i - 1] - at[i + 1]; aim = to[i - 1] - to[i + 1]; }
            else if (head) { rest = at[i - 1] - at[i]; aim = to[i - 1] - now[j]; }
            else if (tail) { rest = at[i] - at[i + 1]; aim = now[j] - to[i + 1]; }
            else if (i == 0) { rest = at[0] - at[1]; aim = to[0] - to[1]; }
            else { rest = at[i - 1] - at[i]; aim = to[i - 1] - to[i]; }
            world[j] = frame(unit(aim), UP) * transposed(frame(unit(rest), back[i]));
        };
        now[line[top]] = to[top];
        set(top);
        for (int j = 0; j < joints; j++) world[j] = place[j] == top ? world[j] : world[line[top]]; // for what is above it
        a.root.push_back(to[top] + world[line[top]] * (s.joints[0] - at[top]));
        now[0] = a.root.back();
        std::vector<char> above(joints);
        for (int j = line[top]; ; j = s.parents[j]) { above[j] = 1; if (s.parents[j] == j) break; }
        for (int j = 1; j < joints; j++) {
            const int p = s.parents[j];
            now[j] = now[p] + world[p] * (s.joints[j] - s.joints[p]);
            if (above[j]) continue;
            if (place[j] >= 0) set(place[j]); else world[j] = world[p];
        }
        for (int j = 0; j < joints; j++) a.rotation.push_back(quaternion(j ? transposed(lay) * transposed(world[s.parents[j]]) * world[j] * lay : world[j] * lay));
    };

    std::vector<Animation> r;
    for (const Prompt & p : prompts) {
        std::string text = p.text;
        for (char & c : text) c = (char) std::tolower((unsigned char) c);
        const Move move = mentions(text, { "attack", "strik", "bite", "biting", "lunge", "snap" }) ? Move::Strike
                        : mentions(text, { "walk", "run", "slither", "crawl", "mov", "swim", "creep", "glid", "forward", "wriggl", "wiggl", "fly", "travel", "jump", "hop" }) ? Move::Travel : Move::Rest;
        Animation a;
        a.name = p.name;
        a.frames = FRAMES;
        std::vector<V3> to(n);
        if (move == Move::Travel) {
            // Every part follows the one before it along a winding track, as wide as the body can bend
            const float waves = std::clamp(n / 6.0f, 0.8f, 1.5f), wave = whole / waves, bend = std::min(0.95f, wave / (2 * PI * 2.2f * std::max(thick, 1e-6f)));
            const int laps = mentions(text, { "run", "fast", "quick", "hurr" }) ? 2 : 1;
            constexpr int STEPS = 256;
            std::vector<std::array<float, 2>> track(STEPS + 1);
            for (int i = 0; i < STEPS; i++) { const float w = bend * std::cos(2 * PI * (i + 0.5f) / STEPS), d = wave / STEPS; track[i + 1] = { track[i][0] + d * std::cos(w), track[i][1] + d * std::sin(w) }; }
            auto along = [&](float u) {
                const float x = u / wave, lap = std::floor(x), f = (x - lap) * STEPS;
                const int i = std::min((int) f, STEPS - 1);
                const float t = f - i, ahead = lap * track[STEPS][0] + track[i][0] * (1 - t) + track[i + 1][0] * t, side = track[i][1] * (1 - t) + track[i + 1][1] * t;
                return V3 { ahead * std::cos(heading) - side * std::sin(heading), ahead * std::sin(heading) + side * std::cos(heading), 0 };
            };
            V3 shift {};
            for (int i = 0; i < n; i++) shift = shift + (at[i] - along(whole - from_head[i])) * (1.0f / n);
            for (int f = 0; f < FRAMES; f++) {
                for (int i = 0; i < n; i++) { to[i] = along(whole - from_head[i] + laps * wave * f / (FRAMES - 1)) + shift; to[i][2] = floor + belly[i]; }
                pose(a, to);
            }
        } else for (int f = 0; f < FRAMES; f++) {
            // The tail stays where it is; from there each bone points somewhere
            const float t = (float) f / (FRAMES - 1), round = 2 * PI * t;
            const float coil = move == Move::Strike ? smooth(0, 0.4f, t) * (1 - smooth(0.5f, 0.58f, t)) : 0, lunge = move == Move::Strike ? smooth(0.5f, 0.58f, t) * (1 - smooth(0.7f, 1, t)) : 0;
            to[n - 1] = { at[n - 1][0], at[n - 1][1], floor + belly[n - 1] };
            for (int i = n - 1; i-- > 0;) {
                const V3 bone = at[i] - at[i + 1];
                const float far = (from_head[i] + from_head[i + 1]) / 2 / whole, front = 1 - smooth(0.08f, 0.45f, far), size = length(bone);
                float yaw = std::atan2(bone[1], bone[0]), pitch = std::asin(std::clamp(bone[2] / std::max(size, 1e-9f), -1.0f, 1.0f));
                pitch = far < 0.45f && pitch > 0.6f ? std::min(pitch, 1.3f) : 0; // a neck that is raised in the picture
                if (move == Move::Rest) {
                    yaw += 0.08f * std::sin(round - 5 * far) + 0.22f * front * std::sin(round);
                    pitch = std::max(pitch, front * (0.35f + 0.08f * std::sin(round + 1)));
                } else {
                    yaw += coil * front * 0.9f * std::sin(2 * PI * far / 0.45f);
                    yaw += lunge * front * std::remainder(heading - yaw, 2 * PI);
                    pitch = std::max(pitch * (1 - lunge), front * (0.9f * coil + 0.15f * lunge));
                }
                to[i] = to[i + 1] + V3 { std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch), 0 } * size;
                to[i][2] = pitch > 0 ? std::max(floor + belly[i], to[i + 1][2] + size * std::sin(pitch)) : floor + belly[i];
            }
            pose(a, to);
        }
        r.push_back(std::move(a));
    }
    return r;
}
