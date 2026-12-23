// The animation network sees joints, not which way the palms face, and moves arms as if they faced down with the arms held out.
// Pictures mostly show them from the front, so without this they stay turned to the front when the arms come down.
#include "motion.hpp"
#include <algorithm>
#include <cmath>

using V3 = std::array<float, 3>;
using Q4 = std::array<float, 4>; // x y z w

static V3 operator+(const V3 & a, const V3 & b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
static V3 operator-(const V3 & a, const V3 & b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static V3 operator*(const V3 & a, float s) { return { a[0] * s, a[1] * s, a[2] * s }; }
static float dot(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static V3 cross(const V3 & a, const V3 & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
static V3 unit(const V3 & a) { return a * (1 / std::max(std::sqrt(dot(a, a)), 1e-9f)); }
static V3 across(const V3 & a, const V3 & axis) { return a - axis * dot(a, axis); }

std::vector<HandTurn> hand_turns(const Skeleton & s, const std::vector<std::string> & labels, float heading, const std::vector<V3> & surface) {
    const int n = (int) s.joints.size();
    const V3 ahead { std::cos(heading), std::sin(heading), 0 }, left { -ahead[1], ahead[0], 0 };
    float low = 1e30f, high = -1e30f;
    for (const V3 & j : s.joints) { low = std::min(low, j[2]); high = std::max(high, j[2]); }
    std::vector<HandTurn> r;
    for (int hand = 0; hand < n; hand++) {
        const int arm = s.parents[hand];
        if (labels[hand] != "Left Hand" && labels[hand] != "Right Hand") continue;
        if (arm == hand || s.joints[hand][2] < low + 0.2f * (high - low)) continue; // a front foot
        HandTurn t { hand, arm, unit(s.joints[hand] - s.joints[arm]), 0 };
        std::vector<char> mine(n);
        mine[hand] = 1;
        for (int j = hand + 1; j < n; j++) mine[j] = s.parents[j] != j && mine[s.parents[j]];
        // The surface of the hand: what is closest to a finger's bone, or lies beyond the end of the forearm's
        std::vector<V3> skin;
        for (const V3 & p : surface) {
            float best = 1e30f;
            bool in = false;
            for (int j = 0; j < n; j++) {
                const V3 a = s.joints[s.parents[j]], bone = s.joints[j] - a;
                const float along = std::clamp(dot(p - a, bone) / std::max(dot(bone, bone), 1e-12f), 0.0f, 1.0f);
                const V3 d = p - (a + bone * along);
                if (dot(d, d) < best) { best = dot(d, d); in = mine[j] && (j != hand || along == 1); }
            }
            if (in) skin.push_back(p);
        }
        // Its width: the direction of the largest spread across the arm
        const V3 u = unit(across(std::fabs(t.axis[2]) < 0.9f ? V3 { 0, 0, 1 } : ahead, t.axis)), v = cross(t.axis, u);
        V3 middle {};
        for (const V3 & p : skin) middle = middle + p * (1.0f / skin.size());
        float uu = 0, uv = 0, vv = 0;
        for (const V3 & p : skin) { const V3 d = p - middle; const float x = dot(d, u), y = dot(d, v); uu += x * x; uv += x * y; vv += y * y; }
        const float mean = (uu + vv) / 2, off = std::hypot((uu - vv) / 2, uv);
        const bool flat = skin.size() >= 30 && mean - off < 0.36f * (mean + off); // else a fist or a paw
        if (flat && std::fabs(dot(t.axis, ahead)) < 0.85f) {
            const float to = std::atan2(2 * uv, uu - vv) / 2;
            V3 thumb = u * std::cos(to) + v * std::sin(to);
            // Nobody holds the thumb down and back, so of the two ends it is the one that is more up, out and ahead
            const V3 out = left * (labels[hand][0] == 'L' ? 1.0f : -1.0f), front = unit(across(ahead, t.axis));
            if (dot(thumb, unit(across(V3 { 0, 0, 1 } + out * 0.3f, t.axis)) + front) < 0) thumb = thumb * -1;
            t.angle = std::atan2(dot(cross(thumb, front), t.axis), dot(thumb, front));
        }
        r.push_back(t);
    }
    return r;
}

static Q4 operator*(const Q4 & a, const Q4 & b) {
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
             a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
static Q4 about(const V3 & axis, float angle) { const float s = std::sin(angle / 2); return { axis[0] * s, axis[1] * s, axis[2] * s, std::cos(angle / 2) }; }

void turn_hands(Animation & a, const std::vector<HandTurn> & turns) {
    constexpr float BEND = 40 * (float) M_PI / 180; // the network bends wrists further than they go
    const size_t n = a.rotation.size() / a.frames;
    for (int f = 0; f < a.frames; f++) for (const HandTurn & t : turns) {
        Q4 & hand = a.rotation[f * n + t.hand], & arm = a.rotation[f * n + t.forearm];
        const float w = std::clamp(std::fabs(hand[3]), 0.0f, 1.0f), angle = 2 * std::acos(w);
        if (angle > BEND) hand = about(unit(V3 { hand[0], hand[1], hand[2] } * (hand[3] < 0 ? -1.0f : 1.0f)), BEND);
        // Half of the turn is the forearm's, as in a real one
        arm = arm * about(t.axis, t.angle / 2);
        hand = about(t.axis, -t.angle / 2) * hand * about(t.axis, t.angle);
    }
}
