#include "facing.hpp"
#include <algorithm>
#include <cmath>

using V3 = std::array<float, 3>;

float mirror_heading(const std::vector<V3> & surface, float hint) {
    constexpr float SEARCH = 60, COARSE = 4; // degrees
    constexpr float CLEARLY = 0.85f;
    constexpr size_t ALL = 3000, PROBES = 700;
    if (surface.size() < 100) return hint;
    std::vector<V3> p;
    V3 mean {}, lo { 1e30f, 1e30f, 1e30f }, hi { -1e30f, -1e30f, -1e30f };
    const size_t n = std::min(ALL, surface.size());
    for (size_t i = 0; i < n; i++) { // spread over the whole list, whatever its order
        const V3 & q = surface[(i * 2654435761ull) % surface.size()];
        p.push_back(q);
        for (int a = 0; a < 3; a++) { mean[a] += q[a] / n; lo[a] = std::min(lo[a], q[a]); hi[a] = std::max(hi[a], q[a]); }
    }
    const float size = std::max({ hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6f }), most = 0.1f * size;
    for (V3 & q : p) for (int a = 0; a < 3; a++) q[a] -= mean[a];

    // How far the mirrored points are from the surface. What has no counterpart, such as a mirror or a ladder, counts only so much.
    auto error = [&](float degrees) {
        const float w = hint + degrees * (float) M_PI / 180, sx = -std::sin(w), sy = std::cos(w); // to the side
        float shift = 0, sum = 0; // the mean of the points is not quite on the plane
        for (int round = 0; round < 2; round++) {
            float move = 0;
            int close = 0;
            sum = 0;
            for (size_t i = 0; i < std::min(PROBES, n); i++) {
                const float d = 2 * (p[i][0] * sx + p[i][1] * sy - shift);
                const float x = p[i][0] - d * sx, y = p[i][1] - d * sy, z = p[i][2];
                float best = most * most;
                const V3 * match = nullptr;
                for (const V3 & q : p) {
                    const float a = q[0] - x, b = q[1] - y, c = q[2] - z, r = a * a + b * b + c * c;
                    if (r < best) { best = r; match = &q; }
                }
                sum += std::sqrt(best);
                if (match) { move += ((*match)[0] - x) * sx + ((*match)[1] - y) * sy; close++; }
            }
            if (close) shift += move / close / 2;
        }
        return sum;
    };
    const float straight = error(0);
    float best = 0, least = straight;
    auto consider = [&](float d) { const float e = error(d); if (e < least) { least = e; best = d; } };
    for (float d = COARSE; d <= SEARCH; d += COARSE) { consider(d); consider(-d); }
    const float around = best;
    for (float d = 1; d < COARSE; d++) { consider(around + d); consider(around - d); }
    return least < CLEARLY * straight ? hint + best * (float) M_PI / 180 : hint;
}
