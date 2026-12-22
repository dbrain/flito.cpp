// Around the matting networks: the resizing each was trained with, and the object's own colour along its edge.
#include "matte.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

// One axis of a resize: which pixels make up each new one, and how much of each.
struct Axis {
    std::vector<int> first;
    std::vector<std::vector<float>> weight;
    // Pillow's bilinear: a triangle, as wide as a target pixel when shrinking
    static Axis triangle(int from, int to) {
        Axis r;
        const double scale = (double) from / to, reach = std::max(scale, 1.0);
        for (int i = 0; i < to; i++) {
            const double center = (i + 0.5) * scale;
            const int a = std::max(0, (int) (center - reach + 0.5)), b = std::min(from, (int) (center + reach + 0.5));
            std::vector<float> w;
            double sum = 0;
            for (int j = a; j < b; j++) { const double v = std::max(0.0, 1 - std::abs((j + 0.5 - center) / reach)); w.push_back((float) v); sum += v; }
            for (float & v : w) v = (float) (v / sum);
            r.first.push_back(a);
            r.weight.push_back(std::move(w));
        }
        return r;
    }
    // OpenCV's INTER_LANCZOS4: always the 8 pixels around, the edge repeated
    static Axis lanczos(int from, int to) {
        Axis r;
        for (int i = 0; i < to; i++) {
            const double center = (i + 0.5) * from / to - 0.5;
            const int at = (int) std::floor(center), a = std::clamp(at - 3, 0, from - 1), b = std::clamp(at + 4, 0, from - 1);
            std::vector<double> w(b - a + 1);
            double sum = 0;
            for (int j = at - 3; j <= at + 4; j++) {
                const double t = M_PI * (j - center), v = std::abs(t) < 1e-6 ? 1 : 4 * std::sin(t) * std::sin(t / 4) / (t * t);
                w[std::clamp(j, 0, from - 1) - a] += v;
                sum += v;
            }
            for (double & v : w) v /= sum;
            r.first.push_back(a);
            r.weight.push_back({ w.begin(), w.end() });
        }
        return r;
    }
};

// at(x, y, c): the value there
template <class At> std::vector<float> resize(const At & at, int h, int channels, const Axis & across, const Axis & down) {
    const int to_w = (int) across.first.size(), to_h = (int) down.first.size();
    std::vector<float> rows((size_t) h * to_w * channels), out((size_t) to_h * to_w * channels);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) for (int i = 0; i < to_w; i++) for (size_t k = 0; k < across.weight[i].size(); k++) for (int c = 0; c < channels; c++)
        rows[((size_t) y * to_w + i) * channels + c] += across.weight[i][k] * at(across.first[i] + (int) k, y, c);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < to_h; y++) for (size_t k = 0; k < down.weight[y].size(); k++) {
        const float * from = &rows[(down.first[y] + k) * to_w * channels];
        float * to = &out[(size_t) y * to_w * channels];
        for (int e = 0; e < to_w * channels; e++) to[e] += down.weight[y][k] * from[e];
    }
    return out;
}

// Mean over (2 r + 1)^2 pixels, those inside of the image
std::vector<float> blur(const std::vector<float> & x, int w, int h, int channels, int r) {
    std::vector<float> rows(x.size()), out(x.size());
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) for (int c = 0; c < channels; c++) {
        const float * from = &x[(size_t) y * w * channels + c];
        double sum = 0;
        for (int i = 0; i < std::min(r, w); i++) sum += from[i * channels];
        for (int i = 0; i < w; i++) {
            if (i + r < w) sum += from[(i + r) * channels];
            if (i - r - 1 >= 0) sum -= from[(i - r - 1) * channels];
            rows[((size_t) y * w + i) * channels + c] = (float) (sum / (std::min(i + r, w - 1) - std::max(i - r, 0) + 1));
        }
    }
    const int columns = w * channels, band = 256;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < columns; b += band) {
        const int n = std::min(band, columns - b);
        std::vector<double> sum(n);
        auto add = [&](int y, double sign) { const float * from = &rows[(size_t) y * columns + b]; for (int e = 0; e < n; e++) sum[e] += sign * from[e]; };
        for (int y = 0; y < std::min(r, h); y++) add(y, 1);
        for (int y = 0; y < h; y++) {
            if (y + r < h) add(y + r, 1);
            if (y - r - 1 >= 0) add(y - r - 1, -1);
            const double inv = 1.0 / (std::min(y + r, h - 1) - std::max(y - r, 0) + 1);
            for (int e = 0; e < n; e++) out[(size_t) y * columns + b + e] = (float) (sum[e] * inv);
        }
    }
    return out;
}

// Four values per pixel; the sums are exact enough that taking away what was added leaves nothing behind
struct Sum4 {
    double v[4] = {};
    void add(const float * p) { for (int c = 0; c < 4; c++) v[c] += p[c]; }
    void take(const float * p) { for (int c = 0; c < 4; c++) v[c] -= p[c]; }
    void store(float * p, double times) const { for (int c = 0; c < 4; c++) p[c] = (float) (v[c] * times); }
};
struct Rect { int x0, y0, x1, y1; };

// Blur fusion (Forte, 2021): the object's and the background's colours nearby, moved so that together they give the photo.
// Works on one tile with its surroundings, whose rows are `w` long.
struct EdgeTile {
    int w = 0, h = 0;
    std::vector<float> photo, mask, object, background, share, rows; // colours [3]; share: colour times how much of it there is, and that

    // object, background: guesses, replaced by better ones within `out`. That must be r away from the tile's ends, except where the image ends too.
    void separate(const Rect & out, int r) {
        for (const bool front : { true, false }) {
            const std::vector<float> & color = front ? object : background;
            for (int i = 0; i < w * h; i++) {
                const float m = front ? mask[i] : 1 - mask[i];
                for (int c = 0; c < 3; c++) share[i * 4 + c] = color[i * 3 + c] * m;
                share[i * 4 + 3] = m;
            }
            blur(out, r);
            for (int y = out.y0; y < out.y1; y++) for (int x = out.x0; x < out.x1; x++) {
                const int i = y * w + x;
                const float * s = &share[i * 4];
                if (front) for (int c = 0; c < 3; c++) object[i * 3 + c] = s[c] / (s[3] + 1e-5f);
                else for (int c = 0; c < 3; c++) {
                    const float f = object[i * 3 + c], g = s[c] / (s[3] + 1e-5f), m = mask[i];
                    object[i * 3 + c] = std::clamp(f + m * (photo[i * 3 + c] - m * f - (1 - m) * g), 0.0f, 1.0f);
                    background[i * 3 + c] = g;
                }
            }
        }
    }

private:
    // share: the mean over (2 r + 1)^2 pixels, those inside of the image
    void blur(const Rect & out, int r) {
        const int top = std::max(0, out.y0 - r), bottom = std::min(h, out.y1 + r);
        for (int y = top; y < bottom; y++) {
            const float * from = &share[(size_t) y * w * 4];
            Sum4 sum;
            for (int i = std::max(0, out.x0 - r); i < std::min(w, out.x0 + r); i++) sum.add(from + i * 4);
            for (int x = out.x0; x < out.x1; x++) {
                if (x + r < w) sum.add(from + (x + r) * 4);
                sum.store(&rows[((size_t) y * w + x) * 4], 1.0 / (std::min(x + r, w - 1) - std::max(x - r, 0) + 1));
                if (x - r >= 0) sum.take(from + (x - r) * 4);
            }
        }
        const int n = out.x1 - out.x0;
        std::vector<Sum4> sum(n);
        auto row = [&](int y) { return &rows[((size_t) y * w + out.x0) * 4]; };
        auto add = [&](const float * from) { for (int i = 0; i < n; i++) sum[i].add(from + i * 4); };
        for (int y = top; y < std::min(h, out.y0 + r); y++) add(row(y));
        for (int y = out.y0; y < out.y1; y++) {
            if (y + r < h) add(row(y + r));
            const double inv = 1.0 / (std::min(y + r, h - 1) - std::max(y - r, 0) + 1);
            for (int i = 0; i < n; i++) sum[i].store(&share[((size_t) y * w + out.x0 + i) * 4], inv);
            if (y - r >= 0) for (int i = 0; i < n; i++) sum[i].take(row(y - r) + i * 4);
        }
    }
};

// The object's own colour near its half-transparent pixels, into the image. In tiles, as only few of a large photo have any.
void clean_edges(Image & image, const std::vector<float> & mask) {
    constexpr int SIDE = 256, WIDE = 90, NARROW = 6, MARGIN = WIDE + NARROW;
    const int w = image.width, h = image.height, across = (w + SIDE - 1) / SIDE, down = (h + SIDE - 1) / SIDE;
    std::vector<std::vector<unsigned char>> made((size_t) across * down); // written only when no tile needs the photo any more
    auto area = [&](int t) { const int x = t % across * SIDE, y = t / across * SIDE; return Rect { x, y, std::min(w, x + SIDE), std::min(h, y + SIDE) }; };
    #pragma omp parallel
    {
        EdgeTile e;
        #pragma omp for schedule(dynamic)
        for (int t = 0; t < across * down; t++) {
            const Rect a = area(t);
            bool soft = false;
            for (int y = a.y0; y < a.y1 && !soft; y++) for (int x = a.x0; x < a.x1; x++) { const long v = std::lround(mask[(size_t) y * w + x] * 255); soft |= v > 0 && v < 255; }
            if (!soft) continue;
            const int left = std::max(0, a.x0 - MARGIN), top = std::max(0, a.y0 - MARGIN);
            e.w = std::min(w, a.x1 + MARGIN) - left;
            e.h = std::min(h, a.y1 + MARGIN) - top;
            const size_t n = (size_t) e.w * e.h;
            e.photo.resize(n * 3); e.mask.resize(n); e.share.resize(n * 4); e.rows.resize(n * 4);
            for (int y = 0; y < e.h; y++) for (int x = 0; x < e.w; x++) {
                const size_t from = (size_t) (top + y) * w + left + x, to = (size_t) y * e.w + x;
                for (int c = 0; c < 3; c++) e.photo[to * 3 + c] = image.rgba[from * 4 + c] / 255.0f;
                e.mask[to] = mask[from];
            }
            e.object = e.background = e.photo;
            const Rect own { a.x0 - left, a.y0 - top, a.x1 - left, a.y1 - top };
            e.separate({ std::max(0, own.x0 - NARROW), std::max(0, own.y0 - NARROW), std::min(e.w, own.x1 + NARROW), std::min(e.h, own.y1 + NARROW) }, WIDE);
            e.separate(own, NARROW);
            for (int y = own.y0; y < own.y1; y++) for (int x = own.x0; x < own.x1; x++) for (int c = 0; c < 3; c++)
                made[t].push_back((unsigned char) std::lround(e.object[((size_t) y * e.w + x) * 3 + c] * 255));
        }
        #pragma omp for schedule(dynamic)
        for (int t = 0; t < across * down; t++) if (!made[t].empty()) {
            const Rect a = area(t);
            const unsigned char * from = made[t].data();
            for (int y = a.y0; y < a.y1; y++) for (int x = a.x0; x < a.x1; x++, from += 3) {
                const size_t i = (size_t) y * w + x;
                if (std::lround(mask[i] * 255) < 255) std::copy(from, from + 3, &image.rgba[i * 4]);
            }
        }
    }
}

// The largest value within r pixels along a line, or the smallest
void reach(const float * x, float * out, int n, int r, bool largest) {
    std::vector<int> best(n); // candidates, the best first
    int head = 0, tail = 0;
    for (int i = 0, in = 0; i < n; i++) {
        for (; in < n && in <= i + r; in++) {
            while (tail > head && (largest ? x[best[tail - 1]] <= x[in] : x[best[tail - 1]] >= x[in])) tail--;
            best[tail++] = in;
        }
        while (best[head] < i - r) head++;
        out[i] = x[best[head]];
    }
}
void grow(std::vector<float> & mask, int w, int h, int r) { // shrinks it if r < 0
    const bool largest = r > 0;
    r = std::abs(r);
    std::vector<float> rows(mask.size());
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) reach(&mask[(size_t) y * w], &rows[(size_t) y * w], w, r, largest);
    constexpr int BAND = 16; // columns at once, a cache line
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < w; b += BAND) {
        const int n = std::min(BAND, w - b);
        std::vector<float> in((size_t) n * h), out(in.size());
        for (int y = 0; y < h; y++) for (int i = 0; i < n; i++) in[(size_t) i * h + y] = rows[(size_t) y * w + b + i];
        for (int i = 0; i < n; i++) reach(&in[(size_t) i * h], &out[(size_t) i * h], h, r, largest);
        for (int y = 0; y < h; y++) for (int i = 0; i < n; i++) mask[(size_t) y * w + b + i] = out[(size_t) i * h + y];
    }
}

} // namespace

std::string matte_name(const Weights & file) { return file.text("general.architecture"); }
std::vector<float> matte_mask(const Weights & file, const std::vector<float> & rgb) {
    const std::string name = matte_name(file);
    if (name != "rmbg" && name != "ben3") throw std::runtime_error("not a matting model but '" + name + "'");
    if (rgb.size() != (size_t) MATTE_SIZE * MATTE_SIZE * 3) throw std::runtime_error("matting: the image must be 1024 x 1024");
    return (name == "ben3" ? ben3_mask : rmbg_mask)(file, rgb);
}

void cut_out(const Weights & file, Image & image, const MatteOptions & o) {
    const int w = image.width, h = image.height;
    const auto shrink = matte_name(file) == "ben3" ? Axis::lanczos : Axis::triangle;
    std::vector<float> in = resize([&](int x, int y, int c) { return image.rgba[((size_t) y * w + x) * 4 + c] / 255.0f; }, h, 3, shrink(w, MATTE_SIZE), shrink(h, MATTE_SIZE));
    for (float & v : in) v = std::round(std::clamp(v, 0.0f, 1.0f) * 255) / 255; // both resize bytes
    const float mean[] = { 0.485f, 0.456f, 0.406f }, deviation[] = { 0.229f, 0.224f, 0.225f };
    for (size_t i = 0; i < in.size(); i++) in[i] = (in[i] - mean[i % 3]) / deviation[i % 3];
    const std::vector<float> small = matte_mask(file, in);
    std::vector<float> mask = resize([&](int x, int y, int) { return small[(size_t) y * MATTE_SIZE + x]; }, MATTE_SIZE, 1, Axis::triangle(MATTE_SIZE, w), Axis::triangle(MATTE_SIZE, h));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < mask.size(); i++) {
        const float v = std::clamp(mask[i], 0.0f, 1.0f);
        mask[i] = std::clamp(((o.invert ? 1 - v : v) - (1 - o.sensitivity)) / std::max(o.sensitivity, 1e-4f), 0.0f, 1.0f);
    }
    if (o.offset) grow(mask, w, h, o.offset);
    if (o.blur > 0) mask = blur(mask, w, h, 1, o.blur);
    if (o.refine && o.result != MatteOptions::Result::Mask) clean_edges(image, mask);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < mask.size(); i++) {
        unsigned char * p = &image.rgba[i * 4];
        const float m = mask[i];
        const unsigned char a = (unsigned char) std::lround(m * 255);
        if (o.result == MatteOptions::Result::Mask) for (int c = 0; c < 3; c++) p[c] = a;
        if (o.result == MatteOptions::Result::Color) for (int c = 0; c < 3; c++) p[c] = (unsigned char) std::lround(p[c] * m + o.color[c] * (1 - m));
        p[3] = o.result == MatteOptions::Result::Cutout ? a : 255;
    }
}
