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

std::vector<float> resize(const std::vector<float> & x, int w, int h, int channels, const Axis & across, const Axis & down) {
    const int to_w = (int) across.first.size(), to_h = (int) down.first.size();
    std::vector<float> rows((size_t) h * to_w * channels), out((size_t) to_h * to_w * channels);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) for (int i = 0; i < to_w; i++) for (size_t k = 0; k < across.weight[i].size(); k++) for (int c = 0; c < channels; c++)
        rows[((size_t) y * to_w + i) * channels + c] += across.weight[i][k] * x[((size_t) y * w + across.first[i] + k) * channels + c];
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

// Blur fusion (Forte, 2021): the object's and the background's colours nearby, moved so that together they give the photo.
// object, background: guesses, replaced by better ones.
void separate(const std::vector<float> & photo, const std::vector<float> & mask, std::vector<float> & object, std::vector<float> & background, int w, int h, int r) {
    std::vector<float> a((size_t) w * h * 4), b(a.size()); // colour times share, share
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < w * h; i++) {
        for (int c = 0; c < 3; c++) { a[i * 4 + c] = object[i * 3 + c] * mask[i]; b[i * 4 + c] = background[i * 3 + c] * (1 - mask[i]); }
        a[i * 4 + 3] = mask[i];
        b[i * 4 + 3] = 1 - mask[i];
    }
    a = blur(a, w, h, 4, r);
    b = blur(b, w, h, 4, r);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < w * h; i++) for (int c = 0; c < 3; c++) {
        const float f = a[i * 4 + c] / (a[i * 4 + 3] + 1e-5f), g = b[i * 4 + c] / (b[i * 4 + 3] + 1e-5f), m = mask[i];
        object[i * 3 + c] = std::clamp(f + m * (photo[i * 3 + c] - m * f - (1 - m) * g), 0.0f, 1.0f);
        background[i * 3 + c] = g;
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

void cut_out(const Weights & file, Image & image) {
    const int w = image.width, h = image.height;
    std::vector<float> photo((size_t) w * h * 3);
    for (size_t i = 0; i < photo.size(); i++) photo[i] = image.rgba[i / 3 * 4 + i % 3] / 255.0f;
    const auto shrink = matte_name(file) == "ben3" ? Axis::lanczos : Axis::triangle;
    std::vector<float> in = resize(photo, w, h, 3, shrink(w, MATTE_SIZE), shrink(h, MATTE_SIZE));
    for (float & v : in) v = std::round(std::clamp(v, 0.0f, 1.0f) * 255) / 255; // both resize bytes
    const float mean[] = { 0.485f, 0.456f, 0.406f }, deviation[] = { 0.229f, 0.224f, 0.225f };
    for (size_t i = 0; i < in.size(); i++) in[i] = (in[i] - mean[i % 3]) / deviation[i % 3];
    const std::vector<float> mask = resize(matte_mask(file, in), MATTE_SIZE, MATTE_SIZE, 1, Axis::triangle(MATTE_SIZE, w), Axis::triangle(MATTE_SIZE, h));
    std::vector<float> object = photo, background = photo;
    separate(photo, mask, object, background, w, h, 90);
    separate(photo, mask, object, background, w, h, 6);
    for (size_t i = 0; i < mask.size(); i++) {
        const int a = (int) std::lround(std::clamp(mask[i], 0.0f, 1.0f) * 255);
        image.rgba[i * 4 + 3] = (unsigned char) a;
        if (a < 255) for (int c = 0; c < 3; c++) image.rgba[i * 4 + c] = (unsigned char) std::lround(object[i * 3 + c] * 255);
    }
}
