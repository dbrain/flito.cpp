#include "image.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stb_image.h"

namespace {

// Weights of an area resize along one axis, as OpenCV's INTER_AREA: exact overlap when shrinking, linear when enlarging.
// Rounded to float32 like OpenCV's; the generator is sensitive enough for the last bits of its input to show.
struct AreaWeights {
    struct Run { int first; std::vector<double> w; };
    std::vector<Run> rows;
    AreaWeights(int src, int dst) {
        const double scale = (double) src / dst, inv = (double) dst / src;
        for (int i = 0; i < dst; i++) {
            if (scale >= 1) {
                const double a = i * scale, b = (i + 1) * scale;
                Run r { (int) std::floor(a), {} };
                for (int j = r.first; j < std::min((int) std::ceil(b), src); j++)
                    r.w.push_back((float) ((std::min(b, j + 1.0) - std::max(a, (double) j)) / scale));
                rows.push_back(std::move(r));
            } else {
                const int j = (int) std::floor(i * scale);
                float f = (float) ((i + 1) - (j + 1) * inv);
                f = f <= 0 ? 0.0f : f - std::floor(f);
                if (j + 1 > src - 1) rows.push_back({ src - 1, { (double) (1.0f - f) + (double) f } });
                else                 rows.push_back({ j, { (double) (1.0f - f), (double) f } });
            }
        }
    }
};

struct Crop { int left, top, size; double fill; };
Crop crop_of(const unsigned char * rgba, int w, int h, double fill, bool as_demo) {
    int x0 = w, x1 = -1, y0 = h, y1 = -1;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
        if (rgba[(y * (size_t) w + x) * 4 + 3] / 255.0 > 0.8) { x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); }
    if (x1 < 0) throw std::runtime_error("the image's alpha channel is empty: the object must be cut out");
    const double cx = as_demo ? w / 2.0 : (x0 + x1) / 2.0, cy = as_demo ? h / 2.0 : (y0 + y1) / 2.0;
    const double box = 2 * std::max({ std::abs(x1 - cx), std::abs(x0 - cx), std::abs(y1 - cy), std::abs(y0 - cy) });
    const int size = (int) (box / fill);
    if (size < 1) throw std::runtime_error("the object in the image is too small");
    const double pad = (size - box) * 0.5;
    return { (int) (cx - box / 2 - pad), (int) (cy - box / 2 - pad), size, fill };
}

} // namespace

std::vector<float> prepare_rgba(const Image & image, bool as_demo) {
    const unsigned char * rgba = image.rgba.data();
    const int w = image.width, h = image.height;
    const auto [left, top, size, fill] = crop_of(rgba, w, h, 0.8, as_demo);
    (void) fill;

    std::vector<double> src((size_t) size * size * 4, 0.0); // premultiplied
    for (int y = 0; y < size; y++) for (int x = 0; x < size; x++) {
        const int sx = left + x, sy = top + y;
        if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
        const unsigned char * p = rgba + (sy * (size_t) w + sx) * 4;
        double * q = &src[((size_t) y * size + x) * 4];
        const double a = p[3] / 255.0;
        for (int c = 0; c < 3; c++) q[c] = p[c] / 255.0 * a;
        q[3] = a;
    }
    const AreaWeights area(size, IMAGE_SIZE);
    std::vector<double> rows((size_t) IMAGE_SIZE * size * 4, 0.0);
    for (int i = 0; i < IMAGE_SIZE; i++) for (size_t k = 0; k < area.rows[i].w.size(); k++) {
        const double weight = area.rows[i].w[k], * s = &src[(size_t) (area.rows[i].first + k) * size * 4];
        double * d = &rows[(size_t) i * size * 4];
        for (int e = 0; e < size * 4; e++) d[e] += weight * s[e];
    }
    std::vector<float> out((size_t) 4 * IMAGE_SIZE * IMAGE_SIZE);
    for (int y = 0; y < IMAGE_SIZE; y++) for (int i = 0; i < IMAGE_SIZE; i++) {
        double p[4] = {};
        for (size_t k = 0; k < area.rows[i].w.size(); k++)
            for (int c = 0; c < 4; c++) p[c] += area.rows[i].w[k] * rows[((size_t) y * size + area.rows[i].first + k) * 4 + c];
        const double a = std::clamp(p[3], 0.0, 1.0);
        const size_t at = (size_t) y * IMAGE_SIZE + i, plane = (size_t) IMAGE_SIZE * IMAGE_SIZE;
        for (int c = 0; c < 3; c++) out[c * plane + at] = a >= 1.0 / 255.0 ? (float) std::clamp(p[c] / a, 0.0, 1.0) : 0.0f;
        out[3 * plane + at] = (float) a;
    }
    return out;
}

Photo prepare_photo(const Image & image, int most) {
    const Crop c = crop_of(image.rgba.data(), image.width, image.height, 0.8, false);
    const int k = (c.size + most - 1) / most; // whole pixels are averaged when the photo is larger than needed
    Photo p;
    p.side = c.size / k;
    p.rgba.resize((size_t) p.side * p.side * 4);
    for (int y = 0; y < p.side; y++) for (int x = 0; x < p.side; x++) {
        unsigned s[4] = {};
        for (int b = 0; b < k; b++) for (int a = 0; a < k; a++) {
            const int sx = c.left + x * k + a, sy = c.top + y * k + b;
            if (sx < 0 || sy < 0 || sx >= image.width || sy >= image.height) continue;
            const unsigned char * q = &image.rgba[(sy * (size_t) image.width + sx) * 4];
            for (int i = 0; i < 3; i++) s[i] += q[i] * q[3];
            s[3] += q[3];
        }
        uint8_t * o = &p.rgba[((size_t) y * p.side + x) * 4];
        for (int i = 0; i < 3; i++) o[i] = (uint8_t) ((s[i] / 255.0 + k * k / 2.0) / (k * k));
        o[3] = (uint8_t) ((s[3] + k * k / 2) / (k * k));
    }
    return p;
}

bool is_opaque(const Image & image) {
    for (size_t i = 3; i < image.rgba.size(); i += 4) if (image.rgba[i] != 255) return false;
    return true;
}
static Image take(unsigned char * p, int w, int h, const std::string & name) {
    if (!p) throw std::runtime_error("cannot read " + name + ": " + stbi_failure_reason());
    std::unique_ptr<unsigned char, void (*)(void *)> own(p, stbi_image_free);
    return { w, h, std::vector<unsigned char>(p, p + (size_t) w * h * 4) };
}
Image load_image(const std::string & path) {
    int w = 0, h = 0, channels = 0;
    unsigned char * p = stbi_load(path.c_str(), &w, &h, &channels, 4);
    return take(p, w, h, path);
}
void check_image(const void * bytes, size_t n) {
    int w = 0, h = 0, channels = 0;
    if (!stbi_info_from_memory((const unsigned char *) bytes, (int) n, &w, &h, &channels)) throw std::runtime_error(std::string("cannot read the image: ") + stbi_failure_reason());
    if ((int64_t) w * h > MOST_PIXELS) throw std::runtime_error("the image is " + std::to_string(w) + " x " + std::to_string(h) + ", more than " + std::to_string(MOST_PIXELS >> 20) + " megapixels");
}
Image decode_image(const void * bytes, size_t n) {
    int w = 0, h = 0, channels = 0;
    unsigned char * p = stbi_load_from_memory((const unsigned char *) bytes, (int) n, &w, &h, &channels, 4);
    return take(p, w, h, "the image");
}
