// libjpeg-turbo compresses stripes side by side; restart markers, where a decoder starts afresh, join them into one picture.
// Not nvJPEG: 13.3 fails with status 6 on an RTX 5060 Ti, whatever the size.
#include "jpeg.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <jpeglib.h>

namespace {
constexpr int STRIPE = 128; // rows

struct Stripe { std::vector<uint8_t> bytes; size_t frame = 0, scan = 0; std::string error; }; // where SOF0 begins; where the scan's data begin

[[noreturn]] void fail(j_common_ptr c) {
    char text[JMSG_LENGTH_MAX];
    c->err->format_message(c, text);
    throw std::runtime_error(std::string("JPEG: ") + text);
}

Stripe encode_stripe(const uint8_t * rgb, int width, int rows, int quality) {
    jpeg_compress_struct c;
    jpeg_error_mgr errors;
    c.err = jpeg_std_error(&errors);
    errors.error_exit = fail;
    jpeg_create_compress(&c);
    unsigned char * out = nullptr;
    unsigned long n = 0;
    Stripe s;
    try {
        jpeg_mem_dest(&c, &out, &n);
        c.image_width = width; c.image_height = rows; c.input_components = 3; c.in_color_space = JCS_RGB;
        jpeg_set_defaults(&c);
        jpeg_set_quality(&c, quality, TRUE);
        for (int i = 0; i < 3; i++) c.comp_info[i].h_samp_factor = c.comp_info[i].v_samp_factor = 1;
        jpeg_start_compress(&c, TRUE);
        while (c.next_scanline < c.image_height) {
            JSAMPROW row = const_cast<uint8_t *>(rgb) + (size_t) c.next_scanline * width * 3;
            jpeg_write_scanlines(&c, &row, 1);
        }
        jpeg_finish_compress(&c);
        s.bytes.assign(out, out + n);
    } catch (const std::exception & e) { s.error = e.what(); }
    jpeg_destroy_compress(&c);
    free(out);
    for (size_t i = 2; !s.scan && i + 4 <= s.bytes.size();) { // from marker to marker
        const int marker = s.bytes[i + 1];
        const size_t length = 2 + (s.bytes[i + 2] << 8 | s.bytes[i + 3]);
        if (marker == 0xC0) s.frame = i;
        i += length;
        if (marker == 0xDA) s.scan = i;
    }
    if (s.error.empty() && (!s.frame || !s.scan)) s.error = "JPEG: unexpected layout";
    return s;
}
} // namespace

std::vector<uint8_t> encode_jpeg(const uint8_t * rgb, int width, int height, int quality) {
    const int count = (height + STRIPE - 1) / STRIPE, interval = (width + 7) / 8 * (STRIPE / 8);
    if (width < 1 || height < 1 || height > 65535 || interval > 65535) throw std::runtime_error("JPEG: unsupported size");
    std::vector<Stripe> stripes(count);
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < count; i++)
        stripes[i] = encode_stripe(rgb + (size_t) i * STRIPE * width * 3, width, std::min(STRIPE, height - i * STRIPE), quality);
    for (const Stripe & s : stripes) if (!s.error.empty()) throw std::runtime_error(s.error);

    const Stripe & first = stripes[0];
    std::vector<uint8_t> out(first.bytes.begin(), first.bytes.begin() + (long) first.frame);
    const uint8_t restart[] = { 0xFF, 0xDD, 0, 4, (uint8_t) (interval >> 8), (uint8_t) interval };
    out.insert(out.end(), restart, restart + sizeof restart);
    const size_t frame = out.size();
    out.insert(out.end(), first.bytes.begin() + (long) first.frame, first.bytes.begin() + (long) first.scan);
    out[frame + 5] = (uint8_t) (height >> 8);
    out[frame + 6] = (uint8_t) height;
    for (int i = 0; i < count; i++) {
        const std::vector<uint8_t> & b = stripes[i].bytes;
        out.insert(out.end(), b.begin() + (long) stripes[i].scan, b.end() - 2); // without the end marker
        out.push_back(0xFF);
        out.push_back(i + 1 < count ? 0xD0 + i % 8 : 0xD9);
    }
    return out;
}
