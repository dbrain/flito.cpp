// PNG with every row filtered and compressed in parallel: strips that each continue the same zlib stream, as pigz does it.
#include "image.hpp"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <zlib.h>

namespace {

void put32(std::vector<uint8_t> & out, uint32_t v) { for (int s = 24; s >= 0; s -= 8) out.push_back((uint8_t) (v >> s)); }
std::vector<uint8_t> chunk(const char * type, const std::vector<uint8_t> & data) {
    std::vector<uint8_t> out;
    out.reserve(data.size() + 12);
    put32(out, (uint32_t) data.size());
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    put32(out, (uint32_t) crc32_z(0, out.data() + 4, data.size() + 4));
    return out;
}

// The filter whose output is nearest to zero, as libpng chooses
void filter_row(const uint8_t * row, const uint8_t * above, int bytes, int channels, uint8_t * out) {
    std::vector<uint8_t> tried(bytes);
    long best = LONG_MAX;
    for (int f = 0; f < 5; f++) {
        long sum = 0;
        for (int i = 0; i < bytes; i++) {
            const int a = i >= channels ? row[i - channels] : 0, b = above ? above[i] : 0, c = above && i >= channels ? above[i - channels] : 0;
            int guess = 0;
            if (f == 1) guess = a;
            else if (f == 2) guess = b;
            else if (f == 3) guess = (a + b) / 2;
            else if (f == 4) {
                const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
                guess = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
            }
            tried[i] = (uint8_t) (row[i] - guess);
            sum += std::abs((int8_t) tried[i]);
        }
        if (sum < best) { best = sum; out[0] = (uint8_t) f; std::copy(tried.begin(), tried.end(), out + 1); }
    }
}

} // namespace

std::vector<uint8_t> encode_png(const Image & image, int channels) {
    const int w = image.width, h = image.height, bytes = w * channels;
    const size_t line = (size_t) bytes + 1;
    if (w <= 0 || h <= 0) throw std::runtime_error("cannot write an empty PNG");
    std::vector<uint8_t> raw(line * h);
    #pragma omp parallel
    {
        std::vector<uint8_t> row(bytes), above(bytes);
        auto pack = [&](int y, std::vector<uint8_t> & to) {
            const uint8_t * from = &image.rgba[(size_t) y * w * 4];
            for (int x = 0; x < w; x++) for (int c = 0; c < channels; c++) to[(size_t) x * channels + c] = from[(size_t) x * 4 + c];
        };
        #pragma omp for schedule(static)
        for (int y = 0; y < h; y++) {
            pack(y, row);
            if (y) pack(y - 1, above);
            filter_row(row.data(), y ? above.data() : nullptr, bytes, channels, &raw[y * line]);
        }
    }
    constexpr size_t STRIP = 1 << 19, WINDOW = 1 << 15;
    const int strips = (int) ((raw.size() + STRIP - 1) / STRIP);
    std::vector<std::vector<uint8_t>> packed(strips);
    std::vector<uLong> sums(strips);
    bool ok = true;
    #pragma omp parallel for schedule(dynamic) reduction(&& : ok)
    for (int s = 0; s < strips; s++) {
        const size_t from = s * STRIP, n = std::min(STRIP, raw.size() - from);
        sums[s] = adler32_z(1, &raw[from], n);
        z_stream z {};
        if (deflateInit2(&z, 3, Z_DEFLATED, -15, 9, Z_FILTERED) != Z_OK) { ok = false; continue; }
        if (s) deflateSetDictionary(&z, &raw[from - WINDOW], WINDOW);
        std::vector<uint8_t> data(deflateBound(&z, (uLong) n) + 16 + 6);
        size_t head = 0;
        if (!s) { data[0] = 0x78; data[1] = 0x5e; head = 2; }
        z.next_in = &raw[from]; z.avail_in = (uInt) n;
        z.next_out = &data[head]; z.avail_out = (uInt) (data.size() - head);
        const bool last = s == strips - 1;
        ok = deflate(&z, last ? Z_FINISH : Z_SYNC_FLUSH) == (last ? Z_STREAM_END : Z_OK) && z.avail_in == 0 && ok;
        data.resize(head + z.total_out);
        deflateEnd(&z);
        packed[s] = std::move(data);
    }
    if (!ok) throw std::runtime_error("cannot write the PNG");
    uLong sum = sums[0];
    for (int s = 1; s < strips; s++) sum = adler32_combine(sum, sums[s], (z_off_t) std::min(STRIP, raw.size() - s * STRIP));
    put32(packed.back(), (uint32_t) sum);
    raw = {};
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < strips; s++) packed[s] = chunk("IDAT", packed[s]);
    std::vector<uint8_t> out = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' }, header;
    put32(header, (uint32_t) w);
    put32(header, (uint32_t) h);
    for (int v : { 8, channels == 1 ? 0 : channels == 3 ? 2 : 6, 0, 0, 0 }) header.push_back((uint8_t) v);
    auto add = [&](const std::vector<uint8_t> & c) { out.insert(out.end(), c.begin(), c.end()); };
    size_t total = 64;
    for (const auto & p : packed) total += p.size();
    out.reserve(total);
    add(chunk("IHDR", header));
    for (const auto & p : packed) add(p);
    add(chunk("IEND", {}));
    return out;
}
