// Minimal .npy reading and golden comparison (little-endian, C order).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Npy {
    std::vector<int64_t> shape;
    std::string descr;
    std::vector<char> raw;

    int64_t size() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
    template <class T> const T * as(const char * want) const {
        if (descr != want) throw std::runtime_error("npy: want " + std::string(want) + ", file has " + descr);
        return reinterpret_cast<const T *>(raw.data());
    }
    const float   * f32() const { return as<float>("<f4"); }
    const int64_t * i64() const { return as<int64_t>("<i8"); }
};

inline Npy npy_load(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy: cannot open " + path);
    unsigned char h[8];
    f.read((char *) h, 8);
    if (!f || memcmp(h, "\x93NUMPY", 6) != 0) throw std::runtime_error("npy: bad magic in " + path);
    uint32_t len = 0;
    f.read((char *) &len, h[6] == 1 ? 2 : 4);
    std::string head(len, 0);
    f.read(head.data(), len);
    if (head.find("'fortran_order': False") == std::string::npos) throw std::runtime_error("npy: fortran order in " + path);
    Npy a;
    size_t d = head.find("'descr': '") + 10;
    a.descr = head.substr(d, head.find('\'', d) - d);
    size_t p = head.find("'shape': (") + 10, e = head.find(')', p);
    while (p < e) {
        if (isdigit((unsigned char) head[p])) { size_t used; a.shape.push_back(std::stoll(head.substr(p, e - p), &used)); p += used; }
        else p++;
    }
    a.raw.resize(a.size() * std::stoi(a.descr.substr(2)));
    f.read(a.raw.data(), a.raw.size());
    if (!f) throw std::runtime_error("npy: short file " + path);
    return a;
}

struct Diff { double cos, rel_l2, max_abs, mean_abs; int64_t bad; };

// get(i) and want(i) return the i-th of n values. "bad" counts non-finite results.
template <class A, class B> Diff diff(int64_t n, A get, B want) {
    double ab = 0, aa = 0, bb = 0, dd = 0, mx = 0, sum = 0;
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        double a = get(i), b = want(i), d = std::fabs(a - b);
        if (!std::isfinite(a)) { bad++; continue; }
        ab += a * b; aa += a * a; bb += b * b; dd += d * d; sum += d;
        if (d > mx) mx = d;
    }
    return { ab / std::sqrt(aa * bb + 1e-300), std::sqrt(dd / (bb + 1e-300)), mx, sum / n, bad };
}

inline void print_diff(const char * name, const Diff & d) {
    printf("  %-16s cos %.7f  relL2 %.2e  max %.2e  mean %.2e%s\n", name, d.cos, d.rel_l2, d.max_abs, d.mean_abs,
           d.bad ? "  NON-FINITE VALUES" : "");
}
