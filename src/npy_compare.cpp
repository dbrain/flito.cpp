// npy-compare A.npy B.npy: how far A is from the golden B. Exit 1 on a shape mismatch or non-finite values.
#include "npy.hpp"

int main(int argc, char ** argv) try {
    if (argc != 3) { fprintf(stderr, "usage: npy-compare A.npy B.npy\n"); return 2; }
    Npy a = npy_load(argv[1]), b = npy_load(argv[2]);
    if (a.shape != b.shape) { fprintf(stderr, "shapes differ\n"); return 1; }
    Diff d = diff(a.size(), [p = a.f32()](int64_t i) { return p[i]; }, [p = b.f32()](int64_t i) { return p[i]; });
    print_diff("A vs B", d);
    return d.bad != 0;
} catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 2; }
