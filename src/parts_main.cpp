// flito-parts: which bones of a rigged model are which, given what it is said to move with.
#include "facing.hpp"
#include "gltf.hpp"
#include "parts.hpp"
#include <fstream>
#include <iterator>
#include <optional>

int main(int argc, char ** argv) try {
    if (argc < 2) throw std::runtime_error("usage: flito-parts RIGGED.glb [facing=DEGREES] [NAME:MOTION:COUNT]...");
    std::ifstream f(argv[1], std::ios::binary);
    const std::string bytes(std::istreambuf_iterator<char>(f), {});
    const Gltf g = read_glb(bytes.data(), bytes.size());
    std::vector<Part> parts;
    std::optional<float> facing;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("facing=", 0) == 0) { facing = std::stof(a.substr(7)) * (float) M_PI / 180; continue; }
        const size_t x = a.find(':'), y = a.rfind(':');
        if (x == y) throw std::runtime_error("a part is NAME:MOTION:COUNT");
        parts.push_back({ a.substr(0, x), a.substr(x + 1, y - x - 1), std::stoi(a.substr(y + 1)) });
    }
    const std::vector<std::array<float, 3>> points = surface(g, front_of(g)).vertices;
    if (facing) { facing = mirror_heading(points, *facing); printf("mirrored: %.0f degrees\n", *facing * 180 / M_PI); }
    const Anatomy a = study(read_skeleton(g, front_of(g)), parts, points, facing ? &*facing : nullptr);
    printf("%s: %d of %d parts, score %.2f, looks %.0f degrees from the camera\n", argv[1], a.found, a.wanted, a.score, a.heading * 180 / M_PI);
    for (size_t j = 0; j < a.names.size(); j++) printf("%s%zu %s", j ? ", " : "  ", j, a.names[j].c_str());
    printf("\n");
    for (const MovingBone & m : a.moving) printf("  %-26s %-6s phase %5.2f amount %.2f hinge %5.2f %5.2f %5.2f  %s\n", a.names[m.joint].c_str(), m.motion.c_str(), m.phase, m.amount, m.hinge[0], m.hinge[1], m.hinge[2], m.part.c_str());
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
