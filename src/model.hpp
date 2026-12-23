// The finished, game-ready model: low-poly, unwrapped, with colour and normal textures.
#pragma once
#include "image.hpp"
#include "mesh_decoder.hpp"
#include "splats.hpp"
#include <string>

// Vertices are split along texture seams. Coordinates are the decoder's (z up, the photo looks along -x).
struct LowPoly {
    std::vector<std::array<float, 3>> position, normal;
    std::vector<std::array<float, 4>> tangent;  // glTF convention, w = handedness
    std::vector<std::array<float, 2>> uv;       // [0, 1], v down
    std::vector<std::array<int32_t, 3>> faces;
    std::vector<int32_t> of;                    // which vertex of the simplified mesh each one is
    size_t vertices = 0;                        // before splitting
    size_t open_edges = 0;                      // of the simplified mesh, 0 when it stayed closed
    int charts = 0;
    float atlas_used = 0;                       // share of the texture that ends up on the model
};

Mesh simplify(const Mesh & mesh, int faces); // to about that many triangles
LowPoly unwrap(const Mesh & simplified, int atlas); // for a square atlas of 'atlas' texels
LowPoly unwrapped(const Mesh & simplified);         // no texture coordinates, for a model that gets no textures

struct TextureOptions {
    int  atlas = 2048;
    bool photo = true;   // project the photo where it sees the model
    bool normals = true; // bake a normal map from the full mesh
};
struct TextureReport {
    float overlap = 0, distance = 0, scale = 0; // fitted camera: IoU of the silhouettes, distance, scale of the photo
    float photo_share = 0;                      // share of the surface that shows the photo
    float color_error_before = 0, color_error = 0; // mean difference splats - photo, before and after matching, 0..255
};
struct Textures { std::vector<uint8_t> color, normal; }; // JPEG files, atlas x atlas

Textures bake_textures(const Mesh & full, const LowPoly & low, const SplatColors & splats, const Photo & photo,
                       const TextureOptions & options, TextureReport * report = nullptr);

// Joints in the decoder's coordinates; a root is its own parent. Parents come before their children.
struct Skeleton { std::vector<std::array<float, 3>> joints; std::vector<int> parents; };
// Rotations are what each bone does on top of its rest pose, relative to its parent, in axes that do not turn with the
// bones; decoder's coordinates. The root also moves.
struct Animation {
    std::string name;
    float fps = 30;
    int frames = 0;
    std::vector<std::array<float, 3>> root;     // [frames], where the root is
    std::vector<std::array<float, 4>> rotation; // [frames][joints], x y z w
    bool partial = false; // only for the joints it turns, to be laid over another clip
    bool still = false;   // hardly moves, however often it was tried
};
struct Skin { std::vector<std::array<uint16_t, 4>> joints; std::vector<std::array<float, 4>> weights; }; // per vertex, heaviest first

void write_file(const std::string & path, const std::vector<uint8_t> & bytes);
