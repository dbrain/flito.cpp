// Models as .glb files: writing ours, reading anyone's, and adding a skeleton or animations to either.
#pragma once
#include "grip.hpp"
#include "json.hpp"
#include "model.hpp"

struct Gltf { nlohmann::json doc; std::vector<uint8_t> bin; };

Gltf read_glb(const void * bytes, size_t n); // plain float32 meshes in one file; throws on compressed or external data
std::vector<uint8_t> glb_bytes(const Gltf & g);
Gltf model_gltf(const LowPoly & low, const Textures & textures); // without textures: just the shape

// Which way a model looks. Ours look along +x, those for Paperworld along -z, and glTF asks for +z.
enum class Front { X, Z, MinusX, MinusZ };
Front front_of(const Gltf & g);               // as the file says, if we made it, else Z
Front front_named(const std::string & name);  // "x", "z", "-x" or "-z"

// All triangles of the scene in the decoder's coordinates. add_skeleton wants one skin entry per vertex of this, in the same order.
Mesh surface(const Gltf & g, Front front);
bool has_skeleton(const Gltf & g);
void add_skeleton(Gltf & g, Front front, const Skeleton & skeleton, const std::vector<std::string> & names, const Skin & skin);
Skeleton read_skeleton(const Gltf & g, Front front);
// For the skeleton that read_skeleton returns. Clips of the same name are replaced.
void add_animations(Gltf & g, Front front, const std::vector<Animation> & animations);
// An empty node with the grip's axes, below its joint. Replaces one of the same name.
void add_grip(Gltf & g, Front front, const Grip & grip);
// Only the skeleton and these clips, without any surface: the nodes keep their names and order, so the clips fit the whole model.
Gltf clips_only(const Gltf & g, const std::vector<std::string> & names);
