// Models as .glb files: writing ours, reading anyone's, and adding a skeleton or animations to either.
#pragma once
#include "grip.hpp"
#include "json.hpp"
#include "model.hpp"
#include <functional>

struct Gltf { nlohmann::json doc; std::vector<uint8_t> bin; };

Gltf read_glb(const void * bytes, size_t n); // plain float32 meshes in one file; throws on compressed or external data
std::vector<uint8_t> glb_bytes(const Gltf & g);

// Which way a model looks. glTF asks for +z; the decoder makes them along +x, and game assets look along -z.
enum class Front { X, Z, MinusX, MinusZ };
Front front_of(const Gltf & g);               // as the file says, if we made it, else Z
Front front_named(const std::string & name);  // "x", "z", "-x" or "-z"

Gltf model_gltf(const LowPoly & low, const Textures & textures, Front front); // without textures: just the shape

// All triangles of the scene in the decoder's coordinates. add_skeleton wants one skin entry per vertex of this, in the same order.
Mesh surface(const Gltf & g, Front front);
bool has_skeleton(const Gltf & g);
// axes: directions of x, y and z of each bone; where they are 0, or missing, y runs along the bone.
void add_skeleton(Gltf & g, Front front, const Skeleton & skeleton, const std::vector<std::string> & names, const Skin & skin, const std::vector<std::array<std::array<float, 3>, 3>> & axes = {});
// Changes the vertices of the scene, numbered as in surface(); direction: a normal or a tangent. False, and nothing changed, if the file uses some of them twice.
using MoveVertex = std::function<std::array<float, 3>(size_t vertex, const std::array<float, 3> & p, bool direction)>;
bool move_vertices(Gltf & g, Front front, const MoveVertex & to);
Skeleton read_skeleton(const Gltf & g, Front front);
// For the skeleton that read_skeleton returns. Clips of the same name are replaced.
void add_animations(Gltf & g, Front front, const std::vector<Animation> & animations);
// An empty node with the grip's axes, below its joint. Replaces one of the same name.
void add_grip(Gltf & g, Front front, const Grip & grip);
// Only the skeleton and these clips, without any surface: the nodes keep their names and order, so the clips fit the whole model.
Gltf clips_only(const Gltf & g, const std::vector<std::string> & names);
