// Plain GLB: positions and faces. glTF is y up, so (x, y, z) is stored as (x, z, -y).
#pragma once
#include "mesh_decoder.hpp"
#include <string>
void write_glb(const std::string & path, const Mesh & mesh);
