// Models that a game can use as they are, for /v1/image-to-rig: one root node that centres the model, makes its largest side 1 m and turns it to
// look along -z, and a manifest that says what is in the file and which bones are arms, legs, head and tail.
#pragma once
#include "gltf.hpp"
#include "parts.hpp"

// Changes the models (the first and its LODs, as image_to_model makes them) and returns the manifest. anatomy: null if not rigged.
// heading: which way the model looks, as Anatomy::heading.
nlohmann::json make_game_assets(std::vector<Gltf> & models, const Anatomy * anatomy, float heading, const std::vector<Grip> & grips);
