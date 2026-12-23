// Which way a model looks, for those without a face or legs to tell by.
#pragma once
#include <array>
#include <vector>

// Most things that travel are mirror images left and right, so the plane that mirrors the surface best runs from front to back.
// hint: about where it looks, as Anatomy::heading; the result is within SEARCH of it, and the hint itself if no plane is clearly better.
float mirror_heading(const std::vector<std::array<float, 3>> & surface, float hint);
