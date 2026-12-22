// Makes the decoder's hollow shells solid by editing the corner SDF before FlexiCubes sees it: the inner wall is then never
// built, and the outer surface stays exactly what the decoder produced.
#pragma once
#include "voxel_queries.hpp"

struct FillReport {
    float threshold = 0;    // share of the sky a wall cell may see and still count as an inner wall
    float thin_before = 0;  // share of the surface that is a thin wall with air on both sides, at the strictest threshold
    float thin_after = 0;
};

// sdf: device, [257^3], negative inside. voxels: the 64^3 voxels it came from.
FillReport fill_solid(float * sdf, const std::vector<Voxel> & voxels);
