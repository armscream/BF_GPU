#version 460
#extension GL_GOOGLE_include_directive : require

// Depth-write-off terrain surface for the Hi-Z prepass reuse path: the depth
// prepass already wrote the terrain depth, so shading tests it with early
// fragment tests and does not write depth. Bounds/opacity discards are safe
// because they cannot leave depth behind.
#define BF_TERRAIN_EARLY_FRAGMENT_TESTS 1
#include "TerrainShade.glsl"
