#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Depth-only shadow caster for terrain. Keeps the morph/weld world position and
// the fragment's bounds test input, but skips surface normals, UV and LOD
// outputs that only the lit terrain pass consumes.
#define BF_TERRAIN_SHADOW 1
#include "TerrainBody.glsl"
