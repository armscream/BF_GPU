#version 460
#extension GL_GOOGLE_include_directive : require

// Opaque solid shadow caster variant: skips vertex attributes/UV, material
// lookup and the alpha-test fragment while keeping wind displacement so
// casters match the receivers.
#define BF_DEPTH_VERTEX 1
#define BF_STATIC_VERTEX 1
#define BF_SHADOW_SOLID 1
#include "TraditionalVertexBody.glsl"
