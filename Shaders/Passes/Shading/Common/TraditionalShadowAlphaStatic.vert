#version 460
#extension GL_GOOGLE_include_directive : require

// Alpha-tested/foliage shadow caster variant: static, depth-only, keeps UV and
// material for the alpha test and wind displacement for casters, but drops the
// lit-only world/normal and foliage fade outputs Shadow.frag never reads.
#define BF_DEPTH_VERTEX 1
#define BF_STATIC_VERTEX 1
#define BF_SHADOW_ALPHA 1
#include "TraditionalVertexBody.glsl"
