#version 460
#extension GL_GOOGLE_include_directive : require

// Static depth-only caster variant: no skinning/animation and no normal or
// tangent work. Used for the depth prepass when the frame has no skinned models.
#define BF_DEPTH_VERTEX 1
#define BF_STATIC_VERTEX 1
#include "TraditionalVertexBody.glsl"
