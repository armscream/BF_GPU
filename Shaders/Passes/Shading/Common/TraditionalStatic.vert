#version 460
#extension GL_GOOGLE_include_directive : require
// Static-geometry variant: compiles out the skinning and animation paths so the
// per-vertex register footprint and dependent-load chain stay small. Selected
// at draw time when the frame has no skinned or animated instances.
#define BF_STATIC_VERTEX 1
#include "TraditionalVertexBody.glsl"
