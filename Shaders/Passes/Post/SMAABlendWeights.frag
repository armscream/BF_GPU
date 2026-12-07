#version 460
#extension GL_GOOGLE_include_directive : require

// SMAA pass 2: blending weight calculation. Walks the detected edges with the
// area/search LUTs and writes the per-pixel blend weights (left, top, bottom,
// right) into the RGBA weight target.

#include "../../Includes/SMAA.glsl"

layout(set = 0, binding = 1) uniform sampler2D edgesTex;
layout(set = 0, binding = 3) uniform sampler2D areaTex;
layout(set = 0, binding = 4) uniform sampler2D searchTex;

layout(location = 0) in  vec2 outUV;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 texels = vec2(pc.param, pc.param2);
    outColor = smaa_blending_weight_calculation(edgesTex, areaTex, searchTex, outUV, texels);
}
