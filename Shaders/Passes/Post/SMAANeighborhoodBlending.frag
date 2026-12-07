#version 460
#extension GL_GOOGLE_include_directive : require

// SMAA pass 3: neighborhood blending. Blends the LDR colour with its chosen
// neighbour using the weight target and writes the swapchain.

#include "../../Includes/SMAA.glsl"

layout(set = 0, binding = 0) uniform sampler2D colorTex;
layout(set = 0, binding = 2) uniform sampler2D blendTex;

layout(location = 0) in  vec2 outUV;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 texels = vec2(pc.param, pc.param2);
    outColor = vec4(smaa_neighborhood_blending(colorTex, blendTex, outUV, texels).rgb, 1.0);
}
