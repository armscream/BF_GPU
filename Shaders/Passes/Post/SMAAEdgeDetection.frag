#version 460
#extension GL_GOOGLE_include_directive : require

// SMAA pass 1: luma edge detection. Reads the tone-mapped LDR target and writes
// (horizontal, vertical) edge flags into the RG8 edge target. Fragments with no
// edge are discarded so the target's clear value (zero) stands.

#include "../../Includes/SMAA.glsl"

layout(set = 0, binding = 0) uniform sampler2D colorTex;

layout(location = 0) in  vec2 outUV;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 texels = vec2(pc.param, pc.param2);
    vec2 edges = smaa_luma_edge_detection(colorTex, outUV, texels);
    if (edges.x < 0.0) {
        discard;
    }
    outColor = vec4(edges, 0.0, 1.0);
}
