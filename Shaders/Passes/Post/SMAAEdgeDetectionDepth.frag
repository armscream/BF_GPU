#version 460
#extension GL_GOOGLE_include_directive : require

// SMAA pass 1 (silhouette variant): luma edge detection plus depth-
// discontinuity edges.
//
// Colour-only SMAA misses silhouettes between surfaces with similar tones (a
// pale roof against a bright sky, dark cloth on dark ground). Folding in scene
// depth discontinuities catches those geometric outlines, so the "SMAA 1x +
// depth" preset anti-aliases the whole silhouette rather than just the
// high-contrast parts. Plain SMAA keeps the cheaper colour-only pass.
//
// SMAA stores each pixel's west (r) and north (g) edge, so the depth test
// compares the centre sample against its left and top neighbours to stay on
// that same grid: a silhouette is recorded on whichever side of the boundary
// owns the west/north edge.

#include "../../Includes/SMAA.glsl"

layout(set = 0, binding = 0) uniform sampler2D colorTex;
// Nearest-sampled scene depth at DEPTH_STENCIL_READ_ONLY_OPTIMAL.
layout(set = 0, binding = 5) uniform sampler2D depthTex;

layout(location = 0) in  vec2 outUV;
layout(location = 0) out vec4 outColor;

// Relative depth jump (with a small absolute floor for near-camera pixels where
// the nearer depth approaches zero) marks a silhouette.
bool smaa_depth_edge(float a, float b) {
    float lo = min(a, b);
    float hi = max(a, b);
    return (hi - lo) > (0.02 * lo + 0.0005);
}

void main() {
    vec2 texels = vec2(pc.param, pc.param2);

    // Colour edges. smaa_luma_edge_detection signals "no edge" with (-1,-1).
    vec2 edges = max(smaa_luma_edge_detection(colorTex, outUV, texels), vec2(0.0));

    float dC = textureLod(depthTex, outUV, 0.0).r;
    float dW = textureLod(depthTex, outUV - vec2(texels.x, 0.0), 0.0).r;
    float dN = textureLod(depthTex, outUV - vec2(0.0, texels.y), 0.0).r;
    edges.x = max(edges.x, smaa_depth_edge(dC, dW) ? 1.0 : 0.0);
    edges.y = max(edges.y, smaa_depth_edge(dC, dN) ? 1.0 : 0.0);

    if (dot(edges, vec2(1.0)) <= 0.0) {
        discard;
    }
    outColor = vec4(edges, 0.0, 1.0);
}
