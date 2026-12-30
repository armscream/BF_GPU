#ifndef BF_GPU_INCLUDES_UTILS_FOLIAGE_EDGE_GLSL
#define BF_GPU_INCLUDES_UTILS_FOLIAGE_EDGE_GLSL

// Fragment-only foliage card helpers. Kept out of LodFade.glsl because that
// header is also included by vertex and compute shaders, where derivatives do
// not exist.

// bf_foliage_world_dither returns a world-anchored stipple value in [0, 1).
// Anchoring the dither to the shaded surface instead of the screen keeps the
// dissolve pattern attached to the leaf card while the camera moves, so it does
// not crawl or shimmer across the foliage.
float bf_foliage_world_dither(vec3 worldPos) {
    vec3 p = fract(worldPos * 173.0 * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

// bf_foliage_fade_discard dissolves a foliage card as its fade weight falls
// below 1. The shading pass and the depth prepass apply the same test with the
// same per-vertex weight so their coverage stays in step. World-anchored
// stippling avoids the screen-space shimmer a camera-fixed pattern produces.
bool bf_foliage_fade_discard(float fade, vec3 worldPos) {
    if (fade >= 1.0) return false;
    return bf_foliage_world_dither(worldPos) >= fade;
}

// bf_foliage_grazing_fade returns 0 only for a card viewed almost exactly
// edge-on, where it collapses to a degenerate pixel line. It is a hard cut,
// not a dithered partial dissolve: a broad stipple band around grazing cards
// is visible as partially dotted-out leaves across every clump. The geometric
// plane normal comes from position derivatives so it is independent of the
// (spherically biased) shading normal.
float bf_foliage_grazing_fade(vec3 worldPos, vec3 eyePos) {
    vec3 faceN = cross(dFdx(worldPos), dFdy(worldPos));
    float nLen = length(faceN);
    vec3 viewDir = eyePos - worldPos;
    float vLen = length(viewDir);
    if (nLen < 1e-8 || vLen < 1e-5) return 1.0;
    float facing = abs(dot(faceN / nLen, viewDir / vLen));
    return facing < 0.015 ? 0.0 : 1.0;
}

#endif
