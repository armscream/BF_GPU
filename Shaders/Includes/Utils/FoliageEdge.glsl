#ifndef BF_GPU_INCLUDES_UTILS_FOLIAGE_EDGE_GLSL
#define BF_GPU_INCLUDES_UTILS_FOLIAGE_EDGE_GLSL

// Fragment-only foliage card helpers. Kept out of LodFade.glsl because that
// header is also included by vertex and compute shaders, where derivatives do
// not exist.

// bf_foliage_world_dither returns a world-anchored stipple value in [0, 1).
// Anchoring the dither to the leaf card's rest position instead of the screen
// keeps the dissolve pattern attached to the card while the camera moves, so
// it does not crawl or shimmer across the foliage.
float bf_foliage_world_dither(vec3 worldPos) {
    vec3 p = fract(worldPos * 173.0 * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

// bf_foliage_fade_discard dissolves a foliage card as its fade weight falls
// below 1. The shading pass and the depth prepass apply the same test with the
// same per-vertex weight so their coverage stays in step. The anchor is the
// pre-wind world position, so wind displacement does not slide the stipple
// across the moving card.
bool bf_foliage_fade_discard(float fade, vec3 stableWorldPos) {
    if (fade >= 1.0) return false;
    return bf_foliage_world_dither(stableWorldPos) >= fade;
}

// bf_foliage_grazing_fade returns 0 only for a card viewed almost exactly
// edge-on, where it collapses to a degenerate pixel line. It is a hard cut,
// not a dithered partial dissolve: a broad stipple band around grazing cards
// is visible as partially dotted-out leaves across every clump. The geometric
// plane normal comes from position derivatives so it is independent of the
// (spherically biased) shading normal.
float bf_foliage_grazing_fade(vec3 worldPos, vec3 eyePos) {
    vec3 faceN = cross(dFdx(worldPos), dFdy(worldPos));
    vec3 viewDir = eyePos - worldPos;
    float n2 = dot(faceN, faceN);
    float v2 = dot(viewDir, viewDir);
    if (n2 < 1e-16 || v2 < 1e-10) return 1.0;
    // Compare squared facing against 0.015^2 to avoid two sqrt/normalize
    // operations per foliage fragment, including every overdrawing prepass
    // leaf fragment.
    float d = dot(faceN, viewDir);
    return d * d < 0.000225 * n2 * v2 ? 0.0 : 1.0;
}

#endif
