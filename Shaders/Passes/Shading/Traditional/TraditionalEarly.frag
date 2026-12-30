#version 460
#extension GL_GOOGLE_include_directive : require

// Depth-write-off opaque (depth prepass EQUAL test) and blended transparent
// pipelines: the depth test happens before the fragment shader, so occluded
// fragments never enter bf_shade_geometry. Never use this variant with depth
// writes enabled because a post-test discard must not leave depth behind.
#define BF_EARLY_FRAGMENT_TESTS 1

#include "TraditionalShade.glsl"
