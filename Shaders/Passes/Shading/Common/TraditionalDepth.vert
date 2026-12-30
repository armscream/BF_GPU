#version 460
#extension GL_GOOGLE_include_directive : require

// Depth-only caster vertex body for the Hi-Z prepass and shadow pass: skips
// normal/tangent decode and transforms while keeping UV/material for alpha test.
#define BF_DEPTH_VERTEX 1
#include "TraditionalVertexBody.glsl"
