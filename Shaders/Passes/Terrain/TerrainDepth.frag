#version 460
#extension GL_GOOGLE_include_directive : require

// Depth-only prepass for the terrain mega mesh. Terrain.vert writes the
// clip-space position; this fragment exists only so the pipeline has a matching
// stage. The pass has no colour attachment, so it writes depth and nothing else.
//
// The result feeds the Hi-Z pyramid built before culling, letting the
// heightfield self-occlude and occlude map geometry in the same frame.
void main() {}
