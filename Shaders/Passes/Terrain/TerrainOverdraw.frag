#version 460

// Debug terrain overdraw accumulation. The host re-draws the terrain overlay
// mesh into the additive R16_UNORM target with Terrain.vert; this fragment adds
// one fixed step per covered fragment, matching Passes/Debug/Overdraw.frag, so
// the authored terrain contributes to the viewport Overdraw view. The vertex
// stage owns the push-constant block, so the fragment declares none.

layout(location = 0) out vec4 out_colour;

// 1/32: the R16_UNORM target saturates after 32 overlapping fragments.
const float OVERDRAW_STEP = 1.0 / 32.0;

void main() {
    out_colour = vec4(OVERDRAW_STEP);
}
