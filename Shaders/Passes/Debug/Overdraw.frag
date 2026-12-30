#version 460
#extension GL_GOOGLE_include_directive : require

// Debug overdraw accumulation. The host re-records the traditional geometry
// draws into an additive R16_UNORM target with this minimal fragment shader;
// each shaded fragment adds one fixed step, and the composite maps the
// accumulated value through a heat ramp. Depth-aware replays bind the scene
// depth so occluded fragments rejected before shading do not contribute.
//
// The vertex stage is the regular Traditional.vert, so the push-constant
// block is the shared TraditionalMeshletPassPC even though only the vertex
// stage consumes it.

#include "../../Includes/Core.glsl"
#include "../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

layout(early_fragment_tests) in;
layout(location = 0) out vec4 outColor;

// 1/32: the R16_UNORM target saturates after 32 overlapping fragments.
const float OVERDRAW_STEP = 1.0 / 32.0;

void main() {
    outColor = vec4(OVERDRAW_STEP);
}
