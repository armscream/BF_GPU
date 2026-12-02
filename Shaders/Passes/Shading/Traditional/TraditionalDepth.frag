#version 460
#extension GL_GOOGLE_include_directive : require

#include "../../../Includes/Core.glsl"
#include "../../../Includes/Common/Visibility.glsl"
#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

// Depth-only prepass for the opaque traditional bucket. It writes the depth
// the full shading pass then tests against with LESS_OR_EQUAL and no depth
// write, so every pixel is shaded exactly once instead of once per covered
// fragment.
//
// The discard conditions must stay byte-for-byte in step with Traditional.frag:
// a texel this pass keeps but the shading pass discards would leave a depth
// value with nothing drawn behind it (and vice versa).

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;

void main() {
    uint material_id = inId.y;
    // Missing material: Traditional.frag draws it opaque, so keep the depth.
    if (material_id == INVALID_INDEX) return;

    FrameGlobalContext ctx = GET_FRAME_CONTEXT(pc.frameGlobalContextBufferAddr);
    Material mat = GET_MATERIAL(ctx.materialBufferAddr, material_id);

    // Transparent geometry is drawn by the sorted blended pass after this one.
    if (IS_TRANSPARENT(mat)) return;

    float alpha = mat.color.a;
    if (HAS_ALBEDO_TEX(mat)) {
        alpha *= SAMPLE_MATERIAL_TEXTURE(mat.albedoTexture, inUV * mat.uvScale).a;
    }
    if (IS_ALPHA_TESTED(mat) && alpha < 0.5) discard;
}
