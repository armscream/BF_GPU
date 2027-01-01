#version 460
#extension GL_GOOGLE_include_directive : require

// Depth-only fragment stage for the directional shadow pass. The vertex work
// (including the light-space position) lives in Traditional.vert.
//
// Alpha-tested and blended materials must not cast an opaque shadow: the
// glazing would otherwise put the whole lobby behind a solid silhouette. The
// vertex stage already emits the material id and UV, so the test can reuse the
// same base-colour alpha the shading pass uses.

#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;
layout(location = 5) in flat uint inLodFade;
layout(location = 6) in float inHidden;

void main() {
    if (inHidden > 0.0) discard;
    // Camera-LOD crossfade: draw one side of the pair in the shadow map instead
    // of the union of both levels. A screen-door pattern in light space would
    // punch holes in the shadow, while drawing both leaves a double-density
    // shadow that pops when the band is entered or left. Keep the fine level for
    // the first half of the band and the coarse level for the second.
    uint lodThreshold = inLodFade & 0xFFu;
    if (lodThreshold != 0u) {
        bool coarse = (inLodFade & (1u << 31u)) != 0u;
        if (coarse != (lodThreshold >= 128u)) discard;
    }
    uint material_id = inId.y;
    if (material_id == INVALID_INDEX) return;

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    Material mat = GET_MATERIAL(ctx.data.materialBufferAddr, material_id);
    if (!IS_ALPHA_TESTED(mat) && !IS_TRANSPARENT(mat)) return;

    vec2 uv = inUV * mat.uvScale;
    float alpha = mat.color.a;
    if (HAS_ALBEDO_TEX(mat)) {
        // Coarser coverage mip cuts leaf shadow alpha bandwidth; the mip chain
        // is coverage-preserving so the silhouette stays close to the main pass.
        if (pc.shadowAlphaLod > 0.0) {
            alpha *= SAMPLE_MATERIAL_TEXTURE_LOD(mat.albedoTexture, uv, pc.shadowAlphaLod).a;
        } else {
            alpha *= SAMPLE_MATERIAL_TEXTURE(mat.albedoTexture, uv).a;
        }
    }
    if (alpha < 0.5) discard;
}
