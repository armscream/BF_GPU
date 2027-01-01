#extension GL_GOOGLE_include_directive : require

#include "../../../Includes/Core.glsl"
#include "../../../Includes/Common/Visibility.glsl"
#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/Utils/LodFade.glsl"
#include "../../../Includes/Utils/FoliageEdge.glsl"
#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

// Depth-only prepass for the opaque traditional bucket. It writes the depth
// the full shading pass then tests against with LESS_OR_EQUAL and no depth
// write, so every pixel is shaded exactly once instead of once per covered
// fragment.
//
// The discard conditions must stay byte-for-byte in step with Traditional.frag:
// a texel this pass keeps but the shading pass discards would leave a depth
// value with nothing drawn behind it (and vice versa).
//
// BF_DEPTH_LEAF_MASK builds the sibling used by the Hi-Z prepass that also marks
// foliage leaf-card pixels in the full-res leaf mask target so the composite
// can skip screen-space AO on them (clump interior shadow already darkens them).

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

#ifdef BF_DEPTH_LEAF_MASK
layout(location = 0) out float outLeafMask;
#endif

layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;
layout(location = 4) in vec3 inWorldPos;
layout(location = 5) in flat uint inLodFade;
layout(location = 6) in float inHidden;
layout(location = 7) in float inFoliageFade;
layout(location = 9) flat in uint inFoliageCard;
layout(location = 10) in vec3 inFoliageAnchor;

void main() {
    if (inHidden > 0.0) discard;
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    // Must match Traditional.frag's LOD transition discard exactly: a pixel this
    // pass keeps but the shading pass drops would leave orphan depth.
    if (bf_lod_fade_discard(inLodFade, gl_FragCoord.xy)) discard;
    // Match the shading pass's foliage near-camera + grazing-angle dissolve.
    float foliageFade = inFoliageFade;
    if (inFoliageCard != 0u) {
        uint fadeCam = ctx.data.activeCameraDense;
        if (fadeCam != INVALID_INDEX) {
            vec3 fadeEye = (ctx.data.cameraBufferAddr).data[fadeCam].eye.xyz;
            foliageFade *= bf_foliage_grazing_fade(inWorldPos, fadeEye);
        }
    }
    if (bf_foliage_fade_discard(foliageFade, inFoliageAnchor)) discard;

    uint material_id = inId.y;
    // Missing material: Traditional.frag draws it opaque, so keep the depth.
    if (material_id == INVALID_INDEX) {
#ifdef BF_DEPTH_LEAF_MASK
        outLeafMask = inFoliageCard != 0u ? 1.0 : 0.0;
#endif
        return;
    }

    // Read only the fields this pass tests; opaque non-alpha materials no
    // longer pull the whole 144-byte Material record per fragment.
    MaterialBuffer materials = ctx.data.materialBufferAddr;
    uint materialFlags = materials.data[material_id].packedFlags;

    // Transparent geometry is drawn by the sorted blended pass after this one.
    if (HAS_FLAG(materialFlags, 1)) {
#ifdef BF_DEPTH_LEAF_MASK
        outLeafMask = 0.0;
#endif
        return;
    }

    // Under MSAA, opted-in alpha-tested A2C materials get per-sample depth from
    // the shading pass; a depth-only prepass cannot express coverage, so leave
    // their depth unwritten there. Opaque materials that carry the flag still
    // write prepass depth normally.
    const uint BF_SHADING_ALPHA_TO_COVERAGE = 4u;
    if ((pc.shadingFlags & BF_SHADING_ALPHA_TO_COVERAGE) != 0u &&
        HAS_FLAG(materialFlags, 3) && HAS_FLAG(materialFlags, 2)) discard;

    // Only alpha-tested materials can discard. Sampling the albedo for an
    // opaque material would be a needless bindless fetch across the whole
    // prepass, which is measurable on integrated GPUs.
    if (HAS_FLAG(materialFlags, 2)) {
        float alpha = materials.data[material_id].color.a;
        uint albedoTexture = materials.data[material_id].albedoTexture;
        if (HAS_VALID_TEXTURE(albedoTexture)) {
            alpha *= SAMPLE_MATERIAL_TEXTURE(albedoTexture, inUV * materials.data[material_id].uvScale).a;
        }
        if (alpha < 0.5) discard;
    }
#ifdef BF_DEPTH_LEAF_MASK
    outLeafMask = inFoliageCard != 0u ? 1.0 : 0.0;
#endif
}
