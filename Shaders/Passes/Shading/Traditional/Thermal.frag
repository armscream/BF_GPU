#version 460
#extension GL_GOOGLE_include_directive : require

// Dedicated temperature G-buffer pass. The vertex stage is Traditional.vert, so
// this shares meshes, transforms, skinning and the opaque draw commands. Until
// materials carry an authored thermal signature, emissive surfaces read hot and
// cool matte/dark surfaces read near ambient. The output is normalised 0..1.

#include "../../../Includes/Core.glsl"
#include "../../../Includes/Common/Visibility.glsl"
#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/Utils/LodFade.glsl"
#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;
layout(location = 5) in flat uint inLodFade;
layout(location = 6) in float inHidden;

layout(location = 0) out vec4 outTemperature;

void main() {
    if (inHidden > 0.0) discard;
    if (bf_lod_fade_discard(inLodFade, gl_FragCoord.xy)) discard;

    uint material_id = inId.y;
    if (material_id == INVALID_INDEX) {
        outTemperature = vec4(0.30, 0.0, 0.0, 1.0);
        return;
    }

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    Material mat = GET_MATERIAL(ctx.data.materialBufferAddr, material_id);
    if (IS_TRANSPARENT(mat)) discard;

    vec2 uv = inUV * mat.uvScale;
    vec4 albedo = mat.color;
    if (HAS_ALBEDO_TEX(mat)) {
        albedo *= SAMPLE_MATERIAL_TEXTURE(mat.albedoTexture, uv);
    }
    if (IS_ALPHA_TESTED(mat) && albedo.a < 0.5) discard;

    float lum = dot(albedo.rgb, vec3(0.2126, 0.7152, 0.0722));
    vec3 emissive = mat.emissiveColor * mat.emissiveIntensity;
    if (mat.emissiveIntensity > 0.0 && HAS_EMISSIVE_TEX(mat)) {
        emissive *= SAMPLE_MATERIAL_TEXTURE(mat.emissiveTexture, uv).rgb;
    }
    float heat = log(1.0 + max(dot(emissive, vec3(0.2126, 0.7152, 0.0722)), 0.0)) * 0.35;

    // Greyscale thermal mask: white = warm, black = cold. Materials without a
    // mask still vary slightly with albedo/roughness so a plain scene is not a
    // flat thermal cutout. The normal shading path never reads this slot.
    float temp = 0.30;
    if (HAS_THERMAL_MASK_TEX(mat)) {
        temp = SAMPLE_MATERIAL_TEXTURE(mat.thermalMaskTexture, uv).r;
    } else {
        temp += lum * 0.06 - mat.roughness * 0.03 + mat.metalness * 0.02;
    }
    temp += heat;
    outTemperature = vec4(clamp(temp, 0.0, 1.0), 0.0, 0.0, 1.0);
}
