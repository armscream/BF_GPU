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

layout(location = 0) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;
layout(location = 4) in vec3 inWorldPos;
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

    vec3 lumCoeff = vec3(0.2126, 0.7152, 0.0722);
    float albedoLum = clamp(dot(albedo.rgb, lumCoeff), 0.0, 1.0);
    vec3 emissive = mat.emissiveColor * mat.emissiveIntensity;
    if (mat.emissiveIntensity > 0.0 && HAS_EMISSIVE_TEX(mat)) {
        emissive *= SAMPLE_MATERIAL_TEXTURE(mat.emissiveTexture, uv).rgb;
    }
    float heat = log(1.0 + max(dot(emissive, lumCoeff), 0.0)) * 0.35;

    // Greyscale thermal mask: white = warm, black = cold. Without an authored
    // mask the base temperature still varies with albedo/roughness/metalness so
    // a plain scene is not a flat thermal cutout. The normal shading path never
    // reads this slot.
    float temp = 0.26;
    if (HAS_THERMAL_MASK_TEX(mat)) {
        temp = SAMPLE_MATERIAL_TEXTURE(mat.thermalMaskTexture, uv).r;
    } else {
        temp += albedoLum * 0.05 - mat.roughness * 0.03 + mat.metalness * 0.04;
    }

    // Solar loading: sun-facing matte/dark surfaces absorb more energy and read
    // warmer than shaded or reflective ones. Driven by the active key light so
    // night scenes cool down naturally.
    vec3 N = normalize(inNormal);
    vec3 sunDir = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
    float sunLen = length(sunDir);
    sunDir = sunLen > 1.0e-4 ? sunDir / sunLen : vec3(0.0, 1.0, 0.0);
    vec3 sunRad = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    float sunPower = sunLen > 1.0e-4 ? clamp(dot(sunRad, lumCoeff) * 0.35, 0.0, 1.5) : 0.0;
    float noonFacing = max(dot(N, sunDir), 0.0);
    float absorbed = (1.0 - 0.65 * albedoLum) * mix(1.0, 0.55, clamp(mat.roughness, 0.0, 1.0));
    // Reflective metals stay closer to ambient because they reject solar gain.
    absorbed *= 1.0 - 0.45 * clamp(mat.metalness, 0.0, 1.0);
    float solar = noonFacing * sunPower * absorbed * 0.30;
    // Upward-facing surfaces see the cold sky, downward-facing see warmer ground.
    float skyBias = clamp(N.y, -1.0, 1.0) * -0.025;

    temp += solar + skyBias + heat;
    outTemperature = vec4(clamp(temp, 0.0, 1.0), 0.0, 0.0, 1.0);
}
