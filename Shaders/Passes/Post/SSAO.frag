#version 460
#extension GL_GOOGLE_include_directive : require

// Half-resolution SSAO. Reconstructs view-space positions from the scene depth
// buffer, derives the normal from neighbouring depth samples, and projects a
// hemisphere kernel. The result is a single-channel occlusion factor sampled
// by the composite (and shown directly by the AmbientOcclusion debug view).
//
// The scene depth is a *static* combined sampler (binding 3 of the post set).

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/Common/PostChain.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D sceneDepth;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

#define SSAO_SAMPLES 12
#define SSAO_BIAS 0.025

const vec3 SSAO_KERNEL[SSAO_SAMPLES] = vec3[SSAO_SAMPLES](
    vec3( 0.5381,  0.1856,  0.4319), vec3( 0.1379,  0.2486,  0.4430),
    vec3( 0.3371,  0.5679,  0.0057), vec3(-0.6999, -0.0451,  0.0019),
    vec3( 0.0689, -0.1598,  0.8547), vec3( 0.0560,  0.0069,  0.1843),
    vec3(-0.0146,  0.1402,  0.0762), vec3( 0.0100, -0.1924,  0.0344),
    vec3(-0.3577, -0.5301,  0.4358), vec3(-0.3169,  0.1063,  0.0158),
    vec3( 0.0103, -0.5869,  0.0046), vec3(-0.0897, -0.4940,  0.3287)
);

float ssao_hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    outColor = vec4(1.0);

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (ctx.data.activeCameraEntity == INVALID_INDEX) {
        return;
    }
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) {
        return;
    }
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    vec2 depthSize = vec2(textureSize(sceneDepth, 0));
    vec2 texel = 1.0 / depthSize;

    float centerDepth = texture(sceneDepth, outUV).r;
    vec3 p = ReconstructViewPosition(outUV, centerDepth, cam.projVulkanInv);

    vec3 pRight  = ReconstructViewPosition(outUV + vec2(texel.x, 0.0), texture(sceneDepth, outUV + vec2(texel.x, 0.0)).r, cam.projVulkanInv);
    vec3 pUp     = ReconstructViewPosition(outUV + vec2(0.0, texel.y), texture(sceneDepth, outUV + vec2(0.0, texel.y)).r, cam.projVulkanInv);
    vec3 n = cross(pRight - p, pUp - p);
    float nLength = length(n);
    // Flat / degenerate depth (background, silhouettes) collapses the cross
    // product; fall back to facing the camera instead of normalising zero.
    n = nLength > 1e-8 ? n / nLength : vec3(0.0, 0.0, 1.0);
    // View-space camera sits at the origin; flip the normal toward it.
    if (dot(n, -p) < 0.0) n = -n;

    if (isnan(p.x) || isnan(p.y) || isnan(p.z) ||
        isnan(n.x) || isnan(n.y) || isnan(n.z)) {
        return;
    }

    vec3 tangent = normalize(cross(n, abs(n.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
    vec3 bitangent = cross(n, tangent);

    float radius = 1.0;
    float intensity = 1.25;
    float angle = ssao_hash(outUV * depthSize) * 6.2831853;
    float cs = cos(angle);
    float sn = sin(angle);
    mat2 rotation = mat2(cs, sn, -sn, cs);

    float occlusion = 0.0;
    for (int i = 0; i < SSAO_SAMPLES; ++i) {
        vec3 k = SSAO_KERNEL[i];
        k.xy = rotation * k.xy;
        // Push the kernel toward the surface centre so samples find the local
        // crease rather than a uniform hemisphere shell.
        float scale = 0.35 + 0.65 * (float(i) / float(SSAO_SAMPLES));
        vec3 samplePos = p + (tangent * k.x + bitangent * k.y + n * k.z) * radius * scale;

        vec4 clip = cam.projVulkan * vec4(samplePos, 1.0);
        if (clip.w <= 1e-5) continue;
        vec2 suv = (clip.xy / clip.w) * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;

        float sampleDepth = texture(sceneDepth, suv).r;
        vec3 scenePos = ReconstructViewPosition(suv, sampleDepth, cam.projVulkanInv);
        if (isnan(scenePos.x) || isnan(scenePos.y) || isnan(scenePos.z)) {
            continue;
        }

        // View-space z is negative in front; geometry closer to the camera has
        // a larger z than the sample point.
        float rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(p.z - scenePos.z), 1e-4));
        if (scenePos.z >= samplePos.z + SSAO_BIAS) {
            occlusion += rangeCheck;
        }
    }

    float ao = 1.0 - (occlusion / float(SSAO_SAMPLES)) * intensity;
    outColor = vec4(clamp(ao, 0.0, 1.0), 0.0, 0.0, 1.0);
}
