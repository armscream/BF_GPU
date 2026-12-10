#version 460
#extension GL_GOOGLE_include_directive : require

// Edge-aware denoise for the half-res GTAO result. A 5-tap cross is weighted by
// view-depth difference and normal agreement, which keeps creases and
// silhouettes sharp while removing the slice rotation noise. No history is
// read; the pass runs every frame.
//
// The raw AO target stores the view-space normal in .gba (see GTAO.frag), so the
// normal weight costs no extra depth fetches: one depth sample per neighbour for
// the depth weight, and one rawAO sample for the AO value and normal together.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/PushConstants/GtaoPC.glsl"

layout(push_constant) uniform PushConstants {
    GtaoPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D sceneDepth;
layout(set = 0, binding = 6) uniform sampler2D rawAO;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

vec3 gtao_decode_normal(vec3 enc) {
    vec3 n = enc * 2.0 - 1.0;
    float len = length(n);
    return len > 1e-4 ? n / len : vec3(0.0, 0.0, 1.0);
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

    float centerDepth = textureLod(sceneDepth, outUV, 0.0).r;
    if (centerDepth >= 1.0) {
        return;
    }
    vec3 centerP = ReconstructViewPosition(outUV, centerDepth, cam.projVulkanInv);
    vec2 depthTexel = 1.0 / vec2(textureSize(sceneDepth, 0));

    vec4 centerRaw = textureLod(rawAO, outUV, 0.0);
    vec3 centerN = gtao_decode_normal(centerRaw.gba);

    // One AO texel is two depth texels at the half-res target.
    vec2 step = 2.0 * depthTexel;
    vec2 offsets[4] = vec2[4](
        vec2(step.x, 0.0), vec2(-step.x, 0.0),
        vec2(0.0, step.y), vec2(0.0, -step.y)
    );

    float centerAO = centerRaw.r;
    float sum = centerAO;
    float weightSum = 1.0;
    float depthScale = 1.0 / max(pc.radius * 0.05, 1e-4);

    for (int i = 0; i < 4; ++i) {
        vec2 uv = outUV + offsets[i];
        float depth = textureLod(sceneDepth, uv, 0.0).r;
        if (depth >= 1.0) continue;
        vec4 raw = textureLod(rawAO, uv, 0.0);
        vec3 p = ReconstructViewPosition(uv, depth, cam.projVulkanInv);
        vec3 n = gtao_decode_normal(raw.gba);
        float depthWeight = exp(-abs(centerP.z - p.z) * depthScale);
        float normalWeight = pow(max(dot(centerN, n), 0.0), 8.0);
        float weight = depthWeight * normalWeight;
        sum += raw.r * weight;
        weightSum += weight;
    }

    outColor = vec4(sum / max(weightSum, 1e-4), 0.0, 0.0, 1.0);
}
