#version 460
#extension GL_GOOGLE_include_directive : require

// Edge-aware denoise for the half-res GTAO result. A 5x5 weighted kernel keeps
// creases and silhouettes sharp while removing the slice rotation noise; the
// wider support matters now that the slice rotation is world-anchored and a
// single pixel's noise no longer averages out over camera motion. No history
// is read; the pass runs every frame.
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

// Nearest depth belongs to a texel centre; reconstruct at that centre so the
// plane-offset weight uses positions that match the sampled texels.
vec2 gtao_depth_uv(vec2 uv, vec2 size) {
    return clamp((floor(uv * size) + 0.5) / size, 0.5 / size, 1.0 - 0.5 / size);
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
    vec2 centerUV = gtao_depth_uv(outUV, depthSize);
    float centerDepth = textureLod(sceneDepth, centerUV, 0.0).r;
    if (centerDepth >= 1.0) {
        return;
    }
    vec3 centerP = ReconstructViewPosition(centerUV, centerDepth, cam.projVulkanInv);
    vec2 depthTexel = 1.0 / depthSize;

    vec4 centerRaw = textureLod(rawAO, outUV, 0.0);
    vec3 centerN = gtao_decode_normal(centerRaw.gba);

    // One AO texel is two depth texels at the half-res target.
    vec2 step = 2.0 * depthTexel;

    float centerAO = centerRaw.r;
    float sum = centerAO;
    float weightSum = 1.0;
    float depthScale = 1.0 / max(pc.radius * 0.05, 1e-4);

    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            if (x == 0 && y == 0) continue;
            float r2 = float(x * x + y * y);
            vec2 uv = outUV + vec2(float(x), float(y)) * step;
            vec2 duv = gtao_depth_uv(uv, depthSize);
            float depth = textureLod(sceneDepth, duv, 0.0).r;
            if (depth >= 1.0) continue;
            vec4 raw = textureLod(rawAO, clamp(uv, vec2(0.0), vec2(1.0)), 0.0);
            vec3 p = ReconstructViewPosition(duv, depth, cam.projVulkanInv);
            vec3 n = gtao_decode_normal(raw.gba);
            // Weight by the distance out of the centre tangent plane, not the raw
            // view-space z delta: on a sloped or distant surface neighbouring pixels
            // have a large z delta even though they lie on the same plane. The raw
            // delta made the weight zero at distance, which skipped the denoise and
            // left the half-res slice-rotation noise as a lattice over the terrain.
            float planeOffset = dot(centerN, centerP - p);
            float depthWeight = exp(-abs(planeOffset) * depthScale);
            float normalWeight = pow(max(dot(centerN, n), 0.0), 8.0);
            float spatialWeight = exp(-r2 * 0.22);
            float weight = depthWeight * normalWeight * spatialWeight;
            sum += raw.r * weight;
            weightSum += weight;
        }
    }

    outColor = vec4(sum / max(weightSum, 1e-4), 0.0, 0.0, 1.0);
}
