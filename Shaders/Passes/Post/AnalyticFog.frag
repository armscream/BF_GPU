#version 460
#extension GL_GOOGLE_include_directive : require

// Screen-space analytic height-fog term with temporal reprojection. Runs before
// Composite for the low-tier analytic path and the froxel/analytic height-fog
// blend, writing xyz = in-scatter * (1 - transmittance), w = transmittance. The
// previous frame's result is reprojected through the stored view-projection and
// blended with a relative clamp so drifting fog noise stays stable without
// smearing when the camera cuts or the weather changes abruptly.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/PostChain.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/Weather.glsl"
#include "../../Includes/Common/CloudShadow.glsl"
#include "../../Includes/Common/HeightFog.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D analyticDepth;
layout(set = 0, binding = 8) uniform sampler2DArray analyticShadow;
layout(set = 0, binding = 14) uniform sampler2DArray analyticShadowDynamic;
// Ping-pong analytic fog targets: the shader writes the target selected by
// analyticFogTarget and samples the other as temporal history.
layout(set = 0, binding = 17) uniform sampler2D analyticFogA;
layout(set = 0, binding = 18) uniform sampler2D analyticFogB;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outFog;

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    float depth = texture(analyticDepth, outUV).r;
    vec4 current = bf_height_fog_term(
        outUV, depth, ctx, pc.param, pc.shadowCascadeBufferAddr,
        analyticShadow, analyticShadowDynamic);
    vec4 result = current;
    if (depth < 1.0 && pc.historyValid != 0u && pc.temporalWeight > 0.0 && BF_BUFFER_PRESENT(pc.fogPrevViewProjAddr)) {
        uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
        if (dense != INVALID_INDEX) {
            CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
            vec3 worldPos = ReconstructWorldPosition(outUV, depth, cam.viewProjVulkanInv);
            AnalyticFogPrevBuffer prevBuffer = pc.fogPrevViewProjAddr;
            vec4 prevClip = prevBuffer.viewProj[0] * vec4(worldPos, 1.0);
            if (abs(prevClip.w) > 1e-5) {
                vec3 prevNdc = prevClip.xyz / prevClip.w;
                vec2 prevUV = prevNdc.xy * 0.5 + 0.5;
                if (prevNdc.z >= 0.0 && prevNdc.z <= 1.0 &&
                    prevUV.x >= 0.0 && prevUV.x <= 1.0 &&
                    prevUV.y >= 0.0 && prevUV.y <= 1.0) {
                    vec4 history = pc.analyticFogTarget == 0u
                        ? texture(analyticFogB, prevUV)
                        : texture(analyticFogA, prevUV);
                    // Keep history in a relative band around the current term so
                    // disocclusions and rapid weather shifts cannot ghost; weight
                    // falls off with the remaining mismatch.
                    vec3 rgbRange = max(abs(current.rgb) * 0.5, vec3(0.01));
                    history.rgb = clamp(history.rgb, current.rgb - rgbRange, current.rgb + rgbRange);
                    history.a = clamp(history.a, current.a - 0.2, current.a + 0.2);
                    float delta = abs(history.a - current.a) * 2.0 +
                        length(history.rgb - current.rgb) / max(length(current.rgb), 0.05);
                    float weight = clamp(pc.temporalWeight, 0.0, 0.95) * exp(-delta * 1.5);
                    result = mix(current, history, weight);
                }
            }
        }
    }
    outFog = result;
}
