#version 460
#extension GL_GOOGLE_include_directive : require

// Half-res screen-space god rays. pc.param == 0 builds a sun-visibility mask
// from the sky pixels (sun elevation/overcast/radial falloff and cloud-gap
// transmittance sampled from the baked cloud-shadow grids); pc.param == 1
// radially blurs that mask toward the screen-projected sun to produce
// crepuscular shafts. Disabled on the low tier.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/CloudShadow.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

layout(set = 0, binding = 3)  uniform sampler2D sceneDepth;
layout(set = 0, binding = 16) uniform sampler2D godrayMaskSource;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Projects the sun direction into UV; returns false when the sun is behind the
// camera plane. outFront is 1 when the sun is in front.
bool bf_godray_sun_uv(CameraComponent cam, vec3 sunDir, out vec2 sunUV) {
    vec3 sunView = (cam.view * vec4(sunDir, 0.0)).xyz;
    vec4 sunClip = cam.projVulkan * vec4(sunView, 0.0);
    if (sunClip.w <= 1e-4) {
        sunUV = vec2(0.5);
        return false;
    }
    sunUV = sunClip.xy / sunClip.w * 0.5 + 0.5;
    return true;
}

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (ctx.data.activeCameraEntity == INVALID_INDEX) {
        outColor = vec4(0.0);
        return;
    }
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) {
        outColor = vec4(0.0);
        return;
    }
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
    Bf_Atmosphere atmo = bf_atmosphere_from_ctx(ctx);
    vec2 sunUV;
    bool sunFront = bf_godray_sun_uv(cam, atmo.sunDir, sunUV);
    float aspect = max(ctx.data.screenWidth, 1.0) / max(ctx.data.screenHeight, 1.0);

    outColor = vec4(0.0);
    if (!sunFront) return;

    if (pc.param < 0.5) {
        float sunUp = smoothstep(-0.01, 0.08, atmo.sunDir.y);
        float oc = bf_atmo_overcast(atmo);
        float strength = sunUp * (1.0 - 0.92 * oc);
        if (strength <= 0.001) return;

        float radial = 1.0 - smoothstep(0.05, 1.25, length((outUV - sunUV) * vec2(aspect, 1.0)));
        if (radial <= 0.001) return;
        float depth = textureLod(sceneDepth, outUV, 0.0).r;
        if (depth < 0.999) return;

        vec2 ndc = outUV * 2.0 - 1.0;
        float px = cam.projVulkan[0][0];
        float py = cam.projVulkan[1][1];
        float ox = cam.projVulkan[2][0];
        float oy = cam.projVulkan[2][1];
        if (abs(px) < 1e-6 || abs(py) < 1e-6) return;
        vec3 viewDir = normalize(vec3((ndc.x + ox) / px, (ndc.y + oy) / py, -1.0));
        vec3 dir = normalize((cam.viewInv * vec4(viewDir, 0.0)).xyz);
        float cloudAlt = max(atmo.cloudA[0].z, 200.0);
        float t = dir.y > 0.01 ? (cloudAlt - cam.eye.y) / dir.y : 4000.0;
        vec3 cloudPoint = cam.eye.xyz + dir * clamp(t, 50.0, 12000.0);
        // The baked grid stores ground-projected cloud transmittance; map the
        // cloud point back along the sun direction to its ground texel.
        vec3 groundProbe = cloudPoint - atmo.sunDir * (cloudPoint.y / max(atmo.sunDir.y, 0.08));
        float cloudVis = bf_cloud_shadow_grid(ctx, vec3(groundProbe.x, 0.0, groundProbe.z));
        outColor = vec4(strength * radial * cloudVis, 0.0, 0.0, 1.0);
    } else {
        vec2 toSun = sunUV - outUV;
        float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
        const int SAMPLES = 24;
        const float SPAN = 0.75;
        float acc = 0.0;
        float weightSum = 0.0;
        for (int i = 0; i < SAMPLES; ++i) {
            float t = (float(i) + jitter) / float(SAMPLES) * SPAN;
            vec2 uv = outUV + toSun * t;
            float mask = textureLod(godrayMaskSource, uv, 0.0).r;
            float w = 1.0 - t;
            acc += mask * w;
            weightSum += w;
        }
        outColor = vec4(acc / max(weightSum, 1e-4), 0.0, 0.0, 1.0);
    }
}
