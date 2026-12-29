#version 460
#extension GL_GOOGLE_include_directive : require

// Soft precipitation sprite / velocity streak with a depth-aware soft fade
// against the scene depth texture. Drawn into the HDR target after geometry so
// the static post set supplies depth as a read-only sampler.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"

layout(push_constant) uniform PushConstants {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint mode;
    uint pad;
} pc;

layout(set = 0, binding = 3) uniform sampler2D precipDepth;

layout(location = 0) in vec2 inUV;
layout(location = 1) in vec4 inColor;
layout(location = 2) in float inViewDepth;
layout(location = 3) flat in float inShape;
layout(location = 4) flat in float inSeed;

layout(location = 0) out vec4 outColor;

float precip_hash1(float x) {
    return fract(sin(x * 12.9898) * 43758.5453);
}

void main() {
    bool splash = inShape >= 1.5;
    float alpha;
    if (inShape >= 4.0) {
        // Upward impact splash: a short crown spout with droplets arcing out of
        // the hit point. The billboard faces the camera and is anchored at the
        // world-space landing site.
        bool puddle = inShape >= 6.0;
        float life = clamp(inShape - (puddle ? 6.0 : 4.0), 0.0, 1.0);
        float x = inUV.x * 0.5;
        float y = inUV.y * 0.5 + 0.5;
        float scale = puddle ? 1.25 : 1.0;
        float drops = 0.0;
        for (int j = 0; j < 5; ++j) {
            float sj = float(j);
            float h1 = precip_hash1(sj * 17.31 + inSeed * 91.7);
            float h2 = precip_hash1(sj * 7.13 + inSeed * 53.1 + 3.1);
            float h3 = precip_hash1(sj * 3.71 + inSeed * 29.7 + 9.7);
            float launch = 0.22 * h1;
            float t = clamp((life - launch) / max(1.0 - launch, 1e-3), 0.0, 1.0);
            float rise = mix(0.55, 1.0, h2);
            float py = max((rise * t - 0.55 * t * t) * 0.78 * scale, 0.0);
            float px = (h3 * 2.0 - 1.0) * (0.10 + 0.42 * t) * scale;
            float radius = mix(0.10, 0.024, t) * (puddle ? 1.35 : 1.0);
            vec2 d = vec2(x - px, y - py);
            drops = max(drops, 1.0 - smoothstep(radius * 0.45, radius, length(d)));
        }
        float crownW = mix(0.025, 0.12, life) * scale;
        float crownH = mix(0.10, 0.42, sqrt(life)) * scale;
        float crown = (1.0 - smoothstep(0.0, crownW, abs(x))) *
                      (1.0 - smoothstep(crownH * 0.55, crownH, y));
        alpha = clamp(max(drops, crown * 0.75), 0.0, 1.0);
    } else if (splash) {
        // Puddle ripple: thin concentric rings expanding across standing water.
        float life = clamp(inShape - 2.0, 0.0, 1.0);
        float r = length(inUV);
        float ringR = mix(0.08, 0.92, sqrt(life));
        float ringW = mix(0.10, 0.045, life);
        float ring = 1.0 - smoothstep(0.0, ringW, abs(r - ringR));
        float ripple = (1.0 - smoothstep(0.0, ringW * 0.8, abs(r - ringR * 0.55))) * 0.45;
        alpha = max(ring, ripple) * (1.0 - smoothstep(0.90, 1.0, r)) * (1.0 - 0.55 * life);
    } else if (inShape > 0.5) {
        float radial = length(inUV);
        alpha = 1.0 - smoothstep(0.15, 1.0, radial);
        alpha *= alpha;
    } else {
        float across = 1.0 - abs(inUV.x);
        float along = 1.0 - abs(inUV.y);
        alpha = smoothstep(0.0, 0.70, across) * smoothstep(0.0, 0.45, along);
    }
    if (alpha <= 0.001) discard;

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    float soft = 1.0;
    if (dense != INVALID_INDEX) {
        CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
        vec2 screen = vec2(max(ctx.data.screenWidth, 1.0), max(ctx.data.screenHeight, 1.0));
        float sceneRaw = texture(precipDepth, gl_FragCoord.xy / screen).r;
        if (sceneRaw < 1.0) {
            float sceneLinear = ConvertDepthToLinear(sceneRaw, cam.params.x, cam.params.y);
            // Splashes sit just above the ground/water plane; only reject a
            // meaningful depth penetration behind terrain so the near-ground
            // rings and low droplets stay visible.
            soft = splash
                ? smoothstep(-0.06, 0.0, sceneLinear - inViewDepth)
                : smoothstep(0.0, 0.45, sceneLinear - inViewDepth);
        }
    }
    alpha *= soft;
    if (alpha <= 0.001) discard;

    alpha *= inColor.a;
    outColor = vec4(inColor.rgb * alpha, alpha);
}
