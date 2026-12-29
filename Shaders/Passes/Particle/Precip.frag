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

layout(location = 0) out vec4 outColor;

void main() {
    bool splash = inShape >= 1.5;
    float alpha;
    if (splash) {
        bool puddle = inShape >= 2.5;
        float life = clamp(inShape - (puddle ? 3.0 : 2.0), 0.0, 1.0);
        float r = length(inUV);
        float ringR = mix(0.18, puddle ? 0.90 : 0.78, sqrt(life));
        float ringWidth = puddle ? 0.13 : 0.20;
        float ring = 1.0 - smoothstep(0.0, ringWidth, abs(r - ringR));
        float inner = (1.0 - smoothstep(0.0, max(ringR, 1e-3), r)) * (puddle ? 0.18 : 0.10);
        if (puddle) {
            // Standing-water ripple: a tighter second ring follows the first.
            ring += (1.0 - smoothstep(0.0, 0.10, abs(r - ringR * 0.55))) * 0.5;
        }
        alpha = (ring + inner) * (1.0 - smoothstep(0.92, 1.0, r));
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
            // Splash quads sit on the ground plane so their depth gap to the
            // surface is tiny; a tighter fade keeps them visible on the ground.
            soft = splash
                ? smoothstep(-0.02, 0.12, sceneLinear - inViewDepth)
                : smoothstep(0.0, 0.45, sceneLinear - inViewDepth);
        }
    }
    alpha *= soft;
    if (alpha <= 0.001) discard;

    alpha *= inColor.a;
    outColor = vec4(inColor.rgb * alpha, alpha);
}
