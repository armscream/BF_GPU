#version 460
#extension GL_GOOGLE_include_directive : require

// Soft precipitation sprite / velocity streak with a depth-aware soft fade
// against the scene depth texture. Drawn into the HDR target after geometry so
// the static post set supplies depth as a read-only sampler.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/PushConstants/FrameContextOnlyPC.glsl"

layout(push_constant) uniform PushConstants {
    FrameContextOnlyPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D precipDepth;

layout(location = 0) in vec2 inUV;
layout(location = 1) in vec4 inColor;
layout(location = 2) in float inViewDepth;
layout(location = 3) flat in float inShape;

layout(location = 0) out vec4 outColor;

void main() {
    float alpha;
    if (inShape > 0.5) {
        float radial = length(inUV);
        alpha = 1.0 - smoothstep(0.15, 1.0, radial);
        alpha *= alpha;
    } else {
        float across = 1.0 - abs(inUV.x);
        float along = 1.0 - abs(inUV.y);
        alpha = smoothstep(0.0, 0.62, across) * smoothstep(0.0, 0.28, along);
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
            soft = smoothstep(0.0, 0.45, sceneLinear - inViewDepth);
        }
    }
    alpha *= soft;
    if (alpha <= 0.001) discard;

    alpha *= inColor.a;
    outColor = vec4(inColor.rgb * alpha, alpha);
}
