#version 460
#extension GL_GOOGLE_include_directive : require

// Camera-facing billboard for one compacted particle. gl_InstanceIndex was set
// by the indirect command's firstInstance to the bucket's contiguous region,
// so it indexes the instance buffer directly.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Particle.glsl"
#include "../../Includes/PushConstants/ParticlePC.glsl"

layout(push_constant) uniform PushConstants {
    ParticleDrawPC pc;
};

layout(location = 0) out vec2 outUV;
layout(location = 1) out vec4 outColour;

const vec2 PARTICLE_CORNERS[6] = vec2[6](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
);

void main() {
    outUV = vec2(0.0);
    outColour = vec4(0.0);

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    GpuParticleInstance instance = ctx.data.particleInstanceBufferAddr.data[gl_InstanceIndex];
    if (instance.positionSize.w <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    vec2 corner = PARTICLE_CORNERS[gl_VertexIndex % 6u];
    vec3 right = normalize(cam.viewInv[0].xyz);
    vec3 up = normalize(cam.viewInv[1].xyz);
    vec3 world = instance.positionSize.xyz
        + (right * corner.x + up * corner.y) * (instance.positionSize.w * 0.5);

    outUV = corner * 0.5 + 0.5;
    outColour = instance.colour;
    gl_Position = cam.viewProjVulkan * vec4(world, 1.0);
}
