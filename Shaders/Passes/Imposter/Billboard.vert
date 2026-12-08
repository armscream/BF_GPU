#version 460
#extension GL_GOOGLE_include_directive : require

// Camera-facing proxy quad for a model pinned to the billboard/imposter render
// mode. The host fills one instance per pinned model instance: the world-space
// bounding sphere (centre + diameter), the material base colour used when no
// proxy texture is bound, and the packed bindless texture index.
//
// The camera is resolved through the frame context exactly like Particle.vert,
// so this pass shares the shadow of the traditional geometry read.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"

struct BillboardInstance {
    vec4 centerSize; // xyz world centre, w diameter (metres)
    vec4 colour;     // fallback colour when texture == 0
    uint texture;    // packed bindless (texture low 24 bits, sampler high 8)
    uint pad[3];
};

layout(buffer_reference, std430) readonly restrict buffer BillboardBuffer {
    BillboardInstance data[];
};

layout(push_constant) uniform PushConstants {
    FrameContextBuffer frameCtx;
    BillboardBuffer instances;
    uint count;
    uint pad;
} pc;

layout(location = 0) out vec2 outUV;
layout(location = 1) out vec4 outColour;
layout(location = 2) flat out uint outTexture;

const vec2 CORNERS[6] = vec2[6](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
);

void main() {
    outUV = vec2(0.0);
    outColour = vec4(0.0);
    outTexture = 0u;
    // Off-screen sentinel for instances beyond the current count.
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    if (gl_InstanceIndex >= pc.count) return;

    FrameGlobalContext ctx = GET_FRAME_CONTEXT(pc.frameCtx);
    uint dense = GET_SPARSE_INDEX(ctx.cameraSparseMapBufferAddr, ctx.activeCameraEntity);
    if (dense == INVALID_INDEX) return;
    CameraComponent cam = GET_CAMERA(ctx.cameraBufferAddr, dense);

    BillboardInstance inst = pc.instances.data[gl_InstanceIndex];
    if (inst.centerSize.w <= 0.0) return;

    vec2 corner = CORNERS[gl_VertexIndex % 6u];
    vec3 right = normalize(cam.viewInv[0].xyz);
    vec3 up = normalize(cam.viewInv[1].xyz);
    vec3 world = inst.centerSize.xyz
        + (right * corner.x + up * corner.y) * (inst.centerSize.w * 0.5);

    outUV = corner * 0.5 + 0.5;
    outColour = inst.colour;
    outTexture = inst.texture;
    gl_Position = cam.viewProjVulkan * vec4(world, 1.0);
}
