#version 460
#extension GL_GOOGLE_include_directive : require

// Deterministic 3x3 spatial filter for the screen-space sun contact-shadow
// march. Weights neighbours by reconstructed view-depth agreement so contact
// edges stay crisp while the fixed-step march's banding is smoothed. No history
// is read; the pass runs every frame when contact shadows are enabled.
//
// The raw march result is bound at the post set's previously unused slot 18
// (see post_chain_write_sets); the filtered result is written to the target
// sampled by the traditional shading pass.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/PushConstants/SunContactPC.glsl"

layout(push_constant) uniform PushConstants {
    SunContactPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D sceneDepth;
layout(set = 0, binding = 18) uniform sampler2D rawContact;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

vec2 sun_contact_uv(vec2 uv, vec2 size) {
    return clamp((floor(uv * size) + 0.5) / size, 0.5 / size, 1.0 - 0.5 / size);
}

void main() {
    outColor = vec4(1.0);

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (ctx.data.activeCameraEntity == INVALID_INDEX) {
        return;
    }
    uint dense = ctx.data.activeCameraDense;
    if (dense == INVALID_INDEX) {
        return;
    }
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    vec2 size = vec2(textureSize(sceneDepth, 0));
    vec2 texel = 1.0 / size;
    vec2 centerUV = sun_contact_uv(outUV, size);
    float centerDepth = textureLod(sceneDepth, centerUV, 0.0).r;
    if (centerDepth >= 1.0) {
        return;
    }
    vec3 centerP = ReconstructViewPosition(centerUV, centerDepth, cam.projVulkanInv);

    // Fixed sensitivity: a 10 cm view-depth jump halves a neighbour's weight,
    // so silhouettes keep their edge while flat surfaces smooth out.
    const float depthScale = 7.0;
    float centerRaw = textureLod(rawContact, centerUV, 0.0).r;
    float sum = centerRaw;
    float weightSum = 1.0;

    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) {
                continue;
            }
            vec2 uv = centerUV + vec2(float(x), float(y)) * texel;
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
                continue;
            }
            float depth = textureLod(sceneDepth, uv, 0.0).r;
            if (depth >= 1.0) {
                continue;
            }
            vec3 p = ReconstructViewPosition(uv, depth, cam.projVulkanInv);
            float depthWeight = exp(-abs(p.z - centerP.z) * depthScale);
            float spatialWeight = (x == 0 || y == 0) ? 1.0 : 0.5;
            float weight = depthWeight * spatialWeight;
            sum += textureLod(rawContact, uv, 0.0).r * weight;
            weightSum += weight;
        }
    }

    outColor = vec4(clamp(sum / max(weightSum, 1e-4), 0.0, 1.0), 0.0, 0.0, 1.0);
}
