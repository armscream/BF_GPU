#version 460
#extension GL_GOOGLE_include_directive : require

// Sky background: reconstructs the view ray per pixel and samples the
// environment cube at mip 0. Drawn before the geometry with depth testing off,
// so untouched pixels keep the sky. Output is scene-referred linear radiance;
// the composite applies exposure and ACES.
//
// The environment cube is a *static* combined sampler (see
// CREATE_POST_STATIC in Vk_Traditional.odin): the bindless runtime descriptor
// array costs an order of magnitude more per sampled fragment on the
// reference iGPU, and this pass is one of the biggest full-screen consumers.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/Color.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Binding 2 of the static post set.
layout(set = 0, binding = 2) uniform samplerCube skyEnvironment;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;

    // Reconstruct the world-space view ray from the active camera. Fall back to
    // straight up when no camera exists yet (early frames) so a sparse-map read
    // of INVALID_INDEX never runs out of bounds.
    vec3 dir = vec3(0.0, 1.0, 0.0);
    if (ctx.data.activeCameraEntity != INVALID_INDEX) {
        uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
        if (dense != INVALID_INDEX) {
            CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
            vec2 ndc = outUV * 2.0 - 1.0;
            float px = cam.projVulkan[0][0];
            float py = cam.projVulkan[1][1];
            // Include the off-axis projection terms so an off-centre scope/NVG
            // auxiliary camera keeps the sky aligned with the shifted geometry.
            float ox = cam.projVulkan[2][0];
            float oy = cam.projVulkan[2][1];
            if (abs(px) > 1e-6 && abs(py) > 1e-6) {
                vec3 viewDir = normalize(vec3((ndc.x + ox) / px, (ndc.y + oy) / py, -1.0));
                vec3 worldDir = (cam.viewInv * vec4(viewDir, 0.0)).xyz;
                if (dot(worldDir, worldDir) > 1e-12) dir = normalize(worldDir);
            }
        }
    }

    	float ambient = max(ctx.data.ambientStrength, 0.0);
    	vec3 sky = textureLod(skyEnvironment, dir, 0.0).rgb;
    	// Guard against a stale/foreign environment cube containing non-finite
    	// HDR texels: inf/inf in tonemap and bloom otherwise renders black spots.
    	sky = clamp(sky, vec3(0.0), vec3(60000.0));
    	outColor = vec4(sky * ambient, 1.0);
}
