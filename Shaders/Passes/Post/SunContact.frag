#version 460
#extension GL_GOOGLE_include_directive : require

// Screen-space sun contact shadows, following Bend Studio's approach:
// project the sun direction into screen space and march a straight screen-space
// ray toward it, interpolating the non-linear depth value linearly along the
// ray (linear in screen space for a directional light because its clip w is
// zero). Depth samples use an edge-aware manual bilinear filter so depth-buffer
// silhouettes cannot alias into shadow lines, and the march is deterministic:
// fixed steps with no dithering or history.
//
// Unlike the reference compute shader, this fragment pass does not share
// samples across a 64-pixel wavefront, so it runs a smaller sample budget.
// The shadow is a complement to CSM/PCSS: only geometry visible in the depth
// prepass can occlude, so off-screen casters still come from the shadow map.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Light.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/PushConstants/SunContactPC.glsl"

layout(push_constant) uniform PushConstants {
    SunContactPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D sceneDepth;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Clamp-to-border for depth: the reference relies on the border returning the
// far depth so samples outside the viewport cannot cast shadows.
float sun_contact_depth(ivec2 tc, ivec2 size) {
    if (tc.x < 0 || tc.y < 0 || tc.x >= size.x || tc.y >= size.y) {
        return 1.0;
    }
    return texelFetch(sceneDepth, tc, 0).r;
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

    ivec2 size = textureSize(sceneDepth, 0);
    ivec2 startTexel = ivec2(floor(gl_FragCoord.xy));
    float startDepth = sun_contact_depth(startTexel, size);
    if (startDepth >= 1.0) {
        return;
    }

    // Key light mirrors GeometryLighting: procedural sky drives the sun from
    // the atmosphere/context; authored directional lights take precedence for
    // HDRI and hybrid scenes.
    bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
    vec3 envSun = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
    bool hasDirectionalLights = !proceduralSky && ctx.data.directionLightCount > 0u &&
        BF_BUFFER_PRESENT(ctx.data.directionLightDataBufferAddr);
    vec3 Lw = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
    if (hasDirectionalLights) {
        GpuDirectionalLight first = GET_DIRECTIONAL_LIGHT(ctx.data.directionLightDataBufferAddr, 0u);
        Lw = normalize(first.directionIntensity.xyz);
    }
    // Below the horizon the key swaps to the moon; the moon is not a contact
    // shadow caster in this path.
    if (proceduralSky && Lw.y <= 0.02) {
        return;
    }

    // Screen-space ray direction and non-linear depth slope per pixel toward
    // the sun. For a directional light clip.w is zero, so the projection is
    // linear in screen space and the slope is the same for every pixel.
    vec4 dirClip = cam.viewProjVulkan * vec4(Lw, 0.0);
    vec2 pixelAxis = dirClip.xy * vec2(size);
    float axisLength = length(pixelAxis);
    if (axisLength < 1e-3) {
        return;
    }
    vec2 stepPx = pixelAxis / axisLength;
    float depthPerPx = 2.0 * dirClip.z / axisLength;
    bool majorX = abs(stepPx.x) >= abs(stepPx.y);
    ivec2 minorStep = majorX ? ivec2(0, 1) : ivec2(1, 0);

    uint steps = clamp(pc.steps, 1u, 64u);
    float thickness = max(pc.surfaceThickness, 1e-5);
    float bilinearThreshold = max(pc.bilinearThreshold, 0.0);
    float fadeCount = clamp(pc.fadeSamples, 0.0, float(steps));
    vec2 startCenter = vec2(startTexel) + 0.5;

    float occlusion = 0.0;
    for (uint i = 1u; i <= steps; ++i) {
        float s = float(i);
        vec2 p = startCenter + stepPx * s;
        ivec2 tc = ivec2(floor(p));
        if (tc.x < 0 || tc.y < 0 || tc.x >= size.x || tc.y >= size.y) {
            break;
        }

        // Manual bilinear depth fetch with an edge threshold: interpolate
        // across the minor axis only when both texels belong to the same
        // surface, otherwise keep the exact texel so depth discontinuities do
        // not bleed into shadow lines.
        float minor = majorX ? (p.y - (float(tc.y) + 0.5)) : (p.x - (float(tc.x) + 0.5));
        ivec2 ntc = tc + (minor > 0.0 ? minorStep : -minorStep);
        float d0 = sun_contact_depth(tc, size);
        float d1 = sun_contact_depth(ntc, size);
        float edgeLimit = abs(1.0 - d0) * bilinearThreshold;
        float sampleDepth = d0;
        if (abs(d0 - d1) <= edgeLimit) {
            sampleDepth = mix(d0, d1, abs(minor));
        }

        // The ray's non-linear depth grows linearly toward the light. A sample
        // closer to the camera than the ray point, and within the receiver's
        // thickness of it, blocks the sun.
        float rayDepth = startDepth + depthPerPx * s;
        float depthDelta = rayDepth - sampleDepth;
        if (depthDelta > 0.0 && depthDelta < thickness * (1.0 - sampleDepth)) {
            float fade = 1.0;
            if (fadeCount > 0.0 && s > float(steps) - fadeCount) {
                fade = 1.0 - 0.75 * (s - (float(steps) - fadeCount)) / (fadeCount + 1.0);
            }
            occlusion = max(occlusion, fade);
            break;
        }
    }

    float visibility = 1.0 - occlusion * clamp(pc.strength, 0.0, 1.0);
    outColor = vec4(clamp(visibility, 0.0, 1.0), 0.0, 0.0, 1.0);
}
