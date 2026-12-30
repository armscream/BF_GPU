#version 460
#extension GL_GOOGLE_include_directive : require

// Half-resolution ground-truth ambient occlusion. The scene depth is a static
// combined sampler (binding 3 of the post set). Positions are reconstructed in
// view space; the normal comes from neighbouring depth samples so the pass
// needs no G-buffer.
//
// Each slice searches two horizons (a vertical plane through the normal) and
// integrates the cosine-weighted visible arc, which is the closed-form GTAO
// slice integral. Slices are rotated by a per-pixel hash, so the half-res result
// is denoised in a second pass rather than temporally. Interleaved gradient noise
// was used here, but at half resolution its fixed horizontal bands showed through
// the denoise as a lattice on smooth distant surfaces.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/PushConstants/GtaoPC.glsl"

layout(push_constant) uniform PushConstants {
    GtaoPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D sceneDepth;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Hash without sine, evaluated on the reconstructed world position. A
// screen-fixed hash re-rolls the slice rotation of every surface point as the
// camera moves, so the denoised AO swims even when the scene is static.
// Anchoring to the world position keeps each point's slice pattern fixed.
float gtao_world_hash(vec3 p) {
    vec3 p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Nearest depth belongs to a texel centre, so reconstruct at that centre instead
// of the (half-res) sample UV. A sub-texel UV mismatch tilts the reconstructed
// plane normal at grazing angles and shows up as screen-row self-occlusion.
vec2 gtao_depth_uv(vec2 uv, vec2 size) {
    return clamp((floor(uv * size) + 0.5) / size, 0.5 / size, 1.0 - 0.5 / size);
}

// Returns tan(elevation) of the highest occluder along `dir`. Samples behind
// the tangent plane or past the radius do not contribute.
float gtao_horizon(vec3 p, vec3 n, vec3 dir, float radius, uint steps, mat4 proj, mat4 invProj, vec2 depthSize) {
    float horizon = 0.0;
    float stepSize = radius / float(steps);
    for (uint i = 1u; i <= steps; ++i) {
        vec3 sampleP = p + dir * (stepSize * float(i));
        // Exact scalar form of proj * vec4(sampleP, 1): a standard perspective
        // only uses the x/y scale (column-major proj[0][0]/[1][1]) and the
        // fourth row for w (proj[2][3]), avoiding a full mat4 multiply per step.
        float w = proj[2][3] * sampleP.z + proj[3][3];
        if (w <= 1e-5) break;
        vec2 clip = vec2(proj[0][0] * sampleP.x + proj[3][0],
                         proj[1][1] * sampleP.y + proj[3][1]);
        vec2 uv = clip / w * 0.5 + 0.5;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) break;
        vec2 suv = gtao_depth_uv(uv, depthSize);
        float depth = textureLod(sceneDepth, suv, 0.0).r;
        if (depth >= 1.0) break;
        vec3 s = ReconstructViewPosition(suv, depth, invProj);
        vec3 d = s - p;
        if (dot(d, dir) <= 0.0) continue;
        float tangent = length(d - n * dot(d, n));
        float slope = dot(d, n) / max(tangent, 1e-5);
        // Fade far occluders so a distant wall cannot darken a contact point.
        float falloff = clamp(radius / max(length(d), 1e-4), 0.0, 1.0);
        horizon = max(horizon, slope * falloff);
    }
    return horizon;
}

void main() {
    outColor = vec4(1.0);

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (ctx.data.activeCameraEntity == INVALID_INDEX) {
        return;
    }
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) {
        return;
    }
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    vec2 depthSize = vec2(textureSize(sceneDepth, 0));
    vec2 baseUV = gtao_depth_uv(outUV, depthSize);
    float depth = textureLod(sceneDepth, baseUV, 0.0).r;
    if (depth >= 1.0) {
        return;
    }
    vec3 p = ReconstructViewPosition(baseUV, depth, cam.projVulkanInv);

    vec2 texel = 1.0 / depthSize;
    float depthR = textureLod(sceneDepth, baseUV + vec2(texel.x, 0.0), 0.0).r;
    float depthU = textureLod(sceneDepth, baseUV + vec2(0.0, texel.y), 0.0).r;
    vec3 n;
    if (depthR >= 1.0 || depthU >= 1.0) {
        n = normalize(-p);
    } else {
        vec3 pr = ReconstructViewPosition(baseUV + vec2(texel.x, 0.0), depthR, cam.projVulkanInv);
        vec3 pu = ReconstructViewPosition(baseUV + vec2(0.0, texel.y), depthU, cam.projVulkanInv);
        n = cross(pr - p, pu - p);
        float nLength = length(n);
        n = nLength > 1e-8 ? n / nLength : normalize(-p);
        if (dot(n, -p) < 0.0) n = -n;
    }

    if (isnan(p.x) || isnan(p.y) || isnan(p.z) ||
        isnan(n.x) || isnan(n.y) || isnan(n.z)) {
        return;
    }

    // Screen radius of the world-space AO radius: it depends only on view depth
    // and the projection, not on surface slope, so steep close-up terrain keeps
    // its AO. Once the radius is only a few pixels the occlusion is subpixel and
    // the per-pixel slice noise dominates, so fade the term out with distance.
    float projScale = abs(cam.projVulkan[1][1]) * depthSize.y * 0.5;
    float radiusPixels = pc.radius * projScale / max(abs(p.z), 1e-4);
    float aoFade = smoothstep(1.5, 5.0, radiusPixels);
    if (aoFade <= 0.0) {
        // Subpixel radius: skip the march and publish the normal so the denoise
        // pass still has valid gba weights.
        outColor = vec4(1.0, n * 0.5 + 0.5);
        return;
    }

    vec3 viewDir = normalize(-p);
    vec3 tangent = cross(n, viewDir);
    if (dot(tangent, tangent) < 1e-8) tangent = cross(n, vec3(0.0, 0.0, 1.0));
    tangent = normalize(tangent);
    vec3 bitangent = cross(n, tangent);

    uint slices = max(pc.slices, 1u);
    uint steps = max(pc.steps, 1u);
    vec3 worldP = (cam.viewInv * vec4(p, 1.0)).xyz;
    float noise = gtao_world_hash(worldP * 17.8363) * 6.2831853;
    float visibility = 0.0;
    for (uint s = 0u; s < slices; ++s) {
        float phi = noise + (float(s) + 0.5) * 6.2831853 / float(slices);
        vec3 dir = tangent * cos(phi) + bitangent * sin(phi);
        float h1 = gtao_horizon(p, n, dir, pc.radius, steps, cam.projVulkan, cam.projVulkanInv, depthSize);
        float h2 = gtao_horizon(p, n, -dir, pc.radius, steps, cam.projVulkan, cam.projVulkanInv, depthSize);
        // Cosine-weighted visible arc of the slice plane.
        visibility += 0.5 * (inversesqrt(1.0 + h1 * h1) + inversesqrt(1.0 + h2 * h2));
    }
    visibility /= float(slices);

    float ao = clamp(visibility, 0.0, 1.0);
    ao = pow(ao, max(pc.power, 0.0001));
    ao = clamp(1.0 - (1.0 - ao) * max(pc.intensity, 0.0), 0.0, 1.0);
    ao = mix(1.0, ao, aoFade);
    // Store the view-space normal in gba so the denoise pass can weight by
    // normal agreement without re-deriving it from depth (which cost two depth
    // fetches per neighbour).
    outColor = vec4(ao, n * 0.5 + 0.5);
}
