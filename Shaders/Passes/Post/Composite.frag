#version 460
#extension GL_GOOGLE_include_directive : require

// Final composite: scene-referred HDR + bloom + AO, exposure, the selected
// tonemap, written to the sRGB swapchain (or to the render-extent LDR target
// when render_scale is below 1 or FXAA is enabled; the chain then resolves it
// with FXAA or a hardware blit).
//
// Debug views branch on pc.debugView (Core.Debug_View ordinal):
//   Wireframe / Normals / Albedo / Metallic / Roughness / LOD
//                              -> pass the HDR geometry debug channel through
//   Depth / HiZ / ShadowMap    -> scene depth pyramid / directional shadow map
//   Overdraw                   -> additive R16_UNORM accumulation heatmap
//   LightComplexity            -> Forward+ per-tile light-count heatmap
//   Meshlet                    -> unavailable indicator (BF_GPU_Mesh data)
//   AmbientOcclusion / Bloom   -> handled by the existing debug flags
//
// All inputs are *static* combined samplers: the bindless runtime descriptor
// array costs an order of magnitude more per sampled fragment on the
// reference iGPU.

#include "../../Includes/Core.glsl"
#include "../../Includes/Utils/Color.glsl"
#include "../../Includes/Common/PostChain.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Light.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Bindings 0, 1, 3, 4, 5, 6, 7, 8, 9 of the static post set.
layout(set = 0, binding = 0) uniform sampler2D compositeSource;
layout(set = 0, binding = 1) uniform sampler2D compositeBloom;
layout(set = 0, binding = 3) uniform sampler2D compositeDepth;
layout(set = 0, binding = 4) uniform sampler2D compositeAO;
layout(set = 0, binding = 6) uniform sampler2D compositeAORaw;
layout(set = 0, binding = 7) uniform sampler2D compositeHiz;
layout(set = 0, binding = 8) uniform sampler2DArray compositeShadow;
layout(set = 0, binding = 9) uniform sampler2D compositeOverdraw;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Core.Debug_View ordinals used by the composite branches.
const uint BF_DEBUG_WIREFRAME        = 1u;
const uint BF_DEBUG_NORMALS          = 2u;
const uint BF_DEBUG_ALBEDO           = 3u;
const uint BF_DEBUG_METALLIC         = 4u;
const uint BF_DEBUG_ROUGHNESS        = 5u;
const uint BF_DEBUG_AO               = 6u;
const uint BF_DEBUG_DEPTH            = 7u;
const uint BF_DEBUG_HIZ              = 8u;
const uint BF_DEBUG_OVERDRAW         = 9u;
const uint BF_DEBUG_LIGHT_COMPLEXITY = 10u;
const uint BF_DEBUG_CHUNK_BOUNDS     = 11u;
const uint BF_DEBUG_LOD              = 12u;
const uint BF_DEBUG_SHADOW_MAP       = 13u;
const uint BF_DEBUG_MESHLET          = 14u;
const uint BF_DEBUG_BLOOM            = 15u;
const uint BF_DEBUG_CUSTOM           = 16u;

vec3 bf_tonemap(vec3 x, uint mode) {
    if (mode == 1u) {
        // Reinhard.
        return x / (1.0 + x);
    }
    if (mode == 2u) {
        // Neutral: plain clamped linear.
        return clamp(x, 0.0, 1.0);
    }
    return bf_aces(x);
}

// Black -> blue -> cyan -> green -> orange heat ramp for scalar debug
// channels. Zero maps to black so empty background pixels stay neutral.
vec3 bf_heat(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c = mix(vec3(0.0), vec3(0.00, 0.15, 0.65), smoothstep(0.0, 0.25, t));
    c = mix(c, vec3(0.00, 0.85, 1.00), smoothstep(0.25, 0.50, t));
    c = mix(c, vec3(0.10, 1.00, 0.25), smoothstep(0.50, 0.75, t));
    c = mix(c, vec3(1.00, 0.35, 0.00), smoothstep(0.75, 1.00, t));
    return c;
}

bool bf_is_geometry_debug(uint view) {
    return view == BF_DEBUG_WIREFRAME || view == BF_DEBUG_NORMALS ||
           view == BF_DEBUG_ALBEDO || view == BF_DEBUG_METALLIC ||
           view == BF_DEBUG_ROUGHNESS || view == BF_DEBUG_LOD;
}

vec3 bf_light_complexity() {
    FrameGlobalContext ctx = GET_FRAME_CONTEXT(pc.frameGlobalContextBufferAddr);
    if (ctx.forwardPlusClusterRangeBufferAddr == 0ul || ctx.tileSize == 0u ||
        ctx.clusterSliceCount == 0u) {
        return vec3(0.0);
    }

    // Resolve the cluster the pixel would shade from: same tile divide as the
    // shading pass, plus the exponential slice reconstructed from scene depth.
    uint camDense = GET_SPARSE_INDEX(ctx.cameraSparseMapBufferAddr, ctx.activeCameraEntity);
    if (camDense == INVALID_INDEX) return vec3(0.0);
    CameraComponent cam = GET_CAMERA(ctx.cameraBufferAddr, camDense);

    vec2 ndc = vec2(
        gl_FragCoord.x / max(ctx.screenWidth, 1.0),
        gl_FragCoord.y / max(ctx.screenHeight, 1.0)) * 2.0 - 1.0;
    float depth = texture(compositeDepth, outUV).r;
    vec4 viewPos = cam.projVulkanInv * vec4(ndc, depth, 1.0);
    float viewDepth = -viewPos.z / max(abs(viewPos.w), 1e-6);

    uint clusterIndex = ForwardPlusClusterIndex(
        ctx.tileSize, ctx.tileCountX, ctx.tileCountY, ctx.clusterSliceCount,
        gl_FragCoord.xy, max(viewDepth, GET_CAMERA_NEAR(cam)),
        GET_CAMERA_NEAR(cam), GET_CAMERA_FAR(cam));
    ForwardPlusClusterRange cluster =
        GET_CLUSTER_RANGE(ctx.forwardPlusClusterRangeBufferAddr, clusterIndex);
    float n = float(cluster.pointCount + cluster.spotCount);
    return bf_heat(n / 16.0);
}

void main() {
    // Geometry debug views are written into the HDR target by Traditional.frag;
    // they are already display-ready (normals remapped, albedo linear, ...).
    if (bf_is_geometry_debug(pc.debugView)) {
        vec3 dbg = texture(compositeSource, outUV).rgb;
        outColor = vec4(clamp(dbg, 0.0, 1.0), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_DEPTH) {
        float d = texture(compositeDepth, outUV).r;
        outColor = vec4(vec3(1.0 - clamp(d, 0.0, 1.0)), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_HIZ) {
        // Linear normalised depth stored by the pyramid; a mid mip shows the
        // conservative aggregate.
        float d = textureLod(compositeHiz, outUV, 3.0).r;
        outColor = vec4(bf_heat(d), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_OVERDRAW) {
        float v = texture(compositeOverdraw, outUV).r;
        outColor = vec4(bf_heat(v), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_LIGHT_COMPLEXITY) {
        outColor = vec4(bf_light_complexity(), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_SHADOW_MAP) {
        float d = texture(compositeShadow, vec3(outUV, 0.0)).r;
        outColor = vec4(vec3(1.0 - clamp(d, 0.0, 1.0)), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_MESHLET) {
        // BF_GPU_Mesh cooked payloads are not produced yet: report the view as
        // unavailable with an unmistakable magenta hatch.
        float stripe = step(0.5, fract((gl_FragCoord.x + gl_FragCoord.y) * 0.04));
        outColor = vec4(vec3(0.9, 0.0, 0.9) * (0.45 + 0.55 * stripe), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_CUSTOM) {
        outColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 hdr   = texture(compositeSource, outUV).rgb;
    vec3 bloom = vec3(0.0);
    if ((pc.flags & BF_POST_FLAG_BLOOM_ACTIVE) != 0u) {
        bloom = texture(compositeBloom, outUV).rgb;
    }

    if ((pc.flags & BF_POST_FLAG_DEBUG_BLOOM) != 0u) {
        outColor = vec4(bloom, 1.0);
        return;
    }

    	float ao = 1.0;
    	if ((pc.flags & BF_POST_FLAG_AO_ACTIVE) != 0u) {
    		ao = texture(compositeAO, outUV).r;
    	}
    	if ((pc.flags & BF_POST_FLAG_DEBUG_AO) != 0u) {
    		// Left half raw horizon pass, right half denoised: the denoise quality
    		// is visible without a second debug mode.
    		float raw = texture(compositeAORaw, outUV).r;
    		float value = outUV.x < 0.5 ? raw : ao;
    		outColor = vec4(vec3(value), 1.0);
    		return;
    	}

    float exposure = pc.exposure;
    if (pc.exposureStateBufferAddr != 0ul) {
        float adapted = ExposureStateBuffer(pc.exposureStateBufferAddr).exposure;
        if (adapted > 0.0) exposure = adapted;
    }

    vec3 color = (hdr * ao + bloom * pc.param) * exposure;
    outColor = vec4(bf_tonemap(color, pc.tonemap), 1.0);
}
