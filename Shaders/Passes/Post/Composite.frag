#version 460
#extension GL_GOOGLE_include_directive : require

// Final composite: scene-referred HDR + bloom + AO, exposure, the selected
// tonemap, written to the sRGB swapchain (or to the render-extent LDR target
// when render_scale is below 1 or FXAA is enabled; the chain then resolves it
// with FXAA or a hardware blit).
//
// Debug views branch on pc.debugView (Core.Debug_View ordinal):
//   Wireframe / Normals / Albedo / Metallic / Roughness / LOD / Unlit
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
#include "../../Includes/Utils/DepthMath.glsl"
#include "../../Includes/Common/PostChain.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/Weather.glsl"
#include "../../Includes/Common/CloudShadow.glsl"
#include "../../Includes/Common/HeightFog.glsl"
#include "../../Includes/Common/Light.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Bindings 0..9 of the static post set (bindings 2 and 5 are not sampled here).
layout(set = 0, binding = 0) uniform sampler2D compositeSource;
layout(set = 0, binding = 1) uniform sampler2D compositeBloom;
layout(set = 0, binding = 3) uniform sampler2D compositeDepth;
layout(set = 0, binding = 4) uniform sampler2D compositeAO;
layout(set = 0, binding = 6) uniform sampler2D compositeAORaw;
layout(set = 0, binding = 7) uniform sampler2D compositeHiz;
layout(set = 0, binding = 8) uniform sampler2DArray compositeShadow;
layout(set = 0, binding = 14) uniform sampler2DArray compositeShadowDynamic;
layout(set = 0, binding = 9) uniform sampler2D compositeOverdraw;
layout(set = 0, binding = 13) uniform sampler3D compositeAerial;
layout(set = 0, binding = 15) uniform sampler2D compositeGodrays;
layout(set = 0, binding = 17) uniform sampler2D compositeAnalyticFog;
layout(set = 0, binding = 19) uniform sampler2D compositePrecip;
layout(set = 0, binding = 20) uniform sampler2D compositeFoliageMask;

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
const uint BF_DEBUG_UNLIT            = 17u;

vec3 bf_tonemap(vec3 x, uint mode) {
    if (mode == 1u) {
        // Balanced Reinhard: tone-map luminance (keeps saturation), with a
        // gentle toe so the brightness gain does not lift the blacks into a grey
        // wash. `gain` sets midtone brightness; `toe` crushes the darkest values
        // back toward black so shadows stay dark and contrast is preserved.
        const float gain = 1.5;
        const float toe  = 0.0;
        float l  = max(dot(x, vec3(0.2126, 0.7152, 0.0722)), 0.0);
        float lf = max(l - toe, 0.0);
        float lt = (lf * gain) / (1.0 + lf * gain);
        return clamp(x * (lt / max(l, 1e-4)), 0.0, 1.0);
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

// Unreal-style complexity palette. `t` 0 = cheapest, 1 = most expensive, walked
// through dark blue, blue, cyan, green, yellow, orange, red, magenta and white.
// Overdraw and light complexity share it so the optimisation views read the same
// way as the reference debug views. The editor legend mirrors these stops.
vec3 bf_complexity_colour(float t) {
    t = clamp(t, 0.0, 1.0);
    const vec3 stops[9] = vec3[9](
        vec3(0.00, 0.00, 0.50),
        vec3(0.00, 0.00, 1.00),
        vec3(0.00, 1.00, 1.00),
        vec3(0.00, 1.00, 0.00),
        vec3(1.00, 1.00, 0.00),
        vec3(1.00, 0.50, 0.00),
        vec3(1.00, 0.00, 0.00),
        vec3(1.00, 0.00, 1.00),
        vec3(1.00, 1.00, 1.00));
    float s = t * 8.0;
    uint i = uint(min(floor(s), 7.0));
    return mix(stops[i], stops[i + 1u], fract(s));
}


// Top of the complexity ramp: overlapped fragments / lights per pixel.
const float BF_OVERDRAW_SCALE = 8.0;
const float BF_LIGHT_COMPLEXITY_SCALE = 8.0;

bool bf_is_geometry_debug(uint view) {
    return view == BF_DEBUG_WIREFRAME || view == BF_DEBUG_NORMALS ||
           view == BF_DEBUG_ALBEDO || view == BF_DEBUG_METALLIC ||
           view == BF_DEBUG_ROUGHNESS || view == BF_DEBUG_LOD ||
           view == BF_DEBUG_UNLIT;
}

// Supersampled source resolve. pc.param2 carries the source-to-output pixel
// ratio; when > 1 the four taps sample the centered 2x2-box (exact 2x
// downsample) or a tent-weighted footprint for fractional oversampling.
vec3 bf_composite_source(vec2 uv) {
    if (pc.param2 <= 1.001) return texture(compositeSource, uv).rgb;
    vec2 d = dFdx(uv) * 0.25;
    vec2 e = dFdy(uv) * 0.25;
    vec3 c = texture(compositeSource, uv + d + e).rgb;
    c += texture(compositeSource, uv - d + e).rgb;
    c += texture(compositeSource, uv + d - e).rgb;
    c += texture(compositeSource, uv - d - e).rgb;
    return c * 0.25;
}

vec4 bf_froxel_fetch(FroxelGridBuffer grid, int x, int y, int z, uint w, uint h) {
    x = clamp(x, 0, int(w) - 1);
    y = clamp(y, 0, int(h) - 1);
    return grid.cells[(uint(z) * h + uint(y)) * w + uint(x)];
}

vec4 bf_froxel_sample(FrameContextBuffer ctx, vec2 uv, float viewDepth, float nearZ, float farZ) {
    if (ctx.data.froxelWidth == 0u || ctx.data.froxelHeight == 0u ||
        ctx.data.froxelSlices == 0u || !BF_BUFFER_PRESENT(ctx.data.froxelGridBufferAddr)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    uint w = ctx.data.froxelWidth;
    uint h = ctx.data.froxelHeight;
    uint s = ctx.data.froxelSlices;
    float d = clamp(viewDepth, nearZ * 1.001, farZ * 0.999);
    float sliceF = log(d / max(nearZ, 1e-4)) / log(max(farZ, nearZ + 1.0) / max(nearZ, 1e-4)) * float(s) - 0.5;
    sliceF = clamp(sliceF, 0.0, float(s) - 1.001);
    int s0 = int(floor(sliceF));
    int s1 = min(s0 + 1, int(s) - 1);
    float fz = fract(sliceF);
    vec2 cellF = uv * vec2(float(w), float(h)) - 0.5;
    ivec2 c0 = ivec2(floor(cellF));
    ivec2 c1 = c0 + 1;
    vec2 fxy = fract(cellF);
    FroxelGridBuffer grid = ctx.data.froxelGridBufferAddr;
    vec4 v000 = bf_froxel_fetch(grid, c0.x, c0.y, s0, w, h);
    vec4 v100 = bf_froxel_fetch(grid, c1.x, c0.y, s0, w, h);
    vec4 v010 = bf_froxel_fetch(grid, c0.x, c1.y, s0, w, h);
    vec4 v110 = bf_froxel_fetch(grid, c1.x, c1.y, s0, w, h);
    vec4 v001 = bf_froxel_fetch(grid, c0.x, c0.y, s1, w, h);
    vec4 v101 = bf_froxel_fetch(grid, c1.x, c0.y, s1, w, h);
    vec4 v011 = bf_froxel_fetch(grid, c0.x, c1.y, s1, w, h);
    vec4 v111 = bf_froxel_fetch(grid, c1.x, c1.y, s1, w, h);
    vec4 v00 = mix(v000, v100, fxy.x);
    vec4 v10 = mix(v010, v110, fxy.x);
    vec4 v01 = mix(v001, v101, fxy.x);
    vec4 v11 = mix(v011, v111, fxy.x);
    vec4 v0 = mix(v00, v10, fxy.y);
    vec4 v1 = mix(v01, v11, fxy.y);
    return mix(v0, v1, fz);
}

vec3 bf_light_complexity() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (ctx.data.forwardPlusFullPool != 0u) {
        // Full-pool path skips the cluster pass; report the pool sizes instead.
        float n = float(ctx.data.pointLightCount + ctx.data.spotLightCount + ctx.data.directionLightCount);
        return n <= 0.0 ? vec3(0.0) : bf_complexity_colour(n / BF_LIGHT_COMPLEXITY_SCALE);
    }
    if (!BF_BUFFER_PRESENT(ctx.data.forwardPlusClusterRangeBufferAddr) || ctx.data.tileSize == 0u ||
        ctx.data.clusterSliceCount == 0u) {
        return vec3(0.0);
    }

    // Resolve the cluster the pixel would shade from: same tile divide as the
    // shading pass, plus the exponential slice reconstructed from scene depth.
    uint camDense = ctx.data.activeCameraDense;
    if (camDense == INVALID_INDEX) return vec3(0.0);
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, camDense);

    vec2 ndc = vec2(
        gl_FragCoord.x / max(ctx.data.screenWidth, 1.0),
        gl_FragCoord.y / max(ctx.data.screenHeight, 1.0)) * 2.0 - 1.0;
    float depth = texture(compositeDepth, outUV).r;
    vec4 viewPos = cam.projVulkanInv * vec4(ndc, depth, 1.0);
    float viewDepth = -viewPos.z / max(abs(viewPos.w), 1e-6);

    uint clusterIndex = ForwardPlusClusterIndex(
        ctx.data.tileSize, ctx.data.tileCountX, ctx.data.tileCountY, ctx.data.clusterSliceCount,
        gl_FragCoord.xy, max(viewDepth, ctx.data.clusterNear > 0.0 ? ctx.data.clusterNear : GET_CAMERA_NEAR(cam)),
        (ctx.data.clusterNear > 0.0 && ctx.data.clusterFar > ctx.data.clusterNear) ? ctx.data.clusterNear : GET_CAMERA_NEAR(cam),
        (ctx.data.clusterNear > 0.0 && ctx.data.clusterFar > ctx.data.clusterNear) ? ctx.data.clusterFar  : GET_CAMERA_FAR(cam));
    ForwardPlusClusterRange cluster =
        GET_CLUSTER_RANGE(ctx.data.forwardPlusClusterRangeBufferAddr, clusterIndex);
    float n = float(cluster.pointCount + cluster.spotCount + ctx.data.directionLightCount);
    return n <= 0.0 ? vec3(0.0) : bf_complexity_colour(n / BF_LIGHT_COMPLEXITY_SCALE);
}

float bf_lightning_segment_distance(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    return length(p - (a + ab * t));
}

// Screen-space lightning effect: a jagged bolt from the cloud base plus its
// tight local cloud halo. Applied after tonemapping with a depth gate so nearby
// geometry hides it; fully occluded bolts add nothing instead of a screen wash.
vec3 bf_lightning_effect(
    FrameContextBuffer ctx, CameraComponent cam, vec2 uv, vec2 screenSize,
    float sceneDepth, Bf_Atmosphere atmo, float intensity, uint seed
) {
    if (intensity <= 0.001) return vec3(0.0);
    float azimuth, distanceM, lean;
    bf_weather_lightning_bolt(seed, azimuth, distanceM, lean);
    if (sceneDepth < 1.0) {
        float linear = ConvertDepthToLinear(sceneDepth, cam.params.x, cam.params.y);
        if (linear < distanceM * 0.85) return vec3(0.0);
    }
    vec3 eye = cam.eye.xyz;
    float topY = max(atmo.cloudA[0].z, eye.y + 80.0);
    float bottomY = eye.y - 4.0;
    vec3 anchor = eye + vec3(cos(azimuth), 0.0, sin(azimuth)) * distanceM;
    vec2 pixel = uv * screenSize;
    const int SEGMENTS = 8;
    float minDist = 1.0e9;
    bool havePrev = false;
    vec2 prevP = vec2(0.0);
    int sx = int(seed & 1023u);
    for (int i = 0; i <= SEGMENTS; ++i) {
        float t = float(i) / float(SEGMENTS);
        float y = mix(topY, bottomY, t);
        float jitter = 14.0 * (1.0 - 0.55 * t);
        float jx = (bf_weather_hash2(ivec2(sx, i), 7) - 0.5) * 2.0 * jitter;
        float jz = (bf_weather_hash2(ivec2(sx, i), 11) - 0.5) * 2.0 * jitter;
        vec3 world = vec3(anchor.x + jx + lean * 24.0 * t, y, anchor.z + jz);
        vec4 clip = cam.viewProjVulkan * vec4(world, 1.0);
        if (clip.w > 1e-4) {
            vec2 p = (clip.xy / clip.w * 0.5 + 0.5) * screenSize;
            if (havePrev) minDist = min(minDist, bf_lightning_segment_distance(pixel, prevP, p));
            prevP = p;
            havePrev = true;
        } else {
            havePrev = false;
        }
    }
    // Crisp emissive bolt with a tight blue-white glow; the scene lighting flash
    // is handled by the sky/surface/fog shaders so this only draws the strike.
    float core = 1.0 - smoothstep(0.7, 2.4, minDist);
    float glow = exp(-minDist / 7.0) * 0.22;
    float strength = core * 1.8 + glow;
    return bf_weather_lightning_colour(seed) * (intensity * strength);
}

void main() {
    // Geometry debug views are written into the HDR target by Traditional.frag;
    // they are already display-ready (normals remapped, albedo linear, ...).
    if (bf_is_geometry_debug(pc.debugView)) {
        vec3 dbg = bf_composite_source(outUV);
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
        // Overdraw.frag adds 1/32 per covered fragment; map the fragment count
        // through the Unreal-style ramp (see BF_OVERDRAW_SCALE).
        float packed = texture(compositeOverdraw, outUV).r;
        float fragments = packed * 32.0;
        vec3 col = fragments <= 0.0 ? vec3(0.0) : bf_complexity_colour(fragments / BF_OVERDRAW_SCALE);
        outColor = vec4(col, 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_LIGHT_COMPLEXITY) {
        outColor = vec4(bf_light_complexity(), 1.0);
        return;
    }

    if (pc.debugView == BF_DEBUG_SHADOW_MAP) {
        // 2x2 grid, one quadrant per cascade (0 top-left .. 3 bottom-right).
        // Sampling only layer 0 made this view look black for any camera whose
        // near-cascade slice is empty, which hid real caster coverage.
        uint cx = uint(clamp(outUV.x, 0.0, 0.99999) * 2.0);
        uint cy = uint(clamp(outUV.y, 0.0, 0.99999) * 2.0);
        vec2 local = vec2(outUV.x * 2.0 - float(cx), outUV.y * 2.0 - float(cy));
        uint layer = cy * 2u + cx;
        float d = texture(compositeShadow, vec3(local, float(layer))).r;
        float dd = texture(compositeShadowDynamic, vec3(local, float(layer))).r;
        d = min(d, dd);
        vec3 col = vec3(1.0 - clamp(d, 0.0, 1.0));
        // Green seams separate the four cascades.
        if (local.x < 0.003 || local.x > 0.997 || local.y < 0.003 || local.y > 0.997) {
            col = vec3(0.0, 0.5, 0.0);
        }
        outColor = vec4(col, 1.0);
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
    FrameContextBuffer fogCtx = pc.frameGlobalContextBufferAddr;
    vec2 sampleUV = outUV;
    vec3 hdr   = bf_composite_source(outUV);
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
        float raw = texture(compositeAORaw, outUV).r;
        float value = outUV.x < 0.5 ? raw : ao;
        outColor = vec4(vec3(value), 1.0);
        return;
    }
    if ((pc.flags & BF_POST_FLAG_AO_FOLIAGE_ROUTE) != 0u) {
        // Leaf cards already carry clump interior shadow in their diffuse; skip
        // the screen-space AO term there instead of darkening them twice.
        float leaf = texture(compositeFoliageMask, outUV).r;
        ao = mix(ao, 1.0, leaf);
    }

    float exposure = pc.exposure;
    if (BF_BUFFER_PRESENT(pc.exposureStateBufferAddr)) {
        float adapted = (pc.exposureStateBufferAddr).exposure;
        if (adapted > 0.0) exposure = adapted;
    }

    vec3 scene = hdr * ao;
    if ((pc.flags & BF_POST_FLAG_PRECIP_TARGET_ACTIVE) != 0u) {
        // Precipitation overlay was blended over a transparent clear; composite it
        // after AO so occlusion darkens geometry without also darkening particles.
        vec4 overlay = texture(compositePrecip, sampleUV);
        scene = scene * (1.0 - clamp(overlay.a, 0.0, 1.0)) + overlay.rgb;
    }
    float lightningIntensity = clamp(fogCtx.data.weatherLightning, 0.0, 1.0);
    bool lightning_active = lightningIntensity > 0.001;
    float sceneDepth = texture(compositeDepth, sampleUV).r;
    // Procedural/hybrid atmosphere aerial perspective on geometry. Sky pixels
    // already evaluated the full atmosphere in the sky pass.
    bool froxel_active = fogCtx.data.froxelWidth > 0u && fogCtx.data.froxelHeight > 0u &&
                         fogCtx.data.froxelSlices > 0u && BF_BUFFER_PRESENT(fogCtx.data.froxelGridBufferAddr);
    bool godrays_active = (pc.flags & BF_POST_FLAG_GODRAYS_ACTIVE) != 0u;
    bool need_camera = lightning_active || (sceneDepth < 1.0 &&
        (fogCtx.data.skyMode >= 1u || froxel_active || godrays_active));
    uint dense = INVALID_INDEX;
    CameraComponent cam;
    vec3 worldPos = vec3(0.0);
    if (need_camera) {
        dense = fogCtx.data.activeCameraDense;
        if (dense != INVALID_INDEX) {
            cam = GET_CAMERA(fogCtx.data.cameraBufferAddr, dense);
            worldPos = ReconstructWorldPosition(sampleUV, sceneDepth, cam.viewProjVulkanInv);
        }
    }
    if (dense != INVALID_INDEX && sceneDepth < 1.0) {
        if (fogCtx.data.skyMode >= 1u) {
            // Aerial perspective from the per-frame camera volume. Slice z is
            // distributed by sqrt(distance / (slices * sliceMeters)).
            float distance = IsPerspectiveProjection(cam.projVulkan) ?
                length(worldPos - cam.eye.xyz) : ConvertDepthToLinearCamera(sceneDepth, cam);
            float slices = max(float(textureSize(compositeAerial, 0).z), 1.0);
            float slice = distance / BF_AERIAL_SLICE_METERS;
            float weight = 1.0;
            if (slice < 0.5) {
                weight = clamp(slice * 2.0, 0.0, 1.0);
                slice = 0.5;
            }
            float w = sqrt(clamp(slice / slices, 0.0, 1.0));
            vec4 ap = textureLod(compositeAerial, vec3(sampleUV, w), 0.0);
            ap.rgb *= weight;
            ap.a = mix(1.0, ap.a, weight);
            scene = scene * ap.a + ap.rgb;
        }
        if (froxel_active) {
            float viewDepth = ConvertDepthToLinearCamera(sceneDepth, cam);
            vec4 froxel = bf_froxel_sample(fogCtx, sampleUV, viewDepth, cam.params.x, cam.params.y);
            scene = scene * froxel.a + froxel.rgb;
        }
    }
    // Froxel fog owns the height medium when active; the analytic path is the
    // integrated/low-tier fallback and handles the authored height-fog blend.
    // The post chain precomputes it in the AnalyticFog pass; extension-host
    // composite views and pass failures fall back inline.
    if ((pc.flags & BF_POST_FLAG_ANALYTIC_FOG_ACTIVE) != 0u) {
        vec4 analyticFog = texture(compositeAnalyticFog, sampleUV);
        scene = scene * analyticFog.a + analyticFog.rgb;
    } else if (!froxel_active) {
        vec4 fog = bf_height_fog_term(
            sampleUV, sceneDepth, fogCtx, 1.0, fogCtx.data.shadowCascadeBufferAddr,
            compositeShadow, compositeShadowDynamic);
        scene = scene * fog.a + fog.rgb;
    } else if (fogCtx.data.fogHeightFogBlend > 0.0) {
        vec4 fog = bf_height_fog_term(
            sampleUV, sceneDepth, fogCtx, fogCtx.data.fogHeightFogBlend,
            fogCtx.data.shadowCascadeBufferAddr, compositeShadow, compositeShadowDynamic);
        scene = scene * fog.a + fog.rgb;
    }
    if (godrays_active) {
        float god = texture(compositeGodrays, outUV).r;
        if (god > 0.0) {
            float depthGate = 1.0;
            if (sceneDepth < 1.0) {
                if (dense != INVALID_INDEX) {
                    float godDist = length(worldPos - cam.eye.xyz);
                    depthGate = mix(0.25, 1.0, smoothstep(8.0, 120.0, godDist));
                } else {
                    depthGate = 0.35;
                }
            }
            scene += vec3(1.0, 0.87, 0.68) * (god * depthGate * 0.8);
        }
    }
    vec3 sceneLinear = (scene + bloom * pc.param) * exposure;
    vec3 color = bf_tonemap(sceneLinear, pc.tonemap);

    // Display-referred colour grading. The neutral values take the same path as
    // the pre-grading composite so default output stays byte-identical.
    if (fogCtx.data.postColorSaturation != 1.0 || fogCtx.data.postColorContrast != 1.0 ||
        fogCtx.data.postColorBrightness != 0.0 || fogCtx.data.postColorGamma != 1.0 ||
        fogCtx.data.postVignetteIntensity > 0.0 ||
        fogCtx.data.postColorTintR != 1.0 || fogCtx.data.postColorTintG != 1.0 || fogCtx.data.postColorTintB != 1.0) {
        color *= vec3(fogCtx.data.postColorTintR, fogCtx.data.postColorTintG, fogCtx.data.postColorTintB);
        color += vec3(fogCtx.data.postColorBrightness);
        color = (color - vec3(0.5)) * fogCtx.data.postColorContrast + vec3(0.5);
        float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        color = mix(vec3(luma), color, fogCtx.data.postColorSaturation);
        color = pow(max(color, vec3(0.0)), vec3(1.0 / max(fogCtx.data.postColorGamma, 0.01)));
        float d = length(outUV * 2.0 - vec2(1.0)) * 0.70710678;
        float vig = smoothstep(clamp(fogCtx.data.postVignetteRadius, 0.0, 0.99), 1.0, d);
        color *= 1.0 - clamp(fogCtx.data.postVignetteIntensity, 0.0, 1.0) * vig;
        color = clamp(color, 0.0, 1.0);
    }
    // Lightning is a post-process effect applied after tonemapping, so it reads
    // as a screen-space flash/bolt rather than adding scene-referred radiance.
    if (lightning_active && dense != INVALID_INDEX) {
        vec2 lightningScreen = vec2(max(fogCtx.data.screenWidth, 1.0), max(fogCtx.data.screenHeight, 1.0));
        Bf_Atmosphere lightningAtmo = bf_atmosphere_from_ctx(fogCtx);
        color += bf_lightning_effect(
            fogCtx, cam, outUV, lightningScreen, sceneDepth, lightningAtmo, lightningIntensity,
            fogCtx.data.weatherLightningSeed);
    }
    outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
