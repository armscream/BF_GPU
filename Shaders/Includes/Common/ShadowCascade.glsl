#ifndef BF_GPU_INCLUDES_COMMON_SHADOW_CASCADE_GLSL
#define BF_GPU_INCLUDES_COMMON_SHADOW_CASCADE_GLSL

// Per-frame directional cascade table shared by the shadow vertex pass (one
// matrix) and the shading pass (all matrices + PCSS parameters). The host
// uploads one Gpu_Shadow_Cascade_Data value through a storage buffer and puts
// its device address in the push constant.
#define BF_SHADOW_CASCADE_MAX 4
#define BF_SHADOW_FAR_LAYER 4

struct ShadowCascadeData {
    mat4 viewProj[5];
    // Far view-depth of each camera cascade (positive view-space units).
    vec4 splitDistance;
    // World units per shadow-map texel, per cascade.
    vec4 texelWorld;
    // Full world-space width of the fitted cascade, per cascade.
    vec4 extent;
    // Orthographic light-view near/far distances, per cascade.
    vec4 depthNear;
    vec4 depthFar;
    // x = active camera cascade count, y = tan(angular_radius) * softness,
    // z = cascade blend band (fraction), w = maximum PCSS radius in UV.
    vec4 params;
    // x = 1 / shadow map size (texel size in UV), y = shadow map size,
    // z = 1 when the low-tier 4/2 PCSS kernel is active, w = 1 when the
    // world-fixed far layer is enabled.
    vec4 params2;
    // Far cascade: x = texel world, y = extent, z = depth near, w = depth far.
    vec4 farParams;
};

layout(buffer_reference, std430) readonly buffer ShadowCascadeBuffer {
    ShadowCascadeData data;
};

// PCSS: blocker search -> penumbra estimate -> variable-radius PCF. Shared by
// Traditional.frag and the terrain shaders. `pcfTaps` is the quality knob (0 =
// off); `enabled` lets the receiver skip the pass when no shadow map was
// rendered. The Vogel disk has 32 points so the high-quality kernels can use a
// dense visibility disk; sparse blocker/visibility sampling showed up as
// speckled penumbra edges.
const vec2 BF_PCSS_VOGEL32[32] = vec2[32](
    vec2( 0.125000,  0.000000),
    vec2(-0.159645,  0.146248),
    vec2( 0.024436, -0.278438),
    vec2( 0.201222,  0.262459),
    vec2(-0.369268, -0.065318),
    vec2( 0.349802, -0.222516),
    vec2(-0.117002,  0.435242),
    vec2(-0.223136, -0.429634),
    vec2( 0.484115,  0.176798),
    vec2(-0.503641,  0.207896),
    vec2( 0.242788, -0.518824),
    vec2( 0.179414,  0.572001),
    vec2(-0.540757, -0.313380),
    vec2( 0.634370, -0.139464),
    vec2(-0.387146,  0.550675),
    vec2(-0.089440, -0.690200),
    vec2( 0.549072,  0.462758),
    vec2(-0.738878,  0.030555),
    vec2( 0.538955, -0.536332),
    vec2(-0.036058,  0.779792),
    vec2(-0.512818, -0.614527),
    vec2( 0.812360,  0.109302),
    vec2(-0.688311,  0.478909),
    vec2( 0.188086, -0.836061),
    vec2( 0.435033,  0.759191),
    vec2(-0.850448, -0.271316),
    vec2( 0.826102, -0.381680),
    vec2(-0.357888,  0.855156),
    vec2(-0.319407, -0.888034),
    vec2( 0.849909,  0.446688),
    vec2(-0.944035,  0.248845),
    vec2( 0.536596, -0.834530)
);

vec2 bf_pcss_disk(int i, int n, float c, float s) {
    int idx = min((i * 32) / max(n, 1), 31);
    vec2 p = BF_PCSS_VOGEL32[idx];
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

float bf_pcss_noise(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// World-anchored hash for cascade-blend selection and the PCSS disk rotation.
// A screen-fixed pattern re-randomises both on every camera move, so the
// penumbra and the cascade boundary shimmer; anchoring to the shaded world
// position keeps each surface point's pattern fixed while the camera moves.
float bf_pcss_world_noise(vec3 worldPos) {
    vec3 p = fract(worldPos * 17.8363);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float bf_cascade_texel_world(ShadowCascadeBuffer scb, int cascade) {
    return cascade == BF_SHADOW_FAR_LAYER ? scb.data.farParams.x : scb.data.texelWorld[cascade];
}

float bf_cascade_extent(ShadowCascadeBuffer scb, int cascade) {
    return max(cascade == BF_SHADOW_FAR_LAYER ? scb.data.farParams.y : scb.data.extent[cascade], 1e-4);
}

float bf_cascade_depth_near(ShadowCascadeBuffer scb, int cascade) {
    return cascade == BF_SHADOW_FAR_LAYER ? scb.data.farParams.z : scb.data.depthNear[cascade];
}

float bf_cascade_depth_far(ShadowCascadeBuffer scb, int cascade) {
    return cascade == BF_SHADOW_FAR_LAYER ? scb.data.farParams.w : scb.data.depthFar[cascade];
}

int bf_pcss_select_cascade(ShadowCascadeBuffer scb, float viewDepth, float noise) {
    int count = int(scb.data.params.x + 0.5);
    bool farEnabled = scb.data.params2.w > 0.5;
    for (int i = 0; i < BF_SHADOW_CASCADE_MAX; ++i) {
        if (i >= count) break;
        float split = scb.data.splitDistance[i];
        if (viewDepth <= split) {
            int cascade = i;
            float band = scb.data.params.z;
            bool hasNext = i + 1 < count || (i + 1 == count && farEnabled);
            if (band > 0.0 && hasNext) {
                float edge = split * (1.0 - band);
                if (viewDepth > edge) {
                    float t = smoothstep(edge, split, viewDepth);
                    if (t > noise) cascade = i + 1 < count ? i + 1 : BF_SHADOW_FAR_LAYER;
                }
            }
            return cascade;
        }
    }
    return farEnabled ? BF_SHADOW_FAR_LAYER : -1;
}

// Each quality tier gets compile-time tap counts so the driver can unroll the
// blocker and visibility loops and overlap their texture fetches. The math and
// accumulation order are identical to the runtime-bound loop version.
#define BF_PCSS_KERNEL(NAME, TAPS, BLOCKERS) \
float NAME( \
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, \
    vec2 uv, int cascade, float receiver, \
    float depthScale, float sunTan, float extent, \
    float texelUV, float maxRadiusUV, float rc, float rs, ivec2 mapSize, \
    bool hasDynamic \
) { \
    float searchUV = maxRadiusUV; \
    float blockerSum = 0.0; \
    float blockerCount = 0.0; \
    { \
        ivec3 tc = ivec3(clamp(ivec2(uv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade); \
        float sDepth = texelFetch(shadowMap, tc, 0).r; \
        if (sDepth < receiver) { \
            blockerSum += sDepth; \
            blockerCount += 1.0; \
        } \
        if (hasDynamic) { \
            float dDepth = texelFetch(shadowMapDynamic, tc, 0).r; \
            if (dDepth < receiver) { \
                blockerSum += dDepth; \
                blockerCount += 1.0; \
            } \
        } \
    } \
    for (int i = 0; i < BLOCKERS; ++i) { \
        vec2 offset = bf_pcss_disk(i, BLOCKERS, rc, rs) * searchUV; \
        vec2 suv = clamp(uv + offset, 0.0, 1.0); \
        ivec3 tc = ivec3(clamp(ivec2(suv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade); \
        float sDepth = texelFetch(shadowMap, tc, 0).r; \
        if (sDepth < receiver) { \
            blockerSum += sDepth; \
            blockerCount += 1.0; \
        } \
        if (hasDynamic) { \
            float dDepth = texelFetch(shadowMapDynamic, tc, 0).r; \
            if (dDepth < receiver) { \
                blockerSum += dDepth; \
                blockerCount += 1.0; \
            } \
        } \
    } \
    if (blockerCount < 1.0) return 1.0; \
    float avgBlocker = blockerSum / blockerCount; \
    float penumbraWorld = max(receiver - avgBlocker, 0.0) * depthScale * sunTan; \
    float radiusUV = clamp(penumbraWorld / extent, texelUV, maxRadiusUV); \
    float visible = 0.0; \
    for (int i = 0; i < TAPS; ++i) { \
        vec2 offset = bf_pcss_disk(i, TAPS, rc, rs) * radiusUV; \
        vec2 suv = clamp(uv + offset, 0.0, 1.0); \
        ivec3 tc = ivec3(clamp(ivec2(suv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade); \
        float sDepth = texelFetch(shadowMap, tc, 0).r; \
        bool lit = receiver <= sDepth; \
        if (hasDynamic) { \
            float dDepth = texelFetch(shadowMapDynamic, tc, 0).r; \
            lit = lit && receiver <= dDepth; \
        } \
        visible += lit ? 1.0 : 0.0; \
    } \
    return visible / float(TAPS); \
}

BF_PCSS_KERNEL(bf_pcss_kernel_4_2, 4, 2)
BF_PCSS_KERNEL(bf_pcss_kernel_8_8, 8, 8)
BF_PCSS_KERNEL(bf_pcss_kernel_24_16, 24, 16)
BF_PCSS_KERNEL(bf_pcss_kernel_32_16, 32, 16)

#undef BF_PCSS_KERNEL

float bf_sample_directional_shadow_simple(
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, ShadowCascadeBuffer scb,
    vec3 worldPos, vec3 n, float NoL, float viewDepth,
    bool enabled, bool hasDynamic
);

float bf_sample_directional_shadow(
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, ShadowCascadeBuffer scb,
    vec3 worldPos, vec3 n, float NoL, float viewDepth,
    int pcfTaps, bool enabled, bool hasDynamic
) {
    if (pcfTaps == 0 || !enabled) return 1.0;
    if (NoL <= 0.0) return 1.0;

    float noise = bf_pcss_world_noise(worldPos);
    int cascade = bf_pcss_select_cascade(scb, viewDepth, noise);
    if (cascade < 0) return 1.0;

    float texelWorld = 0.0;
    float extent = 1.0;
    float depthScale = 1.0;
    vec3 p = vec3(0.0);
    vec2 uv = vec2(0.0);
    bool in_bounds = false;
    // A blend-band dither can select the next cascade; if the receiver lies
    // outside that slice's box, fall back to the nearer cascade instead of
    // treating the pixel as fully lit.
    for (int attempt = 0; attempt < 2; ++attempt) {
        texelWorld = bf_cascade_texel_world(scb, cascade);
        extent = bf_cascade_extent(scb, cascade);
        float depthNear = bf_cascade_depth_near(scb, cascade);
        float depthFar = bf_cascade_depth_far(scb, cascade);
        depthScale = max(depthFar - depthNear, 1e-4);
        vec4 lp = scb.data.viewProj[cascade] * vec4(worldPos + n * texelWorld, 1.0);
        if (abs(lp.w) >= 1e-6) {
            p = lp.xyz / lp.w;
            uv = p.xy * 0.5 + 0.5;
            if (p.z >= 0.0 && p.z <= 1.0 &&
                uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
                in_bounds = true;
                break;
            }
        }
        if (cascade == BF_SHADOW_FAR_LAYER) {
            cascade = max(int(scb.data.params.x + 0.5) - 1, 0);
        } else if (cascade <= 0) {
            return 1.0;
        } else {
            cascade -= 1;
        }
    }
    if (!in_bounds) return 1.0;

    // Bias in world units scaled to the cascade's depth range; a fixed NDC bias
    // peter-panned on the far cascade.
    float bias = texelWorld * (1.0 + 2.0 * (1.0 - NoL)) / depthScale;
    float receiver = p.z - bias;
    float sunTan = max(scb.data.params.y, 1e-6);
    float texelUV = scb.data.params2.x;
    // Cap the PCSS visibility radius per kernel: a sparse Vogel disk over the
    // full 16-texel search radius turns a penumbra into salt-and-pepper noise on
    // flat receivers. Denser kernels can afford a wider disk.
    float radiusCapTexels = pcfTaps >= 9 ? 8.0 : (pcfTaps >= 4 ? 6.0 : 3.0);
    if (scb.data.params2.z > 0.5) radiusCapTexels = 2.0;
    float maxRadiusUV = clamp(scb.data.params.w, texelUV, radiusCapTexels * texelUV);
    float angle = noise * 6.28318530718;
    float rc = cos(angle);
    float rs = sin(angle);
    // Nearest + clamp samplers: texelFetch selects the exact same texels as
    // textureLod at lod 0 without per-sample sampler state.
    ivec2 mapSize = ivec2(int(scb.data.params2.y + 0.5));

    if (scb.data.params2.z > 0.5) {
        return bf_pcss_kernel_4_2(
            shadowMap, shadowMapDynamic, uv, cascade, receiver,
            depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize, hasDynamic);
    }
    // Single-tap tier: one static + one dynamic fetch at the receiver's own
    // texel with no blocker search or visibility disk.
    if (pcfTaps <= 1) {
        return bf_sample_directional_shadow_simple(
            shadowMap, shadowMapDynamic, scb, worldPos, n, NoL, viewDepth, enabled, hasDynamic);
    }
    if (pcfTaps >= 9) {
        return bf_pcss_kernel_32_16(
            shadowMap, shadowMapDynamic, uv, cascade, receiver,
            depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize, hasDynamic);
    }
    if (pcfTaps >= 4) {
        return bf_pcss_kernel_24_16(
            shadowMap, shadowMapDynamic, uv, cascade, receiver,
            depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize, hasDynamic);
    }
    return bf_pcss_kernel_8_8(
        shadowMap, shadowMapDynamic, uv, cascade, receiver,
        depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize, hasDynamic);
}

// Cheap single-tap shadow used by thin-surface transmission (subsurface):
// evaluate the cascade like the PCSS path but fetch one static and one
// dynamic texel instead of a blocker/visibility kernel. Unlike the PCSS
// wrapper it still returns occlusion for a back-facing light (NoL <= 0), so
// a leaf's back side is darkened by whatever shadows the front.
float bf_sample_directional_shadow_simple(
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, ShadowCascadeBuffer scb,
    vec3 worldPos, vec3 n, float NoL, float viewDepth,
    bool enabled, bool hasDynamic
) {
    if (!enabled) return 1.0;

    float noise = bf_pcss_world_noise(worldPos);
    int cascade = bf_pcss_select_cascade(scb, viewDepth, noise);
    if (cascade < 0) return 1.0;

    float texelWorld = 0.0;
    float depthScale = 1.0;
    vec3 p = vec3(0.0);
    vec2 uv = vec2(0.0);
    bool in_bounds = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        texelWorld = bf_cascade_texel_world(scb, cascade);
        float depthNear = bf_cascade_depth_near(scb, cascade);
        float depthFar = bf_cascade_depth_far(scb, cascade);
        depthScale = max(depthFar - depthNear, 1e-4);
        vec4 lp = scb.data.viewProj[cascade] * vec4(worldPos + n * texelWorld, 1.0);
        if (abs(lp.w) >= 1e-6) {
            p = lp.xyz / lp.w;
            uv = p.xy * 0.5 + 0.5;
            if (p.z >= 0.0 && p.z <= 1.0 &&
                uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
                in_bounds = true;
                break;
            }
        }
        if (cascade == BF_SHADOW_FAR_LAYER) {
            cascade = max(int(scb.data.params.x + 0.5) - 1, 0);
        } else if (cascade <= 0) {
            return 1.0;
        } else {
            cascade -= 1;
        }
    }
    if (!in_bounds) return 1.0;

    float bias = texelWorld * (1.0 + 2.0 * (1.0 - clamp(NoL, 0.0, 1.0))) / depthScale;
    float receiver = p.z - bias;
    ivec2 mapSize = ivec2(int(scb.data.params2.y + 0.5));
    ivec3 tc = ivec3(clamp(ivec2(uv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade);
    float sDepth = texelFetch(shadowMap, tc, 0).r;
    bool lit = receiver <= sDepth;
    if (hasDynamic) {
        float dDepth = texelFetch(shadowMapDynamic, tc, 0).r;
        lit = lit && receiver <= dDepth;
    }
    return lit ? 1.0 : 0.0;
}

#define GET_SHADOW_CASCADE(addr) (addr).data

#endif
