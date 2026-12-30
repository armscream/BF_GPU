#ifndef BF_GPU_INCLUDES_COMMON_SHADOW_CASCADE_GLSL
#define BF_GPU_INCLUDES_COMMON_SHADOW_CASCADE_GLSL

// Per-frame directional cascade table shared by the shadow vertex pass (one
// matrix) and the shading pass (all matrices + PCSS parameters). The host
// uploads one Gpu_Shadow_Cascade_Data value through a storage buffer and puts
// its device address in the push constant.
struct ShadowCascadeData {
    mat4 viewProj[4];
    // Far view-depth of each cascade (positive view-space units).
    vec4 splitDistance;
    // World units per shadow-map texel, per cascade.
    vec4 texelWorld;
    // Full world-space width of the fitted cascade, per cascade.
    vec4 extent;
    // Orthographic light-view near/far distances, per cascade.
    vec4 depthNear;
    vec4 depthFar;
    // x = active cascade count, y = tan(angular_radius) * softness,
    // z = cascade blend band (fraction), w = maximum PCSS radius in UV.
    vec4 params;
    // x = 1 / shadow map size (texel size in UV), y = shadow map size,
    // z = 1 when the low-tier 4/2 PCSS kernel is active.
    vec4 params2;
};

layout(buffer_reference, std430) readonly buffer ShadowCascadeBuffer {
    ShadowCascadeData data;
};

// PCSS: blocker search -> penumbra estimate -> variable-radius PCF. Shared by
// Traditional.frag and the terrain shaders. `pcfTaps` is the quality knob (0 =
// off); `enabled` lets the receiver skip the pass when no shadow map was rendered.
const vec2 BF_PCSS_VOGEL16[16] = vec2[16](
    vec2( 0.176777,  0.000000),
    vec2(-0.225772,  0.206826),
    vec2( 0.034558, -0.393771),
    vec2( 0.284571,  0.371173),
    vec2(-0.522223, -0.092374),
    vec2( 0.494695, -0.314685),
    vec2(-0.165466,  0.615525),
    vec2(-0.315561, -0.607594),
    vec2( 0.684642,  0.250030),
    vec2(-0.712256,  0.294009),
    vec2( 0.343354, -0.733729),
    vec2( 0.253730,  0.808932),
    vec2(-0.764746, -0.443186),
    vec2( 0.897134, -0.197232),
    vec2(-0.547507,  0.778772),
    vec2(-0.126487, -0.976090)
);

vec2 bf_pcss_disk(int i, int n, float c, float s) {
    int idx = min((i * 16) / max(n, 1), 15);
    vec2 p = BF_PCSS_VOGEL16[idx];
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

int bf_pcss_select_cascade(ShadowCascadeBuffer scb, float viewDepth, float noise) {
    int count = int(scb.data.params.x + 0.5);
    for (int i = 0; i < 4; ++i) {
        if (i >= count) break;
        float split = scb.data.splitDistance[i];
        if (viewDepth <= split) {
            int cascade = i;
            float band = scb.data.params.z;
            if (band > 0.0 && i + 1 < count) {
                float edge = split * (1.0 - band);
                if (viewDepth > edge) {
                    float t = smoothstep(edge, split, viewDepth);
                    if (t > noise) cascade = i + 1;
                }
            }
            return cascade;
        }
    }
    return -1;
}

// Each quality tier gets compile-time tap counts so the driver can unroll the
// blocker and visibility loops and overlap their texture fetches. The math and
// accumulation order are identical to the runtime-bound loop version.
#define BF_PCSS_KERNEL(NAME, TAPS, BLOCKERS) \
float NAME( \
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, \
    vec2 uv, int cascade, float receiver, \
    float depthScale, float sunTan, float extent, \
    float texelUV, float maxRadiusUV, float rc, float rs, ivec2 mapSize \
) { \
    float searchUV = maxRadiusUV; \
    float blockerSum = 0.0; \
    float blockerCount = 0.0; \
    for (int i = 0; i < BLOCKERS; ++i) { \
        vec2 offset = bf_pcss_disk(i, BLOCKERS, rc, rs) * searchUV; \
        vec2 suv = clamp(uv + offset, 0.0, 1.0); \
        ivec3 tc = ivec3(clamp(ivec2(suv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade); \
        float sDepth = texelFetch(shadowMap, tc, 0).r; \
        float dDepth = texelFetch(shadowMapDynamic, tc, 0).r; \
        if (sDepth < receiver) { \
            blockerSum += sDepth; \
            blockerCount += 1.0; \
        } \
        if (dDepth < receiver) { \
            blockerSum += dDepth; \
            blockerCount += 1.0; \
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
        float dDepth = texelFetch(shadowMapDynamic, tc, 0).r; \
        visible += (receiver <= sDepth && receiver <= dDepth) ? 1.0 : 0.0; \
    } \
    return visible / float(TAPS); \
}

BF_PCSS_KERNEL(bf_pcss_kernel_4_2, 4, 2)
BF_PCSS_KERNEL(bf_pcss_kernel_8_4, 8, 4)
BF_PCSS_KERNEL(bf_pcss_kernel_12_6, 12, 6)
BF_PCSS_KERNEL(bf_pcss_kernel_16_8, 16, 8)

#undef BF_PCSS_KERNEL

float bf_sample_directional_shadow(
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, ShadowCascadeBuffer scb,
    vec3 worldPos, vec3 n, float NoL, float viewDepth,
    int pcfTaps, bool enabled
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
        texelWorld = scb.data.texelWorld[cascade];
        extent = max(scb.data.extent[cascade], 1e-4);
        float depthNear = scb.data.depthNear[cascade];
        float depthFar = scb.data.depthFar[cascade];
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
        if (cascade <= 0) return 1.0;
        cascade -= 1;
    }
    if (!in_bounds) return 1.0;

    // Bias in world units scaled to the cascade's depth range; a fixed NDC bias
    // peter-panned on the far cascade.
    float bias = texelWorld * (1.0 + 2.0 * (1.0 - NoL)) / depthScale;
    float receiver = p.z - bias;
    float sunTan = max(scb.data.params.y, 1e-6);
    float texelUV = scb.data.params2.x;
    float maxRadiusUV = max(scb.data.params.w, texelUV);
    float angle = noise * 6.28318530718;
    float rc = cos(angle);
    float rs = sin(angle);
    // Nearest + clamp samplers: texelFetch selects the exact same texels as
    // textureLod at lod 0 without per-sample sampler state.
    ivec2 mapSize = ivec2(int(scb.data.params2.y + 0.5));

    if (scb.data.params2.z > 0.5) {
        return bf_pcss_kernel_4_2(
            shadowMap, shadowMapDynamic, uv, cascade, receiver,
            depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize);
    }
    if (pcfTaps >= 9) {
        return bf_pcss_kernel_16_8(
            shadowMap, shadowMapDynamic, uv, cascade, receiver,
            depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize);
    }
    if (pcfTaps >= 4) {
        return bf_pcss_kernel_12_6(
            shadowMap, shadowMapDynamic, uv, cascade, receiver,
            depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize);
    }
    return bf_pcss_kernel_8_4(
        shadowMap, shadowMapDynamic, uv, cascade, receiver,
        depthScale, sunTan, extent, texelUV, maxRadiusUV, rc, rs, mapSize);
}

// Cheap single-tap shadow used by thin-surface transmission (subsurface):
// evaluate the cascade like the PCSS path but fetch one static and one
// dynamic texel instead of a blocker/visibility kernel. Unlike the PCSS
// wrapper it still returns occlusion for a back-facing light (NoL <= 0), so
// a leaf's back side is darkened by whatever shadows the front.
float bf_sample_directional_shadow_simple(
    sampler2DArray shadowMap, sampler2DArray shadowMapDynamic, ShadowCascadeBuffer scb,
    vec3 worldPos, vec3 n, float NoL, float viewDepth,
    bool enabled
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
        texelWorld = scb.data.texelWorld[cascade];
        float depthNear = scb.data.depthNear[cascade];
        float depthFar = scb.data.depthFar[cascade];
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
        if (cascade <= 0) return 1.0;
        cascade -= 1;
    }
    if (!in_bounds) return 1.0;

    float bias = texelWorld * (1.0 + 2.0 * (1.0 - clamp(NoL, 0.0, 1.0))) / depthScale;
    float receiver = p.z - bias;
    ivec2 mapSize = ivec2(int(scb.data.params2.y + 0.5));
    ivec3 tc = ivec3(clamp(ivec2(uv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade);
    float sDepth = texelFetch(shadowMap, tc, 0).r;
    float dDepth = texelFetch(shadowMapDynamic, tc, 0).r;
    return (receiver <= sDepth && receiver <= dDepth) ? 1.0 : 0.0;
}

#define GET_SHADOW_CASCADE(addr) (addr).data

#endif
