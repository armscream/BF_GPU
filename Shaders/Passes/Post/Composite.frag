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
#include "../../Includes/Common/Light.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Bindings 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11 of the static post set, plus 12 scope display.
layout(set = 0, binding = 0) uniform sampler2D compositeSource;
layout(set = 0, binding = 1) uniform sampler2D compositeBloom;
layout(set = 0, binding = 3) uniform sampler2D compositeDepth;
layout(set = 0, binding = 4) uniform sampler2D compositeAO;
layout(set = 0, binding = 6) uniform sampler2D compositeAORaw;
layout(set = 0, binding = 7) uniform sampler2D compositeHiz;
layout(set = 0, binding = 8) uniform sampler2DArray compositeShadow;
layout(set = 0, binding = 9) uniform sampler2D compositeOverdraw;
layout(set = 0, binding = 10) uniform sampler2D compositeThermal;
layout(set = 0, binding = 11) uniform sampler2D compositeHistory;
layout(set = 0, binding = 12) uniform sampler2D compositeScope;
layout(set = 0, binding = 13) uniform sampler2D compositeNoise;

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
const uint BF_POST_FLAG_SCOPE         = 1u << 7u;
const uint BF_POST_FLAG_SCOPE_OVERLAY = 1u << 8u;
const uint BF_POST_FLAG_NOISE         = 1u << 9u;
const float BF_NVG_NOISE_SIZE         = 256.0;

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

// ---------------------------------------------------------------------------
// Anti-gamma guard and NVG overlay.
// ---------------------------------------------------------------------------

float bf_grain_hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 bf_grain(vec2 fragCoord, float time) {
    vec2 p = floor(fragCoord);
    float t = mod(floor(time * 60.0), 4096.0);
    return vec3(
        bf_grain_hash(p + vec2(t * 13.0, t * 7.0)),
        bf_grain_hash(p + vec2(37.0, t * 11.0)),
        bf_grain_hash(p + vec2(t * 5.0, 73.0))) - 0.5;
}

// Four independent uniform channels from the tileable noise texture, shifted by
// a per-frame offset. Falls back to four hashes when the texture is unavailable.
vec4 bf_nvg_noise_sample(vec2 cell, float t) {
    if ((pc.flags & BF_POST_FLAG_NOISE) != 0u) {
        vec2 foff = floor(vec2(
            bf_grain_hash(vec2(t, 1.0)),
            bf_grain_hash(vec2(t, 2.0))) * BF_NVG_NOISE_SIZE);
        vec2 uv = (floor(cell) + foff + vec2(0.5)) / BF_NVG_NOISE_SIZE;
        return texture(compositeNoise, uv);
    }
    return vec4(
        bf_grain_hash(cell + vec2(t * 13.0, t * 7.0)),
        bf_grain_hash(cell * 1.31 + vec2(t * 11.0 + 37.0, 53.0)),
        bf_grain_hash(cell * 0.73 + vec2(71.0, t * 5.0 + 29.0)),
        bf_grain_hash(cell * 1.17 + vec2(t * 3.0 + 13.0, 97.0)));
}

// Bilinear variant for smooth/blobby spatial sampling; integer cells still
// land on texel centres, matching bf_nvg_noise_sample exactly.
vec4 bf_nvg_noise_sample_smooth(vec2 cell, float t) {
    if ((pc.flags & BF_POST_FLAG_NOISE) != 0u) {
        vec2 foff = floor(vec2(
            bf_grain_hash(vec2(t, 1.0)),
            bf_grain_hash(vec2(t, 2.0))) * BF_NVG_NOISE_SIZE);
        vec2 uv = (cell + foff + vec2(0.5)) / BF_NVG_NOISE_SIZE;
        return texture(compositeNoise, uv);
    }
    vec2 c = floor(cell);
    return vec4(
        bf_grain_hash(c + vec2(t * 13.0, t * 7.0)),
        bf_grain_hash(c * 1.31 + vec2(t * 11.0 + 37.0, 53.0)),
        bf_grain_hash(c * 0.73 + vec2(71.0, t * 5.0 + 29.0)),
        bf_grain_hash(c * 1.17 + vec2(t * 3.0 + 13.0, 97.0)));
}

// Smooth value noise in [0, 1] for stationary/spatial fields.
float bf_nvg_value_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = bf_grain_hash(i);
    float b = bf_grain_hash(i + vec2(1.0, 0.0));
    float c = bf_grain_hash(i + vec2(0.0, 1.0));
    float d = bf_grain_hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Zero-mean, unit-variance Gaussian approximation from the four uniform
// texture channels (Irwin-Hall), one texture fetch.
float bf_grain_gaussian(vec2 cell, float t) {
    vec4 n = bf_nvg_noise_sample(cell, t);
    return clamp((n.r + n.g + n.b + n.a - 2.0) * 1.7320508, -3.0, 3.0);
}

// Smooth grain coordinates for high-resolution screens: rotated off the
// screen axes and warped by smooth value noise so the bilinear noise texture
// reads as irregular blobs instead of a square cell lattice.
vec2 bf_nvg_grain_coord(vec2 displayCoord, float cellPx) {
    vec2 p = displayCoord / max(cellPx, 0.35);
    vec2 q = mat2(0.8660254, -0.5, 0.5, 0.8660254) * p;
    vec2 warp = vec2(
        bf_nvg_value_noise(p * 0.19 + vec2(3.1, 7.7)),
        bf_nvg_value_noise(p * 0.19 + vec2(13.7, 1.3))) - 0.5;
    return q + warp * 1.6;
}

// Coarse tube screens resolve discrete rounded phosphor spots: splat jittered
// round Gaussian sites on the display-space lattice. Sites are fixed for the
// screen while their amplitudes refresh with the grain frame, giving isolated
// rounded grains instead of continuous value-noise ridges.
float bf_nvg_grain_spots(vec2 displayCoord, float cellPx, float t) {
    const float SPOT_SIGMA = 0.29;
    vec2 p = displayCoord / max(cellPx, 0.35);
    vec2 base = floor(p);
    float acc = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 c = base + vec2(float(x), float(y));
            vec2 site = c + vec2(0.5) + (vec2(
                bf_grain_hash(c + 3.0),
                bf_grain_hash(c + 7.0)) - 0.5) * 0.60;
            vec2 d = p - site;
            float w = exp(-dot(d, d) / (2.0 * SPOT_SIGMA * SPOT_SIGMA));
            float amp = (bf_grain_hash(c + vec2(t * 37.0, t * 17.0) + 13.0) +
                         bf_grain_hash(c + vec2(t * 11.0, t * 29.0) + 23.0) - 1.0) * 2.4494897;
            acc += amp * w;
        }
    }
    // Mean variance of the spot field for unit-variance amplitudes is
    // pi * sigma^2; normalise so average grain strength matches the lattice.
    return clamp(acc * (0.5641896 / SPOT_SIGMA), -3.0, 3.0);
}

float bf_nvg_grain_at(vec2 grainCoord, float t) {
    vec4 n = bf_nvg_noise_sample_smooth(grainCoord, t);
    float g = (n.r + n.g + n.b + n.a - 2.0) * 1.7320508;
    // Normalise the bilinear filter's position-dependent variance so grain
    // stays stationary as blobs interpolate between texels.
    vec2 f = fract(grainCoord);
    float w2 = (f.x * f.x + (1.0 - f.x) * (1.0 - f.x)) *
               (f.y * f.y + (1.0 - f.y) * (1.0 - f.y));
    return clamp(g * inversesqrt(max(w2, 1.0e-4)), -3.0, 3.0);
}

// Two-octave blobby grain for modern screens; coarse/legacy screens use
// discrete jittered spots instead.
float bf_nvg_grain_sample(
    vec2 displayCoord, float cellPx, float pixelated, float t
) {
    if (pixelated > 0.5) return bf_nvg_grain_spots(displayCoord, cellPx, t);
    vec2 grainCoord = bf_nvg_grain_coord(displayCoord, cellPx);
    float g0 = bf_nvg_grain_at(grainCoord, t);
    float g1 = bf_nvg_grain_at(grainCoord * 1.73 + vec2(29.0, 11.0), t);
    return clamp(g0 * 0.78 + g1 * 0.63, -3.0, 3.0);
}

// Phosphor decay time constants from the time to 10% afterglow.
float bf_nvg_decay_tau(float timeMs) {
    return max(timeMs * 0.0004342945, 1.0e-5);
}

// Two-component phosphor afterglow shared by persistence, grain cadence and
// photon events. `slowMix` is the fraction of emission in the slow tail.
float bf_nvg_decay_curve(float ageSec, float fastTau, float slowTau, float slowMix) {
    float fast = exp(-ageSec / fastTau);
    if (slowMix <= 0.0) return fast;
    return mix(fast, exp(-ageSec / slowTau), slowMix);
}

// Sparse photon speckle and bright photon events. Each display-space cell runs
// a continuous Poisson-like stream: one event per cycle with a hashed birth
// instant, decaying with the tube's phosphor afterglow. Current and previous
// cycles overlap so events fade across cycle boundaries, and long-persistence
// tubes add a wider, lingering halo around bright events. Chances are the
// equivalent per-frame occupancies and radii are in displayed pixels, tied to
// the tube's grain/PSF rather than the render target resolution.
vec2 bf_nvg_photon_events(
    vec2 displayCoord, float targetPx, float time,
    float sparkChance, float brightChance,
    float sparkRadiusPx, float brightRadiusPx,
    float fastMs, float slowMs, float slowMix
) {
    float cellPx = max(48.0, 32.0 * targetPx);
    vec2 cellPos = displayCoord / cellPx;
    vec2 cell = floor(cellPos);
    vec2 local = fract(cellPos) - 0.5;
    // Same two-component phosphor decay as persistence; keep a minimum 8 ms
    // persistence so single flashes remain visible at 60 Hz.
    float fastTau = max(bf_nvg_decay_tau(fastMs), 0.008);
    float slowWeight = slowMs > 0.0 ? clamp(slowMix, 0.0, 1.0) : 0.0;
    float slowTau = slowWeight > 0.0 ? max(bf_nvg_decay_tau(slowMs), 0.008) : fastTau;
    float life = 3.0 * max(fastTau, slowTau);
    float endDecay = bf_nvg_decay_curve(life, fastTau, slowTau, slowWeight);
    float rawArea = (1.0 - slowWeight) * fastTau * (1.0 - exp(-life / fastTau)) +
        slowWeight * slowTau * (1.0 - exp(-life / slowTau));
    float pulseArea = max(
        (rawArea - endDecay * life) / max(1.0 - endDecay, 1.0e-4), 1.0e-5);
    // Convert per-frame occupancy into a cycle probability whose decaying pulse
    // keeps the same mean brightness.
    float cycleScale = life / pulseArea;
    float sparkCycle = 1.0 - exp(-sparkChance * cycleScale);
    float brightCycle = 1.0 - exp(-brightChance * cycleScale);
    float afterglow = smoothstep(0.010, 0.060, max(fastMs, slowMs) * 0.001);
    float radiusSpark = min(sparkRadiusPx / cellPx, 0.22);
    float radiusBright = min(brightRadiusPx / cellPx, 0.26);
    float radiusHalo = min(radiusBright * mix(1.6, 3.0, afterglow), 0.42);
    float cyclePos = time / life;
    float cycle = floor(cyclePos);
    float cycleFrac = fract(cyclePos);
    vec2 events = vec2(0.0);
    for (int i = 0; i < 2; ++i) {
        float idx = mod(cycle - float(i), 4096.0);
        vec4 rnd = bf_nvg_noise_sample(cell, idx);
        bool sparkOn = rnd.r < sparkCycle;
        bool brightOn = rnd.g < brightCycle;
        if (!sparkOn && !brightOn) continue;
        float age = (cycleFrac + float(i) - rnd.b) * life;
        if (age < 0.0 || age >= life) continue;
        float env = clamp(
            (bf_nvg_decay_curve(age, fastTau, slowTau, slowWeight) - endDecay) /
            max(1.0 - endDecay, 1.0e-4), 0.0, 1.0);
        if (env <= 0.0) continue;
        if (sparkOn) {
            vec2 jitter = vec2(
                bf_grain_hash(cell + idx * vec2(37.0, 17.0) + 3.0),
                bf_grain_hash(cell + idx * vec2(11.0, 29.0) + 7.0)) * 2.0 - 1.0;
            vec2 center = jitter * max(0.5 - radiusSpark, 0.0);
            float spot = 1.0 - smoothstep(radiusSpark * 0.35, radiusSpark, length(local - center));
            events.x += env * spot * (0.55 + 0.45 * rnd.a);
        }
        if (brightOn) {
            vec2 jitter = vec2(
                bf_grain_hash(cell + idx * vec2(53.0, 19.0) + 17.0),
                bf_grain_hash(cell + idx * vec2(23.0, 41.0) + 29.0)) * 2.0 - 1.0;
            vec2 center = jitter * max(0.5 - radiusHalo, 0.0);
            float dist = length(local - center);
            float core = 1.0 - smoothstep(radiusBright * 0.30, radiusBright, dist);
            float halo = 1.0 - smoothstep(radiusHalo * 0.25, radiusHalo, dist);
            float brightness = 0.70 + 0.30 * rnd.a;
            events.y += brightness * (env * core + sqrt(env) * halo * afterglow * 0.45);
        }
    }
    return events;
}

// True-black encode pixels at or below the floor, then add grain only in the
// dim band above the floor and below the knee. True-black pixels stay zero so
// an external gamma ramp has nothing to lift; normal viewers keep their look.
vec3 bf_anti_gamma(
    vec3 color, vec2 fragCoord, float time,
    float blackFloor, float noiseStrength, float noiseKnee
) {
    if (blackFloor <= 0.0 && noiseStrength <= 0.0) return color;
    float lum = max(dot(color, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    float floorLum = max(blackFloor, 1.0e-6);
    if (lum < floorLum) return vec3(0.0);
    if (noiseStrength > 0.0) {
        float knee = max(noiseKnee, floorLum + 1.0e-5);
        float mask = 1.0 - smoothstep(floorLum, knee, lum);
        if (mask > 0.0) {
            vec3 n = bf_grain(fragCoord, time);
            color = max(color + n * (noiseStrength * mask), vec3(0.0));
        }
    }
    return color;
}

// Phosphor output colours linearized for the sRGB swapchain. Host enum order:
// 0 P43 green, 1 P45 white, 2 P20 yellow-green, 3 P45 whites with a cool blue
// pigment (the cyan/teal cast some Gen 3 white tubes show).
vec3 bf_phosphor_color(uint id) {
    if (id == 1u) return vec3(0.890);
    if (id == 2u) return vec3(0.448, 0.787, 0.033);
    if (id == 3u) return vec3(0.170, 0.660, 0.720);
    return vec3(0.0509, 0.890, 0.0509);
}

// Optical low-pass for the tube's resolving limit. Lower lp/mm widens the PSF;
// 64 lp/mm is the reference tube resolution. Applied to the tube's scene sample
// only so the area outside the eyepiece keeps the sharp scene.

// Sparse ion-strike scintillation. Filmless tubes carry the highest sensitivity.
// Coordinates are in displayed pixels so the spot size is stable on screen.
float bf_ion_strike(vec2 displayCoord, float time, float sensitivity) {
    if (!(sensitivity > 0.0)) return 0.0;
    const float cellSize = 56.0;
    vec2 cell = floor(displayCoord / cellSize);
    vec2 local = fract(displayCoord / cellSize) - 0.5;
    float seed = bf_grain_hash(cell + 17.0);
    float chance = step(1.0 - sensitivity * 0.02, seed);
    vec2 jitter = vec2(bf_grain_hash(cell + 3.1), bf_grain_hash(cell + 7.7)) - 0.5;
    float spot = 1.0 - smoothstep(0.02, 0.10, length(local - jitter * 0.5));
    float twinkle = 0.35 + 0.65 * step(0.5, bf_grain_hash(cell + floor(time * 18.0)));
    return chance * spot * twinkle;
}

// Static fixed-pattern noise from the tube's phosphor screen / photocathode:
// fine per-cell offsets plus smooth medium and broad mottling, locked to the
// displayed tube so it never animates with the grain frames.
float bf_nvg_fixed_pattern(vec2 displayCoord, float cellPx) {
    vec2 p = displayCoord / max(cellPx, 0.35);
    float fine = bf_grain_hash(floor(p) * 0.37 + 11.0) - 0.5;
    float mid = bf_nvg_value_noise(vec2(p.y, -p.x) * 0.29 + vec2(4.1, 8.3)) - 0.5;
    float broad = bf_nvg_value_noise(p * vec2(0.11, 0.083) + vec2(17.7, 5.9)) - 0.5;
    return fine * 0.60 + mid * 0.85 + broad * 0.75;
}

// Fixed tube-screen blemishes. Positions and sizes are in display-normalised
// space so they stay locked to the tube and keep a consistent size regardless
// of render resolution or scope magnification. Newer high-resolution tubes
// carry fewer and smaller spots.
float bf_nvg_blemish_mask(vec2 uv, FrameContextBuffer ctx) {
    float strength = clamp(ctx.data.nvgBlemishStrength, 0.0, 1.0);
    if (strength <= 0.001) return 0.0;
    vec2 screen = max(vec2(ctx.data.screenWidth, ctx.data.screenHeight), vec2(1.0));
    float aspect = screen.x / screen.y;
    const float cell = 0.07;
    vec2 cellP = uv * vec2(aspect, 1.0) / cell;
    vec2 id = floor(cellP);
    vec2 local = fract(cellP) - 0.5;
    float seed = bf_grain_hash(id + 61.0);
    float chance = 0.012 + strength * 0.10;
    if (seed > chance) return 0.0;
    float lp = max(ctx.data.nvgResolutionLp, 1.0);
    float quality = clamp(lp / 68.0, 0.55, 1.15);
    float radius = 0.055 / quality;
    vec2 off = (vec2(bf_grain_hash(id + 1.3), bf_grain_hash(id + 5.9)) - 0.5) * 0.35;
    float spot = 1.0 - smoothstep(radius * 0.75, radius * 1.25, length(local - off));
    return spot;
}

vec3 bf_nvg_apply_blemishes(vec3 color, vec2 uv, bool scopeFull, FrameContextBuffer ctx) {
    // Tube mask first so pixels outside the eyepiece skip the 5-hash blemish test.
    float tubeMask = 1.0;
    if (!scopeFull) {
        float aspect = ctx.data.screenWidth / max(ctx.data.screenHeight, 1.0);
        float radius = max(ctx.data.nvgTubeMaskRadius, 0.05);
        float soft = max(ctx.data.nvgTubeMaskSoftness, 0.001);
        vec2 pc = (uv - vec2(0.5)) * vec2(aspect, 1.0);
        tubeMask = 1.0 - smoothstep(radius - soft, radius + soft, length(pc));
    }
    if (tubeMask <= 0.0) return color;
    float blemish = bf_nvg_blemish_mask(uv, ctx);
    if (blemish <= 0.0) return color;
    float strength = clamp(ctx.data.nvgBlemishStrength, 0.0, 1.0);
    return color * (1.0 - blemish * tubeMask * (0.65 + 0.30 * strength));
}

// Linear view-space distance of the scene sample behind `src`. Depth and the
// camera binding always pair up with the current source target: the scope
// auxiliary depth + scope camera in an auxiliary scope pass, or the main
// depth + main camera otherwise.
float bf_nvg_scene_distance(vec2 src, FrameContextBuffer ctx) {
    uint camDense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (camDense == INVALID_INDEX) return 0.0;
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, camDense);
    float rawDepth = texture(compositeDepth, src).r;
    vec3 viewPos = ReconstructViewPosition(src, rawDepth, cam.projVulkanInv);
    return max(-viewPos.z, 0.05);
}

// Maps target UV to source UV. Lens distortion and chromatic aberration live on
// the scope overlay instead.
vec2 bf_nvg_src_uv(vec2 uv, float invMag) {
    return clamp(vec2(0.5) + (uv - vec2(0.5)) * invMag, vec2(0.001), vec2(0.999));
}

// Samples the scene through the tube's resolving limit (optical low-pass) and
// the focus ring's depth of field. PSF and CoC are defined in displayed pixels
// / display-height fractions and converted to target UV, so they stay stable
// across the supersampled auxiliary target and the main view.
vec3 bf_nvg_sample_scene(
    vec2 uv, FrameContextBuffer ctx, float exposure, float invMag,
    float display_px_per_target_px, float display_uv_scale
) {
    vec2 src = bf_nvg_src_uv(uv, invMag);
    vec3 col = texture(compositeSource, src).rgb;

    float lp = max(ctx.data.nvgResolutionLp, 1.0);
    vec2 texel = 1.0 / max(vec2(ctx.data.screenWidth, ctx.data.screenHeight), vec2(1.0));
    // 68 lp/mm reference resolves about one displayed pixel; lower lp/mm tubes
    // widen the PSF inversely.
    float psf_display_px = clamp(68.0 / lp, 0.45, 2.6) * 0.9;
    float step_target_px = psf_display_px / max(display_px_per_target_px, 0.05);
    vec2 step_uv = texel * step_target_px * invMag;
    if (step_target_px > 0.05) {
        vec3 acc = col * 2.0;
        acc += texture(compositeSource, clamp(src + vec2(step_uv.x, 0.0), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeSource, clamp(src - vec2(step_uv.x, 0.0), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeSource, clamp(src + vec2(0.0, step_uv.y), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeSource, clamp(src - vec2(0.0, step_uv.y), vec2(0.001), vec2(0.999))).rgb;
        col = acc / 6.0;
    }

    // Thin-lens depth of field: CoC diameter on the image plane is
    // A * |1/d - 1/s| * s / (s - f); expressed as a fraction of image height
    // for a tube-like 40 degree objective (f = 26 mm, f/1.2).
    float focusDistance = ctx.data.scopeFocusDistance;
    if (focusDistance > 0.0) {
        float sceneDistance = bf_nvg_scene_distance(src, ctx);
        const float FOCAL = 0.026;
        const float APERTURE = 0.026 / 1.2;
        const float HALF_FOV_TAN = 0.364;
        float s = max(focusDistance, 0.05);
        float d = max(sceneDistance, 0.05);
        float diopt = abs(1.0 / d - 1.0 / s);
        float coc_fraction = APERTURE * diopt * s /
            (2.0 * HALF_FOV_TAN * max(s - FOCAL, 0.05));
        // Radius in target UV (the target square maps to a lens circle of
        // 2 * lens_radius display heights, captured by display_uv_scale).
        float blur_uv = 0.5 * coc_fraction * display_uv_scale * invMag;
        if (blur_uv > 0.00015) {
            const int DOF_TAPS = 8;
            vec3 acc = col;
            for (int i = 0; i < DOF_TAPS; ++i) {
                float fi = float(i) + 0.5;
                float r = sqrt(fi / float(DOF_TAPS)) * blur_uv;
                float angle = fi * 2.39996323;
                vec2 off = vec2(cos(angle), sin(angle)) * r;
                acc += texture(compositeSource, clamp(src + off, vec2(0.001), vec2(0.999))).rgb;
            }
            col = acc / float(DOF_TAPS + 1);
        }
    }
    return col * exposure;
}

// Per-neighbour tube overexposure: only scene samples above the autogate knee
// scatter into the halo, normalized to the output headroom. Midtones stay
// clean while bright sources bloom strongly as they approach saturation.
float bf_nvg_overexposure(
    vec2 uv, FrameContextBuffer ctx, float exposure,
    float effectiveGain, float glareKnee, float glareRange
) {
    vec3 s = texture(compositeSource, clamp(uv, vec2(0.001), vec2(0.999))).rgb;
    float lum = max(dot(s, vec3(0.2126, 0.7152, 0.0722)), 0.0) * exposure;
    float lux = lum * ctx.data.nvgInputScale + ctx.data.nvgEbiLux;
    float x = max(lux * effectiveGain - glareKnee, 0.0) / max(glareRange, 1.0e-4);
    return x / (1.0 + x);
}

// One 6-tap ring of a multi-scale tube glare kernel. `radius` is in display
// heights; `rotation` staggers the rings so the combined 18 taps cover a smooth
// halo instead of a single visible ring.
float bf_nvg_glare_ring(
    vec2 src, float radius, float uv_scale, float aspect, float rotation,
    FrameContextBuffer ctx, float exposure,
    float effectiveGain, float glareKnee, float glareRange
) {
    float acc = 0.0;
    for (int i = 0; i < 6; ++i) {
        float ang = float(i) * 1.04719755 + rotation;
        vec2 off = vec2(cos(ang) * radius * uv_scale / aspect,
                        sin(ang) * radius * uv_scale);
        acc += bf_nvg_overexposure(src + off, ctx, exposure,
            effectiveGain, glareKnee, glareRange);
    }
    return acc * (1.0 / 6.0);
}

// Multi-scale tube glare: tight halation, medium phosphor bloom and a wide,
// low-amplitude veiling haze. Works from the HDR source in both the main and
// auxiliary scope composites, so scope NVG needs no main bloom target.
float bf_nvg_tube_glare(
    vec2 src, FrameContextBuffer ctx, float exposure,
    float effectiveGain, float glareKnee, float glareRange,
    float display_uv_scale, float invMag
) {
    float aspect = ctx.data.screenWidth / max(ctx.data.screenHeight, 1.0);
    float uv_scale = display_uv_scale * invMag;
    float tight = bf_nvg_glare_ring(src, 0.0065, uv_scale, aspect, 0.0,
        ctx, exposure, effectiveGain, glareKnee, glareRange);
    float medium = bf_nvg_glare_ring(src, 0.019, uv_scale, aspect, 0.34906585,
        ctx, exposure, effectiveGain, glareKnee, glareRange);
    float veil = bf_nvg_glare_ring(src, 0.055, uv_scale, aspect, 0.6981317,
        ctx, exposure, effectiveGain, glareKnee, glareRange);
    return tight * 0.45 + medium * 0.35 + veil * 0.20;
}

// Image-intensifier transfer for the current duty cycle: scene lux -> cd/m2,
// soft-knee autogate compression, output clamp, EBI/black floor, halo, noise
// stack and optical tube framing. Returns rgb in the tube circle and mask in a.
// `persistValue` is the sqrt-encoded pre-glare tube image written to the
// display alpha channel for the next frame's phosphor history.
vec4 bf_nvg_overlay(
    vec2 uv, vec2 fragCoord, float time, float exposure,
    FrameContextBuffer ctx, NVG_AutogateBuffer gate, vec3 bloom,
    bool scopeFull, float invMag, float display_px_per_target_px, float display_uv_scale,
    float persistKeep, out float persistValue
) {
    float mask = 1.0;
    if (!scopeFull) {
        float aspect = ctx.data.screenWidth / max(ctx.data.screenHeight, 1.0);
        float radius = max(ctx.data.nvgTubeMaskRadius, 0.05);
        float soft = max(ctx.data.nvgTubeMaskSoftness, 0.001);
        vec2 pc = (uv - vec2(0.5)) * vec2(aspect, 1.0);
        mask = 1.0 - smoothstep(radius - soft, radius + soft, length(pc));
    }

    vec3 sceneCol = bf_nvg_sample_scene(
        uv, ctx, exposure, invMag, display_px_per_target_px, display_uv_scale);
    float lum = max(dot(sceneCol, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    float sceneLux = lum * ctx.data.nvgInputScale + ctx.data.nvgEbiLux;

    float duty = gate.dutyCycle > 0.0 ? clamp(gate.dutyCycle, ctx.data.nvgDMin, 1.0) : 1.0;
    float gateFlicker = 1.0 + ctx.data.nvgGateFlicker * sin(gate.flickerPhase) * 0.35;
    float effectiveGain = ctx.data.nvgGain * duty * gateFlicker;
	    float outputMax = max(ctx.data.nvgOutputMax, 1.0);
	    float knee = clamp(ctx.data.nvgAutogateKnee, 0.05, 0.98) * outputMax;
	    // Nominal tube gain is the reference. Above it the soft knee opens so extra
	    // electron multiplication still lifts shadow/midtone detail instead of
	    // compressing it away; noise and photon speckle grow separately below.
	    float gainNorm = ctx.data.nvgGain / max(ctx.data.nvgGainNominal, 1.0);
	    float excessGain = max(gainNorm - 1.0, 0.0);
	    float effectiveKnee = knee * min(1.0 + excessGain * 0.65, 2.5);
	    float tubeOut = sceneLux * effectiveGain;
	    tubeOut = effectiveKnee * log(1.0 + tubeOut / max(effectiveKnee, 1.0e-4));
	    tubeOut = min(tubeOut, outputMax);
	    float outNorm = tubeOut / outputMax;
	    // EffectiveKnee can open above outputMax at high gain; clamp the glare
	    // threshold so highlights still bloom as the tube saturates.
	    float glareKnee = min(effectiveKnee, outputMax * 0.95);
	    float glareRange = max(outputMax - glareKnee, outputMax * 0.05);

    // Bright-source blackout only applies to autogated tubes; non-gated
    // legacy tubes (P20) saturate and bloom instead of dimming the screen.
    if (ctx.data.nvgAutogateEnabled != 0u) {
        outNorm *= 1.0 - clamp(gate.brightExposure * ctx.data.nvgBlackoutStrength, 0.0, 0.95);
    }

    // Two-component phosphor persistence: the fast component follows the
    // current tube image, while the slow tail carries history in alpha. Both
    // share the decay components used by grain cadence and photon afterglow.
    float slowMs = max(ctx.data.nvgDecaySlowMs, 0.0);
    float slowMix = slowMs > 0.0 ? clamp(ctx.data.nvgDecaySlowMix, 0.0, 1.0) : 1.0;
    float currentOut = max(outNorm, 0.0);
    float slowOut = currentOut;
    if (persistKeep > 0.0) {
        float prev = texture(compositeHistory, uv).a;
        slowOut = max(slowOut, prev * prev * persistKeep);
    }
    persistValue = sqrt(clamp(slowOut, 0.0, 1.0));
    outNorm = mix(currentOut, slowOut, slowMix);

    // Halation from bright sources: multi-scale tube-space glare plus the input
    // scene bloom when that pass is active for this target. Bright-exposure
    // pulses boost the glare while autogate blackout dims gated tubes.
    float halo = max(dot(bloom, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    float tubeGlare = 0.0;
    if (ctx.data.nvgHaloStrength > 0.001) {
        tubeGlare = bf_nvg_tube_glare(
            bf_nvg_src_uv(uv, invMag), ctx, exposure,
            effectiveGain, glareKnee, glareRange, display_uv_scale, invMag);
    }
    float glareBoost = 1.0 + 0.65 * clamp(gate.brightExposure, 0.0, 1.0);
    outNorm += (halo * 0.55 + tubeGlare * 0.90) * ctx.data.nvgHaloStrength * glareBoost;
    outNorm = clamp(outNorm, 0.0, 1.0);

    float blackFloor = clamp(ctx.data.nvgBlackFloor, 0.0, 1.0);
    float level = blackFloor + (1.0 - blackFloor) * outNorm;
    // Tube resolution sets the phosphor-grain scale: lower lp/mm tubes (Gen 2+,
    // P20) resolve coarser spots, and green/older tubes read grainier than
    // modern white ones. Bilinear sampling of a warped, noisy lattice keeps the
    // spots soft and irregular instead of square cells.
	    float lp = max(ctx.data.nvgResolutionLp, 1.0);
	    float resScale = clamp(68.0 / lp, 0.45, 2.6);
	    float greenTube = (ctx.data.nvgPhosphor == 0u || ctx.data.nvgPhosphor == 2u) ? 1.0 : 0.0;
	    float legacyTube = ctx.data.nvgPhosphor == 2u ? 1.0 : 0.0;
	    float grainSize = max(ctx.data.nvgGrainSize, 0.25);
	    // Grain is evaluated on the displayed pixel grid so it neither turns into
	    // shimmering sub-pixel noise in the supersampled scope target nor changes
	    // apparent size with target resolution.
	    vec2 displayCoord = fragCoord * max(display_px_per_target_px, 0.05);
	    float displayCellPx = max(resScale * grainSize * mix(1.0, 1.15, greenTube), 0.35);
	    float grainPixelated = max(legacyTube, step(2.2, displayCellPx));
    float frame = mod(floor(time * 60.0), 4096.0);

    // Intensifier noise stack: photon shot noise scales with sqrt(signal),
    // while the EBI/black floor and dim-scene scintillation set the noise in
    // shadows. sigma is the standard deviation of the output signal.
    float snr = max(ctx.data.nvgSnr, 1.0);
    float signal = max(outNorm, 0.0);
    float shotSigma = 0.18 * sqrt(signal) / snr;
    float floorSigma = blackFloor * 0.18;
    float dimSigma = 0.006 * (1.0 - signal) * max(resScale, 1.0);
    float sigma = shotSigma + floorSigma + dimSigma;
    sigma *= 1.0 + legacyTube * 0.20 * resScale + greenTube * 0.07 * resScale;
    // Pulsed operation loses SNR as the gate closes.
    sigma *= 1.0 + ctx.data.nvgGateNoise * (1.0 - duty);

	    // Phosphor persistence smooths the grain cadence using the same two-
	    // component decay: blend the component cadences by amplitude weight.
	    float decayFastMs = max(ctx.data.nvgDecayMs, 0.0);
	    float decaySlowMs = max(ctx.data.nvgDecaySlowMs, 0.0);
	    float decaySlowMix = decaySlowMs > 0.0 ? clamp(ctx.data.nvgDecaySlowMix, 0.0, 1.0) : 1.0;
	    float decaySlowRefMs = decaySlowMs > 0.0 ? decaySlowMs : decayFastMs;
	    float decayEffectiveMs = sqrt(
	        (1.0 - decaySlowMix) * decayFastMs * decayFastMs +
	        decaySlowMix * decaySlowRefMs * decaySlowRefMs);
	    float grainHz = decayEffectiveMs > 8.0 ? clamp(1000.0 / decayEffectiveMs, 12.0, 60.0) : 60.0;
	    float grain = bf_nvg_grain_sample(displayCoord, displayCellPx, grainPixelated, frame);
	    if (grainHz < 59.5) {
	        float grainPhase = time * grainHz;
	        float grainFrame0 = mod(floor(grainPhase), 4096.0);
	        float grainFrame1 = mod(grainFrame0 + 1.0, 4096.0);
	        float grainMix = fract(grainPhase);
	        float g0 = bf_nvg_grain_sample(displayCoord, displayCellPx, grainPixelated, grainFrame0);
	        float g1 = bf_nvg_grain_sample(displayCoord, displayCellPx, grainPixelated, grainFrame1);
	        grain = mix(g0, g1, grainMix) *
	            inversesqrt(grainMix * grainMix + (1.0 - grainMix) * (1.0 - grainMix));
	    }
	    float fixedNoise = bf_nvg_fixed_pattern(displayCoord, displayCellPx) * ctx.data.nvgFixedPattern;
    float strike = bf_ion_strike(displayCoord, time, ctx.data.nvgIonStrikeSensitivity);

	    // Scintillation noise follows the effective gain (manual gain and autogate
	    // duty), so high gain is visibly grainier and bright scenes gate quieter.
	    float effectiveGainRatio = max(effectiveGain / max(ctx.data.nvgGainNominal, 1.0), 0.05);
	    sigma *= sqrt(effectiveGainRatio);
	    // Tube degradation from the noise figure: relative excess inverse SNR,
	    // calibrated from the filmless reference down to the legacy P20. Inverse
	    // SNR tracks the photoelectron noise standard deviation linearly.
	    float invSnr = 1.0 / max(ctx.data.nvgSnr, 1.0);
	    float worse = clamp(
	        (invSnr - 1.0 / 30.5) / (1.0 / 17.5 - 1.0 / 30.5), 0.0, 1.0);
	    float targetPx = max(display_px_per_target_px, 0.05);
	    // Photon events are a sparse Poisson stream per display-space cell: worse-
	    // SNR tubes and higher effective gain produce more strikes. Bright scene
	    // light masks them, and their footprint stays sparse and small.
	    float photonGain = effectiveGainRatio;
	    float legacyBias = 1.0 + 0.5 * legacyTube;
	    float strikeVisibility = mix(1.0, 0.55, clamp(signal, 0.0, 1.0));
	    float sparkChance = clamp(
	        (0.012 + 0.045 * worse * worse) * pow(photonGain, 1.6) * legacyBias * strikeVisibility,
	        0.0, 0.40);
	    float brightChance = clamp(
	        (0.004 + 0.030 * worse * worse) * photonGain * photonGain * legacyBias * strikeVisibility,
	        0.0, 0.22);
	    // Saturating strikes track the tube's grain/PSF and widen modestly with
	    // effective gain; better tubes keep a tighter spot.
	    float strikeScale = min(
	        1.0 + 0.16 * min(max(photonGain - 1.0, 0.0), 4.0) * mix(0.35, 1.0, worse),
	        1.8);
	    float sparkRadiusPx = max(displayCellPx * 0.22 * strikeScale, 0.55);
	    float brightRadiusPx = max(displayCellPx * 0.30 * strikeScale, 0.80);
	    float sparkBaseChance = sparkChance;
	    float brightBaseChance = brightChance;
	    vec2 photons = bf_nvg_photon_events(
	        displayCoord, targetPx, time, sparkBaseChance, brightBaseChance,
	        sparkRadiusPx, brightRadiusPx,
	        ctx.data.nvgDecayMs, ctx.data.nvgDecaySlowMs, ctx.data.nvgDecaySlowMix);
	    float sparkle = photons.x;
	    float brightSparkle = photons.y;

	    float value = level + grain * sigma + fixedNoise * level * 0.07 + strike * 0.25 +
	        sparkle * 0.18 + brightSparkle * 1.35;
	    value = clamp(value, 0.0, 1.0);

    vec3 phosphor = bf_phosphor_color(ctx.data.nvgPhosphor);
    // Saturated green phosphor washes toward pale green/white in the hot core;
    // the surrounding halo stays phosphor-coloured because it is added before
    // the value is high.
    float hotCore = smoothstep(0.62, 0.99, value);
    float highlightDesat = hotCore * mix(0.30, 0.82, greenTube);
    vec3 tubeColor = mix(phosphor, vec3(1.0), highlightDesat);
    vec3 tube = tubeColor * value;

    return vec4(clamp(tube, 0.0, 1.0), mask);
}

// Green-P43 removal afterimage: the retina's green response bleaches during
// sustained tube use and recovers over a few seconds. Shown only outside the
// active overlay; strength follows the accumulated viewing time, so short
// uses or white-phosphor tubes leave little or nothing.
vec3 bf_nvg_afterimage(
    vec3 color, vec2 fragCoord, float time, FrameContextBuffer ctx, NVG_AutogateBuffer gate
) {
    if (gate.time <= 0.0) return color;
    float amount = clamp(gate.afterimage * ctx.data.nvgAfterimageStrength, 0.0, 1.0);
    if (amount <= 0.001) return color;
    float lum = max(dot(color, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    float lp = max(ctx.data.nvgResolutionLp, 1.0);
    float greenTube = (ctx.data.nvgPhosphor == 0u || ctx.data.nvgPhosphor == 2u) ? 1.0 : 0.0;
	    float block = clamp(floor(
	        clamp(64.0 / lp, 0.5, 2.5) * max(ctx.data.nvgGrainSize, 0.25) *
	        mix(1.0, 1.15, greenTube) + 0.5), 1.0, 2.0);
    vec2 cell = floor(fragCoord / block);
    float frame = mod(floor(time * 60.0), 4096.0);
    float grain = bf_grain_gaussian(cell, frame);
    // Cone afterimage after removing a green tube: keep the scene readable but
    // push it clearly into dark violet, with coarse grain tied to accumulated use.
    vec3 base = color * vec3(0.92, 0.44, 0.98);
    vec3 violet = vec3(lum * 0.72, lum * 0.26, lum * 0.90) + vec3(0.006, 0.002, 0.012);
    vec3 tinted = mix(base, violet, 0.55);
    tinted += vec3(0.32, 0.10, 0.52) * grain * (0.02 + 0.045 * lum) * amount;
    float blend = amount * 0.45;
    return mix(color, clamp(tinted, 0.0, 1.0), blend);
}

// Thermal overlay sampled from the dedicated temperature G-buffer with sensor
// artifacts. All artifacts (noise, column FPN, dead/stuck pixels, NUC) are
// evaluated on a simulated 320x240 microbolometer lattice so they stay tied to
// the sensor instead of the render target resolution. Dead/stuck pixels are
// applied as fixed dots after palette/outline processing so the same defects
// read consistently in every overlay mode.
const vec2 BF_THERMAL_SENSOR_GRID = vec2(320.0, 240.0);

vec2 bf_thermal_snap_uv(vec2 uv) {
    vec2 c = clamp(uv, vec2(0.0), vec2(1.0));
    vec2 cell = floor(c * BF_THERMAL_SENSOR_GRID);
    return clamp((cell + 0.5) / BF_THERMAL_SENSOR_GRID, vec2(0.001), vec2(0.999));
}

float bf_thermal_temperature_clean(vec2 uv, float gain) {
    return clamp(texture(compositeThermal, uv).r * max(gain, 0.01), 0.0, 1.0);
}

float bf_thermal_temperature(vec2 uv, float gain, FrameContextBuffer ctx) {
    vec2 snapped = bf_thermal_snap_uv(uv);
    float t = bf_thermal_temperature_clean(snapped, gain);
    vec2 sensor = floor(snapped * BF_THERMAL_SENSOR_GRID);
    float time = ctx.data.effectTime;
    // Temporal noise refreshes at the sensor cadence (COTI-class 30 Hz).
    float sensorFrame = floor(time * 30.0);
    float sensorNoise = (bf_grain_hash(sensor + sensorFrame * vec2(13.0, 7.0)) - 0.5) *
        ctx.data.thermalSensorNoise;
    float column = (bf_grain_hash(vec2(sensor.x, 7.0)) - 0.5) * ctx.data.thermalColumnNoise;
    t += sensorNoise + column;
    if (ctx.data.thermalNucInterval > 0.0) {
        float phase = mod(time, ctx.data.thermalNucInterval);
        if (phase < 0.10) {
            // Shutter/NUC calibration: briefly flattens the image toward
            // mid-grey instead of adding a brightness pulse.
            float shutter = 1.0 - phase / 0.10;
            float flatten = clamp(ctx.data.thermalNucFlash, 0.0, 1.0) * 0.45 * shutter;
            t = mix(t, 0.5, flatten);
        }
    }
    return clamp(t, 0.0, 1.0);
}

// Fixed microbolometer defects in a COTI-class 320x240 sensor grid. x is dead
// (dark) pixels, y is stuck (bright) pixels; both are locked to sensor
// coordinates and never animate.
vec2 bf_thermal_defect_mask(vec2 uv, FrameContextBuffer ctx) {
    float prob = clamp(ctx.data.thermalDeadPixels, 0.0, 0.05);
    if (prob <= 0.0) return vec2(0.0);
    vec2 sensor = uv * vec2(320.0, 240.0);
    vec2 cell = floor(sensor);
    vec2 local = fract(sensor) - 0.5;
    float dead = step(1.0 - prob * 0.65, bf_grain_hash(cell + 13.0));
    float stuck = step(1.0 - prob * 0.35, bf_grain_hash(cell + 71.0));
    float radius = 0.42 + 0.08 * bf_grain_hash(cell + 3.7);
    float dot = 1.0 - smoothstep(radius * 0.75, radius * 1.25, length(local));
    return vec2(dead, stuck) * dot;
}

// Local background estimate on the clean (un-noised) sensor field, sampled at
// a fixed sensor-pixel radius so Patrol detection is stable and resolution
// independent.
float bf_thermal_background(vec2 uv, float gain, FrameContextBuffer ctx, vec2 screen) {
    vec2 o = 24.0 / BF_THERMAL_SENSOR_GRID;
    float avg = bf_thermal_temperature_clean(bf_thermal_snap_uv(uv + vec2(o.x, 0.0)), gain)
              + bf_thermal_temperature_clean(bf_thermal_snap_uv(uv - vec2(o.x, 0.0)), gain)
              + bf_thermal_temperature_clean(bf_thermal_snap_uv(uv + vec2(0.0, o.y)), gain)
              + bf_thermal_temperature_clean(bf_thermal_snap_uv(uv - vec2(0.0, o.y)), gain);
    return avg * 0.25;
}

float bf_thermal_rect_mask(vec2 uv, uint enabled, float x, float y, float w, float h) {
    if (enabled == 0u) return 1.0;
    vec2 p = (uv - vec2(x, y)) / max(vec2(w, h), vec2(1.0e-4));
    // Soft half-texel edges avoid staircase aliasing on the inset rectangle.
    float aa = 0.0025;
    return smoothstep(0.0, aa, p.x) * (1.0 - smoothstep(1.0 - aa, 1.0, p.x)) *
           smoothstep(0.0, aa, p.y) * (1.0 - smoothstep(1.0 - aa, 1.0, p.y));
}

// `maskUV` uses the displayed target's coordinates for the inset masks;
// `sampleUV` maps that pixel into the thermal target (the scope resolve pass
// remaps for its magnification, while auxiliary/screen-space sources are
// registered by the scope camera/target binding).
vec3 bf_thermal_overlay(
    vec3 color, vec2 maskUV, vec2 sampleUV, FrameContextBuffer ctx, bool nvgActive, bool scopeFull
) {
    if (ctx.data.thermalMode == 0u) return color;
    vec2 screen = max(vec2(ctx.data.screenWidth, ctx.data.screenHeight), vec2(1.0));
    float mask;
    if (nvgActive) {
        // The thermal inset shares the NVG lens space and is bounded to a
        // centred rect of 40% of the tube mask's area, clipped to the circular
        // tube mask itself. Inside the scope resolve target the whole edge of
        // the target maps to the lens rim, so use the full target radius and
        // let the outer lens mask clip it.
        float aspect = screen.x / max(screen.y, 1.0);
        float r = scopeFull ? 0.5 : max(ctx.data.nvgTubeMaskRadius, 0.05);
        float soft = max(ctx.data.nvgTubeMaskSoftness, 0.001);
        float side = sqrt(0.40 * 3.14159265) * r; // square in aspect-corrected units
        float half_h = side * 0.5;
        float half_w = half_h / aspect;
        vec2 c = vec2(0.5) - vec2(half_w, half_h);
        vec2 e = vec2(0.5) + vec2(half_w, half_h);
        float aa = 0.003;
        float rect = smoothstep(c.x - aa, c.x + aa, maskUV.x) *
            (1.0 - smoothstep(e.x - aa, e.x + aa, maskUV.x)) *
            smoothstep(c.y - aa, c.y + aa, maskUV.y) *
            (1.0 - smoothstep(e.y - aa, e.y + aa, maskUV.y));
        float tubeMask = 1.0;
        if (!scopeFull) {
            vec2 pc_uv = (maskUV - vec2(0.5)) * vec2(aspect, 1.0);
            tubeMask = 1.0 - smoothstep(r - soft, r + soft, length(pc_uv));
        }
        float rectMask = bf_thermal_rect_mask(
            maskUV, ctx.data.thermalRectEnabled,
            ctx.data.thermalRectX, ctx.data.thermalRectY,
            ctx.data.thermalRectW, ctx.data.thermalRectH);
        mask = rect * tubeMask * rectMask;
    } else {
        mask = bf_thermal_rect_mask(
            maskUV, ctx.data.thermalRectEnabled,
            ctx.data.thermalRectX, ctx.data.thermalRectY,
            ctx.data.thermalRectW, ctx.data.thermalRectH);
    }
    if (mask <= 0.0) return color;

    // A COTI clamp that is not square to the objective introduces parallax
    // between the thermal sensor axis and the NV optic. The shift is largest
    // at close range and converges toward zero at distance.
    vec2 thermalUV = sampleUV;
    float misalignment = clamp(ctx.data.thermalMisalignment, 0.0, 1.0);
    if (misalignment > 0.0) {
        float distance = bf_nvg_scene_distance(sampleUV, ctx);
        vec2 dir = vec2(ctx.data.thermalMisalignmentX, ctx.data.thermalMisalignmentY);
        float dirLen = length(dir);
        dir = dirLen > 1.0e-4 ? dir / dirLen : normalize(vec2(0.8, -0.6));
        float shift = clamp(0.06 / max(distance, 1.0), 0.0, 0.02) * misalignment;
        thermalUV = clamp(sampleUV + dir * shift, vec2(0.001), vec2(0.999));
    }

    float gain = ctx.data.thermalGain;
    float blend = clamp(ctx.data.thermalFusionBlend, 0.0, 1.0);
    bool blackHot = ctx.data.thermalPolarity == 1u;
    vec3 outlineColor = vec3(
        ctx.data.thermalColorR, ctx.data.thermalColorG, ctx.data.thermalColorB);

    vec2 snappedUV = bf_thermal_snap_uv(thermalUV);
    if (ctx.data.thermalMode == 1u) {
        // Full thermal: polarity-mapped temperature image inside the mask.
        float temp = bf_thermal_temperature(thermalUV, gain, ctx);
        float pal = blackHot ? 1.0 - temp : temp;
        color = mix(color, vec3(pal), mask * blend);
    } else if (ctx.data.thermalMode == 2u) {
        // Patrol: warm objects above the clean local background glow. Detection
        // uses the clean field so temporal noise cannot flicker the mask.
        float cleanTemp = bf_thermal_temperature_clean(snappedUV, gain);
        float bg = bf_thermal_background(snappedUV, gain, ctx, screen);
        float glow = smoothstep(
            ctx.data.thermalPatrolThreshold,
            ctx.data.thermalPatrolThreshold + max(ctx.data.thermalPatrolBand, 1.0e-4),
            cleanTemp - bg);
        vec3 glowColor = blackHot ? vec3(0.0) : outlineColor;
        color = mix(color, glowColor, mask * glow * blend);
    } else if (ctx.data.thermalMode == 3u) {
        // Outline: Sobel edge on the clean temperature field over a fixed
        // angular footprint (1/720 of the view height). That keeps the line
        // thickness, threshold and anti-aliasing consistent at any target
        // resolution, so zooming the optic does not alias the outline.
	        vec2 screen_px = max(screen, vec2(1.0));
	        // Keep the Sobel footprint a fixed fraction of the final displayed view.
	        // In the scope resolve pass pc.scopePad converts target pixels to
	        // displayed lens pixels, so the outline stays the same clean width at
	        // any magnification or auxiliary resolution instead of aliasing through
	        // the lens.
	        float footprint_scale = max(pc.scopePad, 0.05);
	        float ref_px = max(screen_px.y / 720.0 * footprint_scale, 1.0);
	        vec2 step_uv = (1.0 / screen_px) * ref_px;
        float tTL = bf_thermal_temperature_clean(thermalUV + vec2(-step_uv.x,  step_uv.y), gain);
        float tT  = bf_thermal_temperature_clean(thermalUV + vec2(0.0,          step_uv.y), gain);
        float tTR = bf_thermal_temperature_clean(thermalUV + vec2( step_uv.x,  step_uv.y), gain);
        float tL  = bf_thermal_temperature_clean(thermalUV + vec2(-step_uv.x,  0.0), gain);
        float tR  = bf_thermal_temperature_clean(thermalUV + vec2( step_uv.x,  0.0), gain);
        float tBL = bf_thermal_temperature_clean(thermalUV + vec2(-step_uv.x, -step_uv.y), gain);
        float tB  = bf_thermal_temperature_clean(thermalUV + vec2(0.0,         -step_uv.y), gain);
        float tBR = bf_thermal_temperature_clean(thermalUV + vec2( step_uv.x, -step_uv.y), gain);
        // Scharr kernel: rotationally more accurate than Sobel at the same
	        // fixed angular footprint.
        float gx = ((3.0 * tTR + 10.0 * tR + 3.0 * tBR) - (3.0 * tTL + 10.0 * tL + 3.0 * tBL)) * 0.0625;
        float gy = ((3.0 * tTL + 10.0 * tT + 3.0 * tTR) - (3.0 * tBL + 10.0 * tB + 3.0 * tBR)) * 0.0625;
        float edge = length(vec2(gx, gy));
        float edgeThreshold = max(ctx.data.thermalOutlineThreshold, 1.0e-4);
	        float edgeMask = smoothstep(edgeThreshold * 0.85, edgeThreshold * 1.5, edge);
        vec3 outlined = clamp(
            color + outlineColor * edgeMask * ctx.data.thermalOutlineThickness, 0.0, 1.0);
        color = mix(color, outlined, mask);
    }

    // Dead and stuck microbolometer pixels are fixed to the sensor and stay
    // visible through every overlay mode.
    vec2 defects = bf_thermal_defect_mask(thermalUV, ctx);
    if (defects.x > 0.0) color = mix(color, vec3(0.0), defects.x * mask * 0.9);
    if (defects.y > 0.0) color = mix(color, vec3(1.0), defects.y * mask * 0.9);
    return color;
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

// ---------------------------------------------------------------------------
// Height fog / aerial perspective (Stage 21).
// ---------------------------------------------------------------------------

float bf_fog_density_at(float density, float falloff, float base, float y) {
    return density * exp(-falloff * (y - base));
}

// Analytic integral of the exponential height density along a ray. Fog only
// accumulates beyond `start`, and `maxDist` (0 = unlimited) caps the path.
float bf_fog_optical_depth(
    float camY, float dirY, float distance,
    float density, float falloff, float base, float start, float maxDist
) {
    if (density <= 0.0 || distance <= 0.0) return 0.0;
    float t0 = max(start, 0.0);
    float t1 = maxDist > 0.0 ? min(distance, maxDist) : distance;
    if (t1 <= t0) return 0.0;

    float span = t1 - t0;
    float density0 = bf_fog_density_at(density, falloff, base, camY + dirY * t0);
    float k = falloff * dirY;
    if (abs(k) < 1e-6) return density0 * span;
    return density0 * (1.0 - exp(-k * span)) / k;
}

float bf_fog_phase(float cosTheta, float g) {
    g = clamp(g, -0.95, 0.95);
    float denom = max(1.0 + g * g - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g * g) / (12.566370614 * pow(denom, 1.5));
}

// Scene-referred fog: attenuate the shaded colour and add the ambient + sun
// in-scattering. Depth >= 1 is sky; the path is clamped to the configured
// max distance so the sky gains aerial perspective without a finite hit.
vec3 bf_height_fog(vec3 scene, vec2 uv, float depth, FrameContextBuffer ctx) {
    if (ctx.data.fogDensity <= 0.0) return scene;
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) return scene;
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    vec3 worldPos = ReconstructWorldPosition(uv, depth, cam.viewProjVulkanInv);
    vec3 toPoint = worldPos - cam.eye.xyz;
    float distance = length(toPoint);
    vec3 dir = distance > 1e-5 ? toPoint / distance : vec3(0.0, 0.0, -1.0);
    if (depth >= 1.0) distance = ctx.data.fogMaxDistance;

    float od = bf_fog_optical_depth(
        cam.eye.y, dir.y, distance,
        ctx.data.fogDensity, ctx.data.fogFalloff, ctx.data.fogBaseHeight,
        ctx.data.fogStart, ctx.data.fogMaxDistance);
    float transmittance = exp(-max(od, 0.0));

    // Key light mirrors Traditional.frag so the scattering glow matches the
    // direct term.
    vec3 envSun = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
    vec3 keyL = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
    vec3 keyRadiance = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    if (dot(keyRadiance, keyRadiance) < 1e-4) keyRadiance = vec3(1.15, 1.12, 1.06);
    if (ctx.data.directionLightCount > 0u && BF_BUFFER_PRESENT(ctx.data.directionLightDataBufferAddr)) {
        GpuDirectionalLight first = GET_DIRECTIONAL_LIGHT(ctx.data.directionLightDataBufferAddr, 0u);
        keyL = normalize(first.directionIntensity.xyz);
        keyRadiance = first.colour.rgb * first.directionIntensity.w;
    }

    float phase = bf_fog_phase(dot(dir, keyL), ctx.data.fogAnisotropy);
    vec3 fogColour = vec3(ctx.data.fogColorR, ctx.data.fogColorG, ctx.data.fogColorB);
    vec3 inscatter = fogColour + keyRadiance * ctx.data.fogSunScatter * phase;
    return scene * transmittance + inscatter * (1.0 - transmittance);
}

vec3 bf_light_complexity() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (!BF_BUFFER_PRESENT(ctx.data.forwardPlusClusterRangeBufferAddr) || ctx.data.tileSize == 0u ||
        ctx.data.clusterSliceCount == 0u) {
        return vec3(0.0);
    }

    // Resolve the cluster the pixel would shade from: same tile divide as the
    // shading pass, plus the exponential slice reconstructed from scene depth.
    uint camDense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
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

// ---------------------------------------------------------------------------
// Scope lens optics.
// `lens` is the aspect-corrected screen offset from the lens centre divided by
// the lens radius, so the glass rim is the unit circle. The scope resolve image
// is flat and rectangular; distortion, chromatic aberration, field-edge blur,
// vignette/eye-relief shading, parallax and the reticle are applied here.
// ---------------------------------------------------------------------------

vec2 bf_scope_lens_uv(vec2 lens) {
    return clamp(vec2(0.5) + lens * 0.5, vec2(0.001), vec2(0.999));
}

float bf_scope_reticle(vec2 p, float px) {
    float aa = max(px * 0.75, 0.001);
    float thin = max(0.0045, px * 1.15);
    float thick = max(0.012, px * 2.8);
    float dH = abs(p.y);
    float dV = abs(p.x);
    float thinH = 1.0 - smoothstep(thin - aa, thin + aa, dH);
    float thinV = 1.0 - smoothstep(thin - aa, thin + aa, dV);
    float thickH = 1.0 - smoothstep(thick - aa, thick + aa, dH);
    float thickV = 1.0 - smoothstep(thick - aa, thick + aa, dV);
    float outerH = smoothstep(0.62, 0.67, abs(p.x));
    float outerV = smoothstep(0.62, 0.67, abs(p.y));
    float innerMask = 1.0 - smoothstep(0.72, 0.78, max(dH, dV));
    float cross = max(thinH * innerMask, thinV * innerMask);
    float posts = max(thickH * outerH, thickV * outerV);

    vec2 gridp = abs(fract(p / 0.12 + 0.5) - 0.5) * 0.12;
    float tickH = (1.0 - smoothstep(thin - aa, thin + aa, gridp.x)) *
        (1.0 - smoothstep(0.022, 0.026, dH)) * step(0.05, abs(p.x));
    float tickV = (1.0 - smoothstep(thin - aa, thin + aa, gridp.y)) *
        (1.0 - smoothstep(0.022, 0.026, dV)) * step(0.05, abs(p.y));
    float dot_radius = max(0.012, px * 2.6);
    float dotc = 1.0 - smoothstep(dot_radius, dot_radius + aa, length(p));
    float ret = max(max(cross, posts), max(max(tickH, tickV) * 0.85, dotc));
    return clamp(ret, 0.0, 1.0) * (1.0 - smoothstep(0.97, 1.0, length(p)));
}

vec3 bf_scope_lens_color(vec2 lens, float px, FrameContextBuffer ctx) {
    float distortion = clamp(ctx.data.scopeLensDistortion, -0.2, 0.4);
    float r2 = dot(lens, lens);
    float r4 = r2 * r2;
    // Normalised radial mapping keeps the rim fixed while bowing the middle, so
    // positive and negative coefficients never sample outside the target edge.
    // A small quartic term strengthens the edge curvature for a realistic
    // scope/NVG fisheye without moving the rim.
    float warp = (1.0 + distortion * (0.80 * r2 + 0.20 * r4)) / (1.0 + distortion);
    vec2 lens_dist = lens * warp;

    float ca = clamp(ctx.data.scopeChromaticAberration, 0.0, 0.05) * (0.25 + r2 * 1.5);
    vec2 uvC = bf_scope_lens_uv(lens_dist);
    vec2 uvR = bf_scope_lens_uv(lens_dist * (1.0 + ca));
    vec2 uvB = bf_scope_lens_uv(lens_dist * (1.0 - ca));

    vec3 col = texture(compositeScope, uvC).rgb;
    col.r = texture(compositeScope, uvR).r;
    col.b = texture(compositeScope, uvB).b;

    float edgeBlur = clamp(ctx.data.scopeEdgeBlur, 0.0, 0.05) * (0.35 + 0.65 * sqrt(r2));
    float focusBlur = clamp(ctx.data.scopeFocus, 0.0, 1.0) * 0.02;
    float blur = min(edgeBlur + focusBlur, 0.06);
    if (blur > 0.00005) {
        float b = blur * 0.5;
        float d = b * 0.70710678;
        vec3 acc = col * 2.0;
        acc += texture(compositeScope, clamp(uvC + vec2(b, 0.0), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC - vec2(b, 0.0), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC + vec2(0.0, b), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC - vec2(0.0, b), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC + vec2(d, d), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC + vec2(-d, d), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC + vec2(d, -d), vec2(0.001), vec2(0.999))).rgb;
        acc += texture(compositeScope, clamp(uvC + vec2(-d, -d), vec2(0.001), vec2(0.999))).rgb;
        col = acc / 10.0;
    }

    vec2 motion = vec2(ctx.data.scopeMotionX, ctx.data.scopeMotionY);
    float motionMag = length(motion);
    float motionActive = smoothstep(0.015, 0.18, motionMag);
    float brightness = clamp(ctx.data.scopeReticleBrightness, 0.0, 1.0);
    if (brightness > 0.001) {
        float parallax = clamp(ctx.data.scopeParallax, 0.0, 1.0);
        // Reticle parallax is a transient eye-box effect: it reacts hard to
        // camera rotation/translation and footsteps, and settles to rest once
        // the view is still (no permanent offset).
        vec2 drift = motion * (0.32 * parallax);
        float ret = bf_scope_reticle(lens - drift, px);
        vec3 retColor = mix(vec3(0.01), vec3(1.0, 0.18, 0.07), brightness);
        col = mix(col, retColor, ret * 0.92);
        col += vec3(1.0, 0.14, 0.04) * ret * brightness * 0.22;
    }

    float r = sqrt(r2);
    float vig = smoothstep(0.48, 1.0, r);
    col *= 1.0 - clamp(ctx.data.scopeVignette, 0.0, 1.0) * vig * 0.92;
    // Subtle resting eye-relief crescent even with a still eye box.
    float restShadow = smoothstep(0.25, 1.0, dot(lens, vec2(0.55, 0.83))) *
        clamp(ctx.data.scopeEyeRelief, 0.0, 1.0) * 0.12;
    col *= 1.0 - restShadow;
    // Eye-relief shading is motion-driven: the crescent tracks the direction the
    // eye box is displaced and fades completely out when the view stabilises.
    vec2 shadowDir = motionMag > 1e-4 ? motion / motionMag : vec2(0.0);
    vec2 shadowLens = lens - motion * 0.14;
    float shadow = smoothstep(0.12, 0.95, dot(shadowLens, shadowDir)) *
        smoothstep(0.05, 0.95, length(shadowLens));
    float eyeRelief = clamp(ctx.data.scopeEyeRelief, 0.0, 1.0);
    float shadowStrength = eyeRelief * shadow * motionActive * (0.85 + 0.65 * motionMag);
    col *= 1.0 - clamp(shadowStrength, 0.0, 0.96);
    return clamp(col, 0.0, 1.0);
}

void main() {
#ifndef BF_COMPOSITE_SCOPE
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
#endif

    FrameContextBuffer fogCtx = pc.frameGlobalContextBufferAddr;
#ifdef BF_COMPOSITE_SCOPE
    // Specialized scope-resolve variant: scopePass is a compile-time constant,
    // which strips the main-only scope overlay/reticle path and all debug
    // branches out of the shader, lowering register pressure.
    bool scopePass = true;
#else
    bool scopePass = (pc.flags & BF_POST_FLAG_SCOPE) != 0u;
#endif
    vec2 sampleUV = outUV;
    if (scopePass) {
        float mag = max(pc.scopeMagnification, 1.0);
        sampleUV = (outUV - vec2(0.5)) / mag + vec2(0.5);
    }
    vec3 hdr   = texture(compositeSource, sampleUV).rgb;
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
    if (BF_BUFFER_PRESENT(pc.exposureStateBufferAddr)) {
        float adapted = (pc.exposureStateBufferAddr).exposure;
        if (adapted > 0.0) exposure = adapted;
    }

    vec3 scene = hdr * ao;
    if (fogCtx.data.fogDensity > 0.0) {
        scene = bf_height_fog(scene, sampleUV, texture(compositeDepth, sampleUV).r, fogCtx);
    }
    vec3 sceneLinear = (scene + bloom * pc.param) * exposure;
    vec3 color = bf_tonemap(sceneLinear, pc.tonemap);

    // Display-referred colour grading. The neutral values take the same path as
    // the pre-grading composite so default output stays byte-identical.
    if (pc.colorSaturation != 1.0 || pc.colorContrast != 1.0 ||
        pc.colorBrightness != 0.0 || pc.colorGamma != 1.0 ||
        pc.vignetteIntensity > 0.0 ||
        pc.colorTintR != 1.0 || pc.colorTintG != 1.0 || pc.colorTintB != 1.0) {
        color *= vec3(pc.colorTintR, pc.colorTintG, pc.colorTintB);
        color += vec3(pc.colorBrightness);
        color = (color - vec3(0.5)) * pc.colorContrast + vec3(0.5);
        float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
        color = mix(vec3(luma), color, pc.colorSaturation);
        color = pow(max(color, vec3(0.0)), vec3(1.0 / max(pc.colorGamma, 0.01)));
        float d = length(outUV * 2.0 - vec2(1.0)) * 0.70710678;
        float vig = smoothstep(clamp(pc.vignetteRadius, 0.0, 0.99), 1.0, d);
        color *= 1.0 - clamp(pc.vignetteIntensity, 0.0, 1.0) * vig;
        color = clamp(color, 0.0, 1.0);
    }

    // Anti-gamma guard runs only with the NVG overlay: it encodes the tube's
    // true black and adds low-luminance grain before intensification. With
    // NVG off the normal image is left untouched. NVG gain amplifies both the
    // signal and the grain, like an image intensifier.
    float grainTime = fogCtx.data.effectTime;
    NVG_AutogateBuffer gate = fogCtx.data.nvgAutogateStateBufferAddr;
    bool mainNvg = (pc.flags & BF_POST_FLAG_NVG) != 0u;
    // Eye adaptation and afterimage are smoothed in the autogate state machine;
    // applying them unconditionally lets the surrounding view fade back in over
    // the same release curve after the tube is removed.
    float outsideDim = 1.0 - clamp(fogCtx.data.nvgOutsideDarken * gate.eyeAdaptation, 0.0, 0.97);
    float scope_inv_mag = scopePass ? 1.0 / max(pc.scopeMagnification, 1.0) : 1.0;
    float display_uv_scale = scopePass ? max(pc.scopePad, 0.05) : 1.0;
    float display_px_per_target_px = pc.param2 > 0.0 ? pc.param2 : 1.0;
    float persistKeep = 0.0;
    if ((pc.flags & BF_POST_FLAG_NVG_HISTORY) != 0u) {
        float dt = max(fogCtx.data.effectDt, 1.0e-4);
        // Two-component tubes keep the slow afterglow tail in history; its
        // 10% decay time sets the frame-to-frame exponential retention.
        float decayFastMs = max(fogCtx.data.nvgDecayMs, 0.0);
        float decaySlowMs = max(fogCtx.data.nvgDecaySlowMs, 0.0);
        float persistMs = decaySlowMs > 0.0 ? decaySlowMs : decayFastMs;
        float tau = max(persistMs * 0.001 / 2.3025851, 1.0e-5);
        persistKeep = exp(-dt / tau);
    }
    float persistOut = 1.0;
    if (mainNvg) {
        color = bf_anti_gamma(
            color, gl_FragCoord.xy, grainTime,
            pc.antiGammaBlackFloor, pc.antiGammaNoiseStrength, pc.antiGammaNoiseKnee);
        vec4 tube = bf_nvg_overlay(
            outUV, gl_FragCoord.xy, grainTime, exposure, fogCtx, gate, bloom,
            scopePass, scope_inv_mag, display_px_per_target_px, display_uv_scale,
            persistKeep, persistOut);
        // Outside the tube: the other eye is dark-adapted to the bright green
        // NVG image, so the surrounding view dims while the tube is worn.
        vec3 outside = color * outsideDim;
        color = mix(outside, tube.rgb, tube.a);
    } else {
        if (!scopePass) {
            color = bf_nvg_afterimage(color, gl_FragCoord.xy, grainTime, fogCtx, gate);
            // Scoped NVG: dim the view outside the eyepiece once the eye has
            // adapted to a green tube; the state decays smoothly after removal.
            color *= outsideDim;
        }
    }
    if ((pc.flags & BF_POST_FLAG_SCOPE_OVERLAY) == 0u) {
        color = bf_thermal_overlay(color, outUV, sampleUV, fogCtx, mainNvg, scopePass);
    }
#ifndef BF_COMPOSITE_SCOPE
    if ((pc.flags & BF_POST_FLAG_SCOPE_OVERLAY) != 0u) {
        float aspect = fogCtx.data.screenWidth / max(fogCtx.data.screenHeight, 1.0);
        vec2 center = vec2(pc.scopeCenterX, pc.scopeCenterY);
        vec2 sp = (outUV - center) * vec2(aspect, 1.0);
        float radius = max(pc.scopeRadius, 0.001);
        float soft = max(pc.scopeSoftness, 0.0001);
        float d = length(sp);
        float mask = 1.0 - smoothstep(radius - soft, radius + soft, d);
        if (mask > 0.0) {
            vec2 lens = sp / radius;
            float lens_px = 1.0 / max(radius * max(fogCtx.data.screenHeight, 1.0), 1.0);
            vec3 scopeColor = bf_scope_lens_color(lens, lens_px, fogCtx);
            color = mix(color, scopeColor, mask);
        }
    }
#endif
    // Tube blemishes sit on the intensifier output screen, so they stay fixed
    // over both plain NVG and fused thermal imagery.
    if ((pc.flags & BF_POST_FLAG_NVG) != 0u &&
        (scopePass || (pc.flags & BF_POST_FLAG_SCOPE_OVERLAY) == 0u)) {
        color = bf_nvg_apply_blemishes(color, outUV, scopePass, fogCtx);
    }
    outColor = vec4(clamp(color, 0.0, 1.0), mainNvg ? persistOut : 1.0);
}
