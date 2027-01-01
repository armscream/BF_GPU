#ifndef BF_GPU_INCLUDES_COMMON_WIND_GLSL
#define BF_GPU_INCLUDES_COMMON_WIND_GLSL

#include "FrameGlobalContext.glsl"

// Shared stateless wind: the 128 m Wind_Field grid is the mean, plus one
// deterministic temporal gust/front train shared by foliage, cloud advection
// and later precipitation/drift consumers. No simulation state is stored between
// frames; the same functions run in every pass so consumers agree.

float bf_wind_hash1(int n) {
    uint x = uint(n);
    x *= 1597334677u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0xFFFFu) / 65535.0;
}

float bf_wind_noise1(float x, int seed) {
    float fl = floor(x);
    int i = int(fl);
    float f = x - fl;
    float u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(bf_wind_hash1(i + seed), bf_wind_hash1(i + 1 + seed), u);
}

float bf_wind_smoother01(float t) {
    t = clamp(t, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

vec3 bf_wind_field_sample(FrameContextBuffer ctx, vec2 worldXZ, out float gust) {
    gust = 1.0;
    vec2 fallback = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
    if (ctx.data.windFieldValid == 0u || !BF_BUFFER_PRESENT(ctx.data.windFieldBufferAddr)) {
        return vec3(fallback, 1.0);
    }
    uint size = ctx.data.windFieldSize;
    if (size == 0u) return vec3(fallback, 1.0);
    vec2 cell = (worldXZ - vec2(ctx.data.windFieldOriginX, ctx.data.windFieldOriginZ)) /
        max(ctx.data.windFieldCellSize, 0.001);
    float fsize = float(size);
    if (cell.x < 0.0 || cell.y < 0.0 || cell.x > fsize || cell.y > fsize) {
        return vec3(fallback, 1.0);
    }
    vec2 tc = cell - 0.5;
    ivec2 i0 = ivec2(floor(tc));
    vec2 f = fract(tc);
    int n = int(size);
    WindFieldBuffer field = ctx.data.windFieldBufferAddr;
    int x0 = clamp(i0.x, 0, n - 1);
    int y0 = clamp(i0.y, 0, n - 1);
    int x1 = clamp(i0.x + 1, 0, n - 1);
    int y1 = clamp(i0.y + 1, 0, n - 1);
    vec4 c00 = field.data[y0 * n + x0];
    vec4 c10 = field.data[y0 * n + x1];
    vec4 c01 = field.data[y1 * n + x0];
    vec4 c11 = field.data[y1 * n + x1];
    vec4 c = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    gust = max(c.z, 0.05);
    return vec3(c.x, c.y, gust);
}

// Macro wind of the single 128 m cell containing worldXZ: one storage read
// with no bilinear fetch. Foliage samples this once per plant and derives
// per-plant/per-limb motion variation from stateless spatial hashes, so the
// whole plant shares one cheap macro wind lookup.
vec3 bf_wind_field_cell_sample(FrameContextBuffer ctx, vec2 worldXZ, out float gust) {
    gust = 1.0;
    vec2 fallback = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
    if (ctx.data.windFieldValid == 0u || !BF_BUFFER_PRESENT(ctx.data.windFieldBufferAddr)) {
        return vec3(fallback, 1.0);
    }
    uint size = ctx.data.windFieldSize;
    if (size == 0u) return vec3(fallback, 1.0);
    vec2 cell = (worldXZ - vec2(ctx.data.windFieldOriginX, ctx.data.windFieldOriginZ)) /
        max(ctx.data.windFieldCellSize, 0.001);
    int n = int(size);
    if (cell.x < 0.0 || cell.y < 0.0 || cell.x >= float(n) || cell.y >= float(n)) {
        return vec3(fallback, 1.0);
    }
    int x = clamp(int(floor(cell.x)), 0, n - 1);
    int y = clamp(int(floor(cell.y)), 0, n - 1);
    WindFieldBuffer field = ctx.data.windFieldBufferAddr;
    vec4 c = field.data[y * n + x];
    gust = max(c.z, 0.05);
    return vec3(c.x, c.y, gust);
}

// Stateless gust pulses seeded per coarse world cell: a slow breath, fast
// variation and a random train of gust fronts. Gust fronts scale with wind
// energy so calm air keeps a nearly steady breeze while strong wind gets wide,
// slow swells instead of sudden jolts.
float bf_wind_gust(float field_gust, vec3 worldPos, float gustTime, int seedExtra, float coherence) {
    int gustSeed = floatBitsToInt(worldPos.x) ^ floatBitsToInt(worldPos.z) ^ seedExtra;
    float slowGust = bf_wind_noise1(gustTime * 0.30, gustSeed);
    float fastGust = bf_wind_noise1(gustTime * 1.40, gustSeed + 1009);
    float slotCoord = gustTime * 0.40 + slowGust * 0.35;
    float slotIndex = floor(slotCoord);
    float slotPhase = slotCoord - slotIndex;
    float slotRand = bf_wind_hash1(int(slotIndex) + gustSeed + 211);
    float slotAmp = 0.35 + 0.65 * slotRand;
    // Wide attack/release: a full swell takes about a second, not a flicker.
    float attackT = bf_wind_smoother01(slotPhase / 0.34);
    float releaseT = 1.0 - bf_wind_smoother01((slotPhase - 0.34) / 0.46);
    float gustPulse = attackT * releaseT * slotAmp;
    // Near-calm air drops the pulse train almost entirely.
    float gustScale = smoothstep(0.15, 0.85, coherence);
    float temporalGust = 0.94 + 0.16 * (slowGust - 0.5) * (0.4 + 0.6 * gustScale) +
        0.34 * gustPulse * (0.7 + 0.3 * fastGust) * gustScale +
        0.05 * (fastGust - 0.5) * gustScale;
    float gustFloor = mix(0.25, 0.75, coherence);
    return max(field_gust * temporalGust, gustFloor);
}

// Shared vertical wind / ground shear constants mirrored in Core.atmosphere.
const float BF_WIND_SHEAR_HEIGHT_M = 18.0;
const float BF_WIND_SHEAR_MIN = 0.35;

float bf_wind_ground_shear(float heightAboveGround) {
    float t = clamp(heightAboveGround / BF_WIND_SHEAR_HEIGHT_M, 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);
    return mix(BF_WIND_SHEAR_MIN, 1.0, t);
}

float bf_wind_vertical_at(vec3 worldPos, float time, float horizontalSpeed) {
    float speed = clamp(horizontalSpeed, 0.0, 120.0);
    float n1 = bf_wind_noise1(
        worldPos.x * 0.047 + worldPos.z * 0.031 + time * 0.23, 733);
    float n2 = bf_wind_noise1(
        worldPos.z * 0.071 - worldPos.x * 0.019 + time * 0.41, 811);
    return ((n1 - 0.5) * 0.14 + (n2 - 0.5) * 0.06) * speed;
}

// Shared world wind vector (metres/second, world XYZ) at a position and time.
// Horizontal wind is sheared near the ground and the vector carries a small
// vertical turbulence component. Mirrors Core.weather_wind_at.
vec3 bf_wind_sample_at(FrameContextBuffer ctx, vec3 worldPos, float time) {
    float field_gust;
    vec3 field = bf_wind_field_sample(ctx, worldPos.xz, field_gust);
    vec2 base = field.xy;
    float speed = length(base);
    if (speed < 0.02) return vec3(0.0);
    float energy = clamp(speed / 10.0, 0.08, 2.6);
    float coherence = smoothstep(0.5, 1.4, 0.5 * energy);
    // Constant-rate gust clock: the elapsed time must not be scaled by a rate
    // that follows the wind energy, or the phase jumps whenever the weather
    // wind changes.
    float gust = bf_wind_gust(field_gust, worldPos, time, 0, coherence);
    float shear = bf_wind_ground_shear(max(worldPos.y - ctx.data.weatherDriftBase, 0.0));
    vec2 horizontal = base * gust * shear;
    float vertical = bf_wind_vertical_at(worldPos, time, length(horizontal));
    return vec3(horizontal.x, vertical, horizontal.y);
}

// Advection distance for a mean wind vector over time with a bounded gust
// modulation: clouds and particles speed up / slow down together without the
// caller integrating a time-varying field.
vec2 bf_wind_advect(vec2 wind, float time) {
    // Same slow/fast gust tempo as bf_wind_gust so cloud drift and precipitation
    // speed up and slow down together instead of oscillating out of phase.
    float slow = bf_wind_noise1(time * 0.30, 401) - 0.5;
    float fast = bf_wind_noise1(time * 1.40, 977) - 0.5;
    return wind * (time + slow * 1.2 + fast * 0.35);
}

#endif
