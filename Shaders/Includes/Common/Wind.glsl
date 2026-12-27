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

// Stateless gust pulses seeded per coarse world cell: a slow breath, fast
// variation and a random train of gust fronts. Each front attacks quickly and
// relaxes quicker; the floor stops very strong wind from relaxing.
float bf_wind_gust(float field_gust, vec3 worldPos, float gustTime, int seedExtra, float coherence) {
    int gustSeed = floatBitsToInt(worldPos.x) ^ floatBitsToInt(worldPos.z) ^ seedExtra;
    float slowGust = bf_wind_noise1(gustTime * 0.35, gustSeed);
    float fastGust = bf_wind_noise1(gustTime * 1.9, gustSeed + 1009);
    float slotCoord = gustTime * 0.6 + slowGust * 0.5;
    float slotIndex = floor(slotCoord);
    float slotPhase = slotCoord - slotIndex;
    float slotRand = bf_wind_hash1(int(slotIndex) + gustSeed + 211);
    float slotAmp = 0.2 + 0.8 * slotRand;
    float attackT = bf_wind_smoother01(slotPhase / 0.10);
    float releaseT = 1.0 - bf_wind_smoother01((slotPhase - 0.10) / 0.08);
    float gustPulse = attackT * releaseT * slotAmp;
    float temporalGust = 0.75 + 0.30 * slowGust +
        0.95 * gustPulse * (0.6 + 0.4 * fastGust) + 0.12 * (fastGust - 0.5);
    float gustFloor = mix(0.25, 0.75, coherence);
    return max(field_gust * temporalGust, gustFloor);
}

// Shared world wind vector (metres/second, world XZ, y = 0) at a position and
// time. Mirrors Core.weather_wind_at.
vec3 bf_wind_sample_at(FrameContextBuffer ctx, vec3 worldPos, float time) {
    float field_gust;
    vec3 field = bf_wind_field_sample(ctx, worldPos.xz, field_gust);
    vec2 base = field.xy;
    float speed = length(base);
    if (speed < 0.02) return vec3(0.0);
    float energy = clamp(speed / 10.0, 0.08, 2.6);
    float coherence = smoothstep(0.5, 1.4, 0.5 * energy);
    float gustTime = time * pow(max(energy / 0.6, 1.0), 0.6);
    float gust = bf_wind_gust(field_gust, worldPos, gustTime, 0, coherence);
    return vec3(base * gust, 0.0);
}

// Advection distance for a mean wind vector over time with a bounded gust
// modulation: clouds and particles speed up / slow down together without the
// caller integrating a time-varying field.
vec2 bf_wind_advect(vec2 wind, float time) {
    float slow = bf_wind_noise1(time * 0.13, 401) - 0.5;
    float fast = bf_wind_noise1(time * 0.47, 977) - 0.5;
    return wind * (time + slow * 1.2 + fast * 0.35);
}

#endif
