#ifndef BF_GPU_INCLUDES_COMMON_WEATHER_GLSL
#define BF_GPU_INCLUDES_COMMON_WEATHER_GLSL

#include "FrameGlobalContext.glsl"
#include "Wind.glsl"

// Weather/temperature coupling shared by the thermal shaders. Constants mirror
// Core/atmosphere.odin (WEATHER_THERMAL_*_C and WEATHER_FLAG_*).

const float BF_WEATHER_THERMAL_MIN_C = -40.0;
const float BF_WEATHER_THERMAL_MAX_C = 55.0;

const uint WEATHER_FLAG_PRECIP_ACTIVE = 1u;
const uint WEATHER_FLAG_DUST_ACTIVE = 2u;
const uint WEATHER_FLAG_STORM = 4u;
const uint WEATHER_FLAG_OVERCAST = 8u;
const uint WEATHER_FLAG_DRIFT_ACTIVE = 16u;
const uint WEATHER_FLAG_SNOW_DRIFT = 32u;
const uint WEATHER_FLAG_SANDSTORM = 64u;
const uint WEATHER_FLAG_SQUALL = 128u;
const uint WEATHER_FLAG_LIGHTNING = 256u;

// Mirrors Core/atmosphere.odin WEATHER_DRIFT_* / WEATHER_SQUALL_* constants.
const float BF_WEATHER_DRIFT_DUST_DENSITY = 0.050;
const float BF_WEATHER_DRIFT_SNOW_DENSITY = 0.060;
const float BF_WEATHER_SQUALL_DENSITY = 0.050;
const float BF_WEATHER_RAIN_SPRAY_DENSITY = 0.055;
const float BF_WEATHER_SQUALL_HEIGHT = 90.0;
const vec3 BF_WEATHER_DRIFT_DUST_COLOUR = vec3(0.78, 0.55, 0.30);
const vec3 BF_WEATHER_DRIFT_SNOW_COLOUR = vec3(0.86, 0.92, 0.99);
const vec3 BF_WEATHER_SQUALL_COLOUR = vec3(0.44, 0.49, 0.57);
const vec3 BF_WEATHER_RAIN_SPRAY_COLOUR = vec3(0.54, 0.60, 0.68);
const uint BF_WEATHER_SHELTER_MAX = 16u;
// Lightning flash radiance scales shared by the sky, surface, fog and rain
// paths so a strike flashes the frame instead of overlaying a flat patch.
const float BF_WEATHER_LIGHTNING_SKY_SCALE = 1.6;
const float BF_WEATHER_LIGHTNING_SURFACE_SCALE = 2.6;
const float BF_WEATHER_LIGHTNING_FOG_SCALE = 0.9;
const float BF_WEATHER_LIGHTNING_PRECIP_SCALE = 1.0;

// Mirrors Core.Precip_Type ordinals.
const uint BF_PRECIP_NONE = 0u;
const uint BF_PRECIP_RAIN = 1u;
const uint BF_PRECIP_SNOW = 2u;
const uint BF_PRECIP_SLEET = 3u;
const uint BF_PRECIP_DUST = 4u;
const uint BF_PRECIP_HAIL = 5u;

float bf_weather_temp_norm(float tempC) {
    return clamp(
        (tempC - BF_WEATHER_THERMAL_MIN_C) /
        (BF_WEATHER_THERMAL_MAX_C - BF_WEATHER_THERMAL_MIN_C),
        0.0, 1.0);
}

// Normalised surface temperature (0..1) from the frame's weather state:
// ambient air baseline, convective pull toward the advected air mass / wind
// chill scaled by wind speed and surface exposure, and direct solar loading
// attenuated by overcast. `solarScale` scales insolation (1 for plain
// surfaces); `localBias` carries material/topography offsets.
float bf_weather_thermal_surface(
    FrameGlobalContext w,
    vec3 N,
    float albedoLum,
    float roughness,
    float metalness,
    float solarScale,
    float localBias
) {
    vec3 n = normalize(N);
    float ambient = bf_weather_temp_norm(w.weatherAmbientTempC);
    float airMass = bf_weather_temp_norm(w.weatherWindTempC);
    float chill = bf_weather_temp_norm(w.weatherWindChillC);
    float wet = clamp(w.weatherWetness, 0.0, 1.0);
    float snowCover = clamp(w.weatherSnowCover, 0.0, 1.0) * clamp(n.y, 0.0, 1.0);
    float dustCover = clamp(w.weatherDustCover, 0.0, 1.0) * clamp(n.y, 0.0, 1.0);

    vec3 wn = vec3(w.skyWindX, 0.0, w.skyWindZ);
    float wl = length(wn);
    vec3 windDir = wl > 1e-4 ? wn / wl : vec3(0.0);
    // Up-facing and windward surfaces exchange heat faster with the air mass.
    float exposure = clamp(
        0.45 + 0.35 * max(n.y, 0.0) + 0.20 * max(dot(n, windDir), 0.0), 0.0, 1.0);
    float windPull = clamp(max(w.skyWindSpeed, 0.0) / 15.0, 0.0, 1.0) * exposure * 0.60;
    float target = airMass + min(chill - ambient, 0.0) * 0.50;
    float base = mix(ambient, target, windPull);
    // Evaporative cooling wets surfaces; snow cover cools exposed ground.
    base -= 0.025 * wet + 0.045 * snowCover;

    float overcast = clamp(w.weatherOvercast, 0.0, 1.0);
    float sunClear = clamp(1.0 - 0.75 * overcast, 0.0, 1.0);
    vec3 sunDir = vec3(w.sunDirX, w.sunDirY, w.sunDirZ);
    float sunLen = length(sunDir);
    sunDir = sunLen > 1e-4 ? sunDir / sunLen : vec3(0.0, 1.0, 0.0);
    vec3 sunRad = vec3(w.sunRadianceX, w.sunRadianceY, w.sunRadianceZ);
    float sunPower = sunLen > 1e-4
        ? clamp(dot(sunRad, vec3(0.2126, 0.7152, 0.0722)) * 0.35, 0.0, 1.5)
        : 0.0;
    float facing = max(dot(n, sunDir), 0.0);
    float effectiveAlbedo = mix(clamp(albedoLum, 0.0, 1.0), 0.85, snowCover);
    effectiveAlbedo = mix(effectiveAlbedo, 0.34, dustCover * (1.0 - snowCover));
    float absorbed = (1.0 - 0.65 * effectiveAlbedo) *
        mix(1.0, 0.55, clamp(roughness, 0.0, 1.0));
    absorbed *= 1.0 - 0.45 * clamp(metalness, 0.0, 1.0);
    float solar = facing * sunPower * absorbed * 0.30 * solarScale * sunClear;
    solar *= 1.0 - 0.60 * snowCover;
    return clamp(base + solar + localBias, 0.0, 1.0);
}

// Weather-driven surface cover shared by Traditional and terrain shading. Wet
// surfaces darken and sharpen; snow/dust blend upward-facing surfaces toward
// their coat colours. All three use sparse noisy patches so a full cover flag
// never reads as a uniform blanket.
float bf_weather_value_noise(vec2 p, int seed);
float bf_weather_ground_height(FrameGlobalContext w, vec2 worldXZ);
float bf_weather_ground_coverage(FrameGlobalContext w, vec2 worldXZ);
bool bf_weather_sheltered(FrameGlobalContext w, vec3 worldPos);

// Wind-aligned two-octave ground noise: long drifts along the wind broken up
// by finer variation across it.
float bf_weather_cover_noise(
    vec3 worldPos, vec2 wind, float alongScale, float sideScale,
    vec2 offset, int seed
) {
    float speed = length(wind);
    vec2 dir = speed > 1e-4 ? wind / speed : vec2(1.0, 0.0);
    vec2 across = vec2(-dir.y, dir.x);
    vec2 p = vec2(dot(worldPos.xz, dir), dot(worldPos.xz, across));
    float n1 = bf_weather_value_noise(
        vec2(p.x / alongScale, p.y / sideScale) + offset, seed);
    float n2 = bf_weather_value_noise(
        vec2(p.x / (alongScale * 0.32), p.y / (sideScale * 0.44)) +
        offset.yx + vec2(7.6, -2.4), seed + 6);
    return 0.62 * n1 + 0.38 * n2;
}

float bf_weather_patch_from_noise(float n, float cover, float thresholdFull) {
    float c = clamp(cover, 0.0, 1.0);
    if (c <= 0.0) return 0.0;
    float threshold = mix(0.86, thresholdFull, c);
    return smoothstep(threshold - 0.09, threshold + 0.14, n) * clamp(c * 1.2, 0.0, 1.0);
}

// Map a 0..1 cover amount to a sparse noisy mask: low cover only touches the
// high-noise patches, full cover still leaves bare gaps between drifts.
float bf_weather_ground_patch(
    vec3 worldPos, vec2 wind, float cover,
    float alongScale, float sideScale, vec2 offset, int seed, float thresholdFull
) {
    if (cover <= 0.0) return 0.0;
    float n = bf_weather_cover_noise(worldPos, wind, alongScale, sideScale, offset, seed);
    return bf_weather_patch_from_noise(n, cover, thresholdFull);
}

float bf_weather_snow_patch(vec3 worldPos, vec2 wind, float cover) {
    return bf_weather_ground_patch(worldPos, wind, cover, 8.5, 3.2, vec2(3.7, 8.1), 541, 0.62);
}

float bf_weather_dust_patch(vec3 worldPos, vec2 wind, float cover) {
    return bf_weather_ground_patch(worldPos, wind, cover, 11.0, 4.4, vec2(6.2, 2.9), 613, 0.62);
}

float bf_weather_water_patch(vec3 worldPos, vec2 wind, float cover) {
    return bf_weather_ground_patch(worldPos, wind, cover, 5.6, 2.9, vec2(9.4, 5.1), 677, 0.58);
}

// 0..1 pooling mask: compares the local ground height against its surroundings
// so puddles collect in depressions and stay off raised props. Returns 1 when
// no heightfield exists (tiled maps) and the patch noise alone drives puddles.
float bf_weather_puddle_lowspot(FrameGlobalContext w, vec3 worldPos) {
    if (w.terrainHeightValid == 0u) return 1.0;
    float h0 = bf_weather_ground_height(w, worldPos.xz);
    // Depressions pool water deepest. Elevated flat surfaces (roofs, platforms,
    // props) still hold a shallow film instead of being rejected outright.
    float fit = 1.0 - smoothstep(0.35, 1.0, abs(worldPos.y - h0));
    if (fit <= 0.0) return 0.85;
    const float R = 2.3;
    float hs = 0.25 * (
        bf_weather_ground_height(w, worldPos.xz + vec2(R, 0.0)) +
        bf_weather_ground_height(w, worldPos.xz + vec2(-R, 0.0)) +
        bf_weather_ground_height(w, worldPos.xz + vec2(0.0, R)) +
        bf_weather_ground_height(w, worldPos.xz + vec2(0.0, -R)));
    float depression = hs - h0;
    // Depressions collect the strongest pools; level ground still holds
    // visible shallow puddles under the patch mask instead of staying dry.
    float pooled = mix(0.72, 1.0, smoothstep(0.02, 0.28, depression));
    return mix(0.85, pooled, fit);
}

// 0..1 standing-water coverage shared by surface shading and rain splashes.
float bf_weather_puddle_mask(FrameGlobalContext w, vec3 worldPos, vec3 N, float waterNoise) {
    float puddles = clamp(w.weatherPuddles, 0.0, 1.0);
    if (puddles <= 0.0) return 0.0;
    // Coverage grows with standing water: a thin film spreads into broad pools
    // as rain accumulates, instead of only popping in at near-max puddles.
    float threshold = mix(0.80, 0.48, puddles);
    float mask = smoothstep(threshold - 0.07, threshold + 0.10, waterNoise) *
                 clamp(puddles * 1.9, 0.0, 1.0);
    if (mask <= 0.0) return 0.0;
    // Gentle slopes can still hold water; only steep faces shed it.
    float flatness = smoothstep(0.86, 0.97, normalize(N).y);
    if (flatness <= 0.0) return 0.0;
    return clamp(mask * flatness * bf_weather_puddle_lowspot(w, worldPos), 0.0, 1.0);
}

// Returns the standing-water coverage (0..1) so shading can add the strong
// grazing sky reflection that makes puddles read as water instead of dark paint.
float bf_weather_surface_response(
    FrameGlobalContext w,
    vec3 worldPos,
    inout vec3 N,
    inout vec3 albedo,
    inout float roughness,
    inout float metallic
) {
    float wet = clamp(w.weatherWetness, 0.0, 1.0);
    float puddles = clamp(w.weatherPuddles, 0.0, 1.0);
    float dustCover = clamp(w.weatherDustCover, 0.0, 1.0);
    float snowCover = clamp(w.weatherSnowCover, 0.0, 1.0);
    if (wet <= 0.0 && puddles <= 0.0 && dustCover <= 0.0 && snowCover <= 0.0) return 0.0;
    vec3 n = normalize(N);
    bool sheltered = bf_weather_sheltered(w, worldPos);

    float up = clamp(n.y, 0.0, 1.0);
    up = up * up * (3.0 - 2.0 * up);
    vec2 wind = vec2(w.skyWindX, w.skyWindZ);
    // Damp and puddles share the same water patch field, so evaluate its noise
    // once instead of twice when both are active.
    float waterNoise = 0.0;
    if (wet > 0.0 || puddles > 0.0) {
        waterNoise = bf_weather_cover_noise(worldPos, wind, 5.6, 2.9, vec2(9.4, 5.1), 677);
    }
    if (wet > 0.0) {
        // Rain wets every exposed surface, vertical faces included, so a damp
        // specular sheen appears immediately and sharpens as it saturates.
        // The roof heightfield cannot separate a building's exterior walls and
        // tree canopies from the space below them, so sheltered surfaces keep a
        // reduced damp sheen instead of going completely matte.
        float wetAmount = sheltered ? wet * 0.55 : wet;
        float sat = pow(wetAmount, 0.6);
        float wetBase = sat * (0.70 + 0.30 * up);
        albedo *= mix(1.0, 0.72, wetBase);
        roughness = clamp(mix(roughness, min(roughness * 0.35, 0.16), wetBase), 0.045, 1.0);
        float damp = bf_weather_patch_from_noise(waterNoise, wetAmount, 0.58) * (0.60 + 0.40 * up);
        albedo *= mix(1.0, 0.68, damp);
        roughness = clamp(mix(roughness, min(roughness * 0.28, 0.10), damp), 0.045, 1.0);
    }
    float pool = 0.0;
    if (puddles > 0.0 && !sheltered) {
        pool = bf_weather_puddle_mask(w, worldPos, n, waterNoise);
        if (pool > 0.0) {
            // Dark, cool standing water; the shading adds the mirror-sky
            // reflection and rain ripples on top of this body colour.
            albedo = mix(albedo, vec3(0.014, 0.020, 0.026) + albedo * 0.08, pool * 0.95);
            roughness = mix(roughness, 0.015, pool);
            metallic = mix(metallic, 0.0, pool);
            vec2 p = worldPos.xz;
            float t = w.weatherTime;
            float ph1 = dot(p, vec2(0.82, 0.37)) * 7.0 + t * 4.5 + waterNoise * 4.0;
            float ph2 = dot(p, vec2(-0.35, 0.93)) * 11.0 - t * 5.3 + waterNoise * 9.0;
            vec2 rippleGrad = vec2(0.82, 0.37) * cos(ph1) * 7.0 +
                              vec2(-0.35, 0.93) * cos(ph2) * 11.0;
            N = normalize(N + vec3(-rippleGrad.x, 0.0, -rippleGrad.y) * (0.014 * pool));
        }
    }
    float upMask = smoothstep(0.15, 0.70, n.y);
    if (!sheltered && dustCover > 0.0 && upMask > 0.0) {
        float dust = bf_weather_dust_patch(worldPos, wind, dustCover) * upMask;
        if (dust > 0.0) {
            vec3 dustColour = BF_WEATHER_DRIFT_DUST_COLOUR * mix(1.0, 0.62, wet);
            albedo = mix(albedo, dustColour, dust * 0.80);
            roughness = mix(roughness, 0.88, dust);
            metallic = mix(metallic, 0.0, dust);
        }
    }
    if (!sheltered && snowCover > 0.0 && upMask > 0.0) {
        float snow = bf_weather_snow_patch(worldPos, wind, snowCover) * upMask;
        if (snow > 0.0) {
            albedo = mix(albedo, vec3(0.80, 0.84, 0.90), snow);
            roughness = mix(roughness, 0.72, snow);
            metallic = mix(metallic, 0.0, snow);
        }
    }
    return pool;
}

// True when the world position is sheltered by the automatic sheared roof
// heightfield or an optional authored weather-shelter box (fog volume flagged
// block_weather). The roof query is one cell read at the wind-sheared sample
// point q = worldXZ + slope * (worldY - refY): the stored roof height at q is
// compared against the point's own height. Sheltered regions skip
// precipitation, ground media and surface wetness/snow/dust/puddles.
bool bf_weather_sheltered(FrameGlobalContext w, vec3 worldPos) {
    if (w.weatherRoofValid != 0u && BF_BUFFER_PRESENT(w.weatherRoofBufferAddr)) {
        vec2 q = worldPos.xz + vec2(w.weatherRoofSlopeX, w.weatherRoofSlopeZ) *
            (worldPos.y - w.weatherRoofRefY);
        vec2 cell = (q - vec2(w.weatherRoofOriginX, w.weatherRoofOriginZ)) /
            max(w.weatherRoofCellSize, 1e-4);
        float extent = float(w.weatherRoofCells);
        if (cell.x >= 0.0 && cell.y >= 0.0 && cell.x < extent && cell.y < extent) {
            int n = int(w.weatherRoofCells);
            int ix = int(cell.x);
            int iz = int(cell.y);
            WeatherRoofBuffer roof = w.weatherRoofBufferAddr;
            if (roof.data[iz * n + ix] > worldPos.y + 0.02) return true;
        }
    }
    if (w.weatherShelterCount == 0u || !BF_BUFFER_PRESENT(w.weatherShelterBufferAddr)) return false;
    WeatherShelterBuffer shelters = w.weatherShelterBufferAddr;
    WeatherShelter bounds = shelters.data[0];
    if (worldPos.x < bounds.boxMin.x || worldPos.y < bounds.boxMin.y ||
        worldPos.z < bounds.boxMin.z || worldPos.x > bounds.boxMax.x ||
        worldPos.y > bounds.boxMax.y || worldPos.z > bounds.boxMax.z) return false;
    uint count = min(w.weatherShelterCount, BF_WEATHER_SHELTER_MAX);
    for (uint i = 0u; i < count; ++i) {
        WeatherShelter s = shelters.data[i + 1u];
        if (worldPos.x >= s.boxMin.x && worldPos.y >= s.boxMin.y &&
            worldPos.z >= s.boxMin.z && worldPos.x <= s.boxMax.x &&
            worldPos.y <= s.boxMax.y && worldPos.z <= s.boxMax.z) return true;
    }
    return false;
}

// ---- Sub-day fronts, storm cells and drift noise -------------------------
// Mirrors the pure helpers in Core/atmosphere.odin. No persistent state.

float bf_weather_hash2(ivec2 p, int seed) {
    uint x = uint(p.x) * 1597334677u;
    x ^= uint(p.y) * 3812015801u;
    x ^= uint(seed) * 2798796415u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0xFFFFu) / 65535.0;
}

float bf_weather_value_noise(vec2 p, int seed) {
    vec2 fl = floor(p);
    vec2 f = p - fl;
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    ivec2 i = ivec2(fl);
    float a = bf_weather_hash2(i, seed);
    float b = bf_weather_hash2(i + ivec2(1, 0), seed);
    float c = bf_weather_hash2(i + ivec2(0, 1), seed);
    float d = bf_weather_hash2(i + ivec2(1, 1), seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Advected noise for placed fog volumes flagged wind_noise. Samples a
// wind-stretched field advected along the shared weather wind/time so volume
// fog billows and drifts with the weather instead of sitting still. Returns a
// density multiplier centred a little below 1.
float bf_weather_volume_noise(FrameGlobalContext w, vec3 worldPos) {
    vec2 wind = vec2(w.skyWindX, w.skyWindZ);
    float speed = length(wind);
    vec2 dir = speed > 1e-4 ? wind / speed : vec2(1.0, 0.0);
    vec2 across = vec2(-dir.y, dir.x);
    float advSpeed = max(speed * 0.55, 0.6);
    float along = dot(worldPos.xz, dir) - w.weatherTime * advSpeed;
    float side = dot(worldPos.xz, across);
    float n1 = bf_weather_value_noise(
        vec2(along / 7.5, (side + worldPos.y * 1.3) / 5.0) + vec2(3.1, 8.7), 613);
    float n2 = bf_weather_value_noise(
        vec2(along / 2.6 + 5.3, (side + worldPos.y * 2.1) / 2.2 + 1.9), 647);
    return clamp(0.20 + 1.45 * (0.62 * n1 + 0.38 * n2), 0.0, 1.7);
}

// 0..1 front envelope advected along the mean wind. Mirrors Core.weather_front_at.
float bf_weather_front(vec2 worldXZ, vec2 wind, float time) {
    float speed = length(wind);
    vec2 dir = speed > 1e-4 ? wind / speed : vec2(1.0, 0.0);
    float along = dot(worldXZ, dir);
    float across = dot(worldXZ, vec2(-dir.y, dir.x));
    float frontSpeed = max(speed * 0.65, 1.5);
    float adv = along - time * frontSpeed;
    float slow = bf_weather_value_noise(vec2(adv / 260.0, across / 520.0), 17);
    float fast = bf_weather_value_noise(vec2(adv / 90.0 + time * 0.03, across / 160.0), 43);
    return clamp(0.65 * slow + 0.35 * fast, 0.0, 1.0);
}

// 0..1 storm-cell mask drifting with the wind. Mirrors Core.weather_storm_cell_at.
float bf_weather_storm_cell(vec2 worldXZ, vec2 wind, float time) {
    vec2 p = (worldXZ - wind * time * 0.45) / 512.0;
    ivec2 c = ivec2(floor(p));
    float h = bf_weather_hash2(c, 91);
    return smoothstep(0.55, 0.85, h);
}

// Advected two-octave drift density noise (mean ~0.85, range 0..1.8).
float bf_weather_drift_noise(vec2 worldXZ, vec2 wind, float time, float height) {
    float speed = length(wind);
    vec2 dir = speed > 1e-4 ? wind / speed : vec2(1.0, 0.0);
    float advSpeed = max(speed * 0.55, 0.8);
    vec2 p = worldXZ - dir * (time * advSpeed);
    float f1 = 1.0 / max(height * 1.5, 2.0);
    float f2 = 1.0 / max(height * 0.55, 0.8);
    float n1 = bf_weather_value_noise(p * f1 + vec2(7.3, 1.7), 101);
    float n2 = bf_weather_value_noise(p * f2 + vec2(19.1, 5.3), 211);
    return clamp(0.35 + 1.05 * (0.62 * n1 + 0.38 * n2), 0.0, 1.8);
}

// Sparse noisy remap for the ground media: raw drift noise is dense and
// smooth, so threshold it with clear gaps. Dust concentrates into billowing
// walls, snow into thin wind-blown wisps and water mist into ragged streamers.
float bf_weather_drift_density_noise(float noise, bool sand) {
    if (sand) return smoothstep(0.50, 1.55, noise) * 1.55;
    return smoothstep(0.52, 1.55, noise) * 1.45;
}

float bf_weather_mist_density_noise(float noise) {
    return smoothstep(0.55, 1.55, noise) * 1.45;
}

// Rain-spray mist is sparser at the top end: threshold high and square the
// falloff so dense billows are rare instead of a broad filled veil.
float bf_weather_rain_spray_noise(float noise) {
    float t = clamp((noise - 0.78) / 0.77, 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);
    return t * t * 1.40;
}

// Gust lift 0..1 from medium amount and wind strength: denser drifting snow,
// sand, squall or rain spray and stronger wind raise the gust layer and its
// amplitude.
float bf_weather_gust_lift(float amount, float windSpeed) {
    float windEnergy = clamp(windSpeed / 16.0, 0.0, 1.0);
    return clamp(clamp(amount, 0.0, 1.0) * (0.35 + 0.65 * windEnergy), 0.0, 1.0);
}

// Gust activity for a blowing weather medium at a world position. Combines the
// shared stateless wind gust train (the same pulses foliage and precipitation
// feel) with advected large-scale gust sheets so dust, snow and rain mist pass
// through in bursts with clear gaps instead of blanketing the whole scene.
// `groundY` makes the vertical noise relative to the terrain; `lift` raises
// and strengthens gusts as the medium amount and wind grow.
float bf_weather_gust_activity(
    vec3 worldPos, float groundY, vec2 meanWind, float time, float seedOffset, float lift
) {
    float speed = length(meanWind);
    vec2 dir = speed > 1e-4 ? meanWind / speed : vec2(1.0, 0.0);
    vec2 across = vec2(-dir.y, dir.x);
    float advSpeed = max(speed * 0.45, 0.6);
    vec2 p = worldPos.xz - dir * (time * advSpeed);
    vec2 lac = vec2(dot(p, dir), dot(p, across));
    // Large-scale gust events open clear lulls between blowing regions, while
    // the sheets and laces below break each event into noisy wind streamers.
    float event = bf_weather_value_noise(
        vec2(lac.x / 280.0 - time * 0.05, lac.y / 160.0) + vec2(seedOffset + 9.3, 1.1), 389);
    float eventEnv = smoothstep(0.38, 0.68, event);
    // Gust sheets run long downwind and break up across and with height; laces
    // and vanes add finer wind-aligned streamers so the layer reads as passing
    // gust wisps rather than a smooth fog bank or vertical columns.
    float yv = max(worldPos.y - groundY, 0.0) * mix(1.0, 0.72, lift);
    float sheet = bf_weather_value_noise(
        vec2(lac.x / 64.0 - time * 0.16, (lac.y + yv * 0.35) / 38.0) + vec2(seedOffset, 4.3), 401);
    float lace = bf_weather_value_noise(
        vec2(lac.x / 22.0 - time * 0.42, (lac.y + yv * 0.90) / 13.0) + vec2(seedOffset + 2.1, 7.7), 419);
    float vane = bf_weather_value_noise(
        vec2(lac.x / 8.0 - time * 0.90, (lac.y + yv * 1.80) / 4.5) + vec2(seedOffset + 5.7, 2.9), 431);
    float sheetEnv = smoothstep(0.26, 0.78, 0.46 * sheet + 0.34 * lace + 0.20 * vane);
    // Shared temporal gust pulse on the same constant gust clock as
    // bf_wind_sample_at. Wind energy scales the coherence and amplitude only.
    float energy = clamp(speed / 10.0, 0.08, 2.6);
    float coherence = smoothstep(0.5, 1.4, 0.5 * energy);
    float pulse = bf_wind_gust(1.0, worldPos, time, int(seedOffset * 13.0), coherence);
    float burst = clamp(pulse / 0.90, 0.0, 1.8);
    float amp = 3.2 + 2.4 * lift;
    return clamp(sheetEnv * eventEnv * burst * amp, 0.0, amp + 0.2);
}

// Vertical shape of the near-ground drift layer above its ground height: top
// cutoff, ragged height-varying noise and a raised billow band whose centre
// climbs with gust lift. Keep separate from the exponential falloff so the
// analytic optical-depth integral and the froxel per-cell density stay aligned.
float bf_weather_drift_shape(
    vec3 worldPos, float groundY, vec2 wind, float time,
    float height, bool sand, float lift
) {
    float yAbove = max(worldPos.y - groundY, 0.0);
    float h = max(height, 0.1) * mix(1.0, 1.45, lift);
    float shape = 1.0 - smoothstep(h * 0.75, h * 1.35, yAbove);
    float speed = length(wind);
    vec2 dir = speed > 1e-4 ? wind / speed : vec2(1.0, 0.0);
    float hf = 1.0 / max(h, 1.0);
    vec2 adv = worldPos.xz - dir * (time * max(speed * 0.55, 0.8));
    float hn = bf_weather_value_noise(
        vec2(adv.x * hf + 3.7, (adv.y + yAbove * 2.0) * hf + 9.1), 311);
    float ragged = mix(0.58, 1.34, smoothstep(0.15, 0.85, hn));
    shape *= mix(1.0, ragged, sand ? 0.80 : 0.60);
    float centre = h * (sand ? 0.45 : 0.60) * (0.45 + 0.55 * lift);
    float spread = max(h * 0.60, 0.4);
    float band = exp(-pow((yAbove - centre) / spread, 2.0));
    shape += band * lift * (sand ? 0.38 : 0.32);
    return max(shape, 0.0);
}

float bf_weather_drift_falloff(float falloff, float lift) {
    return max(falloff, 0.0) / mix(1.0, 1.40, lift);
}

// Vertical density profile of the drift layer including its exponential
// falloff, for per-cell froxel injection. The analytic path uses the shape plus
// bf_fog_optical_depth with the same effective falloff.
float bf_weather_drift_profile(
    vec3 worldPos, float groundY, vec2 wind, float time,
    float height, float falloff, bool sand, float lift
) {
    float yAbove = max(worldPos.y - groundY, 0.0);
    float shape = bf_weather_drift_shape(worldPos, groundY, wind, time, height, sand, lift);
    return max(exp(-max(falloff, 0.0) * yAbove) * shape, 0.0);
}

// In-scatter radiance of a weather medium lit by the procedural sky. The sky
// only supplies the illumination level; the medium keeps its own scattering
// chroma so ochre dust does not wash out into the blue-grey ambient fog.
// `skyLit` is the already night-scaled sky ambient colour.
vec3 bf_weather_medium_lit(vec3 mediumColour, vec3 skyLit) {
    float lum = max(dot(skyLit, vec3(0.2126, 0.7152, 0.0722)), 1e-5);
    return mediumColour * (lum / 0.55) * 0.85;
}

// Direct-sun in-scatter through the weather medium: dust dims and warms the
// glow, blowing snow stays cool and bright, a squall front dims it to slate.
void bf_weather_sun_response(
    float dustFraction, float snowFraction, float squallFraction,
    out vec3 tint, out float scale
) {
    float sum = dustFraction + snowFraction + squallFraction;
    if (sum < 1e-4) {
        tint = vec3(1.0);
        scale = 1.0;
        return;
    }
    float inv = 1.0 / sum;
    vec3 dustTint = vec3(1.00, 0.66, 0.34);
    vec3 snowTint = vec3(0.92, 0.96, 1.04);
    vec3 squallTint = vec3(0.72, 0.78, 0.90);
    tint = (dustTint * dustFraction + snowTint * snowFraction + squallTint * squallFraction) * inv;
    scale = (0.42 * dustFraction + 0.85 * snowFraction + 0.55 * squallFraction) * inv;
}

// Advected drift flow (mean drift plus curl noise) in m/s. Mirrors
// Core.weather_flow_at.
const float BF_WEATHER_CURL_SPEED = 1.5;
const float BF_WEATHER_CURL_FEATURE_M = 48.0;
const int BF_WEATHER_CURL_SEED = 131;

vec2 bf_weather_flow(vec2 worldXZ, vec2 wind, float time) {
    float speed = length(wind);
    vec2 dir = speed > 1e-4 ? wind / speed : vec2(1.0, 0.0);
    float advSpeed = max(speed * 0.55, 0.8);
    vec2 p = worldXZ - dir * (time * advSpeed);
    vec2 q = p * (1.0 / BF_WEATHER_CURL_FEATURE_M);
    float d = 0.02;
    float dndx = bf_weather_value_noise(q + vec2(d, 0.0), BF_WEATHER_CURL_SEED) -
                 bf_weather_value_noise(q - vec2(d, 0.0), BF_WEATHER_CURL_SEED);
    float dndz = bf_weather_value_noise(q + vec2(0.0, d), BF_WEATHER_CURL_SEED) -
                 bf_weather_value_noise(q - vec2(0.0, d), BF_WEATHER_CURL_SEED);
    float inv = BF_WEATHER_CURL_SPEED / (2.0 * d);
    return dir * advSpeed + vec2(dndz, -dndx) * inv;
}

uint bf_weather_hash32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Seeded bolt geometry from a strike seed. Mirrors Core.weather_lightning_bolt.
void bf_weather_lightning_bolt(uint seed, out float azimuth, out float distanceM, out float lean) {
    uint h0 = bf_weather_hash32(seed ^ 0x9E3779B9u);
    uint h1 = bf_weather_hash32(h0 + 0x7F4A7C15u);
    uint h2 = bf_weather_hash32(h1 + 0x7F4A7C15u);
    float u0 = float(h0 >> 8) * (1.0 / 16777216.0);
    float u1 = float(h1 >> 8) * (1.0 / 16777216.0);
    float u2 = float(h2 >> 8) * (1.0 / 16777216.0);
    azimuth = u0 * 6.28318530718;
    distanceM = 320.0 + 800.0 * u1;
    lean = u2 * 2.0 - 1.0;
}

// Sub-day precipitation modulation shared by particles and cloud/fog consumers.
float bf_weather_precip_modulation(FrameGlobalContext w, vec2 worldXZ, float time) {
    vec2 wind = vec2(w.skyWindX, w.skyWindZ);
    float front = bf_weather_front(worldXZ, wind, time);
    float cell = bf_weather_storm_cell(worldXZ, wind, time);
    // Gentle continuous modulation: fronts vary density by ~20% instead of
    // cutting wide dry slabs, while storms add cell-driven bursts.
    return clamp(
        0.80 + 0.20 * front + 0.30 * cell * clamp(w.weatherStorm, 0.0, 1.0),
        0.72, 1.32);
}

// Squall front wall profile (0..1) used by the froxel and analytic fog paths.
float bf_weather_squall_wall(float front, float intensity) {
    float wall = smoothstep(0.56, 0.68, front) * (1.0 - smoothstep(0.80, 0.94, front));
    return wall * clamp(intensity, 0.0, 1.0);
}

// Lightning flash colour and radiance from the per-frame CPU schedule. The seed
// varies the blue-white tint and a subtle directional bias per strike.
vec3 bf_weather_lightning_colour(uint seed) {
    float v = float(seed & 255u) / 255.0;
    return mix(vec3(0.72, 0.80, 1.00), vec3(0.95, 0.92, 1.00), v);
}

vec3 bf_weather_lightning_flash(float intensity, uint seed) {
    float i = clamp(intensity, 0.0, 1.0);
    if (i <= 0.0) return vec3(0.0);
    return bf_weather_lightning_colour(seed) * i;
}

// World-space direction from `worldPos` toward the active strike's cloud
// anchor; `eye` matches the camera that anchors the seeded bolt geometry.
vec3 bf_weather_lightning_light_dir(FrameGlobalContext w, vec3 eye, vec3 worldPos) {
    float az, dist, lean;
    bf_weather_lightning_bolt(w.weatherLightningSeed, az, dist, lean);
    float topY = max(w.skyCloudLayerA[0].z, eye.y + 80.0);
    vec3 anchor = vec3(eye.x + cos(az) * dist, topY, eye.z + sin(az) * dist);
    vec3 d = anchor - worldPos;
    return dot(d, d) > 1e-4 ? normalize(d) : vec3(0.0, 1.0, 0.0);
}

// Scene-referred radiance of the active lightning flash on exposed surfaces.
vec3 bf_weather_lightning_surface_light(FrameGlobalContext w) {
    float intensity = clamp(w.weatherLightning, 0.0, 1.0);
    if (intensity <= 0.001) return vec3(0.0);
    return bf_weather_lightning_colour(w.weatherLightningSeed) *
           (intensity * BF_WEATHER_LIGHTNING_SURFACE_SCALE);
}

// Active camera eye used as the reference point for the seeded strike anchor.
bool bf_weather_camera_eye(FrameGlobalContext w, out vec3 eye) {
    uint dense = GET_SPARSE_INDEX(w.cameraSparseMapBufferAddr, w.activeCameraEntity);
    if (dense == INVALID_INDEX) {
        eye = vec3(0.0);
        return false;
    }
    eye = (GET_CAMERA(w.cameraBufferAddr, dense)).eye.xyz;
    return true;
}

// Terrain ground height under a world XZ position for per-cell drift/squall and
// precipitation ground contact. Bilinearly samples the heightfield and clamps
// to the boundary height outside its footprint. Never blends to the camera's
// ground scalar: an elevated camera/fringe terrain would lift the fog floor into
// the air beyond the map edge.
float bf_weather_ground_height(FrameGlobalContext w, vec2 worldXZ) {
    float fallback = w.weatherDriftBase;
    if (w.terrainHeightValid == 0u) return fallback;
    float cellSize = max(w.terrainHeightCellSize, 1e-4);
    float cells = float(w.terrainHeightCells);
    if (cells <= 0.0) return fallback;
    float sx = (worldXZ.x - w.terrainHeightOriginX) / cellSize;
    float sz = (worldXZ.y - w.terrainHeightOriginZ) / cellSize;
    float fx = clamp(sx, 0.0, cells);
    float fz = clamp(sz, 0.0, cells);
    int width = int(w.terrainHeightCells) + 1;
    int x0 = int(floor(fx));
    int z0 = int(floor(fz));
    int x1 = min(x0 + 1, width - 1);
    int z1 = min(z0 + 1, width - 1);
    float tx = fx - float(x0);
    float tz = fz - float(z0);
    WeatherTerrainHeightBuffer heights = w.terrainHeightBufferAddr;
    float h00 = heights.data[z0 * width + x0];
    float h10 = heights.data[z0 * width + x1];
    float h01 = heights.data[z1 * width + x0];
    float h11 = heights.data[z1 * width + x1];
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

// 0..1 terrain-footprint coverage for the ground weather medium. Flat maps own
// the whole authored terrain array, so drift/squall/spray density fades to zero
// at the map edge instead of forming a floating slab over empty air. Tiled maps
// upload a camera-centred window (terrainHeightWindow != 0) with terrain still
// continuing outside it, so their coverage stays full.
const float BF_WEATHER_GROUND_EDGE_FADE_M = 24.0;
float bf_weather_ground_coverage(FrameGlobalContext w, vec2 worldXZ) {
    if (w.terrainHeightValid == 0u) return 1.0;
    if (w.terrainHeightWindow != 0u) return 1.0;
    float cellSize = max(w.terrainHeightCellSize, 1e-4);
    float cells = float(w.terrainHeightCells);
    if (cells <= 0.0) return 1.0;
    float sx = (worldXZ.x - w.terrainHeightOriginX) / cellSize;
    float sz = (worldXZ.y - w.terrainHeightOriginZ) / cellSize;
    // Signed metres inside the terrain footprint (positive inside, negative
    // beyond the border). Reaching zero at the border means no fog/weather
    // medium can ever extend past the terrain edge.
    float edgeDist = min(min(sx, cells - sx), min(sz, cells - sz)) * cellSize;
    return smoothstep(0.0, BF_WEATHER_GROUND_EDGE_FADE_M, edgeDist);
}

// Clip a world-space ray to the flat-map terrain footprint in XZ. Returns false
// when the ray never enters the footprint within [start, end]. Flat maps own
// the whole authored terrain array, so fog and weather media stop at the map
// border instead of dragging a slab across the empty sky past the edge. Tiled
// maps upload a camera-centred window with terrain continuing beyond it, and
// terrain-less maps keep full coverage, so both return the unclipped span.
bool bf_weather_footprint_span(
    FrameGlobalContext w, vec3 origin, vec3 dir, float start, float end,
    out float tEnter, out float tExit
) {
    tEnter = start;
    tExit = end;
    if (w.terrainHeightValid == 0u || w.terrainHeightWindow != 0u) return end > start;
    float cellSize = max(w.terrainHeightCellSize, 1e-4);
    float cells = float(w.terrainHeightCells);
    if (cells <= 0.0) return end > start;
    float minX = w.terrainHeightOriginX;
    float minZ = w.terrainHeightOriginZ;
    float maxX = minX + cells * cellSize;
    float maxZ = minZ + cells * cellSize;
    float t0 = start;
    float t1 = end;
    if (abs(dir.x) < 1e-6) {
        if (origin.x < minX || origin.x > maxX) return false;
    } else {
        float inv = 1.0 / dir.x;
        float ta = (minX - origin.x) * inv;
        float tb = (maxX - origin.x) * inv;
        if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; }
        t0 = max(t0, ta);
        t1 = min(t1, tb);
    }
    if (abs(dir.z) < 1e-6) {
        if (origin.z < minZ || origin.z > maxZ) return false;
    } else {
        float inv = 1.0 / dir.z;
        float ta = (minZ - origin.z) * inv;
        float tb = (maxZ - origin.z) * inv;
        if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; }
        t0 = max(t0, ta);
        t1 = min(t1, tb);
    }
    if (t1 <= t0) return false;
    tEnter = max(t0, start);
    tExit = min(t1, end);
    return tExit > tEnter;
}

#endif
