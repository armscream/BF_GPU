#ifndef BF_GPU_INCLUDES_COMMON_WEATHER_GLSL
#define BF_GPU_INCLUDES_COMMON_WEATHER_GLSL

#include "FrameGlobalContext.glsl"

// Weather/temperature coupling shared by the thermal shaders. Constants mirror
// Core/atmosphere.odin (WEATHER_THERMAL_*_C and WEATHER_FLAG_*).

const float BF_WEATHER_THERMAL_MIN_C = -40.0;
const float BF_WEATHER_THERMAL_MAX_C = 55.0;

const uint WEATHER_FLAG_PRECIP_ACTIVE = 1u;
const uint WEATHER_FLAG_DUST_ACTIVE = 2u;
const uint WEATHER_FLAG_STORM = 4u;
const uint WEATHER_FLAG_OVERCAST = 8u;

// Mirrors Core.Precip_Type ordinals.
const uint BF_PRECIP_NONE = 0u;
const uint BF_PRECIP_RAIN = 1u;
const uint BF_PRECIP_SNOW = 2u;
const uint BF_PRECIP_SLEET = 3u;
const uint BF_PRECIP_DUST = 4u;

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
    float absorbed = (1.0 - 0.65 * effectiveAlbedo) *
        mix(1.0, 0.55, clamp(roughness, 0.0, 1.0));
    absorbed *= 1.0 - 0.45 * clamp(metalness, 0.0, 1.0);
    float solar = facing * sunPower * absorbed * 0.30 * solarScale * sunClear;
    solar *= 1.0 - 0.60 * snowCover;
    return clamp(base + solar + localBias, 0.0, 1.0);
}

// Weather-driven surface cover shared by Traditional and terrain shading. Wet
// surfaces darken and sharpen; snow blends upward-facing surfaces toward a
// bright matte coat.
void bf_weather_surface_response(
    FrameGlobalContext w,
    vec3 N,
    inout vec3 albedo,
    inout float roughness,
    inout float metallic
) {
    vec3 n = normalize(N);
    float up = clamp(n.y, 0.0, 1.0);
    up = up * up * (3.0 - 2.0 * up);
    float wet = clamp(w.weatherWetness, 0.0, 1.0);
    if (wet > 0.0) {
        float puddle = wet * (0.55 + 0.45 * up);
        albedo *= mix(1.0, 0.66, puddle);
        roughness = clamp(mix(roughness, min(roughness * 0.45, 0.16), puddle), 0.045, 1.0);
    }
    float snow = clamp(w.weatherSnowCover, 0.0, 1.0) * smoothstep(0.15, 0.70, n.y);
    if (snow > 0.0) {
        albedo = mix(albedo, vec3(0.80, 0.84, 0.90), snow);
        roughness = mix(roughness, 0.72, snow);
        metallic = mix(metallic, 0.0, snow);
    }
}

#endif
