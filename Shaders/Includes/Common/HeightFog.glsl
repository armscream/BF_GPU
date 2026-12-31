#ifndef BF_GPU_INCLUDES_COMMON_HEIGHT_FOG_GLSL
#define BF_GPU_INCLUDES_COMMON_HEIGHT_FOG_GLSL

// Analytic height fog / aerial-perspective layer shared by the composite
// fallback and the precomputed AnalyticFog pass in the post chain.

#include "../Core.glsl"
#include "FrameGlobalContext.glsl"
#include "Camera.glsl"
#include "../Utils/DepthMath.glsl"
#include "Atmosphere.glsl"
#include "Weather.glsl"
#include "CloudShadow.glsl"
#include "ShadowCascade.glsl"

float bf_fog_density_at(float density, float falloff, float base, float y) {
    // Clamp below the base: exponential growth under a raised ground-fog base
    // turns valleys at map edges into opaque fog walls.
    return density * exp(-falloff * max(y - base, 0.0));
}

// Analytic integral of the exponential height density along a ray. Fog only
// accumulates beyond `start`, and `maxDist` (0 = unlimited) caps the path.
// Rays that cross the fog base integrate the constant below-base layer and the
// exponential above-base layer separately.
float bf_fog_optical_depth(
    float camY, float dirY, float distance,
    float density, float falloff, float base, float start, float maxDist
) {
    if (density <= 0.0 || distance <= 0.0) return 0.0;
    float t0 = max(start, 0.0);
    float t1 = maxDist > 0.0 ? min(distance, maxDist) : distance;
    if (t1 <= t0) return 0.0;

    float span = t1 - t0;
    float y0 = camY + dirY * t0;
    float y1 = camY + dirY * t1;
    float k = falloff * dirY;
    if (abs(k) < 1e-6) return bf_fog_density_at(density, falloff, base, y0) * span;
    float tCross = (base - camY) / dirY;
    if (tCross > t0 && tCross < t1) {
        float belowLen = dirY > 0.0 ? (tCross - t0) : (t1 - tCross);
        float tAbove = dirY > 0.0 ? tCross : t0;
        float aboveLen = dirY > 0.0 ? (t1 - tCross) : (tCross - t0);
        float yAbove = camY + dirY * tAbove;
        float dAbove = bf_fog_density_at(density, falloff, base, yAbove);
        return density * belowLen + dAbove * (1.0 - exp(-k * aboveLen)) / k;
    }
    if (y0 <= base && y1 <= base) return density * span;
    float density0 = bf_fog_density_at(density, falloff, base, y0);
    return density0 * (1.0 - exp(-k * span)) / k;
}

// Integrates the base height fog only along the part of the ray inside the
// flat-map terrain footprint, weighting density by the same edge fade the
// weather medium uses. Rays that exit the footprint stop accumulating fog
// instead of dragging a lifted slab across the empty sky past the border.
float bf_fog_optical_depth_footprint(
    FrameGlobalContext w, vec3 eye, vec3 dir, float distance,
    float density, float falloff, float base, float start, float maxDist
) {
    float spanStart = max(start, 0.0);
    float spanEnd = maxDist > 0.0 ? min(distance, maxDist) : distance;
    if (density <= 0.0 || spanEnd <= spanStart) return 0.0;
    float tEnter, tExit;
    if (!bf_weather_footprint_span(w, eye, dir, spanStart, spanEnd, tEnter, tExit)) return 0.0;
    const int COVERAGE_SEGMENTS = 6;
    float stepLen = (tExit - tEnter) / float(COVERAGE_SEGMENTS);
    float od = 0.0;
    for (int i = 0; i < COVERAGE_SEGMENTS; ++i) {
        float s0 = tEnter + stepLen * float(i);
        float s1 = (i == COVERAGE_SEGMENTS - 1) ? tExit : s0 + stepLen;
        float coverage = bf_weather_ground_coverage(w, eye.xz + dir.xz * (0.5 * (s0 + s1)));
        if (coverage <= 0.0) continue;
        od += bf_fog_optical_depth(
            eye.y, dir.y, s1, density * coverage, falloff, base, s0, s1);
    }
    return od;
}

// Single-cascade rotated 4-tap shadowing for the analytic fog path so low-tier
// and blended height fog still show coarse light shafts.
float bf_fog_shadow_tap(
    vec3 worldPos, float viewDepth, vec3 lightDir,
    ShadowCascadeBuffer scb, sampler2DArray shadowMap, sampler2DArray shadowDynamic
) {
    if (lightDir.y <= 0.01 || !BF_BUFFER_PRESENT(scb)) return 1.0;
    float noise = bf_pcss_world_noise(worldPos);
    int cascade = bf_pcss_select_cascade(scb, viewDepth, noise);
    if (cascade < 0) return 1.0;
    vec4 lp = scb.data.viewProj[cascade] * vec4(worldPos, 1.0);
    if (abs(lp.w) < 1e-6) return 1.0;
    vec3 p = lp.xyz / lp.w;
    if (p.z < 0.0 || p.z > 1.0) return 1.0;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 1.0;
    float receiver = p.z - 0.0015;
    float angle = noise * 6.28318530718;
    float rc = cos(angle);
    float rs = sin(angle);
    float radiusUV = scb.data.params2.x;
    ivec2 mapSize = ivec2(int(scb.data.params2.y + 0.5));
    float visible = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 offset = bf_pcss_disk(i, 4, rc, rs) * radiusUV;
        vec2 suv = clamp(uv + offset, 0.0, 1.0);
        ivec3 tc = ivec3(clamp(ivec2(suv * vec2(mapSize)), ivec2(0), mapSize - 1), cascade);
        float d = texelFetch(shadowMap, tc, 0).r;
        float dd = texelFetch(shadowDynamic, tc, 0).r;
        visible += (receiver <= d && receiver <= dd) ? 1.0 : 0.0;
    }
    return visible * 0.25;
}

// Analytic fallback for local fog volume entities when the froxel grid is off
// (low tier): ray/AABB clipped optical depth with a midpoint density sample.
void bf_local_fog_volumes(
    FrameContextBuffer ctx, vec3 eye, vec3 dir, float maxDist,
    out float od, out vec3 colourWeighted, out float anisoWeighted
) {
    od = 0.0;
    colourWeighted = vec3(0.0);
    anisoWeighted = 0.0;
    if (ctx.data.fogVolumeCount == 0u || !BF_BUFFER_PRESENT(ctx.data.fogVolumeBufferAddr)) return;
    FogVolumeBuffer volumes = ctx.data.fogVolumeBufferAddr;
    uint count = min(ctx.data.fogVolumeCount, 64u);
    for (uint vi = 0u; vi < count; ++vi) {
        FogVolume v = volumes.data[vi];
        if (v.params.x <= 0.5) continue;
        vec3 bmin = v.boxMinRadius.xyz;
        vec3 bmax = v.boxMaxDensity.xyz;
        float t0 = 0.0;
        float t1 = maxDist;
        for (int axis = 0; axis < 3; ++axis) {
            float o = eye[axis];
            float d = dir[axis];
            if (abs(d) < 1e-6) {
                if (o < bmin[axis] || o > bmax[axis]) { t0 = 1.0; t1 = 0.0; break; }
            } else {
                float a = (bmin[axis] - o) / d;
                float b = (bmax[axis] - o) / d;
                if (a > b) { float tmp = a; a = b; b = tmp; }
                t0 = max(t0, a);
                t1 = min(t1, b);
                if (t0 >= t1) break;
            }
        }
        if (t1 <= t0) continue;
        vec3 p = eye + dir * (0.5 * (t0 + t1));
        vec3 ext = max(bmax - bmin, vec3(1e-4));
        vec3 d = min(p - bmin, bmax - p);
        float edge = clamp(min(min(d.x, d.y), d.z) / (0.15 * min(min(ext.x, ext.y), ext.z)), 0.0, 1.0);
        edge = edge * edge * (3.0 - 2.0 * edge);
        float centerY = 0.5 * (bmin.y + bmax.y);
        float fall = exp(-max(v.colorFalloff.a, 0.0) * max(p.y - centerY, 0.0));
        float localDensity = max(v.boxMaxDensity.w, 0.0) * fall * edge;
        if (localDensity <= 0.0) continue;
        // Volumes flagged wind_noise billow with the shared weather wind so
        // placed fog joins the weather medium instead of sitting static.
        if (v.params.z > 0.5) localDensity *= bf_weather_volume_noise(ctx.data, p);
        float span = t1 - t0;
        od += localDensity * span;
        colourWeighted += v.colorFalloff.rgb * localDensity * span;
        anisoWeighted += clamp(v.params.y, -0.95, 0.95) * localDensity * span;
    }
}

// Scene-referred analytic fog term: returns xyz = in-scatter weighted by
// (1 - transmittance), w = transmittance. Depth >= 1 is sky; the path is
// clamped to the configured max distance so the sky gains aerial perspective
// without a finite hit.
vec4 bf_height_fog_term(
    vec2 uv, float depth, FrameContextBuffer ctx, float blend,
    ShadowCascadeBuffer scb, sampler2DArray shadowMap, sampler2DArray shadowDynamic
) {
    float density = ctx.data.fogDensity * max(ctx.data.fogDensityScale, 0.0) * clamp(blend, 0.0, 1.0);
    float haze = clamp(ctx.data.skyHaze, 0.0, 4.0);
    float aerosolDensity = BF_ATMO_AEROSOL_SHAFT_DENSITY * haze * clamp(blend, 0.0, 1.0);
    bool froxelActive = ctx.data.froxelWidth > 0u && ctx.data.froxelHeight > 0u && ctx.data.froxelSlices > 0u;
    bool localFallback = !froxelActive && ctx.data.fogVolumeCount > 0u;
    // The froxel grid already integrates the drift/squall medium; only the
    // analytic fallback adds it here, and only for geometry, matching the froxel
    // path (which is skipped on sky pixels). Sky rays must not see near-ground
    // gust sheets as large flat patches across the sky.
    float weatherBlend = (froxelActive || depth >= 1.0) ? 0.0 : 1.0;
    float driftIntensity = clamp(ctx.data.weatherDriftIntensity, 0.0, 1.0) * weatherBlend;
    float squallIntensity = clamp(ctx.data.weatherSquall, 0.0, 1.0) * weatherBlend;
    float windSpeedForSpray = length(vec2(ctx.data.skyWindX, ctx.data.skyWindZ));
    float rainSpray = 0.0;
    if ((ctx.data.weatherPrecipType == BF_PRECIP_RAIN || ctx.data.weatherPrecipType == BF_PRECIP_SLEET) &&
        ctx.data.weatherPrecipIntensity > 0.001) {
        rainSpray = clamp(ctx.data.weatherPrecipIntensity, 0.0, 1.0) *
            smoothstep(2.0, 11.0, windSpeedForSpray) * weatherBlend;
    }
    if (density <= 0.0 && aerosolDensity <= 0.0 && !localFallback &&
        driftIntensity <= 0.001 && squallIntensity <= 0.001 && rainSpray <= 0.001)
        return vec4(0.0, 0.0, 0.0, 1.0);
    uint dense = ctx.data.activeCameraDense;
    if (dense == INVALID_INDEX) return vec4(0.0, 0.0, 0.0, 1.0);
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    vec3 worldPos = ReconstructWorldPosition(uv, depth, cam.viewProjVulkanInv);
    bool perspective = IsPerspectiveProjection(cam.projVulkan);
    vec3 rayOrigin;
    vec3 dir;
    float distance;
    if (perspective) {
        vec3 toPoint = worldPos - cam.eye.xyz;
        distance = length(toPoint);
        dir = distance > 1e-5 ? toPoint / distance : vec3(0.0, 0.0, -1.0);
        rayOrigin = cam.eye.xyz;
    } else {
        // Orthographic camera forward; this pixel's parallel ray is anchored on
        // its near-plane point so distance stays view depth.
        dir = normalize(-cam.view[2].xyz);
        distance = ConvertDepthToLinearCamera(depth, cam);
        rayOrigin = worldPos - dir * distance;
    }
    // With the aerial-perspective LUT active the analytic height fog is a local
    // ground-mist layer only; the LUT owns long-range scattering.
    float fogMax = ctx.data.fogMaxDistance;
    if (ctx.data.skyMode >= 1u) {
        fogMax = fogMax > 0.0 ? min(fogMax, 750.0) : 750.0;
    }
    if (depth >= 1.0) distance = fogMax;

    // Weather drift medium: the analytic path integrates the advected drift
    // noise and squall wall over a few ray segments instead of a single
    // mid-point sample. The froxel path integrates it per cell.
    uint weatherFlags = ctx.data.weatherFlags;
    bool sand = (weatherFlags & WEATHER_FLAG_SANDSTORM) != 0u;
    vec2 weatherWind = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
    float weatherTime = ctx.data.weatherTime;
    float weatherSpeed = windSpeedForSpray;
    float driftDensity = 0.0;
    float squallDensity = 0.0;
    float sprayDensity = 0.0;
    float driftOd = 0.0;
    float squallOd = 0.0;
    float sprayOd = 0.0;
    float rayStart = max(ctx.data.fogStart, 0.0);
    float rayEnd = fogMax > 0.0 ? min(distance, fogMax) : distance;
    // Flat-map fog and weather media live on the terrain footprint: clip the
    // analytic ray at the map border so no lifted slab extends past the edge.
    float weatherStart = rayStart;
    float weatherEnd = rayEnd;
    bool hasFootprint = bf_weather_footprint_span(
        ctx.data, rayOrigin, dir, rayStart, rayEnd, weatherStart, weatherEnd);
    if (hasFootprint &&
        (driftIntensity > 0.001 || squallIntensity > 0.001 || rainSpray > 0.001)) {
        float driftLift = bf_weather_gust_lift(driftIntensity, weatherSpeed);
        float squallLift = bf_weather_gust_lift(squallIntensity, weatherSpeed);
        float sprayLift = bf_weather_gust_lift(rainSpray, weatherSpeed);
        float driftFalloff = bf_weather_drift_falloff(ctx.data.weatherDriftFalloff, driftLift);
        float squallHeight = BF_WEATHER_SQUALL_HEIGHT * (0.72 + 0.55 * squallLift);
        float squallFalloff = max(
            ctx.data.weatherDriftFalloff * 0.20 / (1.0 + 0.60 * squallLift), 0.004);
        float sprayHeight = (1.4 + 3.2 * rainSpray) * (1.0 + 0.80 * sprayLift);
        float sprayFalloff = max(2.5 / max(sprayHeight, 0.1), 0.02);
        const int WEATHER_SAMPLES = 3;
        float span = (weatherEnd - weatherStart) / float(WEATHER_SAMPLES);
        float driftSum = 0.0;
        float squallSum = 0.0;
        float spraySum = 0.0;
        float driftHeight = max(ctx.data.weatherDriftHeight, 0.1);
        for (int i = 0; i < WEATHER_SAMPLES; ++i) {
            float s0 = weatherStart + span * float(i);
            float s1 = (i == WEATHER_SAMPLES - 1) ? weatherEnd : s0 + span;
            vec3 samplePos = rayOrigin + dir * (0.5 * (s0 + s1));
            if (bf_weather_sheltered(ctx.data, samplePos)) continue;
            float coverage = bf_weather_ground_coverage(ctx.data, samplePos.xz);
            if (coverage <= 0.0) continue;
            float ground = bf_weather_ground_height(ctx.data, samplePos.xz);
            if (driftIntensity > 0.001) {
                float noise = bf_weather_drift_density_noise(
                    bf_weather_drift_noise(samplePos.xz, weatherWind, weatherTime, driftHeight), sand);
                if (noise > 0.0) {
                    float gust = bf_weather_gust_activity(
                        samplePos, ground, weatherWind, weatherTime,
                        sand ? 11.0 : 23.0, driftLift);
                    float shape = bf_weather_drift_shape(
                        samplePos, ground, weatherWind, weatherTime,
                        driftHeight, sand, driftLift);
                    float densityScale = sand ? BF_WEATHER_DRIFT_DUST_DENSITY : BF_WEATHER_DRIFT_SNOW_DENSITY;
                    float d = densityScale * driftIntensity * noise * shape * gust * 0.85 * coverage;
                    driftSum += d;
                    driftOd += bf_fog_optical_depth(
                        rayOrigin.y, dir.y, s1, d, driftFalloff,
                        ground, s0, s1);
                }
            }
            if (squallIntensity > 0.001) {
                float front = bf_weather_front(samplePos.xz, weatherWind, weatherTime);
                float wall = bf_weather_squall_wall(front, squallIntensity);
                if (wall > 0.0) {
                    float squallGust = bf_weather_gust_activity(
                        samplePos, ground, weatherWind, weatherTime, 37.0, squallLift);
                    float squallMod = 0.16 + 0.84 * clamp(squallGust, 0.0, 2.0);
                    float squallMist = bf_weather_mist_density_noise(bf_weather_drift_noise(
                        samplePos.xz + vec2(-13.0, 7.0), weatherWind, weatherTime,
                        12.0 + 14.0 * squallLift));
                    float yAbove = max(samplePos.y - ground, 0.0);
                    float squallShape = 1.0 - smoothstep(squallHeight * 0.6, squallHeight, yAbove);
                    float q = BF_WEATHER_SQUALL_DENSITY * wall * squallShape * squallMod * squallMist * 0.85 * coverage;
                    squallSum += q;
                    squallOd += bf_fog_optical_depth(
                        rayOrigin.y, dir.y, s1, q, squallFalloff, ground, s0, s1);
                }
            }
            if (rainSpray > 0.001) {
                float noise = bf_weather_rain_spray_noise(bf_weather_drift_noise(
                    samplePos.xz + vec2(17.0, -9.0), weatherWind, weatherTime, sprayHeight));
                if (noise > 0.0) {
                    float shape = bf_weather_drift_shape(
                        samplePos, ground, weatherWind, weatherTime,
                        sprayHeight, false, sprayLift);
                    float gust = bf_weather_gust_activity(
                        samplePos, ground, weatherWind, weatherTime, 53.0, sprayLift);
                    float d = BF_WEATHER_RAIN_SPRAY_DENSITY * rainSpray * noise * shape * gust * 0.85 * coverage;
                    spraySum += d;
                    sprayOd += bf_fog_optical_depth(
                        rayOrigin.y, dir.y, s1, d, sprayFalloff, ground, s0, s1);
                }
            }
        }
        driftDensity = driftSum / float(WEATHER_SAMPLES);
        squallDensity = squallSum / float(WEATHER_SAMPLES);
        sprayDensity = spraySum / float(WEATHER_SAMPLES);
    }
    float weatherDensity = driftDensity + squallDensity + sprayDensity;

    float od = bf_fog_optical_depth_footprint(
        ctx.data, rayOrigin, dir, distance,
        density, ctx.data.fogFalloff, ctx.data.fogBaseHeight,
        ctx.data.fogStart, fogMax);
    if (aerosolDensity > 0.0) {
        od += bf_fog_optical_depth(
            rayOrigin.y, dir.y, distance,
            aerosolDensity, BF_ATMO_AEROSOL_SHAFT_FALLOFF, ctx.data.fogBaseHeight,
            ctx.data.fogStart, fogMax);
    }
    od += driftOd + squallOd + sprayOd;
    float localOd = 0.0;
    vec3 localColourWeighted = vec3(0.0);
    float localAnisoWeighted = 0.0;
    if (localFallback) {
        float localMax = fogMax > 0.0 ? min(distance, fogMax) : distance;
        bf_local_fog_volumes(
            ctx, rayOrigin, dir, localMax, localOd, localColourWeighted, localAnisoWeighted);
        od += localOd;
    }
    float transmittance = exp(-max(od, 0.0));
    float vanish = 1.0 - transmittance;
    if (vanish <= 1e-5) return vec4(0.0, 0.0, 0.0, transmittance);

    // Key light mirrors Traditional.frag so the scattering glow matches the
    // direct term.
    vec3 envSun = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
    vec3 keyL = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
    vec3 keyRadiance = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
    Bf_Atmosphere atmo = bf_atmosphere_from_ctx(ctx);
    bool moonKey = proceduralSky && atmo.sunDir.y <= 0.02 && atmo.moonDir.y > 0.02;
    if (moonKey) {
        keyL = bf_atmo_moon_dir(atmo);
        keyRadiance = bf_atmo_moon_radiance(atmo) * bf_atmo_night_factor(atmo);
    }
    if (!proceduralSky && dot(keyRadiance, keyRadiance) < 1e-4) keyRadiance = vec3(1.15, 1.12, 1.06);
    if (!proceduralSky && ctx.data.directionLightCount > 0u && BF_BUFFER_PRESENT(ctx.data.directionLightDataBufferAddr)) {
        GpuDirectionalLight first = GET_DIRECTIONAL_LIGHT(ctx.data.directionLightDataBufferAddr, 0u);
        keyL = normalize(first.directionIntensity.xyz);
        keyRadiance = first.colour.rgb * first.directionIntensity.w;
        moonKey = false;
    }

    float dustFraction = 0.0;
    float snowFraction = 0.0;
    float squallFraction = 0.0;
    vec3 weatherColour = vec3(0.0);
    float weatherWeight = clamp((driftOd + squallOd + sprayOd) / max(od, 1e-5), 0.0, 1.0);
    if (weatherDensity > 1e-5) {
        vec3 driftColour = sand ? BF_WEATHER_DRIFT_DUST_COLOUR : BF_WEATHER_DRIFT_SNOW_COLOUR;
        weatherColour = (
            driftDensity * driftColour +
            squallDensity * BF_WEATHER_SQUALL_COLOUR +
            sprayDensity * BF_WEATHER_RAIN_SPRAY_COLOUR) / weatherDensity;
        float invWeather = 1.0 / weatherDensity;
        dustFraction = sand ? driftDensity * invWeather : 0.0;
        snowFraction = sand ? 0.0 : driftDensity * invWeather;
        squallFraction = (squallDensity + sprayDensity) * invWeather;
    }
    // Blowing snow is a near-isotropic scatterer; dust and squalls keep the
    // scene's forward fog phase. Placed volumes contribute their own anisotropy
    // weighted by their share of the optical depth.
    float baseAniso = mix(ctx.data.fogAnisotropy, 0.05, snowFraction * 0.85);
    if (localOd > 1e-5) {
        float localAniso = clamp(localAnisoWeighted / localOd, -0.95, 0.95);
        baseAniso = mix(baseAniso, localAniso, clamp(localOd / max(od, 1e-5), 0.0, 1.0));
    }
    float phase = bf_atmo_two_lobe_phase(dot(dir, keyL), baseAniso);
    // Midnight fog follows the dark night sky instead of the gameplay moon
    // ambient that keeps terrain readable, so distant fog does not glow.
    float fogNightF = bf_atmo_night_factor(atmo);
    float fogNightScale = mix(1.0, BF_ATMO_NIGHT_FOG_SCALE, fogNightF);
    vec3 fogColour = vec3(ctx.data.fogColorR, ctx.data.fogColorG, ctx.data.fogColorB);
    if (weatherWeight > 1e-4) {
        fogColour = mix(fogColour, weatherColour, weatherWeight);
    }
    fogColour *= fogNightScale;
    vec3 aerosolScatter = bf_atmo_aerosol_scatter_tint(atmo);
    // Airborne dust warms the whole haze veil, not just the direct sun glow.
    fogColour *= mix(vec3(1.0), aerosolScatter, clamp(0.80 * atmo.dust, 0.0, 0.80));
    if ((ctx.data.skyFlags & 2u) != 0u) {
        // Under the procedural atmosphere the in-scatter follows the sky and sun
        // instead of reading as a fixed authored RGB.
        vec3 skyLit = bf_atmo_fog_inscatter_colour(ctx, atmo, keyRadiance);
        fogColour = mix(fogColour, skyLit, mix(0.65, 1.0, fogNightF));
        if (weatherWeight > 1e-4) {
            // Keep the medium's own scattering chroma under the procedural sky
            // instead of inheriting the blue-grey ambient hue.
            vec3 weatherLit = bf_weather_medium_lit(weatherColour, skyLit);
            fogColour = mix(fogColour, weatherLit, weatherWeight);
        }
    }
    if (localOd > 1e-5) {
        vec3 localColour = localColourWeighted / localOd;
        fogColour = mix(fogColour, localColour * fogNightScale, clamp(localOd / max(od, 1e-5), 0.0, 1.0));
    }
    // Overcast fog desaturates toward a flat grey veil, but weather media keep
    // their hue so ochre dust does not wash out to overcast white.
    float overcastDesat = clamp(ctx.data.weatherOvercast, 0.0, 1.0) * (1.0 - 0.85 * weatherWeight);
    fogColour = bf_atmo_overcast_fog_colour(fogColour, overcastDesat);
    vec3 samplePos = rayOrigin + dir * min(distance, fogMax);
    float viewDepth = -(cam.view * vec4(samplePos, 1.0)).z;
    float shadow = 1.0;
    if (!moonKey) shadow *= bf_fog_shadow_tap(samplePos, viewDepth, keyL, scb, shadowMap, shadowDynamic);
    if ((ctx.data.skyFlags & 4u) != 0u) {
        shadow *= bf_cloud_shadow_visibility(ctx, samplePos, keyL, atmo);
    }
    vec3 sunTint;
    float sunWeatherScale;
    bf_weather_sun_response(dustFraction, snowFraction, squallFraction, sunTint, sunWeatherScale);
    sunTint = mix(vec3(1.0), sunTint, weatherWeight);
    sunWeatherScale = mix(1.0, sunWeatherScale, weatherWeight);
    vec3 inscatter = fogColour + keyRadiance * ctx.data.fogSunScatter * max(ctx.data.fogSunScatterScale, 0.0) * phase * shadow * fogNightScale * aerosolScatter * sunTint * sunWeatherScale;
    return vec4(inscatter * vanish, transmittance);
}

#endif
