#ifndef BF_GPU_INCLUDES_COMMON_TERRAIN_LIGHTING_GLSL
#define BF_GPU_INCLUDES_COMMON_TERRAIN_LIGHTING_GLSL

// Shared PBR lighting for the terrain surface shaders (the static prototype
// Terrain.frag and the Shader_Graph generated variants). Keeps direct sun,
// cascade shadows, Forward+ clusters and ambient IBL identical between them.

#include "FrameGlobalContext.glsl"
#include "ShadowCascade.glsl"
#include "SkyIrradiance.glsl"
#include "CloudShadow.glsl"
#include "Weather.glsl"
#include "../Utils/Color.glsl"

// Static per-pass scene resources (same set 2 bindings as Traditional.frag).
layout(set = 2, binding = 1) uniform sampler2DArray bfShadowMap;
layout(set = 2, binding = 5) uniform sampler2DArray bfShadowMapDynamic;
layout(set = 2, binding = 2) uniform samplerCube bfEnvironment;
layout(set = 2, binding = 3) uniform samplerCube bfIrradiance;
layout(set = 2, binding = 4) uniform sampler2D bfBrdfLut;

float bf_tl_D_GGX(float NoH, float alpha) {
    float a2 = alpha * alpha;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

float bf_tl_V_SmithGGX(float NoV, float NoL, float alpha) {
    float a2 = alpha * alpha;
    float lambdaV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float lambdaL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

vec3 bf_tl_F_Schlick(vec3 f0, float VoH) {
    float x = 1.0 - VoH;
    float x2 = x * x;
    return f0 + (vec3(1.0) - f0) * (x2 * x2 * x);
}

vec3 bf_tl_eval_direct(
    vec3 N, vec3 V, float NoV, vec3 L, vec3 radiance,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR, float shadow,
    float anisotropy, vec3 tangent, vec3 bitangent
) {
    float NoL = max(dot(N, L), 0.0);
    if (NoL <= 0.0 || dot(radiance, radiance) <= 0.0) return vec3(0.0);
    vec3 H = normalize(V + L);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);
    vec3 F = bf_tl_F_Schlick(F0, VoH);
    float D;
    if (anisotropy > 0.0) {
        // Anisotropic GGX: stretches the distribution along the tangent; zero
        // anisotropy reduces exactly to the isotropic lobe.
        float an = clamp(anisotropy, 0.0, 1.0);
        float aspect = sqrt(1.0 - 0.9 * an);
        float at = max(alphaR / aspect, 1e-4);
        float ab = max(alphaR * aspect, 1e-4);
        float ToH = dot(tangent, H) / at;
        float BoH = dot(bitangent, H) / ab;
        float d = NoH * NoH + ToH * ToH + BoH * BoH;
        D = 1.0 / max(PI * at * ab * d * d, 1e-7);
    } else {
        D = bf_tl_D_GGX(NoH, alphaR);
    }
    vec3 spec = D * bf_tl_V_SmithGGX(NoV, NoL, alphaR) * F;
    // `diffuse_color` already carries (1 - metallic) at the caller, matching
    // ambient diffuse and Traditional.frag.
    vec3 kd = vec3(1.0) - F;
    return (kd * diffuse_color / PI + spec) * radiance * NoL * shadow;
}

float bf_tl_luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 bf_tl_eval_point_light(
    GpuPointLight light, vec3 worldPos, vec3 N, vec3 V, float noV,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR,
    float anisotropy, vec3 tangent, vec3 bitangent
) {
    vec3 toLight = light.positionRadius.xyz - worldPos;
    float dist = length(toLight);
    float range = light.positionRadius.w;
    if (dist >= range || dist <= 1e-4) return vec3(0.0);
    float d = dist / range;
    float d2 = d * d;
    float window = clamp(1.0 - d2 * d2, 0.0, 1.0);
    float atten = (window * window) / max(dist * dist, 1e-4);
    vec3 radiance = light.colourIntensity.rgb * light.colourIntensity.w * atten;
    return bf_tl_eval_direct(
        N, V, noV, toLight / dist, radiance,
        diffuse_color, F0, metallic, alphaR, 1.0, anisotropy, tangent, bitangent);
}

vec3 bf_tl_eval_spot_light(
    GpuSpotLight light, vec3 worldPos, vec3 N, vec3 V, float noV,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR,
    float anisotropy, vec3 tangent, vec3 bitangent
) {
    vec3 toLight = light.positionRadius.xyz - worldPos;
    float dist = length(toLight);
    float range = light.positionRadius.w;
    if (dist >= range || dist <= 1e-4) return vec3(0.0);
    vec3 L = toLight / dist;
    vec3 spotDir = normalize(light.directionCosOuter.xyz);
    float cosTheta = dot(-L, spotDir);
    float cosOuter = light.directionCosOuter.w;
    float cosInner = light.coneParams.x;
    float cone = clamp((cosTheta - cosOuter) / max(cosInner - cosOuter, 1e-4), 0.0, 1.0);
    if (cone <= 0.0) return vec3(0.0);
    float d = dist / range;
    float d2 = d * d;
    float window = clamp(1.0 - d2 * d2, 0.0, 1.0);
    float atten = (window * window) / max(dist * dist, 1e-4);
    vec3 radiance = light.colourIntensity.rgb * light.colourIntensity.w * atten * cone;
    return bf_tl_eval_direct(
        N, V, noV, L, radiance,
        diffuse_color, F0, metallic, alphaR, 1.0, anisotropy, tangent, bitangent);
}

// Full direct lighting: directional key lights (or the resolved sun fallback)
// with cascade PCSS + the Forward+ point/spot cluster lists. Mirrors
// Traditional.frag so terrain matches props/foliage under the same lights.
vec3 bf_terrain_direct(
    FrameContextBuffer ctx, ShadowCascadeBuffer scb,
    vec3 worldPos, vec3 N, vec3 V, float NoV,
    vec3 diffuse_color, vec3 F0, float metallic, float roughness, float alphaR,
    float anisotropy, vec3 tangent, vec3 bitangent,
    int shadowTaps, bool shadowEnabled
) {
    uint camDense = ctx.data.activeCameraDense;
    bool hasCamera = camDense != INVALID_INDEX;
    float viewDepth = 0.0;
    float clusterNear = ctx.data.clusterNear;
    float clusterFar = ctx.data.clusterFar;
    if (hasCamera) {
        vec4 eye = (ctx.data.cameraBufferAddr).data[camDense].eye;
        mat4 view = (ctx.data.cameraBufferAddr).data[camDense].view;
        V = normalize(eye.xyz - worldPos);
        viewDepth = -(view * vec4(worldPos, 1.0)).z;
        if (clusterNear <= 0.0 || clusterFar <= clusterNear) {
            vec4 cparams = (ctx.data.cameraBufferAddr).data[camDense].params;
            clusterNear = cparams.x;
            clusterFar = cparams.y;
        }
    }
    float noV = max(dot(N, V), 1e-4);

    bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
    vec3 envSun = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
    // Procedural time-of-day resolves its own sun/moon; authored directional
    // lights only drive HDRI/hybrid scenes.
    bool hasDirectionalLights =
        !proceduralSky && ctx.data.directionLightCount > 0u &&
        BF_BUFFER_PRESENT(ctx.data.directionLightDataBufferAddr);

    vec3 keyL = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
    vec3 keyRadiance = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    // The white fallback is only for an HDRI environment without a baked sun;
    // the procedural sky resolves its own sun and must stay dark at night.
    if (!proceduralSky && dot(keyRadiance, keyRadiance) < 1e-4) keyRadiance = vec3(1.15, 1.12, 1.06);
    if (hasDirectionalLights) {
        GpuDirectionalLight first = GET_DIRECTIONAL_LIGHT(ctx.data.directionLightDataBufferAddr, 0u);
        keyL = normalize(first.directionIntensity.xyz);
        keyRadiance = first.colour.rgb * first.directionIntensity.w;
    }
    float keyNoL = max(dot(N, keyL), 0.0);

    vec3 direct = vec3(0.0);
    if (hasDirectionalLights) {
        for (uint i = 0u; i < ctx.data.directionLightCount; ++i) {
            GpuDirectionalLight light = GET_DIRECTIONAL_LIGHT(ctx.data.directionLightDataBufferAddr, i);
            vec3 L = normalize(light.directionIntensity.xyz);
            float NoL = max(dot(N, L), 0.0);
            float shadow = (light.flags.y != 0u)
                ? bf_sample_directional_shadow(bfShadowMap, bfShadowMapDynamic, scb, worldPos, N, NoL, viewDepth, shadowTaps, shadowEnabled, ctx.data.hasDynamicShadowCasters != 0u)
                : 1.0;
            if ((ctx.data.skyFlags & 4u) != 0u) {
                shadow *= bf_cloud_shadow_visibility(
                    ctx, worldPos, L, bf_atmosphere_from_ctx(ctx));
            }
            direct += bf_tl_eval_direct(
                N, V, noV, L, light.colour.rgb * light.directionIntensity.w,
                diffuse_color, F0, metallic, alphaR, shadow, anisotropy, tangent, bitangent);
            if (bf_tl_luminance(direct) > 24.0) break;
        }
    } else {
        Bf_Atmosphere atmo = bf_atmosphere_from_ctx(ctx);
        float moonNight = bf_atmo_night_factor(atmo);
        // Swap the key to the moon once the sun is at/below the horizon, matching
        // Composite.frag; the resolved sun radiance is zero there.
        bool moonKey = proceduralSky && atmo.sunDir.y <= 0.02;
        bool doMoon = proceduralSky && moonNight > 0.001;
        vec3 moonL = vec3(0.0, 1.0, 0.0);
        vec3 moonRad = vec3(0.0);
        float moonNoL = 0.0;
        if (doMoon) {
            moonL = bf_atmo_moon_dir(atmo);
            moonRad = bf_atmo_moon_radiance(atmo) * moonNight * bf_atmo_moon_up(atmo);
            moonNoL = max(dot(N, moonL), 0.0);
        }
        bool shadowSun = !moonKey;
        bool shadowMoon = doMoon && moonKey;
        float keyShadow = 1.0;
        if (shadowSun || shadowMoon) {
            vec3 shadowL = shadowMoon ? moonL : keyL;
            float shadowNoL = shadowMoon ? moonNoL : keyNoL;
            keyShadow = bf_sample_directional_shadow(
                bfShadowMap, bfShadowMapDynamic, scb, worldPos, N, shadowNoL, viewDepth,
                shadowTaps, shadowEnabled, ctx.data.hasDynamicShadowCasters != 0u);
            if (shadowSun && (ctx.data.skyFlags & 4u) != 0u) {
                keyShadow *= bf_cloud_shadow_visibility(ctx, worldPos, keyL, atmo);
            }
        }
        if (shadowSun) {
            direct += bf_tl_eval_direct(
                N, V, noV, keyL, keyRadiance * (proceduralSky ? BF_ATMO_SUN_SCALE : 1.0), diffuse_color, F0, metallic, alphaR, keyShadow,
                anisotropy, tangent, bitangent);
        }
        // Procedural night key: moonlit terrain matches the moon-lit clouds. The
        // shadow map is fitted to the moon once moonKey is set.
        if (doMoon) {
            float moonShadow = shadowMoon ? keyShadow : 1.0;
            if ((ctx.data.skyFlags & 4u) != 0u) {
                moonRad *= bf_cloud_shadow_visibility(ctx, worldPos, moonL, atmo);
            }
            direct += bf_tl_eval_direct(
                N, V, noV, moonL, moonRad, diffuse_color, F0, metallic, alphaR, moonShadow,
                anisotropy, tangent, bitangent);
        }
    }

    if (ctx.data.forwardPlusFullPool == 0u &&
        (ctx.data.enableForwardPlusPointLights != 0u || ctx.data.enableForwardPlusSpotLights != 0u) &&
        hasCamera && BF_BUFFER_PRESENT(ctx.data.forwardPlusClusterRangeBufferAddr)) {
        uint clusterIndex = ForwardPlusClusterIndex(
            ctx.data.tileSize, ctx.data.tileCountX, ctx.data.tileCountY, ctx.data.clusterSliceCount,
            gl_FragCoord.xy, viewDepth, clusterNear, clusterFar);
        ForwardPlusClusterRange cluster =
            GET_CLUSTER_RANGE(ctx.data.forwardPlusClusterRangeBufferAddr, clusterIndex);

        if (ctx.data.enableForwardPlusPointLights != 0u) {
            for (uint i = 0u; i < cluster.pointCount; ++i) {
                uint lightIndex = GET_CLUSTER_POINT_INDEX(
                    ctx.data.forwardPlusClusterPointIndexListBufferAddr, cluster.pointOffset + i);
                GpuPointLight light = GET_POINT_LIGHT(ctx.data.pointLightDataBufferAddr, lightIndex);
                direct += bf_tl_eval_point_light(
                    light, worldPos, N, V, noV, diffuse_color, F0, metallic, alphaR,
                    anisotropy, tangent, bitangent);
                if (bf_tl_luminance(direct) > 24.0) break;
            }
        }

        if (ctx.data.enableForwardPlusSpotLights != 0u) {
            for (uint i = 0u; i < cluster.spotCount; ++i) {
                uint lightIndex = GET_CLUSTER_SPOT_INDEX(
                    ctx.data.forwardPlusClusterSpotIndexListBufferAddr, cluster.spotOffset + i);
                GpuSpotLight light = GET_SPOT_LIGHT(ctx.data.spotLightDataBufferAddr, lightIndex);
                direct += bf_tl_eval_spot_light(
                    light, worldPos, N, V, noV, diffuse_color, F0, metallic, alphaR,
                    anisotropy, tangent, bitangent);
                if (bf_tl_luminance(direct) > 24.0) break;
            }
        }
    } else if (ctx.data.forwardPlusFullPool != 0u) {
        // Full-pool fallback: tiny light counts skip the cluster pass, and
        // alternate-camera extension passes cannot reuse the main camera's
        // clusters; scan the pools instead.
        if (BF_BUFFER_PRESENT(ctx.data.pointLightDataBufferAddr)) {
            for (uint i = 0u; i < ctx.data.pointLightCount; ++i) {
                GpuPointLight light = GET_POINT_LIGHT(ctx.data.pointLightDataBufferAddr, i);
                direct += bf_tl_eval_point_light(
                    light, worldPos, N, V, noV, diffuse_color, F0, metallic, alphaR,
                    anisotropy, tangent, bitangent);
                if (bf_tl_luminance(direct) > 24.0) break;
            }
        }
        if (BF_BUFFER_PRESENT(ctx.data.spotLightDataBufferAddr)) {
            for (uint i = 0u; i < ctx.data.spotLightCount; ++i) {
                GpuSpotLight light = GET_SPOT_LIGHT(ctx.data.spotLightDataBufferAddr, i);
                direct += bf_tl_eval_spot_light(
                    light, worldPos, N, V, noV, diffuse_color, F0, metallic, alphaR,
                    anisotropy, tangent, bitangent);
                if (bf_tl_luminance(direct) > 24.0) break;
            }
        }
    }
    // Lightning flash key + fill from the strike's cloud anchor.
    if (ctx.data.weatherLightning > 0.001) {
        vec3 flashRad = bf_weather_lightning_surface_light(ctx.data);
        vec3 flashEye;
        vec3 flashL = vec3(0.0, 1.0, 0.0);
        if (bf_weather_camera_eye(ctx.data, flashEye)) {
            flashL = bf_weather_lightning_light_dir(ctx.data, flashEye, worldPos);
        }
        direct += bf_tl_eval_direct(
            N, V, noV, flashL, flashRad, diffuse_color, F0, metallic, alphaR, 1.0,
            anisotropy, tangent, bitangent);
        direct += diffuse_color * flashRad * 0.18;
    }
    return direct;
}

// Ambient diffuse + specular in one pass: procedural mode evaluates the baked
// sky irradiance SH for N and R together (one coefficient load, one atmosphere
// resolve), or HDRI/Hybrid mode samples the environment cubes.
void bf_terrain_ambient(
    FrameContextBuffer ctx, vec3 N, vec3 V, float NoV,
    vec3 diffuse_color, vec3 F0, float roughness, float ao, float water,
    out vec3 out_diffuse, out vec3 out_specular
) {
    bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
    uint envIdx = ctx.data.activeEnvironmentIndex;
    float ambient_scale = max(ctx.data.ambientStrength, 0.0);
    vec3 R = reflect(-V, N);
    vec3 prefiltered;
    if (proceduralSky) {
        vec3 skyAmbient = vec3(ctx.data.skyAmbientR, ctx.data.skyAmbientG, ctx.data.skyAmbientB);
        vec3 irr = skyAmbient;
        prefiltered = skyAmbient;
        if (BF_BUFFER_PRESENT(ctx.data.skyIrradianceBufferAddr)) {
            Bf_Atmosphere atmo = bf_atmosphere_from_ctx(ctx);
            vec3 skyIrr, skyProbe;
            bf_sky_irradiance_pair_atmo(ctx, atmo, N, R, skyIrr, skyProbe);
            if (dot(skyIrr, skyIrr) > 1e-8) irr = skyIrr;
            if (dot(skyProbe, skyProbe) > 1e-8) prefiltered = skyProbe;
        }
        out_diffuse = diffuse_color * irr * ao;
        ambient_scale = 1.0;
    } else {
        vec3 irradiance = (envIdx == INVALID_INDEX)
            ? bf_env_cube(bfEnvironment, envIdx, N, 8.0)
            : texture(bfIrradiance, N).rgb;
        out_diffuse = diffuse_color * irradiance * ao * ambient_scale;
        prefiltered = bf_env_cube(bfEnvironment, envIdx, R, roughness * 8.0);
    }
    vec2 ab = texture(bfBrdfLut, vec2(clamp(NoV, 0.001, 1.0), clamp(roughness, 0.0, 1.0))).rg;
    float spec_ao = clamp(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    vec3 spec = prefiltered * (F0 * ab.x + ab.y) * spec_ao * ambient_scale;
    if (water > 0.0) {
        // Standing water mirrors the sky with Fresnel; a sharp probe reflection
        // reads far more clearly than the diffuse-like split-sum term.
        vec3 waterSky = proceduralSky
            ? prefiltered
            : bf_env_cube(bfEnvironment, envIdx, R, 0.0) * ambient_scale;
        float fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);
        spec = mix(spec, waterSky * fresnel, clamp(water, 0.0, 1.0));
    }
    out_specular = spec;
}

#endif
