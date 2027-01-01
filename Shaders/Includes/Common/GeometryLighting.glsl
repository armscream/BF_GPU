#ifndef BF_GPU_INCLUDES_COMMON_GEOMETRY_LIGHTING_GLSL
#define BF_GPU_INCLUDES_COMMON_GEOMETRY_LIGHTING_GLSL

// Shared geometry lighting for the traditional material path and generated
// material-graph shaders. The caller evaluates its surface (Gpu_Material or a
// graph) and calls bf_shade_geometry; everything from here to the scene-referred
// output (BRDF, shadows, weather response, SSS, IBL, emissive, lightning and
// the transparent/A2C output convention) is identical for both paths.

#include "../Core.glsl"
#include "Visibility.glsl"
#include "FrameGlobalContext.glsl"
#include "Camera.glsl"
#include "Material.glsl"
#include "Light.glsl"
#include "ShadowCascade.glsl"
#include "SkyIrradiance.glsl"
#include "CloudShadow.glsl"
#include "Weather.glsl"
#include "../Utils/Color.glsl"
#include "../PushConstants/TraditionalMeshletPassPC.glsl"
#include "SunContact.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

// Fixed scene resources, bound as static combined samplers in the per-pass set.
// Sampling through the bindless runtime arrays costs an order of magnitude more
// per fragment on the reference iGPU, and this pass is the biggest consumer
// (up to 18 shadow taps plus two environment lookups per pixel).
layout(set = 2, binding = 1) uniform sampler2DArray bfShadowMap;
layout(set = 2, binding = 5) uniform sampler2DArray bfShadowMapDynamic;
layout(set = 2, binding = 2) uniform samplerCube bfEnvironment;
layout(set = 2, binding = 3) uniform samplerCube bfIrradiance;
layout(set = 2, binding = 4) uniform sampler2D bfBrdfLut;

// NOTE: PI is provided by Core.glsl; do not redeclare it.

// Traditional shading flags; must match TR_SHADING_* in Gpu_Types.odin.
const uint BF_SHADING_SPECULAR_AA = 1u;
const uint BF_SHADING_BINDLESS_BYPASS = 2u;
const uint BF_SHADING_ALPHA_TO_COVERAGE = 4u;

// ---------------------------------------------------------------------------
// BRDF
// ---------------------------------------------------------------------------

float D_GGX(float NoH, float alpha) {
    float a2 = alpha * alpha;
    float d  = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

float V_SmithGGXCorrelated(float NoV, float NoL, float alpha) {
    float a2 = alpha * alpha;
    float lambdaV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float lambdaL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

vec3 F_Schlick(vec3 f0, float VoH) {
    float x = 1.0 - VoH;
    float x2 = x * x;
    return f0 + (vec3(1.0) - f0) * (x2 * x2 * x);
}

// Luminance above which the accumulated direct term is treated as saturated:
// once it dwarfs the displayable range, further lights cannot move the
// tonemapped result, so the per-pixel light loop can stop early. This bounds
// the cost of dense clusters (Bistro's street lights) without visible error.
#define DIRECT_SATURATION_LUMINANCE 24.0

float direct_luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// One direct-light contribution shared by the directional, point and spot
// loops. `radiance` already carries colour, intensity and attenuation.
vec3 eval_direct_light(
    vec3 N, vec3 V, float NoV, vec3 L, vec3 radiance,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR, float shadow
) {
    float NoL = max(dot(N, L), 0.0);
    if (NoL <= 0.0 || dot(radiance, radiance) <= 0.0) return vec3(0.0);

    vec3 H = normalize(V + L);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);

    vec3 F = F_Schlick(F0, VoH);
    vec3 spec = D_GGX(NoH, alphaR) * V_SmithGGXCorrelated(NoV, NoL, alphaR) * F;
    // `diffuse_color` already carries the (1 - metallic) factor at the caller,
    // matching ambient diffuse; multiplying again would darken partial metals.
    vec3 kd = vec3(1.0) - F;
    return (kd * diffuse_color / PI + spec) * radiance * NoL * shadow;
}

vec3 eval_point_light(
    GpuPointLight light, vec3 worldPos, vec3 n, vec3 V, float NoV,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR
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
    return eval_direct_light(
        n, V, NoV, toLight / dist, radiance,
        diffuse_color, F0, metallic, alphaR, 1.0);
}

vec3 eval_spot_light(
    GpuSpotLight light, vec3 worldPos, vec3 n, vec3 V, float NoV,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR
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
    return eval_direct_light(
        n, V, NoV, L, radiance,
        diffuse_color, F0, metallic, alphaR, 1.0);
}

// Thin-surface transmission (subsurface scattering) for foliage/leaves. A
// light on the far side of the surface bleeds through, biased toward the
// view direction with a wrap term so back-lit cards glow instead of going
// black. `shadow` is the receiver's visibility for this light.
vec3 eval_subsurface(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 sssColor, float shadow) {
    vec3 through = L + N * 0.35;
    float tl = length(through);
    if (tl < 1e-5 || shadow <= 0.0) return vec3(0.0);
    float back = clamp(-dot(N, L), 0.0, 1.0);
    float forward = pow(clamp(dot(V, -through / tl), 0.0, 1.0), 3.0);
    return sssColor * radiance * ((0.35 * back + 0.65 * forward) / PI * shadow);
}

// Split-sum environment BRDF lookup, generated once into the DFG LUT.
vec2 env_brdf_lut(float NoV, float roughness) {
    return texture(bfBrdfLut, vec2(clamp(NoV, 0.001, 1.0), clamp(roughness, 0.0, 1.0))).rg;
}

// PCSS helpers (bf_sample_directional_shadow) are shared with the terrain
// shading paths in Common/ShadowCascade.glsl.

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void build_tbn(vec3 n, vec4 tangent, out vec3 t, out vec3 b) {
    t = tangent.xyz;
    if (dot(t, t) < 1e-8) {
        t = abs(n.z) < 0.999 ? cross(vec3(0.0, 0.0, 1.0), n) : cross(vec3(1.0, 0.0, 0.0), n);
    }
    t = normalize(t - n * dot(n, t));
    b = cross(n, t) * (tangent.w < 0.0 ? -1.0 : 1.0);
}

// Geometry_Surface is the resolved material surface a geometry fragment shades.
// It is produced by the traditional Gpu_Material path or by a generated
// material-graph shader; bf_shade_geometry treats both identically.
struct Geometry_Surface {
    vec3 base_colour;
    vec3 normal;
    vec3 emissive;
    vec3 subsurface;
    float metallic;
    float roughness;
    float ao;
    // Source opacity, used for transparent premultiplied alpha and A2C coverage.
    float opacity;
    bool transparent;
    bool alpha_to_coverage;
    bool has_normal_map;
    // Clump interior shadow (1 = fully lit, 0 = deep interior). Scales the
    // diffuse and transmission response so clumps read as volumes.
    float interior_shadow;
    uint lod;
};

vec4 bf_shade_geometry(vec3 worldPos, Geometry_Surface s) {
    FrameContextBuffer ctxRef = pc.frameGlobalContextBufferAddr;

    vec3 n = normalize(s.normal);
    vec3 albedo = s.base_colour;
    float metallic = clamp(s.metallic, 0.0, 1.0);
    float roughness = clamp(s.roughness, 0.045, 1.0);
    float ao = s.ao;
    float alpha = s.opacity;

    // View direction from the active camera, plus the view-space depth the
    // cluster lookup needs. Fetched once so the light loop and the cluster
    // resolve share the same camera.
    vec3 V = vec3(0.0, 0.0, 1.0);
    uint camDense = ctxRef.data.activeCameraDense;
    bool hasCamera = camDense != INVALID_INDEX;
    float viewDepth = 0.0;
    // Cluster depth bounds are decoupled from the camera planes; the host caps
    // clusterFar to the point/spot light reach. Fall back to the camera planes
    // only when the host did not publish them.
    float clusterNear = ctxRef.data.clusterNear;
    float clusterFar  = ctxRef.data.clusterFar;
    if (hasCamera) {
        // Read only the fields the pass uses; materialising the whole 432-byte
        // CameraComponent per fragment (six matrices + frustum planes) for
        // eye/view is pure waste.
        vec4 eye = (ctxRef.data.cameraBufferAddr).data[camDense].eye;
        mat4 view = (ctxRef.data.cameraBufferAddr).data[camDense].view;
        V = normalize(eye.xyz - worldPos);
        viewDepth = -(view * vec4(worldPos, 1.0)).z;
        if (clusterNear <= 0.0 || clusterFar <= clusterNear) {
            vec4 cparams = (ctxRef.data.cameraBufferAddr).data[camDense].params;
            clusterNear = cparams.x;
            clusterFar  = cparams.y;
        }
    }

    // Surface weather response (standing water, wetness, dust and snow) is
    // applied after the material surface and before lighting so both the
    // standard material and graph surfaces react the same way.
    vec3 surfaceAlbedo = albedo;
    float water = bf_weather_surface_response(ctxRef.data, worldPos, n, surfaceAlbedo, roughness, metallic);
    albedo = surfaceAlbedo;
    float NoV = max(dot(n, V), 1e-4);

    // Specular anti-aliasing: widen roughness by the screen-space normal
    // variance so high-frequency normal maps cannot produce sub-pixel
    // specular sparkle. The variance is clamped so flat surfaces keep their
    // authored roughness and mirror-like reflections stay sharp. Only a normal
    // map injects enough high-frequency detail to sparkle; a plain interpolated
    // vertex normal has negligible variance, so skip the derivatives there.
    if ((pc.shadingFlags & BF_SHADING_SPECULAR_AA) != 0u && s.has_normal_map) {
        vec3 dndx = dFdx(n);
        vec3 dndy = dFdy(n);
        float normalVariance = 0.25 * (dot(dndx, dndx) + dot(dndy, dndy));
        float kernelRoughness = min(2.0 * normalVariance, 0.18);
        roughness = min(sqrt(roughness * roughness + kernelRoughness), 1.0);
    }
    float alphaR = roughness * roughness;

#ifdef BF_SHADING_DEBUG_VIEWS
    // Debug visualization (DEBUG builds only; the host pushes 0 in RELEASE, so
    // the release shader is compiled without this block to drop its registers).
    // Geometry views replace the shaded radiance with the raw channel so the
    // composite can pass it through without exposure or tonemapping.
    if (pc.debugView != 0u) {
        vec3 dbg = albedo;
        if (pc.debugView == 1u) {          // Wireframe: the line pipeline
            dbg = vec3(1.0);               // draws white edges.
        } else if (pc.debugView == 2u) {   // Normals (view-independent)
            dbg = n * 0.5 + 0.5;
        } else if (pc.debugView == 3u) {   // Albedo
            dbg = albedo;
        } else if (pc.debugView == 17u) {  // Unlit: albedo, no lighting
            dbg = albedo;
        } else if (pc.debugView == 4u) {   // Metallic
            dbg = vec3(metallic);
        } else if (pc.debugView == 5u) {   // Roughness
            dbg = vec3(roughness);
        } else if (pc.debugView == 12u) {  // LOD tint
            const vec3 lodColors[4] = vec3[4](
                vec3(0.20, 0.60, 1.00), vec3(0.30, 1.00, 0.40),
                vec3(1.00, 0.80, 0.20), vec3(1.00, 0.30, 0.30));
            dbg = lodColors[min(s.lod, 3u)];
        }
        return vec4(dbg, 1.0);
    }
#endif

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float interior = clamp(s.interior_shadow, 0.0, 1.0);
    vec3 diffuse_color = albedo * (1.0 - metallic) * interior;
    vec3 sssColor = s.subsurface * interior;
    bool sssActive = max(sssColor.r, max(sssColor.g, sssColor.b)) > 1e-4;

    bool proceduralSky = (ctxRef.data.skyFlags & 2u) != 0u;
    // Resolve the atmosphere at most once per fragment; the shadow, cloud and
    // sky-probe terms previously each copied the full struct from the frame
    // context.
    Bf_Atmosphere atmo;
    bool haveAtmo = false;

    // Key light. Procedural time-of-day drives sun/moon from the atmosphere and
    // ignores authored directional lights; otherwise authored directional lights
    // drive the direct term and the environment sun is the fallback.
    vec3 envSun = vec3(ctxRef.data.sunDirX, ctxRef.data.sunDirY, ctxRef.data.sunDirZ);
    bool hasDirectionalLights =
        !proceduralSky && ctxRef.data.directionLightCount > 0u &&
        BF_BUFFER_PRESENT(ctxRef.data.directionLightDataBufferAddr);

    vec3 keyL = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
    vec3 keyRadiance = vec3(ctxRef.data.sunRadianceX, ctxRef.data.sunRadianceY, ctxRef.data.sunRadianceZ);
    // The white fallback is only for an HDRI environment without a baked sun;
    // the procedural sky resolves its own sun and must stay dark at night.
    if (!proceduralSky && dot(keyRadiance, keyRadiance) < 1e-4) keyRadiance = vec3(1.15, 1.12, 1.06);
    if (hasDirectionalLights) {
        GpuDirectionalLight first = GET_DIRECTIONAL_LIGHT(ctxRef.data.directionLightDataBufferAddr, 0u);
        keyL = normalize(first.directionIntensity.xyz);
        keyRadiance = first.colour.rgb * first.directionIntensity.w;
    }
    float keyNoL = max(dot(n, keyL), 0.0);

    vec3 direct = vec3(0.0);
    if (hasDirectionalLights) {
        for (uint i = 0u; i < ctxRef.data.directionLightCount; ++i) {
            GpuDirectionalLight light = GET_DIRECTIONAL_LIGHT(ctxRef.data.directionLightDataBufferAddr, i);
            vec3 L = normalize(light.directionIntensity.xyz);
            float NoL = max(dot(n, L), 0.0);
            float shadow = (light.flags.y != 0u)
                ? bf_sample_directional_shadow(bfShadowMap, bfShadowMapDynamic, ctxRef.data.shadowCascadeBufferAddr, worldPos, n, NoL, viewDepth, int(ctxRef.data.shadowPcfTaps), ctxRef.data.shadowEnabled != 0u, ctxRef.data.hasDynamicShadowCasters != 0u)
                : 1.0;
            if ((ctxRef.data.skyFlags & 4u) != 0u) {
                if (!haveAtmo) {
                    atmo = bf_atmosphere_from_ctx(ctxRef);
                    haveAtmo = true;
                }
                shadow *= bf_cloud_shadow_visibility(ctxRef, worldPos, L, atmo);
            }
            // The contact-shadow map is marched for the key (first) light only.
            if (i == 0u) {
                shadow *= bf_sun_contact_shadow(pc.shadingFlags, pc.materialRenderType);
            }
            vec3 lightRadiance = light.colour.rgb * light.directionIntensity.w;
            direct += eval_direct_light(
                n, V, NoV, L, lightRadiance,
                diffuse_color, F0, metallic, alphaR, shadow);
            if (sssActive) {
                float sssShadow = shadow;
                if (NoL <= 0.0) {
                    sssShadow = bf_sample_directional_shadow_simple(
                        bfShadowMap, bfShadowMapDynamic, ctxRef.data.shadowCascadeBufferAddr,
                        worldPos, n, NoL, viewDepth,
                        ctxRef.data.shadowEnabled != 0u, ctxRef.data.hasDynamicShadowCasters != 0u);
                    if ((ctxRef.data.skyFlags & 4u) != 0u) {
                        sssShadow *= bf_cloud_shadow_visibility(ctxRef, worldPos, L, atmo);
                    }
                }
                direct += eval_subsurface(n, V, L, lightRadiance, sssColor, sssShadow);
            }
            if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
        }
    } else {
        if (!haveAtmo) {
            atmo = bf_atmosphere_from_ctx(ctxRef);
            haveAtmo = true;
        }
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
            moonNoL = max(dot(n, moonL), 0.0);
        }
        // The sun and moon shadow paths are mutually exclusive: sample the
        // fitted key light once so the shader carries one PCSS call site here.
        bool shadowSun = !moonKey;
        bool shadowMoon = doMoon && moonKey;
        float keyShadow = 1.0;
        if (shadowSun || shadowMoon) {
            vec3 shadowL = shadowMoon ? moonL : keyL;
            float shadowNoL = shadowMoon ? moonNoL : keyNoL;
            keyShadow = bf_sample_directional_shadow(
                bfShadowMap, bfShadowMapDynamic, ctxRef.data.shadowCascadeBufferAddr,
                worldPos, n, shadowNoL, viewDepth,
                int(ctxRef.data.shadowPcfTaps), ctxRef.data.shadowEnabled != 0u,
                ctxRef.data.hasDynamicShadowCasters != 0u);
            if (shadowSun && (ctxRef.data.skyFlags & 4u) != 0u) {
                keyShadow *= bf_cloud_shadow_visibility(ctxRef, worldPos, keyL, atmo);
            }
            keyShadow *= bf_sun_contact_shadow(pc.shadingFlags, pc.materialRenderType);
        }
        if (shadowSun) {
            vec3 sunRadiance = keyRadiance * (proceduralSky ? BF_ATMO_SUN_SCALE : 1.0);
            direct += eval_direct_light(
                n, V, NoV, keyL, sunRadiance,
                diffuse_color, F0, metallic, alphaR, keyShadow);
            if (sssActive) {
                float sunShadow = keyNoL > 0.0 ? keyShadow : bf_sample_directional_shadow_simple(
                    bfShadowMap, bfShadowMapDynamic, ctxRef.data.shadowCascadeBufferAddr,
                    worldPos, n, keyNoL, viewDepth,
                    ctxRef.data.shadowEnabled != 0u, ctxRef.data.hasDynamicShadowCasters != 0u) * keyShadow;
                direct += eval_subsurface(n, V, keyL, sunRadiance, sssColor, sunShadow);
            }
        }
        // Procedural night key: the moon lights the ground and props like a
        // cool directional sun, attenuated by the cloud deck. The shadow map is
        // fitted to the moon once moonKey is set, so it can shadow this term too.
        if (doMoon) {
            float moonShadow = shadowMoon ? keyShadow : 1.0;
            if ((ctxRef.data.skyFlags & 4u) != 0u) {
                moonRad *= bf_cloud_shadow_visibility(ctxRef, worldPos, moonL, atmo);
            }
            direct += eval_direct_light(
                n, V, NoV, moonL, moonRad,
                diffuse_color, F0, metallic, alphaR, moonShadow);
            if (sssActive) {
                float sssMoonShadow = moonNoL > 0.0 ? moonShadow : bf_sample_directional_shadow_simple(
                    bfShadowMap, bfShadowMapDynamic, ctxRef.data.shadowCascadeBufferAddr,
                    worldPos, n, moonNoL, viewDepth,
                    ctxRef.data.shadowEnabled != 0u, ctxRef.data.hasDynamicShadowCasters != 0u) * keyShadow;
                direct += eval_subsurface(n, V, moonL, moonRad, sssColor, sssMoonShadow);
            }
        }
    }

    // Clustered Forward+ point / spot lights. The cluster culling pass wrote
    // one range per (16x16 tile, exponential depth slice); the lookup matches
    // the tile grid origin and slice partition the compute pass used.
    if (ctxRef.data.forwardPlusFullPool == 0u &&
        (ctxRef.data.enableForwardPlusPointLights != 0u || ctxRef.data.enableForwardPlusSpotLights != 0u) &&
        hasCamera && BF_BUFFER_PRESENT(ctxRef.data.forwardPlusClusterRangeBufferAddr)) {
        uint clusterIndex = ForwardPlusClusterIndex(
            ctxRef.data.tileSize, ctxRef.data.tileCountX, ctxRef.data.tileCountY, ctxRef.data.clusterSliceCount,
            gl_FragCoord.xy, viewDepth, clusterNear, clusterFar);
        ForwardPlusClusterRange cluster =
            GET_CLUSTER_RANGE(ctxRef.data.forwardPlusClusterRangeBufferAddr, clusterIndex);

        if (ctxRef.data.enableForwardPlusPointLights != 0u) {
            for (uint i = 0u; i < cluster.pointCount; ++i) {
                uint lightIndex = GET_CLUSTER_POINT_INDEX(
                    ctxRef.data.forwardPlusClusterPointIndexListBufferAddr, cluster.pointOffset + i);
                GpuPointLight light = GET_POINT_LIGHT(ctxRef.data.pointLightDataBufferAddr, lightIndex);
                direct += eval_point_light(
                    light, worldPos, n, V, NoV, diffuse_color, F0, metallic, alphaR);
                if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
            }
        }

        if (ctxRef.data.enableForwardPlusSpotLights != 0u) {
            for (uint i = 0u; i < cluster.spotCount; ++i) {
                uint lightIndex = GET_CLUSTER_SPOT_INDEX(
                    ctxRef.data.forwardPlusClusterSpotIndexListBufferAddr, cluster.spotOffset + i);
                GpuSpotLight light = GET_SPOT_LIGHT(ctxRef.data.spotLightDataBufferAddr, lightIndex);
                direct += eval_spot_light(
                    light, worldPos, n, V, NoV, diffuse_color, F0, metallic, alphaR);
                if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
            }
        }
    } else if (ctxRef.data.forwardPlusFullPool != 0u) {
        // Full-pool fallback: tiny light counts skip the cluster pass, and
        // alternate-camera extension passes cannot reuse the main camera's
        // clusters; scan the pools instead.
        if (BF_BUFFER_PRESENT(ctxRef.data.pointLightDataBufferAddr)) {
            for (uint i = 0u; i < ctxRef.data.pointLightCount; ++i) {
                GpuPointLight light = GET_POINT_LIGHT(ctxRef.data.pointLightDataBufferAddr, i);
                direct += eval_point_light(
                    light, worldPos, n, V, NoV, diffuse_color, F0, metallic, alphaR);
                if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
            }
        }
        if (BF_BUFFER_PRESENT(ctxRef.data.spotLightDataBufferAddr)) {
            for (uint i = 0u; i < ctxRef.data.spotLightCount; ++i) {
                GpuSpotLight light = GET_SPOT_LIGHT(ctxRef.data.spotLightDataBufferAddr, i);
                direct += eval_spot_light(
                    light, worldPos, n, V, NoV, diffuse_color, F0, metallic, alphaR);
                if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
            }
        }
    }

    // Ambient diffuse: dedicated cosine-convolved irradiance cube, so the
    // directional sky (bright zenith, darker ground) survives instead of
    // collapsing to the prefiltered chain's single top-mip average.
    // NOTE: a previous "enclosure AO" term sampled the shadow map 12 texels
    // along the normal and multiplied into sky_visibility. On curved geometry
    // that offset lands behind other parts, drove sky_visibility to ~0.1 and
    // crushed all IBL (the helmet looked black). It is removed; the directional
    // PCF shadow still occludes the direct sun at full quality.
    uint envIdx = ctxRef.data.activeEnvironmentIndex;
    float envMaxLod = 8.0; // ENV_CUBE_MIP_COUNT - 1 (256² cube, 9 levels)
    float ambient_scale = max(ctxRef.data.ambientStrength, 0.0);
    // Procedural sky mode supplies its own resolved sky ambient so a night HDRI
    // cube does not leave daytime geometry black.
    vec3 skyAmbient = vec3(ctxRef.data.skyAmbientR, ctxRef.data.skyAmbientG, ctxRef.data.skyAmbientB);
    vec3 skyIrr = vec3(0.0);
    vec3 skyProbe = vec3(0.0);
    vec3 R = reflect(-V, n);
    if (proceduralSky) {
        if (!haveAtmo) {
            atmo = bf_atmosphere_from_ctx(ctxRef);
            haveAtmo = true;
        }
        bf_sky_irradiance_pair_atmo(ctxRef, atmo, n, R, skyIrr, skyProbe);
    }
    // A pure metal has no diffuse lobe, so skip the irradiance cube sample
    // entirely. `diffuse_color` is albedo * (1 - metallic).
    vec3 ambient = vec3(0.0);
    if (max(diffuse_color.r, max(diffuse_color.g, diffuse_color.b)) > 1e-4) {
        if (proceduralSky) {
            ambient = diffuse_color * (dot(skyIrr, skyIrr) > 1e-8 ? skyIrr : skyAmbient) * ao;
        } else {
            vec3 irradiance = (envIdx == INVALID_INDEX)
                ? bf_env_cube(bfEnvironment, envIdx, n, envMaxLod)
                : texture(bfIrradiance, n).rgb;
            ambient = diffuse_color * irradiance * ao * ambient_scale;
        }
    }

    // Specular IBL: prefiltered environment along the reflection vector,
    // scaled by the split-sum BRDF. Roughness picks the mip level, so a
    // rough metal blurs toward the average while a smooth one mirrors the
    // sky.
    vec3 prefiltered;
    vec2 ab = env_brdf_lut(NoV, roughness);
    // Horizon-aware specular occlusion: a high-roughness reflection is covered
    // by the same surface occlusion that attenuates diffuse IBL.
    float spec_ao = clamp(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    if (proceduralSky) {
        prefiltered = dot(skyProbe, skyProbe) > 1e-8 ? skyProbe : skyAmbient;
        ambient_scale = 1.0;
    } else {
        prefiltered = bf_env_cube(bfEnvironment, envIdx, R, roughness * envMaxLod);
    }
    vec3 specular_env = prefiltered * (F0 * ab.x + ab.y) * spec_ao * ambient_scale;
    if (water > 0.0) {
        // Standing water mirrors the sky with Fresnel instead of reading as
        // dark paint; use a sharp probe reflection for the mirror term.
        vec3 waterSky = proceduralSky
            ? prefiltered
            : bf_env_cube(bfEnvironment, envIdx, R, 0.0) * ambient_scale;
        float fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);
        specular_env = mix(specular_env, waterSky * fresnel, clamp(water, 0.0, 1.0));
    }

    vec3 emissive = s.emissive;

    // Lightning flash: a brief blue-white light from the strike's cloud anchor
    // plus a soft fill so shaded faces brighten instead of overlaying grey.
    vec3 lightning = vec3(0.0);
    if (ctxRef.data.weatherLightning > 0.001) {
        vec3 flashRad = bf_weather_lightning_surface_light(ctxRef.data);
        vec3 flashEye;
        if (bf_weather_camera_eye(ctxRef.data, flashEye)) {
            vec3 flashL = bf_weather_lightning_light_dir(ctxRef.data, flashEye, worldPos);
            lightning = eval_direct_light(
                n, V, NoV, flashL, flashRad, diffuse_color, F0, metallic, alphaR, 1.0);
        }
        lightning += diffuse_color * flashRad * 0.18;
    }

    // Scene-referred output: exposure and ACES live in the composite pass so
    // the bloom chain operates on linear radiance.
    vec3 color = direct + ambient + specular_env + emissive + lightning;

    // Premultiplied alpha: the reflection term is already an opaque
    // contribution, while the lit albedo is attenuated by the source alpha.
    if (s.transparent) {
        vec3 premul = (direct + ambient + emissive + lightning) * alpha + specular_env;
        return vec4(premul, alpha);
    }
    // Only opted-in materials emit <1 alpha; every other opaque fragment
    // writes 1.0 so the pipeline's alpha-to-coverage is a no-op for it.
    float coverage = s.alpha_to_coverage ? alpha : 1.0;
    return vec4(color, coverage);
}

#endif
