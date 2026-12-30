#ifndef BF_GPU_INCLUDES_COMMON_SKY_IRRADIANCE_GLSL
#define BF_GPU_INCLUDES_COMMON_SKY_IRRADIANCE_GLSL

#include "FrameGlobalContext.glsl"
#include "Atmosphere.glsl"

float bf_sh_basis(int i, vec3 d) {
    if (i == 0) return 0.28209479;
    if (i == 1) return 0.48860251 * d.y;
    if (i == 2) return 0.48860251 * d.z;
    if (i == 3) return 0.48860251 * d.x;
    if (i == 4) return 1.09254843 * d.x * d.y;
    if (i == 5) return 1.09254843 * d.y * d.z;
    if (i == 6) return 0.31539157 * (3.0 * d.z * d.z - 1.0);
    if (i == 7) return 1.09254843 * d.x * d.z;
    return 0.54627421 * (d.x * d.x - d.y * d.y);
}

// Cosine-convolved diffuse irradiance from the baked sky probe, scaled by the
// live sun radiance (which already carries sun intensity and cloud attenuation).
// Uses the raw frame sun radiance, not the atmosphere twilight fallback, so a
// night returns zero and callers fall back to the analytic sky/moon ambient.
// The `_atmo` form reuses the caller's resolved atmosphere instead of copying
// the whole struct out of the frame context for every lookup.
vec3 bf_sky_irradiance_atmo(FrameContextBuffer ctx, vec3 n, Bf_Atmosphere a) {
    if (!BF_BUFFER_PRESENT(ctx.data.skyIrradianceBufferAddr)) return vec3(0.0);
    SkyIrradianceBuffer buf = ctx.data.skyIrradianceBufferAddr;
    vec3 e = vec3(0.0);
    for (int k = 0; k < 9; ++k) {
        e += buf.data[k].rgb * bf_sh_basis(k, n);
    }
    vec3 rawSun = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    if (dot(rawSun, rawSun) < 1e-8) return vec3(0.0);
    // Use the unattenuated solar illuminance so the overcast dome baked into
    // the probe still lights the scene when direct sun is hidden.
    return max(e, vec3(0.0)) * rawSun * bf_atmo_sky_sun_scale(a);
}

// Evaluates the irradiance probe for two directions in one pass, sharing the
// SH coefficient loads and the sun scale between diffuse and specular.
void bf_sky_irradiance_pair_atmo(
    FrameContextBuffer ctx, Bf_Atmosphere a, vec3 d0, vec3 d1,
    out vec3 e0, out vec3 e1
) {
    e0 = vec3(0.0);
    e1 = vec3(0.0);
    if (!BF_BUFFER_PRESENT(ctx.data.skyIrradianceBufferAddr)) return;
    vec3 rawSun = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    if (dot(rawSun, rawSun) < 1e-8) return;
    SkyIrradianceBuffer buf = ctx.data.skyIrradianceBufferAddr;
    vec3 s0 = vec3(0.0);
    vec3 s1 = vec3(0.0);
    for (int k = 0; k < 9; ++k) {
        vec4 c = buf.data[k];
        s0 += c.rgb * bf_sh_basis(k, d0);
        s1 += c.rgb * bf_sh_basis(k, d1);
    }
    float sunScale = bf_atmo_sky_sun_scale(a);
    e0 = max(s0, vec3(0.0)) * rawSun * sunScale;
    e1 = max(s1, vec3(0.0)) * rawSun * sunScale;
}

vec3 bf_sky_irradiance(FrameContextBuffer ctx, vec3 n) {
    return bf_sky_irradiance_atmo(ctx, n, bf_atmosphere_from_ctx(ctx));
}

#endif
