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
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/Weather.glsl"
#include "../../Includes/Common/CloudShadow.glsl"
#include "../../Includes/Common/Light.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Bindings 0..9 of the static post set (bindings 2 and 5 are not sampled here).
layout(set = 0, binding = 0) uniform sampler2D compositeSource;
layout(set = 0, binding = 1) uniform sampler2D compositeBloom;
layout(set = 0, binding = 3) uniform sampler2D compositeDepth;
layout(set = 0, binding = 4) uniform sampler2D compositeAO;
layout(set = 0, binding = 6) uniform sampler2D compositeAORaw;
layout(set = 0, binding = 7) uniform sampler2D compositeHiz;
layout(set = 0, binding = 8) uniform sampler2DArray compositeShadow;
layout(set = 0, binding = 14) uniform sampler2DArray compositeShadowDynamic;
layout(set = 0, binding = 9) uniform sampler2D compositeOverdraw;
layout(set = 0, binding = 13) uniform sampler3D compositeAerial;
layout(set = 0, binding = 15) uniform sampler2D compositeGodrays;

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

vec4 bf_froxel_fetch(FroxelGridBuffer grid, int x, int y, int z, uint w, uint h) {
    x = clamp(x, 0, int(w) - 1);
    y = clamp(y, 0, int(h) - 1);
    return grid.cells[(uint(z) * h + uint(y)) * w + uint(x)];
}

vec4 bf_froxel_sample(FrameContextBuffer ctx, vec2 uv, float viewDepth, float nearZ, float farZ) {
    if (ctx.data.froxelWidth == 0u || ctx.data.froxelHeight == 0u ||
        ctx.data.froxelSlices == 0u || !BF_BUFFER_PRESENT(ctx.data.froxelGridBufferAddr)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    uint w = ctx.data.froxelWidth;
    uint h = ctx.data.froxelHeight;
    uint s = ctx.data.froxelSlices;
    float d = clamp(viewDepth, nearZ * 1.001, farZ * 0.999);
    float sliceF = log(d / max(nearZ, 1e-4)) / log(max(farZ, nearZ + 1.0) / max(nearZ, 1e-4)) * float(s) - 0.5;
    sliceF = clamp(sliceF, 0.0, float(s) - 1.001);
    int s0 = int(floor(sliceF));
    int s1 = min(s0 + 1, int(s) - 1);
    float fz = fract(sliceF);
    vec2 cellF = uv * vec2(float(w), float(h)) - 0.5;
    ivec2 c0 = ivec2(floor(cellF));
    ivec2 c1 = c0 + 1;
    vec2 fxy = fract(cellF);
    FroxelGridBuffer grid = ctx.data.froxelGridBufferAddr;
    vec4 v000 = bf_froxel_fetch(grid, c0.x, c0.y, s0, w, h);
    vec4 v100 = bf_froxel_fetch(grid, c1.x, c0.y, s0, w, h);
    vec4 v010 = bf_froxel_fetch(grid, c0.x, c1.y, s0, w, h);
    vec4 v110 = bf_froxel_fetch(grid, c1.x, c1.y, s0, w, h);
    vec4 v001 = bf_froxel_fetch(grid, c0.x, c0.y, s1, w, h);
    vec4 v101 = bf_froxel_fetch(grid, c1.x, c0.y, s1, w, h);
    vec4 v011 = bf_froxel_fetch(grid, c0.x, c1.y, s1, w, h);
    vec4 v111 = bf_froxel_fetch(grid, c1.x, c1.y, s1, w, h);
    vec4 v00 = mix(v000, v100, fxy.x);
    vec4 v10 = mix(v010, v110, fxy.x);
    vec4 v01 = mix(v001, v101, fxy.x);
    vec4 v11 = mix(v011, v111, fxy.x);
    vec4 v0 = mix(v00, v10, fxy.y);
    vec4 v1 = mix(v01, v11, fxy.y);
    return mix(v0, v1, fz);
}

// Single-cascade rotated 4-tap shadowing for the analytic fog path so low-tier
// and blended height fog still show coarse light shafts.
float bf_fog_shadow_tap(vec3 worldPos, float viewDepth, vec3 lightDir) {
    if (lightDir.y <= 0.01 || !BF_BUFFER_PRESENT(pc.shadowCascadeBufferAddr)) return 1.0;
    ShadowCascadeBuffer scb = pc.shadowCascadeBufferAddr;
    float noise = bf_pcss_noise(gl_FragCoord.xy);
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
    float visible = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 offset = bf_pcss_disk(i, 4, rc, rs) * radiusUV;
        vec2 suv = clamp(uv + offset, 0.0, 1.0);
        float d = textureLod(compositeShadow, vec3(suv, float(cascade)), 0.0).r;
        float dd = textureLod(compositeShadowDynamic, vec3(suv, float(cascade)), 0.0).r;
        visible += (receiver <= d && receiver <= dd) ? 1.0 : 0.0;
    }
    return visible * 0.25;
}

// Analytic fallback for local fog volume entities when the froxel grid is off
// (low tier): ray/AABB clipped optical depth with a midpoint density sample.
void bf_local_fog_volumes(
    FrameContextBuffer ctx, vec3 eye, vec3 dir, float maxDist,
    out float od, out vec3 colourWeighted
) {
    od = 0.0;
    colourWeighted = vec3(0.0);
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
        float span = t1 - t0;
        od += localDensity * span;
        colourWeighted += v.colorFalloff.rgb * localDensity * span;
    }
}

// Scene-referred fog: attenuate the shaded colour and add the ambient + sun
// in-scattering. Depth >= 1 is sky; the path is clamped to the configured
// max distance so the sky gains aerial perspective without a finite hit.
vec3 bf_height_fog(vec3 scene, vec2 uv, float depth, FrameContextBuffer ctx, float blend) {
    float density = ctx.data.fogDensity * max(ctx.data.fogDensityScale, 0.0) * clamp(blend, 0.0, 1.0);
    float haze = clamp(ctx.data.skyHaze, 0.0, 4.0);
    float aerosolDensity = BF_ATMO_AEROSOL_SHAFT_DENSITY * haze * clamp(blend, 0.0, 1.0);
    bool froxelActive = ctx.data.froxelWidth > 0u && ctx.data.froxelHeight > 0u && ctx.data.froxelSlices > 0u;
    bool localFallback = !froxelActive && ctx.data.fogVolumeCount > 0u;
    // The froxel grid already integrates the drift/squall medium; only the
    // analytic fallback adds it here.
    float weatherBlend = froxelActive ? 0.0 : 1.0;
    float driftIntensity = clamp(ctx.data.weatherDriftIntensity, 0.0, 1.0) * weatherBlend;
    float squallIntensity = clamp(ctx.data.weatherSquall, 0.0, 1.0) * weatherBlend;
    if (density <= 0.0 && aerosolDensity <= 0.0 && !localFallback &&
        driftIntensity <= 0.001 && squallIntensity <= 0.001) return scene;
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) return scene;
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    	vec3 worldPos = ReconstructWorldPosition(uv, depth, cam.viewProjVulkanInv);
    	vec3 toPoint = worldPos - cam.eye.xyz;
    	float distance = length(toPoint);
    	vec3 dir = distance > 1e-5 ? toPoint / distance : vec3(0.0, 0.0, -1.0);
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
	vec2 weatherWind = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
	float weatherTime = ctx.data.weatherTime;
	float driftDensity = 0.0;
	float squallDensity = 0.0;
	float driftOd = 0.0;
	float squallOd = 0.0;
	float rayStart = max(ctx.data.fogStart, 0.0);
	float rayEnd = fogMax > 0.0 ? min(distance, fogMax) : distance;
	if ((driftIntensity > 0.001 || squallIntensity > 0.001) && rayEnd > rayStart) {
		const int WEATHER_SAMPLES = 3;
		float span = (rayEnd - rayStart) / float(WEATHER_SAMPLES);
		float driftSum = 0.0;
		float squallSum = 0.0;
		for (int i = 0; i < WEATHER_SAMPLES; ++i) {
			float s0 = rayStart + span * float(i);
			float s1 = (i == WEATHER_SAMPLES - 1) ? rayEnd : s0 + span;
			vec3 samplePos = cam.eye.xyz + dir * (0.5 * (s0 + s1));
			if (driftIntensity > 0.001) {
				float noise = bf_weather_drift_noise(
					samplePos.xz, weatherWind, weatherTime, max(ctx.data.weatherDriftHeight, 0.1));
				bool sand = (weatherFlags & WEATHER_FLAG_SANDSTORM) != 0u;
				float densityScale = sand ? BF_WEATHER_DRIFT_DUST_DENSITY : BF_WEATHER_DRIFT_SNOW_DENSITY;
				float d = densityScale * driftIntensity * noise * 0.85;
				driftSum += d;
				driftOd += bf_fog_optical_depth(
					cam.eye.y, dir.y, s1, d, ctx.data.weatherDriftFalloff,
					ctx.data.weatherDriftBase, s0, s1);
			}
			if (squallIntensity > 0.001) {
				float front = bf_weather_front(samplePos.xz, weatherWind, weatherTime);
				float wall = bf_weather_squall_wall(front, squallIntensity);
				float q = BF_WEATHER_SQUALL_DENSITY * wall * 0.85;
				squallSum += q;
				squallOd += bf_fog_optical_depth(
					cam.eye.y, dir.y, s1, q,
					max(ctx.data.weatherDriftFalloff * 0.20, 0.006),
					ctx.data.weatherDriftBase, s0, s1);
			}
		}
		driftDensity = driftSum / float(WEATHER_SAMPLES);
		squallDensity = squallSum / float(WEATHER_SAMPLES);
	}
	float weatherDensity = driftDensity + squallDensity;

	float od = bf_fog_optical_depth(
		cam.eye.y, dir.y, distance,
		density, ctx.data.fogFalloff, ctx.data.fogBaseHeight,
		ctx.data.fogStart, fogMax);
	if (aerosolDensity > 0.0) {
		od += bf_fog_optical_depth(
			cam.eye.y, dir.y, distance,
			aerosolDensity, BF_ATMO_AEROSOL_SHAFT_FALLOFF, ctx.data.fogBaseHeight,
			ctx.data.fogStart, fogMax);
	}
	od += driftOd + squallOd;
	float localOd = 0.0;
	vec3 localColourWeighted = vec3(0.0);
	if (localFallback) {
		float localMax = fogMax > 0.0 ? min(distance, fogMax) : distance;
		bf_local_fog_volumes(ctx, cam.eye.xyz, dir, localMax, localOd, localColourWeighted);
		od += localOd;
	}
	float transmittance = exp(-max(od, 0.0));
    	float vanish = 1.0 - transmittance;
    	if (vanish <= 1e-5) return scene;

     	// Key light mirrors Traditional.frag so the scattering glow matches the
     	// direct term.
     	vec3 envSun = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
     	vec3 keyL = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
     	vec3 keyRadiance = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
     	bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
     	Bf_Atmosphere atmo = bf_atmosphere_from_ctx(ctx);
     	bool moonKey = proceduralSky && atmo.sunDir.y <= 0.02;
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

	float snowFraction = 0.0;
	if ((weatherFlags & WEATHER_FLAG_SNOW_DRIFT) != 0u && weatherDensity > 1e-5) {
		snowFraction = clamp(driftDensity / weatherDensity, 0.0, 1.0);
	}
	float phase = bf_atmo_two_lobe_phase(
		dot(dir, keyL), mix(ctx.data.fogAnisotropy, 0.05, snowFraction * 0.85));
	// Midnight fog follows the dark night sky instead of the gameplay moon
	// ambient that keeps terrain readable, so distant fog does not glow.
	float fogNightF = bf_atmo_night_factor(atmo);
	float fogNightScale = mix(1.0, BF_ATMO_NIGHT_FOG_SCALE, fogNightF);
     	vec3 fogColour = vec3(ctx.data.fogColorR, ctx.data.fogColorG, ctx.data.fogColorB);
	if (weatherDensity > 1e-5) {
		vec3 weatherColour = BF_WEATHER_SQUALL_COLOUR;
		if (driftDensity > 0.0) {
			vec3 driftColour = (weatherFlags & WEATHER_FLAG_SANDSTORM) != 0u
				? BF_WEATHER_DRIFT_DUST_COLOUR : BF_WEATHER_DRIFT_SNOW_COLOUR;
			weatherColour = mix(
				BF_WEATHER_SQUALL_COLOUR, driftColour,
				clamp(driftDensity / weatherDensity, 0.0, 1.0));
		}
		float weatherWeight = clamp(
			weatherDensity / max(density + aerosolDensity + weatherDensity, 1e-5), 0.0, 1.0);
		fogColour = mix(fogColour, weatherColour, weatherWeight);
	}
	fogColour *= fogNightScale;
     	if ((ctx.data.skyFlags & 2u) != 0u) {
		// Under the procedural atmosphere the in-scatter follows the sky and sun
		// instead of reading as a fixed authored RGB.
		vec3 skyAmbient = vec3(ctx.data.skyAmbientR, ctx.data.skyAmbientG, ctx.data.skyAmbientB);
	     	fogColour = mix(
	     		fogColour,
	     		(skyAmbient * 0.55 + keyRadiance * 0.06) * fogNightScale,
	     		mix(0.65, 1.0, fogNightF));
	     	}
      	if (localOd > 1e-5) {
      		vec3 localColour = localColourWeighted / localOd;
      		fogColour = mix(fogColour, localColour * fogNightScale, clamp(localOd / max(od, 1e-5), 0.0, 1.0));
      	}
     	// Overcast fog desaturates toward a flat grey veil.
     	fogColour = bf_atmo_overcast_fog_colour(fogColour, clamp(ctx.data.weatherOvercast, 0.0, 1.0));
     	vec3 aerosolScatter = bf_atmo_aerosol_scatter_tint(atmo);
     	vec3 samplePos = cam.eye.xyz + dir * min(distance, fogMax);
    	float viewDepth = -(cam.view * vec4(samplePos, 1.0)).z;
    	float shadow = 1.0;
    	if (!moonKey) shadow *= bf_fog_shadow_tap(samplePos, viewDepth, keyL);
    	if ((ctx.data.skyFlags & 4u) != 0u) {
    		shadow *= bf_cloud_shadow_visibility(ctx, samplePos, keyL, atmo);
    	}
     	vec3 inscatter = fogColour + keyRadiance * ctx.data.fogSunScatter * max(ctx.data.fogSunScatterScale, 0.0) * phase * shadow * fogNightScale * aerosolScatter;
     	return scene * transmittance + inscatter * vanish;
}

// Heavy-rain screen streaks: a few scrolling anisotropic hash layers along the
// screen-projected fall direction. Display-linear overlay applied after exposure.
float bf_rain_streaks(vec2 uv, vec2 dir, float aspect, float time, float density) {
    vec2 perp = vec2(-dir.y, dir.x);
    vec2 p = vec2(dot(uv, perp) * aspect, dot(uv, dir));
    p.y -= time * 2.6;
    float acc = 0.0;
    for (int i = 0; i < 3; ++i) {
        float sc = 16.0 + float(i) * 11.0;
        vec2 q = p * vec2(sc * 0.55, sc * 0.24) + float(i) * 19.7;
        vec2 cell = floor(q);
        vec2 f = fract(q);
        float h = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
        float gate = step(1.0 - density * 0.62, h);
        float x = 1.0 - smoothstep(0.0, 0.13, abs(f.x - 0.5));
        float y = smoothstep(0.0, 0.16, f.y) * (1.0 - smoothstep(0.82, 1.0, f.y));
        acc += gate * x * y * (0.45 + 0.55 * fract(h * 13.7));
    }
    return clamp(acc, 0.0, 1.0);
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

void main() {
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
        float dd = texture(compositeShadowDynamic, vec3(local, float(layer))).r;
        d = min(d, dd);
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
    FrameContextBuffer fogCtx = pc.frameGlobalContextBufferAddr;
    vec2 sampleUV = outUV;
    vec3 hdr   = texture(compositeSource, outUV).rgb;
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
    float sceneDepth = texture(compositeDepth, sampleUV).r;
    // Procedural/hybrid atmosphere aerial perspective on geometry. Sky pixels
    // already evaluated the full atmosphere in the sky pass.
    bool froxel_active = fogCtx.data.froxelWidth > 0u && fogCtx.data.froxelHeight > 0u &&
                         fogCtx.data.froxelSlices > 0u && BF_BUFFER_PRESENT(fogCtx.data.froxelGridBufferAddr);
    if ((fogCtx.data.skyMode >= 1u || froxel_active) && sceneDepth < 1.0) {
        uint dense = GET_SPARSE_INDEX(fogCtx.data.cameraSparseMapBufferAddr, fogCtx.data.activeCameraEntity);
        if (dense != INVALID_INDEX) {
            CameraComponent cam = GET_CAMERA(fogCtx.data.cameraBufferAddr, dense);
            vec3 worldPos = ReconstructWorldPosition(sampleUV, sceneDepth, cam.viewProjVulkanInv);
            if (fogCtx.data.skyMode >= 1u) {
                // Aerial perspective from the per-frame camera volume. Slice z is
                // distributed by sqrt(distance / (slices * sliceMeters)).
                float distance = length(worldPos - cam.eye.xyz);
                float slices = max(float(textureSize(compositeAerial, 0).z), 1.0);
                float slice = distance / BF_AERIAL_SLICE_METERS;
                float weight = 1.0;
                if (slice < 0.5) {
                    weight = clamp(slice * 2.0, 0.0, 1.0);
                    slice = 0.5;
                }
                float w = sqrt(clamp(slice / slices, 0.0, 1.0));
                vec4 ap = textureLod(compositeAerial, vec3(sampleUV, w), 0.0);
                ap.rgb *= weight;
                ap.a = mix(1.0, ap.a, weight);
                scene = scene * ap.a + ap.rgb;
            }
            if (froxel_active) {
                float viewDepth = ConvertDepthToLinear(sceneDepth, cam.params.x, cam.params.y);
                vec4 froxel = bf_froxel_sample(fogCtx, sampleUV, viewDepth, cam.params.x, cam.params.y);
                scene = scene * froxel.a + froxel.rgb;
            }
        }
    }
    // Froxel fog owns the height medium when active; the analytic path is the
    // integrated/low-tier fallback and handles the authored height-fog blend.
    if (!froxel_active) {
        scene = bf_height_fog(scene, sampleUV, sceneDepth, fogCtx, 1.0);
    } else if (fogCtx.data.fogHeightFogBlend > 0.0) {
        scene = bf_height_fog(scene, sampleUV, sceneDepth, fogCtx, fogCtx.data.fogHeightFogBlend);
    }
    scene += bf_weather_lightning_flash(fogCtx.data.weatherLightning, fogCtx.data.weatherLightningSeed) * 1.2;
    if ((pc.flags & BF_POST_FLAG_GODRAYS_ACTIVE) != 0u) {
        float god = texture(compositeGodrays, outUV).r;
        if (god > 0.0) {
            float depthGate = 1.0;
            if (sceneDepth < 1.0) {
                uint godCamDense = GET_SPARSE_INDEX(fogCtx.data.cameraSparseMapBufferAddr, fogCtx.data.activeCameraEntity);
                if (godCamDense != INVALID_INDEX) {
                    CameraComponent godCam = GET_CAMERA(fogCtx.data.cameraBufferAddr, godCamDense);
                    vec3 godPos = ReconstructWorldPosition(sampleUV, sceneDepth, godCam.viewProjVulkanInv);
                    float godDist = length(godPos - godCam.eye.xyz);
                    depthGate = mix(0.25, 1.0, smoothstep(8.0, 120.0, godDist));
                } else {
                    depthGate = 0.35;
                }
            }
            scene += vec3(1.0, 0.87, 0.68) * (god * depthGate * 0.8);
        }
    }
    vec3 sceneLinear = (scene + bloom * pc.param) * exposure;
    if ((fogCtx.data.skyFlags & 1u) == 0u &&
        fogCtx.data.weatherPrecipType == BF_PRECIP_RAIN &&
        fogCtx.data.weatherPrecipIntensity > 0.45) {
        float rainStrength = smoothstep(0.45, 1.0, fogCtx.data.weatherPrecipIntensity);
        float aspect = max(fogCtx.data.screenWidth, 1.0) / max(fogCtx.data.screenHeight, 1.0);
        vec2 rainDir = vec2(0.0, 1.0);
        uint rainCamDense = GET_SPARSE_INDEX(fogCtx.data.cameraSparseMapBufferAddr, fogCtx.data.activeCameraEntity);
        if (rainCamDense != INVALID_INDEX) {
            CameraComponent rainCam = GET_CAMERA(fogCtx.data.cameraBufferAddr, rainCamDense);
            vec3 camWind = mat3(rainCam.view) * vec3(fogCtx.data.skyWindX, 0.0, fogCtx.data.skyWindZ);
            rainDir = normalize(vec2(clamp(camWind.x * 0.10, -0.55, 0.55), 1.0));
        }
        float streak = bf_rain_streaks(outUV, rainDir, aspect, fogCtx.data.weatherTime, rainStrength);
        sceneLinear += vec3(0.48, 0.56, 0.70) * (streak * rainStrength * 0.42);
    }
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
    outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
