#version 460
#extension GL_GOOGLE_include_directive : require

// Sky background. Mode 0 samples the authored environment cube; mode 1 keeps
// the HDRI and layers procedural FBM clouds; mode 2 evaluates the Hillaire
// sky-view LUT (baked from transmittance + multiple scattering) plus the
// layered procedural cloud deck. Output is scene-referred linear radiance; the
// composite applies exposure and ACES.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/Weather.glsl"
#include "../../Includes/Common/CloudShadow.glsl"
#include "../../Includes/Utils/Color.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

// The sky writes no depth and discards nothing, so covered pixels can reject
// before the cloud FBM runs.
layout(early_fragment_tests) in;

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Static post-set bindings.
layout(set = 0, binding = 2)  uniform samplerCube skyEnvironment;
layout(set = 0, binding = 10) uniform sampler2D atmoTransmittanceLut;
layout(set = 0, binding = 12) uniform sampler2D atmoSkyViewLut;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Sparse twinkling star field on the celestial sphere. Each grid cell holds at
// most one star, offset away from the cell boundary so its disc stays whole and
// ~2 px wide: sub-pixel stars alias into shimmering specks when the camera
// turns. Returns a scalar brightness.
float bf_sky_stars(vec3 dir, float time) {
    vec3 p = normalize(dir) * 180.0;
    vec3 ip = floor(p);
    vec3 fp = fract(p) - 0.5;
    float h = fract(sin(dot(ip, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
    if (h < 0.985) return 0.0;
    float h2 = fract(sin(dot(ip, vec3(39.346, 11.135, 83.155))) * 24634.6345);
    float h3 = fract(sin(dot(ip, vec3(7.123, 53.771, 21.419))) * 17321.9137);
    vec3 offset = (vec3(h2, h3, fract(h2 * 7.13 + h3 * 3.71)) - 0.5) * 0.16;
    float d = length(fp - offset);
    float t = (h - 0.985) / 0.015;
    float radius = 0.30 + 0.10 * t;
    float star = smoothstep(radius, radius * 0.35, d);
    float twinkle = 0.85 + 0.15 * sin(time * 1.9 + h * 61.0);
    return star * twinkle * (0.08 + 0.42 * t);
}

bool bf_sky_world_dir_from_uv(CameraComponent cam, vec2 uv, out vec3 dir) {
    float px = cam.projVulkan[0][0];
    float py = cam.projVulkan[1][1];
    float ox = cam.projVulkan[2][0];
    float oy = cam.projVulkan[2][1];
    if (abs(px) < 1e-6 || abs(py) < 1e-6) {
        dir = vec3(0.0, 1.0, 0.0);
        return false;
    }
    vec2 ndc = uv * 2.0 - 1.0;
    vec3 viewDir = normalize(vec3((ndc.x + ox) / px, (ndc.y + oy) / py, -1.0));
    dir = normalize((cam.viewInv * vec4(viewDir, 0.0)).xyz);
    return true;
}

// Cloud-gap streaks along the screen vector to the sun. Mirrors the god-ray
// mask's cloud-plane lookup so the analytic aureole breaks into shafts when the
// sun sits near the screen edge instead of glowing through solid deck.
float bf_sky_cloud_gap_gain(
    FrameContextBuffer ctx, CameraComponent cam, vec2 uv, vec2 sunUV,
    Bf_Atmosphere atmo, vec3 eye
) {
    if ((ctx.data.skyFlags & 4u) == 0u || atmo.sunDir.y <= 0.01) return 1.0;
    const int TAPS = 4;
    float acc = 0.0;
    float wsum = 0.0;
    for (int i = 0; i < TAPS; ++i) {
        float t = (float(i) + 0.5) / float(TAPS) * 0.55;
        vec3 dir;
        if (!bf_sky_world_dir_from_uv(cam, mix(uv, sunUV, t), dir)) continue;
        float cloudAlt = max(atmo.cloudA[0].z, 200.0);
        float ct = dir.y > 0.01 ? (cloudAlt - eye.y) / dir.y : 4000.0;
        vec3 cloudPoint = eye + dir * clamp(ct, 50.0, 12000.0);
        vec3 groundProbe = cloudPoint - atmo.sunDir * (cloudPoint.y / max(atmo.sunDir.y, 0.08));
        float vis = bf_cloud_shadow_grid(ctx, vec3(groundProbe.x, 0.0, groundProbe.z));
        float w = 1.0 - 0.6 * t;
        acc += vis * w;
        wsum += w;
    }
    float gain = acc / max(wsum, 1e-4);
    return mix(0.45, 1.35, clamp(gain, 0.0, 1.0));
}

float bf_sky_segment_dist(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    return length(p - (a + ab * t));
}

// Seeded jagged bolt projected from the cloud base toward the ground. Only
// sky pixels are shaded here, so geometry occludes it naturally.
vec3 bf_sky_lightning_bolt(
    FrameContextBuffer ctx, CameraComponent cam, vec2 uv, vec2 screenSize,
    Bf_Atmosphere atmo, vec3 eye, float intensity, uint seed
) {
    if (intensity <= 0.001) return vec3(0.0);
    float azimuth, distanceM, lean;
    bf_weather_lightning_bolt(seed, azimuth, distanceM, lean);
    float topY = max(atmo.cloudA[0].z, eye.y + 80.0);
    float bottomY = eye.y - 4.0;
    vec3 anchor = eye + vec3(cos(azimuth), 0.0, sin(azimuth)) * distanceM;
    vec2 pixel = uv * screenSize;
    const int SEGMENTS = 8;
    float minDist = 1.0e9;
    bool havePrev = false;
    vec2 prevP = vec2(0.0);
    int sx = int(seed & 1023u);
    for (int i = 0; i <= SEGMENTS; ++i) {
        float t = float(i) / float(SEGMENTS);
        float y = mix(topY, bottomY, t);
        float jitter = 14.0 * (1.0 - 0.55 * t);
        float jx = (bf_weather_hash2(ivec2(sx, i), 7) - 0.5) * 2.0 * jitter;
        float jz = (bf_weather_hash2(ivec2(sx, i), 11) - 0.5) * 2.0 * jitter;
        vec3 world = vec3(anchor.x + jx + lean * 24.0 * t, y, anchor.z + jz);
        vec4 clip = cam.viewProjVulkan * vec4(world, 1.0);
        if (clip.w > 1e-4) {
            vec2 p = (clip.xy / clip.w * 0.5 + 0.5) * screenSize;
            if (havePrev) minDist = min(minDist, bf_sky_segment_dist(pixel, prevP, p));
            prevP = p;
            havePrev = true;
        } else {
            havePrev = false;
        }
    }
    if (minDist > 64.0) return vec3(0.0);
    float core = 1.0 - smoothstep(0.6, 2.0, minDist);
    float glow = exp(-minDist / 14.0) * 0.35;
    return bf_weather_lightning_colour(seed) * ((core + glow) * intensity);
}

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;

    // Reconstruct the world-space view ray from the active camera. Fall back to
    // straight up when no camera exists yet (early frames) so a sparse-map read
    // of INVALID_INDEX never runs out of bounds.
    vec3 dir = vec3(0.0, 1.0, 0.0);
    vec3 eye = vec3(0.0, 100.0, 0.0);
    CameraComponent cam;
    bool has_camera = false;
    if (ctx.data.activeCameraEntity != INVALID_INDEX) {
        uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
        if (dense != INVALID_INDEX) {
            cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
            has_camera = true;
            eye = cam.eye.xyz;
            vec2 ndc = outUV * 2.0 - 1.0;
            float px = cam.projVulkan[0][0];
            float py = cam.projVulkan[1][1];
            // Include the off-axis projection terms so an off-centre scope/NVG
            // auxiliary camera keeps the sky aligned with the shifted geometry.
            float ox = cam.projVulkan[2][0];
            float oy = cam.projVulkan[2][1];
            if (abs(px) > 1e-6 && abs(py) > 1e-6) {
                vec3 viewDir = normalize(vec3((ndc.x + ox) / px, (ndc.y + oy) / py, -1.0));
                vec3 worldDir = (cam.viewInv * vec4(viewDir, 0.0)).xyz;
                if (dot(worldDir, worldDir) > 1e-12) dir = normalize(worldDir);
            }
        }
    }

    float ambient = max(ctx.data.ambientStrength, 0.0);
    Bf_Atmosphere atmo = bf_atmosphere_from_ctx(ctx);
    uint mode = ctx.data.skyMode;
    float altitude = max(eye.y, 0.0);
    // Direct sun carries cloud-cover attenuation; the sky/cloud deck scale by
    // the recovered solar illuminance so overcast stays a bright grey ceiling.
    vec3 sunRadiance = bf_atmo_scaled_sun_radiance(atmo);
    vec3 solarRadiance = bf_atmo_solar_radiance(atmo);
    float overcast = bf_atmo_overcast(atmo);
    vec3 lightningFlash = bf_weather_lightning_flash(ctx.data.weatherLightning, ctx.data.weatherLightningSeed);

    // Transmittance from the camera to the sun, used for the solar disc and to
    // tint the cloud deck.
    float cameraRadius = BF_PLANET_RADIUS + altitude;
    vec3 sunTransmittance = bf_transmittance_lookup(
        atmoTransmittanceLut, cameraRadius, clamp(atmo.sunDir.y, -1.0, 1.0));
    // Direct sun only lights the cloud deck while the sun is above the horizon:
    // bf_atmosphere_from_ctx substitutes a unit radiance when the resolved sun
    // is zero, which would otherwise light midnight clouds like daytime ones.
    float sunAbove = smoothstep(-0.02, 0.04, atmo.sunDir.y);
    vec3 cloudSun = solarRadiance * sunAbove * mix(vec3(1.0), sunTransmittance, 0.35) *
                    BF_ATMO_CLOUD_SUN_SCALE;
    // Meteorologically dim moonlit fill; dense cloud cover attenuates it too so
    // overcast nights stay dark instead of glowing above the ground.
    float cloudNight = bf_atmo_night_factor(atmo);
    cloudSun += bf_atmo_moon_radiance(atmo) * BF_ATMO_MOON_CLOUD_SCALE * cloudNight;
    cloudSun += lightningFlash * 6.0;

    vec3 sky;
    if (mode == 2u) {
        vec2 res = vec2(max(textureSize(atmoSkyViewLut, 0), ivec2(1)));
        vec2 uv = bf_skyview_uv(dir, atmo.sunDir, altitude, res);
        vec3 transfer = textureLod(atmoSkyViewLut, uv, 0.0).rgb;

        // Angular distance to the solar disc centre (atan2 form stays accurate
        // at the sub-degree angles where acos(dot) loses precision).
        float sunAngle = atan(length(cross(dir, atmo.sunDir)), dot(dir, atmo.sunDir));
        // The sky-view LUT's vertical resolution is coarse near the sun and its
        // Mie peak clips into an irregular white blob. Cap that near-sun term
        // against the LUT value at the mute radius while the sun is up, then
        // rebuild the aureole analytically below.
        vec3 lutSky = transfer * solarRadiance;
        float lutMute = (1.0 - smoothstep(0.0, BF_ATMO_SUN_LUT_MUTE_RADIUS, sunAngle)) *
                        smoothstep(0.0, 0.03, atmo.sunDir.y);
        if (lutMute > 0.0) {
            // A fixed azimuth offset at the sun's elevation gives an isotropic
            // cap; following the pixel tangent would smear the horizon glow into
            // a light pillar directly below the sun.
            vec3 side = cross(atmo.sunDir, vec3(0.0, 1.0, 0.0));
            float sl = length(side);
            side = sl > 1e-4 ? side / sl : vec3(1.0, 0.0, 0.0);
            vec3 refDir = normalize(
                atmo.sunDir * cos(BF_ATMO_SUN_LUT_MUTE_RADIUS) +
                side * sin(BF_ATMO_SUN_LUT_MUTE_RADIUS));
            vec2 refUV = bf_skyview_uv(refDir, atmo.sunDir, altitude, res);
            vec3 refSky = textureLod(atmoSkyViewLut, refUV, 0.0).rgb * solarRadiance;
            float capFactor = mix(BF_ATMO_SUN_LUT_CAP_EDGE, BF_ATMO_SUN_LUT_CAP, lutMute);
            lutSky = min(lutSky, refSky * capFactor);
        }
        sky = lutSky;
        // Blend the clear sky LUT toward the analytic overcast dome.
        if (overcast > 0.001) {
            vec3 dome = solarRadiance * bf_atmo_overcast_dome_transfer(dir, atmo);
            sky = mix(sky, dome, overcast);
        }
        // Moonlit night dome: the sun-driven LUT and overcast dome are zero at
        // midnight, so without this the base sky (and gaps in the cloud deck)
        // reads black while the moon-lit ground and precipitation stay lit.
        sky += bf_atmo_night_sky(dir, atmo);

        // Cloud deck first: its optical transmittance gates everything behind
        // it (sun disc, moon, stars).
        float cloudTrans = 1.0;
        vec4 clouds = bf_atmo_clouds(dir, eye, atmo, cloudSun, cloudTrans);
        sky = mix(sky, clouds.rgb, clouds.a);

        // Nighttime celestial bodies behind the cloud deck. Visibility depends
        // on the sun being below the horizon, the horizon fade, the atmosphere
        // transmittance along the view ray, the day's seeded visibility/haze
        // (hazy or overcast nights lose their stars) and cloud extinction.
        float night = 1.0 - smoothstep(-0.10, 0.12, atmo.sunDir.y);
        if (night > 0.001 && cloudTrans > 0.001) {
            float horizonFade = smoothstep(0.015, 0.22, dir.y);
            vec3 viewTrans = bf_transmittance_lookup(
                atmoTransmittanceLut, cameraRadius, clamp(dir.y, 0.0, 1.0));
            float clearSky = smoothstep(0.25, 0.85, atmo.visibility) *
                             exp(-atmo.haze * 1.2 - atmo.mie * 0.3);
            float stars = bf_sky_stars(bf_atmo_celestial_dir(dir, atmo), atmo.time) *
                          night * horizonFade * cloudTrans * clearSky * (1.0 - overcast);
            sky += vec3(0.85, 0.90, 1.0) * stars * viewTrans;

            vec3 moonDir = bf_atmo_moon_dir(atmo);
            float md = dot(dir, moonDir);
            float moonDisc = smoothstep(0.99982, 0.99993, md);
            float moonHalo = pow(max(md, 0.0), 4000.0) * 0.15;
            if (moonDisc + moonHalo > 0.0) {
                // Simple phase: shadow a disc offset along a time-of-day axis.
                float phaseAngle = bf_atmo_moon_phase_angle(atmo);
                vec3 side = normalize(cross(moonDir, vec3(0.0, 1.0, 0.0)) + vec3(1e-4));
                float shadowAxis = dot(dir - moonDir, side) * 180.0;
                float phaseDark = smoothstep(-0.2, 0.9, shadowAxis) * (0.5 + 0.5 * sin(phaseAngle));
                float lit = clamp(1.0 - phaseDark, 0.12, 1.0);
                vec3 moonTrans = bf_transmittance_lookup(
                    atmoTransmittanceLut, cameraRadius, clamp(moonDir.y, -1.0, 1.0));
                float moonI = max(atmo.moonIntensity, 0.0);
                vec3 moonCol = vec3(0.82, 0.88, 1.0) * (2.4 * lit * moonI);
                sky += (moonCol * moonDisc + vec3(0.55, 0.65, 0.9) * (moonHalo * moonI)) *
                       moonTrans * night * horizonFade * cloudTrans * (1.0 - overcast);
            }
        }

        // Solar disc and aureole composite after the cloud deck so clouds fade
        // the sun smoothly instead of cutting through the disc. Both shapes are
        // evaluated in screen pixels, keeping the disc circular and fixed-size
        // as the camera turns or the sun moves across the sky.
        float sunShape = 0.0;
        float haloProfile = 0.0;
        float skyGapGain = 1.0;
        if (has_camera && abs(cam.projVulkan[0][0]) > 1e-6 && abs(cam.projVulkan[1][1]) > 1e-6) {
            vec3 sun_view = (cam.view * vec4(atmo.sunDir, 0.0)).xyz;
            vec4 sun_clip = cam.projVulkan * vec4(sun_view, 1.0);
            if (sun_clip.w > 1e-4) {
                vec2 screen_size = vec2(max(ctx.data.screenWidth, 1.0), max(ctx.data.screenHeight, 1.0));
                vec2 sun_pixel = (sun_clip.xy / sun_clip.w * 0.5 + 0.5) * screen_size;
                vec2 pixel = outUV * screen_size;
                // Average both axes so an aspect mismatch cannot stretch the
                // disc into an ellipse.
                float focal_px = max(0.25 * (
                    screen_size.x * abs(cam.projVulkan[0][0]) +
                    screen_size.y * abs(cam.projVulkan[1][1])), 1.0);
                float dist_px = length(pixel - sun_pixel);
                float outer_px = max(tan(BF_ATMO_SUN_OUTER_RADIUS) * focal_px, BF_ATMO_SUN_MIN_RADIUS_PX);
                float inner_px = max(min(tan(BF_ATMO_SUN_INNER_RADIUS) * focal_px, outer_px - 1.0), 0.0);
                sunShape = 1.0 - smoothstep(inner_px, outer_px, dist_px);

                float core_px = max(tan(BF_ATMO_SUN_HALO_CORE_RADIUS) * focal_px, 1.5);
                float wide_px = max(tan(BF_ATMO_SUN_HALO_WIDE_RADIUS) * focal_px, 6.0);
                haloProfile = 0.62 * exp(-dist_px / core_px) + 0.38 * exp(-dist_px / wide_px);
                if (haloProfile > 0.002 && overcast < 0.85) {
                    skyGapGain = bf_sky_cloud_gap_gain(
                        ctx, cam, outUV, sun_pixel / screen_size, atmo, eye);
                }
            }
        }
        vec3 sunDiscRadiance = bf_atmo_sun_disc_radiance(
            atmo.sunDir, altitude, atmo, atmoTransmittanceLut);
        if (dot(sunDiscRadiance, sunDiscRadiance) > 0.0) {
            // Cloud optical transmittance hides the disc in a thick deck and
            // leaves only a dimmed sun through thin edges / cirrus; overcast
            // removes the disc and tightens the aureole to a faint halo.
            float sunVisible = cloudTrans * (1.0 - overcast);
            float haloScale = mix(1.0, 0.35, overcast);
            sky += sunRadiance * BF_ATMO_SUN_HALO_SCALE * haloProfile * haloScale * sunVisible * skyGapGain;
            // Keep a minimum contrast against the local sky so exposure and
            // tonemap compression cannot erode the disc below its minimum size.
            sky += max(sunDiscRadiance, sky * 4.0) * sunShape *
                   cloudTrans * sunVisible;
        }
    } else {
        sky = textureLod(skyEnvironment, dir, 0.0).rgb;
        if (mode == 1u) {
            if (overcast > 0.001) {
                vec3 dome = solarRadiance * bf_atmo_overcast_dome_transfer(dir, atmo);
                sky = mix(sky, dome, overcast);
            }
            float cloudTrans = 1.0;
            vec4 clouds = bf_atmo_clouds(dir, eye, atmo, cloudSun, cloudTrans);
            sky = mix(sky, clouds.rgb, clouds.a);
        }
    }

    // Guard against a stale/foreign environment cube containing non-finite
    // HDR texels: inf/inf in tonemap and bloom otherwise renders black spots.
    sky += lightningFlash * 2.5;
    if (has_camera) {
        vec2 screenSize = vec2(max(ctx.data.screenWidth, 1.0), max(ctx.data.screenHeight, 1.0));
        sky += bf_sky_lightning_bolt(
            ctx, cam, outUV, screenSize, atmo, eye,
            ctx.data.weatherLightning, ctx.data.weatherLightningSeed) * 3.0;
    }
    sky = clamp(sky, vec3(0.0), vec3(60000.0));
    outColor = vec4(sky * ambient, 1.0);
}
