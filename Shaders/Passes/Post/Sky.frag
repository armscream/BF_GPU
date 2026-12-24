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
#include "../../Includes/Utils/Color.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Static post-set bindings.
layout(set = 0, binding = 2)  uniform samplerCube skyEnvironment;
layout(set = 0, binding = 10) uniform sampler2D atmoTransmittanceLut;
layout(set = 0, binding = 12) uniform sampler2D atmoSkyViewLut;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Sparse twinkling star field on the sky dome. Returns a scalar brightness.
float bf_sky_stars(vec3 dir, float time) {
    vec3 p = normalize(dir) * 190.0;
    vec3 ip = floor(p);
    vec3 fp = fract(p) - 0.5;
    float h = fract(sin(dot(ip, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
    float h2 = fract(sin(dot(ip, vec3(39.346, 11.135, 83.155))) * 24634.6345);
    if (h < 0.94) return 0.0;
    vec3 offset = (vec3(h2, fract(h * 13.7), fract(h * 71.3)) - 0.5) * 0.55;
    float d = length(fp - offset);
    float star = smoothstep(0.085, 0.0, d);
    float twinkle = 0.78 + 0.22 * sin(time * 2.7 + h * 61.0);
    return star * twinkle * (0.45 + 3.2 * (h - 0.94) / 0.06);
}

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;

    // Reconstruct the world-space view ray from the active camera. Fall back to
    // straight up when no camera exists yet (early frames) so a sparse-map read
    // of INVALID_INDEX never runs out of bounds.
    vec3 dir = vec3(0.0, 1.0, 0.0);
    vec3 eye = vec3(0.0, 100.0, 0.0);
    if (ctx.data.activeCameraEntity != INVALID_INDEX) {
        uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
        if (dense != INVALID_INDEX) {
            CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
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
    vec3 sunRadiance = bf_atmo_scaled_sun_radiance(atmo);

    // Transmittance from the camera to the sun, used for the solar disc and to
    // tint the cloud deck.
    float cameraRadius = BF_PLANET_RADIUS + altitude;
    vec3 sunTransmittance = bf_transmittance_lookup(
        atmoTransmittanceLut, cameraRadius, clamp(atmo.sunDir.y, -1.0, 1.0));
    vec3 cloudSun = sunRadiance * mix(vec3(1.0), sunTransmittance, 0.35) *
                    BF_ATMO_CLOUD_SUN_SCALE;
    // Faint moonlit fill so night clouds stay visible against the star field.
    float cloudNight = 1.0 - smoothstep(-0.10, 0.12, atmo.sunDir.y);
    cloudSun += vec3(0.040, 0.050, 0.080) * cloudNight;

    vec3 sky;
    if (mode == 2u) {
        vec2 res = vec2(max(textureSize(atmoSkyViewLut, 0), ivec2(1)));
        vec2 uv = bf_skyview_uv(dir, atmo.sunDir, altitude, res);
        vec3 transfer = textureLod(atmoSkyViewLut, uv, 0.0).rgb;
        sky = transfer * sunRadiance;
        sky += bf_atmo_sun_disc(dir, atmo.sunDir, altitude, atmo, atmoTransmittanceLut);

        // Nighttime celestial bodies. Visibility depends on the sun being
        // below the horizon, the horizon fade, atmospheric transmittance for
        // the moon, and (below) the cloud deck occlusion.
        float night = 1.0 - smoothstep(-0.10, 0.12, atmo.sunDir.y);
        if (night > 0.001) {
            float horizonFade = smoothstep(0.015, 0.22, dir.y);
            float stars = bf_sky_stars(dir, atmo.time) * night * horizonFade;
            sky += vec3(0.85, 0.90, 1.0) * stars;

            vec3 moonDir = normalize(vec3(-atmo.sunDir.x, abs(atmo.sunDir.y) + 0.16, -atmo.sunDir.z));
            float md = dot(dir, moonDir);
            float moonDisc = smoothstep(0.99982, 0.99993, md);
            float moonHalo = pow(max(md, 0.0), 4000.0) * 0.15;
            if (moonDisc + moonHalo > 0.0) {
                // Simple phase: shadow a disc offset along a time-of-day axis.
                float phaseAngle = (atmo.timeOfDay / 24.0) * 6.2831853;
                vec3 side = normalize(cross(moonDir, vec3(0.0, 1.0, 0.0)) + vec3(1e-4));
                float shadowAxis = dot(dir - moonDir, side) * 180.0;
                float phaseDark = smoothstep(-0.2, 0.9, shadowAxis) * (0.5 + 0.5 * sin(phaseAngle));
                float lit = clamp(1.0 - phaseDark, 0.12, 1.0);
                vec3 moonTrans = bf_transmittance_lookup(
                    atmoTransmittanceLut, cameraRadius, clamp(moonDir.y, -1.0, 1.0));
                vec3 moonCol = vec3(0.82, 0.88, 1.0) * (2.4 * lit);
                sky += (moonCol * moonDisc + vec3(0.55, 0.65, 0.9) * moonHalo) *
                       moonTrans * night * horizonFade;
            }
        }

        vec4 clouds = bf_atmo_clouds(dir, eye, atmo, cloudSun);
        sky = mix(sky, clouds.rgb, clouds.a);
    } else {
        sky = textureLod(skyEnvironment, dir, 0.0).rgb;
        if (mode == 1u) {
            vec4 clouds = bf_atmo_clouds(dir, eye, atmo, cloudSun);
            sky = mix(sky, clouds.rgb, clouds.a);
        }
    }

    // Guard against a stale/foreign environment cube containing non-finite
    // HDR texels: inf/inf in tonemap and bloom otherwise renders black spots.
    sky = clamp(sky, vec3(0.0), vec3(60000.0));
    outColor = vec4(sky * ambient, 1.0);
}
