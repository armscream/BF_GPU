#version 460
#extension GL_GOOGLE_include_directive : require

// Stateless camera-wrapped precipitation billboards. Each instance owns a
// deterministic spawn point inside a camera-centred box, advected by fall
// velocity plus the shared wind field and wrapped around the view so density
// stays constant while the camera moves. No persistent particle state.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Wind.glsl"
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/Weather.glsl"

layout(push_constant) uniform PushConstants {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint mode;
    uint pad;
} pc;

layout(location = 0) out vec2 outUV;
layout(location = 1) out vec4 outColor;
layout(location = 2) out float outViewDepth;
layout(location = 3) flat out float outShape;
layout(location = 4) flat out float outSeed;

const vec2 PRECIP_CORNERS[6] = vec2[6](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
);

uint precip_hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float precip_unit(uint i, uint salt) {
    uint h = precip_hash(i * 747796405u + salt * 2891336453u + 0x9E3779B9u);
    return float(h >> 8) * (1.0 / 16777216.0);
}

void main() {
    outUV = vec2(0.0);
    outColor = vec4(0.0);
    outViewDepth = 0.0;
    outShape = 0.0;
    outSeed = 0.0;

    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    uint precipType = ctx.data.weatherPrecipType;
    float intensity = clamp(ctx.data.weatherPrecipIntensity, 0.0, 1.0);
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);
    vec3 eye = cam.eye.xyz;
    float time = ctx.data.weatherTime;

    // Mode 1: upward impact splash billboards on exposed ground. Mode 2:
    // expanding ripple rings on standing water only. Both anchor each cycle to
    // a world-space site wrapped around the camera, so they stay fixed where
    // they land instead of travelling with the view.
    if (pc.mode == 1u || pc.mode == 2u) {
        if ((precipType != BF_PRECIP_RAIN && precipType != BF_PRECIP_SLEET &&
             precipType != BF_PRECIP_HAIL) || intensity <= 0.0) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        bool ripple = pc.mode == 2u;
        uint idx = gl_InstanceIndex;
        float rate = ripple
            ? (precipType == BF_PRECIP_RAIN ? 1.25 : (precipType == BF_PRECIP_HAIL ? 1.05 : 0.95))
            : (precipType == BF_PRECIP_RAIN ? 1.70 : (precipType == BF_PRECIP_HAIL ? 1.40 : 1.15));
        // Match the volume rain/snow box footprint so impact sites land where
        // the visible drops hit the ground.
        float span = precipType == BF_PRECIP_RAIN ? 28.0 :
                     (precipType == BF_PRECIP_HAIL ? 24.0 : 30.0);
        uint seedBase = ripple ? 733u : 311u;
        float cycleF = time * rate + precip_unit(idx * 5u + seedBase, 0u);
        float cycleIdx = floor(cycleF);
        float phase = fract(cycleF);
        uint spawnSeed = idx * 131u + uint(cycleIdx) * 977u + precipType * 37u +
                         (ripple ? 53u : 0u);
        vec2 worldXZ = vec2(precip_unit(spawnSeed, 1u), precip_unit(spawnSeed, 2u)) * span;
        vec2 rel = mod(worldXZ - eye.xz + span * 0.5, span) - span * 0.5;
        vec2 splashXZ = eye.xz + rel;

        // Same drifting rain-curtain density field as the volume drops so
        // splashes and ripples cluster in the same curtains.
        float fieldGust;
        vec3 field = bf_wind_field_sample(ctx, eye.xz, fieldGust);
        vec2 meanWind = field.xy;
        float meanSpeed = length(meanWind);
        vec2 flowDir = meanSpeed > 1e-4 ? meanWind / meanSpeed : vec2(1.0, 0.0);
        vec2 patchPos = splashXZ - flowDir * (time * max(meanSpeed * 0.6, 1.2));
        float patchA = bf_weather_value_noise(patchPos / 9.0 + vec2(3.1, 7.4), 719);
        float patchB = bf_weather_value_noise(patchPos / 4.0 + vec2(11.2, 2.8), 733);
        float localDensity = clamp(
            0.35 + 1.10 * (0.65 * patchA + 0.35 * patchB) +
            0.25 * clamp(ctx.data.weatherStorm, 0.0, 1.0), 0.0, 1.0);
        float densityHash = precip_unit(spawnSeed, 9u);
        float densityGate = smoothstep(densityHash - 0.15, densityHash + 0.25, localDensity);
        if (densityGate <= 0.01) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        float coverage = bf_weather_ground_coverage(ctx.data, splashXZ);
        if (coverage <= 0.0) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        vec3 center = vec3(splashXZ.x, bf_weather_ground_height(ctx.data, splashXZ) + 0.01, splashXZ.y);
        if (bf_weather_sheltered(ctx.data, center)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        vec3 groundN = vec3(0.0, 1.0, 0.0);
        if (ctx.data.terrainHeightValid != 0u) {
            const float E = 0.5;
            float hxp = bf_weather_ground_height(ctx.data, splashXZ + vec2(E, 0.0));
            float hxm = bf_weather_ground_height(ctx.data, splashXZ - vec2(E, 0.0));
            float hzp = bf_weather_ground_height(ctx.data, splashXZ + vec2(0.0, E));
            float hzm = bf_weather_ground_height(ctx.data, splashXZ - vec2(0.0, E));
            vec2 grad = vec2(hxp - hxm, hzp - hzm) / (2.0 * E);
            groundN = normalize(vec3(-grad.x, 1.0, -grad.y));
        }
        vec2 puddleWind = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
        float waterNoise = bf_weather_cover_noise(
            center, puddleWind, 5.6, 2.9, vec2(9.4, 5.1), 677);
        float pool = bf_weather_puddle_mask(ctx.data, center, groundN, waterNoise);
        if (ripple && pool <= 0.10) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        float puddle = smoothstep(0.02, 0.50, pool);
        float modulation = clamp(
            intensity * bf_weather_precip_modulation(ctx.data, center.xz, time), 0.0, 1.0);
        vec2 corner = PRECIP_CORNERS[gl_VertexIndex % 6u];
        float edge = max(abs(rel.x), abs(rel.y)) / (span * 0.5);
        float edgeFade = 1.0 - smoothstep(0.86, 1.0, edge);
        float lifeFade = smoothstep(0.0, 0.08, phase) * (1.0 - smoothstep(0.72, 1.0, phase));
        vec3 splashColour = precipType == BF_PRECIP_HAIL
            ? vec3(0.86, 0.92, 1.00)
            : vec3(0.80, 0.88, 0.98);
        float daylight = bf_atmo_precip_light_scale(ctx);
        vec3 pos;
        if (ripple) {
            float size = mix(0.13, 0.42, sqrt(phase)) * mix(0.75, 1.15, precip_unit(spawnSeed, 6u));
            vec3 ref = abs(groundN.y) > 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
            vec3 tangent = normalize(cross(ref, groundN));
            vec3 bitangent = cross(groundN, tangent);
            pos = center + tangent * (corner.x * size) + bitangent * (corner.y * size) +
                  groundN * 0.015;
            float fade = edgeFade * lifeFade * coverage * densityGate * clamp(pool, 0.0, 1.0) *
                         clamp(0.30 + 0.70 * modulation, 0.0, 1.0);
            outColor = vec4(splashColour * daylight, 0.62 * fade);
            outShape = 2.0 + phase;
        } else {
            float size = mix(0.24, 0.48, precip_unit(spawnSeed, 6u)) * mix(0.85, 1.45, puddle);
            float height = size * mix(1.0, 1.40, precip_unit(spawnSeed, 7u)) * mix(0.95, 1.35, puddle);
            vec3 fwd = vec3(eye.x - center.x, 0.0, eye.z - center.z);
            float fl = length(fwd);
            fwd = fl > 1e-4 ? fwd / fl : vec3(0.0, 0.0, 1.0);
            vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), fwd));
            pos = center + right * (corner.x * size * 0.5) +
                  vec3(0.0, 1.0, 0.0) * ((corner.y * 0.5 + 0.5) * height);
            float dist = length(pos - eye);
            float nearFade = smoothstep(0.5, 1.5, dist);
            float fade = nearFade * edgeFade * lifeFade * coverage * densityGate *
                         clamp(0.30 + 0.70 * modulation, 0.0, 1.0) * mix(0.65, 1.0, puddle);
            outColor = vec4(splashColour * daylight, mix(0.50, 0.78, puddle) * fade);
            // 4.x = mild upward splash, 6.x = puddle impact splash.
            outShape = 4.0 + (puddle > 0.5 ? 2.0 : 0.0) + phase;
        }
        outSeed = precip_unit(spawnSeed, 8u);
        outUV = corner;
        outViewDepth = -(cam.view * vec4(pos, 1.0)).z;
        gl_Position = cam.viewProjVulkan * vec4(pos, 1.0);
        return;
    }

    if ((precipType != BF_PRECIP_RAIN && precipType != BF_PRECIP_SNOW &&
         precipType != BF_PRECIP_SLEET && precipType != BF_PRECIP_HAIL) || intensity <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    bool isSnow = precipType == BF_PRECIP_SNOW;
    bool isSleet = precipType == BF_PRECIP_SLEET;
    bool isHail = precipType == BF_PRECIP_HAIL;
    vec3 box = vec3(28.0, 20.0, 28.0);
    	float baseFallSpeed = 9.5;
    	float windDrag = 0.65;
    float streakShutter = 0.030;
    float baseSize = 0.014;
    vec3 baseColor = vec3(0.56, 0.68, 0.86);
    float baseAlpha = 0.40;
    if (isSnow) {
        box = vec3(36.0, 24.0, 36.0);
        		baseFallSpeed = 1.35;
        		windDrag = 0.90;
        streakShutter = 0.022;
        baseSize = 0.042;
        baseColor = vec3(0.84, 0.90, 1.00);
        baseAlpha = 0.62;
    } else if (isSleet) {
        box = vec3(30.0, 22.0, 30.0);
        		baseFallSpeed = 5.8;
        		windDrag = 0.72;
        streakShutter = 0.020;
        baseSize = 0.024;
        baseColor = vec3(0.72, 0.80, 0.92);
        baseAlpha = 0.46;
    } else if (isHail) {
        box = vec3(24.0, 18.0, 24.0);
        		baseFallSpeed = 12.5;
        		windDrag = 0.35;
        streakShutter = 0.018;
        baseSize = 0.055;
        baseColor = vec3(0.80, 0.88, 0.96);
        baseAlpha = 0.72;
    }

    uint idx = gl_InstanceIndex;
    uint seed = idx * 3u + precipType * 977u + 17u;
    vec3 rnd = vec3(precip_unit(seed, 0u), precip_unit(seed, 1u), precip_unit(seed, 2u));
    float rndSpeed = precip_unit(seed, 3u);
    float rndLength = precip_unit(seed, 4u);
    float rndAlpha = precip_unit(seed, 5u);
    float fallSpeedVar = isSnow ? mix(0.85, 1.15, rndSpeed) : mix(0.65, 1.35, rndSpeed);
    vec3 base = vec3(rnd.x * box.x, rnd.y * box.y, rnd.z * box.z);

    // Near the ground the spawn volume base is raised to the camera's ground
    // plane so precipitation stops at the surface instead of falling through it.
    float cameraGround = bf_weather_ground_height(ctx.data, eye.xz);
    vec3 center = vec3(eye.x, max(eye.y, cameraGround + box.y * 0.5), eye.z);

    // Shared wind at the camera cell so every drop falls in one parallel
    // direction; per-drop speed/size variation stays along that direction.
    vec2 probeXZ = eye.xz;
    float probeY = center.y;
    vec3 probePos = vec3(probeXZ.x, probeY, probeXZ.y);
    float fieldGust;
    vec3 field = bf_wind_field_sample(ctx, probeXZ, fieldGust);
    vec2 meanWind = field.xy;
    float meanSpeed = length(meanWind);
    vec2 flowDir = meanSpeed > 1e-4 ? meanWind / meanSpeed : vec2(1.0, 0.0);
    	float speedScale = fallSpeedVar;
    float shear = bf_wind_ground_shear(max(probeY - ctx.data.weatherDriftBase, 0.0));
    vec2 gustedHorizontal = vec2(0.0);
    float gustedVertical = 0.0;
    if (meanSpeed >= 0.02) {
        float energy = clamp(meanSpeed / 10.0, 0.08, 2.6);
        float coherence = smoothstep(0.5, 1.4, 0.5 * energy);
        float gustTime = time * pow(max(energy / 0.6, 1.0), 0.6);
        gustedHorizontal = meanWind * bf_wind_gust(fieldGust, probePos, gustTime, 0, coherence) * shear;
        gustedVertical = bf_wind_vertical_at(probePos, time, length(gustedHorizontal));
    }
    vec3 baseVelocity = vec3(
        gustedHorizontal.x * windDrag,
        -baseFallSpeed + gustedVertical * windDrag,
        gustedHorizontal.y * windDrag);
    float baseSpeed = max(length(baseVelocity), 0.05);
    vec3 fallDir = baseVelocity / baseSpeed;
    vec3 velocity = fallDir * (baseSpeed * speedScale);
    vec3 p = base + fallDir * (baseSpeed * speedScale * time);
    if (isSnow) {
        float phase = rnd.x * 6.2831853;
        p += vec3(
            sin(time * 1.3 + phase + base.z * 0.31) * 0.45,
            sin(time * 1.9 + rnd.y * 6.2831853) * 0.18,
            cos(time * 1.1 + phase + base.x * 0.27) * 0.45);
    }

    // Tile the spawn volume around the camera so it follows without clustering
    // or sparser density when the view moves.
    vec3 rel = p - center;
    rel = mod(rel + box * 0.5, box) - box * 0.5;
    vec3 world = center + rel;
    if (bf_weather_sheltered(ctx.data, world)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float coverage = bf_weather_ground_coverage(ctx.data, world.xz);
    if (coverage <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float ground = bf_weather_ground_height(ctx.data, world.xz);
    float groundFade = smoothstep(ground, ground + 0.10, world.y);

    // Sub-day fronts and storm cells modulate the local intensity so squalls
    // and lulls pass over the player without changing the instance budget.
    intensity = clamp(intensity * bf_weather_precip_modulation(ctx.data, world.xz, time), 0.0, 1.0);

    float dist = length(world - eye);
    float nearFade = smoothstep(0.35, 1.3, dist);
    vec3 absRel = abs(rel);
    float edge = max(absRel.x / box.x, max(absRel.y / box.y, absRel.z / box.z));
    float wrapFade = 1.0 - smoothstep(0.44, 0.50, edge);
    	// Small-scale drifting precip shafts: thicker and thinner curtains sampled at
    	// each drop's world position, drifting along the shared fall flow. Evaluated
    	// per drop so the volume holds spatial structure while direction stays
    	// parallel.
    	vec2 patchPos = world.xz - flowDir * (time * max(meanSpeed * 0.6, 1.2));
    	float patchA = bf_weather_value_noise(patchPos / 9.0 + vec2(3.1, 7.4), 719);
    	float patchB = bf_weather_value_noise(patchPos / 4.0 + vec2(11.2, 2.8), 733);
    	float localDensity = clamp(
    		0.35 + 1.10 * (0.65 * patchA + 0.35 * patchB) +
    		0.25 * clamp(ctx.data.weatherStorm, 0.0, 1.0), 0.0, 1.0);
    	float densityHash = precip_unit(seed, 6u);
    	float densityGate = smoothstep(densityHash - 0.15, densityHash + 0.25, localDensity);
    float fade = nearFade * wrapFade * groundFade * coverage * densityGate;

    vec2 corner = PRECIP_CORNERS[gl_VertexIndex % 6u];
    float speed = max(length(velocity), 0.05);
    vec3 dir = velocity / speed;
    vec3 toEye = eye - world;
    float eyeLen = length(toEye);
    vec3 viewDir = eyeLen > 1e-4 ? toEye / eyeLen : vec3(0.0, 0.0, 1.0);
    vec3 side = cross(dir, viewDir);
    if (dot(side, side) < 1e-4) {
        side = cross(dir, vec3(0.0, 1.0, 0.0));
        if (dot(side, side) < 1e-4) side = cross(dir, vec3(1.0, 0.0, 0.0));
    }
    side = normalize(side);

    float width = baseSize * mix(0.65, 1.45, rnd.x);
    float streakLen = max(width * 1.6, speed * streakShutter * mix(0.55, 1.45, rndLength));
    vec3 centre = world - dir * (streakLen * 0.5);
    vec3 pos = centre
        + dir * (corner.y * streakLen * 0.5)
        + side * (corner.x * width * 0.5);

    // Match the shared scene illumination so precipitation dims at night and
    // under overcast instead of staying an emissive overlay.
    float daylight = bf_atmo_precip_light_scale(ctx);
    float alphaVar = isSnow ? mix(0.70, 1.15, rndAlpha) : mix(0.55, 1.20, rndAlpha);
    float farFade = 1.0 - (isSnow ? 0.25 : 0.45) * smoothstep(7.0, 17.0, dist);

    outUV = corner;
    outColor = vec4(
        baseColor * daylight,
        baseAlpha * fade * farFade * alphaVar * clamp(0.30 + 0.70 * intensity, 0.0, 1.0));
    outShape = (isSnow || isHail) ? 1.0 : 0.0;
    outViewDepth = -(cam.view * vec4(pos, 1.0)).z;
    gl_Position = cam.viewProjVulkan * vec4(pos, 1.0);
}
