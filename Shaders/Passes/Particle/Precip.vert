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

    // Mode 1: ground splash ripples where rain/sleet lands. Each instance runs a
    // short deterministic cycle at a hashed point around the camera.
    if (pc.mode == 1u) {
        if ((precipType != BF_PRECIP_RAIN && precipType != BF_PRECIP_SLEET &&
             precipType != BF_PRECIP_HAIL) || intensity <= 0.0) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        uint idx = gl_InstanceIndex;
        float rate = precipType == BF_PRECIP_RAIN ? 1.7 :
                     (precipType == BF_PRECIP_HAIL ? 1.4 : 1.15);
        float cycleF = time * rate + precip_unit(idx * 5u + 311u, 0u);
        float cycleIdx = floor(cycleF);
        float phase = fract(cycleF);
        uint spawnSeed = idx * 131u + uint(cycleIdx) * 977u + precipType * 37u;
        float radius = precipType == BF_PRECIP_RAIN ? 9.0 :
                       (precipType == BF_PRECIP_HAIL ? 8.0 : 11.0);
        vec2 offs = vec2(
            (precip_unit(spawnSeed, 1u) - 0.5) * 2.0 * radius,
            (precip_unit(spawnSeed, 2u) - 0.5) * 2.0 * radius);
        vec2 splashXZ = eye.xz + offs;
        vec3 center = vec3(splashXZ.x, bf_weather_ground_height(ctx.data, splashXZ) + 0.02, splashXZ.y);
        if (bf_weather_sheltered(ctx.data, center)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        float mod = clamp(
            intensity * bf_weather_precip_modulation(ctx.data, center.xz, time), 0.0, 1.0);
        float size = mix(0.05, 0.26, phase);
        vec2 corner = PRECIP_CORNERS[gl_VertexIndex % 6u];
        vec3 pos = center + vec3(corner.x * size, 0.0, corner.y * size);
        float dist = length(pos - eye);
        float nearFade = smoothstep(0.8, 2.0, dist);
        float edge = max(abs(offs.x) / radius, abs(offs.y) / radius);
        float edgeFade = 1.0 - smoothstep(0.70, 1.0, edge);
        float lifeFade = smoothstep(0.0, 0.10, phase) * (1.0 - smoothstep(0.72, 1.0, phase));
        float fade = nearFade * edgeFade * lifeFade * clamp(0.35 + 0.65 * mod, 0.0, 1.0);

        vec3 skyAmbient = vec3(ctx.data.skyAmbientR, ctx.data.skyAmbientG, ctx.data.skyAmbientB);
        vec3 sunRad = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
        float lightLum = dot(skyAmbient * 0.55 + sunRad * 0.12, vec3(0.2126, 0.7152, 0.0722));
        float daylight = clamp(lightLum * 0.75, 0.28, 1.35);
        outUV = corner;
        vec3 splashColour = precipType == BF_PRECIP_HAIL
            ? vec3(0.80, 0.88, 0.96)
            : vec3(0.74, 0.82, 0.94);
        outColor = vec4(splashColour * daylight, 0.55 * fade);
        outShape = 2.0 + phase;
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
    float fallSpeed = 9.5;
    float windDrag = 0.65;
    float streakShutter = 0.030;
    float baseSize = 0.014;
    vec3 baseColor = vec3(0.56, 0.68, 0.86);
    float baseAlpha = 0.40;
    if (isSnow) {
        box = vec3(36.0, 24.0, 36.0);
        fallSpeed = 1.35;
        windDrag = 0.90;
        streakShutter = 0.022;
        baseSize = 0.042;
        baseColor = vec3(0.84, 0.90, 1.00);
        baseAlpha = 0.62;
    } else if (isSleet) {
        box = vec3(30.0, 22.0, 30.0);
        fallSpeed = 5.8;
        windDrag = 0.72;
        streakShutter = 0.020;
        baseSize = 0.024;
        baseColor = vec3(0.72, 0.80, 0.92);
        baseAlpha = 0.46;
    } else if (isHail) {
        box = vec3(24.0, 18.0, 24.0);
        fallSpeed = 12.5;
        windDrag = 0.35;
        streakShutter = 0.018;
        baseSize = 0.055;
        baseColor = vec3(0.80, 0.88, 0.96);
        baseAlpha = 0.72;
    }

    uint idx = gl_InstanceIndex;
    uint seed = idx * 3u + precipType * 977u + 17u;
    vec3 rnd = vec3(precip_unit(seed, 0u), precip_unit(seed, 1u), precip_unit(seed, 2u));
    vec3 base = vec3(rnd.x * box.x, rnd.y * box.y, rnd.z * box.z);

    // Near the ground the spawn volume base is raised to the camera's ground
    // plane so precipitation stops at the surface instead of falling through it.
    float cameraGround = bf_weather_ground_height(ctx.data, eye.xz);
    vec3 center = vec3(eye.x, max(eye.y, cameraGround + box.y * 0.5), eye.z);

    // Shared wind at the stream's approximate world cell. Position advects with
    // the mean field through the bounded gust-modulated displacement so gusts do
    // not teleport particles each time they change; the instantaneous gusted wind
    // still drives the fall streak's speed and angle.
    vec2 probeXZ = eye.xz + base.xz - box.xz * 0.5;
    float probeY = center.y + base.y - box.y * 0.5;
    vec3 probePos = vec3(probeXZ.x, probeY, probeXZ.y);
    float fieldGust;
    vec3 field = bf_wind_field_sample(ctx, probeXZ, fieldGust);
    vec2 meanWind = field.xy;
    float meanSpeed = length(meanWind);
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
    vec2 advected = bf_wind_advect(meanWind, time) * shear;
    vec3 velocity = vec3(
        gustedHorizontal.x * windDrag,
        -fallSpeed + gustedVertical * windDrag,
        gustedHorizontal.y * windDrag);
    vec3 p = base + vec3(
        advected.x * windDrag, -fallSpeed * time, advected.y * windDrag);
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
    float fade = nearFade * wrapFade * groundFade;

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

    float width = baseSize * mix(0.75, 1.30, rnd.x);
    float streakLen = max(width * 1.6, speed * streakShutter);
    vec3 centre = world - dir * (streakLen * 0.5);
    vec3 pos = centre
        + dir * (corner.y * streakLen * 0.5)
        + side * (corner.x * width * 0.5);

    // Match the sky daylight so precipitation dims at night / overcast.
    vec3 skyAmbient = vec3(ctx.data.skyAmbientR, ctx.data.skyAmbientG, ctx.data.skyAmbientB);
    vec3 sunRad = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    float lightLum = dot(skyAmbient * 0.55 + sunRad * 0.12, vec3(0.2126, 0.7152, 0.0722));
    float daylight = clamp(lightLum * 0.75, 0.28, 1.35);

    outUV = corner;
    outColor = vec4(baseColor * daylight, baseAlpha * fade * clamp(0.55 + 0.45 * intensity, 0.0, 1.0));
    outShape = (isSnow || isHail) ? 1.0 : 0.0;
    outViewDepth = -(cam.view * vec4(pos, 1.0)).z;
    gl_Position = cam.viewProjVulkan * vec4(pos, 1.0);
}
