#ifndef BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL
#define BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL

// Stateless GPU foliage wind. Branch transforms are evaluated directly from the
// baked per-vertex wind payload (pivot + branch/trunk/droop weights + phase),
// the world wind-field grid (rebuilt with the 12-hour macro wind) and time.
// No simulation state is stored between frames; the same function runs in the
// main shading vertex path and the shadow pass so casters and receivers agree.

vec3 bf_wind_field_sample(FrameContextBuffer ctx, vec2 worldXZ, out float gust) {
    gust = 1.0;
    vec2 fallback = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
    if (ctx.data.windFieldValid == 0u || !BF_BUFFER_PRESENT(ctx.data.windFieldBufferAddr)) {
        return vec3(fallback, 1.0);
    }
    uint size = ctx.data.windFieldSize;
    if (size == 0u) return vec3(fallback, 1.0);
    vec2 cell = (worldXZ - vec2(ctx.data.windFieldOriginX, ctx.data.windFieldOriginZ)) /
        max(ctx.data.windFieldCellSize, 0.001);
    float fsize = float(size);
    if (cell.x < 0.0 || cell.y < 0.0 || cell.x > fsize || cell.y > fsize) {
        return vec3(fallback, 1.0);
    }
    vec2 tc = cell - 0.5;
    ivec2 i0 = ivec2(floor(tc));
    vec2 f = fract(tc);
    int n = int(size);
    WindFieldBuffer field = ctx.data.windFieldBufferAddr;
    int x0 = clamp(i0.x, 0, n - 1);
    int y0 = clamp(i0.y, 0, n - 1);
    int x1 = clamp(i0.x + 1, 0, n - 1);
    int y1 = clamp(i0.y + 1, 0, n - 1);
    vec4 c00 = field.data[y0 * n + x0];
    vec4 c10 = field.data[y0 * n + x1];
    vec4 c01 = field.data[y1 * n + x0];
    vec4 c11 = field.data[y1 * n + x1];
    vec4 c = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    gust = max(c.z, 0.05);
    return vec3(c.x, c.y, gust);
}

void bf_apply_foliage_wind(
    FrameContextBuffer ctxRef,
    GpuModelAddresses addrs,
    mat4 transform,
    mat4 modelMat,
    uint realVertexIndex,
    inout vec3 worldPos,
    inout vec3 worldNormal
) {
    // windFlags bit 1 = BMODEL_WIND_FLAG_MATERIAL. Non-foliage models skip here.
    if ((addrs.windFlags & 2u) == 0u) return;
    if (!BF_BUFFER_PRESENT(addrs.vertexWind)) return;

    GpuVertexWind vw = addrs.vertexWind.data[realVertexIndex];
    uint packed = vw.packed;
    float branch = float(packed & 0xFFu) / 255.0;
    float trunk = float((packed >> 8) & 0xFFu) / 255.0;
    float droopWeight = float((packed >> 16) & 0xFFu) / 255.0;
    float phase = float((packed >> 24) & 0xFFu) / 255.0;
    if (branch + trunk + droopWeight <= 0.0005) return;

    vec3 pivotWorld = (transform * modelMat * vec4(vw.pivot, 1.0)).xyz;
    float gust;
    vec3 field = bf_wind_field_sample(ctxRef, pivotWorld.xz, gust);
    float windSpeed = length(field.xy);
    if (windSpeed < 0.02) return;
    vec2 windDir = field.xy / windSpeed;

    float strength = clamp(addrs.windParams0.x, 0.0, 2.0);
    float speed = max(addrs.windParams0.y, 0.05);
    float rolling = clamp(addrs.windParams0.z, 0.0, 2.0);
    float amplitude = max(addrs.windParams0.w, 0.0);
    float droopParam = clamp(addrs.windParams1.x, 0.0, 2.0);
    float modelPhase = addrs.windParams1.y;
    float time = ctxRef.data.terrainTime;

    // Metres/second mapped to a gentle sway multiplier; calm stays calm.
    float flow = clamp(windSpeed / 10.0, 0.08, 2.6) * gust;
    float phaseTotal = phase * 6.28318530718 + modelPhase;
    float wave = sin(time * speed * 1.7 + phaseTotal + pivotWorld.x * 0.07 + pivotWorld.z * 0.05);
    float wave2 = sin(time * speed * 3.1 + phaseTotal * 1.7 + pivotWorld.y * 0.11) * rolling;

    float bend = amplitude * strength * flow * 2.5;
    vec3 lever = worldPos - pivotWorld;
    float leverLen = min(length(lever), 6.0);
    vec3 windDir3 = vec3(windDir.x, 0.0, windDir.y);

    // Branch/leaf sway rotates around the branch attachment; leaves (branch=1)
    // ride the full lever, inner branch sections proportionally less.
    float sway = bend * min(leverLen, 4.5) * (0.72 + 0.28 * wave + 0.16 * wave2);
    worldPos += windDir3 * (branch * sway);

    // Trunk sway rises quadratically with height above the root pivot.
    float trunkLever = max(worldPos.y - pivotWorld.y, 0.0);
    worldPos += windDir3 * (trunk * bend * 0.35 * min(trunkLever, 12.0) * (0.8 + 0.2 * wave));

    // High-frequency leaf flutter perpendicular to the wind.
    float flutter = sin(time * speed * 6.3 + phase * 37.0) * amplitude * strength * flow * 0.12;
    vec3 side = vec3(-windDir.y, 0.0, windDir.x);
    worldPos += side * (flutter * (branch + droopWeight * 0.5));
    worldPos.y += sin(time * speed * 4.7 + phaseTotal * 2.3) * flutter * 0.8 * branch;

    // Gravity sag: willow and heavy canopies bend their tips below the branch
    // line (the same droop weight the leaf cards and branches carry).
    float droopAmount = droopWeight * droopParam * amplitude * (0.8 + 0.6 * strength) *
        min(leverLen, 4.0) * 0.45 * (0.75 + 0.25 * sin(time * speed * 0.9 + phaseTotal));
    worldPos.y -= droopAmount;

    // Small normal tilt approximates the branch rotation for shading.
    float tilt = clamp(bend * branch * 0.6, 0.0, 0.35);
    worldNormal = normalize(worldNormal + windDir3 * (tilt * (0.5 + 0.5 * wave)));
}

#endif
