#ifndef BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL
#define BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL

// Stateless GPU foliage wind. Branch transforms are evaluated directly from the
// baked per-vertex wind payload (pivot + branch/trunk/droop weights + phase),
// the world wind-field grid (rebuilt with the 12-hour macro wind) and time.
// No simulation state is stored between frames; the same function runs in the
// main shading vertex path and the shadow pass so casters and receivers agree.

float bf_foliage_hash1(int n) {
    uint x = uint(n);
    x *= 1597334677u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0xFFFFu) / 65535.0;
}

float bf_foliage_noise1(float x, int seed) {
    float fl = floor(x);
    int i = int(fl);
    float f = x - fl;
    float u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(bf_foliage_hash1(i + seed), bf_foliage_hash1(i + 1 + seed), u);
}

float bf_foliage_smoother01(float t) {
    t = clamp(t, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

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
    bool hasMeshInstance,
    mat4 meshInstanceMat,
    vec3 instanceWindPivot,
    uint instanceWindPacked,
    inout vec3 worldPos,
    inout vec3 worldNormal
) {
    // windFlags bit 1 = BMODEL_WIND_FLAG_MATERIAL. Non-foliage models skip here.
    if ((addrs.windFlags & 2u) == 0u) return;

    // Modular base meshes are shared across sockets, so they carry one wind
    // pivot/weight set per mesh instance instead of per vertex. Procedural
    // slots in the same model keep the per-vertex payload.
    uint packed;
    vec3 pivotModel;
    if (hasMeshInstance && (instanceWindPacked & 0x00FFFFFFu) != 0u) {
        pivotModel = instanceWindPivot;
        packed = instanceWindPacked;
    } else {
        if (!BF_BUFFER_PRESENT(addrs.vertexWind)) return;
        GpuVertexWind vw = addrs.vertexWind.data[realVertexIndex];
        pivotModel = hasMeshInstance ? (meshInstanceMat * vec4(vw.pivot, 1.0)).xyz : vw.pivot;
        packed = vw.packed;
    }
    float branch = float(packed & 0xFFu) / 255.0;
    float trunk = float((packed >> 8) & 0xFFu) / 255.0;
    float droopWeight = float((packed >> 16) & 0xFFu) / 255.0;
    float phase = float((packed >> 24) & 0xFFu) / 255.0;
    if (branch + trunk + droopWeight <= 0.0005) return;

    vec3 pivotWorld = (transform * modelMat * vec4(pivotModel, 1.0)).xyz;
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
    float baseFlow = clamp(windSpeed / 10.0, 0.08, 2.6);
    // Relative to the default calm setup (strength 0.5, flow 1.2): drives the
    // calm<->storm blend and the animation tempo.
    float energy = strength * baseFlow;
    float coherence = smoothstep(0.5, 1.4, energy);
    float windRate = pow(max(energy / 0.6, 1.0), 0.6);

    // Stateless gust pulses seeded per plant instance: a slow breath, fast
    // variation and a random train of gust fronts. Each front attacks quickly
    // and relaxes quicker; the floor stops very strong wind from relaxing.
    vec3 originWorld = (transform * modelMat * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    int gustSeed = floatBitsToInt(originWorld.x) ^ floatBitsToInt(originWorld.z) ^
        floatBitsToInt(modelPhase * 57.0);
    float gustTime = time * windRate;
    float slowGust = bf_foliage_noise1(gustTime * 0.35, gustSeed);
    float fastGust = bf_foliage_noise1(gustTime * 1.9, gustSeed + 1009);
    float slotCoord = gustTime * 0.6 + slowGust * 0.5;
    float slotIndex = floor(slotCoord);
    float slotPhase = slotCoord - slotIndex;
    float slotRand = bf_foliage_hash1(int(slotIndex) + gustSeed + 211);
    float slotAmp = 0.2 + 0.8 * slotRand;
    float attackT = bf_foliage_smoother01(slotPhase / 0.10);
    float releaseT = 1.0 - bf_foliage_smoother01((slotPhase - 0.10) / 0.08);
    float gustPulse = attackT * releaseT * slotAmp;
    float temporalGust = 0.75 + 0.30 * slowGust +
        0.95 * gustPulse * (0.6 + 0.4 * fastGust) + 0.12 * (fastGust - 0.5);
    float gustFloor = mix(0.25, 0.75, coherence);
    float gustTotal = max(gust * temporalGust, gustFloor);
    float flow = baseFlow * gustTotal;

    float bend = amplitude * strength * flow * 2.5;
    // Soft saturation keeps strong wind at a believable downwind lean while
    // gusts still modulate it, instead of shearing the mesh.
    float softBend = tanh(bend);

    // Calm air keeps every branch/trunk segment on its own baked phase and
    // pivot offset, giving the small asynchronous idle sway. As wind energy
    // rises the structure converges on the shared model phase while the outer
    // canopy keeps residual variation: the trunk stays almost uniform, branches
    // are mostly coherent near their hinge, and branch tips/leaves keep their
    // own phase for a realistic whip and rustle.
    vec3 lever = worldPos - pivotWorld;
    float leverLen = min(length(lever), 6.0);
    vec3 windDir3 = vec3(windDir.x, 0.0, windDir.y);

    float localPhase = phase * 6.28318530718 + modelPhase;
    float spatialPhase = pivotWorld.x * 0.07 + pivotWorld.z * 0.05;
    float spatialHeight = pivotWorld.y * 0.11;
    float t = time * windRate;

    float leverOuter = smoothstep(0.15, 0.9, leverLen);
    float rootDist = length(worldPos - originWorld);
    float distantOuter = smoothstep(1.0, 3.5, rootDist);
    float variation = max(leverOuter, distantOuter) * branch;
    float trunkCoherence = coherence * 0.92;
    float branchCoherence = coherence * (0.88 - 0.72 * variation);

    float trunkPhase = mix(localPhase, modelPhase, trunkCoherence);
    float trunkWave = sin(t * speed * 1.7 + trunkPhase +
        spatialPhase * mix(1.0, 0.15, trunkCoherence));

    float branchPhase = mix(localPhase, modelPhase, branchCoherence);
    float branchSpatial = mix(1.0, 0.30, branchCoherence);
    float branchWave = sin(t * speed * 1.7 + branchPhase + spatialPhase * branchSpatial);
    float branchWave2 = sin(t * speed * 3.1 + branchPhase * 1.7 +
        spatialHeight * branchSpatial) * rolling;

    // Branch/leaf sway rotates around the branch attachment; leaves (branch=1)
    // ride the full lever, inner branch sections proportionally less. Strong
    // wind biases the envelope downwind with a high floor so limbs never swing
    // back upwind or fully relax between gusts; outer branches and leaves get
    // extra travel and a louder overshoot wave.
    float stormWave = (0.11 + 0.08 * variation) * branchWave + 0.04 * branchWave2;
    float stormEnvelope = (1.0 + stormWave) * (0.92 + 0.08 * min(gustTotal, 1.8));
    float envelope = mix(
        0.72 + 0.28 * branchWave + 0.16 * branchWave2, stormEnvelope, coherence);
    float travel = 1.0 + 0.5 * variation;
    float whipWave = sin(t * speed * 2.9 + branchPhase * 2.1 + spatialPhase * branchSpatial);
    float swayFactor = softBend * (travel * envelope + variation * whipWave * 0.35);
    swayFactor = 1.5 * tanh(swayFactor / 1.5);
    worldPos += windDir3 * (branch * swayFactor * min(leverLen, 4.5));

    // Trunk sway rises quadratically with height above the root pivot.
    float trunkLever = max(worldPos.y - pivotWorld.y, 0.0);
    float trunkEnvelope = mix(0.8 + 0.2 * trunkWave, 1.0 + 0.12 * trunkWave, coherence);
    worldPos += windDir3 * (trunk * softBend * 0.35 * trunkEnvelope * min(trunkLever, 12.0));

    // High-frequency leaf flutter perpendicular to the wind; outer branches
    // and leaves flutter more violently and keep their own phase in strong wind.
    float flutterConverge = coherence * (0.55 - 0.40 * variation);
    float flutterPhase = mix(phase * 37.0, modelPhase * 37.0, flutterConverge);
    float flutterFreq = 1.0 + 0.35 * variation;
    float flutterWave = sin(t * speed * 6.3 * flutterFreq + flutterPhase) +
        0.5 * variation * sin(t * speed * 9.7 * flutterFreq + phase * 61.0 + modelPhase * 1.3);
    float flutter = flutterWave * amplitude * strength * flow * 0.12 * (1.0 + 1.6 * variation);
    vec3 side = vec3(-windDir.y, 0.0, windDir.x);
    worldPos += side * (flutter * (branch + droopWeight * 0.5));
    worldPos.y += sin(t * speed * 4.7 + mix(localPhase * 2.3, modelPhase * 2.3, branchCoherence)) *
        flutter * 0.8 * branch;

    // Gravity sag: willow and heavy canopies bend their tips below the branch
    // line (the same droop weight the leaf cards and branches carry).
    float droopAmount = droopWeight * droopParam * amplitude * (0.8 + 0.6 * strength) *
        min(leverLen, 4.0) * 0.45 * (0.75 + 0.25 * sin(t * speed * 0.9 + branchPhase));
    worldPos.y -= droopAmount;

    // Small normal tilt approximates the branch rotation for shading.
    float tilt = clamp(softBend * branch * 0.6, 0.0, 0.35);
    worldNormal = normalize(worldNormal + windDir3 * (tilt * (0.5 + 0.5 * branchWave)));
}

#endif
