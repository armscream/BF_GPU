#ifndef BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL
#define BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL

// Stateless GPU foliage wind. Branch transforms are evaluated directly from the
// baked per-vertex wind payload (pivot + branch/trunk/droop weights + phase),
// the shared world wind field (Common/Wind.glsl) and time. No simulation state
// is stored between frames; the same function runs in the main shading vertex
// path and the shadow pass so casters and receivers agree.

#include "Wind.glsl"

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
    // 0..1 wind-detail weight: 1 near the camera, 0 for distant/detail-free
    // shadow LODs. Fades flutter, droop and per-branch variation while keeping
    // the coherent trunk/branch sway.
    float windDetail,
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
    float detail = clamp(windDetail, 0.0, 1.0);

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
    float time = ctxRef.data.weatherTime;

    // Metres/second mapped to a gentle sway multiplier; calm stays calm.
    float baseFlow = clamp(windSpeed / 10.0, 0.08, 2.6);
    // Relative to the default calm setup (strength 0.5, flow 1.2): drives the
    // calm<->storm blend and the animation tempo.
    float energy = strength * baseFlow;
    float coherence = smoothstep(0.5, 1.4, energy);
    float windRate = pow(max(energy / 0.6, 1.0), 0.6);

    // Shared temporal gust train seeded per plant instance (keeps the per-plant
    // phase while using the same wind function as clouds and precipitation).
    vec3 originWorld = (transform * modelMat * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    float gustTime = time * windRate;
    float gustTotal = bf_wind_gust(gust, originWorld, gustTime, floatBitsToInt(modelPhase * 57.0), coherence);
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
    float variation = max(leverOuter, distantOuter) * branch * detail;
    // Far from the camera every branch collapses onto the shared model phase:
    // the whole tree sways as one instead of each limb running its own wave.
    float trunkCoherence = max(coherence * 0.92, 1.0 - detail);
    float branchCoherence = mix(1.0, coherence * (0.88 - 0.72 * variation), detail);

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
    float flutter = flutterWave * amplitude * strength * flow * 0.12 * (1.0 + 1.6 * variation) * detail;
    vec3 side = vec3(-windDir.y, 0.0, windDir.x);
    worldPos += side * (flutter * (branch + droopWeight * 0.5));
    worldPos.y += sin(t * speed * 4.7 + mix(localPhase * 2.3, modelPhase * 2.3, branchCoherence)) *
        flutter * 0.8 * branch;

    // Gravity sag: willow and heavy canopies bend their tips below the branch
    // line (the same droop weight the leaf cards and branches carry).
    float droopAmount = droopWeight * droopParam * amplitude * (0.8 + 0.6 * strength) *
        min(leverLen, 4.0) * 0.45 * (0.75 + 0.25 * sin(t * speed * 0.9 + branchPhase)) * detail;
    worldPos.y -= droopAmount;

    // Small normal tilt approximates the branch rotation for shading.
    float tilt = clamp(softBend * branch * 0.6, 0.0, 0.35);
    worldNormal = normalize(worldNormal + windDir3 * (tilt * (0.5 + 0.5 * branchWave)));
}

#endif
