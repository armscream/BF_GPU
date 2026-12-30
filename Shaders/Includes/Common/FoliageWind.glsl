#ifndef BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL
#define BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL

// Stateless GPU foliage wind. Branch transforms are evaluated directly from the
// baked per-vertex wind payload (pivot + branch/trunk/droop weights + phase +
// geodesic distance), the shared world wind field (Common/Wind.glsl) and time.
// No simulation state is stored between frames; the same function runs in the
// main shading vertex path and the shadow pass so casters and receivers agree.

#include "Wind.glsl"

// Runtime bend response scale for the authored 0..1 amplitude slider. The
// default amplitude is deliberately low (0.08); without this scale the whole
// tree barely moves and distal leaf flutter is sub-millimetre.
const float BF_FOLIAGE_BEND_SCALE = 2.5;
const float BF_FOLIAGE_FLUTTER_SCALE = 4.0;
const float BF_FOLIAGE_FLUTTER_MAX = 0.35;

float bf_foliage_limb_angle(vec3 pivotWorld) {
    // Same hash for every vertex in one top-level limb, so parent/child/leaf
    // attachments share the rotated bend direction and stay joined.
    float h = sin(dot(pivotWorld.xz, vec2(12.9898, 78.233))) * 43758.5453;
    return (fract(h) - 0.5) * 0.8;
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
    uint instanceWindExtra,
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
    uint extra = 0u;
    uint pad0 = 0u;
    uint pad1 = 0u;
    uint pad2 = 0u;
    bool hasVertexPayload = false;
    vec3 pivotModel;
    if (hasMeshInstance && (instanceWindPacked & 0x00FFFFFFu) != 0u) {
        pivotModel = instanceWindPivot;
        packed = instanceWindPacked;
        extra = instanceWindExtra;
    } else {
        if (!BF_BUFFER_PRESENT(addrs.vertexWind)) return;
        GpuVertexWind vw = addrs.vertexWind.data[realVertexIndex];
        pivotModel = hasMeshInstance ? (meshInstanceMat * vec4(vw.pivot, 1.0)).xyz : vw.pivot;
        packed = vw.packed;
        extra = vw.extra;
        pad0 = vw.pad0;
        pad1 = vw.pad1;
        pad2 = vw.pad2;
        hasVertexPayload = true;
    }
    // branch = 0..1 geodesic progress from the top-level limb root (continuous
    // across parent/child attachments); trunk = height-based plant sway weight;
    // phase is constant per limb.
    float branch = float(packed & 0xFFu) / 255.0;
    float trunk = float((packed >> 8) & 0xFFu) / 255.0;
    float droopWeight = float((packed >> 16) & 0xFFu) / 255.0;
    float phaseBits = float((packed >> 24) & 0xFFu) / 255.0;
    if (branch + trunk + droopWeight <= 0.0005) return;
    float detail = clamp(windDetail, 0.0, 1.0);

    vec3 originWorld = (transform * modelMat * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 pivotWorld = (transform * modelMat * vec4(pivotModel, 1.0)).xyz;

    float strength = clamp(addrs.windParams0.x, 0.0, 2.0);
    float speed = max(addrs.windParams0.y, 0.05);
    float rolling = clamp(addrs.windParams0.z, 0.0, 2.0);
    float amplitude = max(addrs.windParams0.w, 0.0);
    float droopParam = clamp(addrs.windParams1.x, 0.0, 2.0);
    float modelPhase = addrs.windParams1.y;
    // Base stiffness (0..1): raises the bend ramp at the trunk/branch base so
    // the lower tree stays rigid. It does not collapse limb phases, so branches
    // and leaves keep their independent movement and rustle.
    float stiffness = clamp(addrs.windParams1.z, 0.0, 1.0);
    float time = ctxRef.data.weatherTime;

    // Plant-level wind: shared by every vertex so trunk lean and the branch
    // roots attached to it move together without gaps.
    float plantGust;
    vec3 plantField = bf_wind_field_sample(ctxRef, originWorld.xz, plantGust);
    float plantSpeedField = length(plantField.xy);
    if (plantSpeedField < 0.02) return;
    vec2 plantDir = plantField.xy / plantSpeedField;
    float plantBaseFlow = clamp(plantSpeedField / 10.0, 0.08, 2.6);
    float plantEnergy = strength * plantBaseFlow;
    float plantCoherence = smoothstep(0.5, 1.4, plantEnergy);
    float plantWindRate = pow(max(plantEnergy / 0.6, 1.0), 0.6);
    float plantGustTotal = bf_wind_gust(
        plantGust, originWorld, time * plantWindRate, floatBitsToInt(modelPhase * 57.0), plantCoherence);
    float plantFlow = plantBaseFlow * plantGustTotal;
    float plantSoftBend = tanh(amplitude * strength * plantFlow * 2.5 * BF_FOLIAGE_BEND_SCALE);
    vec3 plantDir3 = vec3(plantDir.x, 0.0, plantDir.y);

    // Limb-level wind: sampled once at the limb base, constant along the limb
    // (so it bends as one curve) but independent between limbs. Trunk/root
    // vertices skip the second sample and reuse the plant values.
    vec2 limbDir = plantDir;
    float limbCoherence = plantCoherence;
    float limbWindRate = plantWindRate;
    float limbGustTotal = plantGustTotal;
    float limbFlow = plantFlow;
    float limbSoftBend = plantSoftBend;
    if (branch > 0.0005) {
        float limbGust;
        vec3 limbField = bf_wind_field_sample(ctxRef, pivotWorld.xz, limbGust);
        float limbSpeedField = length(limbField.xy);
        if (limbSpeedField >= 0.02) limbDir = limbField.xy / limbSpeedField;
        float limbSpeed = max(limbSpeedField, 0.02);
        float limbBaseFlow = clamp(limbSpeed / 10.0, 0.08, 2.6);
        float limbEnergy = strength * limbBaseFlow;
        limbCoherence = smoothstep(0.5, 1.4, limbEnergy);
        limbWindRate = pow(max(limbEnergy / 0.6, 1.0), 0.6);
        limbGustTotal = bf_wind_gust(
            limbGust, pivotWorld, time * limbWindRate, floatBitsToInt(modelPhase * 57.0), limbCoherence);
        limbFlow = limbBaseFlow * limbGustTotal;
        limbSoftBend = tanh(amplitude * strength * limbFlow * 2.5 * BF_FOLIAGE_BEND_SCALE);
    }
    vec3 limbDir3 = vec3(limbDir.x, 0.0, limbDir.y);

    vec3 lever = worldPos - pivotWorld;
    float leverLen = min(length(lever), 6.0);
    // Geodesic distance from the limb root (extra bits 17..31, millimetres).
    // Every vertex attached to the same socket shares this coordinate, so
    // parent, child branches and leaf cards evaluate the same displacement.
    // Legacy payloads without the field fall back to the Euclidean lever.
    float leverDist = leverLen;
    uint distBits = (extra >> 17) & 0x3FFFu;
    if (distBits != 0u) leverDist = float(distBits) * 0.002;

    // Local branch-chain sway coefficients (pad0: primary C,S; pad2: secondary
    // C,S; both int16 /1024) and leaf distal reach in metres (pad1 f32 bits).
    // Extra bit 31 marks payloads that carry them.
    bool hasLocal = hasVertexPayload && (extra & 0x80000000u) != 0u;
    float localC = 0.0;
    float localS = 0.0;
    float localC2 = 0.0;
    float localS2 = 0.0;
    float leafLocal = 1.0;
    if (hasLocal) {
        int lc = int(pad0 & 0xFFFFu);
        int ls = int((pad0 >> 16) & 0xFFFFu);
        int lc2 = int(pad2 & 0xFFFFu);
        int ls2 = int((pad2 >> 16) & 0xFFFFu);
        if (lc >= 32768) lc -= 65536;
        if (ls >= 32768) ls -= 65536;
        if (lc2 >= 32768) lc2 -= 65536;
        if (ls2 >= 32768) ls2 -= 65536;
        localC = float(lc) / 1024.0;
        localS = float(ls) / 1024.0;
        localC2 = float(lc2) / 1024.0;
        localS2 = float(ls2) / 1024.0;
        leafLocal = uintBitsToFloat(pad1);
    }

    // An independent flutter phase per leaf card / anchor. Baked vertex and
    // instance payloads carry it in extra bits 9..16 with the leaf-card flag
    // in bit 8; legacy payloads fall back to a stable spatial hash.
    float leafPhase = fract(sin(dot(worldPos, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
    float flutterWeight = branch + droopWeight * 0.5;
    if (extra != 0u && extra != 255u) {
        leafPhase = float((extra >> 9) & 0xFFu) / 255.0;
        if (hasLocal) {
            // Leaf reach is baked in metres from the pinned anchor (0) to the
            // distal edge, so flutter scales with leaf/card size; branch tubes
            // stay smooth (handled by the local oscillation).
            flutterWeight = (extra & 256u) != 0u ? leafLocal : 0.0;
        } else if ((extra & 256u) == 0u) {
            flutterWeight = 0.0;
        } else {
            flutterWeight = 0.35;
        }
    }

    float localPhase = phaseBits * 6.28318530718 + modelPhase;
    float spatialPhase = pivotWorld.x * 0.07 + pivotWorld.z * 0.05;
    float spatialHeight = pivotWorld.y * 0.11;
    float plantSpatial = originWorld.x * 0.07 + originWorld.z * 0.05;
    float t = time * limbWindRate;
    float tPlant = time * plantWindRate;

    float leverOuter = smoothstep(0.15, 0.9, leverDist);
    float variation = leverOuter * branch * detail;

    // Calm air keeps each limb on its own phase; as wind energy rises the
    // structure converges on the shared model phase while the outer canopy
    // keeps residual variation, extra travel and a louder overshoot wave.
    // Keep a large share of each limb's own phase even in strong wind so the
    // canopy never collapses back into one synchronized sway.
    float branchCoherence = mix(1.0, limbCoherence * (0.88 - 0.72 * variation), detail);
    branchCoherence = min(branchCoherence, 0.55);
    float branchPhase = mix(localPhase, modelPhase, branchCoherence);
    float branchSpatial = mix(1.0, 0.45, branchCoherence);

    // Stiffness raises the ramp power: the limb root barely moves (progress 0
    // keeps it pinned to the trunk/parent) and the bend grows smoothly toward
    // the tip.
    float branchRamp = pow(max(branch, 0.0), 1.0 + 1.5 * stiffness);
    float branchWave = 0.0;
    if (hasLocal) {
        // Hierarchical per-branch sway. Coefficients already contain every
        // ancestor's attachment value, and every limb shares the same wind
        // direction, bend factor and phase clock. The displacement is linear
        // in the coefficient pair, so a child branch / leaf base inherits the
        // exact parent displacement at its attachment while its own phase
        // grows distal to the base. Keep this expression strictly linear in
        // (C, S) and phase-independent outside those coefficients, otherwise
        // parent and child no longer agree at the socket and the limb detaches.
        float localTheta = t * speed * 1.7 + modelPhase;
        float localTheta2 = t * speed * 3.1 + modelPhase * 1.7;
        float localSway = localC * sin(localTheta) + localS * cos(localTheta);
        float localSway2 = localC2 * sin(localTheta2) + localS2 * cos(localTheta2);
        float limbAngle = bf_foliage_limb_angle(pivotWorld);
        float lca = cos(limbAngle);
        float lsa = sin(limbAngle);
        vec3 localDir = vec3(
            limbDir3.x * lca - limbDir3.z * lsa,
            0.0,
            limbDir3.x * lsa + limbDir3.z * lca
        );
        vec3 localSide = vec3(-localDir.z, 0.0, localDir.x);
        branchWave = localSway + localSway2 * 0.55;
        worldPos += localDir * (limbSoftBend * (localSway + localSway2 * 0.55));
        worldPos += localSide * (limbSoftBend * localSway2 * 0.45);
    } else {
        // Legacy payloads without local coefficients keep the limb field, but
        // each limb rotates its own bend direction and keeps its own phase.
        float pivotSeedPhase = fract(sin(dot(pivotWorld.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
        float legacyAngle = (localPhase - modelPhase) * 0.35 + pivotSeedPhase * 0.5 + spatialPhase;
        float legacyPhase = branchPhase + pivotSeedPhase * (1.0 - branchCoherence);
        float ca = cos(legacyAngle);
        float sa = sin(legacyAngle);
        vec3 legacyDir = vec3(
            limbDir3.x * ca - limbDir3.z * sa,
            0.0,
            limbDir3.x * sa + limbDir3.z * ca
        );
        vec3 legacySide = vec3(-legacyDir.z, 0.0, legacyDir.x);
        branchWave = sin(t * speed * 1.7 + legacyPhase + spatialPhase * branchSpatial);
        float branchWave2 = sin(
            t * speed * 3.1 + legacyPhase * 1.7 + spatialHeight * branchSpatial) * rolling;
        float stormWave = (0.11 + 0.08 * variation) * branchWave + 0.04 * branchWave2;
        float stormEnvelope = (1.0 + stormWave) * (0.92 + 0.08 * min(limbGustTotal, 1.8));
        float calmEnvelope = 0.72 + 0.28 * branchWave + 0.16 * branchWave2;
        float envelope = mix(calmEnvelope, stormEnvelope, limbCoherence);
        float travel = 1.0 + 0.5 * variation;
        float whipWave = sin(t * speed * 2.9 + legacyPhase * 2.1 + spatialPhase * branchSpatial);
        float swayFactor = limbSoftBend * (travel * envelope + variation * whipWave * 0.35);
        swayFactor = 1.5 * tanh(swayFactor / 1.5);
        float legSway = branchRamp * swayFactor * min(leverDist, 4.5);
        worldPos += legacyDir * legSway;
        worldPos += legacySide * (legSway * 0.40 * whipWave);
    }

    // Trunk sway is a pure function of height above the plant root and uses the
    // shared plant wind, so trunk-mounted branches/leaves stay attached while
    // bending. One plant phase keeps the trunk a single smooth curve.
    float trunkRamp = pow(max(trunk, 0.0), 1.0 + stiffness);
    float trunkLever = max(worldPos.y - originWorld.y, 0.0);
    float trunkWave = sin(tPlant * speed * 1.7 + modelPhase +
        plantSpatial * mix(1.0, 0.15, plantCoherence));
    float trunkEnvelope = mix(0.8 + 0.2 * trunkWave, 1.0 + 0.12 * trunkWave, plantCoherence);
    worldPos += plantDir3 * (trunkRamp * plantSoftBend * 0.35 * trunkEnvelope * min(trunkLever, 12.0));

    // High-frequency leaf flutter perpendicular to the wind; leaf cards keep
    // an independent per-anchor phase so the canopy rustles while staying
    // structurally attached to its limb.
    float flutterConverge = limbCoherence * (0.55 - 0.40 * variation);
    float flutterPhase = mix(leafPhase * 37.0, modelPhase * 37.0, flutterConverge);
    float flutterFreq = 1.0 + 0.35 * variation;
    float flutterWave = sin(t * speed * 6.3 * flutterFreq + flutterPhase) +
        0.5 * variation * sin(t * speed * 9.7 * flutterFreq + leafPhase * 61.0 + modelPhase * 1.3);
    float flutter = tanh(
        flutterWave * amplitude * strength * limbFlow * BF_FOLIAGE_FLUTTER_SCALE *
        (1.0 + 1.6 * variation) * detail) * BF_FOLIAGE_FLUTTER_MAX * flutterWeight;
    vec3 side = vec3(-limbDir.y, 0.0, limbDir.x);
    worldPos += side * flutter;
    worldPos.y += sin(t * speed * 4.7 + mix(leafPhase * 2.3, modelPhase * 2.3, branchCoherence)) *
        flutter * 0.8;

    // Gravity sag: willow and heavy canopies bend their tips below the branch
    // line (the same droop weight the leaf cards and branches carry).
    float droopAmount = droopWeight * droopParam * amplitude * (0.8 + 0.6 * strength) *
        min(leverDist, 4.0) * 0.45 * (0.75 + 0.25 * sin(t * speed * 0.9 + branchPhase)) * detail;
    worldPos.y -= droopAmount;

    // Branches and leaves never animate below the trunk root / ground plane.
    // Roots and trunk bark have no branch/droop/leaf flags and stay untouched.
    if (branch > 0.0005 || droopWeight > 0.0005 || (extra & 256u) != 0u) {
        worldPos.y = max(worldPos.y, originWorld.y);
    }

    // Small normal tilt approximates the branch rotation for shading.
    float tilt = clamp(limbSoftBend * branchRamp * 0.6, 0.0, 0.35);
    worldNormal = normalize(worldNormal + limbDir3 * (tilt * (0.5 + 0.5 * branchWave)));
}

#endif
