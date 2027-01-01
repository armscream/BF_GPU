#ifndef BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL
#define BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_GLSL

// Stateless GPU foliage wind. Branch transforms are evaluated directly from the
// baked per-vertex wind payload (pivot + branch/trunk/droop weights + phase +
// geodesic distance), the shared world wind field (Common/Wind.glsl) and time.
// No simulation state is stored between frames; the same function runs in the
// main shading vertex path and the shadow pass so casters and receivers agree.

#include "Wind.glsl"
#include "FoliageWindPlant.glsl"

// Runtime bend response scale for the authored 0..1 amplitude slider. The
// default amplitude is deliberately low (0.08); without this scale the whole
// tree barely moves and distal leaf flutter is sub-millimetre.
const float BF_FOLIAGE_BEND_SCALE = 2.5;
const float BF_FOLIAGE_FLUTTER_SCALE = 5.5;
const float BF_FOLIAGE_FLUTTER_MAX = 0.35;
// High-frequency leaf/limb motion whose screen-space amplitude is below the
// pixel grid is indistinct under a spatial AA path and reads as boiling edges.
// Fade it out between these bounds (pixels) so visible motion stays full.
const float BF_FOLIAGE_MOTION_MIN_PX = 0.35;
const float BF_FOLIAGE_MOTION_FULL_PX = 2.5;

// Stateless 3-channel spatial hash for per-plant / per-limb variation. The
// input position is constant for a plant or a top-level limb pivot, so every
// vertex of that plant/limb gets the same values and inherited branch
// coefficients stay attached. No storage reads or simulation state.
vec3 bf_foliage_spatial_hash(vec3 p, uint salt) {
    uint h = (floatBitsToUint(p.x) * 0x9E3779B1u) ^
             (floatBitsToUint(p.y) * 0xC2B2AE35u) ^
             (floatBitsToUint(p.z) * 0x85EBCA77u) ^ salt;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return vec3(
        float(h & 0x3FFu),
        float((h >> 10) & 0x3FFu),
        float((h >> 20) & 0x3FFu)
    ) / 1023.0;
}

// Pixels per metre at worldPos for the active camera. Returns 0 when the
// camera is unavailable so callers keep full motion instead of freezing wind.
float bf_foliage_pixels_per_metre(FrameContextBuffer ctx, vec3 worldPos) {
    uint camDense = ctx.data.activeCameraDense;
    if (camDense == INVALID_INDEX || ctx.data.screenHeight <= 0.0) return 0.0;
    // Read only the projection/view fields instead of copying the 432-byte
    // CameraComponent into registers on every vertex.
    CameraPool camBuf = ctx.data.cameraBufferAddr;
    float focal = abs((camBuf).data[camDense].projVulkan[1][1]) * 0.5 * ctx.data.screenHeight;
    if (abs((camBuf).data[camDense].projVulkan[3][3]) > 0.5) return focal;
    float depth = max(-((camBuf).data[camDense].view * vec4(worldPos, 1.0)).z, 0.01);
    return focal / depth;
}

float bf_foliage_motion_weight(float amplitude, float pixelsPerMetre) {
    if (pixelsPerMetre <= 0.0) return 1.0;
    float px = abs(amplitude) * pixelsPerMetre;
    return smoothstep(BF_FOLIAGE_MOTION_MIN_PX, BF_FOLIAGE_MOTION_FULL_PX, px);
}

void bf_apply_foliage_wind(
    FrameContextBuffer ctxRef,
    GpuModelAddresses addrs,
    mat4 transform,
    mat4 modelMat,
    bool vertexPayloadValid,
    GpuVertexWind vertexPayload,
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
    inout vec3 worldNormal,
    FoliageWindPlantBuffer plantBuffer,
    uint plantIndex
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
        if (!vertexPayloadValid) return;
        GpuVertexWind vw = vertexPayload;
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
    float pixelsPerMetre = bf_foliage_pixels_per_metre(ctxRef, worldPos);

    // Per-plant wind inputs are constant across a plant, so the compute pass
    // (FoliageWindPrecompute.comp) writes them once per frame; only the
    // per-vertex hierarchy, detail fade and position phase stay here. When the
    // buffer or the slot's record is absent, evaluate the same formulas inline.
    FoliageWindPlant plant;
    bool usePlant = BF_BUFFER_PRESENT(plantBuffer);
    if (usePlant) {
        plant = plantBuffer.data[plantIndex];
        usePlant = plant.origin.w > 0.5;
    }
    vec3 originWorld;
    vec2 windDir;
    float coherence;
    float gustTotal;
    float softBend;
    float flow;
    float tPlant;
    float trunkPhase;
    uint limbSalt;
    if (usePlant) {
        originWorld = plant.origin.xyz;
        windDir = plant.wind.xy;
        coherence = plant.bend.z;
        gustTotal = plant.wind.w;
        softBend = plant.bend.x;
        flow = plant.bend.y;
        tPlant = plant.bend.w;
        trunkPhase = plant.wind.z;
        limbSalt = plant.limbSalt;
    } else {
        originWorld = (transform * modelMat * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
        // One macro-wind cell lookup per vertex drives the whole plant: trunk and
        // every limb share its direction/speed, while stateless spatial hashes add
        // per-plant and per-limb phase, tempo and amplitude variation.
        float cellGust;
        vec3 cellWind = bf_wind_field_cell_sample(ctxRef, originWorld.xz, cellGust);
        float windSpeed = length(cellWind.xy);
        if (windSpeed < 0.02) return;
        windDir = cellWind.xy / windSpeed;
        float baseFlow = clamp(windSpeed / 10.0, 0.08, 2.6);
        float energy = strength * baseFlow;
        coherence = smoothstep(0.5, 1.4, energy);
        float windRate = pow(max(energy / 0.6, 1.0), 0.6);
        // Per-plant variation: trees in one 128 m cell share the macro wind but not
        // their phase, tempo or gust timing. The world cell (the same 128 m grid
        // the wind field uses) seeds the stateless hashes, so every plant in a
        // cell gets its own motion from that cell's macro wind.
        vec2 cellCoord = floor(originWorld.xz / 128.0);
        uint cellSeed = uint(int(cellCoord.x)) * 0x9E3779B1u ^
            uint(int(cellCoord.y)) * 0x85EBCA77u;
        vec3 plantHash = bf_foliage_spatial_hash(originWorld, 0x504C414Eu ^ cellSeed);
        float plantPhase = plantHash.x * 6.28318530718;
        float plantRate = windRate * mix(0.80, 1.25, plantHash.y);
        float plantAmp = mix(0.85, 1.20, plantHash.z);
        gustTotal = bf_wind_gust(
            cellGust, originWorld, time * plantRate, int(plantHash.x * 255.0), coherence);
        flow = baseFlow * gustTotal;
        softBend = tanh(amplitude * strength * flow * 2.5 * BF_FOLIAGE_BEND_SCALE * plantAmp);
        tPlant = time * plantRate;
        trunkPhase = modelPhase + plantPhase * mix(1.0, 0.55, coherence);
        limbSalt = 0x4C494D42u ^ cellSeed ^ uint(plantHash.x * 4095.0);
    }
    vec3 windDir3 = vec3(windDir.x, 0.0, windDir.y);
    // Position-driven phase travels along and across the macro wind so a gust
    // front sweeps through the crown instead of moving everything at once;
    // coincident socket vertices agree.
    vec2 windPerp = vec2(-windDir.y, windDir.x);
    float spatialPhase = dot(worldPos.xz, windDir) * 0.55 +
        dot(worldPos.xz, windPerp) * 0.21 + worldPos.y * 0.17;

    // Trunk sway is a pure function of height above the plant root, so the
    // trunk bends as one smooth curve. Per-plant phase/tempo survive strong
    // wind so trees in the same cell never sway in lockstep.
    float trunkRamp = pow(max(trunk, 0.0), 1.0 + stiffness);
    float trunkLever = max(worldPos.y - originWorld.y, 0.0);
    float trunkWave = sin(tPlant * speed * 1.7 + trunkPhase + spatialPhase * 0.65);
    float trunkEnvelope = mix(
        0.80 + 0.20 * trunkWave,
        1.0 + 0.12 * trunkWave +
            0.06 * rolling * sin(tPlant * speed * 0.55 + trunkPhase * 1.7 + spatialPhase * 0.9),
        coherence);
    worldPos += windDir3 * (trunkRamp * softBend * 0.35 * trunkEnvelope * min(trunkLever, 12.0));

    // Roots/bark carry no branch, droop or leaf-card weights; skip the branch
    // hierarchy, flutter and droop work for those (large) vertex sets.
    if (branch + droopWeight <= 0.0005 && (extra & 256u) == 0u) return;

    // Per-limb variation from the top-level limb pivot plus the plant/cell
    // seed. The pivot is identical for every segment and leaf chain of that
    // limb, so parent and child attachments inherit the same clock, direction
    // and envelope and stay joined. Only the baked hierarchical coefficients
    // differ along the limb.
    vec3 limbHash = bf_foliage_spatial_hash(pivotWorld, limbSalt);
    float limbPhase = limbHash.x * 6.28318530718;
    float limbRate = mix(0.45, 1.75, limbHash.y);
    float limbAmp = mix(0.55, 1.50, limbHash.z);
    float limbAngle = (fract(limbHash.x * 7.13 + limbHash.y * 3.17) - 0.5) * 1.50;
    float lca = cos(limbAngle);
    float lsa = sin(limbAngle);
    vec3 limbDir3 = vec3(
        windDir3.x * lca - windDir3.z * lsa,
        0.0,
        windDir3.x * lsa + windDir3.z * lca
    );
    vec3 limbSide = vec3(-limbDir3.z, 0.0, limbDir3.x);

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
    }

    // Leaf flutter inputs (phase, per-card weight and distal reach) only feed
    // detail-scaled terms, so the hash and reach decode are skipped when
    // detail is zero.
    float leafPhase = 0.0;
    float flutterWeight = 0.0;
    if (detail > 0.0) {
        // An independent flutter phase per leaf card / anchor. Baked vertex and
        // instance payloads carry it in extra bits 9..16 with the leaf-card flag
        // in bit 8; legacy payloads fall back to a stable spatial hash.
        leafPhase = fract(sin(dot(worldPos, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        flutterWeight = branch + droopWeight * 0.5;
        if (extra != 0u && extra != 255u) {
            leafPhase = float((extra >> 9) & 0xFFu) / 255.0;
            if (hasLocal) {
                // Leaf reach is baked in metres from the pinned anchor (0) to the
                // distal edge, so flutter scales with leaf/card size; branch tubes
                // stay smooth (handled by the local oscillation).
                flutterWeight = (extra & 256u) != 0u ? uintBitsToFloat(pad1) : 0.0;
            } else if ((extra & 256u) == 0u) {
                flutterWeight = 0.0;
            } else {
                flutterWeight = 0.35;
            }
        }
    }

    float tLimb = tPlant * limbRate;
    float leverOuter = smoothstep(0.15, 0.9, leverDist);
    float variation = leverOuter * branch * detail;

    // Calm air keeps each limb on its own phase; stronger wind converges the
    // structure somewhat, but the per-limb hash keeps residual variation so the
    // canopy never collapses back into one synchronized sway.
    float branchCoherence = mix(1.0, coherence * (0.88 - 0.72 * variation), detail);
    branchCoherence = min(branchCoherence, 0.55);

    // Stiffness raises the ramp power: the limb root barely moves (progress 0
    // keeps it pinned to the trunk/parent) and the bend grows smoothly toward
    // the tip.
    float branchRamp = pow(max(branch, 0.0), 1.0 + 1.5 * stiffness);
    float branchWave = 0.0;
    if (hasLocal) {
        // Hierarchical per-branch sway. Coefficients already contain every
        // ancestor's attachment value, and every vertex of a limb shares the
        // same wind direction, bend factor and clock. Keep the displacement
        // strictly linear in (C, S) and the envelope phase-independent outside
        // those coefficients, otherwise parent and child no longer agree at
        // the socket and the limb detaches.
        float localTheta = tLimb * speed * 1.7 + modelPhase + limbPhase + spatialPhase * 0.85;
        float localTheta2 = tLimb * speed * 3.1 + modelPhase * 1.7 + limbPhase * 1.7 +
            spatialPhase * 1.25;
        // Per-limb slow swell: each limb breathes at its own phase and rate so
        // the canopy never swells as one synchronized sheet.
        float limbBreath = sin(tLimb * speed * 0.85 + limbPhase * 1.3 + spatialPhase * 0.4);
        float limbSwell = max(0.25,
            0.78 + 0.22 * limbBreath +
            rolling * 0.35 * sin(localTheta * 0.53 + limbPhase * 1.7));
        float sway2Mix = 0.35 + 0.55 * rolling;
        float localSway = localC * sin(localTheta) + localS * cos(localTheta);
        float localSway2 = localC2 * sin(localTheta2) + localS2 * cos(localTheta2);
        float limbGain = limbAmp * limbSwell;
        float sway2Amp = softBend * limbGain * (abs(localC2) + abs(localS2)) *
            max(sway2Mix, 0.45) * 1.1;
        localSway2 *= bf_foliage_motion_weight(sway2Amp, pixelsPerMetre);
        branchWave = tanh(localSway + localSway2 * sway2Mix);
        worldPos += limbDir3 * (softBend * (localSway + localSway2 * sway2Mix) * limbGain);
        worldPos += limbSide * (softBend * localSway2 * 0.45 * limbGain);
        // Fast traveling whip layered on the hierarchy; amplitude vanishes at
        // the limb root so attached sockets stay pinned. "variation" already
        // carries detail, so the sines are dead work at detail == 0.
        if (detail > 0.0) {
            float whipWave = sin(
                tLimb * speed * 2.9 + modelPhase * 1.3 + limbPhase * 2.1 + spatialPhase * 1.6);
            float whipFast = sin(
                tLimb * speed * 7.4 + modelPhase * 0.7 + limbPhase * 3.1 + spatialPhase * 2.9);
            float whipAmp = softBend * variation * limbAmp * 0.65 * 1.14;
            float whipGain = softBend * variation * limbAmp * (0.45 * whipWave + 0.20 * whipFast) *
                bf_foliage_motion_weight(whipAmp, pixelsPerMetre);
            worldPos += limbDir3 * whipGain;
            worldPos += limbSide * (whipGain * 0.55);
        }
    } else {
        // Legacy/module payloads keep the per-vertex wobble on the shared macro
        // cell wind and stateless limb clock.
        float legacyPhase = phaseBits * 6.28318530718 + modelPhase + limbPhase +
            spatialPhase * 0.85;
        float legacyWave = sin(tLimb * speed * 1.7 + legacyPhase);
        float legacyWave2 = sin(tLimb * speed * 3.1 + legacyPhase * 1.7) * rolling;
        float legReach = branchRamp * min(leverDist, 4.5) * softBend * limbAmp;
        legacyWave2 *= bf_foliage_motion_weight(legReach * 0.20 * rolling, pixelsPerMetre);
        float legacyWhip = 0.0;
        // detail == 0 leaves only the motion-weight fallback (no camera pixels
        // per metre) non-zero, which needs the sine to stay identical.
        if (detail > 0.0 || pixelsPerMetre <= 0.0) {
            float whipWave = sin(tLimb * speed * 2.9 + legacyPhase * 2.1 + spatialPhase * 1.6);
            legacyWhip = whipWave *
                bf_foliage_motion_weight(legReach * variation * 0.35, pixelsPerMetre);
        }
        float stormWave = (0.11 + 0.08 * variation) * legacyWave + 0.04 * legacyWave2;
        float stormEnvelope = (1.0 + stormWave) * (0.92 + 0.08 * min(gustTotal, 1.8));
        float calmEnvelope = 0.72 + 0.28 * legacyWave + 0.16 * legacyWave2;
        float envelope = mix(calmEnvelope, stormEnvelope, coherence);
        float travel = 1.0 + 0.5 * variation;
        float swayFactor = softBend * limbAmp * (travel * envelope + variation * legacyWhip * 0.35);
        swayFactor = 1.5 * tanh(swayFactor / 1.5);
        float legSway = branchRamp * swayFactor * min(leverDist, 4.5);
        branchWave = legacyWave;
        worldPos += limbDir3 * legSway;
        worldPos += limbSide * (legSway * 0.40 * legacyWhip);
    }

    // Flutter and droop are both scaled by detail; at detail == 0 they are
    // exactly zero, so skip their sines and weight math entirely.
    if (detail > 0.0) {
        // High-frequency leaf flutter perpendicular to the limb direction; leaf
        // cards keep an independent per-anchor phase and rate so the canopy rustles
        // while staying structurally attached to its limb.
        float flutterConverge = coherence * (0.30 - 0.22 * variation);
        float flutterPhase = mix(leafPhase * 37.0 + spatialPhase * 1.4, modelPhase * 37.0, flutterConverge);
        float flutterFreq = (0.80 + 0.40 * fract(leafPhase * 7.13)) * (1.0 + 0.35 * variation);
        float flutterWave = sin(tLimb * speed * 6.3 * flutterFreq + flutterPhase) +
            0.5 * variation * sin(tLimb * speed * 9.7 * flutterFreq + leafPhase * 61.0 + modelPhase * 1.3);
        float flutterDrive = amplitude * strength * flow * BF_FOLIAGE_FLUTTER_SCALE *
            (1.0 + 1.6 * variation) * detail;
        float flutter = tanh(flutterWave * flutterDrive) *
            BF_FOLIAGE_FLUTTER_MAX * flutterWeight * limbAmp;
        float flutterAmp = min(1.0, flutterDrive * (1.0 + 0.5 * variation)) *
            BF_FOLIAGE_FLUTTER_MAX * flutterWeight * limbAmp;
        flutter *= bf_foliage_motion_weight(flutterAmp, pixelsPerMetre);
        worldPos += limbSide * flutter;
        worldPos.y += sin(tLimb * speed * 4.7 + spatialPhase * 1.1 +
            mix(leafPhase * 2.3, modelPhase * 2.3, branchCoherence)) * flutter * 0.8;

        // Gravity sag: willow and heavy canopies bend their tips below the branch
        // line (the same droop weight the leaf cards and branches carry).
        float droopPhase = modelPhase + limbPhase;
        float droopAmount = droopWeight * droopParam * amplitude * (0.8 + 0.6 * strength) *
            min(leverDist, 4.0) * 0.45 * (0.75 + 0.25 * sin(tLimb * speed * 0.9 + droopPhase)) * detail;
        worldPos.y -= droopAmount;
    }

    // Branches and leaves never animate below the trunk root / ground plane.
    worldPos.y = max(worldPos.y, originWorld.y);

#ifndef BF_DEPTH_VERTEX
    // Small normal tilt approximates the branch rotation for shading. Depth-only
    // variants never write the normal, so skip the normalize there.
    float tilt = clamp(softBend * branchRamp * limbAmp * 0.6, 0.0, 0.35);
    worldNormal = normalize(worldNormal + limbDir3 * (tilt * (0.5 + 0.5 * branchWave)));
#endif
}

#endif
