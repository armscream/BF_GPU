#ifndef BF_GPU_INCLUDES_UTILS_CULLING_UTILS_GLSL
#define BF_GPU_INCLUDES_UTILS_CULLING_UTILS_GLSL

#include "../Common/Material.glsl"
#include "../Common/Mesh.glsl"
#include "../Common/Model.glsl"
#include "../Common/FrameGlobalContext.glsl"
#include "../Common/Culling.glsl"
#include "LodFade.glsl"

uint GetMaterialRenderType(Material mat) {
    bool isTransparent = IS_TRANSPARENT(mat);
    bool isAlphaTested = IS_ALPHA_TESTED(mat);
    bool isDoubleSided = IS_DOUBLE_SIDED(mat);

    if (isTransparent) {
        if (isAlphaTested) return isDoubleSided ? 7 : 6;
        else               return isDoubleSided ? 5 : 4;
    } else {
        if (isAlphaTested) return isDoubleSided ? 3 : 2;
        else               return isDoubleSided ? 1 : 0;
    }
}

// CalculateLodFromScreenSize mirrors the host-side
// lod_select_from_screen_size in BF_GPU/Gpu_Types.odin: the GPU LOD
// selector uses three descending thresholds (256, 128, 64 pixels) on
// the projected screen footprint to pick one of four buckets. It is only
// the fallback for assets with no cooked error data; the old 512/256/128
// set dropped half-screen objects to LOD 1.
//
// `lodBias` is a quality knob, positive values bias toward higher
// detail (smaller LOD index); the function multiplies the footprint
// by 2^lodBias before threshold comparison. `lodCount` clamps the
// returned bucket to the asset-baked range, so an asset that only
// baked 2 LODs never sees a slot the culling pipeline cannot render.
uint CalculateLodFromScreenSize(float screenSizePixels, float lodBias, uint lodCount) {
    float effectiveSize = screenSizePixels;
    if (lodBias != 0.0) {
        effectiveSize = screenSizePixels * exp2(lodBias);
    }
    uint lod = 3u;
    if (effectiveSize > 256.0)      lod = 0u;
    else if (effectiveSize > 128.0) lod = 1u;
    else if (effectiveSize > 64.0)  lod = 2u;

    uint count = lodCount;
    if (count == 0u) count = 1u;
    return min(lod, count - 1u);
}

// LOD_ASSET_SLOTS mirrors ASSET_LOD_SLOTS: the cooked LOD descriptor table
// stores four entries per mesh at GpuModelAddresses::lodDescriptors.
#define LOD_ASSET_SLOTS 4u

// Occlusion.glsl owns the canonical value; the fallback keeps this header
// usable from a shader that does not include it.
#ifndef INFINITE_SCREEN_SIZE
#define INFINITE_SCREEN_SIZE 100000
#endif

// A cooked LOD is acceptable when using it displaces the surface by at most
// this many pixels. 1px was too strict for Bistro's large merged meshes (a
// single wall spanning the viewport can never satisfy a 1px whole-mesh budget),
// so they stayed at LOD0. 2px still reads as crisp at 1080p and lets those
// meshes drop a level.
#define LOD_MAX_SCREEN_ERROR_PIXELS 2.0

// Width of the fine->coarse crossfade band as a fraction of the screen size at
// which the two levels switch. Inside this band both levels draw with a
// complementary dither, so the switch dissolves over a short distance instead of
// popping. Mirrored by lod_transition_fade in BF_GPU/Gpu_Types.odin.
#define LOD_TRANSITION_BAND 0.15

// CalculateLodFromScreenError selects the coarsest cooked LOD whose projected
// geometric error stays inside the pixel budget. `meshIndex` is the model-local
// mesh slot; `screenSizePixels` is the projected diameter of that mesh's
// collider sphere.
//
// The cooked targetError is a fraction of the mesh extent (meshopt's
// result_error), not a model-space length. The projected diameter corresponds
// to roughly that extent, so the on-screen displacement is approximately
// `targetError * screenSizePixels` pixels. The earlier `error * screenSize /
// radius` form assumed a fixed 2-unit extent, which over-simplified meshes
// larger than 2 m (most of Bistro's architecture) and under-simplified tiny
// props. `localRadius` stays in the signature for the degenerate-input guard
// and to keep the CPU mirror identical.
uint CalculateLodFromScreenError(
    LodDescriptorBuffer lodDescriptors,
    uint meshIndex,
    float screenSizePixels,
    float localRadius,
    float lodBias,
    uint lodCount
) {
    uint count = max(lodCount, 1u);
    count = min(count, LOD_ASSET_SLOTS);

    // Behind the near plane (the projection helper reports an infinite
    // footprint) or a degenerate collider: keep the highest detail.
    if (localRadius <= 0.0 || screenSizePixels <= 0.0 || screenSizePixels >= INFINITE_SCREEN_SIZE * 0.5)
        return 0u;

    float allowedError = LOD_MAX_SCREEN_ERROR_PIXELS;
    if (lodBias != 0.0)
        allowedError *= exp2(-lodBias);

    bool hasError = false;
    uint best = 0u;
    for (uint l = 0u; l < count; ++l) {
        GpuLodDescriptor desc = GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + l);
        // Cooked LOD chains can skip levels (small primitives often bake LOD0
        // only). Selecting an empty slot would drop the mesh entirely.
        if (desc.indexCount == 0u)
            continue;
        float error = desc.targetError;
        if (error > 0.0) {
            hasError = true;
        }
        // targetError is relative; multiply by the projected diameter to get
        // the approximate pixel displacement.
        if (error * screenSizePixels <= allowedError) {
            best = l;
        }
    }

    if (!hasError) {
        uint lod = CalculateLodFromScreenSize(screenSizePixels, lodBias, lodCount);
        // The threshold path does not know which levels were baked; walk down
        // to the nearest active one, mirroring the CPU bridge.
        for (; lod > 0u; --lod) {
            if (GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + lod).indexCount > 0u)
                break;
        }
        return lod;
    }
    return best;
}

bool IsModelSimpleEnoughForFastPath(uint meshCount, uint vertexCount) {
    const uint MAX_FAST_PATH_MESHES = 8u;
    const uint MAX_FAST_PATH_VERTICES = 4096u;
    
    return (meshCount <= MAX_FAST_PATH_MESHES && vertexCount < MAX_FAST_PATH_VERTICES);
}

// LodSelection is the result of BfSelectLod. `lod` is always a baked level to
// draw. When the selector is inside the crossfade band, `coarseLod` is the next
// coarser baked level and `fade` is the non-zero band weight (1..255).
struct LodSelection {
    uint lod;
    uint coarseLod;
    uint fade;
};

// BfSelectLod chooses one mesh's LOD from the per-asset profile: a pinned
// override wins, then an explicit world-distance table, then the cooked-error
// heuristic with the model's own bias added to the global bias. It finally
// walks down to the nearest baked level so a mesh that cooked fewer LODs than
// its model is never dropped.
//
// For the cooked-error path only, it also resolves the dithered transition: the
// boundary where level `lod + 1` becomes acceptable is
// `allowedError / error[lod + 1]` pixels. Within LOD_TRANSITION_BAND of that
// boundary the next baked level is reported so the caller can draw both.
LodSelection BfSelectLod(
    ModelAllocationInfo alloc,
    LodDescriptorBuffer lodDescriptors,
    uint meshIndex,
    float screenSizePixels,
    float localRadius,
    float cameraDistance,
    float globalBias,
    uint sceneLodCount
) {
    uint count = min(sceneLodCount, alloc.lodCount);
    if (count == 0u) count = 1u;

    LodSelection sel;
    sel.lod = count - 1u;
    sel.coarseLod = 0u;
    sel.fade = 0u;

    bool autoPath = false;
    if (alloc.lodOverride != INVALID_INDEX) {
        sel.lod = min(alloc.lodOverride, count - 1u);
    } else if (alloc.lodDistance[0] > 0.0) {
        for (uint l = 0u; l < count; ++l) {
            if (cameraDistance <= alloc.lodDistance[l]) { sel.lod = l; break; }
        }
    } else {
        sel.lod = CalculateLodFromScreenError(
            lodDescriptors, meshIndex, screenSizePixels, localRadius,
            globalBias + alloc.lodBias, count
        );
        autoPath = true;
    }

    for (;;) {
        GpuLodDescriptor desc = GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + sel.lod);
        if (desc.indexCount > 0u || sel.lod == 0u) break;
        sel.lod -= 1u;
    }

    if (autoPath && screenSizePixels > 0.0 && localRadius > 0.0) {
        float allowedError = LOD_MAX_SCREEN_ERROR_PIXELS;
        float bias = globalBias + alloc.lodBias;
        if (bias != 0.0) allowedError *= exp2(-bias);

        // The next coarser baked level; empty slots are skipped the same way the
        // selector skips them.
        uint next = sel.lod + 1u;
        for (; next < count; ++next) {
            if (GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + next).indexCount > 0u)
                break;
        }
        if (next < count) {
            float eNext = GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + next).targetError;
            if (eNext > 0.0) {
                float switchScreen = allowedError / eNext;
                float bandStart = switchScreen * (1.0 + LOD_TRANSITION_BAND);
                if (screenSizePixels > switchScreen && screenSizePixels < bandStart) {
                    float t = (bandStart - screenSizePixels) / max(bandStart - switchScreen, 1e-4);
                    uint tq = uint(clamp(t, 0.0, 1.0) * 255.0 + 0.5);
                    if (tq > 0u) {
                        sel.coarseLod = next;
                        sel.fade = tq;
                    }
                }
            }
        }
    }
    return sel;
}

// BfEmitMeshDraw appends one instance to the indirect command for (mesh, lod).
// Returns false when that slot has no baked geometry for the pipeline.
bool BfEmitMeshDraw(
    FrameContextBuffer ctx,
    uint meshAllocBase,
    uint lod,
    uint pipeIdx,
    uint matType,
    uint payload,
    uint modelDense,
    uint transformDense,
    uint materialOffset,
    uint lodFade
) {
    MeshAllocationInfo meshAlloc = GET_MESH_ALLOC(ctx.data.globalMeshAllocationBufferAddr, meshAllocBase + lod);
    if (meshAlloc.activeTypes[pipeIdx][matType] != 1u) return false;

    uint slotIndex = 0u;
    uint indirectIdx = meshAlloc.indirectIndices[pipeIdx][matType];
    if (pipeIdx == PIPELINE_MESHLET) {
        slotIndex = atomicAdd(GET_GLOBAL_MESHLET_GROUP_COUNT_X(
            ctx.data.globalMeshletCommandBufferAddr, indirectIdx), 1u);
    } else {
        slotIndex = atomicAdd(GET_GLOBAL_TRADITIONAL_INSTANCE_COUNT(
            ctx.data.globalIndirectCommandBufferAddr, indirectIdx), 1u);
    }

    // The fast path bypasses the mesh-culling pass, so it must publish the
    // traditional draw itself: the first instance in a bucket bumps the
    // GPU-resident draw count, otherwise vkCmdDrawIndexedIndirectCount executes
    // zero draws.
    if (pipeIdx != PIPELINE_MESHLET && slotIndex == 0u && BF_BUFFER_PRESENT(ctx.data.globalDrawCountBufferAddr)) {
        atomicAdd(GET_DISPATCH_DRAW_COUNT(ctx.data.globalDrawCountBufferAddr), 1u);
    }

    GET_INSTANCE(ctx.data.globalInstanceIndexBufferAddr, meshAlloc.instanceOffsets[pipeIdx][matType] + slotIndex) = payload;
    GET_INSTANCE_META(ctx.data.globalInstanceMetaBufferAddr, meshAlloc.instanceOffsets[pipeIdx][matType] + slotIndex) =
        GpuInstanceMeta(modelDense, transformDense, materialOffset, lodFade);
    return true;
}

// BfEmitLodDraws draws the selected LOD and, inside the crossfade band, the next
// coarser baked level with the complementary dither side. Transparent materials
// and the meshlet pipeline stay single-LOD: the sorted transparent pass and the
// meshlet shader do not read the per-instance fade.
//
// Returns true when the selected level emitted an instance.
bool BfEmitLodDraws(
    FrameContextBuffer ctx,
    uint meshAllocBase,
    uint pipeIdx,
    uint matType,
    LodSelection sel,
    uint payload,
    uint modelDense,
    uint transformDense,
    uint materialOffset
) {
    // Crossfade needs a coarse counterpart that actually draws. If the next
    // baked level is missing for this pipeline/material, the fine level must
    // stay undithered or the band would punch holes in the surface.
    bool crossfade = sel.fade > 0u && matType < 4u && pipeIdx != PIPELINE_MESHLET;
    if (crossfade) {
        MeshAllocationInfo coarse = GET_MESH_ALLOC(
            ctx.data.globalMeshAllocationBufferAddr, meshAllocBase + sel.coarseLod);
        crossfade = coarse.activeTypes[pipeIdx][matType] == 1u;
    }

    bool emitted = BfEmitMeshDraw(
        ctx, meshAllocBase, sel.lod, pipeIdx, matType, payload,
        modelDense, transformDense, materialOffset, crossfade ? sel.fade : 0u);

    if (crossfade) {
        BfEmitMeshDraw(
            ctx, meshAllocBase, sel.coarseLod, pipeIdx, matType, payload,
            modelDense, transformDense, materialOffset,
            sel.fade | (1u << BF_LOD_FADE_COARSE_BIT));
    }
    return emitted;
}

#endif