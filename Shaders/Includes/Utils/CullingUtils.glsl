#ifndef BF_GPU_INCLUDES_UTILS_CULLING_UTILS_GLSL
#define BF_GPU_INCLUDES_UTILS_CULLING_UTILS_GLSL

#include "../Common/Material.glsl"
#include "../Common/Mesh.glsl"
#include "../Common/Culling.glsl"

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

// BfSelectLod chooses one mesh's LOD from the per-asset profile: a pinned
// override wins, then an explicit world-distance table, then the cooked-error
// heuristic with the model's own bias added to the global bias. It finally
// walks down to the nearest baked level so a mesh that cooked fewer LODs than
// its model is never dropped.
uint BfSelectLod(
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

    uint lod = count - 1u;
    if (alloc.lodOverride != INVALID_INDEX) {
        lod = min(alloc.lodOverride, count - 1u);
    } else if (alloc.lodDistance[0] > 0.0) {
        for (uint l = 0u; l < count; ++l) {
            if (cameraDistance <= alloc.lodDistance[l]) { lod = l; break; }
        }
    } else {
        lod = CalculateLodFromScreenError(
            lodDescriptors, meshIndex, screenSizePixels, localRadius,
            globalBias + alloc.lodBias, count
        );
    }

    for (;;) {
        GpuLodDescriptor desc = GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + lod);
        if (desc.indexCount > 0u || lod == 0u) break;
        lod -= 1u;
    }
    return lod;
}

#endif