#ifndef BF_GPU_INCLUDES_UTILS_CULLING_UTILS_GLSL
#define BF_GPU_INCLUDES_UTILS_CULLING_UTILS_GLSL

#include "../Common/Material.glsl"
#include "../Common/Mesh.glsl"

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
// selector uses three descending thresholds (512, 256, 128 pixels) on
// the projected screen footprint to pick one of four buckets.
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
    if (effectiveSize > 512.0)      lod = 0u;
    else if (effectiveSize > 256.0) lod = 1u;
    else if (effectiveSize > 128.0) lod = 2u;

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
// one pixel. target_error is in the model's local units and the projected
// footprint gives pixels-per-unit, so the two combine without needing the
// camera matrices again.
#define LOD_MAX_SCREEN_ERROR_PIXELS 1.0

// CalculateLodFromScreenError selects the coarsest cooked LOD whose
// projected geometric error stays inside the pixel budget. It falls back to
// the fixed screen-size thresholds when the asset carries no error data
// (all targetError values are zero), which keeps older cooked meshes
// working. `meshIndex` is the model-local mesh slot.
uint CalculateLodFromScreenError(
    uint64_t lodDescriptors,
    uint meshIndex,
    float screenSizePixels,
    float worldRadius,
    float lodBias,
    uint lodCount
) {
    uint count = max(lodCount, 1u);
    count = min(count, LOD_ASSET_SLOTS);

    // Behind the near plane (the projection helper reports an infinite
    // footprint) or a degenerate collider: keep the highest detail.
    if (worldRadius <= 0.0 || screenSizePixels <= 0.0 || screenSizePixels >= INFINITE_SCREEN_SIZE * 0.5)
        return 0u;

    float pixelsPerUnit = screenSizePixels / worldRadius;
    float allowedError = LOD_MAX_SCREEN_ERROR_PIXELS;
    if (lodBias != 0.0)
        allowedError *= exp2(-lodBias);

    bool hasError = false;
    uint best = 0u;
    for (uint l = 0u; l < count; ++l) {
        float error = GET_LOD_DESCRIPTOR(lodDescriptors, meshIndex * LOD_ASSET_SLOTS + l).targetError;
        if (error > 0.0) {
            hasError = true;
        }
        if (error * pixelsPerUnit <= allowedError) {
            best = l;
        }
    }

    if (!hasError)
        return CalculateLodFromScreenSize(screenSizePixels, lodBias, lodCount);
    return best;
}

bool IsModelSimpleEnoughForFastPath(uint meshCount, uint vertexCount) {
    const uint MAX_FAST_PATH_MESHES = 8u;
    const uint MAX_FAST_PATH_VERTICES = 4096u;
    
    return (meshCount <= MAX_FAST_PATH_MESHES && vertexCount < MAX_FAST_PATH_VERTICES);
}

#endif