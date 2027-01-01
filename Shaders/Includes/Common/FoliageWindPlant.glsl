#ifndef BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_PLANT_GLSL
#define BF_GPU_INCLUDES_COMMON_FOLIAGE_WIND_PLANT_GLSL

#include "../Core.glsl"

// Per-plant wind inputs, constant for every vertex of one plant instance.
// FoliageWindPrecompute.comp writes one record per render slot; the main and
// shadow vertex paths read them instead of recomputing the macro wind cell,
// spatial hashes and gust. Mirrors Gpu_Foliage_Wind_Plant in Gpu_Types.odin.
struct FoliageWindPlant {
    // xyz = plant origin (root), w = 1 when this slot holds a wind plant.
    vec4 origin;
    // x = softBend, y = flow, z = coherence, w = tPlant (time * plantRate).
    vec4 bend;
    // xy = windDir, z = trunkPhase, w = gustTotal.
    vec4 wind;
    // Base salt for the per-limb spatial hash.
    uint limbSalt;
    // View-distance wind LOD weight for the whole plant (1 near, 0 far).
    float windDetail;
    uint pad0;
    uint pad1;
};

layout(buffer_reference, std430) restrict buffer FoliageWindPlantBuffer {
    FoliageWindPlant data[];
};

#endif
