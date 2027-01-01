#ifndef BF_GPU_INCLUDES_PC_TRADITIONAL_MESHLET_PASS_GLSL
#include "../Common/FrameGlobalContext.glsl"
#include "../Common/FoliageWindPlant.glsl"
#include "../Common/ShadowCascade.glsl"

#define BF_GPU_INCLUDES_PC_TRADITIONAL_MESHLET_PASS_GLSL

#include "../SharedGpuTypes.glsl"

// Shadow controls, cascade address and compact-descriptor routing live in
// FrameGlobalContext. This pushes only the per-draw words so three bound sets
// plus the push range stay within the small-layout budget.
struct TraditionalMeshletPassPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint baseDescriptorOffset;
    uint materialRenderType;
    uint disableConeCulling;
    // 0 = swapchain shading, 1 = shadow-map depth only.
    uint renderMode;
    // Cascade index the shadow vertex pass renders into.
    uint shadowCascadeIndex;
    // Entity id to shade instead of the instance-buffer entry, or
    // INVALID_INDEX. Used by the sorted transparent per-instance draws.
    uint overrideEntity;
    // Geometry debug view selector (Core.Debug_View ordinal); 0 = Off.
    uint debugView;
    // Traditional shading toggles (BF_SHADING_*).
    uint shadingFlags;
    // Shadow alpha-test LOD bias; <= 0 samples the base mip.
    float shadowAlphaLod;
    // Per-plant wind input buffer (FoliageWindPrecompute.comp output); null
    // device address falls back to the inline per-vertex evaluation.
    FoliageWindPlantBuffer foliageWindPlantBufferAddr;
};

#endif
