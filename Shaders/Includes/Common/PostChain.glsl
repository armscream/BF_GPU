#ifndef BF_GPU_COMMON_POST_CHAIN_GLSL
#define BF_GPU_COMMON_POST_CHAIN_GLSL

// GPU structures shared by the post-chain compute shaders and the composite.

layout(buffer_reference, std430) buffer ExposureHistogramBuffer {
    uint bins[256];
    uint sampleCount;
};

layout(buffer_reference, std430) buffer ExposureStateBuffer {
    float exposure;
    float averageLuminance;
    float adapted;
    float pad;
};

// Volumetric fog froxel grid: xyz = in-scattered radiance, w = transmittance.
// Storage is linear; the grid dimensions live in FrameGlobalContext.
layout(buffer_reference, std430) buffer FroxelGridBuffer {
    vec4 cells[];
};


// Luminance range mapped onto the 256 histogram bins.
#define BF_EXPOSURE_LOG_MIN -8.0
#define BF_EXPOSURE_LOG_MAX  8.0

// Scene-exposure key, matching ENV_EXPOSURE_KEY in Environment.odin.
#define BF_EXPOSURE_KEY 0.18

// Post PC flag bits (see PC_Post_Pass in Post_Chain.odin).
#define BF_POST_FLAG_DEBUG_AO    (1u << 0)
#define BF_POST_FLAG_DEBUG_BLOOM (1u << 1)
#define BF_POST_FLAG_AO_ACTIVE   (1u << 2)
#define BF_POST_FLAG_BLOOM_ACTIVE (1u << 3)
// FXAA uses a shorter edge search on integrated GPUs (see Fxaa.frag).
#define BF_POST_FLAG_FXAA_LOW    (1u << 4)
// Skips the FXAA edge pass and only applies the upscale unsharp mask.
#define BF_POST_FLAG_FXAA_SHARPEN_ONLY (1u << 5)
// Screen-space god-ray overlay is active for the composite.
#define BF_POST_FLAG_GODRAYS_ACTIVE (1u << 6)
// Precomputed analytic height-fog target is active for the composite.
#define BF_POST_FLAG_ANALYTIC_FOG_ACTIVE (1u << 7)
// Precipitation overlay target holds this frame's sprites (composited after AO).
#define BF_POST_FLAG_PRECIP_TARGET_ACTIVE (1u << 8)
#define BF_POST_FLAG_FXAA_SHARPEN (1u << 9)
// Leaf-card mask holds this frame's foliage pixels; the composite drops the
// screen-space AO term there so clump interior shadow is not applied twice.
#define BF_POST_FLAG_AO_FOLIAGE_ROUTE (1u << 10)


#endif
