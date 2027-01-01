#ifndef BF_GPU_INCLUDES_PUSH_CONSTANTS_LIGHT_CULLING_PC_GLSL
#define BF_GPU_INCLUDES_PUSH_CONSTANTS_LIGHT_CULLING_PC_GLSL

#include "../Common/FrameGlobalContext.glsl"

// Push constant for the two-level Forward+ light cull (Stage 9c).
//
// `mode` selects the tile prefilter (0) or the per-cluster refine (1). The tile
// index/count buffers are module-owned per-frame buffers whose device addresses
// are pushed here, so the global frame context does not need new fields.
struct LightCullingPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    ForwardPlusTileIndexBuffer tilePointIndices;
    ForwardPlusTileIndexBuffer tileSpotIndices;
    ForwardPlusTileCountBuffer tileCounts;
    ForwardPlusTileDepthBuffer tileDepth;
    ForwardPlusClusterQueueBuffer clusterQueue;
    ForwardPlusClusterQueueStateBuffer clusterState;
    uint tileLightCap;
    uint mode;
    uint fallback;
    uint depthBounds;
};

#endif
