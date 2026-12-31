#ifndef BF_GPU_INCLUDES_PC_MODEL_CULLING_PASS_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PC_MODEL_CULLING_PASS_GLSL

#include "../SharedGpuTypes.glsl"

// Rows are the host Gpu_Draw_Group (8 u32): commandIndex at 0, pipeline at 5.
layout(buffer_reference, std430) restrict buffer ActiveCommandTable { uint data[]; };

struct ModelMeshCullingPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint lodCount;
    float lodBias;
    // 1 when the GPU-built Morton path owns dynamic instances and the
    // BF_ECS chunk path must only emit static models (and vice versa).
    uint dynamicSplit;
    // Only the reset pass reads these. Other culling passes ignore them.
    ActiveCommandTable activeCommandBufferAddr;
    uint activeCommandCount;
    // Occlusion mode for the culling chain: 0 = fresh pyramid (this frame's
    // depth prepass) -> tight AABB test; 1 = disabled (the prepass cull builds
    // the full frustum-visible list); 2 = stale pyramid -> conservative AABB.
    uint occlusionMode;
    // Workgroups per static chunk; the host sizes the dispatch to the widest chunk.
    uint staticModelSplits;
};

#endif