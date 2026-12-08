#ifndef BF_GPU_INCLUDES_PC_MODEL_CULLING_PASS_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PC_MODEL_CULLING_PASS_GLSL

#include "../SharedGpuTypes.glsl"

// Rows are the host Gpu_Draw_Group (6 u32): commandIndex at 0, pipeline at 5.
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
    // 1 forces every occlusion test off (depth-prepass cull builds the full
    // frustum-visible draw list); frustum + LOD selection still run.
    uint disableOcclusion;
};

#endif