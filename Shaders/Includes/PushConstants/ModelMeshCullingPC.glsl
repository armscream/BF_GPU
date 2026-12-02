#ifndef BF_GPU_INCLUDES_PC_MODEL_CULLING_PASS_GLSL
#define BF_GPU_INCLUDES_PC_MODEL_CULLING_PASS_GLSL

#include "../SharedGpuTypes.glsl"

struct ModelMeshCullingPC {
    uint64_t frameGlobalContextBufferAddr;
    uint lodCount;
    float lodBias;
    // 1 when the GPU-built Morton path owns dynamic instances and the
    // BF_ECS chunk path must only emit static models (and vice versa).
    uint dynamicSplit;
};

#endif