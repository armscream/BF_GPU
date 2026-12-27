#ifndef BF_GPU_INCLUDES_COMMON_MODEL_GLSL
#define BF_GPU_INCLUDES_COMMON_MODEL_GLSL

#extension GL_EXT_scalar_block_layout : require
#include "../Core.glsl"

// Packed instance flag bits, mirrored by GPU_INSTANCE_FLAG_* in
// BF_GPU/types.odin. The culling chain uses STATIC / DYNAMIC to split the
// BF_ECS chunk path from the GPU-built Morton path.
#define GPU_INSTANCE_FLAG_LIVE           (1u << 0)
#define GPU_INSTANCE_FLAG_CAST_SHADOW    (1u << 1)
#define GPU_INSTANCE_FLAG_RECEIVE_SHADOW (1u << 2)
#define GPU_INSTANCE_FLAG_STATIC         (1u << 3)
#define GPU_INSTANCE_FLAG_DYNAMIC        (1u << 4)
#define GPU_INSTANCE_FLAG_PENDING_ASSET  (1u << 5)

struct ModelComponent { 
    uint entityIndex; 
    uint modelIndex; 
    uint flags; 
    uint materialOffset; 
    uint pipelineOffset;
};

layout(buffer_reference, scalar) readonly restrict buffer ModelComponentBuffer { ModelComponent data[]; };
layout(buffer_reference, std430) readonly restrict buffer InstanceBuffer       { uint data[]; };

// Resolved per-visible-instance indices written by the geometry culling next to
// the instance entity id. The traditional vertex reads this to skip the
// entity -> model/transform sparse-map -> component chain. Mirrors
// Gpu_Instance_Meta in BF_GPU/Gpu_Types.odin.
struct GpuInstanceMeta {
    uint modelDense;
    uint transformDense;
    uint materialOffset;
    // Dithered LOD transition value (see Utils/LodFade.glsl): bit 31 = coarse
    // side, low eight bits = band weight, bits 8..30 = model mesh-instance
    // index. Zero draws the level undithered with instance 0.
    uint lodFade;
};
layout(buffer_reference, std430) readonly restrict buffer InstanceMetaBuffer { GpuInstanceMeta data[]; };

#define GET_MODEL_COMP(addr, idx)       (addr).data[idx]
#define GET_INSTANCE(addr, idx)         (addr).data[idx]
#define GET_INSTANCE_META(addr, idx)    (addr).data[idx]

#endif