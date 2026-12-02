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

#define GET_MODEL_COMP(addr, idx)       ModelComponentBuffer(addr).data[idx]
#define GET_INSTANCE(addr, idx)         InstanceBuffer(addr).data[idx]

#endif