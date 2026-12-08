#ifndef BF_GPU_INCLUDES_COMMON_STATIC_CHUNK_GLSL
#define BF_GPU_INCLUDES_COMMON_STATIC_CHUNK_GLSL

#include "../Core.glsl"

#define CHUNK_SIZE 32

const float AABB_INFINITY = 1e30;
const vec3 BOUNDS_INIT_MIN = vec3(AABB_INFINITY);
const vec3 BOUNDS_INIT_MAX = vec3(-AABB_INFINITY);

struct StaticChunk {
    vec3 minBounds;
    uint firstEntityIndex;
    vec3 maxBounds;
    uint entityCount;
};

struct SceneAABB {
    uint minX; uint minY; uint minZ;
    uint maxX; uint maxY; uint maxZ;
};

layout(buffer_reference, std430) readonly restrict buffer StaticChunkBuffer { 
    StaticChunk data[];
};

layout(buffer_reference, std430) restrict buffer VisibleChunkList { 
    uint data[];
};

layout(buffer_reference, std430) restrict buffer VisibleChunkListUvec2 { 
    uvec2 data[];
};

layout(buffer_reference, std430) restrict buffer SceneAABBBuffer { 
    SceneAABB data; 
};

layout(buffer_reference, std430) restrict buffer MortonKeysBuffer { 
    uint data[]; 
};

layout(buffer_reference, std430) restrict buffer MortonValueBuffer { 
    uint data[]; 
};

layout(buffer_reference, std430) restrict buffer ChunkTransformIndicesBuffer { 
    uint data[];
};

layout(buffer_reference, std430) restrict buffer ChunkClaimBuffer { 
    uint data[];
};



#define GET_STATIC_CHUNK(addr, idx)         (addr).data[idx]
#define GET_STATIC_CHUNK_INSTANCE(addr, idx) (addr).data[idx]
#define GET_VISIBLE_CHUNK(addr, idx)        (addr).data[idx]
#define GET_VISIBLE_CHUNK_UVEC2(addr, idx)  (addr).data[idx]

#define GET_SCENE_AABB(addr)            (addr).data
#define GET_MORTON_KEY(addr, idx)       (addr).data[idx]
#define GET_MORTON_VALUE(addr, idx)     (addr).data[idx]
#define GET_CHUNK_TRANSFORM_IDX(addr, idx)     (addr).data[idx]
#define GET_CHUNK_CLAIM(addr, idx)             (addr).data[idx]

#endif