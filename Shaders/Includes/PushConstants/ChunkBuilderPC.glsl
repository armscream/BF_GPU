#ifndef BF_GPU_INCLUDES_PC_CHUNK_BUILDER_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PC_CHUNK_BUILDER_PC_GLSL

#include "../SharedGpuTypes.glsl"

struct ChunkBuilderPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    // Power-of-two element count the Morton key generator pads to. The sort
    // runs over this many entries; the chunk builder only consumes the live
    // prefix.
    uint sortCount;
    // Number of transforms the chunk builder clusters. With the static /
    // dynamic split this is the dynamic transform count; the static ones
    // are padded to the maximum key and never reach a chunk.
    uint clusterCount;
    // 1 when static instances stay on the BF_ECS chunk path and must be
    // excluded from Morton clustering. 0 clusters every transform (the
    // chunkless case, where there is no BF_ECS chunk membership to use).
    uint dynamicOnly;
};

#endif