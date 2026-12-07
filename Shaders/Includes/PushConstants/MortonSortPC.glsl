#ifndef BF_GPU_INCLUDES_PUSH_CONSTANTS_MORTON_SORT_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PUSH_CONSTANTS_MORTON_SORT_PC_GLSL

#include "../SharedGpuTypes.glsl"

// One bitonic compare-exchange stage. `stageK` is the sequence length being
// merged (>= 2), `stageJ` the compared distance within it, `count` the padded
// power-of-two element count.
struct MortonSortPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint stageK;
    uint stageJ;
    uint count;
};

#endif
