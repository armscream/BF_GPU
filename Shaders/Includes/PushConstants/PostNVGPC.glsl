#ifndef BF_GPU_PUSH_CONSTANTS_POST_NVG_PC_GLSL
#define BF_GPU_PUSH_CONSTANTS_POST_NVG_PC_GLSL

#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_PUSH_CONSTANTS_POST_NVG_PC_GLSL

// Push constants for the NVG autogate compute pass. Per-frame tube parameters
// and the state buffer address live in FrameGlobalContext.
struct PostNVGPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint srcTexture;
    float dt;
};

#endif
