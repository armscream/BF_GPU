#ifndef BF_GPU_PUSH_CONSTANTS_POST_NVG_PC_GLSL
#define BF_GPU_PUSH_CONSTANTS_POST_NVG_PC_GLSL

#include "../Common/FrameGlobalContext.glsl"
#include "../Common/PostChain.glsl"

#define BF_GPU_PUSH_CONSTANTS_POST_NVG_PC_GLSL

// Push constants for the NVG autogate compute pass. Per-frame tube parameters
// and the state buffer address live in FrameGlobalContext. The exposure mirror
// lets the gate measure the same exposed luminance the overlay renders.
struct PostNVGPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    ExposureStateBuffer exposureStateBufferAddr;
    uint srcTexture;
    float dt;
    float exposure;
    uint pad;
};

#endif
