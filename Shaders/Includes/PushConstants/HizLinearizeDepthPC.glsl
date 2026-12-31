#ifndef BF_GPU_INCLUDES_PUSH_CONSTANTS_HIZ_LINEARIZE_DEPTH_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PUSH_CONSTANTS_HIZ_LINEARIZE_DEPTH_PC_GLSL

#include "../SharedGpuTypes.glsl"

struct HizLinearizeDepthPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    vec2 outImageSize;
    ForwardPlusTileDepthBuffer tileDepthAddr;
};

#endif