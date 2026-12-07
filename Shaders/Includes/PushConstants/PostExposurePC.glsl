#ifndef BF_GPU_PUSH_CONSTANTS_POST_EXPOSURE_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"
#include "../Common/PostChain.glsl"

#define BF_GPU_PUSH_CONSTANTS_POST_EXPOSURE_PC_GLSL

// Push constants for the histogram / adaptation auto-exposure compute pair.
struct PostExposurePC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    ExposureHistogramBuffer histogramBufferAddr;
    ExposureStateBuffer exposureStateBufferAddr;
    uint srcTexture;
    float exposureEv;
    float dt;
    uint pad;
};

#endif
