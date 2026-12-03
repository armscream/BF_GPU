#ifndef BF_GPU_PUSH_CONSTANTS_POST_EXPOSURE_PC_GLSL
#define BF_GPU_PUSH_CONSTANTS_POST_EXPOSURE_PC_GLSL

// Push constants for the histogram / adaptation auto-exposure compute pair.
struct PostExposurePC {
    uint64_t frameGlobalContextBufferAddr;
    uint64_t histogramBufferAddr;
    uint64_t exposureStateBufferAddr;
    uint srcTexture;
    float exposureEv;
    float dt;
    uint pad;
};

#endif
