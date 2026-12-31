#ifndef BF_GPU_PUSH_CONSTANTS_SUN_CONTACT_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_PUSH_CONSTANTS_SUN_CONTACT_PC_GLSL

// Push constants for the sun screen-space contact-shadow march and spatial
// filter. Thickness is a fraction of the remaining non-linear depth (see
// Bend Studio's SurfaceThickness); `steps` is the cost knob.

struct SunContactPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    float surfaceThickness;
    float bilinearThreshold;
    float strength;
    float fadeSamples;
    uint steps;
    uint pad;
};

#endif
