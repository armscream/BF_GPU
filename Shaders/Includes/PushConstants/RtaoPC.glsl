#ifndef BF_GPU_PUSH_CONSTANTS_RTAO_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_PUSH_CONSTANTS_RTAO_PC_GLSL

// Push constants for the hardware ray-traced AO prepass, trace and filter.
// `radius` is in metres; intensity/power match the other AO paths' artistic
// controls.

struct RtaoPrepassPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint width;
    uint height;
};

struct RtaoMainPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    float radius;
    float intensity;
    float power;
    uint width;
    uint height;
    uint tlasValid;
};

struct RtaoFilterPC {
    uint width;
    uint height;
    float depthSensitivity;
    float normalSensitivity;
};

#endif
