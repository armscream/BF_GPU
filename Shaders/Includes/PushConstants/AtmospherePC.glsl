#ifndef BF_GPU_PUSH_CONSTANTS_ATMOSPHERE_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_PUSH_CONSTANTS_ATMOSPHERE_PC_GLSL

// Push constants shared by the atmosphere LUT bake compute passes.
struct AtmospherePC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint width;
    uint height;
    uint depth;
    uint flags;            // bit 0: low-tier (fewer samples / smaller loops)
    float cameraAltitude;  // metres above the planet surface
    float pad0;
    float pad1;
    float pad2;
};

#endif
