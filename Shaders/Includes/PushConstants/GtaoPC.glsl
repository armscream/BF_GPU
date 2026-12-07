#ifndef BF_GPU_PUSH_CONSTANTS_GTAO_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_PUSH_CONSTANTS_GTAO_PC_GLSL

// Push constants for the GTAO horizon pass and its edge-aware denoise. The
// pipelines declare exactly this size, separate from the shared post block.
// `radius` is in metres; `slices` and `steps` are the cost knobs.

struct GtaoPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    float radius;
    float intensity;
    float power;
    uint slices;
    uint steps;
    uint pad;
};

#endif
