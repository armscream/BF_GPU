#ifndef BF_GPU_PUSH_CONSTANTS_PARTICLE_PC_GLSL
#define BF_GPU_PUSH_CONSTANTS_PARTICLE_PC_GLSL

#include "../Common/FrameGlobalContext.glsl"

// Push constant for the billboard draw. The vertex shader resolves the camera
// and the instance buffer through the frame context address.
struct ParticleDrawPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint bucket;
    uint pad;
};

#endif
