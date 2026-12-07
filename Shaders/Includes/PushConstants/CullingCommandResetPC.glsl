#ifndef BF_GPU_INCLUDES_PUSH_CONSTANTS_CULLING_COMMAND_RESET_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PUSH_CONSTANTS_CULLING_COMMAND_RESET_PC_GLSL

#include "../SharedGpuTypes.glsl"

struct CullingCommandResetPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
};

#endif