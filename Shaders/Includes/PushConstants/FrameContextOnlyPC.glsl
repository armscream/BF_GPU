#ifndef BF_GPU_INCLUDES_PUSH_CONSTANTS_FRAME_CONTEXT_ONLY_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"

#define BF_GPU_INCLUDES_PUSH_CONSTANTS_FRAME_CONTEXT_ONLY_PC_GLSL

#include "../SharedGpuTypes.glsl"

// Push constant for compute passes that only need the frame global context
// device address (e.g. Forward+ light culling).
struct FrameContextOnlyPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
};

#endif
