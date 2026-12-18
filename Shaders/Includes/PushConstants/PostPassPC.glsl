#ifndef BF_GPU_PUSH_CONSTANTS_POST_PASS_PC_GLSL
#include "../Common/FrameGlobalContext.glsl"
#include "../Common/PostChain.glsl"

#define BF_GPU_PUSH_CONSTANTS_POST_PASS_PC_GLSL

// Push constants shared by the sky, bloom, SSAO, composite and FXAA passes. The
// post pipeline layouts declare exactly sizeof(PostPassPC) bytes, so the range
// is fully written by each draw (BestPractices-PushConstants).
//
// exposureStateBufferAddr is non-zero only when the histogram auto-exposure
// pass produced an adapted value; the composite then reads it instead of the
// `exposure` fallback. `tonemap` selects the display transform, `flags`
// carries the SSAO-active and debug-overlay bits, and `debugView` is the
// Core.Debug_View ordinal the composite branches on (0 = Off).

struct PostPassPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    ExposureStateBuffer exposureStateBufferAddr;
    uint srcTexture;
    uint auxTexture;
    float param;
    float param2;
    float exposure;
    uint tonemap;
    uint flags;
    uint debugView;
    float colorSaturation;
    float colorContrast;
    float colorBrightness;
    float colorGamma;
    float vignetteIntensity;
    float vignetteRadius;
    float colorTintR;
    float colorTintG;
    float colorTintB;
    float antiGammaBlackFloor;
    float antiGammaNoiseStrength;
    float antiGammaNoiseKnee;
    float scopeCenterX;
    float scopeCenterY;
    float scopeRadius;
    float scopeSoftness;
    float scopeMagnification;
    float scopePad;
};

#endif
