#version 460
#extension GL_GOOGLE_include_directive : require

// Screen-space analytic height-fog term. Runs before Composite for the low-tier
// analytic path and the froxel/analytic height-fog blend, writing
// xyz = in-scatter * (1 - transmittance), w = transmittance. Spatial only: no
// temporal history is reprojected, so moving hands and characters cannot smear
// fog between frames.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/PostChain.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/Common/Atmosphere.glsl"
#include "../../Includes/Common/Weather.glsl"
#include "../../Includes/Common/CloudShadow.glsl"
#include "../../Includes/Common/HeightFog.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

layout(set = 0, binding = 3) uniform sampler2D analyticDepth;
layout(set = 0, binding = 8) uniform sampler2DArray analyticShadow;
layout(set = 0, binding = 14) uniform sampler2DArray analyticShadowDynamic;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outFog;

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    float depth = texture(analyticDepth, outUV).r;
    outFog = bf_height_fog_term(
        outUV, depth, ctx, pc.param, ctx.data.shadowCascadeBufferAddr,
        analyticShadow, analyticShadowDynamic);
}
