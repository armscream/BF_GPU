#ifndef BF_GPU_INCLUDES_COMMON_SHADOW_CASCADE_GLSL
#define BF_GPU_INCLUDES_COMMON_SHADOW_CASCADE_GLSL

// Per-frame directional cascade table shared by the shadow vertex pass (one
// matrix) and the shading pass (all matrices + PCSS parameters). The host
// uploads one Gpu_Shadow_Cascade_Data value through a storage buffer and puts
// its device address in the push constant.
struct ShadowCascadeData {
    mat4 viewProj[4];
    // Far view-depth of each cascade (positive view-space units).
    vec4 splitDistance;
    // World units per shadow-map texel, per cascade.
    vec4 texelWorld;
    // Full world-space width of the fitted cascade, per cascade.
    vec4 extent;
    // Orthographic light-view near/far distances, per cascade.
    vec4 depthNear;
    vec4 depthFar;
    // x = active cascade count, y = tan(angular_radius) * softness,
    // z = cascade blend band (fraction), w = maximum PCSS radius in UV.
    vec4 params;
};

layout(buffer_reference, std430) readonly buffer ShadowCascadeBuffer {
    ShadowCascadeData data;
};

// Draw-group table row. Only descriptorIndex is read by the vertex pass; the
// shadow culler reads the instance range too.
struct ShadowDrawGroup {
    uint commandIndex;
    uint instanceOffset;
    uint instanceCapacity;
    uint descriptorIndex;
    uint materialClass;
    uint pipeline;
};
layout(buffer_reference, std430) readonly restrict buffer ShadowDrawGroupBuffer { ShadowDrawGroup data[]; };

// Per-cascade compact instance list (one u32 payload per slot).
layout(buffer_reference, std430) restrict buffer ShadowInstanceBuffer { uint data[]; };

#define GET_SHADOW_CASCADE(addr) (addr).data

#endif
