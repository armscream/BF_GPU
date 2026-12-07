#ifndef BF_GPU_INCLUDES_PC_TRADITIONAL_MESHLET_PASS_GLSL
#include "../Common/FrameGlobalContext.glsl"
#include "../Common/ShadowCascade.glsl"

#define BF_GPU_INCLUDES_PC_TRADITIONAL_MESHLET_PASS_GLSL

#include "../SharedGpuTypes.glsl"

// Offsets matter: the cascade-buffer address must land on 32 to match the
// host struct. The per-cascade matrices live in a storage buffer so the push
// constant stays small enough for the 128-byte minimum limit.
struct TraditionalMeshletPassPC {
    FrameContextBuffer frameGlobalContextBufferAddr;
    uint baseDescriptorOffset;
    uint materialRenderType;
    uint disableConeCulling;
    // 1 = a shadow map was rendered this frame and may be sampled,
    // 0 = no shadow term. The map itself is a static array binding (set 2).
    uint shadowEnabled;
    // 0 = swapchain shading, 1 = shadow-map depth only.
    uint renderMode;
    // Shadow quality preset (0/1/4/9). Selects the PCSS tap count.
    uint shadowPcfTaps;
    // Device address of Gpu_Shadow_Cascade_Data (see ShadowCascade.glsl).
    ShadowCascadeBuffer shadowCascadeBufferAddr;
    // Cascade index the shadow vertex pass renders into.
    uint shadowCascadeIndex;
    // Entity id to shade instead of the instance-buffer entry, or
    // INVALID_INDEX. Used by the sorted transparent per-instance draws.
    uint overrideEntity;
    // Device address of the compact draw-descriptor index buffer, or 0 when
    // the indirect draw consumes the sparse candidate commands directly.
    CompactDescriptorIndexBuffer compactDescriptorBufferAddr;
    // Geometry debug view selector (Core.Debug_View ordinal); 0 = Off.
    uint debugView;
    // Traditional shading toggles (BF_SHADING_*).
    uint shadingFlags;
    // Per-cascade shadow culling outputs (BF_GPU_SHADOW_CASCADE_CULL). When
    // shadowInstanceBufferAddr != 0 the shadow pass reads instances from the
    // cascade's compacted list, indexed as
    // desc.instanceOffset + shadowCascadeIndex * shadowInstanceStride + instance.
    // The descriptor is resolved from the draw group table (gl_DrawID).
    ShadowInstanceBuffer shadowInstanceBufferAddr;
    ShadowDrawGroupBuffer shadowDrawGroupBufferAddr;
    uint shadowInstanceStride;
};

#endif
