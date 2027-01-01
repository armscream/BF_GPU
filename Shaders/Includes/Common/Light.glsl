#ifndef BF_GPU_INCLUDES_COMMON_LIGHT_GLSL
#define BF_GPU_INCLUDES_COMMON_LIGHT_GLSL

#include "../Core.glsl"

// Light pool layouts. Every struct is 64 bytes so the std430 array stride
// matches the host struct in BF_GPU/Gpu_Types.odin and stays a power of two.

struct GpuDirectionalLight {
    // xyz: unit direction toward the light. w: intensity.
    vec4 directionIntensity;
    // rgb: linear colour. a: unused.
    vec4 colour;
    // x: shadow map index (INVALID_INDEX when unused).
    // y: GPU_LIGHT_FLAG_CAST_SHADOW. z/w: reserved.
    uvec4 flags;
    vec4 padding;
};

struct GpuPointLight {
    // xyz: world position. w: influence radius.
    vec4 positionRadius;
    // rgb: linear colour. w: intensity.
    vec4 colourIntensity;
    // x: shadow map index (INVALID_INDEX until point shadows exist).
    // y: GPU_LIGHT_FLAG_CAST_SHADOW. z/w: reserved.
    uvec4 flags;
    vec4 padding;
};

struct GpuSpotLight {
    // xyz: world position. w: range.
    vec4 positionRadius;
    // xyz: unit cone direction (light forward). w: cos(outer cone).
    vec4 directionCosOuter;
    // rgb: linear colour. w: intensity.
    vec4 colourIntensity;
    // x: cos(inner cone). y: falloff exponent. z: shadow map index.
    // w: GPU_LIGHT_FLAG_CAST_SHADOW.
    vec4 coneParams;
};

#define GPU_LIGHT_FLAG_CAST_SHADOW 1u

// Forward+ clusters. One 16x16 screen tile x one exponential view-depth
// slice. Each cluster stores a contiguous range into two global light-index
// pools (point and spot), so no single cluster is capped at a fixed light
// count. Mirrors the constants in Gpu_Types.odin.
#define FORWARD_PLUS_TILE_SIZE                       16u
#define FORWARD_PLUS_CLUSTER_SLICES                  16u
#define FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR       8u
#define FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR        4u
// Per-cluster budget ceiling; mirrors FORWARD_PLUS_CLUSTER_*_LIST_MAX in
// Gpu_Types.odin. The host sizes the pool to the same budget.
#define FORWARD_PLUS_CLUSTER_POINT_LIST_MAX          32u
#define FORWARD_PLUS_CLUSTER_SPOT_LIST_MAX           32u

struct ForwardPlusClusterRange {
    uint pointOffset;
    uint pointCount;
    uint spotOffset;
    uint spotCount;
    // Non-zero when depth-bounded culling truncated this cluster's light list
    // (or skipped it). Shading ignores it; the froxel volume pass falls back to
    // the full light pools so volumetric lighting matches the unbounded range.
    uint boundsCulled;
};

layout(buffer_reference, std430) readonly restrict buffer DirectionalLightPool { GpuDirectionalLight data[]; };
layout(buffer_reference, std430) readonly restrict buffer PointLightPool       { GpuPointLight data[]; };
layout(buffer_reference, std430) readonly restrict buffer SpotLightPool        { GpuSpotLight data[]; };

layout(buffer_reference, std430) restrict buffer ForwardPlusClusterRangeBuffer { ForwardPlusClusterRange data[]; };
layout(buffer_reference, std430) restrict buffer ForwardPlusLightIndexBuffer   { uint data[]; };
layout(buffer_reference, std430) restrict buffer ForwardPlusOverflowBuffer     { uint data[]; };

// Stage 9c tile prefilter lists. One index list per light type plus two
// counters per tile (point at 2*tile, spot at 2*tile+1). A counter equal to
// TILE_LIGHT_OVERFLOW makes the per-cluster pass fall back to the full pool.
layout(buffer_reference, std430) restrict buffer ForwardPlusTileIndexBuffer   { uint data[]; };
layout(buffer_reference, std430) restrict buffer ForwardPlusTileCountBuffer   { uint data[]; };
// Per-tile max opaque view depth for depth-bounded cluster culling.
layout(buffer_reference, std430) restrict buffer ForwardPlusTileDepthBuffer   { float data[]; };
// Compact active-cluster queue. The state buffer starts with a
// VkDispatchIndirectCommand for vkCmdDispatchIndirect, followed by the build
// counter (atomic during the tile pass) and the active count consumed by the
// compacted cluster pass. The tile pass resets buildCount indirectly through
// the finalize dispatch, which also writes the indirect group count.
struct ForwardPlusClusterQueueState {
    uint groupCountX;
    uint groupCountY;
    uint groupCountZ;
    uint buildCount;
    uint activeCount;
};
layout(buffer_reference, std430) restrict buffer ForwardPlusClusterQueueBuffer      { uint data[]; };
layout(buffer_reference, std430) restrict buffer ForwardPlusClusterQueueStateBuffer { ForwardPlusClusterQueueState data; };

#define GET_DIRECTIONAL_LIGHT(addr, idx) (addr).data[idx]
#define GET_POINT_LIGHT(addr, idx)       (addr).data[idx]
#define GET_SPOT_LIGHT(addr, idx)        (addr).data[idx]

#define GET_CLUSTER_RANGE(addr, idx)     (addr).data[idx]
#define GET_CLUSTER_POINT_INDEX(addr, idx) (addr).data[idx]
#define GET_CLUSTER_SPOT_INDEX(addr, idx)  (addr).data[idx]
#define GET_FORWARD_PLUS_OVERFLOW(addr)   (addr).data[0]

#define GET_TILE_POINT_INDEX(addr, idx)   (addr).data[idx]
#define GET_TILE_SPOT_INDEX(addr, idx)    (addr).data[idx]
#define GET_TILE_POINT_COUNT(addr, tile)  (addr).data[(tile) * 2u]
#define GET_TILE_SPOT_COUNT(addr, tile)   (addr).data[(tile) * 2u + 1u]

// Slice for a view-space depth (positive distance along the camera forward
// axis) under the exponential depth partition used by the culling pass.
uint ForwardPlusSliceFromViewDepth(uint sliceCount, float viewDepth, float nearZ, float farZ) {
    if (sliceCount <= 1u || nearZ <= 0.0 || farZ <= nearZ || viewDepth <= nearZ) {
        return 0u;
    }
    float t = log(viewDepth / nearZ) / log(farZ / nearZ);
    return min(uint(max(t, 0.0) * float(sliceCount)), sliceCount - 1u);
}

// Cluster index for a pixel. Shared by the shading pass and the light
// complexity debug view so both resolve the same cluster.
uint ForwardPlusClusterIndex(
    uint tileSize, uint tileCountX, uint tileCountY, uint sliceCount,
    vec2 fragCoord, float viewDepth, float nearZ, float farZ
) {
    uvec2 tile = uvec2(fragCoord) / max(tileSize, 1u);
    tile.x = min(tile.x, tileCountX - 1u);
    tile.y = min(tile.y, tileCountY - 1u);
    uint slice = ForwardPlusSliceFromViewDepth(sliceCount, viewDepth, nearZ, farZ);
    return (slice * tileCountY + tile.y) * tileCountX + tile.x;
}

#endif
