#ifndef BF_GPU_INCLUDES_COMMON_CULLING_GLSL
#define BF_GPU_INCLUDES_COMMON_CULLING_GLSL

#include "../Core.glsl"
#include "Mesh.glsl"
#include "IndirectCommand.glsl"

#define PIPELINE_TRADITIONAL 0u
#define PIPELINE_MESHLET     1u
#define PIPELINE_COUNT 2u

#define MATERIAL_RENDER_COUNT 8u

struct VisibleModelData { 
    uint entityId; 
    uint modelIndex;
};

struct ModelAllocationInfo {
    uint maxInstances;
    uint meshAllocationOffset;
    uint meshAllocationCount;
    uint lodCount; // baked LOD levels for this model
    // Per-model overrides from Core.Asset_LOD_Settings. A leading
    // lodDistance[0] of zero keeps the cooked-error selector; lodBias is
    // added to the frame bias. cullDistance <= 0 disables the distance cull;
    // lodOverride != INVALID_INDEX pins the level.
    float lodBias;
    float cullDistance;
    uint lodOverride;
    float lodDistance[4];
    // Billboard/imposter proxy thresholds (0 disables) and bindless texture
    // indices. The geometry LOD selector keeps the coarsest baked level until a
    // proxy pass consumes these.
    float billboardDistance;
    float imposterDistance;
    uint billboardTexture;
    uint imposterTexture;
    // 0 = mesh, 1 = billboard proxy, 2 = imposter proxy. Non-zero skips the
    // mesh draws; a proxy pass renders the quad.
    uint proxyMode;
    uint _padProxy;
};

// BfProxyMode resolves the proxy render mode for one instance at `distance`:
// 0 = mesh, 1 = billboard, 2 = imposter. A pinned proxyMode wins; otherwise the
// billboard/imposter distance thresholds (0 disables) pick the mode. The CPU
// keeps an identical helper so the mesh suppress and proxy draw agree.
uint BfProxyMode(ModelAllocationInfo a, float distance) {
    if (a.proxyMode != 0u) return a.proxyMode;
    if (a.imposterDistance > 0.0 && distance >= a.imposterDistance) return 2u;
    if (a.billboardDistance > 0.0 && distance >= a.billboardDistance) return 1u;
    return 0u;
}

struct MeshAllocationInfo { 
    uint descriptorIndex; 
    uint materialClass;
    uint shadowClass;
    uint instanceStart;
    uint instanceCount;
    uint indirectIndices[PIPELINE_COUNT][MATERIAL_RENDER_COUNT];
    uint instanceOffsets[PIPELINE_COUNT][MATERIAL_RENDER_COUNT];
    uint activeTypes[PIPELINE_COUNT][MATERIAL_RENDER_COUNT];
};

layout(buffer_reference, std430) readonly restrict buffer ModelAllocBuffer   { ModelAllocationInfo data[]; };
layout(buffer_reference, std430) readonly restrict buffer MeshAllocBuffer    { MeshAllocationInfo data[]; };
layout(buffer_reference, std430) restrict buffer VisibleModelList            { VisibleModelData data[]; };

// GPU_Model_ID is a 1-based store slot (slot 0 is the reserved sentinel), but
// the model-allocation table is a densely packed per-model array with no
// sentinel entry: its slot N belongs to GPU_Model_ID N + 1. This is the only
// accessor for it; the raw id form silently read the neighbour model's mesh /
// command ranges and drew the mesh with the wrong material.
#define GET_MODEL_ALLOC_BY_ID(addr, modelId) (addr).data[(modelId) - 1u]
#define GET_MESH_ALLOC(addr, idx)       (addr).data[idx]
#define GET_VISIBLE_MODEL(addr, idx)    VisibleModelList(addr).data[idx]

#define GET_DISPATCH_CMD(addr)          GET_VK_DISPATCH_CMD(addr)
#define GET_TRADITIONAL_CMD(addr, idx)  GET_VK_DRAW_INDEXED_CMD(addr, idx)
#define GET_MESHLET_CMD(addr, idx)      GET_VK_MESH_TASKS_CMD(addr, idx)

// ---------------------------------------------------------------------------
// GPU culling counters. One host-visible u32 array per frame in flight, cleared
// by GeometryCullingCommandReset and bumped by every culling pass. The index
// order matches Culling_Gpu_Stats in BF_GPU/Culling_Hierarchy.odin.
// ---------------------------------------------------------------------------
// Every hierarchy level reports candidates, visible survivors, and the two
// rejection reasons the GPU chain can produce (frustum and Hi-Z occlusion).
// The meshlet slots are reserved for BF_GPU_Mesh; a traditional-only scene
// leaves them at zero and the host reports the level inactive.
#define CULLING_STAT_CHUNK_CANDIDATES        0u
#define CULLING_STAT_CHUNK_VISIBLE           1u
#define CULLING_STAT_CHUNK_FRUSTUM_CULLED    2u
#define CULLING_STAT_CHUNK_OCCLUSION_CULLED  3u
#define CULLING_STAT_MODEL_CANDIDATES        4u
#define CULLING_STAT_MODEL_VISIBLE           5u
#define CULLING_STAT_MODEL_FRUSTUM_CULLED    6u
#define CULLING_STAT_MODEL_OCCLUSION_CULLED  7u
#define CULLING_STAT_MESH_CANDIDATES         8u
#define CULLING_STAT_MESH_VISIBLE            9u
#define CULLING_STAT_MESH_FRUSTUM_CULLED    10u
#define CULLING_STAT_MESH_OCCLUSION_CULLED  11u
#define CULLING_STAT_MESHLET_CANDIDATES     12u
#define CULLING_STAT_MESHLET_VISIBLE        13u
#define CULLING_STAT_MESHLET_FRUSTUM_CULLED 14u
#define CULLING_STAT_MESHLET_OCCLUSION_CULLED 15u
// Clustered Forward+ light culling (Stages 6, 9b). One invocation owns one
// cluster (a screen tile x depth slice), so TILE_COUNT is the number of
// clusters and MAX_PER_TILE is the largest per-cluster stored range.
#define CULLING_STAT_TILE_COUNT                  16u
#define CULLING_STAT_POINT_LIGHT_ADMITTED        17u
#define CULLING_STAT_POINT_LIGHT_OVERFLOW        18u
#define CULLING_STAT_POINT_LIGHT_MAX_PER_TILE    19u
#define CULLING_STAT_SPOT_LIGHT_ADMITTED         20u
#define CULLING_STAT_SPOT_LIGHT_OVERFLOW         21u
#define CULLING_STAT_SPOT_LIGHT_MAX_PER_TILE     22u
// LOD selection histogram. Every visible mesh bumps the bucket the selector
// picked; the host reports the distribution alongside the culling counters.
#define CULLING_STAT_LOD_0                       23u
#define CULLING_STAT_LOD_1                       24u
#define CULLING_STAT_LOD_2                       25u
#define CULLING_STAT_LOD_3                       26u
// Stage 9c tile-list overflow: one bump per column whose admitted list exceeded
// the per-tile cap and therefore took the full-pool fallback.
#define CULLING_STAT_FORWARD_PLUS_TILE_OVERFLOW   27u
// Terrain level. TerrainCull.comp reports candidates + frustum rejections when
// it runs without a following compaction; TerrainHzbCulling.comp reports all
// four when it compacts (candidates/frustum derived from the chunk and candidate
// counts). Visible is the post-occlusion survivor count.
#define CULLING_STAT_TERRAIN_CANDIDATES       28u
#define CULLING_STAT_TERRAIN_VISIBLE          29u
#define CULLING_STAT_TERRAIN_FRUSTUM_CULLED   30u
#define CULLING_STAT_TERRAIN_OCCLUSION_CULLED 31u
#define CULLING_STAT_COUNT                       32u

layout(buffer_reference, std430) restrict buffer CullingStatsBuffer { uint data[]; };

// The address is 0 when the host could not create the counters; the shaders
// then skip the atomics so an optional diagnostic never breaks culling.
#define CULLING_STAT_ADD(addr, idx) \
    { atomicAdd((addr).data[idx], 1u); }

// Max variant used by the light culling pass for the per-tile high-water mark.
#define CULLING_STAT_MAX(addr, idx, value) \
    { atomicMax((addr).data[idx], (value)); }

// Bulk-add variant: the light culling workgroup publishes its whole tile in
// one atomic instead of one per admitted light.
#define CULLING_STAT_ADD_N(addr, idx, value) \
    { atomicAdd((addr).data[idx], (value)); }

#endif