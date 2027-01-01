#ifndef BF_GPU_INCLUDES_COMMON_MESH_GLSL
#define BF_GPU_INCLUDES_COMMON_MESH_GLSL

#include "../Core.glsl"
#include "Transform.glsl"

// COMPACT VERTEX LAYOUT
//
// The cooked vertex data is quantized. Positions and UVs are 16-bit
// unorm values, normals and tangents are octahedral encoded into bytes.
// Everything is packed into 32-bit words because 16-bit and 8-bit
// storage buffers are optional Vulkan features that the renderer does
// not enable.
//
//   GpuVertexPosition (8 bytes)
//     packed.x = (x_u16 << 16) | y_u16
//     packed.y = (z_u16 << 16) | packed_index_u16
//
//   GpuVertexAttributes (8 bytes)
//     packed.x = normal_oct_x | normal_oct_y << 8
//              | tangent_oct_x << 16 | tangent_oct_y << 24
//     packed.y = uv_x_u16 | uv_y_u16 << 16
//
// The tangent octahedral Y byte carries the handedness in bit 0.

struct GpuVertexPosition {
    uvec2 packed;
};

struct GpuVertexAttributes {
    uvec2 packed;
};

// GpuMeshDequant turns the quantized fields back into model space.
struct GpuMeshDequant {
    vec4 positionScale; // xyz = per-unit scale
    vec4 positionBias;  // xyz = minimum
    vec4 uvScale;       // xy  = per-unit scale
    vec4 uvBias;        // xy  = minimum
};

#define BF_UNORM16_SCALE (1.0 / 65535.0)

struct GpuMeshCollider {
    vec3 center;
    float radius;
    vec3 aabbMin;
    float padding0;
    vec3 aabbMax;
    float padding1;
};

struct GpuMeshletCollider {
    vec3 center;
    float radius;
    vec3 aabbMin;
    float padding0;
    vec3 aabbMax;
    float padding1;
    vec3 apex;
    float cutoff;
    vec3 axis;
    float padding2;
};

struct MeshDrawDescriptor {
    uint modelIndex;
    uint meshIndex;
    uint lodIndex;
    uint instanceOffset;
    uint maxInstances;
    uint indirectIndex;
    uint isMeshletPipeline;
    // Base into the model's index chain; the draw's firstIndex stays 0.
    uint indexBase;
};

struct GpuMeshletDrawDescriptor {
    uint meshletOffset;
    uint meshletCount;
    uint materialIndex;
    uint padding;
};

struct GpuMeshletDescriptor {
    uint vertexIndicesOffset;
    uint vertexCount;
    uint triangleIndicesOffset;
    uint triangleCount;
};

// Mirrors Gpu_LOD_Descriptor in BF_GPU/Gpu_Types.odin. Four descriptors
// are laid out per mesh (one per LOD bucket) starting at
// GpuModelAddresses::lodDescriptors. targetError is the cooked geometric
// error of that LOD relative to the base mesh.
struct GpuLodDescriptor {
    uint indexOffset;
    uint indexCount;
    int vertexOffset;
    float targetError;
};

struct DebugMeshletInstance {
    uint entityId;
    uint globalMeshletIdx;
};

layout(buffer_reference, std430) readonly restrict buffer PositionBuffer         { GpuVertexPosition data[]; };
layout(buffer_reference, std430) readonly restrict buffer AttributeBuffer        { GpuVertexAttributes data[]; };

// Optional per-vertex foliage wind payload (formats.Gpu_Vertex_Wind).
// pivot is the model-space limb base; packed holds unorm8 branch, trunk, droop
// weights and phase; extra holds unorm8 interior clump shadow (255 = lit) in
// bits 0..7, the leaf-card flag in bit 8, the per-anchor flutter phase in bits
// 9..16 and limb geodesic distance in millimetres in bits 17..31. pad0 packs
// the per-branch local sway coefficients as two int16 (/4096), pad1 holds the
// leaf distal reach in metres and pad2 = 1 marks payloads with local data. The
// struct pads to a 32-byte std430 stride (see Gpu_Vertex_Wind in bmesh.odin).
struct GpuVertexWind {
    vec3 pivot;
    uint packed;
    uint extra;
    uint pad0;
    uint pad1;
    uint pad2;
};
layout(buffer_reference, std430) readonly restrict buffer VertexWindBuffer     { GpuVertexWind data[]; };

// One placement of a model base mesh (BMODEL_Mesh_Instance). transform maps
// the shared base mesh into model space; transformIT is the normal matrix.
// windPivot is model-space, windPacked uses the GpuVertexWind packing and
// windExtra carries the GpuVertexWind.extra geodesic distance bits.
// boundsMin/boundsMax are the placement's model-space AABB and lodMask is the
// set of LODs that carry this placement; culling uses both per placement.
struct GpuMeshInstance {
    mat4 transform;
    mat4 transformIT;
    vec3 windPivot;
    uint windPacked;
    vec3 boundsMin;
    uint lodMask;
    vec3 boundsMax;
    uint windExtra;
};
layout(buffer_reference, std430) readonly restrict buffer MeshInstanceBuffer   { GpuMeshInstance data[]; };

// 64x64 world wind field: per cell (windX, windZ, gust scale, unused).
layout(buffer_reference, std430) readonly restrict buffer WindFieldBuffer     { vec4 data[]; };
// Baked 512x512 cloud-shadow transmittance grid (world XZ window). Written by
// CloudShadow.comp and read through the frame context; non-readonly because
// the bake pass writes it.
layout(buffer_reference, std430) buffer CloudShadowBuffer   { float data[]; };
layout(buffer_reference, std430) readonly restrict buffer IndexBuffer            { uint data[]; };
layout(buffer_reference, std430) readonly restrict buffer DescriptorBuffer       { MeshDrawDescriptor data[]; };
layout(buffer_reference, std430) readonly restrict buffer MeshletDrawDescBuffer  { GpuMeshletDrawDescriptor data[]; };
layout(buffer_reference, std430) readonly restrict buffer MeshletDescBuffer      { GpuMeshletDescriptor data[]; };
layout(buffer_reference, std430) readonly restrict buffer MeshColliderBuffer     { GpuMeshCollider data[]; };
layout(buffer_reference, std430) readonly restrict buffer MeshletColliderBuffer  { GpuMeshletCollider data[]; };
layout(buffer_reference, std430) readonly restrict buffer MeshDequantBuffer      { GpuMeshDequant data[]; };
layout(buffer_reference, std430) readonly restrict buffer LodDescriptorBuffer    { GpuLodDescriptor data[]; };
layout(buffer_reference, std430) readonly restrict buffer VertexIndicesBuffer    { uint data[]; };
layout(buffer_reference, std430) readonly restrict buffer TriangleIndicesBuffer  { uint8_t data[]; };
layout(buffer_reference, std430) readonly restrict buffer DebugMeshletInstanceBuffer    { DebugMeshletInstance data[]; };
layout(buffer_reference, std430) readonly restrict buffer MaterialIndices        { uint data[]; };
layout(buffer_reference, std430) readonly restrict buffer PipelineIndices { uint data[]; };

// Addresses are typed buffer references (the same 8 bytes as the host's u64
// fields), which keeps 64-bit integers out of the shader.
struct GpuModelAddresses {
    PositionBuffer vertexPositions;
    AttributeBuffer vertexAttributes;
    IndexBuffer indices;
    MaterialIndices meshMaterialIndices;
    DescriptorBuffer meshDescriptors;
    MeshColliderBuffer meshColliders;
    LodDescriptorBuffer lodDescriptors;
    VertexIndicesBuffer meshletVertexIndices;
    TriangleIndicesBuffer meshletTriangleIndices;
    MeshletDescBuffer meshletDescriptors;
    MeshletDrawDescBuffer meshletDrawDescriptors;
    MeshletColliderBuffer meshletColliders;
    NodeBuffer nodeTransforms;
    MeshDequantBuffer meshDequant;
    // Optional foliage wind payload and model-level wind parameters.
    VertexWindBuffer vertexWind;

    uint isReady;
    uint vertexCount;
    uint indexCount;
    uint averageLodIndexCount;
    uint meshCount;
    uint meshDequantCount;
    // x = strength, y = speed, z = rolling, w = amplitude.
    vec4 windParams0;
    // x = droop, y = phase, z = base stiffness, w reserved.
    vec4 windParams1;
    // Selects this model's GpuSkinModel entry (0xFFFFFFFF for a static mesh).
    uint skinModelIndex;
    // BMODEL_WIND_FLAG_* bits.
    uint windFlags;
    // Per-mesh-instance transform/wind table; absent on legacy models.
    MeshInstanceBuffer meshInstances;

    GpuMeshCollider globalCollider;
};
layout(buffer_reference, std430) readonly restrict buffer ModelAddressBuffer     { GpuModelAddresses data[]; };

#define GET_PIPELINE_INDEX(addr, idx)         (addr).data[idx]
#define GET_VERTEX_POS(addr, idx)             (addr).data[idx]
#define GET_VERTEX_ATTR(addr, idx)            (addr).data[idx]
#define GET_INDEX(addr, idx)                  (addr).data[idx]
#define GET_DEFUALT_MATERIAL_INDEX(addr, idx)         (addr).data[idx]
#define GET_MODEL_ADDRESSES(addr, idx)        (addr).data[idx]
#define GET_DRAW_DESCRIPTOR(addr, idx)        (addr).data[idx]
#define GET_MESHLET_DRAW_DESC(addr, idx)      (addr).data[idx]
#define GET_MESHLET_DESC(addr, idx)           (addr).data[idx]
#define GET_MESH_COLLIDER(addr, idx)          (addr).data[idx]
#define GET_MESHLET_COLLIDER(addr, idx)       (addr).data[idx]
#define GET_MESH_DEQUANT(addr, idx)           (addr).data[idx]
#define GET_LOD_DESCRIPTOR(addr, idx)         (addr).data[idx]
#define GET_MESHLET_VERTEX_INDEX(addr, idx)   (addr).data[idx]
#define GET_MESHLET_TRIANGLE_INDEX(addr, idx) (addr).data[idx]
#define GET_DEBUG_MESHLET_INSTANCE_BUFFER(addr, idx)  (addr).data[idx]

// ---------------------------------------------------------------------------
// Compact vertex decoding
// ---------------------------------------------------------------------------

// Decode the packed position into model space.
vec3 decodeGpuPosition(GpuVertexPosition v, GpuMeshDequant dq) {
    float x = float(v.packed.x >> 16);
    float y = float(v.packed.x & 0xFFFFu);
    float z = float(v.packed.y >> 16);
    return vec3(x, y, z) * BF_UNORM16_SCALE * dq.positionScale.xyz + dq.positionBias.xyz;
}

// Decode the packed mesh slot out of the position record.
uint decodeGpuMeshIndex(GpuVertexPosition v) {
    return v.packed.y & 0xFFFFu;
}

// Reverses the octahedral projection written by encode_octahedral, including
// the lower-hemisphere fold (the CPU side does the same in oct_byte_decode).
vec3 decodeGpuOctahedral(vec2 e) {
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return n;
}

// Octahedral decode for a byte-encoded normal (full 8-bit precision).
vec3 decodeGpuNormal(GpuVertexAttributes a) {
    float nx = (float(a.packed.x & 0xFFu) / 255.0) * 2.0 - 1.0;
    float ny = (float((a.packed.x >> 8) & 0xFFu) / 255.0) * 2.0 - 1.0;
    vec3 n = decodeGpuOctahedral(vec2(nx, ny));
    float len = length(n);
    return len > 1e-6 ? n / len : vec3(0.0, 0.0, 1.0);
}

// Octahedral decode for the tangent. The Y byte carries the handedness
// in bit 0, so the octahedral value only uses the upper 7 bits.
vec3 decodeGpuTangent(GpuVertexAttributes a) {
    float tx = (float((a.packed.x >> 16) & 0xFFu) / 255.0) * 2.0 - 1.0;
    float ty = (float((a.packed.x >> 24) & 0xFEu) / 254.0) * 2.0 - 1.0;
    vec3 t = decodeGpuOctahedral(vec2(tx, ty));
    float len = length(t);
    return len > 1e-6 ? t / len : vec3(1.0, 0.0, 0.0);
}

// The tangent handedness: +1 when bit 0 is set, -1 otherwise.
float decodeGpuHandedness(GpuVertexAttributes a) {
    return ((a.packed.x >> 24) & 1u) != 0u ? 1.0 : -1.0;
}

// Decode the packed UV into texture space.
vec2 decodeGpuUV(GpuVertexAttributes a, GpuMeshDequant dq) {
    float u = float(a.packed.y & 0xFFFFu);
    float v = float((a.packed.y >> 16) & 0xFFFFu);
    return vec2(u, v) * BF_UNORM16_SCALE * dq.uvScale.xy + dq.uvBias.xy;
}

#endif