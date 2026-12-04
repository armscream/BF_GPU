#ifndef BF_GPU_INCLUDES_COMMON_ANIMATION_GLSL
#define BF_GPU_INCLUDES_COMMON_ANIMATION_GLSL

#include "../Core.glsl"
#include "Mesh.glsl"

struct GpuVertexSkinData {
    uvec4 boneIndices;
    vec4 boneWeights;
};

struct AnimationComponent {
    uint animationIndex;
    uint frameIndex;
    uint padding0;
    uint padding1;
};

struct GpuAnimationDescriptor {
    uint frameCount;
    uint nodeCount;
    uint globalVertexCount;
    uint globalMeshCount;
    uint globalMeshletCount;
    float durationInSeconds;
    float sampleRate;
    float padding;
};

layout(buffer_reference, std430) readonly restrict buffer VertexSkinDataBuffer     { GpuVertexSkinData data[]; };
layout(buffer_reference, std430) readonly restrict buffer AnimationComponentBuffer { AnimationComponent data[]; };

// Skinned-model contract mirrored from BF_GPU/Gpu_Skin.odin. Addresses are
// typed buffer references so the vertex shader never handles 64-bit integers.
// The palette compute pass (Passes/Animation/SkinPalette.comp) writes one
// mat3x4 per joint; the vertex shader blends four of them per vertex.
struct GpuSkeletonJoint { uvec4 meta; };
struct GpuSkeletonRest {
    vec4 position;
    vec4 rotation;
    vec4 scale;
};
struct GpuClipFrame {
    vec4 position;
    vec4 rotation;
    vec4 scale;
};

layout(buffer_reference, std430) readonly restrict buffer SkeletonJointBuffer { GpuSkeletonJoint data[]; };
layout(buffer_reference, std430) readonly restrict buffer SkeletonRestBuffer  { GpuSkeletonRest data[]; };
layout(buffer_reference, std430) readonly restrict buffer InverseBindBuffer   { mat4 data[]; };
layout(buffer_reference, std430) readonly restrict buffer ClipFrameBuffer     { GpuClipFrame data[]; };
layout(buffer_reference, std430) restrict buffer SkinPaletteBuffer           { mat3x4 data[]; };

struct GpuSkinModel {
    SkeletonJointBuffer skeletonJoints;
    SkeletonRestBuffer skeletonRest;
    InverseBindBuffer skeletonInverseBind;
    ClipFrameBuffer clipFrames;
    VertexSkinDataBuffer skinData;
    SkinPaletteBuffer palette;
    uint jointCount;
    uint frameCount;
    float sampleRate;
    float duration;
    uint frame;
    uint isSkinned;
    uint paletteBase;
    uint pad0;
};
layout(buffer_reference, std430) readonly restrict buffer SkinModelBuffer { GpuSkinModel data[]; };

// Addresses are typed buffer references (the same 8 bytes as the host's u64
// fields), which keeps 64-bit integers out of the shader.
struct GpuAnimationAddresses {
    uint isReady;
    uint padding;
    VertexSkinDataBuffer vertexSkinData;
    NodeBuffer nodeTransforms;
    MeshColliderBuffer frameGlobalColliders;
    MeshColliderBuffer frameMeshColliders;
    MeshletColliderBuffer frameMeshletColliders;
    GpuAnimationDescriptor descriptor;
    GpuMeshCollider globalCollider;
};
layout(buffer_reference, std430) readonly restrict buffer AnimationAddressBuffer   { GpuAnimationAddresses data[]; };

#define GET_SKIN_DATA(addr, idx)        (addr).data[idx]
#define GET_ANIM_COMP(addr, idx)        (addr).data[idx]
#define GET_ANIM_ADDRESSES(addr, idx)   (addr).data[idx]
#define GET_SKIN_MODEL(addr, idx)       (addr).data[idx]
#define GET_SKIN_PALETTE(addr, idx)     (addr).data[idx]

#endif