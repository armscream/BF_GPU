#ifndef BF_GPU_INCLUDES_COMMON_ANIMATION_GLSL
#define BF_GPU_INCLUDES_COMMON_ANIMATION_GLSL

#include "../Core.glsl"
#include "Mesh.glsl"

struct GpuVertexSkinData {
    uint indices; // four u8 joint indices
    uint weights; // four unorm8 weights
};

void skin_decode_indices(GpuVertexSkinData s, out uint outIdx[4]) {
    outIdx[0] = s.indices & 0xFFu;
    outIdx[1] = (s.indices >> 8u) & 0xFFu;
    outIdx[2] = (s.indices >> 16u) & 0xFFu;
    outIdx[3] = (s.indices >> 24u) & 0xFFu;
}

void skin_decode_weights(GpuVertexSkinData s, out float outW[4]) {
    outW[0] = float(s.weights & 0xFFu) / 255.0;
    outW[1] = float((s.weights >> 8u) & 0xFFu) / 255.0;
    outW[2] = float((s.weights >> 16u) & 0xFFu) / 255.0;
    outW[3] = float((s.weights >> 24u) & 0xFFu) / 255.0;
    float sum = outW[0] + outW[1] + outW[2] + outW[3];
    if (sum > 1e-6) {
        float inv = 1.0 / sum;
        outW[0] *= inv; outW[1] *= inv; outW[2] *= inv; outW[3] *= inv;
    }
}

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
    VertexSkinDataBuffer skinData;
    uint jointCount;
    uint clipBase;
    uint clipCount;
    uint isSkinned;
};
layout(buffer_reference, std430) readonly restrict buffer SkinModelBuffer { GpuSkinModel data[]; };

#define SKIN_MAX_BLEND_CLIPS 4u
#define SKIN_MAX_HIDDEN_BONES 8u
#define SKIN_MAX_LOOK_AT_BONES 4u
struct GpuSkinInstance {
    uint skinModelIndex;
    uint paletteBase;
    uint jointCount;
    uint clipCount;
    // Scalar arrays keep the std430 stride compact and match the Odin
    // Gpu_Skin_Instance layout.
    uint clipIndex[SKIN_MAX_BLEND_CLIPS];
    float clipWeight[SKIN_MAX_BLEND_CLIPS];
    float clipStart[SKIN_MAX_BLEND_CLIPS];
    float playRate;
    float pad0;
    uint hiddenJoints[SKIN_MAX_HIDDEN_BONES];
    uint lookAtCount;
    uint lookAtJoint[SKIN_MAX_LOOK_AT_BONES];
    float lookAtRotation[SKIN_MAX_LOOK_AT_BONES * 4u];
};
layout(buffer_reference, std430) readonly restrict buffer SkinInstanceBuffer { GpuSkinInstance data[]; };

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
#define GET_SKIN_INSTANCE(addr, idx)    (addr).data[idx]
#define GET_SKIN_PALETTE(addr, idx)     (addr).data[idx]

#endif