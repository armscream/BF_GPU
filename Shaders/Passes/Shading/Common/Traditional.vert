#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_ARB_shader_draw_parameters : require

#include "../../../Includes/Core.glsl"
#include "../../../Includes/Common/Visibility.glsl"
#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Camera.glsl"
#include "../../../Includes/Common/Mesh.glsl"
#include "../../../Includes/Common/Model.glsl"
#include "../../../Includes/Common/Transform.glsl"
#include "../../../Includes/Common/Animation.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/Common/IndirectCommand.glsl"
#include "../../../Includes/Common/ShadowCascade.glsl"

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec4 outTangent;
layout(location = 2) out vec2 outUV;
layout(location = 3) out flat uvec3 outId; // (PackedEntity, Material, PartialPayload)
layout(location = 4) out vec3 outWorldPos;

#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

// Mirrors Gpu_Draw_Group (Gpu_Types.odin). The buffer-reference block comes
// from Common/ShadowCascade.glsl; the per-cascade shadow command list is
// emitted in draw-group order, so gl_DrawID names the group directly.

void main() {
    FrameGlobalContext ctx = GET_FRAME_CONTEXT(pc.frameGlobalContextBufferAddr);

    // 1. Fetch Draw Descriptor
    //    Direct draws (sorted transparent) name the descriptor explicitly.
    //    Indirect draws resolve it through the compact descriptor index the
    //    compaction pass wrote for gl_DrawID; when compaction is unavailable
    //    the address is 0 and the sparse candidate order is still used.
    //    The per-cascade shadow cull path emits commands in draw-group order,
    //    so it resolves the descriptor straight from the group table.
    uint descriptorIndex = pc.baseDescriptorOffset;
    if (pc.renderMode == 0u || pc.renderMode == 1u) {
        if (pc.renderMode == 1u && BF_BUFFER_PRESENT(pc.shadowDrawGroupBufferAddr)) {
            descriptorIndex = (pc.shadowDrawGroupBufferAddr).data[gl_DrawIDARB].descriptorIndex;
        } else if (BF_BUFFER_PRESENT(pc.compactDescriptorBufferAddr)) {
            // The compact descriptor list is split by material class, the same
            // as the command list, so the class region base is added here.
            descriptorIndex = GET_COMPACT_DESCRIPTOR_INDEX(
                pc.compactDescriptorBufferAddr,
                pc.baseDescriptorOffset + gl_DrawIDARB
            );
        } else {
            descriptorIndex += gl_DrawIDARB;
        }
    }
    MeshDrawDescriptor desc = GET_DRAW_DESCRIPTOR(ctx.globalIndirectCommandDescriptorBufferAddr, descriptorIndex);

    // 2. Fetch Instance and Entity ID
    uint entityId;
    if (pc.overrideEntity != INVALID_INDEX) {
        // Sorted transparent pass: the draw names the instance directly, so
        // the culled instance range is not consulted.
        entityId = pc.overrideEntity;
    } else {
        // Per-cascade shadow culling rewrites each cascade's instance list; the
        // cascade region base is added so the shared descriptor still names the
        // command's local range.
        uint instanceIndex = desc.instanceOffset + gl_InstanceIndex;
        uint rawEntityData;
        if (pc.renderMode == 1u && BF_BUFFER_PRESENT(pc.shadowInstanceBufferAddr)) {
            instanceIndex = desc.instanceOffset + pc.shadowCascadeIndex * pc.shadowInstanceStride + gl_InstanceIndex;
            rawEntityData = (pc.shadowInstanceBufferAddr).data[instanceIndex];
        } else {
            rawEntityData = (ctx.globalInstanceIndexBufferAddr).data[instanceIndex];
        }
        entityId = rawEntityData & ~(1u << 31); // Clear the culling bit mask
    }

    // An instance slot that was never written (or was reclaimed by a mid-stream
    // instance-range reassignment) holds INVALID_INDEX; masking bit 31 above
    // leaves 0x7FFFFFFF, which would index the sparse maps far out of bounds and
    // fault the device. Emit a degenerate vertex instead. Real entity ids never
    // reach this value.
    if (entityId == 0x7FFFFFFFu) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return;
    }

    // 3. Fetch Model Component & Material Lookup
    uint modelDenseIndex = GET_SPARSE_INDEX(ctx.modelSparseMapBufferAddr, entityId);
    uint transformDenseIndex = GET_SPARSE_INDEX(ctx.transformSparseMapBufferAddr, entityId);

    if (transformDenseIndex == INVALID_INDEX || modelDenseIndex == INVALID_INDEX) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return; 
    }

    ModelComponent comp = GET_MODEL_COMP(ctx.modelBufferAddr, modelDenseIndex);
    
    // 4. Fetch Model Addresses & Raw Vertex Data
    GpuModelAddresses addrs = GET_MODEL_ADDRESSES(ctx.modelAddressBufferAddr, desc.modelIndex);
    // The culling passes skip a model whose payload has not uploaded; a draw can
    // still slip through (e.g. the CPU visibility bridge) before the address
    // table is ready, and reading geometry through a null device address would
    // fault the device. Degenerate the vertex instead.
    if (addrs.isReady == 0) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return;
    }

    // A draw can name a model that no longer matches its indirect command (a
    // stale compact descriptor, a streaming race between the command list and
    // the address table, ...). Bound every fetch against the buffer actually
    // being dereferenced so a mismatch degenerates the triangle instead of
    // reading past the model payload and losing the device.
    if (gl_VertexIndex >= addrs.indexCount) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return;
    }
    uint realVertexIndex = GET_INDEX(addrs.indices, gl_VertexIndex);
    if (realVertexIndex >= addrs.vertexCount) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return;
    }
    GpuVertexPosition v = GET_VERTEX_POS(addrs.vertexPositions, realVertexIndex);
    GpuVertexAttributes attr = GET_VERTEX_ATTR(addrs.vertexAttributes, realVertexIndex);

    // The packed index carries the mesh slot in its low 16 bits.
    uint meshIndex = decodeGpuMeshIndex(v);

    // Per-mesh dequantization metadata (scale / bias).
    GpuMeshDequant dequant = GpuMeshDequant(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
    if (BF_BUFFER_PRESENT(addrs.meshDequant) && meshIndex < addrs.meshDequantCount) {
        dequant = GET_MESH_DEQUANT(addrs.meshDequant, meshIndex);
    }

    vec3 localPosition = decodeGpuPosition(v, dequant);
    vec3 localNormal = decodeGpuNormal(attr);
    vec3 localTangent = decodeGpuTangent(attr);
    float tangentHandedness = decodeGpuHandedness(attr);
    vec2 localUV = decodeGpuUV(attr, dequant);

    // 5. Fetch Transform and Camera
    TransformComponent transform = GET_TRANSFORM(ctx.transformBufferAddr, transformDenseIndex);

    uint cameraDenseIndex = GET_SPARSE_INDEX(ctx.cameraSparseMapBufferAddr, ctx.activeCameraEntity);
    CameraComponent camera = GET_CAMERA(ctx.cameraBufferAddr, cameraDenseIndex);

    // 6. Evaluate Static Hierarchy (Default pose)
    //
    // Static map nodes are baked into the entity world transform, so the
    // per-vertex node matrix starts at identity.
    mat4 finalModelMat = mat4(1.0);
    mat4 finalModelMatIT = mat4(1.0);

    // 7. Evaluate Animation & Skinning
    //
    // Skinned models resolve their per-entity playback through the
    // entity -> skin-slot sparse map. The palette pass has already blended and
    // composed the pose, so the vertex only blends the four joint matrices.
    bool skinReady = false;
    if (BF_BUFFER_PRESENT(ctx.skinInstanceSparseMapBufferAddr) &&
        BF_BUFFER_PRESENT(ctx.skinInstanceBufferAddr) &&
        BF_BUFFER_PRESENT(ctx.skinPaletteBufferAddr) &&
        BF_BUFFER_PRESENT(ctx.skinModelBufferAddr)) {
        uint skinSlot = GET_SPARSE_INDEX(ctx.skinInstanceSparseMapBufferAddr, entityId);
        if (skinSlot != INVALID_INDEX) {
            GpuSkinInstance skinInstance = GET_SKIN_INSTANCE(ctx.skinInstanceBufferAddr, skinSlot);
            if (skinInstance.skinModelIndex != 0xFFFFFFFFu && skinInstance.jointCount > 0u) {
                GpuSkinModel skinModel = GET_SKIN_MODEL(ctx.skinModelBufferAddr, skinInstance.skinModelIndex);
                if (BF_BUFFER_PRESENT(skinModel.skinData)) {
                    GpuVertexSkinData skin = GET_SKIN_DATA(skinModel.skinData, realVertexIndex);
                    uint skinIdx[4];
                    float skinW[4];
                    skin_decode_indices(skin, skinIdx);
                    skin_decode_weights(skin, skinW);

                    mat3x4 skinMat = mat3x4(0.0);
                    bool hasValidBone = false;
                    for (int i = 0; i < 4; ++i) {
                        float weight = skinW[i];
                        if (weight == 0.0) continue;
                        uint boneIdx = skinIdx[i];
                        if (boneIdx >= skinInstance.jointCount) continue;
                        skinMat += GET_SKIN_PALETTE(ctx.skinPaletteBufferAddr, skinInstance.paletteBase + boneIdx) * weight;
                        hasValidBone = true;
                    }

                    if (hasValidBone) {
                        // The palette stores the affine rows as columns, so the row
                        // vector is on the left of the multiply and the 3x3 is
                        // extracted the same way for normals / tangents.
                        mat3 skinMat3 = mat3(skinMat);
                        localPosition = vec4(localPosition, 1.0) * skinMat;
                        localNormal = normalize(localNormal * skinMat3);
                        localTangent = normalize(localTangent * skinMat3);
                        skinReady = true;
                    }
                }
            }
        }
    }

    if (!skinReady && BF_BUFFER_PRESENT(ctx.animationSparseMapBufferAddr)) {
        uint animSparseIndex = GET_SPARSE_INDEX(ctx.animationSparseMapBufferAddr, entityId);

        if (animSparseIndex != INVALID_INDEX) {
            AnimationComponent animComp = GET_ANIM_COMP(ctx.animationBufferAddr, animSparseIndex);

            if (animComp.animationIndex != INVALID_INDEX) {
                GpuAnimationAddresses animAddrs = GET_ANIM_ADDRESSES(ctx.animationAddressBufferAddr, animComp.animationIndex);

                if (animAddrs.isReady == 1) {
                    GpuVertexSkinData skin = GET_SKIN_DATA(animAddrs.vertexSkinData, realVertexIndex);
                    uint skinIdx[4];
                    float skinW[4];
                    skin_decode_indices(skin, skinIdx);
                    skin_decode_weights(skin, skinW);

                    mat4 skinMat = mat4(0.0);
                    mat4 skinMatIT = mat4(0.0);
                    uint frameOffset = animComp.frameIndex * animAddrs.descriptor.nodeCount;
                    bool hasValidBone = false;

                    for (int i = 0; i < 4; ++i) {
                        float weight = skinW[i];
                        if (weight == 0.0) continue;
                        uint boneIdx = skinIdx[i];
                        if (boneIdx < animAddrs.descriptor.nodeCount) {
                            GpuNodeTransform boneNode = GET_NODE_TRANSFORM(animAddrs.nodeTransforms, frameOffset + boneIdx);
                            skinMat += boneNode.globalTransform * weight;
                            skinMatIT += boneNode.globalTransformIT * weight;
                            hasValidBone = true;
                        }
                    }

                    if (hasValidBone) {
                        finalModelMat = skinMat;
                        finalModelMatIT = skinMatIT;
                    }  
                }
            }    
        }
    }

    // 8. Resolve Material Index for the current sub-mesh
    uint flatMaterialIndex = comp.materialOffset + meshIndex;
    uint resolvedMaterialId = GET_MATERIAL_INDEX(ctx.materialLookupBufferAddr, flatMaterialIndex);

    // 9. Calculate Final World Position and Outputs
    vec4 worldPos = transform.transform * finalModelMat * vec4(localPosition, 1.0);
    // The shadow pass reuses this shader with the cascade's light view-projection.
    mat4 viewProj = camera.viewProjVulkan;
    if (pc.renderMode == 1u) {
        // Load only the selected cascade's matrix straight from the buffer
        // reference; GET_SHADOW_CASCADE would copy the whole 368-byte cascade
        // table into registers on every vertex.
        viewProj = (pc.shadowCascadeBufferAddr).data.viewProj[pc.shadowCascadeIndex];
    }
    gl_Position = viewProj * worldPos;

    outWorldPos = worldPos.xyz;
    outNormal = (transform.transformIT * finalModelMatIT * vec4(localNormal, 0.0)).xyz;
    outTangent = vec4((transform.transform * finalModelMat * vec4(localTangent, 0.0)).xyz, tangentHandedness);
    outUV = localUV;

    // Selection-outline mark pass: grow the silhouette a few screen pixels along
    // the projected normal so the stencil ring shows around the object.
    if (pc.renderMode == 3u && ctx.screenWidth > 0.0 && ctx.screenHeight > 0.0) {
        vec4 clipNormal = viewProj * vec4(normalize(outNormal), 0.0);
        float len = length(clipNormal.xy);
        if (len > 1e-5) {
            vec2 dir = clipNormal.xy / len;
            vec2 ndcPerPixel = 2.0 / vec2(ctx.screenWidth, ctx.screenHeight);
            			gl_Position.xy += dir * ndcPerPixel * 4.0 * gl_Position.w;
        }
    }

    uint packedEntity = PACK_VISIBILITY_ENTITY(entityId, VIS_PIPELINE_TRADITIONAL);
    uint partialPayload = PACK_PARTIAL_TRADITIONAL(desc.lodIndex, meshIndex);
    outId = uvec3(packedEntity, resolvedMaterialId, partialPayload);
}
