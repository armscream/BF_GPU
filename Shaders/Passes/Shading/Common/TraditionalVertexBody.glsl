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
#include "../../../Includes/Common/FoliageWind.glsl"
#include "../../../Includes/Utils/LodFade.glsl"

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec4 outTangent;
layout(location = 2) out vec2 outUV;
layout(location = 3) out flat uvec3 outId; // (PackedEntity, Material, PartialPayload)
layout(location = 4) out vec3 outWorldPos;
// Dithered LOD transition value (Utils/LodFade.glsl): bit 31 = coarse side,
// low eight bits = band weight. Zero draws the level undithered.
layout(location = 5) out flat uint outLodFade;
// Smooth 1.0 when the vertex is weighted to a hidden bone. The fragment stage
// discards any pixel with a non-zero value, which removes mixed triangles
// instead of stretching them from culled/offscreen hidden vertices.
layout(location = 6) out float outHidden;
// Foliage near-camera dither fade weight in [0, 1]; 1 keeps the card, lower
// values dissolve it through the ordered dither pattern. Non-foliage is 1.
layout(location = 7) out float outFoliageFade;
// Per-vertex clump interior shadow (1 = fully lit), from the foliage wind
// payload; non-foliage is 1.
layout(location = 8) out float outFoliageInterior;
// 1 when the vertex belongs to a foliage leaf-card submesh (grazing-angle
// dissolve), 0 for everything else.
layout(location = 9) flat out uint outFoliageCard;
// Pre-wind world position used to anchor the foliage fade dither to the card.
layout(location = 10) out vec3 outFoliageAnchor;

#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

// Mirrors Gpu_Draw_Group (Gpu_Types.odin).

void main() {
    // Read the frame context through the push-constant buffer reference instead
    // of copying the whole (1.5 KB) FrameGlobalContext into registers per
    // vertex. Only the accessed fields are loaded.
    FrameContextBuffer ctxRef = pc.frameGlobalContextBufferAddr;
    outLodFade = 0u;
    outHidden = 0.0;
    outFoliageFade = 1.0;
    outFoliageInterior = 1.0;
    outFoliageCard = 0u;
    outFoliageAnchor = vec3(0.0);

    // 1. Fetch Draw Descriptor
    //    Direct draws (sorted transparent) name the descriptor explicitly.
    //    Indirect draws resolve it through the compact descriptor index the
    //    compaction pass wrote for gl_DrawID; when compaction is unavailable
    //    the address is 0 and the sparse candidate order is still used.
    uint descriptorIndex = pc.baseDescriptorOffset;
    if (pc.renderMode == 0u || pc.renderMode == 1u) {
        if (BF_BUFFER_PRESENT(ctxRef.data.compactDescriptorBufferAddr)) {
            // The compact descriptor list is split by material class, the same
            // as the command list, so the class region base is added here.
            descriptorIndex = GET_COMPACT_DESCRIPTOR_INDEX(
                ctxRef.data.compactDescriptorBufferAddr,
                pc.baseDescriptorOffset + gl_DrawIDARB
            );
        } else {
            descriptorIndex += gl_DrawIDARB;
        }
    }
    MeshDrawDescriptor desc = GET_DRAW_DESCRIPTOR(ctxRef.data.globalIndirectCommandDescriptorBufferAddr, descriptorIndex);

    // 2. Fetch Instance and Entity ID
    uint entityId;
    uint instanceIndex = 0u;
    bool useInstanceMeta = false;
    if (pc.overrideEntity != INVALID_INDEX) {
        // Sorted transparent pass: the draw names the instance directly, so
        // the culled instance range is not consulted.
        entityId = pc.overrideEntity;
    } else {
        instanceIndex = desc.instanceOffset + gl_InstanceIndex;
        uint rawEntityData = (ctxRef.data.globalInstanceIndexBufferAddr).data[instanceIndex];
        // Main opaque pass: the geometry culling resolved the model /
        // transform / material indices once per visible instance and wrote
        // them next to the entity id, so skip the per-vertex sparse lookups.
        useInstanceMeta = ctxRef.data.instanceMetaValid != 0u &&
                          BF_BUFFER_PRESENT(ctxRef.data.globalInstanceMetaBufferAddr);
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

    // 3. Resolve model / transform / material indices. The main opaque path
    // reads the values the culling already resolved per visible instance; the
    // shadow and transparent paths keep the entity -> sparse-map lookup.
    uint modelDenseIndex;
    uint transformDenseIndex;
    uint materialOffset;
    uint lodFade = 0u;
    uint meshInstanceIndex = 0u;
    if (useInstanceMeta) {
        GpuInstanceMeta meta = GET_INSTANCE_META(ctxRef.data.globalInstanceMetaBufferAddr, instanceIndex);
        modelDenseIndex = meta.modelDense;
        transformDenseIndex = meta.transformDense;
        materialOffset = meta.materialOffset;
        lodFade = meta.lodFade;
        meshInstanceIndex = (lodFade >> BF_LOD_FADE_MESH_SHIFT) & BF_LOD_FADE_MESH_MASK;
    } else {
        modelDenseIndex = GET_SPARSE_INDEX(ctxRef.data.modelSparseMapBufferAddr, entityId);
        transformDenseIndex = GET_SPARSE_INDEX(ctxRef.data.transformSparseMapBufferAddr, entityId);
        materialOffset = 0u;
    }

    if (transformDenseIndex == INVALID_INDEX || modelDenseIndex == INVALID_INDEX) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return; 
    }
    if (!useInstanceMeta) {
        materialOffset = (ctxRef.data.modelBufferAddr).data[modelDenseIndex].materialOffset;
    }

    // 4. Fetch Model Addresses & Raw Vertex Data. Materialise the address
    // table entry once: the frame context is a non-restrict buffer reference, so
    // a `ctxRef.data.x` field read re-dereferences the context every use. Six
    // scattered field reads here cost far more than one contiguous struct load
    // (measured ~29% of the whole geometry pass before this was changed).
    uint modelAddressIndex = desc.modelIndex;
    GpuModelAddresses addrs = GET_MODEL_ADDRESSES(ctxRef.data.modelAddressBufferAddr, modelAddressIndex);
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
    // the address table, ...). Real-index draw: the pass binds the shared index
    // arena and the command's firstIndex names this draw's base, so the hardware
    // fetched the model-relative vertex index; gl_VertexIndex is that index
    // (vertexOffset is 0). This lets the fixed-function post-transform cache
    // reuse vertices across triangles, unlike the identity-index path it
    // replaces (which ran the vertex shader once per index, ~3-6x more
    // invocations). Bound the fetch against the buffer actually dereferenced.
    uint realVertexIndex = uint(gl_VertexIndex);
    if (realVertexIndex >= addrs.vertexCount) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        outUV = vec2(0.0);
        outId = uvec3(0u);
        return;
    }
    GpuVertexPosition v = addrs.vertexPositions.data[realVertexIndex];
#ifndef BF_SHADOW_SOLID
    GpuVertexAttributes attr = addrs.vertexAttributes.data[realVertexIndex];
#endif

    // The packed index carries the mesh slot in its low 16 bits.
    uint meshIndex = decodeGpuMeshIndex(v);

    // Per-mesh dequantization metadata (scale / bias).
    GpuMeshDequant dequant = GpuMeshDequant(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
    MeshDequantBuffer dequantBuffer = addrs.meshDequant;
    if (BF_BUFFER_PRESENT(dequantBuffer) && meshIndex < addrs.meshDequantCount) {
        dequant = dequantBuffer.data[meshIndex];
    }

    vec3 localPosition = decodeGpuPosition(v, dequant);
    vec3 localNormal = vec3(0.0, 1.0, 0.0);
    vec3 localTangent = vec3(1.0, 0.0, 0.0);
    float tangentHandedness = 1.0;
#ifndef BF_DEPTH_VERTEX
    localNormal = decodeGpuNormal(attr);
    localTangent = decodeGpuTangent(attr);
    tangentHandedness = decodeGpuHandedness(attr);
#endif
#ifndef BF_SHADOW_SOLID
    vec2 localUV = decodeGpuUV(attr, dequant);
#else
    vec2 localUV = vec2(0.0);
#endif

    // Shared modular base meshes are placed by a per-mesh-instance transform.
    // Legacy models have no meshInstances buffer and stay identity here.
    bool hasMeshInstance = false;
    mat4 meshInstanceMat = mat4(1.0);
    vec3 instanceWindPivot = vec3(0.0);
    uint instanceWindPacked = 0u;
    uint instanceWindExtra = 0u;
    if (BF_BUFFER_PRESENT(addrs.meshInstances)) {
        GpuMeshInstance meshInstance = addrs.meshInstances.data[meshInstanceIndex];
        meshInstanceMat = meshInstance.transform;
        mat4 meshInstanceMatIT = meshInstance.transformIT;
        localPosition = (meshInstanceMat * vec4(localPosition, 1.0)).xyz;
#ifndef BF_DEPTH_VERTEX
        localNormal = normalize((meshInstanceMatIT * vec4(localNormal, 0.0)).xyz);
        localTangent = normalize((meshInstanceMatIT * vec4(localTangent, 0.0)).xyz);
#endif
        instanceWindPivot = meshInstance.windPivot;
        instanceWindPacked = meshInstance.windPacked;
        instanceWindExtra = meshInstance.windExtra;
        hasMeshInstance = true;
    }

    // 5. Fetch Transform and Camera
    TransformComponent transform = GET_TRANSFORM(ctxRef.data.transformBufferAddr, transformDenseIndex);

    // Resolve only the camera view-projection. GET_CAMERA materialises the whole
    // 432-byte CameraComponent (six matrices + frustum planes) per vertex; here
    // the draw only needs one matrix, so read that field of the buffer reference
    // directly.
    uint cameraDenseIndex = ctxRef.data.activeCameraDense;

    // 6. Evaluate Static Hierarchy (Default pose)
    //
    // Static map nodes are baked into the entity world transform, so the
    // per-vertex node matrix starts at identity.
    mat4 finalModelMat = mat4(1.0);
    mat4 finalModelMatIT = mat4(1.0);
    bool skinHidden = false;

#ifndef BF_STATIC_VERTEX
    // 7. Evaluate Animation & Skinning
    //
    // Skinned models resolve their per-entity playback through the
    // entity -> skin-slot sparse map. The palette pass has already blended and
    // composed the pose, so the vertex only blends the four joint matrices.
    bool skinReady = false;
    // Static models carry no skin table and are the vast majority of vertices;
    // skip the entity -> sparse-map lookup entirely for them.
    if (addrs.skinModelIndex != 0xFFFFFFFFu &&
        BF_BUFFER_PRESENT(ctxRef.data.skinInstanceSparseMapBufferAddr) &&
        BF_BUFFER_PRESENT(ctxRef.data.skinInstanceBufferAddr) &&
        BF_BUFFER_PRESENT(ctxRef.data.skinPaletteBufferAddr) &&
        BF_BUFFER_PRESENT(ctxRef.data.skinModelBufferAddr)) {
        uint skinSlot = GET_SPARSE_INDEX(ctxRef.data.skinInstanceSparseMapBufferAddr, entityId);
        if (skinSlot != INVALID_INDEX) {
            GpuSkinInstance skinInstance = GET_SKIN_INSTANCE(ctxRef.data.skinInstanceBufferAddr, skinSlot);
            if (skinInstance.skinModelIndex != 0xFFFFFFFFu && skinInstance.jointCount > 0u) {
                GpuSkinModel skinModel = GET_SKIN_MODEL(ctxRef.data.skinModelBufferAddr, skinInstance.skinModelIndex);
                if (BF_BUFFER_PRESENT(skinModel.skinData)) {
                    GpuVertexSkinData skin = GET_SKIN_DATA(skinModel.skinData, realVertexIndex);
                    uint skinIdx[4];
                    float skinW[4];
                    skin_decode_indices(skin, skinIdx);
                    skin_decode_weights(skin, skinW);
                    {
                        // Any influence from a hidden bone removes the vertex: in
                        // first person the neck/head boundary blends into Spine2 /
                        // shoulder weights, and those partially-weighted rings sit
                        // closest to the camera where near-plane clipping flickers.
                        // Weights are unorm8, so 1/255 is the smallest real weight.
                        float hiddenWeight = 0.0;
                        for (int h = 0; h < int(SKIN_MAX_HIDDEN_BONES); ++h) {
                            uint hiddenJoint = skinInstance.hiddenJoints[h];
                            if (hiddenJoint == 0xFFFFFFFFu) continue;
                            for (int i = 0; i < 4; ++i) {
                                if (skinIdx[i] == hiddenJoint) hiddenWeight += skinW[i];
                            }
                        }
                        skinHidden = hiddenWeight > 0.001;
                    }

                    mat3x4 skinMat = mat3x4(0.0);
                    bool hasValidBone = false;
                    for (int i = 0; i < 4; ++i) {
                        float weight = skinW[i];
                        if (weight == 0.0) continue;
                        uint boneIdx = skinIdx[i];
                        if (boneIdx >= skinInstance.jointCount) continue;
                        skinMat += GET_SKIN_PALETTE(ctxRef.data.skinPaletteBufferAddr, skinInstance.paletteBase + boneIdx) * weight;
                        hasValidBone = true;
                    }

                    if (hasValidBone) {
                        // The palette stores the affine rows as columns, so the row
                        // vector is on the left of the multiply and the 3x3 is
                        // extracted the same way for normals / tangents.
                        localPosition = vec4(localPosition, 1.0) * skinMat;
#ifndef BF_DEPTH_VERTEX
                        mat3 skinMat3 = mat3(skinMat);
                        localNormal = normalize(localNormal * skinMat3);
                        localTangent = normalize(localTangent * skinMat3);
#endif
                        skinReady = true;
                    }
                }
            }
        }
    }

    if (!skinReady && BF_BUFFER_PRESENT(ctxRef.data.animationSparseMapBufferAddr)) {
        uint animSparseIndex = GET_SPARSE_INDEX(ctxRef.data.animationSparseMapBufferAddr, entityId);

        if (animSparseIndex != INVALID_INDEX) {
            AnimationComponent animComp = GET_ANIM_COMP(ctxRef.data.animationBufferAddr, animSparseIndex);

            if (animComp.animationIndex != INVALID_INDEX) {
                GpuAnimationAddresses animAddrs = GET_ANIM_ADDRESSES(ctxRef.data.animationAddressBufferAddr, animComp.animationIndex);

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
#endif // BF_STATIC_VERTEX

    // 8. Resolve Material Index for the current sub-mesh. The solid shadow
    // variant uses a depth-only fragment and never reads the material.
#ifndef BF_SHADOW_SOLID
    uint flatMaterialIndex = materialOffset + meshIndex;
    uint resolvedMaterialId = GET_MATERIAL_INDEX(ctxRef.data.materialLookupBufferAddr, flatMaterialIndex);
#else
    uint resolvedMaterialId = 0u;
#endif

    // 9. Calculate Final World Position and Outputs
    vec4 worldPos = transform.transform * finalModelMat * vec4(localPosition, 1.0);
#ifndef BF_DEPTH_VERTEX
    vec3 windNormal = normalize((transform.transformIT * finalModelMatIT * vec4(localNormal, 0.0)).xyz);
#else
    vec3 windNormal = vec3(0.0, 1.0, 0.0);
#endif
    // Anchor the foliage fade stipple to the pre-wind card position so wind
    // displacement does not slide the dissolve pattern across the leaf.
#if !defined(BF_SHADOW_SOLID) && !defined(BF_SHADOW_ALPHA)
    outFoliageAnchor = worldPos.xyz;
#endif
    // Shadow and main passes share this displacement so casters match receivers.
    vec3 windWorldPos = worldPos.xyz;
#if !defined(BF_SHADOW_SOLID) && !defined(BF_SHADOW_ALPHA)
    float foliageFade = 1.0;
#endif
    bool foliageModel = (addrs.windFlags & 2u) != 0u;
    // Load the wind payload once and pass it to the wind evaluator; the body
    // and the evaluator both used to fetch it independently.
    bool hasWindPayload = false;
    GpuVertexWind windPayload = GpuVertexWind(vec3(0.0), 0u, 0u, 0u, 0u, 0u);
    if (foliageModel && BF_BUFFER_PRESENT(addrs.vertexWind)) {
        windPayload = addrs.vertexWind.data[realVertexIndex];
        hasWindPayload = true;
#if !defined(BF_SHADOW_SOLID) && !defined(BF_SHADOW_ALPHA)
        // Clump interior shadow + leaf-card flag ride the per-vertex wind
        // payload's extra word. Read it even when a modular instance supplies
        // the wind weights, so shared leaf-cluster modules keep their card
        // flag for the grazing fade.
        outFoliageInterior = clamp(float(windPayload.extra & 0xFFu) / 255.0, 0.0, 1.0);
        outFoliageCard = (windPayload.extra >> 8u) & 1u;
#endif
    }
#if !defined(BF_SHADOW_SOLID) && !defined(BF_SHADOW_ALPHA)
    if (foliageModel && cameraDenseIndex != INVALID_INDEX) {
        vec4 windEye = (ctxRef.data.cameraBufferAddr).data[cameraDenseIndex].eye;
        float windDist = length(windWorldPos - windEye.xyz);
        // Near-camera dither fade dissolves a leaf card before it clips the
        // near plane instead of filling the screen with a hard-edged slice.
        // Keep the band tight around the near plane: a wide band turns every
        // close-up plant into partially dotted-out leaves.
        foliageFade = smoothstep(0.12, 0.40, windDist);
    }
#endif
#if !defined(BF_SHADOW_SOLID) && !defined(BF_SHADOW_ALPHA)
    outFoliageFade = foliageFade;
#endif
    // Shadow casters trade wind detail for a stable, cheaper map: past the first
    // two LODs the leaves stop fluttering (that motion is below a shadow texel
    // there and is the most expensive part of the wind vertex work), and the
    // cached far cascade keeps the whole caster at rest so its stored depth never
    // trails the swaying tree.
    bool windShadow = pc.renderMode == 1u;
    bool leafFlutter = !windShadow || desc.lodIndex <= 1u;
    if (!(windShadow && pc.shadowCascadeIndex == BF_SHADOW_FAR_LAYER)) {
        bf_apply_foliage_wind(
            ctxRef, addrs, transform.transform, finalModelMat,
            hasWindPayload, windPayload,
            hasMeshInstance, meshInstanceMat, instanceWindPivot, instanceWindPacked,
            instanceWindExtra, leafFlutter, windWorldPos, windNormal,
            pc.foliageWindPlantBufferAddr, transformDenseIndex
        );
    }
    worldPos = vec4(windWorldPos, 1.0);
    // The shadow pass reuses this shader with the cascade's light view-projection.
    mat4 viewProj = (ctxRef.data.cameraBufferAddr).data[SafeCameraIndex(cameraDenseIndex)].viewProjVulkan;
    if (pc.renderMode == 1u) {
        // Load only the selected cascade's matrix straight from the buffer
        // reference; GET_SHADOW_CASCADE would copy the whole 368-byte cascade
        // table into registers on every vertex.
        viewProj = (ctxRef.data.shadowCascadeBufferAddr).data.viewProj[pc.shadowCascadeIndex];
    }
    gl_Position = viewProj * worldPos;
    if (skinHidden) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
#ifndef BF_SHADOW_SOLID
    outHidden = skinHidden ? 1.0 : 0.0;
#ifndef BF_SHADOW_ALPHA
    outWorldPos = worldPos.xyz;
#endif
#ifndef BF_DEPTH_VERTEX
    outNormal = windNormal;
    outTangent = vec4((transform.transform * finalModelMat * vec4(localTangent, 0.0)).xyz, tangentHandedness);
#endif
    outUV = localUV;
#endif

    // Selection-outline mark pass: grow the silhouette a few screen pixels along
    // the projected normal so the stencil ring shows around the object.
#ifndef BF_DEPTH_VERTEX
    if (pc.renderMode == 3u && ctxRef.data.screenWidth > 0.0 && ctxRef.data.screenHeight > 0.0) {
        vec4 clipNormal = viewProj * vec4(normalize(outNormal), 0.0);
        float len = length(clipNormal.xy);
        if (len > 1e-5) {
            vec2 dir = clipNormal.xy / len;
            vec2 ndcPerPixel = 2.0 / vec2(ctxRef.data.screenWidth, ctxRef.data.screenHeight);
            			gl_Position.xy += dir * ndcPerPixel * 4.0 * gl_Position.w;
        }
    }
#endif

#ifndef BF_SHADOW_SOLID
    uint packedEntity = PACK_VISIBILITY_ENTITY(entityId, VIS_PIPELINE_TRADITIONAL);
    uint partialPayload = PACK_PARTIAL_TRADITIONAL(desc.lodIndex, meshIndex);
    outId = uvec3(packedEntity, resolvedMaterialId, partialPayload);
#endif
    // Shadows use the fade word to pick one side of the crossfade pair.
    outLodFade = lodFade;
}
