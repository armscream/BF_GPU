#ifndef BF_GPU_INCLUDES_COMMON_FRAME_CONTEXT_GLSL
#define BF_GPU_INCLUDES_COMMON_FRAME_CONTEXT_GLSL

#include "../Core.glsl"
#include "../SharedGpuTypes.glsl"
#include "PostChain.glsl"
// Address fields below are typed buffer references, so every block type they
// name must be declared first. None of these headers reference the context
// type or GET_FRAME_CONTEXT, so there is no cycle.
#include "Animation.glsl"
#include "Camera.glsl"
#include "Culling.glsl"
#include "DirectionLight.glsl"
#include "IndirectCommand.glsl"
#include "Light.glsl"
#include "Particle.glsl"
#include "Material.glsl"
#include "Mesh.glsl"
#include "Model.glsl"
#include "MortonPacked.glsl"
#include "StaticChunk.glsl"
#include "ShadowCascade.glsl"
#include "Transform.glsl"

// Virtual-texture feedback SSBO. data[0]=count (atomically incremented),
// data[1]=capacity, data[2..3]=reserved (16-byte header). Entries follow at
// data[4 + i*4 .. +3] = (texture, mip, x, y). Mirrors Vt_Feedback_Header /
// Vt_Feedback_Entry in Vt_Core.odin.
layout(buffer_reference, std430) restrict buffer VtFeedbackBuffer { uint data[]; };

// Sky irradiance SH probe (9 RGBA entries, cosine-convolved / PI) baked from the
// sky-view LUT. Written by SkyIrradiance.comp and read by terrain / props.
layout(buffer_reference, std430) buffer SkyIrradianceBuffer { vec4 data[]; };

// Per-bindless-texture virtual-texture state, indexed by the material's packed
// texture slot. `textureId` is 0xFFFFFFFF for non-virtual textures; the shader
// clamps its sampled LOD to `lodFloor` and requests mip-0 pages from the rest.
// Mirrors Vt_Page_State in Vt_Core.odin.
struct VtPageState {
    uint textureId;
    uint width;
    uint height;
    uint lodFloor;
    uint tileWidth;
    uint tileHeight;
    uint mipCount;
    uint residencyBase;
    uint tilesX;
};
layout(buffer_reference, std430) buffer VtPageTableBuffer { VtPageState data[]; };

// One bit per mip-0 page of every streaming texture, allocated in a single
// host-written buffer at registration. `residencyBase` is the first word for a
// texture and `tilesX` its page columns, giving a tile's word and bit.
layout(buffer_reference, std430) readonly buffer VtResidencyBuffer { uint data[]; };

// Local fog volumes (Fog_Volume_GPU in Fog.odin). World-space AABB with soft
// edges; colorFalloff = (rgb, height falloff), params.x = enabled.
struct FogVolume {
    vec4 boxMinRadius;    // xyz = world AABB min, w = bounding radius
    vec4 boxMaxDensity;   // xyz = world AABB max, w = density multiplier
    vec4 colorFalloff;    // rgb = colour, a = height falloff
    vec4 params;          // x = enabled, y = anisotropy, z = wind noise, w reserved
};
layout(buffer_reference, std430) readonly buffer FogVolumeBuffer { FogVolume data[]; };

// Weather shelter AABBs (Weather_Shelter_GPU in Fog.odin). Entry 0 is the
// combined bounds of every shelter, entries 1..count are individual boxes.
// Indoor/covered regions skip precipitation, weather media and surface cover.
struct WeatherShelter {
    vec4 boxMin;   // xyz = world AABB min, w unused
    vec4 boxMax;   // xyz = world AABB max, w unused
};
layout(buffer_reference, std430) readonly buffer WeatherShelterBuffer { WeatherShelter data[]; };

// Whole-world flat terrain heightfield for per-cell fog/drift ground sampling.
// Row-major (cells+1)^2 world-Y samples; mirrors Gpu_Frame_Global_Context.
layout(buffer_reference, std430) readonly buffer WeatherTerrainHeightBuffer { float data[]; };

// Sheared roof heightfield: cells^2 world-Y samples, row-major. Mirrors the
// mapped buffer in Weather_Roof_Field.odin.
layout(buffer_reference, std430) readonly buffer WeatherRoofBuffer { float data[]; };

// NVG_AutogateBuffer and per-extension parameters are declared by extensions.

struct FrameGlobalContext {
    uvec2 textureMetadataBufferAddr;
    uvec2 environmentBufferAddr;

    VkDrawCountBuffer globalDrawCountBufferAddr; 
    InstanceBuffer globalInstanceIndexBufferAddr; 
    GlobalIndirectCommandBuffer globalIndirectCommandBufferAddr; 
    DescriptorBuffer globalIndirectCommandDescriptorBufferAddr;   
    MeshletIndirectCommandBuffer globalMeshletCommandBufferAddr;
    DescriptorBuffer globalMeshletDrawDescBufferAddr;
    ModelAllocBuffer globalModelAllocationBufferAddr;
    MeshAllocBuffer globalMeshAllocationBufferAddr; 
    
    uvec2 cameraVisibleIndexBufferAddr;
    CameraPool cameraBufferAddr;
    SparseMapBuffer cameraSparseMapBufferAddr;

    TransformPool transformBufferAddr;
    SparseMapBuffer transformSparseMapBufferAddr;
    TransformModelLinkBuffer transformModelLinkBufferAddr;

    StaticChunkBuffer staticChunkDataBufferAddr;
    VisibleChunkList staticChunkVisibleIndexBufferAddr;
    VkDispatchIndirectBuffer staticChunkCountBufferAddr;

    ModelAddressBuffer modelAddressBufferAddr; 
    ModelComponentBuffer modelBufferAddr;
    SparseMapBuffer modelSparseMapBufferAddr;
    VkDispatchIndirectBuffer modelCountBufferAddr;
    VisibleModelList modelVisibleIndexBufferAddr;

    AnimationAddressBuffer animationAddressBufferAddr;
    AnimationComponentBuffer animationBufferAddr;
    SparseMapBuffer animationSparseMapBufferAddr;

    SkinModelBuffer skinModelBufferAddr;
    SkinInstanceBuffer skinInstanceBufferAddr;
    SparseMapBuffer skinInstanceSparseMapBufferAddr;
    SkinPaletteBuffer skinPaletteBufferAddr;

    MaterialLookupBuffer materialLookupBufferAddr; 
    MaterialBuffer materialBufferAddr; 
    PipelineIndices pipelineLookupBufferAddr;

    uvec2 directionLightIndirectCommandBufferAddr;
    uvec2 directionLightVisibleIndexBufferAddr;
    DirectionalLightPool directionLightDataBufferAddr;
    uvec2 directionLightSparseMapBufferAddr;

    uvec2 directionLightShadowIndirectGeometryCommandBufferAddr;
    uvec2 directionLightShadowSparseMapBufferAddr;
    uvec2 directionLightShadowDataBufferAddr;
    uvec2 directionLightShadowColliderDataBufferAddr;
    uvec2 directionLightShadowInstanceBufferAddr;
    uvec2 directionLightVisibleShadowIndexBufferAddr;
    uvec2 directionLightShadowModelCountBufferAddr;
    uvec2 directionLightShadowModelVisibleIndexBufferAddr;
    uvec2 directionLightShadowChunkCountBufferAddr;
    uvec2 directionLightShadowChunkVisibleIndexBufferAddr;
    uvec2 directionLightShadowMortonChunkCountBufferAddr;
    uvec2 directionLightShadowMortonChunkVisibleIndexBufferAddr;
    uvec2 directionLightShadowAnimatedStaticDispatchBufferAddr;
    uvec2 directionLightShadowAnimatedStaticListBufferAddr;

    uvec2 spotLightIndirectCommandBufferAddr;
    uvec2 spotLightVisibleIndexBufferAddr;
    SpotLightPool spotLightDataBufferAddr;
    uvec2 spotLightColliderBufferAddr;
    uvec2 spotLightSparseMapBufferAddr;

    uvec2 spotLightShadowIndirectGeometryCommandBufferAddr;
    uvec2 spotLightShadowInstanceBufferAddr;
    uvec2 spotLightShadowUnsortedInstanceBufferAddr;
    uvec2 spotLightDrawDescriptorBufferAddr;
    uvec2 spotLightShadowSparseMapBufferAddr;
    uvec2 spotLightShadowDataBufferAddr;  
    uvec2 spotLightVisibleShadowIndexBufferAddr;
    uvec2 spotLightShadowModelCountBufferAddr;
    uvec2 spotLightShadowModelVisibleIndexBufferAddr;
    uvec2 spotLightShadowChunkCountBufferAddr;
    uvec2 spotLightShadowChunkVisibleIndexBufferAddr;
    uvec2 spotLightShadowMortonChunkCountBufferAddr;
    uvec2 spotLightShadowMortonChunkVisibleIndexBufferAddr;
    uvec2 spotLightShadowGridLookupBufferAddr;
    uvec2 spotLightShadowVisibleCountBufferAddr;
    uvec2 spotLightShadowDrawCallKeyBufferAddr;
    uvec2 spotLightShadowSortValuesBufferAddr;
    uvec2 spotLightShadowVisibleMeshCountBufferAddr;
    uvec2 spotLightShadowFinalizeDispatchBufferAddr;
    uvec2 spotLightShadowAtlasSortKeyBufferAddr;
    uvec2 spotLightShadowAtlasSortValueBufferAddr;

    uvec2 pointLightIndirectCommandBufferAddr;
    uvec2 pointLightVisibleIndexBufferAddr;
    PointLightPool pointLightDataBufferAddr;
    uvec2 pointLightColliderBufferAddr;
    uvec2 pointLightSparseMapBufferAddr;

    uvec2 pointLightShadowIndirectGeometryCommandBufferAddr;
    uvec2 pointLightShadowSparseMapBufferAddr;
    uvec2 pointLightShadowDataBufferAddr;
    uvec2 pointLightShadowInstanceBufferAddr;
    uvec2 pointLightShadowUnsortedInstanceBufferAddr;
    uvec2 pointLightDrawDescriptorBufferAddr;
    uvec2 pointLightVisibleShadowIndexBufferAddr;
    uvec2 pointLightShadowModelCountBufferAddr;
    uvec2 pointLightShadowModelVisibleIndexBufferAddr;
    uvec2 pointLightShadowChunkCountBufferAddr;
    uvec2 pointLightShadowChunkVisibleIndexBufferAddr;
    uvec2 pointLightShadowMortonChunkCountBufferAddr;
    uvec2 pointLightShadowMortonChunkVisibleIndexBufferAddr;
    uvec2 pointLightShadowGridLookupBufferAddr;
    uvec2 pointLightShadowVisibleCountBufferAddr;
    uvec2 pointLightShadowDrawCallKeyBufferAddr;
    uvec2 pointLightShadowSortValuesBufferAddr;
    uvec2 pointLightShadowVisibleMeshCountBufferAddr;
    uvec2 pointLightShadowFinalizeDispatchBufferAddr;
    uvec2 pointLightShadowAtlasSortKeyBufferAddr;
    uvec2 pointLightShadowAtlasSortValueBufferAddr;

    ForwardPlusClusterRangeBuffer forwardPlusClusterRangeBufferAddr;
    VkDrawCountArrayBuffer forwardPlusClusterTotalCountBufferAddr;
    ForwardPlusLightIndexBuffer forwardPlusClusterPointIndexListBufferAddr;
    ForwardPlusLightIndexBuffer forwardPlusClusterSpotIndexListBufferAddr;
    ForwardPlusOverflowBuffer forwardPlusOverflowCountBufferAddr;

    uvec2 wireframeMeshAabbIndirectCommandBufferAddr;
    uvec2 wireframeMeshSphereIndirectCommandBufferAddr;

    SceneAABBBuffer sceneAabbBufferAddr;
    MortonPackedBuffer mortonKeysBufferAddr;
    MortonValueBuffer mortonValuesBufferAddr;
    StaticChunkBuffer mortonChunkDataBufferAddr;
    VkDispatchIndirectBuffer mortonChunkIndirectDispatchBufferAddr;
    VkDrawIndirectBuffer mortonChunkIndirectDrawBufferAddr;
    VkDispatchIndirectBuffer mortonChunkVisibleIndirectDispatchBufferAddr;
    VisibleChunkList mortonChunkVisibleIndexBufferAddr;
    ChunkTransformIndicesBuffer mortonChunkTransformsIndexBufferAddr;

    uvec2 ssaoKernelBufferAddr;

    uvec2 boxColliderSparseMapBufferAddr;
    uvec2 boxColliderDataBufferAddr;
    uvec2 sphereColliderSparseMapBufferAddr;
    uvec2 sphereColliderDataBufferAddr;
    uvec2 capsuleColliderSparseMapBufferAddr;
    uvec2 capsuleColliderDataBufferAddr;

    uvec2 hierarchySparseMapBufferAddr;
    uvec2 selectionOutlineBufferAddr;

    float screenWidth;
    float screenHeight;
    float ambientStrength;
    float emissiveStrength;
    float alphaLimitDiscard;

    uint enableMeshletConeCulling;

    uint enableChunkFrustumCulling;
    uint enableModelFrustumCulling;
    uint enableMeshFrustumCulling;
    uint enableMeshletFrustumCulling;
    uint enablePointLightFrustumCulling;
    uint enableSpotLightFrustumCulling;

    uint enableChunkOcclusionCulling;
    uint enableModelOcclusionCulling;
    uint enableMeshOcclusionCulling;
    uint enableMeshletOcclusionCulling;
    uint enablePointLightOcclusionCulling;
    uint enableSpotLightOcclusionCulling;

    uint enableForwardPlusEmissiveAo;
    uint enableForwardPlusPointLights;
    uint enableForwardPlusSpotLights;
    uint enableForwardPlusDirectionalLights;

    uint globalIndirectCommandCount;
    uint globalTraditionalCommandsCount;
    uint globalMeshletCommandsCount;

    uint mainCameraEntity;
    uint activeCameraEntity;

    uint staticChunkCount;
    uint modelCount;
    uint directionLightCount;
    uint activeDirectionLightCount;
    uint pointLightCount;
    uint spotLightCount;

    uint enableGeometryBvhCulling;
    uint enableDirectionLightBvhCulling;
    uint enableSpotLightBvhCulling;
    uint enablePointLightBvhCulling;

    uint allTransformCount;
    uint staticTransformCount;
    uint dynamicTransformCount;
    uint streamTransformCount;
    uint nonStaticTransformCount;

    uint tileSize;
    uint tileCountX;
    uint tileCountY;
    float hizMipLevel;
    uint clusterSliceCount;

    uint enableSsao;
    uint enableSsaoLight;

    uint activeDirectionLightShadowCount;
    uint directionLightShadowLodBias;
    uint directionLightShadowMaxDirLights;
    uint directionLightShadowMaxCascades;
    uint directionLightShadowMultiplier;
    uint directionLightShadowAtlasSize;
    uint directionLightShadowMinBlockSize;
    uint directionLightShadowGridSize;
    uint directionLightShadowHizMipLevels;

    uint spotLightShadowLodBias;
    uint spotLightShadowMultiplier;
    uint spotLightShadowAtlasSize;
    uint spotLightShadowMinBlockSize;
    uint spotLightShadowGridSize;
    uint spotLightShadowHizMipLevels;

    uint pointLightShadowLodBias;
    uint pointLightShadowMultiplier;
    uint pointLightShadowAtlasSize;
    uint pointLightShadowMinBlockSize;
    uint pointLightShadowGridSize;
    uint pointLightShadowHizMipLevels;

    uint brdfLutTextureIndex;
    uint activeEnvironmentIndex;

    // Sun direction recovered from the environment map (world space, toward
    // the light). Zero when no HDRI is loaded.
    float sunDirX;
    float sunDirY;
    float sunDirZ;

    // Key-light colour from the environment's brightest texel. Zero when no
    // HDRI is loaded; the shading pass then uses an analytic fallback. The
    // trailing pad keeps the block 16 bytes to match the host struct.
    float sunRadianceX;
    float sunRadianceY;
    float sunRadianceZ;
    float sunRadiancePad;

    // Device address of this frame slot's host-visible GPU culling counters
    // (index layout in Culling.glsl). Zero when unavailable.
    CullingStatsBuffer cullingStatsBufferAddr;
    // VT feedback buffer; placed next to cullingStatsBufferAddr so the offset
    // matches the host struct (culling compute proves that region is correct).
    VtFeedbackBuffer vtFeedbackBufferAddr;
    VtPageTableBuffer vtPageTableBufferAddr;
    VtResidencyBuffer vtResidencyBufferAddr;

    	// Entity -> packed light reference (type in the top two bits, pool index in
    	// the low 30). Zero until the host uploads the light sparse map.
    	uvec2 lightSparseMapBufferAddr;

    	// Height fog / aerial perspective (Stage 21). Scalars are individually
    	// aligned floats to mirror the host struct exactly.
    	float fogDensity;
    	float fogFalloff;
    	float fogBaseHeight;
    	float fogStart;
    	float fogMaxDistance;
    	float fogSunScatter;
    	float fogAnisotropy;
    	float fogPad;
	float fogColorR;
	float fogColorG;
	float fogColorB;
	float fogColorPad;

	// GPU particles (Stage 22). The simulation writes the instance and indirect
	// buffers; the billboard draw reads them through these references.
	ParticleEmitterPool particleEmitterBufferAddr;
	ParticleInstanceBuffer particleInstanceBufferAddr;
	ParticleIndirectBuffer particleIndirectBufferAddr;
	uint particleEmitterCount;
	uint particleBudget;
	float particleTime;
	float particleDt;

	// Host-written chunk-local -> render-slot mapping. Static_Chunk_Data's
	// firstEntityIndex indexes this list, so a chunk that reuses render slots
	// out of order still resolves the right transform / model / link.
	ChunkTransformIndicesBuffer staticChunkInstanceIndexBufferAddr;

	// Host-compacted candidate chunk ids for this frame. When
	// staticChunkHierarchyEnabled is 1 the chunk culling pass reads id
	// staticChunkCandidateIndexBufferAddr[gl_GlobalInvocationID.x]; otherwise it
	// indexes chunks directly. Mirrors Gpu_Frame_Global_Context.
	VisibleChunkList staticChunkCandidateIndexBufferAddr;
	uint staticChunkCandidateCount;
	uint staticChunkHierarchyEnabled;

	// Per-render-slot claim table for multi-cell membership. The reset pass zeroes
	// [0, staticChunkClaimCount); the static-model cull atomically claims a slot.
	ChunkClaimBuffer staticChunkClaimBufferAddr;
	uint staticChunkClaimCount;

	// Entity for the culling camera. Normally the active camera entity; a frozen
	// synthetic camera while the CullingBounds snapshot is pinned. Mirrors
	// Gpu_Frame_Global_Context.cull_camera_entity.
	uint cullCameraEntity;

	// Forward+ cluster depth bounds. Decoupled from the camera planes: the host
	// caps clusterFar to the farthest point/spot light reach. Zero makes the
	// culling and shading paths fall back to the camera near/far.
	float clusterNear;
	float clusterFar;

	// Resolved per-visible-instance indices (GpuInstanceMeta), indexed by the
	// same slot as globalInstanceIndexBufferAddr. Written by the geometry
	// culling; read by the traditional vertex shader. instanceMetaValid is 0 on
	// the CPU-visibility path, which does not author it.
	    InstanceMetaBuffer globalInstanceMetaBufferAddr;
	    uint instanceMetaValid;
	    uint instanceMetaPad;

	    // Per-map atmosphere / sky controls.
	    uint skyMode;
	    float skyRayleigh;
	    float skyMie;
	    float skyOzone;
	    float skyHaze;
	    float skySunIntensity;
	    float skyCloudCoverage;
	    float skyCloudDensity;
	    float skyCloudAltitude;
	    float skyGroundAlbedo;
	    float skyTime;
	    uint skyPad;

	    // Froxel volumetric fog grid (GPU storage buffer written by Froxel.comp).
	    FroxelGridBuffer froxelGridBufferAddr;
	    uint froxelWidth;
	    uint froxelHeight;
	    uint froxelSlices;
	    uint froxelPad;

	    // Per-map volumetric fog tuning.
	    float fogDensityScale;
	    float fogSunScatterScale;
	    float fogHeightFogBlend;
	    float fogFilterStrength;
	    // Local fog volume entities (FogVolume.glsl layout).
	    FogVolumeBuffer fogVolumeBufferAddr;
	    uint fogVolumeCount;
	    uint fogVolumePad;

	    // Resolved procedural-sky ambient radiance and flags (bit0 low tier,
	    // bit1 procedural ambient active).
	    float skyAmbientR;
	    float skyAmbientG;
	    float skyAmbientB;
	    uint skyFlags;
	    // Per-map time of day and macro wind vector (metres/second, world XZ).
	    float skyTimeOfDay;
	    float skyWindX;
	    float skyWindZ;
	    float skyWindSpeed;
	    // Three configurable cloud layers. A = coverage, density, altitude,
	    // speed; B = scale, kind, seed, unused.
	    vec4 skyCloudLayerA[3];
	    vec4 skyCloudLayerB[3];
	    // Per-frame terrain / sky probes appended after the cloud layers.
	    SkyIrradianceBuffer skyIrradianceBufferAddr;
	    float terrainTime;
	    float skyFramePad0;
	    // Day-seed weather moon controls.
	    float skyMoonIntensity;
	    float skyMoonPhase;
	    // Day-seed visibility [0,1]; dims stars on murky nights.
	    float skyVisibility;
	    float skyFramePad2;
	    // Baked cloud-shadow transmittance map and its world-space window.
	    CloudShadowBuffer cloudShadowBufferAddr;
	    float cloudShadowOriginX;
	    float cloudShadowOriginZ;
	    float cloudShadowExtent;
	    uint cloudShadowSize;
	    uint cloudShadowValid;
	    uint cloudShadowPad;
	    // World wind field (64x64 vec4 cells: windX, windZ, gust, unused).
	    WindFieldBuffer windFieldBufferAddr;
	    float windFieldOriginX;
	    float windFieldOriginZ;
	    float windFieldCellSize;
	    uint windFieldSize;
	    uint windFieldValid;
	    uint windFieldPad;
	    // 1 = scan the full point/spot pools instead of the main-camera clusters.
	    uint forwardPlusFullPool;
	    uint forwardPlusFullPoolPad;
	    // Per-frame weather state (mirrors Gpu_Frame_Global_Context.weather_*).
	    float weatherTime;
	    float weatherAmbientTempC;
	    float weatherWindTempC;
	    float weatherWindChillC;
	    float weatherOvercast;
	    float weatherPrecipIntensity;
	    float weatherStorm;
	    uint weatherPrecipType;
	    uint weatherFlags;
	    float weatherDustIntensity;
	    float weatherAerosolR;
	    float weatherAerosolG;
	    float weatherAerosolB;
	    float weatherPuddles;
	    float weatherWetness;
	    float weatherSnowCover;
	    float weatherDriftIntensity;
	    float weatherDriftBase;
	    float weatherDriftHeight;
	    float weatherDriftFalloff;
	    float weatherSquall;
	    float weatherDustCover;
	    // Near cloud-shadow bake (2 km window, 256^2) and lightning flash state.
	    CloudShadowBuffer cloudShadowNearBufferAddr;
	    float cloudShadowNearOriginX;
	    float cloudShadowNearOriginZ;
	    float cloudShadowNearExtent;
	    uint cloudShadowNearSize;
	    uint cloudShadowNearValid;
	    uint cloudShadowNearPad;
	    float weatherLightning;
	    uint weatherLightningSeed;
	    // Whole-world flat terrain heightfield and its world-space window.
	    WeatherTerrainHeightBuffer terrainHeightBufferAddr;
	    float terrainHeightOriginX;
	    float terrainHeightOriginZ;
	    float terrainHeightCellSize;
	    uint terrainHeightCells;
	    uint terrainHeightValid;
	    uint terrainHeightWindow;
	    // Authored weather-shelter AABB list (fog volumes flagged block_weather).
	    WeatherShelterBuffer weatherShelterBufferAddr;
	    uint weatherShelterCount;
	    uint weatherShelterPad;
	    // Sheared roof heightfield window and shear.
	    WeatherRoofBuffer weatherRoofBufferAddr;
	    float weatherRoofOriginX;
	    float weatherRoofOriginZ;
	    float weatherRoofCellSize;
	    uint weatherRoofCells;
	    uint weatherRoofValid;
	    float weatherRoofSlopeX;
	    float weatherRoofSlopeZ;
	    float weatherRoofRefY;

	    // Per-frame shadow controls and routing shared by traditional and post
	    // passes.
	    CompactDescriptorIndexBuffer compactDescriptorBufferAddr;
	    ShadowCascadeBuffer shadowCascadeBufferAddr;
	    uint shadowPcfTaps;
	    uint shadowEnabled;

	    // Display-referred colour grading applied by the composite this frame.
	    float postColorSaturation;
	    float postColorContrast;
	    float postColorBrightness;
	    float postColorGamma;
	    float postVignetteIntensity;
	    float postVignetteRadius;
	    float postColorTintR;
	    float postColorTintG;
	    float postColorTintB;
	    // Moon direction (world space, pointing toward the moon) for the active
	    // day clock and lunar phase.
	    float skyMoonDirX;
	    float skyMoonDirY;
	    float skyMoonDirZ;
	    float skyMoonDirPad;

	    // Host-resolved active/cull camera dense indices (INVALID_INDEX if absent).
	    uint activeCameraDense;
	    uint cullCameraDense;
	    uint cameraDensePad0;
	    uint cameraDensePad1;
	    // 1 when any dynamic shadow caster class has draw-group rows; receivers
	    // skip the dynamic shadow map fetch when 0.
	    uint hasDynamicShadowCasters;
	};

#ifndef __cplusplus

// Deliberately not declared `readonly restrict`: glslang rejects passing a
// memory-qualified buffer-reference block as a function parameter, and the
// per-pixel/vertex hot shaders pass this reference into helpers instead of
// copying the 1.5 KB struct. Consumers only ever read it.
layout(buffer_reference, std430) buffer FrameContextBuffer { 
    FrameGlobalContext data; 
};

#define GET_FRAME_CONTEXT(ref) (ref).data

#endif

#endif