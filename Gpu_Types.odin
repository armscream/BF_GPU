// BF_GPU/Gpu_Types.odin
//
// GPU-side data layout types. Every struct mirrors a GLSL struct under
// Engine/src/Modules/BF_GPU/Shaders/Includes/Common/*.glsl byte for byte
// (std430 layout). Game code produces Render_* values (Types.odin) which the
// renderer packs into the Gpu_* pools in Scene.odin.

package BF_GPU

import "core:math"
import "core:os"
import Core "../../Core"
import mth "../../Core/BF_Math"

PIPELINE_TRADITIONAL :: 0
PIPELINE_MESHLET     :: 1
PIPELINE_COUNT       :: 2

MATERIAL_RENDER_COUNT :: 8

INVALID_INDEX          :: u32(0xFFFFFFFF)
VIS_PIPELINE_BIT       :: 31

// Host-side usage bit-set passed to GPU_Backend.create_asset_buffer. The backend
// translates it to native usage bits. The resource-class hints do not map to a
// Vulkan bit; they tell the arena router which persistent arena a storage-only
// payload belongs to.
Gpu_Buffer_Usage :: bit_set[Gpu_Buffer_Usage_Flag]
Gpu_Buffer_Usage_Flag :: enum u8 {
	Vertex_Buffer,
	Index_Buffer,
	Storage_Buffer,
	Uniform_Buffer,
	Shader_Device_Address,
	Transfer_Src,
	Transfer_Dst,
	// Resource-class hints; they route storage-only payloads to a persistent
	// arena. No hint and no vertex/index flag means a per-asset allocation.
	Mesh_Descriptor_Data,
	Node_Transform_Data,
	// Meshlet payloads route to their dedicated arenas (Gpu_Arena.odin).
	Meshlet_Vertex_Data,
	Meshlet_Triangle_Data,
	Meshlet_Descriptor_Data,
	Meshlet_Draw_Desc_Data,
	Meshlet_Collider_Data,
}

CHUNK_SIZE :: 32

// LOD bin thresholds, copied from Shaders/Includes/Utils/CullingUtils.glsl.
// These only drive the fallback used by assets that carry no cooked error
// data; keeping them low avoids the old behaviour of dropping a half-screen
// object to LOD 1.
LOD_THRESHOLD_0 :: 256.0
LOD_THRESHOLD_1 :: 128.0
LOD_THRESHOLD_2 :: 64.0
LOD_BUCKET_COUNT :: 4

// Mirrors IsModelSimpleEnoughForFastPath.
MAX_FAST_PATH_MESHES    :: 8
MAX_FAST_PATH_VERTICES  :: 4096

// Mirrors CalculateLodFromScreenSize. `screen_size_px` is the projected sphere
// footprint in pixels; `lod_bias` biases toward higher detail; `lod_count`
// clamps to the baked asset range (values < 1 become 1).
lod_select_from_screen_size :: #force_inline proc(
	screen_size_px, lod_bias: f32,
	lod_count: u32,
) -> u32 {
	effective := screen_size_px
	if lod_bias != 0.0 {
		effective = screen_size_px * math.pow(2.0, lod_bias)
	}
	lod: u32 = 3
	if effective > LOD_THRESHOLD_0 {
		lod = 0
	} else if effective > LOD_THRESHOLD_1 {
		lod = 1
	} else if effective > LOD_THRESHOLD_2 {
		lod = 2
	}
	count := lod_count
	if count == 0 {
		count = 1
	}
	if lod >= count {
		return count - 1
	}
	return lod
}

// Projected-error budget for the cooked-geometric-error selector; mirrors the
// GLSL constant in CullingUtils.glsl (LOD_MAX_SCREEN_ERROR_PIXELS).
LOD_MAX_SCREEN_ERROR_PIXELS :: f32(2.0)

// Width of the fine->coarse crossfade band as a fraction of the screen size at
// which the two levels switch; mirrors LOD_TRANSITION_BAND in CullingUtils.glsl.
LOD_TRANSITION_BAND :: f32(0.15)

// lod_transition_fade mirrors BfSelectLod's cooked-error transition band. Given
// the screen size where the next coarser level becomes acceptable, it returns
// 1..255 when the current size is inside the band (0 outside), quantizing how
// far the crossfade has progressed. The GPU emits the coarse level with the
// complementary dither side.
lod_transition_fade :: #force_inline proc(
	screen_size_px, switch_screen_px, band: f32,
) -> u32 {
	if band <= 0.0 || switch_screen_px <= 0.0 || screen_size_px <= switch_screen_px {
		return 0
	}
	band_start := switch_screen_px * (1.0 + band)
	if screen_size_px >= band_start do return 0
	t := (band_start - screen_size_px) / (band_start - switch_screen_px)
	return u32(clamp(t, 0.0, 1.0) * 255.0 + 0.5)
}

// Reports BF_GPU_FORCE_LOD0=1 once per process; pins both CPU and GPU paths to
// LOD0 for deterministic readback A/B comparisons.
@(private)
FORCE_LOD0_INIT: bool
@(private)
FORCE_LOD0: bool

force_lod0_enabled :: proc() -> bool {
	if !FORCE_LOD0_INIT {
		FORCE_LOD0_INIT = true
		FORCE_LOD0 = os.get_env_alloc("BF_GPU_FORCE_LOD0", context.temp_allocator) == "1"
	}
	return FORCE_LOD0
}

// Mirrors CalculateLodFromScreenError in CullingUtils.glsl. Picks the coarsest
// level whose target_error projects within LOD_MAX_SCREEN_ERROR_PIXELS; falls
// back to the screen-size selector when the asset carries no error data.
//
// `geometric_errors` are meshopt's *relative* deviations (fraction of the mesh
// extent), not model-space distances. The projected diameter is the mesh
// footprint in pixels, so the approximate on-screen error is
// `error * screen_size_px`. `local_radius` only guards degenerate inputs; the
// old `error * screen_size / radius` form assumed a fixed 2-unit extent, which
// over-simplified large architecture (most of Bistro).
lod_select_from_screen_error :: #force_inline proc(
	geometric_errors: []f32,
	screen_size_px, local_radius, lod_bias: f32,
	lod_count: u32,
) -> u32 {
	count := lod_count
	if count == 0 do count = 1
	if count > LOD_BUCKET_COUNT do count = LOD_BUCKET_COUNT

	// Behind the near plane / degenerate collider: keep the base LOD.
	if local_radius <= 0.0 || screen_size_px <= 0.0 || screen_size_px >= 0.5 * 100000.0 {
		return 0
	}

	allowed := LOD_MAX_SCREEN_ERROR_PIXELS
	if lod_bias != 0.0 {
		allowed *= f32(math.pow(2.0, f64(-lod_bias)))
	}

	has_error := false
	best: u32 = 0
	for l in 0 ..< count {
		error: f32 = 0
		if int(l) < len(geometric_errors) do error = geometric_errors[l]
		if error > 0.0 do has_error = true
		// Relative error -> approximate pixel displacement.
		if error*screen_size_px <= allowed do best = l
	}

	if !has_error {
		return lod_select_from_screen_size(screen_size_px, lod_bias, lod_count)
	}
	return best
}

// Number of LOD buckets the culling path indexes: min(lod_count,
// LOD_BUCKET_COUNT), at least 1.
lod_select_threshold_count :: #force_inline proc(lod_count: u32) -> u32 {
	if lod_count == 0 do return 1
	if lod_count > LOD_BUCKET_COUNT do return LOD_BUCKET_COUNT
	return lod_count
}

// Visibility buffer packing. R32G32_UINT, exactly the layout the
// Visibility.glsl macros produce.
VIS_MASK_PRIMITIVE_DATA :: u32(0x000FFFFF) // 20 bits
VIS_MASK_LOD            :: u32(0x3)        //  2 bits
VIS_MASK_MESH           :: u32(0x3FF)      // 10 bits
VIS_MASK_MS_TRIANGLE    :: u32(0x7F)       //  7 bits
VIS_MASK_MS_MESHLET     :: u32(0x1FFF)     // 13 bits

VIS_SHIFT_PRIMITIVE_DATA :: 0
VIS_SHIFT_LOD            :: 20
VIS_SHIFT_MESH           :: 22
VIS_SHIFT_MS_TRIANGLE    :: 0
VIS_SHIFT_MS_MESHLET     :: 7

// pack_visibility_entity packs (pipeline_bit | entity_id) into a u32.
pack_visibility_entity :: #force_inline proc(entity_id, pipeline_flag: u32) -> u32 {
	return entity_id | ((pipeline_flag & 0x1) << VIS_PIPELINE_BIT)
}

// pack_partial_traditional packs (lod, mesh) into the partial payload.
pack_partial_traditional :: #force_inline proc(lod, mesh: u32) -> u32 {
	return ((lod & VIS_MASK_LOD) << VIS_SHIFT_LOD) | ((mesh & VIS_MASK_MESH) << VIS_SHIFT_MESH)
}

// pack_partial_mesh_shader packs (meshlet, lod, mesh) into the partial payload.
pack_partial_mesh_shader :: #force_inline proc(meshlet, lod, mesh: u32) -> u32 {
	return ((meshlet & VIS_MASK_MS_MESHLET) << VIS_SHIFT_MS_MESHLET) |
	       ((lod & VIS_MASK_LOD) << VIS_SHIFT_LOD) |
	       ((mesh & VIS_MASK_MESH) << VIS_SHIFT_MESH)
}

// finalize_vis_traditional stamps the primitive id into the partial payload.
finalize_vis_traditional :: #force_inline proc(partial, primitive_id: u32) -> u32 {
	return partial | ((primitive_id & VIS_MASK_PRIMITIVE_DATA) << VIS_SHIFT_PRIMITIVE_DATA)
}

// finalize_vis_ms stamps the meshlet triangle index into the partial payload.
finalize_vis_ms :: #force_inline proc(partial, tri_idx: u32) -> u32 {
	return partial | ((tri_idx & VIS_MASK_MS_TRIANGLE) << VIS_SHIFT_MS_TRIANGLE)
}

// Component GLSL mirrors.

// Mirrors Transform.glsl::TransformComponent.
Gpu_Transform_Component :: struct {
	transform:    mth.Mat4, // 64
	transform_it: mth.Mat4, // 64
}

// Mirrors Transform.glsl::GpuNodeTransform.
Gpu_Node_Transform :: struct {
	global_transform:    mth.Mat4,
	global_transform_it: mth.Mat4,
}

// Mirrors Transform.glsl::TransformModelLink.
Gpu_Transform_Model_Link :: struct {
	entity_index:      u32,
	model_dense_index: u32,
}

// Mirrors Model.glsl::ModelComponent (std430 scalar layout).
Gpu_Model_Component :: struct {
	entity_index:     u32,
	model_index:      u32,
	flags:            u32,
	material_offset:  u32,
	pipeline_offset:  u32,
}

// Mirrors Camera.glsl::CameraComponent. 6 frustum planes packed after the
// matrices; vk-bodied view/proj matrices are column-major. Only the fields
// shaders read (plus the host HIZ snapshot) are kept; the non-Vulkan projection
// matrix is host-only and lives on Render_Camera.
Gpu_Camera :: struct {
	view:              mth.Mat4,
	view_inv:          mth.Mat4,
	proj_vulkan:       mth.Mat4,
	proj_vulkan_inv:   mth.Mat4,
	view_proj_vulkan:  mth.Mat4,
	view_proj_vulkan_inv: mth.Mat4,
	eye:               mth.Vec4,
	params:            mth.Vec4, // (near, far, _, _)
	frustum:           [6]mth.Vec4,
}

// Mirrors Mesh.glsl::GpuVertexPosition. Compact quantized layout:
//
//	packed.x = (x_u16 << 16) | y_u16
//	packed.y = (z_u16 << 16) | packed_index_u16
//
// `packed_index` carries the mesh slot in its low 16 bits; static meshes use
// node index 0. Words stay 32-bit because 16/8-bit storage buffers are not
// enabled.
Gpu_Vertex_Position :: struct {
	packed: [2]u32,
}

// Mirrors Mesh.glsl::GpuVertexAttributes.
//
//	packed.x = normal_oct_x | normal_oct_y << 8
//	         | tangent_oct_x << 16 | tangent_oct_y << 24
//	packed.y = uv_x_u16 | uv_y_u16 << 16
//
// The tangent octahedral Y byte carries the handedness in bit 0.
Gpu_Vertex_Attributes :: struct {
	packed: [2]u32,
}

// Mirrors Mesh.glsl::GpuMeshCollider.
Gpu_Mesh_Collider :: struct {
	center:    mth.Vec3,
	radius:    f32,
	aabb_min:  mth.Vec3,
	padding0:  f32,
	aabb_max:  mth.Vec3,
	padding1:  f32,
}

// Mirrors Mesh.glsl::GpuMeshletCollider.
Gpu_Meshlet_Collider :: struct {
	center:    mth.Vec3,
	radius:    f32,
	aabb_min:  mth.Vec3,
	padding0:  f32,
	aabb_max:  mth.Vec3,
	padding1:  f32,
	apex:      mth.Vec3,
	cutoff:    f32,
	axis:      mth.Vec3,
	padding2:  f32,
}

// Mirrors Mesh.glsl::GpuMeshInstance. One placement of a model base mesh:
// transform + inverse-transpose for shading, optional model-space wind payload
// for modular foliage, and the model-space AABB + LOD mask used by the culling
// shaders for per-placement frustum/occlusion culling and LOD selection.
Gpu_Mesh_Instance :: struct {
	transform:    [16]f32,
	transform_it: [16]f32,
	wind_pivot:   [3]f32,
	wind_packed:  u32,
	bounds_min:   [3]f32,
	lod_mask:     u32,
	bounds_max:   [3]f32,
	// GpuVertexWind.extra layout: geodesic distance bits 17..31 (+ flutter
	// bits for future instance payloads); zero falls back to Euclidean lever.
	wind_extra:   u32,
}
#assert(size_of(Gpu_Mesh_Instance) == 176)
#assert(offset_of(Gpu_Mesh_Instance, wind_packed) == 140)
#assert(offset_of(Gpu_Mesh_Instance, wind_extra) == 172)
#assert(offset_of(Gpu_Mesh_Instance, bounds_min) == 144)
#assert(offset_of(Gpu_Mesh_Instance, lod_mask) == 156)
#assert(offset_of(Gpu_Mesh_Instance, bounds_max) == 160)

// Mirrors Mesh.glsl::GpuModelAddresses. Sub-buffers are fetched by
// buffer_device_address, so their addresses must be written here for the
// culling and shading shaders to reach them through FrameGlobalContext.
Gpu_Model_Addresses :: struct {
	vertex_positions:         u64,
	vertex_attributes:        u64,
	indices:                  u64,
	mesh_material_indices:    u64,
	mesh_descriptors:         u64,
	mesh_colliders:           u64,
	lod_descriptors:          u64,
	meshlet_vertex_indices:   u64,
	meshlet_triangle_indices: u64,
	meshlet_descriptors:      u64,
	meshlet_draw_descriptors: u64,
	meshlet_colliders:        u64,
	node_transforms:          u64,
	// mesh_dequant points at the per-mesh dequantization table. The
	// shader indexes it with the mesh slot carried in the vertex's
	// packed index.
	mesh_dequant:             u64,
	// Optional per-vertex foliage wind payload (Gpu_Vertex_Wind). Zero when
	// the model carries no wind section.
	vertex_wind:              u64,

	is_ready:             u32,
	vertex_count:         u32,
	index_count:          u32,
	average_lod_idx_count: u32,
	mesh_count:           u32,
	mesh_dequant_count:   u32,

	// Model-level wind parameters: 0 = strength, speed, rolling, amplitude;
	// 1 = droop, phase, stiffness, reserved.
	wind_params0:    mth.Vec4,
	wind_params1:    mth.Vec4,

	// skin_model_index selects this model's entry in the Gpu_Skin_Model table
	// (Gpu_SKIN_MODEL_ROOT for a static mesh).
	skin_model_index:     u32,
	// BMODEL_WIND_FLAG_* set for this model.
	wind_flags:           u32,
	// Optional per-mesh-instance transform/wind table (Gpu_Mesh_Instance). Zero
	// for legacy models without explicit mesh instances.
	mesh_instances:       u64,

	global_collider: Gpu_Mesh_Collider,
}

// Fail the build if the std430 contract shifts; every model read after index 0
// would be silently corrupted.
#assert(size_of(Gpu_Mesh_Collider) == 48)
#assert(offset_of(Gpu_Model_Addresses, is_ready) == 120)
#assert(offset_of(Gpu_Model_Addresses, wind_params0) == 144)
#assert(offset_of(Gpu_Model_Addresses, wind_params1) == 160)
#assert(offset_of(Gpu_Model_Addresses, skin_model_index) == 176)
#assert(offset_of(Gpu_Model_Addresses, wind_flags) == 180)
#assert(offset_of(Gpu_Model_Addresses, mesh_instances) == 184)
#assert(offset_of(Gpu_Model_Addresses, global_collider) == 192)
#assert(size_of(Gpu_Model_Addresses) == 240)

// Mirrors Shared/Asset_Formats.Gpu_Mesh_Dequant and Mesh.glsl::GpuMeshDequant:
// position_scale/bias (per-unit scale, local minimum), uv_scale/bias. Four
// vec4-equivalents so it matches std430.
Gpu_Mesh_Dequant :: struct {
	position_scale: [4]f32,
	position_bias:  [4]f32,
	uv_scale:       [4]f32,
	uv_bias:        [4]f32,
}

// Per-(model, mesh, lod) descriptor; layout matches
// Shared/Asset_Formats.bmesh.Gpu_LOD_Descriptor.
Gpu_LOD_Descriptor :: struct {
	index_offset:  u32,
	index_count:   u32,
	vertex_offset: i32,
	target_error:  f32,
}

// Mirrors Mesh.glsl::MeshDrawDescriptor.
Gpu_Mesh_Draw_Descriptor :: struct {
	model_index:      u32,
	mesh_index:       u32,
	lod_index:        u32,
	instance_offset:  u32,
	max_instances:    u32,
	indirect_index:   u32,
	is_meshlet_pipe:  u32,
	// Byte-less index-chain base into the model's index buffer. The indirect
	// command keeps firstIndex == 0 so the fixed-function identity index buffer
	// never needs to span the whole (multi-million index) merged model; the
	// vertex shader adds this base before fetching the real index.
	index_base:       u32,
}

// Mirrors Mesh.glsl::GpuMeshletDrawDescriptor.
Gpu_Meshlet_Draw_Descriptor :: struct {
	meshlet_offset: u32,
	meshlet_count:  u32,
	material_index: u32,
	padding:        u32,
}

// One row of the host-built draw group table: the loader-built candidate
// command slot that owns the group plus the instance range the GPU culling
// chain fills. The compaction shader walks these rows in order, copying
// non-empty commands into a dense list and writing the matching descriptor
// index so the vertex shader can resolve through gl_DrawID after reordering.
Gpu_Draw_Group :: struct {
	command_index:     u32,
	instance_offset:   u32,
	instance_capacity: u32,
	descriptor_index:  u32,
	// Compact class of the mesh the command belongs to (see COMPACT_CLASS_* in
	// Gpu_Types.odin). The compaction pass writes the command into this class's
	// region of the compact list: opaque single-sided (cull back), opaque
	// double-sided (no cull) and transparent each get their own region.
	material_class:    u32,
	// 0 = traditional, 1 = meshlet. The reset pass clears the command this row
	// points at; compaction only consumes pipeline 0 rows.
	pipeline:          u32,
	// Shadow caster class bitfield (SHADOW_CASTER_CLASS_*).
	shadow_class:      u32,
	// First mesh-allocation slice (LOD 0) of this mesh's four-LOD block.
	// Shadow compaction reads sibling LOD slices through it.
	lod_base:          u32,
}

// Shadow caster categories used to split the static and dynamic cascade maps.
SHADOW_CASTER_CLASS_SOLID    :: u32(1 << 0)
SHADOW_CASTER_CLASS_BRANCH   :: u32(1 << 1)
SHADOW_CASTER_CLASS_LEAF     :: u32(1 << 2)
SHADOW_CASTER_CLASS_FROND    :: u32(1 << 3)
SHADOW_CASTER_CLASS_ANIMATED :: u32(1 << 4)
// Material needs the alpha-test shadow fragment (opaque casters use the
// depth-only solid shadow variant).
SHADOW_CASTER_CLASS_ALPHA     :: u32(1 << 5)
// Slot is the shadow-only leaf-cluster proxy card ("leaves_shadow"). It carries
// the leaf wind payload but no per-leaf geometry and renders only in the shadow
// layers.
SHADOW_CASTER_CLASS_CLUSTER_PROXY :: u32(1 << 6)
// Slot must never be drawn into a shadow layer: full leaf geometry whose shadow
// is cast by the cluster proxy, or the proxy slot itself when the A/B switch
// replays the per-leaf caster path. No shader reads this bit; it carries no
// caster class on its own.
SHADOW_CASTER_CLASS_NO_CAST       :: u32(1 << 7)

// Shadow cull bucket lives in bits 8..9 of the shadow_class word so the
// draw-group row layout stays unchanged. 0 = two-sided, 1 = cull back faces.
// DrawCompaction.comp mirrors the shift/mask and routes solid/animated casters
// to the matching compact region.
SHADOW_CULL_SHIFT :: u32(8)
SHADOW_CULL_MASK  :: u32(3) << SHADOW_CULL_SHIFT
SHADOW_CULL_NONE  :: u32(0)
SHADOW_CULL_BACK  :: u32(1)

// Mirrors Mesh.glsl::GpuMeshletDescriptor.
Gpu_Meshlet_Descriptor :: struct {
	vertex_indices_offset:   u32,
	vertex_count:            u32,
	triangle_indices_offset: u32,
	triangle_count:          u32,
}

// Culling pool types.

// Mirrors Culling.glsl::VisibleModelData.
Gpu_Visible_Model :: struct {
	entity_id:  u32,
	model_index: u32,
}

// Mirrors Culling.glsl::ModelAllocationInfo.
Gpu_Model_Allocation :: struct {
	max_instances:        u32,
	mesh_alloc_offset:    u32,
	mesh_alloc_count:     u32,
	// Levels actually baked into this model (1..ASSET_LOD_SLOTS). The GPU
	// LOD selector clamps against it so a model with fewer baked levels can
	// never pick an inactive mesh-allocation slot.
	lod_count:            u32,
	// Per-model overrides mirrored from Core.Asset_LOD_Settings. Zero biases and
	// distances keep the cooked-error heuristic; lod_override ASSET_LOD_AUTO
	// leaves the selector free.
	lod_bias:             f32,
	cull_distance:        f32,
	lod_override:         u32,
	lod_distance:         [Core.LOD_DISTANCE_SLOTS]f32,
	// Billboard/imposter proxy thresholds (0 disables) and the bindless texture
	// indices a proxy pass samples. Resolved from the per-asset profile.
	billboard_distance:   f32,
	imposter_distance:    f32,
	billboard_texture:    u32,
	imposter_texture:     u32,
	// proxy_mode is the resolved render mode: 0 = draw the mesh, 1 = draw the
	// billboard proxy, 2 = draw the imposter proxy. Set from the pinned
	// lod_override; the culling skips the mesh and a proxy pass draws the quad.
	proxy_mode:           u32,
	_pad0:                u32,
}

// Mirrors Culling.glsl::MeshAllocationInfo. 4 LODs per (model, mesh) slot;
// 2 pipelines x 8 material render types.
Gpu_Mesh_Allocation :: struct {
	descriptor_index:    u32,
	// Render_Material_Class of the mesh's material. Read by the host-side
	// draw-group table so compaction can bucket the command by class.
	material_class:      u32,
	// Shadow caster class (SHADOW_CASTER_CLASS_*), copied into Gpu_Draw_Group.
	shadow_class:        u32,
	// Range in the model's Gpu_Mesh_Instance table; each visible entity emits
	// instance_start..instance_start+instance_count into this command.
	instance_start:      u32,
	instance_count:      u32,
	indirect_indices:    [PIPELINE_COUNT][MATERIAL_RENDER_COUNT]u32,
	instance_offsets:    [PIPELINE_COUNT][MATERIAL_RENDER_COUNT]u32,
	active_types:        [PIPELINE_COUNT][MATERIAL_RENDER_COUNT]u32,
}

// Chunk types.

// Mirrors StaticChunk.glsl::StaticChunk. 32 entities per chunk; bounds are
// world-space AABB.
Gpu_Static_Chunk :: struct {
	min_bounds:          mth.Vec3,
	// Index into the chunk-local instance list (Static_Chunk_Instance_Index).
	first_entity_index:  u32,
	max_bounds:          mth.Vec3,
	entity_count:        u32,
}

// Mirrors StaticChunk.glsl::SceneAABB. Stores sortable-uint packed floats.
Gpu_Scene_AABB :: struct {
	min_x: u32, min_y: u32, min_z: u32,
	max_x: u32, max_y: u32, max_z: u32,
}

// Animation types.

// Mirrors Animation.glsl::GpuVertexSkinData. Four joint indices packed as u8
// and four weights packed as unorm8: 8 bytes per vertex.
Gpu_Vertex_Skin_Data :: struct {
	indices: u32,
	weights: u32,
}

// Mirrors Animation.glsl::AnimationComponent.
Gpu_Animation_Component :: struct {
	animation_index: u32,
	frame_index:     u32,
	padding0:        u32,
	padding1:        u32,
}

// Mirrors Animation.glsl::GpuAnimationDescriptor.
Gpu_Animation_Descriptor :: struct {
	frame_count:          u32,
	node_count:           u32,
	global_vertex_count:  u32,
	global_mesh_count:    u32,
	global_meshlet_count: u32,
	duration_in_seconds:  f32,
	sample_rate:          f32,
	padding:              f32,
}

// Mirrors Animation.glsl::GpuAnimationAddresses.
Gpu_Animation_Addresses :: struct {
	is_ready:                 u32,
	padding:                  u32,
	vertex_skin_data:         u64,
	node_transforms:          u64,
	frame_global_colliders:   u64,
	frame_mesh_colliders:     u64,
	frame_meshlet_colliders:  u64,
	descriptor:               Gpu_Animation_Descriptor,
	global_collider:          Gpu_Mesh_Collider,
}

// Material. Mirrors Material.glsl::Material. 15 packed texture/sampler pairs,
// each a u32 (textureId in low 24 bits, samplerId in high 8 bits).
Gpu_Material :: struct {
	color:                 mth.Vec4,
	emissive_color:        mth.Vec3,
	emissive_intensity:    f32,
	uv_scale:              mth.Vec2,
	metalness:             f32,
	roughness:             f32,
	ao_strength:           f32,
	packed_flags:          u32, // bit 0 double-sided, bit 1 transparent, bit 2 alpha-tested, bit 3 A2C, bit 4 virtual texture
	clearcoat_factor:      f32,
	clearcoat_roughness:   f32,
	specular_color:        mth.Vec3,
	specular_factor:       f32,
	ior:                   f32,
	albedo_texture:        u32,
	normal_texture:        u32,
	metalness_texture:     u32,
	roughness_texture:     u32,
	metallic_roughness_texture: u32,
	emissive_texture:      u32,
	ambient_occlusion_texture: u32,
	opacity_texture:       u32,
	clearcoat_texture:     u32,
	clearcoat_roughness_texture: u32,
	clearcoat_normal_texture: u32,
	specular_texture:      u32,
	specular_color_texture: u32,
	video_texture:         u32,
	// Generic extension material texture slot. The core shading path ignores it;
	// extensions define its meaning and sample it through their own shaders.
	custom_texture_0:      u32,
	// Linear thin-surface transmission tint; zero disables subsurface scattering.
	subsurface_color:      mth.Vec3,
	subsurface_pad:        f32,
}

// Compile-time parity with Material.glsl::Material (std430 offsets; the struct
// rounds up to the 16-byte vec4 alignment).
#assert(size_of(Gpu_Material) == 160)
#assert(offset_of(Gpu_Material, emissive_color) == 16)
#assert(offset_of(Gpu_Material, uv_scale) == 32)
#assert(offset_of(Gpu_Material, packed_flags) == 52)
#assert(offset_of(Gpu_Material, specular_color) == 64)
#assert(offset_of(Gpu_Material, ior) == 80)
#assert(offset_of(Gpu_Material, albedo_texture) == 84)
#assert(offset_of(Gpu_Material, video_texture) == 136)
#assert(offset_of(Gpu_Material, custom_texture_0) == 140)
#assert(offset_of(Gpu_Material, subsurface_color) == 144)

// Material flag bits (packed_flags).
MATERIAL_FLAG_DOUBLE_SIDED :: 1 << 0
MATERIAL_FLAG_TRANSPARENT  :: 1 << 1
MATERIAL_FLAG_ALPHA_TESTED :: 1 << 2
// Opt-in per material: use per-sample alpha-to-coverage under MSAA instead of
// the hard 0.5 discard. Does not affect the render-type bucket.
MATERIAL_FLAG_ALPHA_TO_COVERAGE :: 1 << 3
// The material's textures are a virtual-texture candidate: the loader streams
// them and the residency engine may serve them from a tile pool. Set when any
// bound texture was cooked with the .btex VT flag.
MATERIAL_FLAG_VIRTUAL_TEXTURE :: 1 << 4

// Maps the (transparent, alpha_tested, double_sided) flags into the 0..7
// shader-side slot.
material_render_type :: #force_inline proc(packed_flags: u32) -> u32 {
	transparent  := (packed_flags & MATERIAL_FLAG_TRANSPARENT)  != 0
	alpha_tested := (packed_flags & MATERIAL_FLAG_ALPHA_TESTED) != 0
	double_sided := (packed_flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0
	switch {
	case transparent && alpha_tested: return double_sided ? 7 : 6
	case transparent:                  return double_sided ? 5 : 4
	case alpha_tested:                 return double_sided ? 3 : 2
	case:                              return double_sided ? 1 : 0
}
}

material_render_attributes :: #force_inline proc(flags: u32) -> (
material_class: Render_Material_Class,
cull_mode:      Render_Cull_Mode,
) {
material_class = (flags & MATERIAL_FLAG_TRANSPARENT) != 0 ? .Transparent : .Opaque
cull_mode = (flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0 ? .None : .Back
return
}

// BF_GPU_SHADOW_CULL=0 disables the Stage A cull-back bucket for A/B runs.
shadow_cull_back_enabled := true

// Shadow-pass cull rule derived from material flags: closed single-sided opaque
// geometry renders its light-facing faces; double-sided shells and blended
// surfaces stay two-sided (the previous behavior). A front-face bucket is
// reserved for a future explicit material override.
shadow_cull_for_material :: #force_inline proc(flags: u32) -> u32 {
	if !shadow_cull_back_enabled do return SHADOW_CULL_NONE
	if (flags & (MATERIAL_FLAG_TRANSPARENT | MATERIAL_FLAG_DOUBLE_SIDED)) != 0 do return SHADOW_CULL_NONE
	return SHADOW_CULL_BACK
}

shadow_class_apply_material :: #force_inline proc(shadow_class, flags: u32) -> u32 {
	cull := shadow_cull_for_material(flags)
	out := (shadow_class & ~(SHADOW_CULL_MASK | SHADOW_CASTER_CLASS_ALPHA)) | ((cull & 3) << SHADOW_CULL_SHIFT)
	if (flags & (MATERIAL_FLAG_ALPHA_TESTED | MATERIAL_FLAG_TRANSPARENT)) != 0 do out |= SHADOW_CASTER_CLASS_ALPHA
	return out
}

// Shadow compaction regions (one per caster class x cull/alpha split) and the
// per-layer compact list layout. Every layer owns SHADOW_REGION_COUNT regions in
// the shadow compact command/descriptor/count buffers.
SHADOW_REGION_STATIC             :: u32(0)
SHADOW_REGION_STATIC_BACK        :: u32(1)
SHADOW_REGION_STATIC_OPAQUE      :: u32(2)
SHADOW_REGION_STATIC_OPAQUE_BACK :: u32(3)
SHADOW_REGION_FOLIAGE            :: u32(4)
SHADOW_REGION_FROND              :: u32(5)
SHADOW_REGION_ANIMATED           :: u32(6)
SHADOW_REGION_ANIMATED_BACK      :: u32(7)
// Opaque wind-caster slots (bark, trunks, roots) that sway every frame but need
// no alpha test: dynamic layers draw this region with the solid depth-only
// pipeline instead of the alpha-test foliage pipeline.
SHADOW_REGION_BRANCH_OPAQUE      :: u32(8)
SHADOW_REGION_COUNT              :: u32(9)
SHADOW_COMPACT_CLASS_CAPACITY    :: u32(8192)
SHADOW_COMPACT_CLASS_COUNT       :: SHADOW_REGION_COUNT * u32(SHADOW_LAYER_COUNT)
// Shadow compact descriptors live after the main compact command capacity in
// the shared descriptor buffer; the vertex shader still indexes one buffer.
SHADOW_COMPACT_DESCRIPTOR_BASE   :: u32(131_072)

// Lights. Mirrors Light.glsl. Every struct is 64 bytes so its std430 array
// stride is 16-byte aligned and matches the host size.
//
// Light flag bits packed into the per-type `flags` word set.
GPU_LIGHT_FLAG_CAST_SHADOW :: 1 << 0

Gpu_Directional_Light :: struct {
	// xyz: unit direction toward the light. w: intensity.
	direction_intensity: mth.Vec4,
	// rgb: linear colour. a: unused.
	colour:              mth.Vec4,
	// x: shadow map index (INVALID_INDEX when unused).
	// y: GPU_LIGHT_FLAG_CAST_SHADOW. z/w: reserved.
	flags:               [4]u32,
	_padding:            mth.Vec4,
}

Gpu_Point_Light :: struct {
	// xyz: world position. w: influence radius.
	position_radius:  mth.Vec4,
	// rgb: linear colour. w: intensity.
	colour_intensity: mth.Vec4,
	// x: shadow map index (INVALID_INDEX until point shadows exist).
	// y: GPU_LIGHT_FLAG_CAST_SHADOW. z/w: reserved.
	flags:            [4]u32,
	_padding:         mth.Vec4,
}

Gpu_Spot_Light :: struct {
	// xyz: world position. w: range.
	position_radius:    mth.Vec4,
	// xyz: unit cone direction (light forward). w: cos(outer cone).
	direction_cos_outer: mth.Vec4,
	// rgb: linear colour. w: intensity.
	colour_intensity:   mth.Vec4,
	// x: cos(inner cone). y: falloff exponent. z: shadow map index.
	// w: GPU_LIGHT_FLAG_CAST_SHADOW.
	cone_params:        mth.Vec4,
}

#assert(size_of(Gpu_Directional_Light) == 64)
#assert(size_of(Gpu_Point_Light) == 64)
#assert(size_of(Gpu_Spot_Light) == 64)

// GPU particle emitter. Mirrors Particle.glsl::GpuParticleEmitter.
Gpu_Particle_Emitter :: struct {
	// xyz: world position. w: initial speed.
	position_speed:  mth.Vec4,
	// x: spawn rate (particles/second). y: lifetime (seconds).
	// z: emission cone half-angle (radians). w: base size (metres).
	params:          mth.Vec4,
	// rgb: linear colour. a: base alpha.
	colour:          mth.Vec4,
	// xyz: gravity (m/s²). w: linear drag (1/s).
	gravity_drag:    mth.Vec4,
	// x/y: seed low/high. z: authored max particles. w: blend in the low
	// byte, atlas index in the high 16 bits.
	misc:            [4]u32,
}

// One compacted render instance. Mirrors Particle.glsl::GpuParticleInstance.
Gpu_Particle_Instance :: struct {
	// xyz: world position. w: size.
	position_size: mth.Vec4,
	// rgb: linear colour. a: alpha after the age fade.
	colour:        mth.Vec4,
	// xy: atlas uv min. zw: atlas uv max (0..1 when no atlas).
	uv:            mth.Vec4,
}

// Non-indexed indirect draw command. Mirrors VkDrawIndirectCommand and
// Particle.glsl::ParticleDrawCommand.
Gpu_Particle_Draw_Command :: struct {
	vertex_count:   u32,
	instance_count: u32,
	first_vertex:   u32,
	first_instance: u32,
}

#assert(size_of(Gpu_Particle_Emitter) == 80)
#assert(size_of(Gpu_Particle_Instance) == 48)
#assert(size_of(Gpu_Particle_Draw_Command) == 16)

// Mirrors Particle.glsl. The indirect buffer has one command per bucket.
PARTICLE_BUCKET_ADDITIVE :: u32(0)
PARTICLE_BUCKET_ALPHA    :: u32(1)
PARTICLE_BUCKET_COUNT    :: u32(2)

// One entry of the entity -> light lookup. The type lives in the top two bits
// so a single sparse map covers all three light pools.
Gpu_Light_Ref :: distinct u32
GPU_LIGHT_REF_INDEX_MASK :: u32(0x3FFFFFFF)
GPU_LIGHT_REF_TYPE_SHIFT :: 30

gpu_light_ref_pack :: #force_inline proc(type: Light_Type, index: u32) -> Gpu_Light_Ref {
	return Gpu_Light_Ref((index & GPU_LIGHT_REF_INDEX_MASK) | (u32(type) << GPU_LIGHT_REF_TYPE_SHIFT))
}

gpu_light_ref_index :: #force_inline proc(ref: Gpu_Light_Ref) -> u32 {
	return u32(ref) & GPU_LIGHT_REF_INDEX_MASK
}

// Forward+ clusters: one 16x16 screen tile x one exponential depth slice. Light
// lists are global per type; each cluster stores a contiguous range so no
// single cluster has a fixed light cap. Mirrors Light.glsl.
FORWARD_PLUS_TILE_SIZE :: u32(16)
FORWARD_PLUS_CLUSTER_SLICES :: u32(16)
// The cluster depth partition is decoupled from the camera planes. The host
// distributes FORWARD_PLUS_CLUSTER_SLICES logarithmically between cluster_near
// and cluster_far, and caps cluster_far to the farthest point/spot light reach
// so the slices stay concentrated where lights can actually contribute. 0.1
// matches the common camera near; the shaders fall back to the camera planes
// when the host leaves either bound zero.
FORWARD_PLUS_CLUSTER_NEAR :: f32(0.1)
// Global list entries reserved per cluster. Pools are sized
// cluster_count * factor, so the total admitted light count bounds the
// allocation, not any one cluster.
FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR :: u32(8)
FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR  :: u32(4)
// Upper bound on the per-cluster budget. The pool is sized
// cluster_count * budget and every cluster is clamped to that budget in pool
// order, so a dense scene can never overrun the global list and the stored set
// no longer depends on the atomic reservation order.
FORWARD_PLUS_CLUSTER_POINT_LIST_MAX :: u32(32)
FORWARD_PLUS_CLUSTER_SPOT_LIST_MAX  :: u32(32)

forward_plus_cluster_light_budget :: #force_inline proc(
	light_count, factor, max_budget: u32,
) -> u32 {
	return min(max(light_count, factor), max_budget)
}

// The compact draw list is split into one region per compact class so the
// opaque and transparent passes stop rasterizing each other's geometry, and
// the opaque pass can bind a backface-culling pipeline for single-sided
// materials while double-sided ones keep the no-cull pipeline. The opaque
// classes are also split into static and skinned regions so static geometry
// keeps the cheaper static-vertex pipeline even when a frame contains skinned
// actors. The class is encoded per mesh in Gpu_Mesh_Allocation.material_class.
// Shadow caster regions let the shadow pass draw static and dynamic casters
// into separate maps without re-filtering. Mirrors COMPACT_DRAW_CLASS_COUNT in
// DrawCompaction.comp.
COMPACT_DRAW_CLASS_COUNT :: u32(12)
COMPACT_CLASS_OPAQUE_BACK          :: u32(0) // opaque, single-sided (hardware cull back)
COMPACT_CLASS_OPAQUE_NONE          :: u32(1) // opaque, double-sided (no cull)
COMPACT_CLASS_TRANSPARENT          :: u32(2) // transparent (no cull)
COMPACT_CLASS_OPAQUE_BACK_SKINNED  :: u32(3) // opaque single-sided, skinned
COMPACT_CLASS_OPAQUE_NONE_SKINNED  :: u32(4) // opaque double-sided, skinned
COMPACT_CLASS_SHADOW_STATIC        :: u32(5) // static casters (SOLID)
COMPACT_CLASS_SHADOW_FOLIAGE       :: u32(6) // wind branches + leaves (LEAF/BRANCH)
COMPACT_CLASS_SHADOW_FROND         :: u32(7) // wind fronds (FROND, skipped in cascade 1)
COMPACT_CLASS_SHADOW_ANIMATED      :: u32(8) // skinned/animated actors (ANIMATED)
COMPACT_CLASS_SHADOW_STATIC_BACK    :: u32(9) // single-sided static casters (cull back)
COMPACT_CLASS_SHADOW_ANIMATED_BACK  :: u32(10) // single-sided skinned casters (cull back)
// Shadow-only foliage proxy cards: never drawn by any camera pass, the shadow
// compaction routes them by shadow_class into the foliage region.
COMPACT_CLASS_SHADOW_PROXY          :: u32(11)
// Offset from the static opaque class (back/none) to its skinned sibling.
COMPACT_CLASS_SKINNED_OFFSET       :: u32(3)

// Mirrors Light.glsl::ForwardPlusClusterRange; offsets index the global
// point / spot light lists.
Gpu_Cluster_Light_Range :: struct {
	point_offset:  u32,
	point_count:   u32,
	spot_offset:   u32,
	spot_count:    u32,
	// Non-zero when depth-bounded culling truncated the list; the froxel pass
	// falls back to the full light pools for these clusters.
	bounds_culled: u32,
}

forward_plus_cluster_count :: #force_inline proc(tile_x, tile_y, slices: u32) -> u32 {
	return tile_x * tile_y * max(slices, 1)
}

// Per-visible-instance resolved indices for the traditional vertex path. The
// geometry culling writes one entry per visible instance slot (the same slot as
// Global_Instance_Index); the vertex reads it to skip the entity -> sparse-map
// -> component chain. 16 bytes keeps the std430 stride simple.
Gpu_Instance_Meta :: struct {
	model_dense:     u32,
	transform_dense: u32,
	material_offset: u32,
	// Dithered LOD transition value (mirrors Utils/LodFade.glsl): bit 31 marks
	// the coarse side, the low eight bits are the band weight. Zero draws the
	// level undithered.
	lod_fade:        u32,
}
#assert(size_of(Gpu_Instance_Meta) == 16)

// FrameGlobalContext. Mirrors FrameGlobalContext.glsl: the single SSBO the
// culling / HiZ / Morton / shading shaders read every frame. std430 layout, so
// padding must match the GLSL declaration exactly.
Gpu_Frame_Global_Context :: struct {
	texture_metadata_buffer_addr: u64,
	environment_buffer_addr:      u64,

	global_draw_count_buffer_addr:           u64,
	global_instance_index_buffer_addr:       u64,
	global_indirect_command_buffer_addr:     u64,
	global_indirect_command_desc_buffer_addr: u64,
	// Meshlet commands / draw descriptors live in their own buffers so their
	// gl_DrawID indexes a dense cluster-only list (the traditional sparse
	// command list would otherwise collide).
	global_meshlet_command_buffer_addr:       u64,
	global_meshlet_draw_desc_buffer_addr:     u64,
	global_model_allocation_buffer_addr:     u64,
	global_mesh_allocation_buffer_addr:      u64,

	camera_visible_index_buffer_addr: u64,
	camera_buffer_addr:               u64,
	camera_sparse_map_buffer_addr:    u64,

	transform_buffer_addr:            u64,
	transform_sparse_map_buffer_addr: u64,
	transform_model_link_buffer_addr: u64,

	static_chunk_data_buffer_addr:          u64,
	static_chunk_visible_index_buffer_addr: u64,
	static_chunk_count_buffer_addr:         u64,

	model_address_buffer_addr:        u64,
	model_buffer_addr:                u64,
	model_sparse_map_buffer_addr:     u64,
	model_count_buffer_addr:          u64,
	model_visible_index_buffer_addr:  u64,

	animation_address_buffer_addr:    u64,
	animation_buffer_addr:            u64,
	animation_sparse_map_buffer_addr: u64,

	// Per-asset Gpu_Skin_Model table the palette pass and the vertex shader
	// read. The palette block lives on the per-instance entry.
	skin_model_buffer_addr: u64,
	skin_instance_buffer_addr: u64,
	skin_instance_sparse_map_buffer_addr: u64,
	skin_palette_buffer_addr: u64,

	material_lookup_buffer_addr: u64,
	material_buffer_addr:        u64,
	pipeline_lookup_buffer_addr: u64,

	direction_light_indirect_command_buffer_addr:  u64,
	direction_light_visible_index_buffer_addr:     u64,
	direction_light_data_buffer_addr:              u64,
	direction_light_sparse_map_buffer_addr:        u64,

	direction_light_shadow_indirect_geometry_command_buffer_addr: u64,
	direction_light_shadow_sparse_map_buffer_addr:                u64,
	direction_light_shadow_data_buffer_addr:                      u64,
	direction_light_shadow_collider_data_buffer_addr:             u64,
	direction_light_shadow_instance_buffer_addr:                  u64,
	direction_light_visible_shadow_index_buffer_addr:             u64,
	direction_light_shadow_model_count_buffer_addr:               u64,
	direction_light_shadow_model_visible_index_buffer_addr:       u64,
	direction_light_shadow_chunk_count_buffer_addr:               u64,
	direction_light_shadow_chunk_visible_index_buffer_addr:       u64,
	direction_light_shadow_morton_chunk_count_buffer_addr:        u64,
	direction_light_shadow_morton_chunk_visible_index_buffer_addr: u64,
	direction_light_shadow_animated_static_dispatch_buffer_addr:  u64,
	direction_light_shadow_animated_static_list_buffer_addr:      u64,

	spot_light_indirect_command_buffer_addr:  u64,
	spot_light_visible_index_buffer_addr:     u64,
	spot_light_data_buffer_addr:              u64,
	spot_light_collider_buffer_addr:          u64,
	spot_light_sparse_map_buffer_addr:        u64,

	spot_light_shadow_indirect_geometry_command_buffer_addr: u64,
	spot_light_shadow_instance_buffer_addr:                  u64,
	spot_light_shadow_unsorted_instance_buffer_addr:         u64,
	spot_light_draw_descriptor_buffer_addr:                  u64,
	spot_light_shadow_sparse_map_buffer_addr:                u64,
	spot_light_shadow_data_buffer_addr:                      u64,
	spot_light_visible_shadow_index_buffer_addr:             u64,
	spot_light_shadow_model_count_buffer_addr:               u64,
	spot_light_shadow_model_visible_index_buffer_addr:       u64,
	spot_light_shadow_chunk_count_buffer_addr:               u64,
	spot_light_shadow_chunk_visible_index_buffer_addr:       u64,
	spot_light_shadow_morton_chunk_count_buffer_addr:        u64,
	spot_light_shadow_morton_chunk_visible_index_buffer_addr: u64,
	spot_light_shadow_grid_lookup_buffer_addr:               u64,
	spot_light_shadow_visible_count_buffer_addr:             u64,
	spot_light_shadow_draw_call_key_buffer_addr:             u64,
	spot_light_shadow_sort_values_buffer_addr:               u64,
	spot_light_shadow_visible_mesh_count_buffer_addr:        u64,
	spot_light_shadow_finalize_dispatch_buffer_addr:         u64,
	spot_light_shadow_atlas_sort_key_buffer_addr:            u64,
	spot_light_shadow_atlas_sort_value_buffer_addr:          u64,

	point_light_indirect_command_buffer_addr:  u64,
	point_light_visible_index_buffer_addr:     u64,
	point_light_data_buffer_addr:              u64,
	point_light_collider_buffer_addr:          u64,
	point_light_sparse_map_buffer_addr:        u64,

	point_light_shadow_indirect_geometry_command_buffer_addr: u64,
	point_light_shadow_sparse_map_buffer_addr:                u64,
	point_light_shadow_data_buffer_addr:                      u64,
	point_light_shadow_instance_buffer_addr:                  u64,
	point_light_shadow_unsorted_instance_buffer_addr:         u64,
	point_light_draw_descriptor_buffer_addr:                  u64,
	point_light_visible_shadow_index_buffer_addr:             u64,
	point_light_shadow_model_count_buffer_addr:               u64,
	point_light_shadow_model_visible_index_buffer_addr:       u64,
	point_light_shadow_chunk_count_buffer_addr:               u64,
	point_light_shadow_chunk_visible_index_buffer_addr:       u64,
	point_light_shadow_morton_chunk_count_buffer_addr:        u64,
	point_light_shadow_morton_chunk_visible_index_buffer_addr: u64,
	point_light_shadow_grid_lookup_buffer_addr:               u64,
	point_light_shadow_visible_count_buffer_addr:             u64,
	point_light_shadow_draw_call_key_buffer_addr:             u64,
	point_light_shadow_sort_values_buffer_addr:               u64,
	point_light_shadow_visible_mesh_count_buffer_addr:        u64,
	point_light_shadow_finalize_dispatch_buffer_addr:         u64,
	point_light_shadow_atlas_sort_key_buffer_addr:            u64,
	point_light_shadow_atlas_sort_value_buffer_addr:          u64,

	forward_plus_cluster_range_buffer_addr:      u64,
	forward_plus_cluster_total_count_buffer_addr: u64,
	forward_plus_cluster_point_index_list_buffer_addr: u64,
	forward_plus_cluster_spot_index_list_buffer_addr:  u64,
	forward_plus_overflow_count_buffer_addr:     u64,

	wireframe_mesh_aabb_indirect_command_buffer_addr:   u64,
	wireframe_mesh_sphere_indirect_command_buffer_addr: u64,

	scene_aabb_buffer_addr:                u64,
	morton_keys_buffer_addr:               u64,
	morton_values_buffer_addr:             u64,
	morton_chunk_data_buffer_addr:         u64,
	morton_chunk_indirect_dispatch_addr:   u64,
	morton_chunk_indirect_draw_addr:       u64,
	morton_chunk_visible_indirect_dispatch_addr: u64,
	morton_chunk_visible_index_buffer_addr: u64,
	morton_chunk_transforms_index_buffer_addr: u64,

	ssao_kernel_buffer_addr: u64,

	box_collider_sparse_map_buffer_addr:     u64,
	box_collider_data_buffer_addr:           u64,
	sphere_collider_sparse_map_buffer_addr:  u64,
	sphere_collider_data_buffer_addr:        u64,
	capsule_collider_sparse_map_buffer_addr: u64,
	capsule_collider_data_buffer_addr:       u64,

	hierarchy_sparse_map_buffer_addr: u64,
	selection_outline_buffer_addr:    u64,

	screen_width:         f32,
	screen_height:        f32,
	ambient_strength:     f32,
	emissive_strength:    f32,
	alpha_limit_discard:  f32,

	enable_meshlet_cone_culling: u32,

	enable_chunk_frustum_culling:      u32,
	enable_model_frustum_culling:      u32,
	enable_mesh_frustum_culling:       u32,
	enable_meshlet_frustum_culling:    u32,
	enable_point_light_frustum_culling: u32,
	enable_spot_light_frustum_culling:  u32,

	enable_chunk_occlusion_culling:      u32,
	enable_model_occlusion_culling:      u32,
	enable_mesh_occlusion_culling:       u32,
	enable_meshlet_occlusion_culling:    u32,
	enable_point_light_occlusion_culling: u32,
	enable_spot_light_occlusion_culling:  u32,

	enable_forward_plus_emissive_ao:    u32,
	enable_forward_plus_point_lights:   u32,
	enable_forward_plus_spot_lights:    u32,
	enable_forward_plus_directional_lights: u32,

	global_indirect_command_count:     u32,
	global_traditional_commands_count: u32,
	global_meshlet_commands_count:     u32,

	main_camera_entity:   u32,
	active_camera_entity: u32,

	static_chunk_count: u32,
	model_count:        u32,
	direction_light_count:  u32,
	active_direction_light_count: u32,
	point_light_count:      u32,
	spot_light_count:       u32,

	enable_geometry_bvh_culling:      u32,
	enable_direction_light_bvh_culling: u32,
	enable_spot_light_bvh_culling:    u32,
	enable_point_light_bvh_culling:   u32,

	all_transform_count:     u32,
	static_transform_count:  u32,
	dynamic_transform_count: u32,
	stream_transform_count:  u32,
	non_static_transform_count: u32,

	tile_size:        u32,
	tile_count_x:     u32,
	tile_count_y:     u32,
	hiz_mip_level:    f32,
	cluster_slice_count: u32,

	enable_ssao:       u32,
	enable_ssao_light: u32,

	active_direction_light_shadow_count: u32,
	direction_light_shadow_lod_bias:      u32,
	direction_light_shadow_max_dir_lights: u32,
	direction_light_shadow_max_cascades:  u32,
	direction_light_shadow_multiplier:    u32,
	direction_light_shadow_atlas_size:    u32,
	direction_light_shadow_min_block_size: u32,
	direction_light_shadow_grid_size:     u32,
	direction_light_shadow_hiz_mip_levels: u32,

	spot_light_shadow_lod_bias:   u32,
	spot_light_shadow_multiplier: u32,
	spot_light_shadow_atlas_size: u32,
	spot_light_shadow_min_block_size: u32,
	spot_light_shadow_grid_size:  u32,
	spot_light_shadow_hiz_mip_levels: u32,

	point_light_shadow_lod_bias:   u32,
	point_light_shadow_multiplier: u32,
	point_light_shadow_atlas_size: u32,
	point_light_shadow_min_block_size: u32,
	point_light_shadow_grid_size:  u32,
	point_light_shadow_hiz_mip_levels: u32,

	brdf_lut_texture_index:   u32,
	active_environment_index: u32,

	// Sun direction (world space, pointing toward the light) recovered from
	// the environment map. Zero when no HDRI was loaded; the shaders then
	// fall back to the analytic key-light direction.
	sun_dir_x: f32,
	sun_dir_y: f32,
	sun_dir_z: f32,

	// Key-light colour from the environment's brightest texel, luminance-
	// normalised to SUN_KEY_LUMINANCE. Zero when no HDRI was loaded; the
	// shader then falls back to its analytic light colour. The trailing pad
	// keeps this block 16 bytes so Odin and std430 agree on the tail size.
	sun_radiance_x: f32,
	sun_radiance_y: f32,
	sun_radiance_z: f32,
	sun_radiance_pad: f32,

	// Device address of this frame slot's host-visible GPU culling counter
	// array (Vk_Culling_Stats.odin). The reset pass zeroes it and every
	// culling pass atomically increments the per-level counters. Zero when
	// the counters could not be created; the shaders then skip the bumps.
	culling_stats_buffer_addr: u64,

	// Device address of this frame's virtual-texture feedback buffer. Placed next
	// to culling_stats_buffer_addr (an offset the culling compute passes prove is
	// correct) so the shaded VT append lands at the same offset the shader reads.
	// Header Vt_Feedback_Header + entries; zero disables the append.
	vt_feedback_buffer_addr: u64,

	// Device address of this frame's virtual-texture page table
	// (Vt_Page_State[] indexed by bindless texture slot). The material shader
	// uses it to clamp LOD and request mip-0 pages. Zero disables the VT path.
	vt_page_table_buffer_addr: u64,

	// Device address of the host-written virtual-texture residency bits: one bit
	// per mip-0 page, addressed through Vt_Page_State.residency_base. The shader
	// samples mip 0 only when the pages its footprint touches are set.
	vt_residency_buffer_addr: u64,

	// Entity -> packed Gpu_Light_Ref lookup. Uploaded per frame from the light
	// pools; not read by the Stage 6 shading path (which indexes the pools
	// directly), but it is the stable lookup point/spot shadow passes need.
	light_sparse_map_buffer_addr: u64,

	// Height fog / aerial perspective. The composite integrates the exponential
	// density analytically along the view ray. Kept as individual scalars so the
	// std430 offsets match the GLSL struct without padding traps.
	fog_density:      f32,
	fog_falloff:      f32,
	fog_base_height:  f32,
	fog_start:        f32,
	fog_max_distance: f32,
	fog_sun_scatter:  f32,
	fog_anisotropy:   f32,
	fog_pad:          f32,
	fog_color_r:      f32,
	fog_color_g:      f32,
	fog_color_b:      f32,
	fog_color_pad:    f32,

	// GPU particles (Stage 22).
	particle_emitter_buffer_addr:  u64,
	particle_instance_buffer_addr: u64,
	particle_indirect_buffer_addr: u64,
	particle_emitter_count:        u32,
	particle_budget:               u32,
	particle_time:                 f32,
	particle_dt:                   f32,

	// Host-written chunk-local -> render-slot mapping. Static_Chunk_Data's
	// first_entity_index indexes this list, so a chunk that reuses render slots
	// out of order still resolves the right transform / model / link.
	static_chunk_instance_index_buffer_addr: u64,

	// Host-compacted candidate chunk ids for this frame (Chunk_Hierarchy.odin).
	// When static_chunk_hierarchy_enabled is 1 the chunk culling pass reads
	// candidate ids from the buffer and dispatch is bounded by
	// static_chunk_candidate_count; 0 means direct gl_GlobalInvocationID indexing.
	static_chunk_candidate_index_buffer_addr: u64,
	static_chunk_candidate_count:             u32,
	static_chunk_hierarchy_enabled:           u32,

	// Per-render-slot claim table for multi-cell membership. The reset pass zeroes
	// [0, static_chunk_claim_count); the static-model cull atomically claims a
	// slot so an instance listed in several cells is drawn once.
	static_chunk_claim_buffer_addr:           u64,
	static_chunk_claim_count:                 u32,
	// Entity the culling passes resolve to get their cull camera. Normally the
	// active camera entity; while the CullingBounds snapshot is frozen it points
	// at a synthetic camera holding the captured matrices, so geometry is culled
	// against the frozen frustum while shading keeps using the live active camera.
	cull_camera_entity:                       u32,

	// Forward+ cluster depth bounds. Produced per frame by the renderer from
	// the active camera and the point/spot light reach; 0 disables the override
	// and the culling/shading shaders use the camera near/far instead.
	cluster_near: f32,
	cluster_far:  f32,

	// Resolved per-visible-instance indices (Gpu_Instance_Meta), indexed by the
	// same slot as global_instance_index_buffer_addr. Written by the geometry
	// culling; read by the traditional vertex shader.
	global_instance_meta_buffer_addr: u64,
	// 1 when the GPU culling authored the meta buffer this frame. The CPU
	// visibility bridge writes the instance list on the host without meta, so
	// the vertex must fall back to the sparse-map lookup there.
	instance_meta_valid: u32,
	_instance_meta_pad:  u32,

	// Per-map atmosphere / sky controls. sky_mode: 0 = HDRI, 1 = hybrid
	// (HDRI background + procedural aerial perspective), 2 = procedural Hillaire-style sky.
	sky_mode:             u32,
	sky_rayleigh:         f32,
	sky_mie:              f32,
	sky_ozone:            f32,
	sky_haze:             f32,
	sky_sun_intensity:    f32,
	sky_cloud_coverage:   f32,
	sky_cloud_density:    f32,
	sky_cloud_altitude:   f32,
	sky_ground_albedo:    f32,
	sky_time:             f32,
	sky_pad:              u32,

	// Froxel volumetric fog grid (GPU storage buffer written by Froxel.comp).
	froxel_grid_buffer_addr: u64,
	froxel_width:            u32,
	froxel_height:           u32,
	froxel_slices:           u32,
	froxel_pad:              u32,

	// Per-map volumetric fog tuning.
	fog_density_scale:      f32,
	fog_sun_scatter_scale:  f32,
	fog_height_fog_blend:   f32,
	fog_filter_strength:    f32,
	// Local fog volume entities (layout matches FogVolume.glsl).
	fog_volume_buffer_addr: u64,
	fog_volume_count:       u32,
	_fog_volume_pad:        u32,

	// Resolved procedural-sky ambient radiance and flags (bit0 low tier,
	// bit1 procedural ambient active).
	sky_ambient:     [3]f32,
	sky_flags:       u32,
	// Per-map time of day and macro wind vector (metres/second, world XZ).
	sky_time_of_day: f32,
	sky_wind_x:      f32,
	sky_wind_z:      f32,
	sky_wind_speed:  f32,
	// Three configurable cloud layers. A = coverage, density, altitude, speed;
	// B = scale, kind, seed, unused.
	sky_cloud_layer_a: [3][4]f32,
	sky_cloud_layer_b: [3][4]f32,

	// Device address of the per-frame sky irradiance SH probe (9 vec4). Zero when
	// the atmosphere LUTs are unavailable. terrain_time is the deterministic 60 Hz
	// clock the terrain material graphs consume.
	sky_irradiance_buffer_addr: u64,
	terrain_time:               f32,
	_sky_frame_pad0:            f32,
	// Day-seed weather moon controls (mirrored into Atmosphere.glsl).
	sky_moon_intensity:         f32,
	sky_moon_phase:             f32,
	// Day-seed visibility [0,1]; dims stars and long-range scattering on murky days.
	sky_visibility:              f32,
	_sky_frame_pad2:            f32,

	// Cloud-plane transmittance map (512x512 f32 storage buffer) and its
	// world-space window. cloud_shadow_valid is 0 until the first bake lands.
	cloud_shadow_buffer_addr:   u64,
	cloud_shadow_origin_x:      f32,
	cloud_shadow_origin_z:      f32,
	cloud_shadow_extent:        f32,
	cloud_shadow_size:          u32,
	cloud_shadow_valid:         u32,
	_cloud_shadow_pad:          u32,

	// 64x64 world wind field (vec4 per cell: wind x/z, gust, unused), rebuilt
	// with the 12-hour macro wind and when the camera leaves the window.
	wind_field_buffer_addr:     u64,
	wind_field_origin_x:        f32,
	wind_field_origin_z:        f32,
	wind_field_cell_size:       f32,
	wind_field_size:            u32,
	wind_field_valid:           u32,
	_wind_field_pad:            u32,

	// Extension scene passes with an alternate camera cannot use the main
	// camera's Forward+ clusters; 1 makes the shading loops scan the full
	// point/spot pools instead.
	forward_plus_full_pool:    u32,
	_forward_plus_full_pool_pad: u32,

	// Per-frame weather state (Phase 2/3/4/5). Mirrored in FrameGlobalContext.glsl
	// and Common/Weather.glsl; drives the atmosphere, thermal pass, precipitation,
	// surface cover and ground drift. aerosol_* is the spectral extinction tint
	// (1 = neutral).
	weather_time:                 f32,
	weather_ambient_temp_c:       f32,
	weather_wind_temp_c:          f32,
	weather_wind_chill_c:         f32,
	weather_overcast:             f32,
	weather_precip_intensity:     f32,
	weather_storm:                f32,
	weather_precip_type:          u32,
	weather_flags:                u32,
	weather_dust_intensity:       f32,
	weather_aerosol_r:            f32,
	weather_aerosol_g:            f32,
	weather_aerosol_b:            f32,
	weather_puddles:              f32,
	weather_wetness:              f32,
	weather_snow_cover:           f32,
	weather_drift_intensity:      f32,
	weather_drift_base:           f32,
	weather_drift_height:         f32,
	weather_drift_falloff:        f32,
	weather_squall:               f32,
	weather_dust_cover:           f32,

	// Near cloud-shadow bake (2 km window, 256^2) for gap detail, plus the
	// per-frame lightning flash intensity and seed. Mirrored in
	// FrameGlobalContext.glsl.
	cloud_shadow_near_buffer_addr: u64,
	cloud_shadow_near_origin_x:    f32,
	cloud_shadow_near_origin_z:    f32,
	cloud_shadow_near_extent:      f32,
	cloud_shadow_near_size:        u32,
	cloud_shadow_near_valid:       u32,
	_cloud_shadow_near_pad:        u32,
	weather_lightning:             f32,
	weather_lightning_seed:        u32,

	// Terrain heightfield (cells+1)^2 samples, row-major world Y. Flat maps upload
	// the whole world; tiled maps upload a camera-centred window (marked by
	// terrain_height_window = 1). Lets fog/drift cells sample local ground height
	// instead of the single per-frame camera ground.
	terrain_height_buffer_addr:    u64,
	terrain_height_origin_x:       f32,
	terrain_height_origin_z:       f32,
	terrain_height_cell_size:      f32,
	terrain_height_cells:          u32,
	terrain_height_valid:          u32,
	terrain_height_window:         u32,

	// Authored weather-shelter AABBs (fog volumes flagged block_weather). Entry 0
	// holds the combined bounds; entries 1..count hold individual boxes. Kept as
	// an optional override over the automatic roof map.
	weather_shelter_buffer_addr:   u64,
	weather_shelter_count:         u32,
	_weather_shelter_pad:          u32,

	// Sheared roof heightfield (cells^2 floats, row-major max world Y). Roofs
	// are rasterised with q = worldXZ + slope * (y - refY); a point is sheltered
	// when the map height at its q is above its own Y.
	weather_roof_buffer_addr:      u64,
	weather_roof_origin_x:         f32,
	weather_roof_origin_z:         f32,
	weather_roof_cell_size:        f32,
	weather_roof_cells:            u32,
	weather_roof_valid:            u32,
	weather_roof_slope_x:          f32,
	weather_roof_slope_z:          f32,
	weather_roof_ref_y:            f32,

	// Per-frame shadow controls and routing shared by traditional and post
	// passes; avoids repeating them in every push-constant block.
	compact_descriptor_buffer_addr: u64,
	shadow_cascade_buffer_addr:      u64,
	shadow_pcf_taps:                u32,
	shadow_enabled:                 u32,

	// Display-referred colour grading applied by the composite this frame.
	post_color_saturation:          f32,
	post_color_contrast:            f32,
	post_color_brightness:          f32,
	post_color_gamma:               f32,
	post_vignette_intensity:        f32,
	post_vignette_radius:           f32,
	post_color_tint_r:              f32,
	post_color_tint_g:              f32,
	post_color_tint_b:              f32,

	// Moon direction (world space, pointing toward the moon) for the active day
	// clock and lunar phase; mirrors bf_atmo_moon_dir in Atmosphere.glsl.
	sky_moon_dir_x:                 f32,
	sky_moon_dir_y:                 f32,
	sky_moon_dir_z:                 f32,
	_sky_moon_dir_pad:              f32,

	// Resolved camera dense indices cached on the host so shaders skip the
	// entity -> sparse-map lookup. INVALID_INDEX when the camera is unavailable.
	active_camera_dense:            u32,
	cull_camera_dense:              u32,
	camera_dense_pad0:              u32,
	camera_dense_pad1:              u32,

	// 1 when any dynamic shadow caster class has draw-group rows. Receivers
	// skip the dynamic shadow map fetch when this is 0.
	has_dynamic_shadow_casters:     u32,
}

#assert(size_of(Gpu_Frame_Global_Context) == 2192)
#assert(offset_of(Gpu_Frame_Global_Context, active_camera_dense) == 2172)
#assert(offset_of(Gpu_Frame_Global_Context, cull_camera_dense) == 2176)
#assert(offset_of(Gpu_Frame_Global_Context, forward_plus_full_pool) == 1872)
#assert(offset_of(Gpu_Frame_Global_Context, weather_time) == 1880)
#assert(offset_of(Gpu_Frame_Global_Context, weather_ambient_temp_c) == 1884)
#assert(offset_of(Gpu_Frame_Global_Context, weather_wind_temp_c) == 1888)
#assert(offset_of(Gpu_Frame_Global_Context, weather_wind_chill_c) == 1892)
#assert(offset_of(Gpu_Frame_Global_Context, weather_overcast) == 1896)
#assert(offset_of(Gpu_Frame_Global_Context, weather_precip_intensity) == 1900)
#assert(offset_of(Gpu_Frame_Global_Context, weather_storm) == 1904)
#assert(offset_of(Gpu_Frame_Global_Context, weather_precip_type) == 1908)
#assert(offset_of(Gpu_Frame_Global_Context, weather_flags) == 1912)
#assert(offset_of(Gpu_Frame_Global_Context, weather_dust_intensity) == 1916)
#assert(offset_of(Gpu_Frame_Global_Context, weather_aerosol_r) == 1920)
#assert(offset_of(Gpu_Frame_Global_Context, weather_aerosol_g) == 1924)
#assert(offset_of(Gpu_Frame_Global_Context, weather_aerosol_b) == 1928)
#assert(offset_of(Gpu_Frame_Global_Context, weather_puddles) == 1932)
#assert(offset_of(Gpu_Frame_Global_Context, weather_wetness) == 1936)
#assert(offset_of(Gpu_Frame_Global_Context, weather_snow_cover) == 1940)
#assert(offset_of(Gpu_Frame_Global_Context, weather_drift_intensity) == 1944)
#assert(offset_of(Gpu_Frame_Global_Context, weather_drift_base) == 1948)
#assert(offset_of(Gpu_Frame_Global_Context, weather_drift_height) == 1952)
#assert(offset_of(Gpu_Frame_Global_Context, weather_drift_falloff) == 1956)
#assert(offset_of(Gpu_Frame_Global_Context, weather_squall) == 1960)
#assert(offset_of(Gpu_Frame_Global_Context, weather_dust_cover) == 1964)
#assert(offset_of(Gpu_Frame_Global_Context, cloud_shadow_near_buffer_addr) == 1968)
#assert(offset_of(Gpu_Frame_Global_Context, cloud_shadow_near_extent) == 1984)
#assert(offset_of(Gpu_Frame_Global_Context, cloud_shadow_near_size) == 1988)
#assert(offset_of(Gpu_Frame_Global_Context, cloud_shadow_near_valid) == 1992)
#assert(offset_of(Gpu_Frame_Global_Context, weather_lightning) == 2000)
#assert(offset_of(Gpu_Frame_Global_Context, weather_lightning_seed) == 2004)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_buffer_addr) == 2008)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_origin_x) == 2016)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_origin_z) == 2020)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_cell_size) == 2024)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_cells) == 2028)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_valid) == 2032)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_height_window) == 2036)
#assert(offset_of(Gpu_Frame_Global_Context, weather_shelter_buffer_addr) == 2040)
#assert(offset_of(Gpu_Frame_Global_Context, weather_shelter_count) == 2048)
#assert(offset_of(Gpu_Frame_Global_Context, _weather_shelter_pad) == 2052)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_buffer_addr) == 2056)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_origin_x) == 2064)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_origin_z) == 2068)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_cell_size) == 2072)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_cells) == 2076)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_valid) == 2080)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_slope_x) == 2084)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_slope_z) == 2088)
#assert(offset_of(Gpu_Frame_Global_Context, weather_roof_ref_y) == 2092)
#assert(offset_of(Gpu_Frame_Global_Context, compact_descriptor_buffer_addr) == 2096)
#assert(offset_of(Gpu_Frame_Global_Context, shadow_cascade_buffer_addr) == 2104)
#assert(offset_of(Gpu_Frame_Global_Context, shadow_pcf_taps) == 2112)
#assert(offset_of(Gpu_Frame_Global_Context, shadow_enabled) == 2116)
#assert(offset_of(Gpu_Frame_Global_Context, has_dynamic_shadow_casters) == 2188)
#assert(offset_of(Gpu_Frame_Global_Context, post_color_saturation) == 2120)
#assert(offset_of(Gpu_Frame_Global_Context, post_color_tint_b) == 2152)
#assert(offset_of(Gpu_Frame_Global_Context, wind_field_buffer_addr) == 1840)
#assert(offset_of(Gpu_Frame_Global_Context, wind_field_origin_x) == 1848)
#assert(offset_of(Gpu_Frame_Global_Context, wind_field_size) == 1860)
#assert(offset_of(Gpu_Frame_Global_Context, cloud_shadow_buffer_addr) == 1808)
#assert(offset_of(Gpu_Frame_Global_Context, fog_density_scale) == 1616)
#assert(offset_of(Gpu_Frame_Global_Context, fog_volume_buffer_addr) == 1632)
#assert(offset_of(Gpu_Frame_Global_Context, fog_volume_count) == 1640)
#assert(offset_of(Gpu_Frame_Global_Context, sky_ambient) == 1648)
#assert(offset_of(Gpu_Frame_Global_Context, sky_time_of_day) == 1664)
#assert(offset_of(Gpu_Frame_Global_Context, sky_cloud_layer_a) == 1680)
#assert(offset_of(Gpu_Frame_Global_Context, sky_cloud_layer_b) == 1728)
#assert(offset_of(Gpu_Frame_Global_Context, sky_irradiance_buffer_addr) == 1776)
#assert(offset_of(Gpu_Frame_Global_Context, terrain_time) == 1784)
#assert(offset_of(Gpu_Frame_Global_Context, sky_moon_intensity) == 1792)
#assert(offset_of(Gpu_Frame_Global_Context, sky_moon_phase) == 1796)
#assert(offset_of(Gpu_Frame_Global_Context, sky_visibility) == 1800)
// Offsets of the virtual-texture addresses the material shader reads through
// FrameGlobalContext; must match FrameGlobalContext.glsl (std430).
#assert(offset_of(Gpu_Frame_Global_Context, culling_stats_buffer_addr) == 1352)
#assert(offset_of(Gpu_Frame_Global_Context, vt_feedback_buffer_addr) == 1360)
#assert(offset_of(Gpu_Frame_Global_Context, vt_page_table_buffer_addr) == 1368)
#assert(offset_of(Gpu_Frame_Global_Context, vt_residency_buffer_addr) == 1376)
#assert(offset_of(Gpu_Frame_Global_Context, light_sparse_map_buffer_addr) == 1384)
#assert(offset_of(Gpu_Frame_Global_Context, cluster_near) == 1520)
#assert(offset_of(Gpu_Frame_Global_Context, cluster_far) == 1524)
#assert(offset_of(Gpu_Frame_Global_Context, global_instance_meta_buffer_addr) == 1528)
#assert(offset_of(Gpu_Frame_Global_Context, instance_meta_valid) == 1536)
// Task payload. Mirrors Payload/TaskPayload.glsl; carried through task/mesh
// shader stages when MeshShaders == true.
Gpu_Task_Payload :: struct {
	draw_id:           u32,
	entity_id:         u32,
	transform_dense_idx: u32,
	active_camera_dense_idx: u32,
	model_dense_index:  u32,
	meshlet_indices:    [32]u32,
}

// Push constants. Mirrors PushConstants/*.glsl; uploaded via
// vkCmdPushConstants at pass-record time.
PC_Frame_Context_Only :: struct {
	frame_global_context_buffer_addr: u64,
}

// Push constant for the two-level Forward+ light cull (Stage 9c). Mirrors
// PushConstants/LightCullingPC.glsl: the frame-context address, the three
// module-owned tile-list addresses, the per-tile cap and the pass mode.
PC_Light_Culling :: struct {
	frame_global_context_buffer_addr: u64,
	tile_point_indices_addr:          u64,
	tile_spot_indices_addr:           u64,
	tile_counts_addr:                 u64,
	// Per-tile max opaque view depth written by HizLinearizeDepth.comp while it
	// has current-frame depth. Zero disables depth-bounded cluster culling.
	tile_depth_addr:                  u64,
	// Compact active-cluster queue + its state/dispatch-command buffer. Zero
	// dispatches the cluster pass over the full grid instead.
	cluster_queue_addr:               u64,
	cluster_state_addr:               u64,
	tile_light_cap:                   u32,
	mode:                             u32,
	// 1 forces the full-pool fallback in the cluster pass (tile pass skipped).
	fallback:                          u32,
	depth_bounds:                      u32,
}

#assert(size_of(PC_Light_Culling) == 72)

// Mirrors Light.glsl::ForwardPlusClusterQueueState. The first 12 bytes are a
// VkDispatchIndirectCommand read by vkCmdDispatchIndirect.
Light_Culling_Queue_State :: struct {
	group_count_x: u32,
	group_count_y: u32,
	group_count_z: u32,
	build_count:   u32,
	active_count:  u32,
}

#assert(size_of(Light_Culling_Queue_State) == 20)

// Bitmask of active depth slices per tile; the compact queue supports up to 32.
LIGHT_CULLING_COMPACT_MAX_SLICES :: u32(32)

// Push constant for every geometry culling compute shader (static-chunk,
// static-model, morton-model, dynamic-model, mesh, morton-chunk). Layout
// (std430): 0 u64 frame address, 8 u32 lod_count, 12 f32 lod_bias,
// 16 u32 dynamic_split. Matches ModelMeshCullingPC.glsl.
PC_ModelMeshCulling :: struct {
	frame_global_context_buffer_addr: u64,
	lod_count:                        u32,
	lod_bias:                         f32,
	dynamic_split:                    u32,
	// Active command table for the reset pass. Rows are Gpu_Draw_Group; the
	// reset shader reads command_index (u32 offset 0) and pipeline (offset 5).
	active_command_buffer_addr:       u64,
	active_command_count:             u32,
	// Occlusion mode for the whole culling chain: 0 = fresh-pyramid aggressive
	// AABB test (this frame's depth prepass), 1 = disabled (the depth-prepass
	// cull builds the full frustum-visible list), 2 = conservative stale-pyramid
	// AABB test (MAX_FRAMES_IN_FLIGHT-old pyramid).
	occlusion_mode:                   u32,
	// Workgroups per static chunk in the chunk-model cull. Host computes it from
	// the largest chunk so wide chunks fan out over all SMs.
	static_model_splits:              u32,
}

#assert(size_of(PC_ModelMeshCulling) == 48)

PC_Hiz_Linearize_Depth :: struct {
	frame_global_context_buffer_addr: u64,
	out_image_size:                   mth.Vec2,
	tile_depth_addr:                  u64,
}

#assert(size_of(PC_Hiz_Linearize_Depth) == 24)

// Matches ChunkBuilderPC.glsl: 0 u64 frame address, 8 u32 sort_count
// (power-of-two Morton pad count), 12 u32 cluster_count, 16 u32 dynamic_only.
PC_Chunk_Builder :: struct {
	frame_global_context_buffer_addr: u64,
	sort_count:                       u32,
	cluster_count:                    u32,
	dynamic_only:                     u32,
}

// Matches MortonSortPC.glsl.
PC_Morton_Sort :: struct {
	frame_global_context_buffer_addr: u64,
	stage_k:                          u32,
	stage_j:                          u32,
	count:                            u32,
}

PC_Hiz_Down_Sample :: struct {
	in_image_size:  mth.Vec2,
	out_image_size: mth.Vec2,
}

PC_Traditional_Meshlet_Pass :: struct {
	frame_global_context_buffer_addr: u64,
	base_descriptor_offset:           u32,
	material_render_type:             u32,
	disable_cone_culling:             u32,
	// 0 = swapchain shading, 1 = shadow-map depth only.
	render_mode:                      u32,
	shadow_cascade_index:             u32,
	// Entity id to shade for this draw instead of the one in the instance
	// buffer. The sorted transparent pass issues per-instance draws, so it
	// bypasses the culled instance ranges. INVALID_INDEX = read the buffer.
	override_entity:                  u32,
	// Geometry debug view selector (Core.Debug_View ordinal), 0 = Off. Only
	// non-zero in DEBUG builds; RELEASE always pushes 0.
	debug_view:                       u32,
	// Traditional shading toggles (TR_SHADING_*).
	shading_flags:                    u32,
	// Shadow alpha-test LOD bias; <= 0 samples the base mip.
	shadow_alpha_lod:                 f32,
	// Per-plant wind input buffer device address (FoliageWindPrecompute.comp).
	foliage_wind_plant_buffer_addr:   u64,
}

// Mirrors FoliageWindPlant.glsl::FoliageWindPlant. One record per render slot;
// written by the per-plant wind compute pass and read by the main and shadow
// vertex paths. Matrices/indices stay per-vertex.
Gpu_Foliage_Wind_Plant :: struct {
	// xyz = plant origin (root), w = 1 when this slot holds a wind plant.
	origin:    mth.Vec4,
	// x = softBend, y = flow, z = coherence, w = tPlant (time * plantRate).
	bend:      mth.Vec4,
	// xy = windDir, z = trunkPhase, w = gustTotal.
	wind:      mth.Vec4,
	// Base salt for the per-limb spatial hash.
	limb_salt: u32,
	// View-distance wind LOD weight for the whole plant (1 near, 0 far), so every
	// vertex of the plant shares it and the shadow and main passes agree.
	wind_detail: f32,
	pad0:        u32,
	pad1:        u32,
}

#assert(size_of(Gpu_Foliage_Wind_Plant) == 64)

// SHADOW_CASCADE_MAX is the maximum number of camera-fitted cascades and the
// size of the per-cascade vec4 tables in the shader-side shadow table.
SHADOW_CASCADE_MAX :: 4
// The far cascade is one extra static-only layer appended after the camera
// cascades. Its projection is world-fixed and cached, so it is not fitted to
// the camera every frame.
SHADOW_FAR_LAYER :: SHADOW_CASCADE_MAX
SHADOW_LAYER_COUNT :: SHADOW_CASCADE_MAX + 1

// Per-frame storage buffer shared by the shadow and shading passes; uploaded
// once per frame after the cascades are fitted.
Gpu_Shadow_Cascade_Data :: struct {
	view_proj:      [SHADOW_LAYER_COUNT]mth.Mat4,
	// Far view-depth of each cascade (positive view-space units).
	split_distance: mth.Vec4,
	// World units per shadow-map texel, per cascade.
	texel_world:    mth.Vec4,
	// Full world-space width of the fitted cascade, per cascade.
	extent:        mth.Vec4,
	// Orthographic light-view near/far distances, per cascade.
	depth_near:     mth.Vec4,
	depth_far:      mth.Vec4,
	// x = active camera cascade count, y = tan(angular_radius) * softness,
	// z = cascade blend band (fraction), w = maximum PCSS radius in UV.
	params:         mth.Vec4,
	    // x = 1 / shadow map size (texels in UV), y = shadow map size,
	    // z = 1 when the low-tier PCSS kernel is active, w = 1 when the far
	    // layer is enabled.
	    params2:        mth.Vec4,
	// Far cascade values: x = texel world, y = extent, z = depth near,
	// w = depth far.
	far_params:     mth.Vec4,
}

// Traditional shading flag bits (must match Traditional.frag).
TR_SHADING_SPECULAR_AA :: u32(1 << 0)
// Diagnostic A/B: replace bindless material-texture fetches with the caller's
// neutral value, leaving BRDF/scalar factors identical so the GPU pass-time
// delta isolates bindless indirection.
TR_SHADING_BINDLESS_BYPASS :: u32(1 << 1)
// MSAA alpha-to-coverage: alpha-tested materials emit real alpha instead of
// hard-discarding, so the sample mask comes from the coverage.
TR_SHADING_ALPHA_TO_COVERAGE :: u32(1 << 2)
// Screen-space sun contact-shadow map is bound and should modulate the key
// sun term (must match SunContact.glsl).
TR_SHADING_SUN_CONTACT_SHADOWS :: u32(1 << 3)

#assert(size_of(PC_Traditional_Meshlet_Pass) == 56)
// Shadow cascade address/taps/enabled and compact descriptor routing live in
// Gpu_Frame_Global_Context to keep this block inside the 3-set layout budget.

// Push-constant block for DrawCompaction.comp; the pass reads the sparse
// candidate command buffer via the host-built draw group table and writes the
// dense compact buffers.
PC_Draw_Compaction :: struct {
	indirect_command_buffer_addr:   u64,
	compact_command_buffer_addr:    u64,
	compact_descriptor_buffer_addr: u64,
	compact_count_buffer_addr:      u64,
	draw_group_buffer_addr:         u64,
	group_count:                    u32,
	// Draw commands the compaction pass may write into each material-class
	// region. The shader writes class `c` at `c * compact_class_capacity`.
	compact_class_capacity:         u32,
}

#assert(size_of(PC_Draw_Compaction) == 48)

// Push-constant block for ShadowCompaction.comp; builds one compact list per
// shadow layer, culls static casters against each cascade and substitutes a
// coarser baked LOD where the cascade texel budget allows.
PC_Shadow_Compaction :: struct {
	camera_indirect_command_addr: u64,
	shadow_command_addr:          u64,
	compact_descriptor_addr:      u64,
	shadow_count_addr:            u64,
	draw_group_addr:              u64,
	frame_global_context_addr:    u64,
	group_count:                  u32,
	layer_count:                  u32,
	shadow_class_capacity:        u32,
	shadow_descriptor_base:       u32,
	// Error budget for far cascades/far layer; env BF_GPU_SHADOW_LOD_FAR_ERROR
	// overrides for same-build A/B runs.
	far_error:                    f32,
	// 1 enables per-cascade culling for foliage/frond/animated classes.
	dynamic_cull:                 u32,
}

#assert(size_of(PC_Shadow_Compaction) == 72)

// Push-constant block for SortCompactDraws.comp; reorders each opaque
// material-class region of the compact draw list front-to-back by the nearest
// visible instance's view depth. The count buffer is unchanged.
PC_Sort_Compact :: struct {
	frame_global_context_buffer_addr: u64,
	compact_command_buffer_addr:      u64,
	compact_descriptor_buffer_addr:   u64,
	compact_count_buffer_addr:        u64,
	compact_class_capacity:           u32,
	_padding:                         u32,
}

#assert(size_of(PC_Sort_Compact) == 40)

// Gpu_Exposure_State mirrors Shaders/Includes/Common/PostChain.glsl. The
// histogram auto-exposure compute pass writes it; the composite reads it when
// the exposure mode is Auto.
Gpu_Exposure_State :: struct {
	exposure:         f32, // adapted exposure multiplier for the composite
	average_luminance: f32, // percentile average of the last histogram
	adapted:          f32, // 0..1 lerp factor applied this frame (diagnostics)
	_pad:             f32,
}

#assert(size_of(Gpu_Exposure_State) == 16)

// Mirrors the per-frame extension autogate/feedback buffer declared by the
// optics extension. The core renderer only owns the host-struct definition
// for compatibility tests; optics uses its own buffer layout.

// Frame-level settings consumed at startup. `mesh_shaders` is not a project
// setting; it is derived from whether BF_GPU_Mesh registered a meshlet pipeline.
GPU_Runtime_Settings :: struct {
	mesh_shaders:        bool, // auto-detected from BF_GPU_Mesh extension presence
	// Hardware-aware quality tier requested by project/menu settings. Auto
	// resolves to Low on integrated/low devices and preserves authored values on
	// discrete GPUs; quality_preset_resolved records the effective tier.
	quality_preset:          Core.Quality_Preset,
	quality_preset_resolved: Core.Quality_Preset,
	hiz_occlusion:       bool,
	frustum_culling:     bool,
	cone_culling:        bool,
	async_compute_cull:  bool,
	gpu_sort_extension:  GPU_Sort_Extension,
	// GPU Morton clustering: rebuilds the dynamic chunk set from transform
	// positions and a GPU bitonic sort. BF_GPU_MORTON=0 disables it;
	// BF_GPU_MORTON=1 forces it. Default is auto: both the Morton and direct
	// model paths are measured and Morton is kept only when it wins.
	morton_clustering:   bool,
	// Auto-select Morton from measured GPU culling time (BF_GPU_MORTON empty or
	// "auto"). Forced on/off sets this false.
	morton_auto:         bool,
	lod_count:           u32,
	// Multiplies the projected screen footprint by 2^lod_bias before threshold
	// comparison; positive biases toward higher detail.
	lod_bias:            f32,
	// Internal render resolution fraction of the swapchain; always clamped to
	// [RENDER_SCALE_MIN, RENDER_SCALE_MAX]. Values above 1 supersample and are
	// box-filtered in the composite resolve.
	render_scale:        f32,
	// Directional shadow PCF taps per pixel; snapped to 0, 1, 4 or 9 by
	// renderer_apply_settings.
	shadow_pcf_taps:     u32,
	shadow_max_distance: f32,
	shadow_light_angular_deg: f32, // apparent sun angular diameter (PCSS penumbra)
	shadow_softness:     f32,      // artistic multiplier on the sun angular size
	shadow_blend_band:   f32,      // cascade depth-range fraction used to dither
	// Reuse the directional shadow map while the light fit, change sets and
	// culling camera are unchanged.
	static_shadow_cache: bool,
	// Fill depth in a prepass so shading tests LESS_OR_EQUAL without writing
	// depth (one shaded fragment per pixel).
	depth_prepass:       bool,
	// Screen-space sun contact shadows: marches the prepass depth toward the sun
	// for fine contact detail CSM/PCSS miss. Enabling it also forces the depth
	// prepass on single-sample targets; when off, no pass or fetch is recorded.
	sun_contact_shadows: bool,
	// Widen roughness by screen-space normal variance to clamp specular aliasing.
	specular_antialiasing: bool,
	// A vsync change recreates the swapchain; the cap is enforced by present.
	vsync:               Vsync_Mode,
	frame_rate_limit:     u32,
	// Per-step cooked asset read budget; 0 keeps the loader default.
	asset_upload_budget_bytes: u64,
	asset_upload_budget_ms:    f64,
	// GPU particle emitters. Budget is the total live-instance cap across both
	// blend buckets; quality scales each emitter's authored cap.
	particles_enabled: bool,
	particle_budget:   u32,
	particle_quality:  u32,
	// Scales the visible sky, environment IBL and environment-derived key light.
	// 1 is the baked environment; 0 blacks the environment out.
	ambient_light: f32,
	// Terrain draw distance / LOD override (see Core.Graphics_Settings).
	// terrain_quality is a Core.Terrain_Quality value; .Off hides terrain.
	terrain_quality:       u8,
	// Authored terrain view distance in world chunks and metres-per-chunk. The
	// effective `terrain_view_distance` is derived from these and the resolved
	// quality preset fraction.
	terrain_view_distance_chunks: f32,
	terrain_view_chunk_edge:      f32,
	terrain_view_distance: f32,
	// Quadtree subdivide ratio (Core.Graphics_Settings.terrain_lod_subdivide).
	terrain_lod_subdivide: f32,
	// LOD level bias derived from the terrain quality preset (High 0, Medium -1,
	// Low -2). The effective subdivide ratio is scaled by 2^terrain_lod_bias.
	terrain_lod_bias:      f32,
	// Max render-chunk world size in cells (0 = auto). Bounds coarse far leaves so
	// they straddle the frustum less. See Core.Graphics_Settings.terrain_chunk_cells.
	terrain_chunk_cells:   u32,
	post: Post_Settings,
}

// PARTICLE_INSTANCE_CAPACITY is the combined additive+alpha instance pool size
// per frame slot. The host budget is clamped to half of it because each bucket
// owns a contiguous `budget` region.
PARTICLE_INSTANCE_CAPACITY :: 32768
PARTICLE_BUDGET_MAX :: PARTICLE_INSTANCE_CAPACITY / 2
PARTICLE_QUALITY_MAX :: 2

particle_budget_sanitize :: proc(budget: u32) -> u32 {
	if budget == 0 do return 4096
	return min(budget, PARTICLE_BUDGET_MAX)
}

particle_quality_sanitize :: proc(quality: u32) -> u32 {
	return min(quality, PARTICLE_QUALITY_MAX)
}

GPU_Sort_Extension :: enum u8 {
	None,
	VK_KHR_Shader_Subgroup_Sort,
	AMD_Shader_Subgroup_Sort,
}

// Swapchain present mode; mirrors Core.Vsync_Mode so the SDK settings can be
// translated without a Core import. Off=IMMEDIATE, Mailbox=MAILBOX, Fifo=FIFO.
Vsync_Mode :: enum u8 {
	Off,
	Mailbox,
	Fifo,
}

// LOD buckets the culling path reserves; a model's real LOD count comes from
// the cooked .bmodel.
DEFAULT_GPU_LOD_COUNT :: u32(4)

// Lowest accepted internal render resolution; the composite upscales the HDR
// target so the swapchain stays native size. Values above 1 supersample and
// resolve down to the swapchain through the composite box filter.
RENDER_SCALE_MIN :: f32(0.25)
RENDER_SCALE_MAX :: f32(2.0)

// Snaps an author-supplied tap count to a supported kernel (0/1/4/9).
shadow_pcf_taps_sanitize :: proc(taps: u32) -> u32 {
	switch taps {
	case 0:
		return 0
	case 1:
		return 1
	case 4:
		return 4
	case:
		return 9
	}
}

// Maps the menu quality preset to the CSM cascade count.
shadow_cascade_count_for_taps :: proc(taps: u32) -> u32 {
	switch taps {
	case 0: return 0
	case 1: return 2
	case 4: return 3
	case:  return 4
	}
}

// Per-pixel shadow tap count for the same preset; keep in sync with the kernel
// selection in bf_sample_directional_shadow (ShadowCascade.glsl). Taps 1 is the
// single-tap tier. Low-tier devices swap that kernel for 4 visible / 2 blocker
// taps.
LOW_TIER_PCSS_TAPS         :: u32(4)
LOW_TIER_PCSS_BLOCKER_TAPS :: u32(2)

shadow_pcss_taps_for_quality :: proc(taps: u32, low_tier := false) -> u32 {
	switch taps {
	case 0: return 0
	case 1: return low_tier ? LOW_TIER_PCSS_TAPS : 1
	case 4: return 24
	case:  return 32
	}
}

shadow_max_distance_sanitize :: proc(distance: f32) -> f32 {
	if distance <= 0 do return 200.0
	return clamp(distance, 1.0, 10000.0)
}

shadow_light_angular_deg_sanitize :: proc(degrees: f32) -> f32 {
	return clamp(degrees, 0.0, 10.0)
}

shadow_softness_sanitize :: proc(softness: f32) -> f32 {
	if softness <= 0 do return 4.0
	return clamp(softness, 0.1, 32.0)
}

shadow_blend_band_sanitize :: proc(band: f32) -> f32 {
	return clamp(band, 0.0, 0.5)
}

// Clamps an author-supplied render scale; non-positive falls back to native.
render_scale_sanitize :: proc(scale: f32) -> f32 {
	if !(scale > 0) do return 1.0
	return clamp(scale, RENDER_SCALE_MIN, RENDER_SCALE_MAX)
}

// Low-tier budget caps. Explicit presets keep their requested tier label, but
// on integrated/low devices these knobs cannot exceed the Low preset values
// unless BF_GPU_LOW_TIER=0 disables the classification.
LOW_TIER_RENDER_SCALE_MAX :: f32(0.75)
LOW_TIER_SHADOW_TAPS_MAX  :: u32(1)
LOW_TIER_TERRAIN_LOD_BIAS :: f32(-2)

// Internal pixel budget for low-tier rendering; 1440p/4K swapchains shrink the
// effective scale further instead of rendering millions of iGPU fill pixels.
LOW_TIER_RENDER_PIXEL_BUDGET :: u64(1600 * 900)

low_tier_effective_render_scale :: proc(
	scale: f32,
	width, height: u32,
	low_tier: bool,
) -> f32 {
	s := render_scale_sanitize(scale)
	if !low_tier || width == 0 || height == 0 do return s
	pixels := u64(width) * u64(height)
	if pixels == 0 do return s
	budget_scale := f32(math.sqrt(f64(LOW_TIER_RENDER_PIXEL_BUDGET) / f64(pixels)))
	// Low-tier devices never supersample; their budget caps at native.
	return min(s, min(render_scale_sanitize(budget_scale), 1.0))
}

// Pass + material descriptors extensions hand to BF_GPU's
// Renderer_Extension_Point. This is the public ABI; unknown contributions are
// ignored at attach time.
Write_Target :: enum u8 {
	None,
	Visibility_Buffer,
	GBuffer_Albedo_Metal_Rough_AO,
	GBuffer_Normal,
	GBuffer_Emissive,
	GBuffer_Motion,
	HDR_Color,
	Depth,
	Shadow_Atlas,
	Custom, // extensions may add custom targets with their own descriptors
}

Graphics_Pass_Descriptor :: struct {
	name:              cstring,
	vertex_shader:     cstring, // path to .vert / .task / nil
	fragment_shader:   cstring, // path to .frag / nil
	mesh_shader:       cstring, // path to .mesh / nil (for meshlet paths)
	indirect_buffer:   Gpu_Buffer_Kind,
	slot_count:        u32,
	write_target:      Write_Target,
	reads_depth:       bool,
}

Compute_Pass_Descriptor :: struct {
	name:           cstring,
	shader:         cstring, // path to .comp
	dispatch_buffer: Gpu_Buffer_Kind,
	reads:          bit_set[Compute_Read_Target],
	writes:         bit_set[Compute_Write_Target],
}
Compute_Read_Target :: enum u8 {
	Depth,
	HiZ,
	Visibility_Buffer,
	Indirect_Commands,
	Visible_Lists,
}
Compute_Write_Target :: enum u8 {
	HiZ,
	Indirect_Commands,
	Visible_Lists,
	Morton_Keys,
	Scene_AABB,
}

Meshlet_Pipeline_Descriptor :: struct {
	name:                cstring,
	task_shader:         cstring, // .task path
	mesh_shader:         cstring, // .mesh path
	max_meshlets_per_wg: u32,
	supports_cull:       bool,
}

Material_Descriptor :: struct {
	name:               cstring,
	vertex_shader:      cstring,
	fragment_shader:    cstring,
	domain:             u32, // 0 geometry, 1 post-process, ...
	reads_visibility:   bool,
}

Material_Instance_Descriptor :: struct {
	name:          cstring,
	parent:        cstring,
	overrides_ptr: rawptr, // backend-defined override blob
}
