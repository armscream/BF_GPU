package BF_GPU

import "../../Core"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"
import "base:runtime"

// GPU culling runs GPU_Model -> GPU_Mesh -> meshlet after the CPU chunk filter
// (Chunk -> Frustum -> Zero-Pixel -> Hi-Z -> Cone). LOD is selected per mesh
// bound from screen-space coverage.

Asset_ID :: Core.Asset_ID
Asset_Ref :: Core.Asset_Ref
Entity :: ECS.Entity
Chunk_ID :: ECS.Chunk_ID
Light_Type :: ECS.Light_Type
Camera_Projection :: ECS.Camera_Projection

GPU_Model_ID :: distinct u32
GPU_Mesh_ID :: distinct u32
GPU_Material_ID :: distinct u32
GPU_Texture_ID :: distinct u32

GPU_MODEL_INVALID :: GPU_Model_ID(0)
GPU_MESH_INVALID :: GPU_Mesh_ID(0)
GPU_MATERIAL_INVALID :: GPU_Material_ID(0)
GPU_TEXTURE_INVALID :: GPU_Texture_ID(0)

GPU_Model :: struct {
	meshes_offset: u32,
	meshes_count:  u32,
	bounds:        mth.AABB,
	flags:         u32,
	// Host-only arena payload handles the model owns (positions, attributes,
	// indices, metadata, meshlet descriptors / colliders / vertex indices /
	// triangle indices / draw descriptors). The GPU reads only the device
	// addresses in Gpu_Model_Addresses. Eviction destroys these; they are never
	// uploaded or serialized, so GPU_Model's GPU-visible layout is unchanged.
	payload_buffers: [12]Gpu_Buffer_Handle,
	payload_count:   u8,
	// Host-only device address of the decoded float3 position copy used as BLAS
	// vertex input when hardware ray tracing is available; 0 otherwise.
	rt_positions_addr: u64,
	// Host-only named node hierarchy for static socket resolution. Names are
	// owned by the store allocator; eviction/destroy frees them.
	socket_nodes:    []Socket_Node,
}
GPU_Mesh :: struct {
	vertex_buffer:  u32,
	index_buffer:   u32,
	vertex_offset:  u32,
	index_offset:   u32,
	index_count:    u32,
	// Per-LOD index ranges inside the model's index payload; RTAO builds one BLAS
	// per baked LOD and follows the renderer's active LOD selection.
	lod_index_offset: [ASSET_LOD_SLOTS]u32,
	lod_index_count:  [ASSET_LOD_SLOTS]u32,
	meshlet_offset: u32,
	meshlet_count:  u32,
	bounds:         mth.AABB,
	material:       GPU_Material_ID,
}
GPU_Material :: struct {
	shader_id:           u32,
	base_colour:         mth.Vec4,
	emissive_colour:     mth.Vec3,
	emissive_intensity:  f32,
	metalness:           f32,
	roughness:           f32,
	ao_strength:         f32,
	subsurface_colour:   mth.Vec3,
	texture_base_colour: GPU_Texture_ID,
	texture_normal:      GPU_Texture_ID,
	texture_orm:         GPU_Texture_ID,
	texture_metallic:    GPU_Texture_ID,
	texture_roughness:   GPU_Texture_ID,
	texture_occlusion:   GPU_Texture_ID,
	texture_emissive:    GPU_Texture_ID,
	texture_custom_0: GPU_Texture_ID,
	// Source asset refs kept so a material registered before its textures were
	// resident can bind them later (resolve_texture_ref retries in
	// gpu_scene_refresh_material_textures).
	source_base_colour:  Asset_Ref,
	source_normal:       Asset_Ref,
	source_orm:          Asset_Ref,
	source_metallic:     Asset_Ref,
	source_roughness:    Asset_Ref,
	source_occlusion:    Asset_Ref,
	source_emissive:     Asset_Ref,
	source_custom_0: Asset_Ref,
	flags:               u32,
}
GPU_Texture :: struct {
	image_id:   u32,
	sampler_id: u32,
	bindless_index: u32,
	width:      u32,
	height:     u32,
	mip_count:  u32,
	flags:      u32,
}

// Texture flag bits (GPU_Texture.flags).
TEXTURE_FLAG_VIRTUAL_TEXTURE :: 1 << 0

// Asset identity (Asset_ID / Asset_Ref) is owned by Core/ECS; the GPU_*_ID
// values are renderer-owned and never travel back into the ECS. This store is
// the only translation point between the two.
//
// Slot 0 of every dense array is a reserved sentinel so GPU_*_ID(0) is invalid.
GPU_Resource_Store :: struct {
	allocator:         runtime.Allocator,
	models:            [dynamic]GPU_Model,
	meshes:            [dynamic]GPU_Mesh,
	materials:         [dynamic]GPU_Material,
	textures:          [dynamic]GPU_Texture,
	model_by_asset:    map[ECS.Asset_ID]GPU_Model_ID,
	mesh_by_asset:     map[ECS.Asset_ID]GPU_Mesh_ID,
	material_by_asset: map[ECS.Asset_ID]GPU_Material_ID,
	// A shared .bmat holds many materials; the slot/name lookups sit beside the
	// asset-level map (see Resources.odin).
	material_by_slot:  map[Material_Slot_Key]GPU_Material_ID,
	material_by_name:  map[u64]GPU_Material_ID,
	texture_by_asset:  map[ECS.Asset_ID]GPU_Texture_ID,
	initialized:       bool,
	// Bumped when an asset -> GPU id mapping changes so extraction can cheaply
	// detect that pending assets are worth re-resolving.
	revision:          u64,
	// Bumped only when model/mesh geometry changes. Consumers that depend on
	// scene spatial bounds (weather roof raster) skip rebuilds for material or
	// texture-only churn.
	geometry_revision: u64,
}

// Renderer-owned CPU projection of the ECS state it cares about. Every entry is
// produced by Extraction.odin and keyed by a dense slot that stays stable while
// the entity keeps contributing.
Render_Instance_ID :: distinct u32
RENDER_INSTANCE_INVALID :: Render_Instance_ID(0)

// Render_Instance_ID is (dense slot + 1) so that 0 stays reserved.
render_instance_id :: #force_inline proc(slot: u32) -> Render_Instance_ID {
	return Render_Instance_ID(slot + 1)
}
render_instance_index :: #force_inline proc(id: Render_Instance_ID) -> u32 {
	return u32(id) - 1
}

// Hot per-slot state read by every draw-key derivation and visibility scan.
// Cold bookkeeping (source asset refs, chunk id, override slot) lives in the
// parallel Render_Instance_Origin array so this stays cache-dense.
Render_Instance :: struct {
	entity:                  Entity,
	// Renderer-owned GPU identities resolved from the asset ids.
	gpu_model:               GPU_Model_ID,
	gpu_material_override:   GPU_Material_ID,
	transform_index:         u32,
	spatial_index:           u32,
	flags:                   Render_Instance_Flags,
	// Frame in which extraction last saw this entity; used to retire slots.
	last_seen_frame:         u64,
}

// Cold per-slot bookkeeping: source identities and chunk ownership. Read only
// when resolving or changing an asset, never on the per-draw path.
Render_Instance_Origin :: struct {
	// Source asset identity; never written back into the ECS.
	model:                   Asset_Ref,
	material_override:       Asset_Ref,
	material_override_index: u32,
	material_override_slot:  u16,
	chunk:                   Chunk_ID,
}
Render_Instance_Flags :: bit_set[Render_Instance_Flag]
Render_Instance_Flag :: enum u8 {
	Live,
	Cast_Shadow,
	Receive_Shadow,
	Static,
	Dynamic,
	// Asset_ID has no GPU resource yet: extracted but contributes no draws.
	Pending_Asset,
	Transform_Dirty,
	Asset_Dirty,
}

// Reported for one frame so the GPU representation can clear matching sparse
// map entries.
Render_Removal :: struct {
	instance: Render_Instance_ID,
	entity:   Entity,
}

// Instances live in Render_Scene.chunk_instances as a flat list of GPU slot
// indices; [first_instance, first_instance + instance_count) is this chunk's run.
// `bounds` is the exact grid cell. An instance whose AABB crosses cells is listed
// in every cell it overlaps (multi-cell membership), so the GPU dedups it with
// the per-slot claim table; only instances spanning too many cells expand this
// chunk's bounds instead.
Render_Chunk :: struct {
	id:             Chunk_ID,
	bounds:         mth.AABB,
	first_instance: u32,
	instance_count: u32,
	// Trailing entries in [first_instance, first_instance + instance_count) that
	// belong to other chunks (multi-cell spills). Replay copies the base range
	// verbatim and only re-resolves the spill tail when a source chunk changed.
	spill_count:    u32,
	flags:          ECS.Chunk_Flags,
}

// One Mat4 (64 B) per slot, mirrored into Gpu_Transform_Component.
Render_Transform :: struct {
	world: [16]f32,
}

// Per-slot spatial data the culling pipeline consumes.
Render_Spatial_Metadata :: struct {
	bounds: mth.AABB,
	lod:    u16,
}
Render_Scene :: struct {
	allocator:            runtime.Allocator,
	// instances / origins / transforms / spatial are parallel: slot i describes
	// the same instance in all of them.
	instances:            [dynamic]Render_Instance,
	origins:              [dynamic]Render_Instance_Origin,
	transforms:           [dynamic]Render_Transform,
	spatial:              [dynamic]Render_Spatial_Metadata,
	// transform_epoch bumps whenever any instance's world matrix changes. The
	// CPU visibility bridge folds it into its cache key: the per-instance change
	// count alone collides during a steady drag (the same N instances update each
	// frame), which froze per-mesh culling at the drag-start positions and made
	// parts of a moving model vanish or reappear.
	transform_epoch:      u64,
	lights:               [dynamic]Render_Light,
	cameras:              [dynamic]Render_Camera,
	particles:            [dynamic]Render_Particle,
	chunks:               [dynamic]Render_Chunk,
	// Flat list of GPU slot indices (NOT Render_Instance_ID) in chunk-walk order;
	// each Render_Chunk describes its run.
	chunk_instances:      [dynamic]u32,
	// Previous frame's chunk table and instance list, rotated in
	// `extraction_begin`. An unchanged chunk replays its previous list instead of
	// re-reading every entity.
	prev_chunks:          [dynamic]Render_Chunk,
	prev_chunk_instances: [dynamic]u32,
	// Stable entity -> slot mapping plus the retired-slot free list. The map is
	// dense by entity_id.ix (RENDER_INSTANCE_INVALID == empty) so per-entity
	// lookup is O(1) without hashing on the extraction hot path.
	entity_to_instance:   []Render_Instance_ID,
	free_slots:           [dynamic]u32,
	// Per-frame change sets consumed by the GPU_Scene update path.
	added:                [dynamic]Render_Instance_ID,
	updated:              [dynamic]Render_Instance_ID,
	removed:              [dynamic]Render_Removal,
	live_count:           u32,
	static_count:         u32,
	pending_asset_count:  u32,
	// Dense indices into `cameras`; INVALID_INDEX when unresolved.
	main_camera:          u32,
	active_camera:        u32,
	main_camera_entity:   Entity,
	active_camera_entity: Entity,
	frame_index:          u64,
}

Render_Light :: struct {
	entity:           Entity,
	transform_index:  u32,
	type:             Light_Type,
	colour:           mth.Vec3,
	intensity:        f32,
	range:            f32,
	inner_cone:       f32,
	outer_cone:       f32,
	shadow_map_index: u32,
	// Derived at extraction time. Direction is the entity's forward axis (-Z);
	// point lights only use the position.
	world_position:   mth.Vec3,
	world_direction:  mth.Vec3,
	casts_shadow:     bool,
}
Render_Camera :: struct {
	entity:                 Entity,
	transform_index:        u32,
	projection:             Camera_Projection,
	view:                   [16]f32,
	projection_matrix:      [16]f32,
	view_projection_matrix: [16]f32,
	near_plane:             f32,
	far_plane:              f32,
	width:                  u32,
	height:                 u32,
}
Render_Particle :: struct {
	entity:          Entity,
	system:          Asset_Ref,
	transform_index: u32,
	emitter_index:   u32,
	flags:           u32,
	// Emitter parameters resolved at extraction time. Emitters are few, so the
	// whole struct is copied rather than referenced.
	position:        mth.Vec3,
	seed:            u64,
	rate:            f32,
	lifetime:        f32,
	max_particles:   u32,
	speed:           f32,
	spread:          f32,
	size:            f32,
	colour:          mth.Vec3,
	gravity:         mth.Vec3,
	drag:            f32,
	atlas_index:     u32,
	blend:           ECS.Particle_Blend,
}

// GEOMETRY_BUCKET_COUNT is the default bucket set for Render_Bucket_Key, not a
// renderer-wide limit: every domain (shadow, particle, terrain, ...) has its own
// bucket set keyed by the same four dimensions.
GEOMETRY_BUCKET_COUNT :: 8

Render_Bucket_Key :: struct {
	domain:         Render_Domain,
	pipeline:       Render_Pipeline,
	material_class: Render_Material_Class,
	cull_mode:      Render_Cull_Mode,
}

Render_Domain :: enum u8 {
	Geometry,
	Shadow,
	Particle,
	Terrain,
	Water,
	Post_Process,
	Custom,
}

Render_Pipeline :: enum u8 {
	Traditional,
	Mesh,
}

Render_Material_Class :: enum u8 {
	Opaque,
	Transparent,
}

Render_Cull_Mode :: enum u8 {
	Back,
	None,
}

// render_bucket_index maps (pipeline, material class, cull mode) into a
// domain-local bucket slot; the domain selects which set is indexed.
render_bucket_index :: #force_inline proc(key: Render_Bucket_Key) -> u32 {
	return u32(key.pipeline) * 4 + u32(key.material_class) * 2 + u32(key.cull_mode)
}

Render_Bucket :: struct {
	key:             Render_Bucket_Key,
	instances:       [dynamic]Render_Instance_ID,
	visible_count:   u32,
	indirect_offset: u32,
}
Render_Bucket_Set :: struct {
	buckets: [dynamic]Render_Bucket,
}

// Packed instance flag bits shared with the GLSL side (tag data buffer and the
// ModelComponent flags field).
GPU_INSTANCE_FLAG_LIVE :: u32(1 << 0)
GPU_INSTANCE_FLAG_CAST_SHADOW :: u32(1 << 1)
GPU_INSTANCE_FLAG_RECEIVE_SHADOW :: u32(1 << 2)
GPU_INSTANCE_FLAG_STATIC :: u32(1 << 3)
GPU_INSTANCE_FLAG_DYNAMIC :: u32(1 << 4)
GPU_INSTANCE_FLAG_PENDING_ASSET :: u32(1 << 5)

GPU_Indirect_Command :: struct {
	index_count:    u32,
	instance_count: u32,
	first_index:    u32,
	vertex_offset:  i32,
	first_instance: u32,
}

// GPU_Meshlet_Indirect_Command mirrors VkDrawMeshTasksIndirectCommandEXT.
// group_count_x is the instance count the culling chain atomically appends;
// group_count_y is the fixed cluster-block count (ceil(meshlets / 32)).
GPU_Meshlet_Indirect_Command :: struct {
	group_count_x: u32,
	group_count_y: u32,
	group_count_z: u32,
}

Culling_Bounds :: struct {
	centre: mth.Vec3,
	radius: f32,
	min:    mth.Vec3,
	max:    mth.Vec3,
}
Culling_Result :: enum u8 {
	Unknown,
	Visible,
	Frustum_Culled,
	Zero_Pixel_Culled,
	HiZ_Culled,
	Cone_Culled,
}
GPU_Culling_Instance :: struct {
	instance: u32,
	bounds:   Culling_Bounds,
	lod:      u16,
	result:   Culling_Result,
	flags:    u32,
}

LOD_Level :: struct {
	screen_size:     f32,
	mesh:            Asset_Ref,
	geometric_error: f32,
}
LOD_Set :: struct {
	levels:     []LOD_Level,
	hysteresis: f32,
}
GPU_LOD_Result :: struct {
	lod:  u16,
	mesh: GPU_Mesh_ID,
}
