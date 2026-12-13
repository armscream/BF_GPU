// BF_GPU/Scene.odin
//
// Render_Scene -> GPU_Scene. GPU_Scene owns the host-side mirror of every
// buffer the culling pipeline reads: dense SoA pools (uploaded verbatim) and the
// entity -> dense sparse maps the shaders translate through. It never owns ECS
// state. Slot parity holds: GPU_Scene dense index == Render_Scene slot index, so
// the update path is a direct scatter. Updates are incremental from the
// added / updated / removed change sets; only frame-global scalars, cameras and
// bucket counts are recomputed wholesale.
//
// Also hosts the CPU-side culling-counter hierarchy (see Culling_Stats below).

package BF_GPU

import "base:runtime"
import "core:log"
import "core:math"
import "core:os"
import "core:simd"
import "core:time"
import Core "../../Core"
import mth "../../Core/BF_Math"

// Dense pools. One SoA slab per component kind; the GPU backend uploads these
// each frame as the matching GLSL buffer.

Transform_Pool :: struct {
	data:       [dynamic]Gpu_Transform_Component,
	dense_used: u32,
}

Model_Pool :: struct {
	data:       [dynamic]Gpu_Model_Component,
	dense_used: u32,
}

Camera_Pool :: struct {
	data:       [dynamic]Gpu_Camera,
	dense_used: u32,
}

Material_Pool :: struct {
	data:       [dynamic]Gpu_Material,
	dense_used: u32,
}

// Per (model, mesh) -> dense material index. Its own small buffer so the
// culling shaders can fetch by materialOffset + meshIndex directly.
Material_Lookup :: struct {
	data:       [dynamic]u32,
	dense_used: u32,
}

// Per (model, mesh) -> 0 (traditional) or 1 (meshlet). All entries are forced
// to 0 at startup when MeshShaders == false.
Pipeline_Lookup :: struct {
	data:       [dynamic]u32,
	dense_used: u32,
}

// Per (model, mesh, lod) -> Gpu_Mesh_Allocation (indexed via meshAllocOffset +
// mesh * 4 + lod).
Model_Allocation_Pool :: struct {
	data:       [dynamic]Gpu_Model_Allocation,
	dense_used: u32,
}

Mesh_Allocation_Pool :: struct {
	data:       [dynamic]Gpu_Mesh_Allocation,
	dense_used: u32,
}

// MeshDrawDescriptor pool: per-draw constant data read via gl_DrawID.
Mesh_Draw_Descriptor_Pool :: struct {
	data:       [dynamic]Gpu_Mesh_Draw_Descriptor,
	dense_used: u32,
}

// Model address pool: per GPU_Model_ID -> Gpu_Model_Addresses.
Model_Address_Pool :: struct {
	data:       [dynamic]Gpu_Model_Addresses,
	dense_used: u32,
}

// Sparse maps: entity_id -> dense_index (or INVALID_INDEX), maintained from
// Render_Scene's change sets and read by the culling shaders via the matching
// FrameGlobalContext field. Two parallel arrays so the GPU reads them as u32[]
// with no stride or padding.

Sparse_Map :: struct {
	entity_to_dense:   [dynamic]u32, // entity index -> dense index
	dense_to_entity:   [dynamic]u32, // dense index -> entity index (CPU only)
	live_entity_count: u32,
}

Scene_Sparse_Maps :: struct {
	transforms: Sparse_Map,
	models:     Sparse_Map,
	cameras:    Sparse_Map,
}

// Scene domains and upload policy. Every persistent GPU buffer is classified
// once here instead of through ad hoc lists inside the upload path.
//
//   Static      asset-derived tables; uploaded when the asset revision changes
//   Streaming   residency-derived data; uploaded when the asset becomes resident
//   Dynamic     per-instance state; uploaded from dirty slots and the grown tail
//   Visibility  GPU-written visible lists / counters; host uploads the CPU bridge
//   Commands    GPU-written candidate / compact / indirect data
//   Frame       frame-global scalars rebuilt every frame
//
// Asset payloads (geometry, textures) live in the arenas and the pending asset
// upload queue, which are the Streaming domain.

Scene_Domain :: enum u8 {
	Static,
	Streaming,
	Dynamic,
	Visibility,
	Commands,
	Frame,
	COUNT,
}

Upload_Policy :: enum u8 {
	Asset_Revision, // upload when the pool's asset revision changes
	Residency,      // upload when the asset becomes resident
	Dirty_Ranges,   // upload dirty slots / entities plus the grown tail
	Gpu_Written,    // GPU owns the contents; the host seeds only the CPU bridge
	Per_Frame,      // upload the live range every frame (content-gated)
}

// Scene_Domain_Stats is per-frame upload telemetry for one Scene_Domain.
Scene_Domain_Stats :: struct {
	bytes:  u64, // host -> device bytes copied this frame
	copies: u64, // vkCmdCopyBuffer calls issued this frame
	pools:  u32, // pools that contributed to the domain this frame
}

// gpu_buffer_domain classifies a persistent buffer into its scene domain.
// gpu_buffer_upload_policy returns the matching upload behaviour. These two
// tables are the single source of truth.

gpu_buffer_domain :: proc(kind: Gpu_Buffer_Kind) -> Scene_Domain {
	#partial switch kind {
	case .Global_Instance_Index,
	     .Global_Instance_Meta,
	     .Camera_Visible_Index, .Model_Visible_Index,
	     .Static_Chunk_Visible_Index, .Static_Chunk_Count, .Model_Count,
	     .Static_Chunk_Instance_Index, .Static_Chunk_Claim:
		return .Visibility
	case .Global_Indirect_Command, .Global_Draw_Count,
	     .Global_Compact_Indirect_Command, .Global_Compact_Indirect_Command_Descriptor,
	     .Global_Compact_Draw_Count, .Global_Draw_Group,
	     .Morton_Keys, .Morton_Values, .Morton_Chunk_Data,
	     .Morton_Chunk_Indirect_Dispatch, .Morton_Chunk_Indirect_Draw,
	     .Morton_Chunk_Visible_Indirect_Dispatch,
	     .Morton_Chunk_Visible_Index, .Morton_Chunk_Transforms_Index:
		return .Commands
	case .Transform_Pool, .Transform_Sparse_Map, .Transform_Model_Link,
	     .Model_Pool, .Model_Sparse_Map,
	     .Animation_Pool, .Animation_Sparse_Map,
	     .Static_Chunk_Data:
		return .Dynamic
	case .Model_Address, .Animation_Address:
		return .Streaming
	case .Skin_Model:
		return .Streaming
	case .Skin_Clip:
		return .Streaming
	case .Skin_Instance, .Skin_Instance_Sparse_Map, .Anim_Params, .Anim_State_Input:
		return .Dynamic
	case .Anim_Graph:
		return .Static
	case .Anim_Runtime_State:
		return .Frame
	case .Global_Indirect_Command_Descriptor, .Global_Model_Allocation,
	     .Global_Mesh_Allocation, .Material_Pool, .Material_Lookup,
	     .Pipeline_Lookup:
		return .Static
	case .Camera_Pool, .Camera_Sparse_Map, .Scene_AABB, .Frame_Global_Context,
	     .Direction_Light_Pool, .Point_Light_Pool, .Spot_Light_Pool, .Light_Sparse_Map,
	     .Particle_Emitter_Pool, .Particle_Instance, .Particle_Indirect,
	     .Forward_Plus_Cluster_Range, .Forward_Plus_Cluster_Point_Indices,
	     .Forward_Plus_Cluster_Spot_Indices, .Forward_Plus_Overflow_Count,
	     .Forward_Plus_Cluster_Total_Count, .Skin_Palette,
	     .Static_Chunk_Candidate_Index:
		return .Frame
	case .COUNT:
		return .Commands
	}
	return .Static
}

gpu_buffer_upload_policy :: proc(kind: Gpu_Buffer_Kind) -> Upload_Policy {
	#partial switch kind {
	case .Transform_Pool, .Transform_Sparse_Map, .Transform_Model_Link,
	     .Model_Pool, .Model_Sparse_Map,
	     .Animation_Pool, .Animation_Sparse_Map,
	     .Static_Chunk_Data, .Static_Chunk_Instance_Index:
		return .Dirty_Ranges
	case .Model_Address, .Animation_Address:
		return .Residency
	case .Skin_Model:
		return .Asset_Revision
	case .Skin_Clip:
		// `frames` moves as clips enter / leave residency.
		return .Per_Frame
	case .Skin_Instance, .Skin_Instance_Sparse_Map, .Anim_Params, .Anim_Graph, .Anim_State_Input:
		return .Per_Frame
	case .Anim_Runtime_State:
		// Written by the state pass; the host only sizes and seeds it.
		return .Gpu_Written
	case .Skin_Palette:
		// Written by the skinning compute pass; the host only sizes it.
		return .Gpu_Written
	case .Global_Indirect_Command, .Global_Indirect_Command_Descriptor,
	     .Global_Meshlet_Indirect_Command, .Global_Meshlet_Draw_Descriptor,
	     .Global_Model_Allocation, .Global_Mesh_Allocation,
	     .Material_Pool, .Material_Lookup, .Pipeline_Lookup:
		return .Asset_Revision
	case .Global_Instance_Index,
	     .Global_Instance_Meta,
	     .Camera_Visible_Index, .Model_Visible_Index,
	     .Static_Chunk_Visible_Index,
	     .Global_Compact_Indirect_Command,
	     .Global_Compact_Indirect_Command_Descriptor,
	     .Global_Compact_Draw_Count,
	     .Morton_Keys, .Morton_Values, .Morton_Chunk_Data,
	     .Morton_Chunk_Indirect_Dispatch, .Morton_Chunk_Indirect_Draw,
	     .Morton_Chunk_Visible_Indirect_Dispatch,
	     .Morton_Chunk_Visible_Index, .Morton_Chunk_Transforms_Index,
	     .Static_Chunk_Claim:
		return .Gpu_Written
	case .Global_Draw_Group, .Static_Chunk_Candidate_Index:
		return .Per_Frame
	case .Forward_Plus_Cluster_Range,
	     .Forward_Plus_Cluster_Point_Indices,
	     .Forward_Plus_Cluster_Spot_Indices,
	     .Forward_Plus_Overflow_Count,
	     .Forward_Plus_Cluster_Total_Count:
		// Written by the Forward+ compute pass every frame. The upload pass only
		// sizes them (and fills the counters to zero).
		return .Gpu_Written
	case .Direction_Light_Pool, .Point_Light_Pool, .Spot_Light_Pool, .Light_Sparse_Map:
		return .Per_Frame
	case:
		return .Per_Frame
	}
}

// effective_upload_policy applies the CPU visibility bridge override: those
// pools become host-written every frame regardless of their GPU-side policy.
@(private)
effective_upload_policy :: proc(gpu: ^GPU_Scene, kind: Gpu_Buffer_Kind) -> Upload_Policy {
	policy := gpu_buffer_upload_policy(kind)
	if gpu == nil || !gpu.cpu_visibility do return policy
	#partial switch gpu_buffer_domain(kind) {
	case .Visibility, .Commands:
		return .Per_Frame
	}
	return policy
}

// gpu_scene_mark_asset_dirty bumps the asset revision of one pool; static and
// streaming pools compare their upload cursor against it.
gpu_scene_mark_asset_dirty :: proc(gpu: ^GPU_Scene, kind: Gpu_Buffer_Kind) {
	if gpu == nil || int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	gpu.kind_revision[kind] += 1
}

// Clears the per-frame domain telemetry. Called once at the start of the upload
// pass, before any pool is copied.
gpu_scene_begin_domain_frame :: proc(gpu: ^GPU_Scene) {
	if gpu == nil do return
	for &stat in gpu.domain_stats do stat = {}
}

// Folds one pool (or asset payload) into the per-frame domain telemetry.
gpu_scene_record_domain_upload :: proc(
	gpu: ^GPU_Scene,
	domain: Scene_Domain,
	bytes, copies: u64,
) {
	if gpu == nil || int(domain) < 0 || int(domain) >= int(Scene_Domain.COUNT) do return
	if bytes == 0 && copies == 0 do return
	stat := &gpu.domain_stats[domain]
	stat.bytes += bytes
	stat.copies += copies
	stat.pools += 1
}

// GPU_Scene. One per renderer; lives for the module lifetime.

Pending_Asset_Upload :: struct {
	buffer: Gpu_Buffer_Handle,
	data:   []u8, // owned; freed by the upload pass after the whole copy is recorded
	// offset is how many bytes of `data` the upload pass has already copied. A
	// payload larger than one ring slot streams over several frames.
	offset: u64,
	// ready_model is the model whose address table must stay is_ready=0 until
	// every payload copy for it has been recorded. Culling a model whose copies
	// have not landed would read un-uploaded arena memory (garbage indices).
	// GPU_MODEL_INVALID (0) means the copy is not gated.
	ready_model: GPU_Model_ID,
}

// DRAW_GROUP_ASSET_KINDS are the asset revisions the draw partition and its GPU
// command table derive from; matching revisions let a static frame reuse the
// previous partition.
DRAW_GROUP_ASSET_KINDS :: [?]Gpu_Buffer_Kind {
	.Global_Model_Allocation,
	.Global_Mesh_Allocation,
	.Global_Indirect_Command,
	.Global_Indirect_Command_Descriptor,
}

// Cpu_Bridge_Stats reports the hierarchy work the CPU visibility bridge did,
// proving frustum rejection happened and letting diagnostics compare it with
// the GPU chain.
Cpu_Bridge_Stats :: struct {
	chunks_visible:    u32,
	chunks_culled:     u32,
	instances_visible: u32,
	instances_culled:  u32,
	meshes_visible:    u32,
	meshes_culled:     u32,
	// cached is true when the bridge skipped the rebuild because camera, change
	// sets, chunk layout and asset revisions were unchanged.
	cached:            bool,
}

// Cpu_Bridge_Key is everything the bridge output depends on; on a match the
// host keeps the previous instance list / command counts.
Cpu_Bridge_Key :: struct {
	camera_valid:         bool,
	camera_view:          mth.Mat4,
	camera_proj:          mth.Mat4,
	near:                 f32,
	screen_w:             f32,
	screen_h:             f32,
	lod_bias:             f32,
	lod_count:            u32,
	force_lod0:           bool,
	changes:              int,
	transform_epoch:      u64,
	instance_count:       int,
	chunk_count:          int,
	chunk_instance_count: int,
	chunk_signature:      u64,
	model_alloc_count:    int,
	mesh_alloc_count:     int,
	indirect_count:       int,
	descriptor_count:     int,
	model_revision:       u64,
	mesh_revision:        u64,
	indirect_revision:    u64,
	descriptor_revision:  u64,
}

Cpu_Bridge_Cache :: struct {
	valid: bool,
	key:   Cpu_Bridge_Key,
}

// CPU_BRIDGE_MESH_CAP is the per-instance mesh count the structural cache
// stores world colliders for.
CPU_BRIDGE_MESH_CAP :: 8

Cpu_Mesh_World :: struct {
	center:     mth.Vec3,
	radius:     f32,
	generation: u32,
}

// Cpu_Bridge_Data_Key is the camera-independent half of Cpu_Bridge_Key. When it
// is unchanged only the camera moved, so world colliders and per-instance
// scales stay valid.
Cpu_Bridge_Data_Key :: struct {
	changes:              int,
	transform_epoch:      u64,
	instance_count:       int,
	chunk_count:          int,
	chunk_instance_count: int,
	chunk_signature:      u64,
	model_alloc_count:    int,
	mesh_alloc_count:     int,
	indirect_count:       int,
	descriptor_count:     int,
	model_revision:       u64,
	mesh_revision:        u64,
	indirect_revision:    u64,
	descriptor_revision:  u64,
}

Cpu_Bridge_Structure :: struct {
	generation:      u32,
	data_valid:      bool,
	data:            Cpu_Bridge_Data_Key,
	// Per instance slot. A stale generation means the entry belongs to an older
	// transform/asset state and must be recomputed.
	slot_generation: [dynamic]u32,
	slot_scale:      [dynamic]f32,
	// slot * CPU_BRIDGE_MESH_CAP + mesh index.
	mesh_world:      [dynamic]Cpu_Mesh_World,
}

GPU_Scene :: struct {
	allocator:                   runtime.Allocator,
	settings:                    GPU_Runtime_Settings,

	// Asset-side revision per persistent buffer. Static / streaming pools upload
	// when this moves or the pool grows; gpu_scene_mark_asset_dirty is the only
	// writer.
	kind_revision:               [Gpu_Buffer_Kind.COUNT]u64,
	// Per-domain upload telemetry for the frame the upload pass is recording.
	domain_stats:                [Scene_Domain.COUNT]Scene_Domain_Stats,

	// Slot-parallel pools (dense index == Render_Scene slot).
	transforms:                  Transform_Pool,
	models:                      Model_Pool,
	culling:                     [dynamic]GPU_Culling_Instance,

	// Frame-global pools.
	cameras:                     Camera_Pool,
	materials:                   Material_Pool,
	// Forward+ light pools. Rebuilt every frame; the light culling pass consumes
	// them and traditional shading reads the per-tile index lists it publishes.
	directional_lights:          [dynamic]Gpu_Directional_Light,
	point_lights:                [dynamic]Gpu_Point_Light,
	spot_lights:                 [dynamic]Gpu_Spot_Light,
	// Particle emitters are frame state: rebuilt from Render_Scene and uploaded
	// as a dense pool the simulation reads.
	particle_emitters:           [dynamic]Gpu_Particle_Emitter,
	// Entity -> packed Gpu_Light_Ref. Rebuilt every frame.
	light_sparse_map:            [dynamic]u32,
	frame_direction_light_count: u32,
	frame_point_light_count:     u32,
	frame_spot_light_count:      u32,
	// GPU-side Forward+ culling counters, sampled from the host-visible stats
	// array (one frame old).
	frame_light_culling:         Light_Culling_Stats,
	material_dense:              map[GPU_Material_ID]u32,
	// Dense material-pool slots released by eviction. register_material reuses
	// them instead of appending, so material churn does not grow the pool.
	material_free:               [dynamic]u32,
	material_lookup:             Material_Lookup,
	pipeline_lookup:             Pipeline_Lookup,
	model_allocations:           Model_Allocation_Pool,
	mesh_allocations:            Mesh_Allocation_Pool,
	// Host-only cook data the CPU visibility bridge needs to mirror the GPU LOD
	// selector. One local-space collider and four target errors per mesh, indexed
	// like mesh_allocations; neither is uploaded.
	mesh_colliders:              [dynamic]Gpu_Mesh_Collider,
	mesh_lod_errors:             [dynamic][ASSET_LOD_SLOTS]f32,
	draw_descriptors:            Mesh_Draw_Descriptor_Pool,
	model_addresses:             Model_Address_Pool,
	// Per-asset skinned-model table (Gpu_Skin.odin). Loaded with the model and
	// uploaded every frame so the palette address and clip frame stay current.
	skin_models:                 [dynamic]Gpu_Skin_Model,
	// Per-asset clip metadata, parallel to skin_models.
	skin_model_clips:            [dynamic]Skin_Model_Clips,
	// CPU-side skeleton (parents, rest locals, joint names) the socket evaluator
	// reads. Parallel to skin_models.
	skin_sources:                [dynamic]Skin_Model_Source,
	// Global Gpu_Skin_Clip table; a model's clip_base indexes into it. Entries
	// like `frames` move as clips enter / leave residency.
	skin_clip_table:             [dynamic]Gpu_Skin_Clip,
	// Per-render-slot playback state the palette pass reads.
	skin_instances:              [dynamic]Gpu_Skin_Instance,
	// Per-render-slot authored blend programs the GPU blend pass resolves into
	// the packed clip slots above (Gpu_Anim.odin).
	anim_params:                 [dynamic]Gpu_Anim_Params,
	// Per-entity state machine graphs and the per-frame slot selection the
	// state pass reads. Runtime state lives on the GPU (Anim_Runtime_State).
	anim_graphs:                 [dynamic]Gpu_Anim_Graph,
	anim_state_inputs:           [dynamic]Gpu_Anim_State_Input,
	// entity -> render slot for the vertex shader (INVALID when static).
	skin_instance_sparse:        [dynamic]u32,
	// entity -> skin model index, for the playback APIs.
	entity_skin_model:           [dynamic]u32,
	skin_playbacks:              map[u32]Skin_Playback,
	// CPU mirror of a state machine's persisted runtime, advanced once per frame
	// in gpu_skin_update so socket resolution can read the resolved clips without
	// a GPU readback. Keyed by entity index.
	anim_state_cpu:              map[u32]Anim_State_CPU,
	retiring_skin_clip_buffers:  [dynamic]Retiring_Skin_Buffer,
	skin_epoch:                  time.Tick,
	skin_epoch_ready:            bool,
	skin_frame:                  u64,
	skin_max_joints:             u32,
	skin_instance_count:         u32,
	// Set by gpu_skin_update each frame when at least one live instance resolved
	// a skinned model. Gates the static-vertex pipeline (no skinning / animation).
	frame_has_skinned:           bool,
	// Running joint offset into the shared per-instance palette buffer.
	skin_palette_joints:         u32,
	// Per-transform dense slot -> model dense slot link the culling shaders
	// read before they have a model component index.
	transform_model_links:       [dynamic]Gpu_Transform_Model_Link,
	indirect_commands:           [dynamic]GPU_Indirect_Command,
	// Meshlet draws live in their own command + descriptor lists so the mesh
	// task shader's gl_DrawID indexes the cluster-only list directly.
	meshlet_indirect_commands:   [dynamic]GPU_Meshlet_Indirect_Command,
	meshlet_draw_descriptors:    [dynamic]Gpu_Mesh_Draw_Descriptor,
	instance_indices:            [dynamic]u32,
	cpu_visibility:              bool,
	// Asset payloads waiting for the next frame's upload pass. The loader runs
	// after the current frame's upload pass is recorded, so copies land at the
	// top of the next frame, before any culling or shading reads them.
	pending_asset_uploads:       [dynamic]Pending_Asset_Upload,
	// pending_model_uploads counts the payload copies still queued for each model.
	// A model's address table publishes is_ready only once this reaches zero (see
	// model_upload_release), so a model never renders before its geometry lands.
	pending_model_uploads:       map[GPU_Model_ID]u32,

	// Chunk-scoped instance ranges, mirroring Render_Scene.chunks. The GPU
	// side consumes them as the static-chunk buffer; the CPU side keeps the
	// flattened instance list they index.
	static_chunks:               [dynamic]Gpu_Static_Chunk,
	chunk_instances:             [dynamic]u32,
	// Double-buffer scratch for gpu_scene_update_chunks: the new layout is built
	// here, compared against the previous mirror, and swapped in so the upload
	// pass can copy only changed ranges.
	chunk_mirror_scratch:        [dynamic]Gpu_Static_Chunk,
	chunk_instances_scratch:     [dynamic]u32,
	// Signature of the last mirrored chunk layout (ids, ranges, flags and the
	// flat instance list). When it matches, the mirror and its GPU upload are
	// left untouched.
	chunk_layout_signature:      u64,
	// Host-built octree over the chunk AABBs, plus the per-frame candidate list
	// it compacts. The GPU chunk pass reads the candidate ids instead of
	// indexing every chunk when the list is active.
	chunk_hierarchy:             Chunk_Hierarchy,
	chunk_candidates:            [dynamic]u32,
	frame_chunk_candidates:      u32,
	frame_chunk_hierarchy:       bool,

	sparse:                      Scene_Sparse_Maps,

	// Default geometry bucket set: (pipeline, material class, cull mode).
	bucket_counts:               [GEOMETRY_BUCKET_COUNT]u32,

	// Per-(mesh, material, lod, raster, pipeline, domain) draw grouping the host
	// rebuilds from Render_Scene; feeds .Global_Draw_Count and the diagnostics.
	draw_groups:                 Draw_Group_Set,

	// Per-draw-group slot mapping (slot -> Draw_Group_Set.groups index).
	instance_groups:             [dynamic]u32,

	// Per-frame counts surfaced to the FrameGlobalContext scalar fields.
	frame_main_camera:           u32,
	frame_active_camera:         u32,
	// Entity ids (not dense camera indices) the GPU shaders use to resolve
	// the main camera through the camera sparse map.
	frame_main_camera_entity:   u32,
	frame_active_camera_entity: u32,
	// Camera entity the culling passes resolve. Normally the active camera; a
	// synthetic frozen-camera entity while the CullingBounds snapshot is pinned.
	frame_cull_camera_entity:   u32,
	frame_traditional_cmd_count: u32,
	frame_meshlet_cmd_count:     u32,
	frame_indirect_cmd_count:    u32,

	// Hierarchical culling counters, filled by culling_stats_evaluate each frame.
	frame_culling:               Culling_Stats,
	cpu_bridge_stats:            Cpu_Bridge_Stats,
	cpu_bridge_cache:            Cpu_Bridge_Cache,
	cpu_bridge_structure:        Cpu_Bridge_Structure,
	// Indirect-draw count by (domain, pipeline); both sum to
	// frame_indirect_cmd_count for the Geometry domain.
	frame_indirect_draw_traditional: u32,
	frame_indirect_draw_meshlet:     u32,
	// Non-empty bucket counts pushed into .Global_Draw_Count.
	frame_traditional_draw_count: u32,
	frame_meshlet_draw_count:     u32,
	// Compaction inputs: draw group table row count and its instance range sum.
	frame_draw_group_count:          u32,
	frame_draw_group_instance_slots: u32,
	// Distinct (pipeline, material_class) batches in the draw group table.
	frame_draw_batch_count:          u32,
	frame_instance_group_count:      u32,
	frame_static_chunk_count:    u32,
	frame_static_transforms:     u32,
	frame_all_transforms:        u32,
	// Highest render slot index + 1 the claim buffer must cover.
	frame_instance_slots:        u32,
	frame_model_count:           u32,
	frame_pending_assets:        u32,

	// Draw-group partition cache: a static scene skips the per-slot key
	// derivation when nothing it reads moved.
	draw_groups_cache_valid:    bool,
	draw_groups_store_revision: u64,
	draw_groups_asset_revision: [len(DRAW_GROUP_ASSET_KINDS)]u64,
	draw_groups_mesh_shaders:   bool,

	// Per-frame CPU cost of the scene-update sub-steps (nanoseconds; debugging
	// only).
	frame_slot_update_ns:      u64,
	frame_counts_ns:           u64,
	frame_culling_stats_ns:    u64,
	frame_bridge_ns:           u64,
	frame_draw_group_build_ns: u64,
	frame_draw_groups_cached:  bool,

	// Frame number (debugging only).
	frame_idx:                   u64,

	// Next free instance-index slot for indirect draws. The loader appends one
	// model at a time, so it needs the running cursor to assign new ranges without
	// rescanning every prior model (which made streaming N models O(N^2)).
	instance_cursor:             u32,
	// Persistent scratch for gpu_scene_sync_instance_capacity, so the upload
	// path does not allocate two per-model arrays every dirty frame.
	capacity_counts:             [dynamic]u32,
	capacity_required:           [dynamic]u32,
	// Persistent per-command instance counters for the CPU visibility bridge,
	// sized to indirect_commands and zeroed on reuse instead of reallocated.
	cpu_visibility_counts:       [dynamic]u32,
	// Per-slot claim epochs used by the CPU paths to collapse the duplicate
	// chunk-list entries multi-cell membership produces. A slot is processed only
	// when its stored epoch differs from the current run's epoch.
	cpu_claim:                   [dynamic]u32,
	cpu_claim_epoch:             u32,
}

//* Lifecycle.

DEFAULT_POOL_CAPACITY :: 1024
DEFAULT_SPARSE_CAPACITY :: 65_536
// Streaming pools seed large so a Bistro-class map (thousands of models,
// ~20k mesh/LOD allocations, ~14k indirect commands) never reallocates a
// buffer while the asset loader is appending. The GPU layout table mirrors
// these floors; a resize invalidates the other frame slot's device address.
STREAM_POOL_CAPACITY    :: 16_384
STREAM_COMMAND_CAPACITY :: 65_536

gpu_scene_init :: proc(
	gpu: ^GPU_Scene,
	settings: GPU_Runtime_Settings,
	allocator := context.allocator,
) {
	if gpu == nil do return
	gpu.allocator = allocator
	gpu.settings = settings
	gpu.frame_idx = 0
	gpu.instance_cursor = 0
	gpu.capacity_counts = make([dynamic]u32, 0, 64, allocator)
	gpu.capacity_required = make([dynamic]u32, 0, 64, allocator)
	gpu.cpu_visibility_counts = make([dynamic]u32, 0, 64, allocator)
	for &rev in gpu.kind_revision do rev = 0
	for &stat in gpu.domain_stats do stat = {}
	gpu.frame_main_camera = INVALID_INDEX
	gpu.frame_active_camera = INVALID_INDEX
	gpu.frame_main_camera_entity = INVALID_INDEX
	gpu.frame_active_camera_entity = INVALID_INDEX
	gpu.frame_cull_camera_entity = INVALID_INDEX

	gpu.transforms.data = make([dynamic]Gpu_Transform_Component, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.models.data = make([dynamic]Gpu_Model_Component, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.culling = make([dynamic]GPU_Culling_Instance, 0, STREAM_POOL_CAPACITY, allocator)

	gpu.cameras.data = make([dynamic]Gpu_Camera, 0, 16, allocator)
	gpu.directional_lights = make([dynamic]Gpu_Directional_Light, 0, 64, allocator)
	gpu.point_lights = make([dynamic]Gpu_Point_Light, 0, 256, allocator)
	gpu.spot_lights = make([dynamic]Gpu_Spot_Light, 0, 256, allocator)
	gpu.particle_emitters = make([dynamic]Gpu_Particle_Emitter, 0, 32, allocator)
	gpu.light_sparse_map = make([dynamic]u32, 0, DEFAULT_SPARSE_CAPACITY, allocator)
	gpu.materials.data = make([dynamic]Gpu_Material, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.material_dense = make(map[GPU_Material_ID]u32, allocator)
	gpu.material_free = make([dynamic]u32, 0, 16, allocator)
	gpu.material_lookup.data = make([dynamic]u32, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.pipeline_lookup.data = make([dynamic]u32, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.model_allocations.data = make([dynamic]Gpu_Model_Allocation, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.mesh_allocations.data = make([dynamic]Gpu_Mesh_Allocation, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.mesh_colliders = make([dynamic]Gpu_Mesh_Collider, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.mesh_lod_errors = make([dynamic][ASSET_LOD_SLOTS]f32, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.cpu_bridge_structure.slot_generation = make([dynamic]u32, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.cpu_bridge_structure.slot_scale = make([dynamic]f32, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.cpu_bridge_structure.mesh_world = make([dynamic]Cpu_Mesh_World, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.draw_descriptors.data = make([dynamic]Gpu_Mesh_Draw_Descriptor, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.model_addresses.data = make([dynamic]Gpu_Model_Addresses, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.skin_models = make([dynamic]Gpu_Skin_Model, 0, 16, allocator)
	gpu.skin_model_clips = make([dynamic]Skin_Model_Clips, 0, 16, allocator)
	gpu.skin_sources = make([dynamic]Skin_Model_Source, 0, 16, allocator)
	gpu.skin_clip_table = make([dynamic]Gpu_Skin_Clip, 0, 32, allocator)
	gpu.skin_instances = make([dynamic]Gpu_Skin_Instance, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.anim_params = make([dynamic]Gpu_Anim_Params, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.anim_graphs = make([dynamic]Gpu_Anim_Graph, 0, 16, allocator)
	gpu.anim_state_inputs = make([dynamic]Gpu_Anim_State_Input, 0, DEFAULT_POOL_CAPACITY, allocator)
	gpu.skin_instance_sparse = make([dynamic]u32, 0, DEFAULT_SPARSE_CAPACITY, allocator)
	gpu.entity_skin_model = make([dynamic]u32, 0, DEFAULT_SPARSE_CAPACITY, allocator)
	gpu.skin_playbacks = make(map[u32]Skin_Playback, allocator)
	gpu.anim_state_cpu = make(map[u32]Anim_State_CPU, allocator)
	gpu.retiring_skin_clip_buffers = make([dynamic]Retiring_Skin_Buffer, 0, 16, allocator)
	gpu.skin_epoch = time.tick_now()
	gpu.skin_epoch_ready = true
	gpu.transform_model_links = make([dynamic]Gpu_Transform_Model_Link, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.indirect_commands = make([dynamic]GPU_Indirect_Command, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.meshlet_indirect_commands = make([dynamic]GPU_Meshlet_Indirect_Command, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.meshlet_draw_descriptors = make([dynamic]Gpu_Mesh_Draw_Descriptor, 0, STREAM_COMMAND_CAPACITY, allocator)
	gpu.instance_indices = make([dynamic]u32, 0, INSTANCE_INDEX_INITIAL_CAPACITY, allocator)
	gpu.instance_groups = make([dynamic]u32, 0, INSTANCE_INDEX_INITIAL_CAPACITY, allocator)
	gpu.pending_asset_uploads = make([dynamic]Pending_Asset_Upload, 0, 8192, allocator)
	gpu.pending_model_uploads = make(map[GPU_Model_ID]u32, allocator)
	gpu.static_chunks = make([dynamic]Gpu_Static_Chunk, 0, 64, allocator)
	gpu.chunk_instances = make([dynamic]u32, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.chunk_mirror_scratch = make([dynamic]Gpu_Static_Chunk, 0, 64, allocator)
	gpu.chunk_instances_scratch = make([dynamic]u32, 0, STREAM_POOL_CAPACITY, allocator)
	chunk_hierarchy_init(&gpu.chunk_hierarchy, allocator)
	gpu.chunk_candidates = make([dynamic]u32, 0, 64, allocator)
	gpu.cpu_claim = make([dynamic]u32, 0, STREAM_POOL_CAPACITY, allocator)

	gpu.sparse.transforms.entity_to_dense = make([dynamic]u32, 0, DEFAULT_SPARSE_CAPACITY, allocator)
	gpu.sparse.transforms.dense_to_entity = make([dynamic]u32, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.sparse.models.entity_to_dense = make([dynamic]u32, 0, DEFAULT_SPARSE_CAPACITY, allocator)
	gpu.sparse.models.dense_to_entity = make([dynamic]u32, 0, STREAM_POOL_CAPACITY, allocator)
	gpu.sparse.cameras.entity_to_dense = make([dynamic]u32, 0, DEFAULT_SPARSE_CAPACITY, allocator)
	gpu.sparse.cameras.dense_to_entity = make([dynamic]u32, 0, 16, allocator)

	draw_group_set_init(&gpu.draw_groups, allocator)
}

gpu_scene_destroy :: proc(gpu: ^GPU_Scene) {
	if gpu == nil || gpu.allocator.procedure == nil do return
	delete(gpu.transforms.data)
	delete(gpu.models.data)
	delete(gpu.culling)

	delete(gpu.cameras.data)
	delete(gpu.directional_lights)
	delete(gpu.point_lights)
	delete(gpu.spot_lights)
	delete(gpu.particle_emitters)
	delete(gpu.light_sparse_map)
	delete(gpu.materials.data)
	delete(gpu.material_dense)
	delete(gpu.material_free)
	delete(gpu.material_lookup.data)
	delete(gpu.pipeline_lookup.data)
	delete(gpu.model_allocations.data)
	delete(gpu.mesh_allocations.data)
	delete(gpu.mesh_colliders)
	delete(gpu.mesh_lod_errors)
	delete(gpu.cpu_bridge_structure.slot_generation)
	delete(gpu.cpu_bridge_structure.slot_scale)
	delete(gpu.cpu_bridge_structure.mesh_world)
	delete(gpu.draw_descriptors.data)
	delete(gpu.model_addresses.data)
	for &mc in gpu.skin_model_clips {
		for &clip in mc.clips {
			if len(clip.name) > 0 do delete(clip.name, gpu.allocator)
			if clip.cpu_frames != nil do delete(clip.cpu_frames, gpu.allocator)
		}
		delete(mc.clips)
	}
	delete(gpu.skin_model_clips)
	for &source in gpu.skin_sources {
		if source.joint_parent != nil do delete(source.joint_parent, gpu.allocator)
		if source.rest != nil do delete(source.rest, gpu.allocator)
		for name in source.joint_names {
			if len(name) > 0 do delete(name, gpu.allocator)
		}
		if source.joint_names != nil do delete(source.joint_names, gpu.allocator)
	}
	delete(gpu.skin_sources)
	delete(gpu.skin_models)
	delete(gpu.skin_clip_table)
	delete(gpu.skin_instances)
	delete(gpu.anim_params)
	delete(gpu.anim_graphs)
	delete(gpu.anim_state_inputs)
	delete(gpu.skin_instance_sparse)
	delete(gpu.entity_skin_model)
	delete(gpu.skin_playbacks)
	delete(gpu.anim_state_cpu)
	delete(gpu.retiring_skin_clip_buffers)
	delete(gpu.transform_model_links)
	delete(gpu.indirect_commands)
	delete(gpu.meshlet_indirect_commands)
	delete(gpu.meshlet_draw_descriptors)
	delete(gpu.instance_indices)
	delete(gpu.instance_groups)
	for &pending in gpu.pending_asset_uploads { if pending.data != nil do delete(pending.data, gpu.allocator) }
	delete(gpu.pending_asset_uploads)
	delete(gpu.pending_model_uploads)
	delete(gpu.static_chunks)
	delete(gpu.chunk_instances)
	delete(gpu.chunk_mirror_scratch)
	delete(gpu.chunk_instances_scratch)
	chunk_hierarchy_destroy(&gpu.chunk_hierarchy)
	delete(gpu.chunk_candidates)
	delete(gpu.cpu_claim)

	delete(gpu.sparse.transforms.entity_to_dense)
	delete(gpu.sparse.transforms.dense_to_entity)
	delete(gpu.sparse.models.entity_to_dense)
	delete(gpu.sparse.models.dense_to_entity)
	delete(gpu.sparse.cameras.entity_to_dense)
	delete(gpu.sparse.cameras.dense_to_entity)
	draw_group_set_destroy(&gpu.draw_groups)
	delete(gpu.capacity_counts)
	delete(gpu.capacity_required)
	delete(gpu.cpu_visibility_counts)
	gpu^ = {}
}

gpu_scene_is_valid :: #force_inline proc(gpu: ^GPU_Scene) -> bool {
	return gpu != nil && gpu.allocator.procedure != nil
}

// draw_groups_inputs_changed reports whether the draw partition and its GPU
// command table need rebuilding: change sets, store revision, allocation-table
// revisions, or the mesh-shader selection.
@(private)
draw_groups_inputs_changed :: proc(
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
) -> bool {
	if !gpu.draw_groups_cache_valid do return true
	if len(scene.added) > 0 || len(scene.updated) > 0 || len(scene.removed) > 0 do return true
	if !gpu_store_is_valid(store) do return true
	if gpu.draw_groups_store_revision != store.revision do return true
	if gpu.draw_groups_mesh_shaders != gpu.settings.mesh_shaders do return true
	for kind, i in DRAW_GROUP_ASSET_KINDS {
		if gpu.draw_groups_asset_revision[i] != gpu.kind_revision[kind] do return true
	}
	return false
}

@(private)
draw_groups_cache_snapshot :: proc(gpu: ^GPU_Scene, store: ^GPU_Resource_Store) {
	if !gpu_store_is_valid(store) {
		gpu.draw_groups_cache_valid = false
		return
	}
	gpu.draw_groups_cache_valid = true
	gpu.draw_groups_store_revision = store.revision
	gpu.draw_groups_mesh_shaders = gpu.settings.mesh_shaders
	for kind, i in DRAW_GROUP_ASSET_KINDS {
		gpu.draw_groups_asset_revision[i] = gpu.kind_revision[kind]
	}
}

// Sparse map maintenance.

sparse_map_clear :: proc(m: ^Sparse_Map) {
	for i in 0 ..< len(m.entity_to_dense) {
		m.entity_to_dense[i] = INVALID_INDEX
	}
	for i in 0 ..< len(m.dense_to_entity) {
		m.dense_to_entity[i] = INVALID_INDEX
	}
	m.live_entity_count = 0
}

sparse_map_reserve_entity :: proc(m: ^Sparse_Map, entity: u32) {
	for len(m.entity_to_dense) <= int(entity) {
		append(&m.entity_to_dense, INVALID_INDEX)
	}
}

sparse_map_grow_dense :: proc(m: ^Sparse_Map, dense: u32, entity: u32) {
	for len(m.dense_to_entity) <= int(dense) {
		append(&m.dense_to_entity, INVALID_INDEX)
	}
	m.dense_to_entity[dense] = entity
}

// Bind entity <-> dense in both directions.
sparse_map_assign :: proc(m: ^Sparse_Map, entity, dense: u32) {
	sparse_map_reserve_entity(m, entity)
	if m.entity_to_dense[entity] == INVALID_INDEX {
		m.live_entity_count += 1
	}
	m.entity_to_dense[entity] = dense
	sparse_map_grow_dense(m, dense, entity)
}

// Release a (entity, dense) pair. The dense guard keeps a stale removal from
// clobbering a slot that has already been handed to another entity.
sparse_map_release :: proc(m: ^Sparse_Map, entity, dense: u32) {
	if int(dense) < len(m.dense_to_entity) {
		if m.dense_to_entity[dense] != entity do return
		m.dense_to_entity[dense] = INVALID_INDEX
	}
	if int(entity) < len(m.entity_to_dense) && m.entity_to_dense[entity] != INVALID_INDEX {
		m.entity_to_dense[entity] = INVALID_INDEX
		if m.live_entity_count > 0 do m.live_entity_count -= 1
	}
}

sparse_map_dense :: #force_inline proc(m: ^Sparse_Map, entity: u32) -> u32 {
	if int(entity) >= len(m.entity_to_dense) do return INVALID_INDEX
	return m.entity_to_dense[entity]
}

// gpu_scene_update applies one frame of Render_Scene change sets. `store` is
// needed only to classify buckets. Steps:
//   1. Dynamic    slot writes + dirty marks (the only incremental step)
//   2. Dynamic    static chunk set (rebuilt wholesale)
//   3. Frame      cameras + frame-global counters
//   4. Dynamic    instance ranges + CPU visibility bridge
//   5. Visibility CPU mirror of the hierarchical culling counters
//   6. Commands   draw group partition + per-(domain, pipeline) counts
// The upload pass (Vk_Buffer.odin) consumes the dirty marks afterwards.
gpu_scene_update :: proc(
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
) -> bool {
	if !gpu_scene_is_valid(gpu) || !render_scene_is_valid(scene) do return false

	// 1. Dynamic: slot-parallel transforms, models and transform->model links.
	gpu_scene_reserve(gpu, len(scene.instances))

	// Removals first: a retired slot cannot be reused before the next extraction,
	// so clearing before writing keeps stale entities out of the sparse maps.
	slot_begin := time.tick_now()
	for removal in scene.removed {
		gpu_scene_clear_slot(gpu, removal)
	}
	for id in scene.added {
		gpu_scene_write_slot(gpu, scene, store, id)
	}
	for id in scene.updated {
		gpu_scene_write_slot(gpu, scene, store, id)
	}

	gpu_scene_mark_dirty(gpu, scene)
	gpu.frame_slot_update_ns = u64(time.duration_nanoseconds(time.tick_since(slot_begin)))

	// Everything downstream of the slot writes is a pure function of the live
	// slot set, the resource store and the asset tables. When none of those
	// moved this frame the per-slot passes can be reused verbatim.
	geometry_dirty := draw_groups_inputs_changed(gpu, scene, store)

	// 2. Dynamic: the chunk set the renderer received this frame.
	gpu_scene_update_chunks(gpu, scene)
	// 3. Frame state: cameras and the frame-global counters.
	gpu_scene_update_cameras(gpu, scene)
	gpu_scene_update_lights(gpu, scene)
	gpu_scene_update_particles(gpu, scene)
	counts_begin := time.tick_now()
	if geometry_dirty {
		gpu_scene_update_counts(gpu, scene, store)
	}
	gpu.frame_counts_ns = u64(time.duration_nanoseconds(time.tick_since(counts_begin)))

	// 4. Dynamic: instance ranges and (on integrated GPUs) the CPU
	// visibility bridge that fills the command buffers directly.
	if geometry_dirty {
		gpu_scene_sync_instance_capacity(gpu, scene)
	}
	bridge_begin := time.tick_now()
	gpu_scene_build_cpu_visibility(gpu, scene)
	gpu.frame_bridge_ns = u64(time.duration_nanoseconds(time.tick_since(bridge_begin)))

	// 5. Visibility: hierarchical culling counters. Must run after the counts /
	// chunk passes. Always runs: the frustum, not the change sets, decides.
	cull_begin := time.tick_now()
	gpu_scene_update_culling_stats(gpu, scene, store)
	gpu.frame_culling_stats_ns = u64(time.duration_nanoseconds(time.tick_since(cull_begin)))

	// 6. Commands: draw grouping, rebuilt after the slot counts and model pool.
	// Skipped whole on a scene / asset-static frame.
	if geometry_dirty {
		build_begin := time.tick_now()
		draw_group_set_build(&gpu.draw_groups, gpu, scene, store)

		// The GPU-facing table and per-slot mapping are built from the same
		// frame state the instance partition just read.
		draw_group_set_build_table(&gpu.draw_groups, gpu)
		gpu.frame_draw_batch_count = draw_group_set_batch_count(&gpu.draw_groups)
		gpu_scene_build_instance_groups(gpu, scene)
		gpu.frame_draw_group_build_ns = u64(time.duration_nanoseconds(time.tick_since(build_begin)))
		gpu.frame_draw_groups_cached = false
		draw_groups_cache_snapshot(gpu, store)
	} else {
		gpu.frame_draw_group_build_ns = 0
		gpu.frame_draw_groups_cached = true
	}
	gpu.frame_draw_group_count = u32(len(gpu.draw_groups.table))
	gpu.frame_draw_group_instance_slots = draw_group_table_instance_capacity(&gpu.draw_groups)

	// Per-(domain, pipeline) indirect-draw totals for FrameGlobalContext.
	gpu.frame_indirect_draw_traditional = draw_group_indirect_count(
		&gpu.draw_groups, .Geometry, .Traditional,
	)
	gpu.frame_indirect_draw_meshlet = draw_group_indirect_count(
		&gpu.draw_groups, .Geometry, .Mesh,
	)

	gpu.frame_idx = scene.frame_index
	// Rebuild the per-slot skin instance table after the slot writes resolve
	// their model ids. Playback state is per entity, so this runs every frame.
	gpu_skin_update(gpu, scene)
	return true
}

// gpu_scene_next_pow2 rounds `value` up to the next power of two.
@(private)
gpu_scene_next_pow2 :: proc(value: u32) -> u32 {
	if value <= 1 do return 1
	out: u32 = 1
	for out < value do out <<= 1
	return out
}

// alloc_has_command reports whether a mesh allocation owns a draw command on
// either pipeline (meshlet rows leave the traditional slot inactive).
@(private)
alloc_has_command :: proc(alloc: Gpu_Mesh_Allocation) -> bool {
	return alloc.active_types[PIPELINE_TRADITIONAL][0] != 0 ||
	       alloc.active_types[PIPELINE_MESHLET][0] != 0
}

// Re-assigns command instance ranges from `capacities` (one per model
// allocation), starting at `start_model`. Ranges are contiguous and
// non-overlapping, which the GPU culling path relies on. A caller appending one
// model passes its index and the current cursor so it does not rescan every
// prior model; a full resize passes the defaults. Grows the instance index
// buffer to the high-water mark and returns the new cursor.
gpu_scene_assign_instance_ranges :: proc(
	gpu: ^GPU_Scene,
	capacities: []u32,
	start_model: int = 0,
	start_cursor: u32 = 0,
) -> u32 {
	if !gpu_scene_is_valid(gpu) do return start_cursor
	cursor: u32 = start_cursor
	for i in start_model..<len(gpu.model_allocations.data) {
		capacity: u32 = ASSET_INSTANCE_CAPACITY
		if i < len(capacities) do capacity = capacities[i]
		if capacity == 0 {
			// Evicted model: leave the allocation dead and assign no range. The
			// cursor is not advanced, so its instance slots are reclaimed.
			gpu.model_allocations.data[i].max_instances = 0
			continue
		}
		gpu.model_allocations.data[i].max_instances = capacity

		alloc := &gpu.model_allocations.data[i]
		mesh_end := alloc.mesh_alloc_offset + alloc.mesh_alloc_count
		for mesh_index in int(alloc.mesh_alloc_offset)..<int(mesh_end) {
			if mesh_index >= len(gpu.mesh_allocations.data) do break
			mesh_alloc := &gpu.mesh_allocations.data[mesh_index]
			// Only allocations that own a command have an instance range.
			if !alloc_has_command(mesh_alloc^) do continue

			for pipeline in 0..<PIPELINE_COUNT {
				for mat_type in 0..<MATERIAL_RENDER_COUNT {
					mesh_alloc.instance_offsets[pipeline][mat_type] = cursor
				}
			}
			if int(mesh_alloc.descriptor_index) < len(gpu.draw_descriptors.data) &&
			   mesh_alloc.active_types[PIPELINE_MESHLET][0] == 0 {
				desc := &gpu.draw_descriptors.data[mesh_alloc.descriptor_index]
				desc.instance_offset = cursor
				desc.max_instances = capacity
			} else if int(mesh_alloc.descriptor_index) < len(gpu.meshlet_draw_descriptors) &&
			          mesh_alloc.active_types[PIPELINE_MESHLET][0] != 0 {
				desc := &gpu.meshlet_draw_descriptors[mesh_alloc.descriptor_index]
				desc.instance_offset = cursor
				desc.max_instances = capacity
				gpu_scene_mark_asset_dirty(gpu, .Global_Meshlet_Draw_Descriptor)
			}
			cursor += capacity
		}
	}

	// Grow the instance index buffer to the new high-water mark, doubling
	// so the growth is amortised.
	if len(gpu.instance_indices) < int(cursor) {
		new_capacity := max(len(gpu.instance_indices), int(INSTANCE_INDEX_INITIAL_CAPACITY))
		for new_capacity < int(cursor) do new_capacity *= 2
		old_len := len(gpu.instance_indices)
		resize(&gpu.instance_indices, new_capacity)
		for i in old_len..<new_capacity do gpu.instance_indices[i] = INVALID_INDEX
	}

	// The per-command instance ranges and the per-model capacities just
	// moved, so the allocation tables need a fresh upload on the next frame
	// even though their element count did not change.
	gpu_scene_mark_asset_dirty(gpu, .Global_Model_Allocation)
	gpu_scene_mark_asset_dirty(gpu, .Global_Indirect_Command_Descriptor)
	gpu_scene_mark_asset_dirty(gpu, .Global_Mesh_Allocation)
	gpu.instance_cursor = cursor
	return cursor
}

// Sizes every model's per-command instance range from the live instance count.
// The loader seeds ASSET_INSTANCE_CAPACITY slots; when a model outgrows it the
// ranges are re-assigned (power-of-two) and the instance buffer grows. Returns
// true when anything changed.
gpu_scene_sync_instance_capacity :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) -> bool {
	if !gpu_scene_is_valid(gpu) || !render_scene_is_valid(scene) do return false
	model_count := len(gpu.model_allocations.data)
	if model_count == 0 do return false

	// Persistent scratch (never shrinks) so the upload path does not allocate
	// per dirty frame.
	if len(gpu.capacity_counts) < model_count {
		resize(&gpu.capacity_counts, model_count)
		resize(&gpu.capacity_required, model_count)
	}
	counts := gpu.capacity_counts[:model_count]
	required := gpu.capacity_required[:model_count]
	for &c in counts do c = 0
	for &r in required do r = 0

	for instance in scene.instances {
		if .Live not_in instance.flags do continue
		model_id := u32(instance.gpu_model)
		if model_id == 0 || model_id == INVALID_INDEX do continue
		index := model_id - 1
		if int(index) >= model_count do continue
		counts[index] += 1
	}

	// Required capacity per model: power of two, at least the floor and
	// at most the hard ceiling.

	needs_resize := false
	for i in 0..<model_count {
		if gpu.model_allocations.data[i].max_instances == 0 {
			// Evicted allocation: no live range and no reason to grow.
			required[i] = 0
			continue
		}
		want := gpu_scene_next_pow2(max(counts[i], ASSET_INSTANCE_CAPACITY))
		if want > ASSET_INSTANCE_CAPACITY_MAX {
			want = ASSET_INSTANCE_CAPACITY_MAX
			if counts[i] > ASSET_INSTANCE_CAPACITY_MAX {
				log.warnf(
					"[BF_GPU] model %d needs %d instances; capping at %d (split it across chunks)",
					i, counts[i], ASSET_INSTANCE_CAPACITY_MAX,
				)
			}
		}
		required[i] = want
		if want > gpu.model_allocations.data[i].max_instances do needs_resize = true
	}
	if !needs_resize do return false

	cursor := gpu_scene_assign_instance_ranges(gpu, required)
	log.infof(
		"[BF_GPU] instance ranges re-sized: %d model(s), %d instance slot(s)",
		model_count, cursor,
	)
	return true
}

// Mirrors ProjectSpherePerspective from Occlusion.glsl: projected sphere
// footprint in pixels. Returns 0 (keep LOD0) for a sphere behind the near plane
// or a degenerate projection.
@(private)
cpu_screen_size_pixels :: proc(
	camera: ^Gpu_Camera,
	world_center: mth.Vec3,
	radius: f32,
	screen_w, screen_h: f32,
) -> f32 {
	if camera == nil || radius <= 0 || screen_w <= 0 || screen_h <= 0 do return 0

	view_center := mat4_transform_point(camera.view, world_center)
	if -view_center.z - radius < camera.params.x do return 0

	r2 := radius * radius
	cx0, cx1 := view_center.x, -view_center.z
	cy0, cy1 := view_center.y, -view_center.z
	dx := cx0 * cx0 + cx1 * cx1 - r2
	dy := cy0 * cy0 + cy1 * cy1 - r2
	// The sphere contains the camera axis; the projection is unbounded.
	if dx <= 0 || dy <= 0 do return 0
	dx = math.sqrt(dx)
	dy = math.sqrt(dy)

	minx_x := dx * cx0 - radius * cx1
	minx_y := radius * cx0 + dx * cx1
	maxx_x := dx * cx0 + radius * cx1
	maxx_y := dx * cx1 - radius * cx0
	miny_x := dy * cy0 - radius * cy1
	miny_y := radius * cy0 + dy * cy1
	maxy_x := dy * cy0 + radius * cy1
	maxy_y := dy * cy1 - radius * cy0
	if minx_y == 0 || maxx_y == 0 || miny_y == 0 || maxy_y == 0 do return 0

	p00 := abs(camera.proj_vulkan[0])
	p11 := abs(camera.proj_vulkan[5])
	u0 := (minx_x / minx_y * p00) * 0.5 + 0.5
	u1 := (maxx_x / maxx_y * p00) * 0.5 + 0.5
	v0 := (miny_x / miny_y * p11) * 0.5 + 0.5
	v1 := (maxy_x / maxy_y * p11) * 0.5 + 0.5

	size := max((u1 - u0) * screen_w, (v1 - v0) * screen_h)
	if size != size do return 0 // NaN guard
	return max(size, 0)
}

// Hashes the chunk layout the bridge walks (chunk id, first instance, count and
// flat list length). Extraction change sets cover entity-level edits.
@(private)
cpu_bridge_chunk_signature :: proc(scene: ^Render_Scene) -> u64 {
	hash: u64 = 14695981039346656037
	for chunk in scene.chunks {
		hash ~= u64(chunk.id)
		hash *= 1099511628211
		hash ~= u64(chunk.first_instance)
		hash *= 1099511628211
		hash ~= u64(chunk.instance_count)
		hash *= 1099511628211
	}
	hash ~= u64(len(scene.chunk_instances))
	hash *= 1099511628211
	return hash
}

@(private)
cpu_bridge_key :: proc(
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	main_camera: ^Gpu_Camera,
	screen_w, screen_h, lod_bias: f32,
	lod_count: u32,
	force_lod0: bool,
) -> Cpu_Bridge_Key {
	key := Cpu_Bridge_Key {
		screen_w             = screen_w,
		screen_h             = screen_h,
		lod_bias             = lod_bias,
		lod_count            = lod_count,
		force_lod0           = force_lod0,
		changes              = len(scene.added) + len(scene.updated) + len(scene.removed),
		transform_epoch      = scene.transform_epoch,
		instance_count       = len(scene.instances),
		chunk_count          = len(scene.chunks),
		chunk_instance_count = len(scene.chunk_instances),
		chunk_signature      = cpu_bridge_chunk_signature(scene),
		model_alloc_count    = len(gpu.model_allocations.data),
		mesh_alloc_count     = len(gpu.mesh_allocations.data),
		indirect_count       = len(gpu.indirect_commands),
		descriptor_count     = len(gpu.draw_descriptors.data),
		model_revision       = gpu.kind_revision[Gpu_Buffer_Kind.Global_Model_Allocation],
		mesh_revision        = gpu.kind_revision[Gpu_Buffer_Kind.Global_Mesh_Allocation],
		indirect_revision    = gpu.kind_revision[Gpu_Buffer_Kind.Global_Indirect_Command],
		descriptor_revision  = gpu.kind_revision[Gpu_Buffer_Kind.Global_Indirect_Command_Descriptor],
	}
	if main_camera != nil {
		key.camera_valid = true
		key.camera_view = main_camera.view
		key.camera_proj = main_camera.proj_vulkan
		key.near = main_camera.params.x
	}
	return key
}

// Grows the structural cache and zeroes new entries so a stale generation never
// matches the live one.
@(private)
cpu_bridge_structure_reserve :: proc(structure: ^Cpu_Bridge_Structure, slot_count: int) {
	if len(structure.slot_generation) < slot_count {
		old := len(structure.slot_generation)
		resize(&structure.slot_generation, slot_count)
		resize(&structure.slot_scale, slot_count)
		for i in old ..< slot_count {
			structure.slot_generation[i] = 0
			structure.slot_scale[i] = 0
		}
	}
	want := slot_count * CPU_BRIDGE_MESH_CAP
	if len(structure.mesh_world) < want {
		old := len(structure.mesh_world)
		resize(&structure.mesh_world, want)
		for i in old ..< want {
			structure.mesh_world[i] = {}
		}
	}
}

@(private)
CPU_BRIDGE_NOCACHE_INIT: bool
@(private)
CPU_BRIDGE_NOCACHE: bool

// A/B switch for the camera-motion structural cache.
// BF_GPU_CPU_BRIDGE_NOCACHE=1 recomputes world colliders / scales every frame.
@(private)
bridge_structure_cache_disabled :: proc() -> bool {
	if !CPU_BRIDGE_NOCACHE_INIT {
		CPU_BRIDGE_NOCACHE_INIT = true
		CPU_BRIDGE_NOCACHE = os.get_env_alloc("BF_GPU_CPU_BRIDGE_NOCACHE", context.temp_allocator) == "1"
	}
	return CPU_BRIDGE_NOCACHE
}

// gpu_scene_refresh_chunk_candidates rebuilds the per-frame candidate list from
// the host octree. Runs after gpu_scene_update so the chunk set and main camera
// are current. Falls back to direct dispatch when frustum culling is off, the
// main camera is missing, or the level is below the hierarchy threshold.
gpu_scene_refresh_chunk_candidates :: proc(gpu: ^GPU_Scene) {
	if gpu == nil do return
	gpu.frame_chunk_hierarchy = false
	gpu.frame_chunk_candidates = 0
	if gpu.cpu_visibility ||
	   !gpu.settings.frustum_culling ||
	   !chunk_hierarchy_env_enabled() ||
	   len(gpu.static_chunks) < CHUNK_HIERARCHY_MIN_CHUNKS ||
	   gpu.frame_active_camera == INVALID_INDEX ||
	   int(gpu.frame_active_camera) >= len(gpu.cameras.data) ||
	   !gpu.chunk_hierarchy.valid {
		return
	}
	camera := &gpu.cameras.data[int(gpu.frame_active_camera)]
	frustum := cpu_frustum_from_planes(camera.frustum)
	count := chunk_hierarchy_compact(&gpu.chunk_hierarchy, frustum, &gpu.chunk_candidates)
	gpu.frame_chunk_hierarchy = true
	gpu.frame_chunk_candidates = count
}

// gpu_cpu_claim_begin starts a new claim run. Slots are claimed by storing the
// run epoch, so the table never needs clearing; it only grows.
@(private = "file")
gpu_cpu_claim_begin :: proc(gpu: ^GPU_Scene, slot_count: int) {
	if gpu.cpu_claim.allocator.procedure == nil {
		gpu.cpu_claim = make([dynamic]u32, 0, slot_count, context.allocator)
	}
	gpu.cpu_claim_epoch += 1
	if gpu.cpu_claim_epoch == 0 {
		for &c in gpu.cpu_claim do c = 0
		gpu.cpu_claim_epoch = 1
	}
	if len(gpu.cpu_claim) < slot_count {
		old := len(gpu.cpu_claim)
		resize(&gpu.cpu_claim, slot_count)
		for i in old ..< len(gpu.cpu_claim) do gpu.cpu_claim[i] = 0
	}
}

// gpu_cpu_claim returns true the first time `slot` is seen in the current run.
@(private = "file")
gpu_cpu_claim :: #force_inline proc(gpu: ^GPU_Scene, slot: u32) -> bool {
	if int(slot) >= len(gpu.cpu_claim) do return true
	if gpu.cpu_claim[slot] == gpu.cpu_claim_epoch do return false
	gpu.cpu_claim[slot] = gpu.cpu_claim_epoch
	return true
}

// gpu_scene_build_cpu_visibility mirrors the GPU visibility + LOD selection on
// the CPU: chunk -> instance -> mesh, frustum-rejected per level, LOD from cooked
// target errors. Hi-Z is deliberately absent (no depth pyramid without readback).
@(private)
gpu_scene_build_cpu_visibility :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	if !gpu.cpu_visibility {
		// Force a rebuild when the bridge is selected again (the GPU path may
		// have written different contents meanwhile).
		gpu.cpu_bridge_cache.valid = false
		gpu.cpu_bridge_stats = {}
		return
	}
	if len(gpu.indirect_commands) == 0 {
		gpu.cpu_bridge_stats = {}
		return
	}

	// Multi-cell membership lists an instance in every cell its AABB overlaps;
	// the claim keeps the bridge from emitting it once per cell.
	gpu_cpu_claim_begin(gpu, len(scene.instances))

	// Cull against the camera the geometry is rendered with (active), matching
	// Traditional.vert and the Hi-Z linearize.
	active_camera: ^Gpu_Camera = nil
	if gpu.frame_active_camera != INVALID_INDEX && int(gpu.frame_active_camera) < len(gpu.cameras.data) {
		active_camera = &gpu.cameras.data[gpu.frame_active_camera]
	}
	use_frustum := active_camera != nil
	planes: [6]mth.Vec4
	if use_frustum do planes = active_camera.frustum
	frustum := cpu_frustum_from_planes(planes)

	// The GPU selector uses the internal render extent, not the swapchain.
	screen_w := f32(1)
	screen_h := f32(1)
	if extent := vulkan_traditional_render_extent(); extent.width > 0 && extent.height > 0 {
		screen_w = f32(extent.width)
		screen_h = f32(extent.height)
	} else {
		screen_w = MODULE_STATE_VALUE.frame_ctx.frame_ctx.screen_width
		screen_h = MODULE_STATE_VALUE.frame_ctx.frame_ctx.screen_height
		if screen_w <= 0 do screen_w = 1920
		if screen_h <= 0 do screen_h = 1080
	}

	force_lod0 := force_lod0_enabled()
	lod_count_setting := lod_select_threshold_count(gpu.settings.lod_count)

	// Static-camera cache: if nothing the bridge reads moved, keep the previous
	// instance list / command counts; the upload path then skips the copy too.
	key := cpu_bridge_key(
		gpu, scene, active_camera,
		screen_w, screen_h, gpu.settings.lod_bias,
		lod_count_setting, force_lod0,
	)
	if gpu.cpu_bridge_cache.valid && gpu.cpu_bridge_cache.key == key {
		gpu.cpu_bridge_stats.cached = true
		return
	}

	// Camera-only motion keeps the cached world colliders / scales; any scene
	// change, chunk-layout change or asset revision bumps the generation.
	structure := &gpu.cpu_bridge_structure
	data := Cpu_Bridge_Data_Key {
		changes              = key.changes,
		transform_epoch      = key.transform_epoch,
		instance_count       = key.instance_count,
		chunk_count          = key.chunk_count,
		chunk_instance_count = key.chunk_instance_count,
		chunk_signature      = key.chunk_signature,
		model_alloc_count    = key.model_alloc_count,
		mesh_alloc_count     = key.mesh_alloc_count,
		indirect_count       = key.indirect_count,
		descriptor_count     = key.descriptor_count,
		model_revision       = key.model_revision,
		mesh_revision        = key.mesh_revision,
		indirect_revision    = key.indirect_revision,
		descriptor_revision  = key.descriptor_revision,
	}
	if !structure.data_valid || structure.data != data || bridge_structure_cache_disabled() {
		structure.generation += 1
		structure.data = data
		structure.data_valid = true
	}
	cpu_bridge_structure_reserve(structure, len(scene.instances))

	if len(gpu.instance_indices) < INSTANCE_INDEX_INITIAL_CAPACITY {
		resize(&gpu.instance_indices, INSTANCE_INDEX_INITIAL_CAPACITY)
	}
	for i in 0 ..< len(gpu.instance_indices) {
		gpu.instance_indices[i] = INVALID_INDEX
	}
	for &cmd in gpu.indirect_commands do cmd.instance_count = 0
	gpu.cpu_bridge_stats = {}

	// Persistent per-command counters (never shrink) so a rebuild does not
	// allocate on the visibility hot path.
	cmd_count := len(gpu.indirect_commands)
	if len(gpu.cpu_visibility_counts) < cmd_count {
		resize(&gpu.cpu_visibility_counts, cmd_count)
	}
	counts := gpu.cpu_visibility_counts[:cmd_count]
	for &c in counts do c = 0

	overflow_reported := false
	draw_count: u32 = 0

	// Walk the extracted chunk list; a failing chunk rejects its subtree. With no
	// chunk table (tests / synthetic scenes) use one implicit chunk over the pool.
	chunked := len(scene.chunks) > 0
	chunk_count := len(scene.chunks)
	if chunk_count == 0 do chunk_count = 1

	for chunk_i in 0 ..< chunk_count {
		first := 0
		count := len(scene.instances)
		if chunked {
			chunk := scene.chunks[chunk_i]
			chunk_bounds := aabb_to_culling_bounds(chunk.bounds)
			// chunk.bounds already covers any member that crosses the cell, so the
			// coarse test is authoritative for every chunk.
			if use_frustum &&
			   sphere_outside_frustum_cpu(chunk_bounds.centre, chunk_bounds.radius, frustum) {
				gpu.cpu_bridge_stats.chunks_culled += 1
				continue
			}
			first = int(chunk.first_instance)
			count = int(chunk.instance_count)
			if first > len(scene.chunk_instances) do first = len(scene.chunk_instances)
			if first + count > len(scene.chunk_instances) do count = len(scene.chunk_instances) - first
		}
		gpu.cpu_bridge_stats.chunks_visible += 1

		for slot_idx in first ..< first + count {
			slot := slot_idx
			if chunked do slot = int(scene.chunk_instances[slot_idx])
			if slot < 0 || slot >= len(scene.instances) || slot >= len(gpu.culling) do continue
			if !gpu_cpu_claim(gpu, u32(slot)) do continue

			instance := scene.instances[slot]
			if .Live not_in instance.flags || .Pending_Asset in instance.flags do continue
			model_id := u32(instance.gpu_model)
			if model_id == 0 || model_id == INVALID_INDEX do continue

			alloc_index := model_id - 1
			if int(alloc_index) >= len(gpu.model_allocations.data) do continue
			model_alloc := gpu.model_allocations.data[alloc_index]
			if model_alloc.mesh_alloc_count < ASSET_LOD_SLOTS do continue

			instance_bounds := gpu.culling[slot].bounds
			if use_frustum && sphere_outside_frustum_cpu(instance_bounds.centre, instance_bounds.radius, frustum) {
				gpu.cpu_bridge_stats.instances_culled += 1
				continue
			}
			gpu.cpu_bridge_stats.instances_visible += 1
			instance_inside := use_frustum && sphere_inside_frustum_cpu(instance_bounds.centre, instance_bounds.radius, frustum)

			mesh_count := model_alloc.mesh_alloc_count / ASSET_LOD_SLOTS
			available := (len(gpu.mesh_allocations.data) - int(model_alloc.mesh_alloc_offset)) / int(ASSET_LOD_SLOTS)
			if available <= 0 do continue
			if mesh_count > u32(available) do mesh_count = u32(available)

			transform := gpu.transforms.data[slot].transform
			// A proxy-mode model skips its mesh draws; the proxy pass covers it.
			if instance_proxy_mode(gpu, model_id, model_alloc, transform) != 0 do continue
			// Column lengths are the model-space -> world-space scale, cached by
			// generation so a camera-only rebuild skips the square roots.
			instance_scale := f32(1)
			slot_i := int(slot)
			scale_cached := slot_i < len(structure.slot_generation) &&
			                structure.slot_generation[slot_i] == structure.generation
			if scale_cached {
				instance_scale = structure.slot_scale[slot_i]
			} else {
				sx := math.sqrt(transform[0] * transform[0] + transform[1] * transform[1] + transform[2] * transform[2])
				sy := math.sqrt(transform[4] * transform[4] + transform[5] * transform[5] + transform[6] * transform[6])
				sz := math.sqrt(transform[8] * transform[8] + transform[9] * transform[9] + transform[10] * transform[10])
				instance_scale = max(sx, max(sy, sz))
				if slot_i < len(structure.slot_generation) {
					structure.slot_generation[slot_i] = structure.generation
					structure.slot_scale[slot_i] = instance_scale
				}
			}

			collider_base := int(model_alloc.mesh_alloc_offset) / int(ASSET_LOD_SLOTS)
			lod_count := lod_count_setting
			if model_alloc.lod_count > 0 && model_alloc.lod_count < lod_count do lod_count = model_alloc.lod_count
			if lod_count == 0 do lod_count = 1

			for mesh_i in 0 ..< mesh_count {
				mesh_slot := int(model_alloc.mesh_alloc_offset) + int(mesh_i) * int(ASSET_LOD_SLOTS)
				if mesh_slot + int(ASSET_LOD_SLOTS) > len(gpu.mesh_allocations.data) do break

				// Per-mesh collider in world space, matching TransformSphere in
				// CullingMath.glsl. It depends only on the instance transform, so a
				// camera-only rebuild reuses it. Falls back to the instance bounds.
				world_center := instance_bounds.centre
				world_radius := instance_bounds.radius
				lod_local_radius := world_radius
				has_collider := false
				collider_index := collider_base + int(mesh_i)
				if collider_index < len(gpu.mesh_colliders) {
					local := gpu.mesh_colliders[collider_index]
					lod_local_radius = local.radius
					cache_index := slot_i * CPU_BRIDGE_MESH_CAP + int(mesh_i)
					cacheable := int(mesh_i) < CPU_BRIDGE_MESH_CAP && cache_index < len(structure.mesh_world)
					if cacheable && structure.mesh_world[cache_index].generation == structure.generation {
						world_center = structure.mesh_world[cache_index].center
						world_radius = structure.mesh_world[cache_index].radius
					} else {
						world_center = mat4_transform_point(transform, local.center)
						world_radius = local.radius * instance_scale
						if cacheable {
							structure.mesh_world[cache_index] = Cpu_Mesh_World {
								center     = world_center,
								radius     = world_radius,
								generation = structure.generation,
							}
						}
					}
					has_collider = true
				}

				// A fully-inside instance cannot have a mesh culled by the frustum,
				// so skip the per-mesh plane tests.
				if use_frustum && !instance_inside && has_collider && sphere_outside_frustum_cpu(world_center, world_radius, frustum) {
					gpu.cpu_bridge_stats.meshes_culled += 1
					continue
				}

				camera_distance := f32(0)
				if active_camera != nil {
					dx := world_center.x - active_camera.eye.x
					dy := world_center.y - active_camera.eye.y
					dz := world_center.z - active_camera.eye.z
					camera_distance = math.sqrt(dx * dx + dy * dy + dz * dz)
				}
				// Per-asset distance cull, matching GeometryMeshCulling.comp.
				if model_alloc.cull_distance > 0 && camera_distance > model_alloc.cull_distance {
					gpu.cpu_bridge_stats.meshes_culled += 1
					continue
				}
				gpu.cpu_bridge_stats.meshes_visible += 1

				lod: u32 = 0
				if !force_lod0 && lod_count > 1 {
					if model_alloc.lod_override != Core.ASSET_LOD_AUTO {
						lod = min(model_alloc.lod_override, lod_count - 1)
					} else if model_alloc.lod_distance[0] > 0 {
						lod = lod_count - 1
						for l in 0 ..< int(lod_count) {
							if camera_distance <= model_alloc.lod_distance[l] {
								lod = u32(l)
								break
							}
						}
					} else {
						screen_size := cpu_screen_size_pixels(active_camera, world_center, world_radius, screen_w, screen_h)
						errors: [ASSET_LOD_SLOTS]f32
						if mesh_slot + int(ASSET_LOD_SLOTS) <= len(gpu.mesh_lod_errors) {
							errors = gpu.mesh_lod_errors[mesh_slot]
						}
						lod = lod_select_from_screen_error(
							errors[:],
							screen_size,
							lod_local_radius,
							gpu.settings.lod_bias + model_alloc.lod_bias,
							lod_count,
						)
					}
				}

				// Walk down to the nearest baked LOD so a mesh with fewer cooked
				// levels than the model maximum is not dropped.
				resolved: ^Gpu_Mesh_Allocation = nil
				lod_try := lod
				for {
					alloc := &gpu.mesh_allocations.data[mesh_slot + int(lod_try)]
					if alloc.active_types[PIPELINE_TRADITIONAL][0] == 1 {
						resolved = alloc
						break
					}
					if lod_try == 0 do break
					lod_try -= 1
				}
				if resolved == nil do continue

				cmd_index := resolved.indirect_indices[PIPELINE_TRADITIONAL][0]
				instance_offset := resolved.instance_offsets[PIPELINE_TRADITIONAL][0]
				if int(cmd_index) >= len(gpu.indirect_commands) do continue

				capacity := model_alloc.max_instances
				if int(resolved.descriptor_index) < len(gpu.draw_descriptors.data) {
					capacity = gpu.draw_descriptors.data[resolved.descriptor_index].max_instances
				}
				if counts[cmd_index] >= capacity {
					if !overflow_reported {
						log.warnf(
							"[BF_GPU] instance range for model %d is full (%d slots); extra instances are dropped",
							alloc_index, capacity,
						)
						overflow_reported = true
					}
					continue
				}

				write_slot := int(instance_offset) + int(counts[cmd_index])
				if write_slot >= len(gpu.instance_indices) do continue
				gpu.instance_indices[write_slot] = u32(instance.entity.ix)
				counts[cmd_index] += 1
				if cmd_index + 1 > draw_count do draw_count = cmd_index + 1
			}
		}
	}

	for count, i in counts {
		if count > 0 do gpu.indirect_commands[i].instance_count = count
	}
	gpu.frame_traditional_draw_count = draw_count
	gpu.cpu_bridge_cache = Cpu_Bridge_Cache{valid = true, key = key}
}

// Maps each drawable Render_Scene slot to its draw group. The partition build
// already gathered the drawable slots into one contiguous per-group list, so
// inverting it here is a single pass instead of re-resolving every slot's
// model, LOD and command.
@(private)
gpu_scene_build_instance_groups :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	if !gpu_scene_is_valid(gpu) || !render_scene_is_valid(scene) do return

	slot_count := len(scene.instances)
	if len(gpu.instance_groups) != slot_count do resize(&gpu.instance_groups, slot_count)
	for &group in gpu.instance_groups do group = INVALID_INDEX
	gpu.frame_instance_group_count = 0

	set := &gpu.draw_groups
	for &group in set.groups {
		first := int(group.instance_offset)
		last := first + int(group.instance_count)
		if last > len(set.instances) do last = len(set.instances)
		for i in first ..< last {
			slot := int(set.instances[i])
			if slot >= slot_count do continue
			gpu.instance_groups[slot] = group.group_index
			gpu.frame_instance_group_count += 1
		}
	}
}

// gpu_scene_mark_dirty turns Render_Scene's change sets into Vulkan upload
// cursors: slot-parallel buffers get a slot mark, sparse maps an entity mark.
//
// The change sets are disjoint: the sweep produces removals after merge, and
// acquire only reuses slots freed by previous frames. Removals are processed
// last so a removal mark always wins without needing per-frame suppression maps.
@(private)
gpu_scene_mark_dirty :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	_ = gpu
	if len(scene.added) == 0 && len(scene.updated) == 0 && len(scene.removed) == 0 do return

	for id in scene.added {
		slot := render_instance_index(id)
		vulkan_mark_slot_dirty(.Transform_Pool, slot)
		vulkan_mark_slot_dirty(.Model_Pool, slot)
		vulkan_mark_slot_dirty(.Transform_Model_Link, slot)
	}
	for id in scene.updated {
		slot := render_instance_index(id)
		vulkan_mark_slot_dirty(.Transform_Pool, slot)
		vulkan_mark_slot_dirty(.Model_Pool, slot)
		vulkan_mark_slot_dirty(.Transform_Model_Link, slot)
	}
	for removal in scene.removed {
		slot := render_instance_index(removal.instance)
		entity := u32(removal.entity.ix)
		vulkan_mark_slot_dirty(.Transform_Pool, slot)
		vulkan_mark_slot_dirty(.Model_Pool, slot)
		vulkan_mark_slot_dirty(.Transform_Model_Link, slot)
		vulkan_mark_entity_dirty(.Transform_Sparse_Map, entity)
		vulkan_mark_entity_dirty(.Model_Sparse_Map, entity)
	}
	for id in scene.added {
		slot := render_instance_index(id)
		entity := u32(scene.instances[slot].entity.ix)
		vulkan_mark_entity_dirty(.Transform_Sparse_Map, entity)
		vulkan_mark_entity_dirty(.Model_Sparse_Map, entity)
	}
	for id in scene.updated {
		slot := render_instance_index(id)
		entity := u32(scene.instances[slot].entity.ix)
		vulkan_mark_entity_dirty(.Transform_Sparse_Map, entity)
		vulkan_mark_entity_dirty(.Model_Sparse_Map, entity)
	}
}

// Grows every slot-parallel pool so that `slots` entries exist. New entries
// start out empty (model_index == INVALID_INDEX) so the shaders skip them.
gpu_scene_reserve :: proc(gpu: ^GPU_Scene, slots: int) {
	for len(gpu.transforms.data) < slots {
		append(&gpu.transforms.data, Gpu_Transform_Component{})
	}
	for len(gpu.models.data) < slots {
		append(&gpu.models.data, gpu_model_component_empty())
	}
	for len(gpu.culling) < slots {
		append(&gpu.culling, GPU_Culling_Instance{})
	}
	for len(gpu.transform_model_links) < slots {
		append(&gpu.transform_model_links, Gpu_Transform_Model_Link{})
	}
	gpu.transforms.dense_used = u32(slots)
	gpu.models.dense_used = u32(slots)
}

@(private = "file")
gpu_model_component_empty :: proc() -> Gpu_Model_Component {
	return Gpu_Model_Component {
		entity_index = INVALID_INDEX,
		model_index = INVALID_INDEX,
		flags = 0,
		material_offset = INVALID_INDEX,
		pipeline_offset = 0,
	}
}

@(private = "file")
gpu_scene_write_slot :: proc(
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
	id: Render_Instance_ID,
) {
	slot := render_instance_index(id)
	if int(slot) >= len(scene.instances) || int(slot) >= len(gpu.culling) do return

	instance := scene.instances[slot]
	if .Live not_in instance.flags do return

	transform := scene.transforms[slot]
	spatial := scene.spatial[slot]
	entity_index := u32(instance.entity.ix)
	packed := gpu_pack_instance_flags(instance.flags)

	// The culling shaders index the material / pipeline lookup tables by
	// `materialOffset + meshIndex`; a model's meshes are contiguous, so the
	// first mesh id is the lookup base for every mesh slot.
	lookup_base: u32 = INVALID_INDEX
	if model := gpu_model_get(store, instance.gpu_model); model != nil {
		lookup_base = model.meshes_offset
	}

	gpu.transforms.data[slot] = Gpu_Transform_Component {
		transform    = transform.world,
		// Inverse-transpose of the upper-left 3x3, derived on demand.
		transform_it = mat4_from_mat3(mat3_normal_from_mat4(transform.world)),
	}
	gpu.models.data[slot] = Gpu_Model_Component {
		entity_index    = entity_index,
		model_index     = u32(instance.gpu_model),
		flags           = packed,
		material_offset = lookup_base,
		pipeline_offset = lookup_base,
	}
	gpu.culling[slot] = GPU_Culling_Instance {
		instance = slot,
		bounds   = aabb_to_culling_bounds(spatial.bounds),
		lod      = spatial.lod,
		result   = .Unknown,
		flags    = packed,
	}
	gpu.transform_model_links[slot] = Gpu_Transform_Model_Link {
		entity_index      = entity_index,
		model_dense_index = slot,
	}

	sparse_map_assign(&gpu.sparse.transforms, entity_index, slot)
	sparse_map_assign(&gpu.sparse.models, entity_index, slot)
}

@(private = "file")
gpu_scene_clear_slot :: proc(gpu: ^GPU_Scene, removal: Render_Removal) {
	slot := render_instance_index(removal.instance)
	if int(slot) >= len(gpu.culling) do return
	entity_index := u32(removal.entity.ix)

	gpu.transforms.data[slot] = {}
	gpu.models.data[slot] = gpu_model_component_empty()
	gpu.culling[slot] = {}
	if int(slot) < len(gpu.transform_model_links) {
		gpu.transform_model_links[slot] = Gpu_Transform_Model_Link {
			entity_index      = INVALID_INDEX,
			model_dense_index = INVALID_INDEX,
		}
	}

	sparse_map_release(&gpu.sparse.transforms, entity_index, slot)
	sparse_map_release(&gpu.sparse.models, entity_index, slot)

	if int(entity_index) < len(gpu.skin_instance_sparse) {
		gpu.skin_instance_sparse[entity_index] = INVALID_INDEX
	}
	if int(entity_index) < len(gpu.entity_skin_model) {
		gpu.entity_skin_model[entity_index] = Gpu_SKIN_MODEL_ROOT
	}
	if gpu.skin_playbacks != nil do delete_key(&gpu.skin_playbacks, entity_index)
	if gpu.anim_state_cpu != nil do delete_key(&gpu.anim_state_cpu, entity_index)
}

// The chunk set the renderer received this frame, mirrored into the GPU
// static-chunk buffer. `chunk_instances` is the flattened per-chunk slot list.
@(private = "file")
gpu_chunk_layout_signature :: proc(scene: ^Render_Scene) -> u64 {
	hash: u64 = 14695981039346656037
	for chunk in scene.chunks {
		hash ~= u64(chunk.id); hash *= 1099511628211
		hash ~= u64(chunk.first_instance); hash *= 1099511628211
		hash ~= u64(chunk.instance_count); hash *= 1099511628211
		hash ~= u64(transmute(u8)chunk.flags); hash *= 1099511628211
		// Oversized-instance fallback expands a cell's bounds without changing its
		// instance list, so the bounds are part of the layout too.
		hash ~= u64(transmute(u32)chunk.bounds.min.x); hash *= 1099511628211
		hash ~= u64(transmute(u32)chunk.bounds.min.y); hash *= 1099511628211
		hash ~= u64(transmute(u32)chunk.bounds.min.z); hash *= 1099511628211
		hash ~= u64(transmute(u32)chunk.bounds.max.x); hash *= 1099511628211
		hash ~= u64(transmute(u32)chunk.bounds.max.y); hash *= 1099511628211
		hash ~= u64(transmute(u32)chunk.bounds.max.z); hash *= 1099511628211
	}
	hash ~= u64(len(scene.chunk_instances)); hash *= 1099511628211
	for slot in scene.chunk_instances {
		hash ~= u64(slot); hash *= 1099511628211
	}
	return hash
}

@(private = "file")
gpu_static_chunk_equal :: proc(a, b: Gpu_Static_Chunk) -> bool {
	return a.min_bounds == b.min_bounds &&
	       a.max_bounds == b.max_bounds &&
	       a.first_entity_index == b.first_entity_index &&
	       a.entity_count == b.entity_count
}

@(private = "file")
gpu_scene_update_chunks :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	signature := gpu_chunk_layout_signature(scene)
	if gpu.chunk_layout_signature == signature do return
	gpu.chunk_layout_signature = signature

	// Build the new mirror in scratch, then diff it against the previous frame.
	next_chunks := &gpu.chunk_mirror_scratch
	next_instances := &gpu.chunk_instances_scratch
	clear(next_chunks)
	clear(next_instances)
	for slot in scene.chunk_instances {
		append(next_instances, slot)
	}
	for chunk in scene.chunks {
		first := chunk.first_instance
		append(next_chunks, Gpu_Static_Chunk {
			min_bounds         = chunk.bounds.min,
			first_entity_index = first,
			max_bounds         = chunk.bounds.max,
			entity_count       = chunk.instance_count,
		})
	}

	// Static chunk rows: mark only the rows that changed. The buffer is small,
	// but this keeps a one-chunk edit from touching every row.
	old_chunks := gpu.static_chunks[:]
	new_chunks := next_chunks[:]
	row_count := max(len(old_chunks), len(new_chunks))
	for i in 0 ..< row_count {
		if i >= len(old_chunks) || i >= len(new_chunks) ||
		   !gpu_static_chunk_equal(old_chunks[i], new_chunks[i]) {
			if i < len(new_chunks) {
				vulkan_mark_range_dirty(.Static_Chunk_Data, u32(i), u32(i + 1))
			}
		}
	}

	// Instance list: offsets shift when a chunk count changes, so mark from the
	// first differing element to the end. A tail-only edit uploads only the tail.
	old_instances := gpu.chunk_instances[:]
	new_instances := next_instances[:]
	limit := min(len(old_instances), len(new_instances))
	first_diff := 0
	for first_diff < limit && old_instances[first_diff] == new_instances[first_diff] {
		first_diff += 1
	}
	if first_diff < len(old_instances) || len(old_instances) != len(new_instances) {
		if len(new_instances) > first_diff {
			vulkan_mark_range_dirty(
				.Static_Chunk_Instance_Index,
				u32(first_diff),
				u32(len(new_instances)),
			)
		}
	}

	gpu.static_chunks, gpu.chunk_mirror_scratch = gpu.chunk_mirror_scratch, gpu.static_chunks
	gpu.chunk_instances, gpu.chunk_instances_scratch = gpu.chunk_instances_scratch, gpu.chunk_instances
	gpu.frame_static_chunk_count = u32(len(gpu.static_chunks))

	// The octree depends only on the chunk AABBs, which move only with this
	// layout, so it is rebuilt here instead of every frame.
	chunk_hierarchy_build(&gpu.chunk_hierarchy, gpu.static_chunks[:])
}

// Mirrors the four-level hierarchy on the CPU so the per-frame counters stay
// total before the GPU chain runs. Must run after update_counts / update_chunks
// so the dense pools and static-chunk list reflect this frame's Render_Scene.
gpu_scene_update_culling_stats :: proc(
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
) {
	if gpu == nil || scene == nil do return

	// Use the exact active-camera entry the render and FrameGlobalContext use.
	active_camera: ^Gpu_Camera = nil
	if gpu.frame_active_camera != INVALID_INDEX &&
	   int(gpu.frame_active_camera) < len(gpu.cameras.data) {
		active_camera = &gpu.cameras.data[gpu.frame_active_camera]
	}
	if active_camera == nil {
		// No camera: report all-zero counters rather than stale values.
		gpu.frame_culling = CULLING_STATS_DEFAULT
		return
	}

	culling_stats_evaluate(
		&gpu.frame_culling,
		gpu,
		scene,
		store,
		active_camera.frustum,
		gpu.settings.mesh_shaders,
	)
}

@(private = "file")
CULLING_FROZEN_CAMERA: Gpu_Camera
@(private = "file")
CULLING_FROZEN_CAMERA_VALID: bool

@(private = "file")
gpu_scene_update_cameras :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	clear(&gpu.cameras.data)
	sparse_map_clear(&gpu.sparse.cameras)

	for camera, index in scene.cameras {
		append(&gpu.cameras.data, gpu_camera_from_render_camera(camera))
		sparse_map_assign(&gpu.sparse.cameras, u32(camera.entity.ix), u32(index))
	}
	gpu.cameras.dense_used = u32(len(gpu.cameras.data))
	gpu.frame_main_camera = scene.main_camera
	gpu.frame_active_camera = scene.active_camera
	gpu.frame_main_camera_entity = u32(scene.main_camera_entity.ix)
	gpu.frame_active_camera_entity = u32(scene.active_camera_entity.ix)

	// CullingBounds freeze: append a synthetic camera holding the matrices
	// captured when the freeze started, and point the culling passes at it. The
	// shading pass keeps resolving activeCameraEntity, so the view camera is free
	// to move while the culled set stays fixed to the frozen frustum.
	gpu.frame_cull_camera_entity = gpu.frame_active_camera_entity
	if renderer_get_culling_debug_frozen() {
		if !CULLING_FROZEN_CAMERA_VALID &&
		   scene.active_camera != INVALID_INDEX &&
		   int(scene.active_camera) < len(gpu.cameras.data) {
			CULLING_FROZEN_CAMERA = gpu.cameras.data[scene.active_camera]
			CULLING_FROZEN_CAMERA_VALID = true
		}
		if CULLING_FROZEN_CAMERA_VALID {
			// Pick an entity id one past every real camera entity, so it never
			// collides with a live camera and stays stable across frozen frames
			// (sparse_map_clear keeps the array length, so using len() would grow
			// the map every frame).
			max_entity: u32 = 0
			for camera in scene.cameras {
				max_entity = max(max_entity, u32(camera.entity.ix))
			}
			entity := max_entity + 1
			dense := u32(len(gpu.cameras.data))
			append(&gpu.cameras.data, CULLING_FROZEN_CAMERA)
			sparse_map_assign(&gpu.sparse.cameras, entity, dense)
			gpu.cameras.dense_used = u32(len(gpu.cameras.data))
			gpu.frame_cull_camera_entity = entity
		}
	} else {
		CULLING_FROZEN_CAMERA_VALID = false
	}
}

@(private = "file")
gpu_camera_from_render_camera :: proc(camera: Render_Camera) -> Gpu_Camera {
	out: Gpu_Camera
	out.view = camera.view
	out.proj_vulkan = mat4_y_flip(camera.projection_matrix)
	out.view_proj_vulkan = mat4_mul(out.proj_vulkan, camera.view)

	if inverse, ok := mat4_affine_inverse(camera.view); ok {
		out.view_inv = inverse
		out.eye = mth.Vec4{inverse[12], inverse[13], inverse[14], 1}
	}
	if inv, ok := mat4_inverse(out.proj_vulkan); ok do out.proj_vulkan_inv = inv
	if inv, ok := mat4_inverse(out.view_proj_vulkan); ok do out.view_proj_vulkan_inv = inv
	out.params = mth.Vec4{camera.near_plane, camera.far_plane, 0, 0}
	out.frustum = frustum_planes_from_view_proj(camera.view_projection_matrix)
	return out
}

// Rebuilds the Forward+ light pools from Render_Scene.lights. The pools are
// frame state: a whole-pool rebuild is cheaper than dirty tracking.
@(private = "file")
gpu_scene_update_lights :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	clear(&gpu.directional_lights)
	clear(&gpu.point_lights)
	clear(&gpu.spot_lights)
	clear(&gpu.light_sparse_map)

	for light in scene.lights {
		cast_flag := u32(0)
		if light.casts_shadow do cast_flag = GPU_LIGHT_FLAG_CAST_SHADOW

		switch light.type {
		case .Directional:
			index := u32(len(gpu.directional_lights))
			append(
				&gpu.directional_lights,
				Gpu_Directional_Light {
					// The shading path expects the surface-to-light vector.
					direction_intensity = mth.Vec4{-light.world_direction[0], -light.world_direction[1], -light.world_direction[2], light.intensity},
					colour = mth.Vec4{light.colour[0], light.colour[1], light.colour[2], 0},
					flags = {light.shadow_map_index, cast_flag, 0, 0},
				},
			)
			light_sparse_assign(&gpu.light_sparse_map, u32(light.entity.ix), gpu_light_ref_pack(.Directional, index))
		case .Point:
			index := u32(len(gpu.point_lights))
			append(
				&gpu.point_lights,
				Gpu_Point_Light {
					position_radius = mth.Vec4{light.world_position[0], light.world_position[1], light.world_position[2], light.range},
					colour_intensity = mth.Vec4{light.colour[0], light.colour[1], light.colour[2], light.intensity},
					flags = {INVALID_INDEX, cast_flag, 0, 0},
				},
			)
			light_sparse_assign(&gpu.light_sparse_map, u32(light.entity.ix), gpu_light_ref_pack(.Point, index))
		case .Spot:
			index := u32(len(gpu.spot_lights))
			append(
				&gpu.spot_lights,
				Gpu_Spot_Light {
					position_radius = mth.Vec4{light.world_position[0], light.world_position[1], light.world_position[2], light.range},
					direction_cos_outer = mth.Vec4{light.world_direction[0], light.world_direction[1], light.world_direction[2], math.cos(light.outer_cone)},
					colour_intensity = mth.Vec4{light.colour[0], light.colour[1], light.colour[2], light.intensity},
					cone_params = mth.Vec4{math.cos(light.inner_cone), 2.0, 0.0, f32(cast_flag)},
				},
			)
			light_sparse_assign(&gpu.light_sparse_map, u32(light.entity.ix), gpu_light_ref_pack(.Spot, index))
		case .Area:
			// No Forward+ representation yet.
		}
	}

	gpu.frame_direction_light_count = u32(len(gpu.directional_lights))
	gpu.frame_point_light_count = u32(len(gpu.point_lights))
	gpu.frame_spot_light_count = u32(len(gpu.spot_lights))
}

// forward_plus_cluster_range returns the view-space depth bounds for the
// Forward+ cluster grid. The near bound keeps the requested 0.1 unless the
// camera clips closer, and the far bound is capped to the farthest distance any
// point/spot light can illuminate from the active camera:
//
//     max over lights of (|light position - eye| + range)
//
// A surface beyond that distance cannot be within any light's range, so ending
// the log partition there keeps its slices concentrated where lights exist
// instead of stretching every slice toward the camera far plane. With no lights
// (or no active camera) the camera far plane is returned unchanged.
forward_plus_cluster_range :: proc(gpu: ^GPU_Scene) -> (near_z, far_z: f32) {
	near_z = FORWARD_PLUS_CLUSTER_NEAR
	far_z = 0
	if gpu == nil do return
	cam_index := int(gpu.frame_active_camera)
	if gpu.frame_active_camera == INVALID_INDEX || cam_index >= len(gpu.cameras.data) do return

	cam := &gpu.cameras.data[cam_index]
	camera_near := cam.params[0]
	camera_far := cam.params[1]
	near_z = clamp(min(camera_near, FORWARD_PLUS_CLUSTER_NEAR), f32(1e-4), FORWARD_PLUS_CLUSTER_NEAR)
	far_z = camera_far
	if far_z <= near_z do return

	eye := mth.Vec3{cam.eye[0], cam.eye[1], cam.eye[2]}
	reach: f32 = 0
	for &light in gpu.point_lights {
		pos := mth.Vec3{light.position_radius[0], light.position_radius[1], light.position_radius[2]}
		reach = max(reach, mth.vec3_len(mth.vec3_sub(pos, eye)) + light.position_radius[3])
	}
	for &light in gpu.spot_lights {
		pos := mth.Vec3{light.position_radius[0], light.position_radius[1], light.position_radius[2]}
		reach = max(reach, mth.vec3_len(mth.vec3_sub(pos, eye)) + light.position_radius[3])
	}
	if reach > near_z {
		far_z = min(camera_far, reach)
	}
	return
}

// Rebuilds the particle emitter pool from Render_Scene.particles. Quality scales
// the authored per-emitter cap; the budget clamp happens in the shader's atomic
// append, so emitters never need a host-side share of the budget.
@(private = "file")
gpu_scene_update_particles :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	clear(&gpu.particle_emitters)
	if !gpu.settings.particles_enabled do return

	for particle in scene.particles {
		if particle.size <= 0 do continue
		count := particle_active_count(
			particle.rate,
			particle.lifetime,
			min(particle.max_particles, PARTICLE_BUDGET_MAX),
			gpu.settings.particle_quality,
		)
		if count == 0 do continue

		append(
			&gpu.particle_emitters,
			Gpu_Particle_Emitter {
				position_speed = mth.Vec4{
					particle.position[0], particle.position[1], particle.position[2],
					particle.speed,
				},
				params = mth.Vec4{
					particle.rate, particle.lifetime, particle.spread, particle.size,
				},
				colour = mth.Vec4{
					particle.colour[0], particle.colour[1], particle.colour[2], 1.0,
				},
				gravity_drag = mth.Vec4{
					particle.gravity[0], particle.gravity[1], particle.gravity[2],
					particle.drag,
				},
				misc = {
					u32(particle.seed & 0xFFFFFFFF),
					u32(particle.seed >> 32),
					count,
					u32(particle.blend) | (particle.atlas_index << 8),
				},
			},
		)
	}
}

@(private = "file")
light_sparse_assign :: proc(out_map: ^[dynamic]u32, entity: u32, ref: Gpu_Light_Ref) {
	for len(out_map^) <= int(entity) do append(out_map, INVALID_INDEX)
	out_map[entity] = u32(ref)
}

// Frame-global counters and the default geometry bucket set, both recomputed
// wholesale from the live slots.
@(private = "file")
gpu_scene_update_counts :: proc(
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
) {
	for i in 0 ..< GEOMETRY_BUCKET_COUNT {
		gpu.bucket_counts[i] = 0
	}

	traditional: u32 = 0
	meshlet: u32 = 0
	for slot in 0 ..< len(scene.instances) {
		instance := &scene.instances[slot]
		if .Live not_in instance.flags do continue
		if .Pending_Asset in instance.flags do continue
		key := gpu_scene_bucket_key(gpu, store, instance)
		index := render_bucket_index(key)
		if int(index) < GEOMETRY_BUCKET_COUNT {
			gpu.bucket_counts[index] += 1
		}
		if key.pipeline == .Mesh {
			meshlet += 1
		} else {
			traditional += 1
		}
	}

	gpu.frame_traditional_cmd_count = traditional
	gpu.frame_meshlet_cmd_count = meshlet
	gpu.frame_indirect_cmd_count = traditional + meshlet
	// Populated by draw_group_set_build, which runs after this proc; start at
	// zero so an aborted frame leaves a known state.
	gpu.frame_indirect_draw_traditional = 0
	gpu.frame_indirect_draw_meshlet = 0
	gpu.frame_draw_batch_count = 0
	// Host-side estimate: count of buckets containing a live instance.
	gpu.frame_traditional_draw_count = indirect_count_compacted_count_traditional(
		gpu.bucket_counts[:],
	)
	gpu.frame_meshlet_draw_count = indirect_count_compacted_count_meshlet(
		gpu.bucket_counts[:],
	)
	gpu.frame_model_count = scene.live_count
	gpu.frame_all_transforms = scene.live_count
	gpu.frame_static_transforms = scene.static_count
	gpu.frame_instance_slots = u32(len(scene.instances))
	gpu.frame_pending_assets = scene.pending_asset_count
}

// Returns the host-side indirect-count draw estimate pushed into
// .Global_Draw_Count: the count of buckets with a live, non-pending instance.
// Never reads back GPU state.
gpu_scene_indirect_draw_count :: proc(
	gpu: ^GPU_Scene,
	domain: Render_Pipeline,
) -> u32 {
	if gpu == nil do return 0
	switch domain {
	case .Traditional:
		return gpu.frame_traditional_draw_count
	case .Mesh:
		return gpu.frame_meshlet_draw_count
	}
	return 0
}

// The bucket an instance lands in. Material class and cull mode come from the
// resolved GPU material's flags; the pipeline comes from the renderer's
// mesh-shader configuration.
gpu_scene_bucket_key :: proc(
	gpu: ^GPU_Scene,
	store: ^GPU_Resource_Store,
	instance: ^Render_Instance,
) -> Render_Bucket_Key {
	key := Render_Bucket_Key {
		domain         = .Geometry,
		pipeline       = gpu.settings.mesh_shaders ? .Mesh : .Traditional,
		material_class = .Opaque,
		cull_mode      = .Back,
	}
	material_id := gpu_instance_material(store, instance)
	material := gpu_material_get(store, material_id)
	if material != nil {
		if material.flags & MATERIAL_FLAG_TRANSPARENT != 0 {
			key.material_class = .Transparent
		}
		if material.flags & MATERIAL_FLAG_DOUBLE_SIDED != 0 {
			key.cull_mode = .None
		}
	}
	return key
}

gpu_pack_instance_flags :: proc(flags: Render_Instance_Flags) -> u32 {
	packed: u32 = 0
	if .Live in flags do packed |= GPU_INSTANCE_FLAG_LIVE
	if .Cast_Shadow in flags do packed |= GPU_INSTANCE_FLAG_CAST_SHADOW
	if .Receive_Shadow in flags do packed |= GPU_INSTANCE_FLAG_RECEIVE_SHADOW
	if .Static in flags do packed |= GPU_INSTANCE_FLAG_STATIC
	if .Dynamic in flags do packed |= GPU_INSTANCE_FLAG_DYNAMIC
	if .Pending_Asset in flags do packed |= GPU_INSTANCE_FLAG_PENDING_ASSET
	return packed
}

// Asset upload helpers: append to the matching pool and mark its asset revision.

// register_gpu_model_addresses reserves the address-pool slot for a
// GPU_Model_ID; the caller fills the addresses in afterwards.
register_gpu_model_addresses :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID) -> ^Gpu_Model_Addresses {
	if !gpu_scene_is_valid(gpu) || model == GPU_MODEL_INVALID do return nil
	for len(gpu.model_addresses.data) <= int(model) {
		append(&gpu.model_addresses.data, Gpu_Model_Addresses{})
	}
	gpu.model_addresses.dense_used = u32(len(gpu.model_addresses.data))
	gpu_scene_mark_asset_dirty(gpu, .Model_Address)
	return &gpu.model_addresses.data[u32(model)]
}

// model_upload_release records that one queued payload copy for `model` was
// resolved by the upload pass. The model's address table only advertises
// is_ready once every copy has been recorded (and therefore ordered before any
// culling dispatch that reads it), so a streamed model is never drawn against
// arena memory that has not been written yet. `recorded=false` means the copy
// was dropped because its buffer no longer exists; the model is left not-ready.
model_upload_release :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID, recorded: bool) {
	if gpu == nil || model == GPU_MODEL_INVALID do return
	remaining, ok := gpu.pending_model_uploads[model]
	if !ok do return
	if remaining > 1 {
		gpu.pending_model_uploads[model] = remaining - 1
		return
	}
	delete_key(&gpu.pending_model_uploads, model)
	if !recorded do return
	if int(model) < len(gpu.model_addresses.data) {
		gpu.model_addresses.data[u32(model)].is_ready = 1
		gpu_scene_mark_asset_dirty(gpu, .Model_Address)
	}
}

gpu_texture_bindless_index :: proc(store: ^GPU_Resource_Store, id: GPU_Texture_ID) -> u32 {
	// GPU_TEXTURE_INVALID (0) addresses the store's sentinel, whose bindless_index
	// is 0. The shader's "no texture" value is 0xFFFFFFFF (HAS_VALID_TEXTURE),
	// so absent slots must map there.
	if store == nil || id == GPU_TEXTURE_INVALID do return 0xFFFFFFFF
	if int(id) >= len(store.textures) do return 0xFFFFFFFF
	// An unregistered texture leaves a zeroed store entry; bindless_index 0 is
	// the sentinel, not a valid texture, so map it to the shader's no-texture
	// value instead of letting HAS_VALID_TEXTURE accept it.
	if store.textures[u32(id)].bindless_index == 0 do return 0xFFFFFFFF
	return store.textures[u32(id)].bindless_index
}

// gpu_scene_register_material copies a store material into the shader-visible
// pool; returns the dense index material_lookup stores.
gpu_scene_register_material :: proc(
	gpu: ^GPU_Scene,
	store: ^GPU_Resource_Store,
	material_id: GPU_Material_ID,
) -> u32 {
	if dense, ok := gpu.material_dense[material_id]; ok do return dense
	material := gpu_material_get(store, material_id)
	if material == nil do return 0xFFFFFFFF

	dense: u32
	if len(gpu.material_free) > 0 {
		dense = pop(&gpu.material_free)
	} else {
		dense = u32(len(gpu.materials.data))
		append(&gpu.materials.data, Gpu_Material{})
	}
	gpu.materials.data[dense] = Gpu_Material {
		color                 = material.base_colour,
		emissive_color        = material.emissive_colour,
		emissive_intensity    = material.emissive_intensity,
		uv_scale              = {1, 1},
		metalness             = material.metalness,
		roughness             = material.roughness,
		ao_strength           = material.ao_strength,
		packed_flags          = material.flags,
		albedo_texture        = gpu_texture_bindless_index(store, material.texture_base_colour),
		normal_texture        = gpu_texture_bindless_index(store, material.texture_normal),
		metallic_roughness_texture = gpu_texture_bindless_index(store, material.texture_orm),
		emissive_texture      = gpu_texture_bindless_index(store, material.texture_emissive),
		// Unset slots carry the shader's "no texture" sentinel; zero would pass
		// HAS_*_TEX and sample bindless texture 0.
		metalness_texture         = INVALID_INDEX,
		roughness_texture         = INVALID_INDEX,
		ambient_occlusion_texture = INVALID_INDEX,
		opacity_texture           = INVALID_INDEX,
		clearcoat_texture         = INVALID_INDEX,
		clearcoat_roughness_texture = INVALID_INDEX,
		clearcoat_normal_texture  = INVALID_INDEX,
		specular_texture          = INVALID_INDEX,
		specular_color_texture    = INVALID_INDEX,
		video_texture             = INVALID_INDEX,
	}
	gpu.materials.dense_used = u32(len(gpu.materials.data))
	gpu.material_dense[material_id] = dense
	gpu_scene_mark_asset_dirty(gpu, .Material_Pool)
	return dense
}

// Re-resolves the bindless texture slots cached in the GPU material pool from
// the current texture store. Materials can first pack before their textures
// upload, leaving stale slots; returns true if anything changed.
gpu_scene_refresh_material_textures :: proc(gpu: ^GPU_Scene, store: ^GPU_Resource_Store) -> bool {
	if gpu == nil || store == nil do return false
	changed := false
	for material_id, dense in gpu.material_dense {
		if int(dense) >= len(gpu.materials.data) do continue
		mat := gpu_material_get(store, material_id)
		if mat == nil do continue
		// A material registered before its textures were resident starts with
		// invalid texture ids; retry the asset-ref resolution now that more
		// textures may have uploaded.
		if mat.texture_base_colour == GPU_TEXTURE_INVALID && mat.source_base_colour.id != 0 {
			mat.texture_base_colour = resolve_texture_ref(store, mat.source_base_colour)
		}
		if mat.texture_normal == GPU_TEXTURE_INVALID && mat.source_normal.id != 0 {
			mat.texture_normal = resolve_texture_ref(store, mat.source_normal)
		}
		if mat.texture_orm == GPU_TEXTURE_INVALID && mat.source_orm.id != 0 {
			mat.texture_orm = resolve_texture_ref(store, mat.source_orm)
		}
		if mat.texture_emissive == GPU_TEXTURE_INVALID && mat.source_emissive.id != 0 {
			mat.texture_emissive = resolve_texture_ref(store, mat.source_emissive)
		}
		// Recompute the virtual-texture flag: a VT that bound after registration
		// would otherwise leave bit 4 clear and the shader would skip VT sampling.
		is_virtual :=
			gpu_texture_is_virtual(store, mat.texture_base_colour) ||
			gpu_texture_is_virtual(store, mat.texture_normal) ||
			gpu_texture_is_virtual(store, mat.texture_orm) ||
			gpu_texture_is_virtual(store, mat.texture_emissive)
		if is_virtual {
			mat.flags |= u32(MATERIAL_FLAG_VIRTUAL_TEXTURE)
		} else {
			mat.flags &~= u32(MATERIAL_FLAG_VIRTUAL_TEXTURE)
		}
		m := &gpu.materials.data[dense]
		packed := m.packed_flags & ~u32(MATERIAL_FLAG_VIRTUAL_TEXTURE)
		if is_virtual do packed |= u32(MATERIAL_FLAG_VIRTUAL_TEXTURE)
		flags_changed := packed != m.packed_flags
		if flags_changed do m.packed_flags = packed
		a := gpu_texture_bindless_index(store, mat.texture_base_colour)
		n := gpu_texture_bindless_index(store, mat.texture_normal)
		o := gpu_texture_bindless_index(store, mat.texture_orm)
		e := gpu_texture_bindless_index(store, mat.texture_emissive)
		if m.albedo_texture != a || m.normal_texture != n || m.metallic_roughness_texture != o || m.emissive_texture != e || flags_changed {
			m.albedo_texture = a
			m.normal_texture = n
			m.metallic_roughness_texture = o
			m.emissive_texture = e
			changed = true
		}
	}
	if changed do gpu_scene_mark_asset_dirty(gpu, .Material_Pool)
	return changed
}

@(private)
gpu_material_dense_index :: proc(gpu: ^GPU_Scene, material_id: GPU_Material_ID) -> u32 {
	if dense, ok := gpu.material_dense[material_id]; ok do return dense
	return 0xFFFFFFFF
}

// register_gpu_material appends a material and returns the dense index.
register_gpu_material :: proc(gpu: ^GPU_Scene, material: Gpu_Material) -> u32 {
	append(&gpu.materials.data, material)
	gpu.materials.dense_used = u32(len(gpu.materials.data))
	gpu_scene_mark_asset_dirty(gpu, .Material_Pool)
	return gpu.materials.dense_used - 1
}

// register_mesh_allocation appends one Gpu_Mesh_Allocation slot, zeroing the
// meshlet active_types row when MeshShaders is disabled.
register_mesh_allocation :: proc(gpu: ^GPU_Scene, base: Gpu_Mesh_Allocation) -> u32 {
	alloc := base
	if !gpu.settings.mesh_shaders {
		// Zeroing the meshlet row stops culling shaders atomicAdd-ing into it.
		for k in 0 ..< MATERIAL_RENDER_COUNT {
			alloc.active_types[PIPELINE_MESHLET][k] = 0
		}
	}
	append(&gpu.mesh_allocations.data, alloc)
	gpu.mesh_allocations.dense_used = u32(len(gpu.mesh_allocations.data))
	gpu_scene_mark_asset_dirty(gpu, .Global_Mesh_Allocation)
	return gpu.mesh_allocations.dense_used - 1
}

// register_draw_descriptor appends a Gpu_Mesh_Draw_Descriptor and returns the
// assigned descriptor index (gl_DrawID at shading time).
register_draw_descriptor :: proc(gpu: ^GPU_Scene, descriptor: Gpu_Mesh_Draw_Descriptor) -> u32 {
	append(&gpu.draw_descriptors.data, descriptor)
	gpu.draw_descriptors.dense_used = u32(len(gpu.draw_descriptors.data))
	gpu_scene_mark_asset_dirty(gpu, .Global_Indirect_Command_Descriptor)
	return gpu.draw_descriptors.dense_used - 1
}

// register_pipeline_lookup writes 0 (traditional) / 1 (meshlet) for a
// (model, mesh) slot; forced to 0 when MeshShaders is false.
register_pipeline_lookup :: proc(gpu: ^GPU_Scene, mesh_index: u32, pipeline: u32) {
	for len(gpu.pipeline_lookup.data) <= int(mesh_index) {
		append(&gpu.pipeline_lookup.data, 0)
	}
	gpu.pipeline_lookup.data[mesh_index] = gpu.settings.mesh_shaders ? pipeline : 0
	gpu.pipeline_lookup.dense_used = u32(len(gpu.pipeline_lookup.data))
	gpu_scene_mark_asset_dirty(gpu, .Pipeline_Lookup)
}

// register_material_lookup writes the material index for a (model, mesh) slot.
register_material_lookup :: proc(gpu: ^GPU_Scene, mesh_index, material_index: u32) {
	for len(gpu.material_lookup.data) <= int(mesh_index) {
		append(&gpu.material_lookup.data, 0)
	}
	gpu.material_lookup.data[mesh_index] = material_index
	gpu.material_lookup.dense_used = u32(len(gpu.material_lookup.data))
	gpu_scene_mark_asset_dirty(gpu, .Material_Lookup)
}
// Stats: one (candidates, culled) pair per hierarchy level, plus the
// per-frame meshlet coherence flag so diagnostics do not report stale
// meshlet numbers when BF_GPU_Mesh is inactive.
Culling_Stats :: struct {
	chunk_candidates:  u32,
	chunk_culled:      u32,
	chunk_visible:     u32,
	chunk_hiz_culled:  u32,

	model_candidates:  u32,
	model_culled:      u32,
	model_visible:     u32,
	model_hiz_culled:  u32,

	mesh_candidates:   u32,
	mesh_culled:       u32,
	mesh_visible:      u32,
	mesh_hiz_culled:   u32,

	meshlet_candidates: u32,
	meshlet_culled:     u32,
	meshlet_visible:    u32,
	meshlet_hiz_culled: u32,

	// Terrain chunks (the heightfield is culled on the GPU against the cull
	// camera). `terrain_culled` folds frustum + distance + Hi-Z rejections.
	terrain_candidates:  u32,
	terrain_culled:      u32,
	terrain_visible:     u32,
	terrain_hiz_culled:  u32,

	meshlet_active:    bool,

	// LOD selection histogram; the CPU mirror leaves it zero.
	lod_selected:      [LOD_BUCKET_COUNT]u32,
}

CULLING_STATS_DEFAULT :: Culling_Stats{}

// Zeroes every field; called once per frame before the counters are recomputed.
culling_stats_clear :: proc(stats: ^Culling_Stats) {
	if stats == nil do return
	stats^ = CULLING_STATS_DEFAULT
}

// Applies the cheapest chunk-level rejection: frustum. HiZ counts come from
// the GPU counters.
culling_stats_record_chunk :: proc(
	stats: ^Culling_Stats,
	bounds: Culling_Bounds,
	frustum: Cpu_Frustum,
) {
	if stats == nil do return
	stats.chunk_candidates += 1
	if sphere_outside_frustum_cpu(bounds.centre, bounds.radius, frustum) {
		stats.chunk_culled += 1
		return
	}
	stats.chunk_visible += 1
}

// records an already-evaluated frustum decision so the hierarchy walk can
// reuse one test for both the model and mesh counters.
culling_stats_record_model_result :: proc(stats: ^Culling_Stats, visible: bool) {
	if stats == nil do return
	stats.model_candidates += 1
	if visible {
		stats.model_visible += 1
	} else {
		stats.model_culled += 1
	}
}

// Copies the model's visibility decision onto `mesh_count` mesh slots (per-
// mesh bounds are not uploaded yet, so this is the CPU upper bound).
culling_stats_record_mesh :: proc(
	stats: ^Culling_Stats,
	mesh_count: u32,
	model_visible: bool,
) {
	if stats == nil do return
	if mesh_count == 0 do return
	stats.mesh_candidates += mesh_count
	if model_visible {
		stats.mesh_visible += mesh_count
	} else {
		stats.mesh_culled += mesh_count
	}
}

// Records a per-meshlet upper bound; cone and per-meshlet HiZ rejection are
// GPU-side, so the caller's `model_visible` decision is trusted.
culling_stats_record_meshlet :: proc(
	stats: ^Culling_Stats,
	meshlet_count: u32,
	model_visible: bool,
) {
	if stats == nil do return
	if meshlet_count == 0 do return
	stats.meshlet_active = true
	stats.meshlet_candidates += meshlet_count
	if model_visible {
		stats.meshlet_visible += meshlet_count
	} else {
		stats.meshlet_culled += meshlet_count
	}
}

// Culling_Gpu_Stats mirrors the counter array the culling shaders atomically
// increment (Shaders/Includes/Common/Culling.glsl). Field order must match
// the CULLING_STAT_* indices.
Culling_Gpu_Stats :: struct {
	chunk_candidates:       u32,
	chunk_visible:          u32,
	chunk_frustum_culled:   u32,
	chunk_occlusion_culled: u32,
	model_candidates:       u32,
	model_visible:          u32,
	model_frustum_culled:   u32,
	model_occlusion_culled: u32,
	mesh_candidates:        u32,
	mesh_visible:           u32,
	mesh_frustum_culled:    u32,
	mesh_occlusion_culled:  u32,
	meshlet_candidates:     u32,
	meshlet_visible:        u32,
	meshlet_frustum_culled: u32,
	meshlet_occlusion_culled: u32,
	tile_count:             u32,
	point_light_admitted:   u32,
	point_light_overflow:   u32,
	point_light_max_per_tile: u32,
	spot_light_admitted:    u32,
	spot_light_overflow:    u32,
	spot_light_max_per_tile: u32,
	// LOD selection histogram; matches CULLING_STAT_LOD_* in Culling.glsl.
	lod_selected:           [LOD_BUCKET_COUNT]u32,
	// Stage 9c: columns whose admitted list exceeded the per-tile cap.
	tile_light_overflow:    u32,
	// Terrain level (TerrainCull.comp / TerrainHzbCulling.comp). Visible is the
	// post-occlusion survivor count.
	terrain_candidates:       u32,
	terrain_visible:          u32,
	terrain_frustum_culled:   u32,
	terrain_occlusion_culled: u32,
}

#assert(size_of(Culling_Gpu_Stats) == 128)

// Host-facing summary derived from the GPU light counters. Candidates are the
// scene light counts; the rest are GPU-produced.
Light_Culling_Stats :: struct {
	point_candidates:    u32,
	spot_candidates:     u32,
	point_admitted:      u32,
	spot_admitted:       u32,
	point_overflow:      u32,
	spot_overflow:       u32,
	max_point_per_tile:  u32,
	max_spot_per_tile:   u32,
	tile_count:          u32,
	tile_light_overflow: u32,
}

light_culling_stats_from_gpu :: proc(
	gpu_stats: Culling_Gpu_Stats,
	point_candidates, spot_candidates: u32,
) -> Light_Culling_Stats {
	return Light_Culling_Stats {
		point_candidates = point_candidates,
		spot_candidates = spot_candidates,
		point_admitted = gpu_stats.point_light_admitted,
		spot_admitted = gpu_stats.spot_light_admitted,
		point_overflow = gpu_stats.point_light_overflow,
		spot_overflow = gpu_stats.spot_light_overflow,
		max_point_per_tile = gpu_stats.point_light_max_per_tile,
		max_spot_per_tile = gpu_stats.spot_light_max_per_tile,
		tile_count = gpu_stats.tile_count,
		tile_light_overflow = gpu_stats.tile_light_overflow,
	}
}

// Replaces the CPU frustum mirror with the numbers the GPU chain produced.
culling_stats_from_gpu :: proc(stats: ^Culling_Stats, gpu_stats: Culling_Gpu_Stats) {
	if stats == nil do return

	stats.chunk_candidates = gpu_stats.chunk_candidates
	stats.chunk_visible    = gpu_stats.chunk_visible
	stats.chunk_culled     = gpu_stats.chunk_frustum_culled + gpu_stats.chunk_occlusion_culled
	stats.chunk_hiz_culled = gpu_stats.chunk_occlusion_culled

	stats.model_candidates = gpu_stats.model_candidates
	stats.model_visible    = gpu_stats.model_visible
	stats.model_culled     = gpu_stats.model_frustum_culled + gpu_stats.model_occlusion_culled
	stats.model_hiz_culled = gpu_stats.model_occlusion_culled

	stats.mesh_candidates = gpu_stats.mesh_candidates
	stats.mesh_visible    = gpu_stats.mesh_visible
	stats.mesh_culled     = gpu_stats.mesh_frustum_culled + gpu_stats.mesh_occlusion_culled
	stats.mesh_hiz_culled = gpu_stats.mesh_occlusion_culled

	stats.meshlet_candidates = gpu_stats.meshlet_candidates
	stats.meshlet_visible    = gpu_stats.meshlet_visible
	stats.meshlet_culled     = gpu_stats.meshlet_frustum_culled + gpu_stats.meshlet_occlusion_culled
	stats.meshlet_hiz_culled = gpu_stats.meshlet_occlusion_culled
	stats.meshlet_active     = gpu_stats.meshlet_candidates > 0

	stats.terrain_candidates = gpu_stats.terrain_candidates
	// TerrainCull.comp reports the pre-occlusion survivor count; the Hi-Z
	// compaction adds the occlusion rejections, so subtract them for the final
	// visible count.
	pre_occlusion_visible := gpu_stats.terrain_visible
	occlusion_culled := gpu_stats.terrain_occlusion_culled
	stats.terrain_visible    = pre_occlusion_visible - min(pre_occlusion_visible, occlusion_culled)
	stats.terrain_hiz_culled = occlusion_culled
	stats.terrain_culled     = gpu_stats.terrain_frustum_culled + occlusion_culled

	stats.lod_selected = gpu_stats.lod_selected
}

// culling_stats_evaluate walks the whole hierarchy against a fixed camera and
// fills the per-frame counters. `store` provides the model -> meshes_count
// lookup; nil means "every model has 1 mesh".
culling_stats_evaluate :: proc(
	stats: ^Culling_Stats,
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
	camera_planes: [6]mth.Vec4,
	meshlet_active: bool,
) {
	if stats == nil || gpu == nil || scene == nil do return
	culling_stats_clear(stats)
	stats.meshlet_active = meshlet_active
	frustum := cpu_frustum_from_planes(camera_planes)
	gpu_cpu_claim_begin(gpu, len(scene.instances))

	// Render_Chunk.first_instance / .instance_count already partition the flat
	// chunk_instances slot list; the hot path stays allocator-free.
	for chunk in scene.chunks {
		chunk_bounds := aabb_to_culling_bounds(chunk.bounds)
		culling_stats_record_chunk(stats, chunk_bounds, frustum)

		// A culled chunk culls every model / mesh / meshlet under it.
		if sphere_outside_frustum_cpu(chunk_bounds.centre, chunk_bounds.radius, frustum) {
			continue
		}

		// Iterate the slots the chunk owns.
		slot_first := int(chunk.first_instance)
		slot_last  := slot_first + int(chunk.instance_count)
		if slot_last > len(scene.chunk_instances) {
			slot_last = len(scene.chunk_instances)
		}
		for slot_idx in slot_first ..< slot_last {
			slot := scene.chunk_instances[slot_idx]
			if !gpu_cpu_claim(gpu, slot) do continue

			// Model level: evaluate the frustum test once; the same decision
			// gates the mesh and meshlet counters.
			model_visible: bool = false
			if int(slot) < len(gpu.culling) {
				model_visible = !sphere_outside_frustum_cpu(
					gpu.culling[slot].bounds.centre,
					gpu.culling[slot].bounds.radius,
					frustum,
				)
				culling_stats_record_model_result(stats, model_visible)
			}

			// Mesh + meshlet level: walk the instance so we can resolve the
			// model's mesh count from the GPU resource store.
			if int(slot) >= len(scene.instances) do continue
			instance := scene.instances[slot]
			if .Live not_in instance.flags do continue
			if instance.gpu_model == GPU_MODEL_INVALID do continue

			meshes_in_model: u32 = 1
			if store != nil {
				model := gpu_model_get(store, instance.gpu_model)
				if model != nil {
					meshes_in_model = max(model.meshes_count, 1)
				}
			}
			culling_stats_record_mesh(stats, meshes_in_model, model_visible)
			if meshlet_active {
				// No per-mesh meshlet count yet: one meshlet per mesh is the
				// upper bound until the asset pipeline bakes real counts.
				culling_stats_record_meshlet(stats, meshes_in_model, model_visible)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Frustum math (CPU mirror of Shaders/Includes/Utils/CullingMath.glsl).
// ---------------------------------------------------------------------------

// Mirrors GLSL TestSphereFrustum: true when any plane puts the centre further
// than the radius to the inside. False when the sphere survives.
//
// All six plane distances are evaluated in one 8-lane pass (two lanes pad the
// vector and are never read).
// Precomputed plane vectors for the CPU visibility bridge. Building the four
// 8-lane vectors once per rebuild avoids re-transposing the six planes for
// every chunk/instance/mesh sphere test.
Cpu_Frustum :: struct {
	nx: simd.f32x8,
	ny: simd.f32x8,
	nz: simd.f32x8,
	pw: simd.f32x8,
}

cpu_frustum_from_planes :: proc(planes: [6]mth.Vec4) -> Cpu_Frustum {
	return Cpu_Frustum{
		nx = {planes[0].x, planes[1].x, planes[2].x, planes[3].x, planes[4].x, planes[5].x, 0, 0},
		ny = {planes[0].y, planes[1].y, planes[2].y, planes[3].y, planes[4].y, planes[5].y, 0, 0},
		nz = {planes[0].z, planes[1].z, planes[2].z, planes[3].z, planes[4].z, planes[5].z, 0, 0},
		pw = {planes[0].w, planes[1].w, planes[2].w, planes[3].w, planes[4].w, planes[5].w, 0, 0},
	}
}

@(private)
cpu_frustum_sphere_distances :: #force_inline proc(centre: mth.Vec3, f: Cpu_Frustum) -> simd.f32x8 {
	return f.nx * centre.x + f.ny * centre.y + f.nz * centre.z - f.pw
}

// Hot-path variants that take a precomputed Cpu_Frustum.
sphere_outside_frustum_cpu :: #force_inline proc(centre: mth.Vec3, radius: f32, f: Cpu_Frustum) -> bool {
	d := cpu_frustum_sphere_distances(centre, f)
	for i in 0 ..< 6 {
		if simd.extract(d, u32(i)) < -radius do return true
	}
	return false
}

sphere_inside_frustum_cpu :: #force_inline proc(centre: mth.Vec3, radius: f32, f: Cpu_Frustum) -> bool {
	d := cpu_frustum_sphere_distances(centre, f)
	for i in 0 ..< 6 {
		if simd.extract(d, u32(i)) < radius do return false
	}
	return true
}

sphere_outside_frustum :: proc(
	centre: mth.Vec3,
	radius: f32,
	planes: [6]mth.Vec4,
) -> bool {
	return sphere_outside_frustum_cpu(centre, radius, cpu_frustum_from_planes(planes))
}

// Opposite conservative test: every plane keeps the whole sphere inside. The
// CPU bridge uses it to skip per-mesh checks for fully-inside instances.
sphere_inside_frustum :: proc(
	centre: mth.Vec3,
	radius: f32,
	planes: [6]mth.Vec4,
) -> bool {
	return sphere_inside_frustum_cpu(centre, radius, cpu_frustum_from_planes(planes))
}
