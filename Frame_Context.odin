// BF_GPU/Frame_Context.odin
// Host-side registry for persistent GPU buffers the culling pipeline reads.
// Owns device addresses/counts/flags; the backend owns VkBuffer/VkImage handles.

package BF_GPU

import "base:runtime"

Gpu_Buffer_Handle :: distinct u64 // backend-defined (opaque); 0 == invalid
Gpu_Image_Handle   :: distinct u64 // backend-defined (opaque); 0 == invalid
Gpu_Image_View_Handle :: distinct u64 // backend-defined (opaque); 0 == invalid
Gpu_Sampler_Handle :: distinct u64 // backend-defined (opaque); 0 == invalid

GPU_IMAGE_INVALID    :: Gpu_Image_Handle(0)
GPU_IMAGE_VIEW_INVALID :: Gpu_Image_View_Handle(0)
GPU_SAMPLER_INVALID  :: Gpu_Sampler_Handle(0)

// Backend translates to VkImageUsageFlags and rejects unsupported combinations.
Image_Usage :: bit_set[Image_Usage_Flag]
Image_Usage_Flag :: enum {
	Color_Attachment,
	Depth_Stencil_Attachment,
	Sampled,
	Storage,
	Transfer_Src,
	Transfer_Dst,
	Input_Attachment,
}

Image_Extent_2D :: struct {
	width:  u32,
	height: u32,
}
Image_Extent_3D :: struct {
	width:  u32,
	height: u32,
	depth:  u32,
}

// Subset of vk.Format the renderer uses; BC formats support .btex compression.
Image_Format :: enum {
	Undefined,
	R8G8B8A8_Unorm,
	R8G8B8A8_Srgb,
	R8_Unorm,
	R8G8_Unorm,
	R16_Unorm,
	R16_Uint,
	R16G16_Unorm,
	R32_Uint,
	B8G8R8A8_Unorm,
	B8G8R8A8_Srgb,
	R16G16B16A16_Sfloat,
	B10G11R11_Ufloat,
	R32G32B32A32_Sfloat,
	R32G32_Sfloat,
	R32_Sfloat,
	D32_Sfloat,
	D24_Unorm_S8_Uint,
	D32_Sfloat_S8_Uint,
	BC7_Unorm,
	BC7_Srgb,
	BC5_Unorm,
	BC1_Unorm,
	BC1_Srgb,
}

Image_View_Kind :: enum {
	View_2D,
	View_2D_Array,
	View_Cube,
	View_Cube_Array,
	View_3D,
}

Image_View_Description :: struct {
	image:      Gpu_Image_Handle,
	kind:       Image_View_Kind,
	format:     Image_Format,
	base_mip:   u32,
	mip_count:  u32,
	base_layer: u32,
	layer_count:u32,
	// Must match the source image's sample count; 0 behaves as single-sample.
	samples:    u32,
}

image_view_description_default :: proc(
	image: Gpu_Image_Handle,
	kind:  Image_View_Kind,
	format: Image_Format,
) -> Image_View_Description {
	return Image_View_Description{
		image       = image,
		kind        = kind,
		format      = format,
		base_mip    = 0,
		mip_count   = 1,
		base_layer  = 0,
		layer_count = 1,
		samples     = 1,
	}
}

Sampler_Filter :: enum {
	Nearest,
	Linear,
}

Sampler_Address_Mode :: enum {
	Repeat,
	Mirrored_Repeat,
	Clamp_To_Edge,
	Clamp_To_Border,
}

Sampler_Description :: struct {
	min_filter:        Sampler_Filter,
	mag_filter:        Sampler_Filter,
	mipmap_mode:       Sampler_Filter, // Nearest == NEAREST, Linear == LINEAR
	address_u:         Sampler_Address_Mode,
	address_v:         Sampler_Address_Mode,
	address_w:         Sampler_Address_Mode,
	max_anisotropy:    f32, // 1.0 disables anisotropy
	max_lod:           f32,
	min_lod:           f32,
}

sampler_description_default :: proc() -> Sampler_Description {
	return Sampler_Description{
		min_filter     = .Linear,
		mag_filter     = .Linear,
		mipmap_mode    = .Linear,
		address_u      = .Repeat,
		address_v      = .Repeat,
		address_w      = .Repeat,
		max_anisotropy = 1.0,
		min_lod        = 0.0,
		max_lod        = 0.0,
	}
}

// Host-side image descriptor; mip_count == 0 means "derive from dimensions".
Image_Description :: struct {
	format:      Image_Format,
	extent:      Image_Extent_2D,
	// depth > 1 creates a 3D image (View_3D); 0/1 is a 2D image.
	depth:       u32,
	mip_count:   u32,
	usage:       Image_Usage,
	array_layers:u32,
	samples:     u32, // MSAA; 1 disables
	// Cube-compatible (array_layers must be 6); backend sets CUBE_COMPATIBLE_BIT.
	cube:        bool,
	// Optional VK_EXT_debug_utils object name.
	name:        string,
}

image_description_default :: proc(
	format: Image_Format,
	extent: Image_Extent_2D,
	usage:  Image_Usage,
) -> Image_Description {
	return Image_Description{
		format       = format,
		extent       = extent,
		depth        = 1,
		mip_count    = 1,
		usage        = usage,
		array_layers = 1,
		samples      = 1,
	}
}

Gpu_Buffer_Kind :: enum {
	Global_Instance_Index,
	Global_Indirect_Command,
	Global_Indirect_Command_Descriptor,
	Global_Draw_Count,
	Global_Model_Allocation,
	Global_Mesh_Allocation,

	// Compaction outputs: dense command list, matching descriptor indices, and
	// the dense draw count read by the indirect-count draw.
	Global_Compact_Indirect_Command,
	Global_Compact_Indirect_Command_Descriptor,
	Global_Compact_Draw_Count,
	// Per-layer shadow compact lists written by ShadowCompaction.comp.
	Global_Shadow_Compact_Indirect_Command,
	Global_Shadow_Compact_Draw_Count,

	// Host-built draw group table; no shader reads it.
	Global_Draw_Group,

	Camera_Visible_Index,
	Camera_Pool,
	Camera_Sparse_Map,

	Transform_Pool,
	Transform_Sparse_Map,
	Transform_Model_Link,

	Static_Chunk_Data,
	Static_Chunk_Visible_Index,
	Static_Chunk_Count,

	Model_Address,
	Model_Pool,
	Model_Sparse_Map,
	Model_Count,
	Model_Visible_Index,

	Animation_Address,
	Animation_Pool,
	Animation_Sparse_Map,

	// Skinned-model contract (Gpu_Skin.odin): per-asset model table and one
	// mat3x4 palette block per skinned asset, written by compute, read by vertex.
	Skin_Model,
	Skin_Palette,
	Skin_Clip,
	Skin_Instance,
	Skin_Instance_Sparse_Map,
	// Dense list of render-slot indices that actually resolve a skinned model.
	Skin_Slot_List,
	Anim_Params,
	Anim_Graph,
	Anim_State_Input,
	Anim_Runtime_State,

	// Rig graph / physics pose contract (Gpu_Rig.odin).
	Rig_Graph,
	Rig_Chain_Bones,
	Rig_Instance,
	Rig_Bone_Pose,
	Rig_CPU_Pose,
	Rig_Physics_Body,
	Rig_Query_Result,

	Material_Pool,
	Material_Lookup,
	Pipeline_Lookup,

	// Forward+ light pools (dense per type), sparse map (entity -> packed
	// Gpu_Light_Ref), and cluster buffers written by light culling.
	Direction_Light_Pool,
	Point_Light_Pool,
	Spot_Light_Pool,
	// GPU particles: host-written emitter pool and GPU-written instance/indirect.
	Particle_Emitter_Pool,
	Particle_Instance,
	Particle_Indirect,
	Light_Sparse_Map,
	Forward_Plus_Cluster_Range,
	Forward_Plus_Cluster_Point_Indices,
	Forward_Plus_Cluster_Spot_Indices,
	Forward_Plus_Overflow_Count,
	Forward_Plus_Cluster_Total_Count,

	Scene_AABB,
	Morton_Keys,
	Morton_Values,
	Morton_Chunk_Data,
	Morton_Chunk_Indirect_Dispatch,
	Morton_Chunk_Indirect_Draw,
	Morton_Chunk_Visible_Indirect_Dispatch,
	Morton_Chunk_Visible_Index,
	Morton_Chunk_Transforms_Index,

	// Gpu_Frame_Global_Context SSBO pushed each frame from the host mirror.
	Frame_Global_Context,
	// Patched frame context for extension secondary views, uploaded per view
	// pass when an extension view is active.
	Extension_View_Frame_Context,

	// Post-processing: luminance histogram and adapted exposure state (GPU-only).
	Exposure_Histogram,
	Exposure_State,

	// Host-written chunk-local -> render-slot mapping indexed by
	// Static_Chunk_Data.first_entity_index.
	Static_Chunk_Instance_Index,

	// Atomics claimed per slot so an instance listed in several cells draws once.
	Static_Chunk_Claim,

	// Host-written candidate chunk ids (see Chunk_Hierarchy.odin).
	Static_Chunk_Candidate_Index,

	// Meshlet command + draw-descriptor lists; separate so gl_DrawID names a dense command.
	Global_Meshlet_Indirect_Command,
	Global_Meshlet_Draw_Descriptor,

	// Per-visible-instance Gpu_Instance_Meta read by the traditional vertex shader.
	Global_Instance_Meta,

	// Per-plant foliage wind inputs written by FoliageWindPrecompute.comp.
	Foliage_Wind_Plant,

	COUNT,
}

Gpu_Buffer_Entry :: struct {
	handle:    Gpu_Buffer_Handle, // 0 until the GPU backend creates it
	device_addr: u64,             // 0 until the backend resolves it
	size:      u64,               // current host-side allocation in bytes
	capacity:  u64,               // current GPU-side capacity in elements
	stride:    u32,               // sizeof(struct), used by shader-side indexing
}

// Owns the buffer registry and the FrameGlobalContext snapshot pushed at
// renderer_record_frame start.
Frame_Context_State :: struct {
	allocator:  runtime.Allocator,
	buffers:    [Gpu_Buffer_Kind.COUNT]Gpu_Buffer_Entry,
	// Second physical set of per-frame buffers, swapped each frame so frame N's
	// async compute cannot overwrite data frame N-1 is still drawing from.
	buffers_other: [Gpu_Buffer_Kind.COUNT]Gpu_Buffer_Entry,
	frame_ctx:  Gpu_Frame_Global_Context, // mirrored host state, uploaded each frame
	frame_idx:  u64,
}

// Whether a persistent buffer is duplicated per frame slot. The exposure pair is
// graphics-queue only, so it stays single-buffered to keep cross-frame adaptation.
gpu_buffer_is_per_slot :: proc(kind: Gpu_Buffer_Kind) -> bool {
	#partial switch kind {
	case .Exposure_Histogram, .Exposure_State, .COUNT:
		return false
	}
	return true
}

// Set by vulkan_init; only async compute overlap needs a second physical copy.
@(private)
PERSISTENT_BUFFERS_DOUBLE_BUFFERED: bool = true

@(private)
persistent_buffers_double_buffered :: #force_inline proc() -> bool {
	return PERSISTENT_BUFFERS_DOUBLE_BUFFERED
}

// Exchanges active/other buffer sets once per frame after the slot-completion
// wait; refresh_frame_addresses must run afterwards.
frame_context_swap_slot_buffers :: proc(state: ^Frame_Context_State) {
	if state == nil do return
	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT {break}
		if !gpu_buffer_is_per_slot(kind) || !persistent_buffers_double_buffered() do continue
		state.buffers[kind], state.buffers_other[kind] =
			state.buffers_other[kind], state.buffers[kind]
	}
}

// Initializes host-side state; backend hooks run later during module_register.
frame_context_init :: proc(state: ^Frame_Context_State, allocator := context.allocator) {
	validate_gctx_address_fields()
	state.allocator = allocator
	state.frame_idx = 0
	// INVALID_INDEX means no environment cube (shader uses analytic sky); zero aliases slot 0.
	state.frame_ctx.active_environment_index = INVALID_INDEX
	state.frame_ctx.ambient_strength = 1.0
	state.frame_ctx.emissive_strength = 1.0
	for &b in state.buffers {
		b = {}
	}
	for &b in state.buffers_other {
		b = {}
	}
}

// Frees host-side bookkeeping; backend tears down its own resources.
frame_context_destroy :: proc(state: ^Frame_Context_State) {
	state^ = {}
}

@(private)
Gctx_Address_Field :: struct {
	kind:   Gpu_Buffer_Kind,
	offset: uintptr,
}

// Maps each buffer kind to the Gpu_Frame_Global_Context address field it feeds.
@(private)
GCTX_ADDRESS_FIELDS := []Gctx_Address_Field {
	{.Global_Instance_Index, offset_of(Gpu_Frame_Global_Context, global_instance_index_buffer_addr)},
	{.Global_Indirect_Command, offset_of(Gpu_Frame_Global_Context, global_indirect_command_buffer_addr)},
	{.Global_Indirect_Command_Descriptor, offset_of(Gpu_Frame_Global_Context, global_indirect_command_desc_buffer_addr)},
	{.Global_Draw_Count, offset_of(Gpu_Frame_Global_Context, global_draw_count_buffer_addr)},
	{.Global_Model_Allocation, offset_of(Gpu_Frame_Global_Context, global_model_allocation_buffer_addr)},
	{.Global_Mesh_Allocation, offset_of(Gpu_Frame_Global_Context, global_mesh_allocation_buffer_addr)},
	{.Camera_Visible_Index, offset_of(Gpu_Frame_Global_Context, camera_visible_index_buffer_addr)},
	{.Camera_Pool, offset_of(Gpu_Frame_Global_Context, camera_buffer_addr)},
	{.Camera_Sparse_Map, offset_of(Gpu_Frame_Global_Context, camera_sparse_map_buffer_addr)},
	{.Transform_Pool, offset_of(Gpu_Frame_Global_Context, transform_buffer_addr)},
	{.Transform_Sparse_Map, offset_of(Gpu_Frame_Global_Context, transform_sparse_map_buffer_addr)},
	{.Transform_Model_Link, offset_of(Gpu_Frame_Global_Context, transform_model_link_buffer_addr)},
	{.Static_Chunk_Data, offset_of(Gpu_Frame_Global_Context, static_chunk_data_buffer_addr)},
	{.Static_Chunk_Visible_Index, offset_of(Gpu_Frame_Global_Context, static_chunk_visible_index_buffer_addr)},
	{.Static_Chunk_Count, offset_of(Gpu_Frame_Global_Context, static_chunk_count_buffer_addr)},
	{.Model_Address, offset_of(Gpu_Frame_Global_Context, model_address_buffer_addr)},
	{.Model_Pool, offset_of(Gpu_Frame_Global_Context, model_buffer_addr)},
	{.Model_Sparse_Map, offset_of(Gpu_Frame_Global_Context, model_sparse_map_buffer_addr)},
	{.Model_Count, offset_of(Gpu_Frame_Global_Context, model_count_buffer_addr)},
	{.Model_Visible_Index, offset_of(Gpu_Frame_Global_Context, model_visible_index_buffer_addr)},
	{.Material_Pool, offset_of(Gpu_Frame_Global_Context, material_buffer_addr)},
	{.Material_Lookup, offset_of(Gpu_Frame_Global_Context, material_lookup_buffer_addr)},
	{.Pipeline_Lookup, offset_of(Gpu_Frame_Global_Context, pipeline_lookup_buffer_addr)},
	{.Scene_AABB, offset_of(Gpu_Frame_Global_Context, scene_aabb_buffer_addr)},
	{.Morton_Keys, offset_of(Gpu_Frame_Global_Context, morton_keys_buffer_addr)},
	{.Morton_Values, offset_of(Gpu_Frame_Global_Context, morton_values_buffer_addr)},
	{.Morton_Chunk_Data, offset_of(Gpu_Frame_Global_Context, morton_chunk_data_buffer_addr)},
	{.Morton_Chunk_Indirect_Dispatch, offset_of(Gpu_Frame_Global_Context, morton_chunk_indirect_dispatch_addr)},
	{.Morton_Chunk_Indirect_Draw, offset_of(Gpu_Frame_Global_Context, morton_chunk_indirect_draw_addr)},
	{.Morton_Chunk_Visible_Indirect_Dispatch, offset_of(Gpu_Frame_Global_Context, morton_chunk_visible_indirect_dispatch_addr)},
	{.Morton_Chunk_Visible_Index, offset_of(Gpu_Frame_Global_Context, morton_chunk_visible_index_buffer_addr)},
	{.Morton_Chunk_Transforms_Index, offset_of(Gpu_Frame_Global_Context, morton_chunk_transforms_index_buffer_addr)},
	{.Direction_Light_Pool, offset_of(Gpu_Frame_Global_Context, direction_light_data_buffer_addr)},
	{.Point_Light_Pool, offset_of(Gpu_Frame_Global_Context, point_light_data_buffer_addr)},
	{.Spot_Light_Pool, offset_of(Gpu_Frame_Global_Context, spot_light_data_buffer_addr)},
	{.Light_Sparse_Map, offset_of(Gpu_Frame_Global_Context, light_sparse_map_buffer_addr)},
	{.Forward_Plus_Cluster_Range, offset_of(Gpu_Frame_Global_Context, forward_plus_cluster_range_buffer_addr)},
	{.Forward_Plus_Cluster_Point_Indices, offset_of(Gpu_Frame_Global_Context, forward_plus_cluster_point_index_list_buffer_addr)},
	{.Forward_Plus_Cluster_Spot_Indices, offset_of(Gpu_Frame_Global_Context, forward_plus_cluster_spot_index_list_buffer_addr)},
	{.Forward_Plus_Overflow_Count, offset_of(Gpu_Frame_Global_Context, forward_plus_overflow_count_buffer_addr)},
	{.Forward_Plus_Cluster_Total_Count, offset_of(Gpu_Frame_Global_Context, forward_plus_cluster_total_count_buffer_addr)},
	{.Skin_Model, offset_of(Gpu_Frame_Global_Context, skin_model_buffer_addr)},
	{.Skin_Instance, offset_of(Gpu_Frame_Global_Context, skin_instance_buffer_addr)},
	{.Skin_Instance_Sparse_Map, offset_of(Gpu_Frame_Global_Context, skin_instance_sparse_map_buffer_addr)},
	{.Skin_Palette, offset_of(Gpu_Frame_Global_Context, skin_palette_buffer_addr)},
	{.Particle_Emitter_Pool, offset_of(Gpu_Frame_Global_Context, particle_emitter_buffer_addr)},
	{.Particle_Instance, offset_of(Gpu_Frame_Global_Context, particle_instance_buffer_addr)},
	{.Particle_Indirect, offset_of(Gpu_Frame_Global_Context, particle_indirect_buffer_addr)},
	{.Static_Chunk_Instance_Index, offset_of(Gpu_Frame_Global_Context, static_chunk_instance_index_buffer_addr)},
	{.Static_Chunk_Claim, offset_of(Gpu_Frame_Global_Context, static_chunk_claim_buffer_addr)},
	{.Static_Chunk_Candidate_Index, offset_of(Gpu_Frame_Global_Context, static_chunk_candidate_index_buffer_addr)},
	{.Global_Meshlet_Indirect_Command, offset_of(Gpu_Frame_Global_Context, global_meshlet_command_buffer_addr)},
	{.Global_Meshlet_Draw_Descriptor, offset_of(Gpu_Frame_Global_Context, global_meshlet_draw_desc_buffer_addr)},
	{.Global_Instance_Meta, offset_of(Gpu_Frame_Global_Context, global_instance_meta_buffer_addr)},
}

@(private)
validate_gctx_address_fields :: proc() {
	seen: [Gpu_Buffer_Kind.COUNT]bool
	for entry in GCTX_ADDRESS_FIELDS {
		assert(entry.kind != .COUNT, "GCTX_ADDRESS_FIELDS must not contain .COUNT")
		assert(!seen[entry.kind], "GCTX_ADDRESS_FIELDS contains a duplicate kind")
		seen[entry.kind] = true
	}
}

// Copies every buffer device address into the matching Gpu_Frame_Global_Context
// field; call after the backend creates buffers or swaps an allocation.
refresh_frame_addresses :: proc(state: ^Frame_Context_State) {
	fc := &state.frame_ctx
	base := uintptr(fc)
	for entry in GCTX_ADDRESS_FIELDS {
		(cast(^u64)(base + entry.offset))^ = state.buffers[entry.kind].device_addr
	}
	// Legacy animation tables are never populated (skinning/rig passes replaced
	// them). Keep their addresses zero so shaders skip the lookups instead of
	// reading uninitialised device memory through a live grant address.
	fc.animation_address_buffer_addr = 0
	fc.animation_buffer_addr = 0
	fc.animation_sparse_map_buffer_addr = 0
}

// Translates runtime settings and frame counts into the FrameGlobalContext scalars.
@(private)
enable_flag :: #force_inline proc(b: bool) -> u32 { return b ? 1 : 0 }

update_frame_scalar_state :: proc(
	state: ^Frame_Context_State,
	settings: ^GPU_Runtime_Settings,
	main_camera, active_camera, cull_camera: u32,
	traditional_cmd_count, meshlet_cmd_count, indirect_cmd_count: u32,
	static_chunk_count, model_count, all_transforms, static_transforms: u32,
	screen_w, screen_h: f32,
	directional_lights, point_lights, spot_lights: u32,
	cluster_near, cluster_far: f32,
) {
	fc := &state.frame_ctx

	fc.screen_width  = screen_w
	fc.screen_height = screen_h

	fc.main_camera_entity   = main_camera
	fc.active_camera_entity = active_camera
	fc.cull_camera_entity   = cull_camera
	// Renderer resolves the dense indices after this scalar pass.
	fc.active_camera_dense  = INVALID_INDEX
	fc.cull_camera_dense    = INVALID_INDEX

	fc.global_indirect_command_count     = indirect_cmd_count
	fc.global_traditional_commands_count = traditional_cmd_count
	fc.global_meshlet_commands_count     = meshlet_cmd_count

	fc.static_chunk_count = static_chunk_count
	fc.model_count        = model_count

	fc.all_transform_count    = all_transforms
	fc.static_transform_count = static_transforms

	// Light culling dispatches one workgroup per tile; shading uses the same dimensions.
	fc.tile_size = FORWARD_PLUS_TILE_SIZE
	fc.cluster_slice_count = FORWARD_PLUS_CLUSTER_SLICES
	width  := u32(max(screen_w, 1))
	height := u32(max(screen_h, 1))
	fc.tile_count_x = (width  + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	fc.tile_count_y = (height + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	fc.cluster_near = cluster_near
	fc.cluster_far  = cluster_far
	// Set by the renderer after the scalar pass when GPU culling authored the meta table.
	fc.instance_meta_valid = 0

	fc.direction_light_count        = directional_lights
	fc.active_direction_light_count = directional_lights
	fc.point_light_count            = point_lights
	fc.spot_light_count             = spot_lights

	fc.enable_forward_plus_directional_lights = enable_flag(directional_lights > 0)
	fc.enable_forward_plus_point_lights       = enable_flag(point_lights > 0)
	fc.enable_forward_plus_spot_lights        = enable_flag(spot_lights > 0)

	fc.enable_meshlet_cone_culling    = enable_flag(settings.cone_culling)
	fc.enable_chunk_frustum_culling   = enable_flag(settings.frustum_culling)
	fc.enable_model_frustum_culling   = enable_flag(settings.frustum_culling)
	fc.enable_mesh_frustum_culling    = enable_flag(settings.frustum_culling)
	fc.enable_meshlet_frustum_culling = enable_flag(settings.frustum_culling)

	fc.enable_chunk_occlusion_culling   = enable_flag(settings.hiz_occlusion)
	fc.enable_model_occlusion_culling   = enable_flag(settings.hiz_occlusion)
	fc.enable_mesh_occlusion_culling    = enable_flag(settings.hiz_occlusion)
	fc.enable_meshlet_occlusion_culling = enable_flag(settings.hiz_occlusion)
}

frame_context_advance :: proc(state: ^Frame_Context_State) {
	state.frame_idx += 1
}

