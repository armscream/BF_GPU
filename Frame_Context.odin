// BF_GPU/Frame_Context.odin
//
// Host-side registry for every persistent GPU buffer the culling pipeline
// reads. It owns u64 device addresses, counts and flags only; the backend owns
// the VkBuffer / VkImage handles and keeps them alive.

package BF_GPU

import "base:runtime"

Gpu_Buffer_Handle :: distinct u64 // backend-defined (opaque); 0 == invalid
Gpu_Image_Handle   :: distinct u64 // backend-defined (opaque); 0 == invalid
Gpu_Image_View_Handle :: distinct u64 // backend-defined (opaque); 0 == invalid
Gpu_Sampler_Handle :: distinct u64 // backend-defined (opaque); 0 == invalid

GPU_IMAGE_INVALID    :: Gpu_Image_Handle(0)
GPU_IMAGE_VIEW_INVALID :: Gpu_Image_View_Handle(0)
GPU_SAMPLER_INVALID  :: Gpu_Sampler_Handle(0)

// Intended image usages; the backend translates them into VkImageUsageFlags and
// rejects combinations the device cannot honor.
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

// Subset of vk.Format the renderer uses. BC7 / BC5 support the .btex format's
// BC compression path; the backend rejects formats the device cannot honor.
Image_Format :: enum {
	Undefined,
	R8G8B8A8_Unorm,
	R8G8B8A8_Srgb,
	R8_Unorm,
	R8G8_Unorm,
	R16_Unorm,
	B8G8R8A8_Unorm,
	B8G8R8A8_Srgb,
	R16G16B16A16_Sfloat,
	B10G11R11_Ufloat,
	R32G32B32A32_Sfloat,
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

// Maps onto vk.ImageViewType.
Image_View_Kind :: enum {
	View_2D,
	View_2D_Array,
	View_Cube,
	View_Cube_Array,
	View_3D,
}

// Host-side view descriptor; the backend fills in VkImageViewCreateInfo.
Image_View_Description :: struct {
	image:      Gpu_Image_Handle,
	kind:       Image_View_Kind,
	format:     Image_Format,
	base_mip:   u32,
	mip_count:  u32,
	base_layer: u32,
	layer_count:u32,
	// samples must match the source image's sample count for multisampled
	// images; 0 (the zero value) behaves as single-sample.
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
	mip_count:   u32,
	usage:       Image_Usage,
	array_layers:u32,
	samples:     u32, // MSAA; 1 disables
	// cube marks the image as cube-compatible (array_layers must be 6).
	// The backend sets VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT so a
	// View_Cube view can be created from it.
	cube:        bool,
}

image_description_default :: proc(
	format: Image_Format,
	extent: Image_Extent_2D,
	usage:  Image_Usage,
) -> Image_Description {
	return Image_Description{
		format       = format,
		extent       = extent,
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

	// Compaction outputs (Stage 4). The compaction pass turns the sparse
	// loader-built command slots into a dense list: one
	// VkDrawIndexedIndirectCommand per non-empty draw group plus the
	// matching draw-descriptor index. The count buffer holds the dense
	// draw count the indirect-count draw reads.
	Global_Compact_Indirect_Command,
	Global_Compact_Indirect_Command_Descriptor,
	Global_Compact_Draw_Count,

	// Host-built draw group table. The per-scene-slot group mapping stays on the
	// host; no shader reads it, so it has no GPU buffer.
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

	// Skinned-model contract (Gpu_Skin.odin). Skin_Model is the per-asset
	// table the palette compute pass reads and the vertex shader resolves
	// through the model address; Skin_Palette holds one mat3x4 block per
	// skinned asset, written by the compute pass and read by the vertex
	// shader.
	Skin_Model,
	Skin_Palette,
	Skin_Clip,
	Skin_Instance,
	Skin_Instance_Sparse_Map,
	Anim_Params,
	Anim_Graph,
	Anim_State_Input,
	Anim_Runtime_State,

	Material_Pool,
	Material_Lookup,
	Pipeline_Lookup,

	// Forward+ lights (Stage 6, clustered in Stage 9b). Pools are dense per
	// light type; the sparse map is entity -> packed Gpu_Light_Ref. The
	// cluster buffers are written by the light culling compute pass and read
	// by the shading pass.
	Direction_Light_Pool,
	Point_Light_Pool,
	Spot_Light_Pool,
	// GPU particles (Stage 22): the host-written emitter pool and the
	// GPU-written instance/indirect buffers the simulation owns.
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

	// The single SSBO the culling / HiZ / Morton / shading shaders read
	// every frame. Holds the Gpu_Frame_Global_Context struct; pushed
	// each frame from the host-side mirror.
	Frame_Global_Context,

	// Post-processing chain (Stage 7). The histogram accumulates luminance bins
	// from the HDR target; the state buffer holds the adapted exposure the
	// composite reads. Both are GPU-only and seeded by the post chain.
	Exposure_Histogram,
	Exposure_State,

	// Host-written chunk-local -> render-slot mapping. Static_Chunk_Data's
	// first_entity_index indexes this list, so a chunk that reuses render slots
	// out of order still resolves the right transform / model / link.
	Static_Chunk_Instance_Index,

	// Per-render-slot claim tokens for multi-cell membership. The reset pass
	// clears it and the static-model cull atomically claims each slot so an
	// instance listed in several cells draws once.
	Static_Chunk_Claim,

	// Host-written candidate chunk ids for one frame. The static-chunk culling
	// pass reads these instead of indexing every chunk when the host octree
	// compaction is active (see Chunk_Hierarchy.odin).
	Static_Chunk_Candidate_Index,

	// Meshlet command + draw-descriptor lists (one per (mesh, lod) cluster
	// range). Kept apart from the traditional lists so the mesh task shader's
	// gl_DrawID names a dense meshlet command.
	Global_Meshlet_Indirect_Command,
	Global_Meshlet_Draw_Descriptor,

	// Per-visible-instance resolved indices (Gpu_Instance_Meta), written by the
	// geometry culling alongside Global_Instance_Index and read by the
	// traditional vertex shader.
	Global_Instance_Meta,

	COUNT,
}

Gpu_Buffer_Entry :: struct {
	handle:    Gpu_Buffer_Handle, // 0 until the GPU backend creates it
	device_addr: u64,             // 0 until the backend resolves it
	size:      u64,               // current host-side allocation in bytes
	capacity:  u64,               // current GPU-side capacity in elements
	stride:    u32,               // sizeof(struct), used by shader-side indexing
}

// Owns the buffer registry and the per-frame FrameGlobalContext snapshot that
// is pushed to the GPU at renderer_record_frame start.
Frame_Context_State :: struct {
	allocator:  runtime.Allocator,
	buffers:    [Gpu_Buffer_Kind.COUNT]Gpu_Buffer_Entry,
	// Second physical set of the per-frame buffers. The two arrays are swapped
	// at the start of every frame (frame_context_swap_slot_buffers), so frame
	// N records against its own set while frame N-1's GPU work still reads the
	// other one. Without this, the async compute submission of frame N would
	// overwrite the transform / visibility / command data frame N-1 is drawing
	// from, and the overlap would be impossible.
	buffers_other: [Gpu_Buffer_Kind.COUNT]Gpu_Buffer_Entry,
	frame_ctx:  Gpu_Frame_Global_Context, // mirrored host state, uploaded each frame
	frame_idx:  u64,
}

// gpu_buffer_is_per_slot reports whether a persistent buffer is duplicated per
// frame slot. Everything the upload pass or the culling chain writes is
// duplicated so the compute submission of frame N cannot clobber what frame
// N-1 is reading. The exposure pair is written and read only by the graphics
// queue's post chain, so it stays single-buffered and keeps its cross-frame
// adaptation state (duplicating it would make each slot adapt independently).
gpu_buffer_is_per_slot :: proc(kind: Gpu_Buffer_Kind) -> bool {
	#partial switch kind {
	case .Exposure_Histogram, .Exposure_State, .COUNT:
		return false
	}
	return true
}

// Set by vulkan_init. Only async compute overlaps the culling chain with the
// previous frame's draw, and only that overlap needs a second physical copy of
// every persistent buffer; a single queue serialises submissions, so one copy
// is enough.
@(private)
PERSISTENT_BUFFERS_DOUBLE_BUFFERED: bool = true

@(private)
persistent_buffers_double_buffered :: #force_inline proc() -> bool {
	return PERSISTENT_BUFFERS_DOUBLE_BUFFERED
}

// Exchanges the active and other physical buffer set once per frame, after the
// slot-completion wait. refresh_frame_addresses must run afterwards so the
// mirror carries this frame's addresses.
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
	state.allocator = allocator
	state.frame_idx = 0
	// 0xFFFFFFFF means "no environment cube"; the shader then uses its
	// analytic sky. Zero would alias bindless cube slot 0.
	state.frame_ctx.active_environment_index = INVALID_INDEX
	for &b in state.buffers {
		b = {}
	}
	for &b in state.buffers_other {
		b = {}
	}
}

// Frees host-side bookkeeping; the backend tears down its own resources.
frame_context_destroy :: proc(state: ^Frame_Context_State) {
	state^ = {}
}

@(private)
gctx_buffer_addrs := []Gpu_Buffer_Kind {
	.Global_Instance_Index,
	.Global_Indirect_Command,
	.Global_Indirect_Command_Descriptor,
	.Global_Draw_Count,
	.Global_Model_Allocation,
	.Global_Mesh_Allocation,
	.Camera_Visible_Index,
	.Camera_Pool,
	.Camera_Sparse_Map,
	.Transform_Pool,
	.Transform_Sparse_Map,
	.Transform_Model_Link,
	.Static_Chunk_Data,
	.Static_Chunk_Visible_Index,
	.Static_Chunk_Count,
	.Model_Address,
	.Model_Pool,
	.Model_Sparse_Map,
	.Model_Count,
	.Model_Visible_Index,
	.Animation_Address,
	.Animation_Pool,
	.Animation_Sparse_Map,
	.Material_Pool,
	.Material_Lookup,
	.Pipeline_Lookup,
	.Scene_AABB,
	.Morton_Keys,
	.Morton_Values,
	.Morton_Chunk_Data,
	.Morton_Chunk_Indirect_Dispatch,
	.Morton_Chunk_Indirect_Draw,
	.Morton_Chunk_Visible_Indirect_Dispatch,
	.Morton_Chunk_Visible_Index,
	.Morton_Chunk_Transforms_Index,
	.Direction_Light_Pool,
	.Point_Light_Pool,
	.Spot_Light_Pool,
	.Light_Sparse_Map,
	.Forward_Plus_Cluster_Range,
	.Forward_Plus_Cluster_Point_Indices,
	.Forward_Plus_Cluster_Spot_Indices,
	.Forward_Plus_Overflow_Count,
	.Forward_Plus_Cluster_Total_Count,
	.Skin_Model,
	.Skin_Instance,
	.Skin_Instance_Sparse_Map,
	.Skin_Palette,
	.Particle_Emitter_Pool,
	.Particle_Instance,
	.Particle_Indirect,
	.Static_Chunk_Instance_Index,
	.Static_Chunk_Claim,
	.Static_Chunk_Candidate_Index,
	.Global_Meshlet_Indirect_Command,
	.Global_Meshlet_Draw_Descriptor,
	.Global_Instance_Meta,
}

// Copies every buffer device address into the matching
// Gpu_Frame_Global_Context field. Call after the backend creates its buffers
// or swaps an allocation.
refresh_frame_addresses :: proc(state: ^Frame_Context_State) {
	fc := &state.frame_ctx
	for kind, idx in gctx_buffer_addrs {
		addr := state.buffers[kind].device_addr
		switch idx {
		case 0:  fc.global_instance_index_buffer_addr = addr
		case 1:  fc.global_indirect_command_buffer_addr = addr
		case 2:  fc.global_indirect_command_desc_buffer_addr = addr
		case 3:  fc.global_draw_count_buffer_addr = addr
		case 4:  fc.global_model_allocation_buffer_addr = addr
		case 5:  fc.global_mesh_allocation_buffer_addr = addr
		case 6:  fc.camera_visible_index_buffer_addr = addr
		case 7:  fc.camera_buffer_addr = addr
		case 8:  fc.camera_sparse_map_buffer_addr = addr
		case 9:  fc.transform_buffer_addr = addr
		case 10: fc.transform_sparse_map_buffer_addr = addr
		case 11: fc.transform_model_link_buffer_addr = addr
		case 12: fc.static_chunk_data_buffer_addr = addr
		case 13: fc.static_chunk_visible_index_buffer_addr = addr
		case 14: fc.static_chunk_count_buffer_addr = addr
		case 15: fc.model_address_buffer_addr = addr
		case 16: fc.model_buffer_addr = addr
		case 17: fc.model_sparse_map_buffer_addr = addr
		case 18: fc.model_count_buffer_addr = addr
		case 19: fc.model_visible_index_buffer_addr = addr
		case 20: fc.animation_address_buffer_addr = addr
		case 21: fc.animation_buffer_addr = addr
		case 22: fc.animation_sparse_map_buffer_addr = addr
		case 23: fc.material_buffer_addr = addr
		case 24: fc.material_lookup_buffer_addr = addr
		case 25: fc.pipeline_lookup_buffer_addr = addr
		case 26: fc.scene_aabb_buffer_addr = addr
		case 27: fc.morton_keys_buffer_addr = addr
		case 28: fc.morton_values_buffer_addr = addr
		case 29: fc.morton_chunk_data_buffer_addr = addr
		case 30: fc.morton_chunk_indirect_dispatch_addr = addr
		case 31: fc.morton_chunk_indirect_draw_addr = addr
		case 32: fc.morton_chunk_visible_indirect_dispatch_addr = addr
		case 33: fc.morton_chunk_visible_index_buffer_addr = addr
		case 34: fc.morton_chunk_transforms_index_buffer_addr = addr
		case 35: fc.direction_light_data_buffer_addr = addr
		case 36: fc.point_light_data_buffer_addr = addr
		case 37: fc.spot_light_data_buffer_addr = addr
		case 38: fc.light_sparse_map_buffer_addr = addr
		case 39: fc.forward_plus_cluster_range_buffer_addr = addr
		case 40: fc.forward_plus_cluster_point_index_list_buffer_addr = addr
		case 41: fc.forward_plus_cluster_spot_index_list_buffer_addr = addr
		case 42: fc.forward_plus_overflow_count_buffer_addr = addr
		case 43: fc.forward_plus_cluster_total_count_buffer_addr = addr
		case 44: fc.skin_model_buffer_addr = addr
		case 45: fc.skin_instance_buffer_addr = addr
		case 46: fc.skin_instance_sparse_map_buffer_addr = addr
		case 47: fc.skin_palette_buffer_addr = addr
		case 48: fc.particle_emitter_buffer_addr = addr
		case 49: fc.particle_instance_buffer_addr = addr
		case 50: fc.particle_indirect_buffer_addr = addr
		case 51: fc.static_chunk_instance_index_buffer_addr = addr
		case 52: fc.static_chunk_claim_buffer_addr = addr
		case 53: fc.static_chunk_candidate_index_buffer_addr = addr
		case 54: fc.global_meshlet_command_buffer_addr = addr
		case 55: fc.global_meshlet_draw_desc_buffer_addr = addr
		case 56: fc.global_instance_meta_buffer_addr = addr
		}
	}
}

// Called once per frame after extraction: translates runtime settings and this
// frame's counts into the FrameGlobalContext scalars the culling shaders read.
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

	fc.global_indirect_command_count     = indirect_cmd_count
	fc.global_traditional_commands_count = traditional_cmd_count
	fc.global_meshlet_commands_count     = meshlet_cmd_count

	fc.static_chunk_count = static_chunk_count
	fc.model_count        = model_count

	fc.all_transform_count    = all_transforms
	fc.static_transform_count = static_transforms

	// Light culling dispatches one workgroup per tile; shading resolves its
	// tile from gl_FragCoord with the same dimensions.
	fc.tile_size = FORWARD_PLUS_TILE_SIZE
	fc.cluster_slice_count = FORWARD_PLUS_CLUSTER_SLICES
	width  := u32(max(screen_w, 1))
	height := u32(max(screen_h, 1))
	fc.tile_count_x = (width  + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	fc.tile_count_y = (height + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	fc.cluster_near = cluster_near
	fc.cluster_far  = cluster_far
	// The renderer sets this after the scalar pass when the GPU culling authored
	// the instance meta table; the CPU bridge leaves it zero.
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

