// Engine/src/Modules/BF_GPU/Extension.odin
//
// Generic renderer extension ABI. Extensions receive a
// Renderer_Extension_Point from the service registry, register a
// Renderer_Extension_Desc, and use the host vtable for targets, buffers,
// pipelines, scene views and post-processing passes. The core renderer has no
// feature-specific view of what extensions draw.
package BF_GPU

import vk "vendor:vulkan"

EXTENSION_ABI_VERSION :: u32(2)

// extension_vk_format maps an extension-facing Image_Format to its Vulkan format.
extension_vk_format :: proc(format: Image_Format) -> vk.Format {
	return image_format_to_vk(format)
}

Extension_Target_Handle :: distinct u32
Extension_Buffer_Handle :: distinct u32
Extension_Sampler_Handle :: distinct u32
EXTENSION_TARGET_INVALID :: Extension_Target_Handle(0)
EXTENSION_BUFFER_INVALID :: Extension_Buffer_Handle(0)
EXTENSION_SAMPLER_INVALID :: Extension_Sampler_Handle(0)

// Reserved handles aliasing the renderer's primary targets. Extensions may
// read them with target_info / blit_target and sample their bindless indices.
EXTENSION_TARGET_CORE_HDR   :: Extension_Target_Handle(1)
EXTENSION_TARGET_CORE_LDR   :: Extension_Target_Handle(2)
EXTENSION_TARGET_CORE_DEPTH :: Extension_Target_Handle(3)

Extension_Target_Extent :: enum u8 {
	Fixed,
	Render_Extent,
	Swapchain_Extent,
}

Extension_Target_Desc :: struct {
	api_version: u32,
	size:        u32,
	format:      Image_Format,
	extent_mode: Extension_Target_Extent,
	width:       u32,
	height:      u32,
	samples:     u32,
	usage:       Image_Usage,
	bindless:    bool,
}

Extension_Target_Info :: struct {
	handle:             Extension_Target_Handle,
	gpu_handle:         Gpu_Image_Handle,
	image:              vk.Image,
	// Attachment view. For depth targets this includes stencil.
	view:               vk.ImageView,
	// Depth-only view for sampling; equals `view` for colour targets.
	sample_view:        vk.ImageView,
	extent:             vk.Extent2D,
	format:             Image_Format,
	vk_format:          vk.Format,
	layout:             vk.ImageLayout,
	bindless_index:     u32,
}

Extension_Buffer_Desc :: struct {
	api_version: u32,
	size:        u32,
	size_bytes:  u64,
	slots:       u32,
}

Extension_Buffer_Handle_Info :: struct {
	handle:     Extension_Buffer_Handle,
	size_bytes: u64,
	slots:      u32,
}

Extension_Sampler_Desc :: struct {
	api_version:     u32,
	size:            u32,
	min_filter:      Sampler_Filter,
	mag_filter:      Sampler_Filter,
	mipmap_mode:     Sampler_Filter,
	address_u:       Sampler_Address_Mode,
	address_v:       Sampler_Address_Mode,
	address_w:       Sampler_Address_Mode,
	max_anisotropy:  f32,
	max_lod:         f32,
	min_lod:         f32,
}

Extension_Sampler_Info :: struct {
	handle:         Extension_Sampler_Handle,
	bindless_index: u32,
}

// Extension_Shader_Pipeline_Desc builds a graphics or compute pipeline against
// the renderer's standard descriptor layouts (set 0/1/2, including bindless
// resources) so extension shaders can sample bindless indices directly.
// Shader handles are the rawptr values returned by compile_shader; the caller
// keeps them alive until after destroy_pipeline.
Extension_Shader_Pipeline_Desc :: struct {
	api_version:          u32,
	size:                 u32,
	name:                 cstring,
	vertex_shader:        rawptr,
	fragment_shader:      rawptr,
	compute_shader:       rawptr,
	task_shader:          rawptr,
	mesh_shader:          rawptr,
	push_constant_size:   u32,
	color_format:         vk.Format,
	has_color:            bool,
	depth_format:         vk.Format,
	samples:              u32,
	depth_test:           bool,
	depth_write:          bool,
	depth_compare:        vk.CompareOp,
	depth_bias_constant:  f32,
	depth_bias_slope:     f32,
	cull_mode:            vk.CullModeFlags,
	front_face:           vk.FrontFace,
	blend_enable:         bool,
	alpha_to_coverage:    bool,
}

// Describes one scene-geometry pass rendered into an extension target.
// nil color_pipeline selects the renderer's standard traditional scene
// pipelines; non-nil renders the opaque bucket with the supplied pipeline
// (used by optics-style material G-buffers). depth_pipeline overrides the core
// depth-only prepass used when depth_prepass is set. disable_forward_plus skips
// the main-camera Forward+ clusters (invalid for an alternate camera) and makes
// the shading loops scan the full point/spot pools instead.
Extension_Scene_Pass_Desc :: struct {
	api_version:          u32,
	size:                 u32,
	cmd:                  vk.CommandBuffer,
	color_target:         Extension_Target_Handle,
	depth_target:         Extension_Target_Handle,
	color_clear:          [4]f32,
	depth_clear:          f32,
	color_pipeline:       rawptr,
	depth_pipeline:       rawptr,
	terrain_pipeline:     rawptr,
	camera_entity:        u32,
	screen_w:             f32,
	screen_h:             f32,
	use_view_context:     bool,
	disable_forward_plus: bool,
	include_opaque:       bool,
	include_sky:          bool,
	include_transparent:  bool,
	include_terrain:      bool,
	depth_prepass:        bool,
}

Extension_Composite_Desc :: struct {
	api_version:        u32,
	size:               u32,
	cmd:                vk.CommandBuffer,
	source_target:      Extension_Target_Handle,
	depth_target:       Extension_Target_Handle,
	dest_target:        Extension_Target_Handle,
	uv_scale:           f32,
	display_px_ratio:   f32,
	use_exposure_state: bool,
	// Optional camera/context override for secondary views (scope resolve).
	// When use_view_context is set the host uploads a patched frame context
	// with the supplied camera/entity/dimensions for this composite.
	use_view_context:    bool,
	camera_entity:       u32,
	screen_w:            f32,
	screen_h:            f32,
	disable_forward_plus: bool,
	depth_is_sampled:     bool,
	frame_context_addr:  u64,
	exposure_state_addr: u64,
}

Extension_Frame_Info :: struct {
	api_version:          u32,
	cmd:                  vk.CommandBuffer,
	frame_slot:           int,
	image_index:          u32,
	render_extent:        vk.Extent2D,
	swapchain_extent:     vk.Extent2D,
	dt:                   f32,
	time:                 f32,
	exposure:             f32,
	exposure_state_addr:  u64,
	frame_context_addr:   u64,
	bloom_active:         bool,
	bloom_strength:       f32,
	display_px_per_target: f32,
	hdr_target:           Extension_Target_Handle,
	ldr_target:           Extension_Target_Handle,
	depth_target:         Extension_Target_Handle,
	hdr_bindless:         u32,
	depth_bindless:       u32,
	bloom_bindless:       u32,
	ldr_bindless:         u32,
	debug_view:           u32,
	// Generic display-referred post configuration the renderer applied in its
	// composite. Extensions resolving their own secondary view composites use
	// the same tonemap/grade so the result matches the main image.
	tonemap:              u32,
	color_saturation:     f32,
	color_contrast:       f32,
	color_brightness:     f32,
	color_gamma:          f32,
	color_tint:           [3]f32,
	vignette_intensity:   f32,
	vignette_radius:      f32,
}

Extension_Output_Pass :: struct {
	cmd:        vk.CommandBuffer,
	frame_slot: int,
	info:       Extension_Target_Info,
}

Extension_Camera_Info :: struct {
	camera: Gpu_Camera,
	entity: u32,
}

Extension_Meshlet_Pipeline_Desc :: struct {
	api_version:        u32,
	size:               u32,
	task_shader:        cstring,
	mesh_shader:        cstring,
	max_meshlets_per_wg: u32,
	supports_cull:      bool,
}

Renderer_Extension_Hooks :: struct {
	on_prepare:             proc(user: rawptr, frame_slot: int, dt, time: f32) -> bool,
	on_scene_cameras:       proc(user: rawptr) -> bool,
	on_geometry_complete:   proc(user: rawptr, info: ^Extension_Frame_Info) -> bool,
	on_before_composite:    proc(user: rawptr, info: ^Extension_Frame_Info) -> bool,
	// Runs after the generic composite wrote the display-referred LDR target.
	// The extension may read ldr_bindless and write back through host.blit_target
	// into ldr_target (or simply record its own targets).
	on_after_composite:     proc(user: rawptr, info: ^Extension_Frame_Info) -> bool,
	// Optional: true when on_after_composite will actually write the LDR target
	// this frame. nil keeps the old behaviour (always active).
	post_active:            proc(user: rawptr) -> bool,
	on_frame_end:           proc(user: rawptr, cmd: vk.CommandBuffer) -> bool,
	on_shutdown:            proc(user: rawptr),
}

Renderer_Extension_Desc :: struct {
	api_version: u32,
	size:        u32,
	name:        cstring,
	user:        rawptr,
	on_renderer_init: proc(user: rawptr, host: ^Renderer_Extension_Host) -> bool,
	hooks:       Renderer_Extension_Hooks,
}

// Renderer_Extension_Host is the renderer-provided vtable passed to extensions
// in on_renderer_init. All handles are owned by the host; extensions never
// retain raw Vulkan handles across frames.
Renderer_Extension_Host :: struct {
	// Shaders and pipelines.
	register_shader_root:   proc(root, precompiled_root: cstring) -> bool,
	compile_shader:         proc(path, stage, defines: cstring) -> rawptr,
	compile_shader_source:  proc(source, stage, tag: cstring) -> rawptr,
	destroy_shader:         proc(shader: rawptr),
	create_pipeline:        proc(desc: ^Extension_Shader_Pipeline_Desc) -> rawptr,
	destroy_pipeline:       proc(pipeline: rawptr),
	pipeline_bind:          proc(cmd: vk.CommandBuffer, pipeline: rawptr, frame_slot: int) -> bool,
	push_constants:         proc(cmd: vk.CommandBuffer, pipeline: rawptr, data: rawptr, size: u32, stages: vk.ShaderStageFlags) -> bool,
	draw_fullscreen:        proc(cmd: vk.CommandBuffer, pipeline: rawptr, pc: rawptr, pc_size: u32, frame_slot: int) -> bool,
	dispatch_compute:       proc(cmd: vk.CommandBuffer, pipeline: rawptr, pc: rawptr, pc_size: u32, x, y, z: u32, frame_slot: int) -> bool,
	compute_barrier:        proc(cmd: vk.CommandBuffer),
	register_meshlet_pipeline: proc(desc: ^Extension_Meshlet_Pipeline_Desc) -> bool,

	// Targets and buffers.
	create_target:          proc(desc: ^Extension_Target_Desc) -> Extension_Target_Handle,
	destroy_target:         proc(handle: Extension_Target_Handle),
	target_info:            proc(handle: Extension_Target_Handle, out: ^Extension_Target_Info) -> bool,
	upload_target:          proc(handle: Extension_Target_Handle, data: rawptr, size: u64) -> bool,
	transition_target:      proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle, layout: vk.ImageLayout) -> bool,
	blit_target:            proc(cmd: vk.CommandBuffer, src, dst: Extension_Target_Handle) -> bool,
	begin_color_target:     proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle, clear: [4]f32) -> bool,
	end_color_target:       proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle) -> bool,
	begin_output_pass:      proc(cmd: vk.CommandBuffer, clear: [4]f32) -> (^Extension_Output_Pass, bool),
	end_output_pass:        proc(pass: ^Extension_Output_Pass),
	create_buffer:          proc(desc: ^Extension_Buffer_Desc) -> Extension_Buffer_Handle,
	destroy_buffer:         proc(handle: Extension_Buffer_Handle),
	write_buffer:           proc(handle: Extension_Buffer_Handle, slot: u32, data: rawptr, size: u64) -> bool,
	buffer_address:         proc(handle: Extension_Buffer_Handle, slot: u32) -> u64,
	create_sampler:         proc(desc: ^Extension_Sampler_Desc) -> Extension_Sampler_Handle,
	destroy_sampler:        proc(handle: Extension_Sampler_Handle),
	sampler_bindless:       proc(handle: Extension_Sampler_Handle) -> u32,
	core_format:            proc(name: cstring, out: ^Image_Format) -> bool,

	// Scene views and composite helpers.
	scene_pass:             proc(desc: ^Extension_Scene_Pass_Desc) -> bool,
	composite_view:         proc(desc: ^Extension_Composite_Desc) -> bool,
	get_main_camera:        proc(out: ^Extension_Camera_Info) -> bool,
	add_secondary_camera:   proc(proj_vulkan: ^[16]f32, near, far: f32, out_dense, out_entity: ^u32) -> bool,
	get_frame_context_addr: proc() -> u64,
	// Capability queries so feature extensions can adapt to renderer state.
	aux_view_supported:     proc() -> bool,
	view_panes_active:      proc() -> bool,
	// Drains the device so an extension can safely replace resources that may
	// still be referenced by the previous submission.
	wait_idle:              proc(),
	// Copies a parameter block into the renderer's per-frame scratch memory and
	// returns its device address (0 on failure). Extensions push the address as
	// an 8-byte push constant and read the block through a buffer reference.
	alloc_params:           proc(data: rawptr, size: u32) -> u64,
}
