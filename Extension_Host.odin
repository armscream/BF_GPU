// Engine/src/Modules/BF_GPU/Extension_Host.odin
//
// Host implementation behind Renderer_Extension_Host and
// Renderer_Extension_Point. Owns extension registrations, targets, buffers,
// pipelines, scene passes and post hooks so extensions never retain raw
// renderer state across frames.
package BF_GPU

import "core:log"
import "core:mem"
import "core:strings"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"
import mth "../../Core/BF_Math"

Registered_Extension :: struct {
	name:          string,
	user:          rawptr,
	on_renderer_init: proc(user: rawptr, host: ^Renderer_Extension_Host) -> bool,
	hooks:         Renderer_Extension_Hooks,
	initialized:   bool,
	failed:        bool,
}

Extension_Target_Entry :: struct {
	handle:          Extension_Target_Handle,
	desc:            Extension_Target_Desc,
	image_handle:    Gpu_Image_Handle,
	image:           vk.Image,
	view:            vk.ImageView,
	sample_view:     vk.ImageView,
	owns_sample_view: bool,
	extent:          vk.Extent2D,
	format:          Image_Format,
	vk_format:       vk.Format,
	layout:          vk.ImageLayout,
	bindless_index:  u32,
	bindless_bound:  bool,
	depth_like:      bool,
}

Extension_Buffer_Entry :: struct {
	handle:     Extension_Buffer_Handle,
	size_bytes: u64,
	slots:      u32,
	buffers:    []Vulkan_Buffer,
	mapped:     []rawptr,
}

Extension_Sampler_Entry :: struct {
	handle:         Extension_Sampler_Handle,
	gpu_handle:     Gpu_Sampler_Handle,
	bindless_index: u32,
	bound:          bool,
}

Extension_Host_State :: struct {
	host:                  Renderer_Extension_Host,
	host_ready:            bool,
	renderer_ready:        bool,
	extensions:            [dynamic]Registered_Extension,
	next_target:           u32,
	targets:               map[Extension_Target_Handle]^Extension_Target_Entry,
	next_buffer:           u32,
	buffers:               map[Extension_Buffer_Handle]^Extension_Buffer_Entry,
	next_sampler:          u32,
	samplers:              map[Extension_Sampler_Handle]^Extension_Sampler_Entry,
	meshlet_desc:          Meshlet_Pipeline_Descriptor,
	meshlet_desc_valid:    bool,
	meshlet_name:          string,
	meshlet_task:          string,
	meshlet_mesh:          string,
	secondary_count:       u32,
	secondary_max_entity:  u32,
	depth_bindless_handle: Gpu_Image_Handle,
	depth_bindless_view:   vk.ImageView,
	// Dedicated composite descriptor pool/sets for Extension_Host.composite_view.
	composite_pool:        vk.DescriptorPool,
	composite_sets:        [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
}

EXTENSION_HOST_STATE: Extension_Host_State

extension_host_vtable_init :: proc() {
	h := &EXTENSION_HOST_STATE.host
	h.register_shader_root   = extension_host_register_shader_root
	h.compile_shader         = extension_host_compile_shader
	h.compile_shader_source  = extension_host_compile_shader_source
	h.destroy_shader         = extension_host_destroy_shader
	h.create_pipeline        = extension_host_create_pipeline
	h.destroy_pipeline       = extension_host_destroy_pipeline
	h.pipeline_bind          = extension_host_pipeline_bind
	h.push_constants         = extension_host_push_constants
	h.draw_fullscreen        = extension_host_draw_fullscreen
	h.dispatch_compute       = extension_host_dispatch_compute
	h.compute_barrier        = extension_host_compute_barrier
	h.register_meshlet_pipeline = extension_host_register_meshlet_pipeline

	h.create_target          = extension_host_create_target
	h.destroy_target         = extension_host_destroy_target
	h.target_info            = extension_host_target_info
	h.upload_target          = extension_host_upload_target
	h.transition_target      = extension_host_transition_target
	h.blit_target            = extension_host_blit_target
	h.begin_color_target     = extension_host_begin_color_target
	h.end_color_target       = extension_host_end_color_target
	h.begin_output_pass      = extension_host_begin_output_pass
	h.end_output_pass        = extension_host_end_output_pass
	h.create_buffer          = extension_host_create_buffer
	h.destroy_buffer         = extension_host_destroy_buffer
	h.write_buffer           = extension_host_write_buffer
	h.buffer_address         = extension_host_buffer_address
	h.create_sampler         = extension_host_create_sampler
	h.destroy_sampler        = extension_host_destroy_sampler
	h.sampler_bindless       = extension_host_sampler_bindless
	h.core_format            = extension_host_core_format

	h.scene_pass             = extension_host_scene_pass
	h.composite_view         = extension_host_composite_view
	h.get_main_camera        = extension_host_get_main_camera
	h.add_secondary_camera   = extension_host_add_secondary_camera
	h.get_frame_context_addr = extension_host_get_frame_context_addr
	h.aux_view_supported    = extension_host_aux_view_supported
	h.view_panes_active     = extension_host_view_panes_active
	h.wait_idle              = extension_host_wait_idle
	EXTENSION_HOST_STATE.host_ready = true
}

extension_host_ensure :: proc() {
	if !EXTENSION_HOST_STATE.host_ready {
		extension_host_vtable_init()
	}
	if EXTENSION_HOST_STATE.extensions == nil {
		EXTENSION_HOST_STATE.extensions = make([dynamic]Registered_Extension, 0, 4, context.allocator)
	}
	if EXTENSION_HOST_STATE.targets == nil {
		EXTENSION_HOST_STATE.targets = make(map[Extension_Target_Handle]^Extension_Target_Entry, 16, context.allocator)
	}
	if EXTENSION_HOST_STATE.buffers == nil {
		EXTENSION_HOST_STATE.buffers = make(map[Extension_Buffer_Handle]^Extension_Buffer_Entry, 8, context.allocator)
	}
	if EXTENSION_HOST_STATE.samplers == nil {
		EXTENSION_HOST_STATE.samplers = make(map[Extension_Sampler_Handle]^Extension_Sampler_Entry, 4, context.allocator)
	}
	if EXTENSION_HOST_STATE.next_target == 0 do EXTENSION_HOST_STATE.next_target = 4
	if EXTENSION_HOST_STATE.next_buffer == 0 do EXTENSION_HOST_STATE.next_buffer = 1
	if EXTENSION_HOST_STATE.next_sampler == 0 do EXTENSION_HOST_STATE.next_sampler = 1
}

extension_find_extension :: proc(name: string) -> (index: int, found: bool) {
	for ext, i in EXTENSION_HOST_STATE.extensions {
		if ext.name == name do return i, true
	}
	return -1, false
}

extension_is_registered :: proc(name: string) -> bool {
	_, found := extension_find_extension(name)
	return found
}

extension_register :: proc(desc: ^Renderer_Extension_Desc) -> bool {
	extension_host_ensure()
	if desc == nil || desc.name == nil do return false
	name := string(desc.name)
	if len(name) == 0 do return false
	if _, exists := extension_find_extension(name); exists {
		log.warnf("[BF_GPU] extension '%s' already registered", name)
		return false
	}
	if desc.api_version != EXTENSION_ABI_VERSION {
		log.errorf(
			"[BF_GPU] extension '%s' ABI version %d does not match %d",
			name, desc.api_version, EXTENSION_ABI_VERSION,
		)
		return false
	}
	entry := Registered_Extension {
		name             = strings.clone(name, context.allocator),
		user             = desc.user,
		on_renderer_init = desc.on_renderer_init,
		hooks            = desc.hooks,
	}
	append(&EXTENSION_HOST_STATE.extensions, entry)
	log.infof("[BF_GPU] extension registered: %s", name)

	if EXTENSION_HOST_STATE.renderer_ready && entry.on_renderer_init != nil {
		if !entry.on_renderer_init(entry.user, &EXTENSION_HOST_STATE.host) {
			log.errorf("[BF_GPU] extension '%s' failed on_renderer_init", name)
			idx, _ := extension_find_extension(name)
			ordered_remove(&EXTENSION_HOST_STATE.extensions, idx)
			delete(entry.name)
			return false
		}
		EXTENSION_HOST_STATE.extensions[len(EXTENSION_HOST_STATE.extensions) - 1].initialized = true
	}
	return true
}

extension_unregister :: proc(name: cstring) -> bool {
	if name == nil do return false
	extension_host_ensure()
	target := string(name)
	idx, found := extension_find_extension(target)
	if !found do return false
	entry := EXTENSION_HOST_STATE.extensions[idx]
	if entry.initialized && entry.hooks.on_shutdown != nil {
		entry.hooks.on_shutdown(entry.user)
	}
	ordered_remove(&EXTENSION_HOST_STATE.extensions, idx)
	delete(entry.name)
	return true
}

// extension_host_notify_renderer_ready is called at the end of renderer_init
// and runs on_renderer_init for extensions that registered before the renderer
// finished initializing.
extension_host_notify_renderer_ready :: proc() -> bool {
	extension_host_ensure()
	EXTENSION_HOST_STATE.renderer_ready = true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.initialized || ext.failed || ext.on_renderer_init == nil do continue
		if !ext.on_renderer_init(ext.user, &EXTENSION_HOST_STATE.host) {
			log.errorf("[BF_GPU] extension '%s' failed on_renderer_init", ext.name)
			ext.failed = true
			continue
		}
		ext.initialized = true
	}
	return true
}

extension_host_shutdown :: proc() {
	if !EXTENSION_HOST_STATE.host_ready do return

	// Device may still hold extension-owned resources.
	if BF_GPU_STATE.vulkan.device != nil {
		vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}

	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.initialized && ext.hooks.on_shutdown != nil {
			ext.hooks.on_shutdown(ext.user)
		}
		ext.initialized = false
	}

	for _, entry in EXTENSION_HOST_STATE.targets {
		extension_target_destroy_entry(entry)
		free(entry)
	}
	clear(&EXTENSION_HOST_STATE.targets)

	for _, entry in EXTENSION_HOST_STATE.buffers {
		extension_buffer_destroy_entry(entry)
		free(entry)
	}
	clear(&EXTENSION_HOST_STATE.buffers)

	for _, entry in EXTENSION_HOST_STATE.samplers {
		if entry.bound && entry.gpu_handle != GPU_SAMPLER_INVALID {
			_ = vulkan_descriptor_unbind_sampler(entry.gpu_handle)
		}
		if entry.gpu_handle != GPU_SAMPLER_INVALID {
			vulkan_backend_destroy_sampler(entry.gpu_handle)
		}
		free(entry)
	}
	clear(&EXTENSION_HOST_STATE.samplers)

	if EXTENSION_HOST_STATE.meshlet_desc_valid {
		if len(EXTENSION_HOST_STATE.meshlet_task) > 0 do delete(EXTENSION_HOST_STATE.meshlet_task)
		if len(EXTENSION_HOST_STATE.meshlet_mesh) > 0 do delete(EXTENSION_HOST_STATE.meshlet_mesh)
		if len(EXTENSION_HOST_STATE.meshlet_name) > 0 do delete(EXTENSION_HOST_STATE.meshlet_name)
		EXTENSION_HOST_STATE.meshlet_desc = {}
		EXTENSION_HOST_STATE.meshlet_desc_valid = false
		EXTENSION_HOST_STATE.meshlet_task = ""
		EXTENSION_HOST_STATE.meshlet_mesh = ""
		EXTENSION_HOST_STATE.meshlet_name = ""
	}

	if EXTENSION_HOST_STATE.composite_pool != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, EXTENSION_HOST_STATE.composite_pool, nil)
		EXTENSION_HOST_STATE.composite_pool = {}
		EXTENSION_HOST_STATE.composite_sets = {}
	}

	EXTENSION_HOST_STATE.depth_bindless_handle = GPU_IMAGE_INVALID
	EXTENSION_HOST_STATE.depth_bindless_view = {}
	EXTENSION_HOST_STATE.renderer_ready = false
}

// ---------------------------------------------------------------------------
// Hook dispatch
// ---------------------------------------------------------------------------

extension_hooks_on_prepare :: proc(frame_slot: int, dt, time: f32) -> bool {
	ok := true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.failed || !ext.initialized || ext.hooks.on_prepare == nil do continue
		if !ext.hooks.on_prepare(ext.user, frame_slot, dt, time) do ok = false
	}
	return ok
}

extension_hooks_on_scene_cameras :: proc(max_scene_entity: u32) -> bool {
	EXTENSION_HOST_STATE.secondary_max_entity = max_scene_entity
	EXTENSION_HOST_STATE.secondary_count = 0
	ok := true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.failed || !ext.initialized || ext.hooks.on_scene_cameras == nil do continue
		if !ext.hooks.on_scene_cameras(ext.user) do ok = false
	}
	return ok
}

extension_hooks_on_geometry_complete :: proc(info: ^Extension_Frame_Info) -> bool {
	ok := true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.failed || !ext.initialized || ext.hooks.on_geometry_complete == nil do continue
		if !ext.hooks.on_geometry_complete(ext.user, info) do ok = false
	}
	return ok
}

extension_hooks_on_before_composite :: proc(info: ^Extension_Frame_Info) -> bool {
	ok := true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.failed || !ext.initialized || ext.hooks.on_before_composite == nil do continue
		if !ext.hooks.on_before_composite(ext.user, info) do ok = false
	}
	return ok
}

extension_hooks_on_after_composite :: proc(info: ^Extension_Frame_Info) -> bool {
	ok := true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.failed || !ext.initialized || ext.hooks.on_after_composite == nil do continue
		if !ext.hooks.on_after_composite(ext.user, info) do ok = false
	}
	return ok
}

extension_hooks_on_frame_end :: proc(cmd: vk.CommandBuffer) -> bool {
	ok := true
	for &ext in EXTENSION_HOST_STATE.extensions {
		if ext.failed || !ext.initialized || ext.hooks.on_frame_end == nil do continue
		if !ext.hooks.on_frame_end(ext.user, cmd) do ok = false
	}
	return ok
}

extension_has_post_hooks :: proc() -> bool {
	for ext in EXTENSION_HOST_STATE.extensions {
		if !ext.initialized || ext.failed || ext.hooks.on_after_composite == nil do continue
		if ext.hooks.post_active != nil && !ext.hooks.post_active(ext.user) do continue
		return true
	}
	return false
}

// ---------------------------------------------------------------------------
// Shaders / pipelines
// ---------------------------------------------------------------------------

extension_host_register_shader_root :: proc(root, precompiled_root: cstring) -> bool {
	if root == nil do return false
	if len(string(root)) == 0 do return false
	vulkan_shader_roots_ensure()
	root_s := strings.clone(string(root), context.allocator)
	pre_s := ""
	if precompiled_root != nil do pre_s = strings.clone(string(precompiled_root), context.allocator)
	for existing in SHADER_ROOT_PATHS {
		if existing == root_s {
			delete(root_s)
			delete(pre_s)
			return true
		}
	}
	append(&SHADER_ROOT_PATHS, root_s)
	append(&PRECOMPILED_ROOT_PATHS, pre_s)
	return true
}

extension_host_compile_shader :: proc(path, stage, defines: cstring) -> rawptr {
	return vulkan_compile_shader_common(path, stage, defines)
}

extension_host_compile_shader_source :: proc(source, stage, tag: cstring) -> rawptr {
	if source == nil || stage == nil do return nil
	return compile_generated_glsl(string(source), stage, string(tag))
}

extension_host_destroy_shader :: proc(shader: rawptr) {
	vulkan_backend_destroy_shader_impl(shader)
}

extension_host_register_meshlet_pipeline :: proc(desc: ^Extension_Meshlet_Pipeline_Desc) -> bool {
	extension_host_ensure()
	if desc == nil || desc.task_shader == nil || desc.mesh_shader == nil do return false
	task_path := string(desc.task_shader)
	mesh_path := string(desc.mesh_shader)
	// Clone so an extension unloading its literal/string storage cannot leave a
	// dangling pointer in the renderer's meshlet state.
	if len(EXTENSION_HOST_STATE.meshlet_task) > 0 do delete(EXTENSION_HOST_STATE.meshlet_task)
	if len(EXTENSION_HOST_STATE.meshlet_mesh) > 0 do delete(EXTENSION_HOST_STATE.meshlet_mesh)
	if len(EXTENSION_HOST_STATE.meshlet_name) > 0 do delete(EXTENSION_HOST_STATE.meshlet_name)
	EXTENSION_HOST_STATE.meshlet_task = strings.clone(task_path, context.allocator)
	EXTENSION_HOST_STATE.meshlet_mesh = strings.clone(mesh_path, context.allocator)
	EXTENSION_HOST_STATE.meshlet_name = strings.clone("BF_GPU_Mesh", context.allocator)
	EXTENSION_HOST_STATE.meshlet_desc = Meshlet_Pipeline_Descriptor {
		name                = strings.clone_to_cstring(EXTENSION_HOST_STATE.meshlet_name, context.allocator),
		task_shader         = strings.clone_to_cstring(EXTENSION_HOST_STATE.meshlet_task, context.allocator),
		mesh_shader         = strings.clone_to_cstring(EXTENSION_HOST_STATE.meshlet_mesh, context.allocator),
		max_meshlets_per_wg = desc.max_meshlets_per_wg != 0 ? desc.max_meshlets_per_wg : 32,
		supports_cull       = desc.supports_cull,
	}
	EXTENSION_HOST_STATE.meshlet_desc_valid = true
	if EXTENSION_HOST_STATE.renderer_ready && !vulkan_meshlet_initialized() {
		_ = vulkan_meshlet_init()
	}
	return true
}

extension_host_create_pipeline :: proc(desc: ^Extension_Shader_Pipeline_Desc) -> rawptr {
	if desc == nil do return nil
	left_layouts := vulkan_descriptor_pipeline_layouts()
	name := desc.name != nil ? string(desc.name) : ""
	if desc.compute_shader != nil {
		cd := Compute_Pipeline_Description {
			name                   = name,
			compute_shader         = desc.compute_shader,
			push_constant_size     = desc.push_constant_size,
			descriptor_set_layouts = left_layouts,
		}
		return vulkan_create_compute_pipeline(&cd)
	}
	if desc.vertex_shader == nil && desc.task_shader == nil && desc.mesh_shader == nil do return nil
	formats: [1]vk.Format
	nformats := 0
	if desc.has_color {
		formats[0] = desc.color_format
		nformats = 1
	}
	samples := desc.samples
	if samples <= 1 do samples = 1
	gd := Graphics_Pipeline_Description {
		name                   = name,
		vertex_shader          = desc.vertex_shader,
		fragment_shader        = desc.fragment_shader,
		task_shader            = desc.task_shader,
		mesh_shader            = desc.mesh_shader,
		push_constant_size     = desc.push_constant_size,
		descriptor_set_layouts = left_layouts,
		color_formats          = formats[:nformats],
		depth_format           = desc.depth_format,
		depth_test             = desc.depth_test,
		depth_write            = desc.depth_write,
		depth_compare          = desc.depth_compare,
		depth_bias_constant    = desc.depth_bias_constant,
		depth_bias_slope       = desc.depth_bias_slope,
		cull_mode              = desc.cull_mode,
		front_face             = desc.front_face,
		samples                = samples,
		blend_enable           = desc.blend_enable,
		alpha_to_coverage      = desc.alpha_to_coverage,
		uses_classic_sets      = false,
	}
	return vulkan_create_graphics_pipeline(&gd)
}

extension_host_destroy_pipeline :: proc(pipeline: rawptr) {
	if pipeline != nil do vulkan_backend_destroy_pipeline_impl(pipeline)
}

extension_host_pipeline_bind :: proc(cmd: vk.CommandBuffer, pipeline: rawptr, frame_slot: int) -> bool {
	if cmd == {} || pipeline == nil do return false
	p, layout := vulkan_pipeline_vk(pipeline)
	if p == {} || layout == {} do return false
	vk.CmdBindPipeline(cmd, .GRAPHICS, p)
	if frame_slot >= 0 && frame_slot < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, frame_slot)
	}
	return true
}

extension_host_push_constants :: proc(
	cmd: vk.CommandBuffer,
	pipeline: rawptr,
	data: rawptr,
	size: u32,
	stages: vk.ShaderStageFlags,
) -> bool {
	if cmd == {} || pipeline == nil || data == nil || size == 0 do return false
	_, layout := vulkan_pipeline_vk(pipeline)
	if layout == {} do return false
	vk.CmdPushConstants(cmd, layout, stages, 0, size, cast([^]u8)data)
	return true
}

extension_host_draw_fullscreen :: proc(
	cmd: vk.CommandBuffer,
	pipeline: rawptr,
	pc: rawptr,
	pc_size: u32,
	frame_slot: int,
) -> bool {
	if cmd == {} || pipeline == nil do return false
	p, layout := vulkan_pipeline_vk(pipeline)
	if p == {} || layout == {} do return false
	vk.CmdBindPipeline(cmd, .GRAPHICS, p)
	if frame_slot >= 0 && frame_slot < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, frame_slot)
	}
	if pc != nil && pc_size > 0 {
		vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, pc_size, cast([^]u8)pc)
	}
	vk.CmdDraw(cmd, 3, 1, 0, 0)
	return true
}

extension_host_dispatch_compute :: proc(
	cmd: vk.CommandBuffer,
	pipeline: rawptr,
	pc: rawptr,
	pc_size: u32,
	x, y, z: u32,
	frame_slot: int,
) -> bool {
	if cmd == {} || pipeline == nil do return false
	p, layout := vulkan_pipeline_vk(pipeline)
	if p == {} || layout == {} do return false
	vk.CmdBindPipeline(cmd, .COMPUTE, p)
	if frame_slot >= 0 && frame_slot < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd, .COMPUTE, layout, 0, 3, frame_slot)
	}
	if pc != nil && pc_size > 0 {
		vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, pc_size, cast([^]u8)pc)
	}
	vk.CmdDispatch(cmd, max(x, 1), max(y, 1), max(z, 1))
	return true
}

// Makes a compute dispatch's writes visible to following fragment/compute work.
extension_host_compute_barrier :: proc(cmd: vk.CommandBuffer) {
	frame_recorder_compute_to_graphics_barrier(cmd)
}

// ---------------------------------------------------------------------------
// Targets
// ---------------------------------------------------------------------------

extension_target_aspect :: proc(format: Image_Format) -> vk.ImageAspectFlags {
	#partial switch format {
	case .D32_Sfloat, .D24_Unorm_S8_Uint, .D32_Sfloat_S8_Uint:
		return {.DEPTH, .STENCIL}
	}
	return {.COLOR}
}

extension_target_is_depth :: proc(format: Image_Format) -> bool {
	#partial switch format {
	case .D32_Sfloat, .D24_Unorm_S8_Uint, .D32_Sfloat_S8_Uint:
		return true
	}
	return false
}

extension_target_extent_for_desc :: proc(desc: Extension_Target_Desc) -> vk.Extent2D {
	switch desc.extent_mode {
	case .Fixed:
		return vk.Extent2D{width = max(desc.width, 1), height = max(desc.height, 1)}
	case .Render_Extent:
		e := vulkan_traditional_render_extent()
		if e.width == 0 || e.height == 0 {
			e = BF_GPU_STATE.vulkan.post_chain.render_extent
		}
		if e.width == 0 || e.height == 0 {
			e = BF_GPU_STATE.vulkan.swapchain.extent
		}
		return e
	case .Swapchain_Extent:
		return BF_GPU_STATE.vulkan.swapchain.extent
	}
	return vk.Extent2D{width = max(desc.width, 1), height = max(desc.height, 1)}
}

extension_target_create_entry :: proc(handle: Extension_Target_Handle, desc: Extension_Target_Desc, bind_bindless: bool) -> (^Extension_Target_Entry, bool) {
	extent := extension_target_extent_for_desc(desc)
	if extent.width == 0 || extent.height == 0 do return nil, false
	usage := desc.usage
	if desc.bindless do usage += {.Sampled}
	samples := desc.samples
	if samples <= 1 do samples = 1
	depth_like := extension_target_is_depth(desc.format)
	if depth_like do usage += {.Depth_Stencil_Attachment}

	image_desc := image_description_default(
		desc.format,
		Image_Extent_2D{width = extent.width, height = extent.height},
		usage,
	)
	image_desc.samples = samples
	image_desc.name = "Extension.Target"
	img_handle := vulkan_backend_create_image(image_desc)
	if img_handle == GPU_IMAGE_INVALID do return nil, false
	img_entry, ok := VULKAN_IMAGE_MAP[img_handle]
	if !ok || img_entry == nil {
		vulkan_backend_destroy_image(img_handle)
		return nil, false
	}
	view_desc := image_view_description_default(img_handle, .View_2D, desc.format)
	view_desc.samples = samples
	view, view_ok := vulkan_create_image_view_for_image(img_entry, view_desc)
	if !view_ok || view == {} {
		vulkan_backend_destroy_image(img_handle)
		return nil, false
	}
	sample_view := view
	owns_sample := false
	if depth_like && .Sampled in usage {
		sample_desc := view_desc
		sv, sv_ok := vulkan_create_image_view_for_image(img_entry, sample_desc, {.DEPTH})
		if !sv_ok || sv == {} {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
			vulkan_backend_destroy_image(img_handle)
			return nil, false
		}
		sample_view = sv
		owns_sample = true
	}

	entry := new(Extension_Target_Entry)
	entry^ = Extension_Target_Entry {
		handle           = handle,
		desc             = desc,
		image_handle     = img_handle,
		image            = img_entry.image,
		view             = view,
		sample_view      = sample_view,
		owns_sample_view = owns_sample,
		extent           = extent,
		format           = desc.format,
		vk_format        = image_format_to_vk(desc.format),
		layout           = .UNDEFINED,
		bindless_index   = INVALID_DESCRIPTOR_INDEX,
		depth_like       = depth_like,
	}
	if bind_bindless && desc.bindless {
		entry.bindless_index = extension_target_bind_bindless(entry)
	}
	return entry, true
}

extension_target_bind_bindless :: proc(entry: ^Extension_Target_Entry) -> u32 {
	if entry == nil do return INVALID_DESCRIPTOR_INDEX
	if entry.depth_like {
		entry.bindless_index = vulkan_descriptor_bind_texture(
			entry.image_handle, entry.sample_view, .DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		)
	} else {
		entry.bindless_index = vulkan_descriptor_bind_texture(
			entry.image_handle, entry.sample_view, .SHADER_READ_ONLY_OPTIMAL,
		)
	}
	return entry.bindless_index
}

extension_target_destroy_entry :: proc(entry: ^Extension_Target_Entry) {
	if entry == nil do return
	if entry.bindless_bound && entry.image_handle != GPU_IMAGE_INVALID {
		vulkan_descriptor_unbind_texture(entry.image_handle)
		entry.bindless_bound = false
	}
	if BF_GPU_STATE.vulkan.device != nil {
		if entry.owns_sample_view && entry.sample_view != {} && entry.sample_view != entry.view {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, entry.sample_view, nil)
		}
		if entry.view != {} {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, entry.view, nil)
		}
	}
	if entry.image_handle != GPU_IMAGE_INVALID {
		vulkan_backend_destroy_image(entry.image_handle)
	}
	entry.sample_view = {}
	entry.view = {}
	entry.image = {}
	entry.image_handle = GPU_IMAGE_INVALID
}

extension_host_create_target :: proc(desc: ^Extension_Target_Desc) -> Extension_Target_Handle {
	extension_host_ensure()
	if desc == nil || desc.format == .Undefined do return EXTENSION_TARGET_INVALID
	if BF_GPU_STATE.vulkan.device == nil do return EXTENSION_TARGET_INVALID
	handle := Extension_Target_Handle(EXTENSION_HOST_STATE.next_target)
	EXTENSION_HOST_STATE.next_target += 1
	entry, ok := extension_target_create_entry(handle, desc^, true)
	if !ok do return EXTENSION_TARGET_INVALID
	entry.bindless_bound = desc.bindless && entry.bindless_index != INVALID_DESCRIPTOR_INDEX
	EXTENSION_HOST_STATE.targets[handle] = entry
	return handle
}

extension_host_destroy_target :: proc(handle: Extension_Target_Handle) {
	extension_host_ensure()
	if handle <= EXTENSION_TARGET_CORE_DEPTH do return
	entry, found := EXTENSION_HOST_STATE.targets[handle]
	if !found do return
	if BF_GPU_STATE.vulkan.device != nil {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}
	extension_target_destroy_entry(entry)
	delete_key(&EXTENSION_HOST_STATE.targets, handle)
	free(entry)
}

extension_host_target_info :: proc(handle: Extension_Target_Handle, out: ^Extension_Target_Info) -> bool {
	extension_host_ensure()
	if out == nil do return false
	if handle == EXTENSION_TARGET_CORE_HDR {
		st := &BF_GPU_STATE.vulkan.post_chain
		if st.hdr.image == {} do return false
		idx := vulkan_descriptor_bindless_index(st.hdr.handle)
		if idx == INVALID_DESCRIPTOR_INDEX {
			idx = vulkan_descriptor_bind_texture(st.hdr.handle, st.hdr.view, .SHADER_READ_ONLY_OPTIMAL)
		}
		out^ = Extension_Target_Info {
			handle         = handle,
			gpu_handle     = st.hdr.handle,
			image          = st.hdr.image,
			view           = st.hdr.view,
			sample_view    = st.hdr.view,
			extent         = st.hdr.extent,
			format         = vk_to_image_format(st.hdr.format),
			vk_format      = st.hdr.format,
			layout         = st.hdr.layout,
			bindless_index = idx,
		}
		return true
	}
	if handle == EXTENSION_TARGET_CORE_LDR {
		st := &BF_GPU_STATE.vulkan.post_chain
		if st.ldr.image == {} do return false
		idx := vulkan_descriptor_bindless_index(st.ldr.handle)
		if idx == INVALID_DESCRIPTOR_INDEX {
			idx = vulkan_descriptor_bind_texture(st.ldr.handle, st.ldr.view, .SHADER_READ_ONLY_OPTIMAL)
		}
		out^ = Extension_Target_Info {
			handle         = handle,
			gpu_handle     = st.ldr.handle,
			image          = st.ldr.image,
			view           = st.ldr.view,
			sample_view    = st.ldr.view,
			extent         = st.ldr.extent,
			format         = vk_to_image_format(st.ldr.format),
			vk_format      = st.ldr.format,
			layout         = st.ldr.layout,
			bindless_index = idx,
		}
		return true
	}
	if handle == EXTENSION_TARGET_CORE_DEPTH {
		trad := &VULKAN_TRADITIONAL_STATE
		if trad.depth_image == {} || trad.depth_sample_view == {} do return false
		idx := vulkan_descriptor_bindless_index(trad.depth_handle)
		if idx == INVALID_DESCRIPTOR_INDEX ||
		   EXTENSION_HOST_STATE.depth_bindless_handle != trad.depth_handle ||
		   EXTENSION_HOST_STATE.depth_bindless_view != trad.depth_sample_view {
			idx = vulkan_descriptor_bind_texture(
				trad.depth_handle, trad.depth_sample_view, .DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			)
			EXTENSION_HOST_STATE.depth_bindless_handle = trad.depth_handle
			EXTENSION_HOST_STATE.depth_bindless_view = trad.depth_sample_view
		}
		out^ = Extension_Target_Info {
			handle         = handle,
			gpu_handle     = trad.depth_handle,
			image          = trad.depth_image,
			view           = trad.depth_image_view,
			sample_view    = trad.depth_sample_view,
			extent         = vulkan_traditional_render_extent(),
			format         = .D32_Sfloat_S8_Uint,
			vk_format      = trad.depth_format,
			layout         = .DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			bindless_index = idx,
		}
		return true
	}
	entry, found := EXTENSION_HOST_STATE.targets[handle]
	if !found do return false
	out^ = Extension_Target_Info {
		handle         = entry.handle,
		gpu_handle     = entry.image_handle,
		image          = entry.image,
		view           = entry.view,
		sample_view    = entry.sample_view,
		extent         = entry.extent,
		format         = entry.format,
		vk_format      = entry.vk_format,
		layout         = entry.layout,
		bindless_index = entry.bindless_index,
	}
	return true
}

extension_target_set_layout :: proc(handle: Extension_Target_Handle, layout: vk.ImageLayout) {
	if handle == EXTENSION_TARGET_CORE_HDR {
		BF_GPU_STATE.vulkan.post_chain.hdr.layout = layout
		return
	}
	if handle == EXTENSION_TARGET_CORE_LDR {
		BF_GPU_STATE.vulkan.post_chain.ldr.layout = layout
		return
	}
	if handle == EXTENSION_TARGET_CORE_DEPTH do return
	if entry, found := EXTENSION_HOST_STATE.targets[handle]; found {
		entry.layout = layout
	}
}

extension_target_barrier :: proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle, new_layout: vk.ImageLayout) -> bool {
	if cmd == {} do return false
	if handle == EXTENSION_TARGET_CORE_DEPTH do return false
	info: Extension_Target_Info
	if !extension_host_target_info(handle, &info) do return false
	if info.layout == new_layout do return true
	old := info.layout
	aspect := extension_target_aspect(info.format)
	src_stage: vk.PipelineStageFlags2 = {.COLOR_ATTACHMENT_OUTPUT}
	src_access: vk.AccessFlags2 = {.COLOR_ATTACHMENT_WRITE}
	dst_stage: vk.PipelineStageFlags2 = {.COLOR_ATTACHMENT_OUTPUT}
	dst_access: vk.AccessFlags2 = {.COLOR_ATTACHMENT_WRITE}
	if old == .UNDEFINED {
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	} else {
		#partial switch old {
		case .SHADER_READ_ONLY_OPTIMAL:
			src_stage = {.VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER}
			src_access = {.SHADER_READ}
		case .TRANSFER_SRC_OPTIMAL:
			src_stage = {.TRANSFER, .BLIT}
			src_access = {.TRANSFER_READ}
		case .TRANSFER_DST_OPTIMAL:
			src_stage = {.TRANSFER, .BLIT}
			src_access = {.TRANSFER_WRITE}
		case .DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
			src_stage = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
			src_access = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}
		case .DEPTH_STENCIL_READ_ONLY_OPTIMAL:
			src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER, .EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
			src_access = {.SHADER_READ, .DEPTH_STENCIL_ATTACHMENT_READ}
		}
	}
	dst_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
	dst_access = {.SHADER_READ}
	#partial switch new_layout {
	case .COLOR_ATTACHMENT_OPTIMAL:
		dst_stage = {.COLOR_ATTACHMENT_OUTPUT}
		dst_access = {.COLOR_ATTACHMENT_WRITE}
	case .SHADER_READ_ONLY_OPTIMAL:
		dst_stage = {.VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER}
		dst_access = {.SHADER_READ}
	case .TRANSFER_SRC_OPTIMAL:
		dst_stage = {.TRANSFER, .BLIT}
		dst_access = {.TRANSFER_READ}
	case .TRANSFER_DST_OPTIMAL:
		dst_stage = {.TRANSFER, .BLIT}
		dst_access = {.TRANSFER_WRITE}
	case .DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
		dst_stage = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
		dst_access = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}
	case .DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		dst_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER, .EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
		dst_access = {.SHADER_READ, .DEPTH_STENCIL_ATTACHMENT_READ}
	}
	vulkan_image_barrier(
		cmd, info.image, src_stage, src_access, dst_stage, dst_access, old, new_layout, aspect,
	)
	extension_target_set_layout(handle, new_layout)
	return true
}

extension_host_transition_target :: proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle, layout: vk.ImageLayout) -> bool {
	return extension_target_barrier(cmd, handle, layout)
}

extension_host_upload_target :: proc(handle: Extension_Target_Handle, data: rawptr, size: u64) -> bool {
	if data == nil || size == 0 do return false
	entry, found := EXTENSION_HOST_STATE.targets[handle]
	if !found do return false
	if !vulkan_backend_upload_image(entry.image_handle, data, size, 1) do return false
	entry.layout = .SHADER_READ_ONLY_OPTIMAL
	return true
}

extension_host_blit_target :: proc(cmd: vk.CommandBuffer, src, dst: Extension_Target_Handle) -> bool {
	if cmd == {} || src == dst do return false
	if src == EXTENSION_TARGET_INVALID || dst == EXTENSION_TARGET_INVALID do return false
	si: Extension_Target_Info
	di: Extension_Target_Info
	if !extension_host_target_info(src, &si) || !extension_host_target_info(dst, &di) do return false
	if si.image == {} || di.image == {} do return false
	if !extension_target_barrier(cmd, src, .TRANSFER_SRC_OPTIMAL) do return false
	if !extension_target_barrier(cmd, dst, .TRANSFER_DST_OPTIMAL) do return false

	// Blit the overlapping region at 1:1 texels; history/display copies are the
	// same extent, while a mismatched target simply copies the common area.
	w := min(si.extent.width, di.extent.width)
	h := min(si.extent.height, di.extent.height)
	if w > 0 && h > 0 {
		region := vk.ImageBlit {
			srcSubresource = vk.ImageSubresourceLayers {
				aspectMask     = {.COLOR},
				mipLevel       = 0,
				baseArrayLayer = 0,
				layerCount     = 1,
			},
			srcOffsets = {
				vk.Offset3D{0, 0, 0},
				vk.Offset3D{i32(w), i32(h), 1},
			},
			dstSubresource = vk.ImageSubresourceLayers {
				aspectMask     = {.COLOR},
				mipLevel       = 0,
				baseArrayLayer = 0,
				layerCount     = 1,
			},
			dstOffsets = {
				vk.Offset3D{0, 0, 0},
				vk.Offset3D{i32(w), i32(h), 1},
			},
		}
		vk.CmdBlitImage(
			cmd,
			si.image, .TRANSFER_SRC_OPTIMAL,
			di.image, .TRANSFER_DST_OPTIMAL,
			1, &region, .NEAREST,
		)
	}
	_ = extension_target_barrier(cmd, src, .SHADER_READ_ONLY_OPTIMAL)
	_ = extension_target_barrier(cmd, dst, .SHADER_READ_ONLY_OPTIMAL)
	return true
}

extension_host_begin_color_target :: proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle, clear: [4]f32) -> bool {
	if cmd == {} do return false
	info: Extension_Target_Info
	if !extension_host_target_info(handle, &info) do return false
	if info.view == {} || info.extent.width == 0 || info.extent.height == 0 do return false
	if !extension_target_barrier(cmd, handle, .COLOR_ATTACHMENT_OPTIMAL) do return false
	attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = info.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = clear}},
	}
	ri := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = vk.Rect2D{offset = {0, 0}, extent = info.extent},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &attachment,
	}
	vk.CmdBeginRendering(cmd, &ri)
	viewport := vk.Viewport {
		x = 0, y = 0,
		width    = f32(info.extent.width),
		height   = f32(info.extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = info.extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)
	return true
}

extension_host_end_color_target :: proc(cmd: vk.CommandBuffer, handle: Extension_Target_Handle) -> bool {
	if cmd == {} do return false
	vk.CmdEndRendering(cmd)
	return extension_target_barrier(cmd, handle, .SHADER_READ_ONLY_OPTIMAL)
}

extension_host_begin_output_pass :: proc(cmd: vk.CommandBuffer, clear: [4]f32) -> (^Extension_Output_Pass, bool) {
	if cmd == {} do return nil, false
	// Extension post stages write the renderer's LDR output target through the
	// core LDR alias; the renderer continues AA/blit/present afterwards.
	info: Extension_Target_Info
	if !extension_host_target_info(EXTENSION_TARGET_CORE_LDR, &info) do return nil, false
	if !extension_host_begin_color_target(cmd, EXTENSION_TARGET_CORE_LDR, clear) do return nil, false
	pass := new(Extension_Output_Pass)
	pass.cmd = cmd
	pass.frame_slot = int(BF_GPU_STATE.vulkan.frame_index)
	pass.info = info
	return pass, true
}

extension_host_end_output_pass :: proc(pass: ^Extension_Output_Pass) {
	if pass == nil do return
	_ = extension_host_end_color_target(pass.cmd, EXTENSION_TARGET_CORE_LDR)
	free(pass)
}

extension_host_core_format :: proc(name: cstring, out: ^Image_Format) -> bool {
	if name == nil || out == nil do return false
	switch string(name) {
	case "ldr", "swapchain":
		f := vk_to_image_format(BF_GPU_STATE.vulkan.swapchain.format)
		if f == .Undefined do f = .B8G8R8A8_Unorm
		out^ = f
		return true
	case "hdr":
		out^ = post_chain_hdr_format()
		return true
	case "depth":
		out^ = .D32_Sfloat_S8_Uint
		return true
	}
	return false
}

// Recreates extent-bound targets when the render extent/swapchain changes.
extension_host_sync_targets :: proc() {
	if !EXTENSION_HOST_STATE.host_ready do return
	if BF_GPU_STATE.vulkan.device == nil do return
	recreate: [dynamic]^Extension_Target_Entry
	defer delete(recreate)
	for _, entry in EXTENSION_HOST_STATE.targets {
		if entry.desc.extent_mode == .Fixed do continue
		want := extension_target_extent_for_desc(entry.desc)
		if want.width == entry.extent.width && want.height == entry.extent.height do continue
		append(&recreate, entry)
	}
	if len(recreate) == 0 do return
	_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	for entry in recreate {
		old_handle := entry.image_handle
		old_view := entry.view
		old_sample_view := entry.sample_view
		old_owns_sample := entry.owns_sample_view
		old_bindless := entry.bindless_index
		old_bound := entry.bindless_bound
		desc := entry.desc
		fresh, ok := extension_target_create_entry(entry.handle, desc, false)
		if !ok {
			log.warnf("[BF_GPU] extension target recreate failed (handle %d)", entry.handle)
			continue
		}
		// Transfer ownership of the handle to the existing entry, preserving the
		// bindless slot so shader-side indices remain stable.
		entry.image_handle = fresh.image_handle
		entry.image = fresh.image
		entry.view = fresh.view
		entry.sample_view = fresh.sample_view
		entry.owns_sample_view = fresh.owns_sample_view
		entry.extent = fresh.extent
		entry.format = fresh.format
		entry.vk_format = fresh.vk_format
		entry.layout = .UNDEFINED
		entry.depth_like = fresh.depth_like
		if old_owns_sample && old_sample_view != {} && old_sample_view != old_view {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, old_sample_view, nil)
		}
		if old_view != {} {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, old_view, nil)
		}
		if old_handle != GPU_IMAGE_INVALID {
			vulkan_backend_destroy_image(old_handle)
		}
		free(fresh)
		entry.bindless_index = INVALID_DESCRIPTOR_INDEX
		entry.bindless_bound = false
		if desc.bindless {
			if old_bindless != INVALID_DESCRIPTOR_INDEX && old_handle != GPU_IMAGE_INVALID {
				idx := vulkan_descriptor_rebind_texture(
					old_handle, entry.image_handle, entry.sample_view,
					.DEPTH_STENCIL_READ_ONLY_OPTIMAL if entry.depth_like else .SHADER_READ_ONLY_OPTIMAL,
				)
				if idx != INVALID_DESCRIPTOR_INDEX {
					entry.bindless_index = idx
				}
			}
			if entry.bindless_index == INVALID_DESCRIPTOR_INDEX {
				entry.bindless_index = extension_target_bind_bindless(entry)
			}
			entry.bindless_bound = entry.bindless_index != INVALID_DESCRIPTOR_INDEX
		}
	}
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

extension_host_create_buffer :: proc(desc: ^Extension_Buffer_Desc) -> Extension_Buffer_Handle {
	extension_host_ensure()
	if desc == nil || desc.size_bytes == 0 do return EXTENSION_BUFFER_INVALID
	if BF_GPU_STATE.vulkan.device == nil do return EXTENSION_BUFFER_INVALID
	slots := desc.slots
	if slots == 0 do slots = 1
	entry := new(Extension_Buffer_Entry)
	entry.handle = Extension_Buffer_Handle(EXTENSION_HOST_STATE.next_buffer)
	EXTENSION_HOST_STATE.next_buffer += 1
	entry.size_bytes = desc.size_bytes
	entry.slots = slots
	entry.buffers = make([]Vulkan_Buffer, int(slots))
	entry.mapped = make([]rawptr, int(slots))
	for i in 0 ..< int(slots) {
		buf, ok := vulkan_create_buffer(
			vk.DeviceSize(desc.size_bytes),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_DST},
			.CPU_TO_GPU,
		)
		if !ok {
			for j in 0 ..< i {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, entry.buffers[j].allocation)
				vulkan_destroy_buffer_now(&entry.buffers[j])
			}
			delete(entry.buffers)
			delete(entry.mapped)
			free(entry)
			return EXTENSION_BUFFER_INVALID
		}
		vulkan_diag_set_object_name(u64(buf.buffer), .BUFFER, "Extension.Buffer")
		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
			vulkan_destroy_buffer_now(&buf)
			for j in 0 ..< i {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, entry.buffers[j].allocation)
				vulkan_destroy_buffer_now(&entry.buffers[j])
			}
			delete(entry.buffers)
			delete(entry.mapped)
			free(entry)
			return EXTENSION_BUFFER_INVALID
		}
		entry.buffers[i] = buf
		entry.mapped[i] = mapped
	}
	EXTENSION_HOST_STATE.buffers[entry.handle] = entry
	return entry.handle
}

extension_buffer_destroy_entry :: proc(entry: ^Extension_Buffer_Entry) {
	if entry == nil do return
	for i in 0 ..< len(entry.buffers) {
		if entry.mapped[i] != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, entry.buffers[i].allocation)
			entry.mapped[i] = nil
		}
		vulkan_destroy_buffer_now(&entry.buffers[i])
	}
	delete(entry.buffers)
	delete(entry.mapped)
	entry.buffers = nil
	entry.mapped = nil
}

extension_host_destroy_buffer :: proc(handle: Extension_Buffer_Handle) {
	extension_host_ensure()
	entry, found := EXTENSION_HOST_STATE.buffers[handle]
	if !found do return
	extension_buffer_destroy_entry(entry)
	delete_key(&EXTENSION_HOST_STATE.buffers, handle)
	free(entry)
}

extension_host_write_buffer :: proc(handle: Extension_Buffer_Handle, slot: u32, data: rawptr, size: u64) -> bool {
	extension_host_ensure()
	if data == nil || size == 0 do return false
	entry, found := EXTENSION_HOST_STATE.buffers[handle]
	if !found || slot >= entry.slots do return false
	if size > entry.size_bytes do return false
	dst := entry.mapped[slot]
	if dst == nil do return false
	mem.copy(dst, data, int(size))
	_ = vma.FlushAllocation(BF_GPU_STATE.vulkan.allocator, entry.buffers[slot].allocation, 0, vk.DeviceSize(size))
	return true
}

extension_host_buffer_address :: proc(handle: Extension_Buffer_Handle, slot: u32) -> u64 {
	extension_host_ensure()
	entry, found := EXTENSION_HOST_STATE.buffers[handle]
	if !found || slot >= entry.slots do return 0
	return u64(entry.buffers[slot].device_address)
}

// ---------------------------------------------------------------------------
// Samplers
// ---------------------------------------------------------------------------

extension_host_create_sampler :: proc(desc: ^Extension_Sampler_Desc) -> Extension_Sampler_Handle {
	extension_host_ensure()
	if desc == nil || BF_GPU_STATE.vulkan.device == nil do return EXTENSION_SAMPLER_INVALID
	sd := Sampler_Description {
		min_filter     = desc.min_filter,
		mag_filter     = desc.mag_filter,
		mipmap_mode    = desc.mipmap_mode,
		address_u      = desc.address_u,
		address_v      = desc.address_v,
		address_w      = desc.address_w,
		max_anisotropy = desc.max_anisotropy > 0.0 ? desc.max_anisotropy : 1.0,
		max_lod        = desc.max_lod,
		min_lod        = desc.min_lod,
	}
	gpu := vulkan_backend_create_sampler(sd)
	if gpu == GPU_SAMPLER_INVALID do return EXTENSION_SAMPLER_INVALID
	entry := new(Extension_Sampler_Entry)
	entry.handle = Extension_Sampler_Handle(EXTENSION_HOST_STATE.next_sampler)
	EXTENSION_HOST_STATE.next_sampler += 1
	entry.gpu_handle = gpu
	entry.bindless_index = INVALID_DESCRIPTOR_INDEX
	if vk_sampler, ok := VULKAN_SAMPLER_MAP[gpu]; ok {
		entry.bindless_index = vulkan_descriptor_bind_sampler(gpu, vk_sampler)
		entry.bound = entry.bindless_index != INVALID_DESCRIPTOR_INDEX
	}
	EXTENSION_HOST_STATE.samplers[entry.handle] = entry
	return entry.handle
}

extension_host_destroy_sampler :: proc(handle: Extension_Sampler_Handle) {
	extension_host_ensure()
	entry, found := EXTENSION_HOST_STATE.samplers[handle]
	if !found do return
	if BF_GPU_STATE.vulkan.device != nil {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}
	if entry.bound && entry.gpu_handle != GPU_SAMPLER_INVALID {
		_ = vulkan_descriptor_unbind_sampler(entry.gpu_handle)
		entry.bound = false
	}
	if entry.gpu_handle != GPU_SAMPLER_INVALID {
		vulkan_backend_destroy_sampler(entry.gpu_handle)
	}
	delete_key(&EXTENSION_HOST_STATE.samplers, handle)
	free(entry)
}

extension_host_sampler_bindless :: proc(handle: Extension_Sampler_Handle) -> u32 {
	extension_host_ensure()
	entry, found := EXTENSION_HOST_STATE.samplers[handle]
	if !found do return INVALID_DESCRIPTOR_INDEX
	if entry.bindless_index != INVALID_DESCRIPTOR_INDEX do return entry.bindless_index
	idx := vulkan_descriptor_bindless_sampler_index(entry.gpu_handle)
	entry.bindless_index = idx
	return idx
}

// ---------------------------------------------------------------------------
// Scene passes / composite / cameras
// ---------------------------------------------------------------------------

extension_scene_patch_context :: proc(
	desc: ^Extension_Scene_Pass_Desc,
	color: Extension_Target_Info,
	depth: Extension_Target_Info,
) -> (
	patched: Gpu_Frame_Global_Context,
	use_patched: bool,
	camera_dense: u32,
) {
	fc := &BF_GPU_STATE.module.frame_ctx
	patched = fc.frame_ctx
	use_patched = desc.use_view_context
	camera_dense = INVALID_INDEX
	if !use_patched && desc.camera_entity != 0 && desc.camera_entity != INVALID_INDEX {
		if d := sparse_map_dense(&BF_GPU_STATE.module.gpu.sparse.cameras, desc.camera_entity); d != INVALID_INDEX {
			camera_dense = d
		}
	}
	if use_patched {
		w := desc.screen_w > 0.0 ? u32(desc.screen_w) : color.extent.width
		h := desc.screen_h > 0.0 ? u32(desc.screen_h) : color.extent.height
		if depth.extent.width > 0 && desc.screen_w <= 0.0 {
			w = depth.extent.width
		}
		if depth.extent.height > 0 && desc.screen_h <= 0.0 {
			h = depth.extent.height
		}
		patched.screen_width = f32(max(w, 1))
		patched.screen_height = f32(max(h, 1))
		patched.tile_count_x = (max(w, 1) + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
		patched.tile_count_y = (max(h, 1) + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
		if desc.camera_entity != 0 && desc.camera_entity != INVALID_INDEX {
			if d := sparse_map_dense(&BF_GPU_STATE.module.gpu.sparse.cameras, desc.camera_entity); d != INVALID_INDEX {
				camera_dense = d
				patched.active_camera_entity = desc.camera_entity
			}
		}
	}
	if desc.disable_forward_plus {
		// The main-camera cluster lists do not match an alternate view; scan
		// the full point/spot pools instead.
		patched.enable_forward_plus_point_lights = 0
		patched.enable_forward_plus_spot_lights = 0
		patched.forward_plus_full_pool = 1
	}
	return
}

extension_scene_upload_view_context :: proc(cmd: vk.CommandBuffer, ctx: ^Gpu_Frame_Global_Context) -> bool {
	if cmd == {} || ctx == nil do return false
	fc := &BF_GPU_STATE.module.frame_ctx
	entry, ok := VULKAN_BUFFER_MAP[fc.buffers[Gpu_Buffer_Kind.Extension_View_Frame_Context].handle]
	if !ok || entry == nil || entry.buffer == {} do return false
	frame_recorder_buffer_barrier(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
		{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
		{.SHADER_READ, .INDIRECT_COMMAND_READ},
		{.TRANSFER}, {.TRANSFER_WRITE},
	)
	vk.CmdUpdateBuffer(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)), rawptr(ctx),
	)
	frame_recorder_buffer_barrier(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
		{.TRANSFER}, {.TRANSFER_WRITE},
		{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
		{.SHADER_READ, .INDIRECT_COMMAND_READ},
	)
	return true
}

extension_host_scene_pass :: proc(desc: ^Extension_Scene_Pass_Desc) -> bool {
	if desc == nil || desc.cmd == {} do return false
	color_info: Extension_Target_Info
	depth_info: Extension_Target_Info
	if !extension_host_target_info(desc.color_target, &color_info) do return false
	if !extension_host_target_info(desc.depth_target, &depth_info) do return false
	if color_info.view == {} || depth_info.view == {} do return false
	cmd := desc.cmd

	fc := &BF_GPU_STATE.module.frame_ctx
	patched, use_patched, camera_dense := extension_scene_patch_context(desc, color_info, depth_info)

	saved_ctx := fc.frame_ctx
	saved_buf := fc.buffers[Gpu_Buffer_Kind.Frame_Global_Context]
	saved_cam := BF_GPU_STATE.module.gpu.frame_active_camera
	defer {
		fc.frame_ctx = saved_ctx
		fc.buffers[Gpu_Buffer_Kind.Frame_Global_Context] = saved_buf
		BF_GPU_STATE.module.gpu.frame_active_camera = saved_cam
	}

	if use_patched {
		if !extension_scene_upload_view_context(cmd, &patched) do return false
		fc.frame_ctx = patched
		fc.buffers[Gpu_Buffer_Kind.Frame_Global_Context] =
			fc.buffers[Gpu_Buffer_Kind.Extension_View_Frame_Context]
	}
	if camera_dense != INVALID_INDEX {
		BF_GPU_STATE.module.gpu.frame_active_camera = camera_dense
	}

	if !extension_target_barrier(cmd, desc.color_target, .COLOR_ATTACHMENT_OPTIMAL) do return false
	if !extension_target_barrier(cmd, desc.depth_target, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL) do return false

	if !vulkan_traditional_geometry_ready() do return false
	st := &VULKAN_TRADITIONAL_STATE
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return false

	extent := color_info.extent
	viewport := vk.Viewport {
		x = 0, y = 0,
		width = f32(extent.width), height = f32(extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = extent}

	base_pc := vulkan_traditional_base_pc(fc)
	base_pc.debug_view = 0
	split_opaque := !BF_GPU_STATE.module.gpu.cpu_visibility && indirect_count_compaction_active(fc)

	// Optional depth prepass for material G-buffer passes (thermal).
	if desc.depth_prepass {
		prepass_raw := desc.depth_pipeline
		if prepass_raw == nil {
			// Extension targets are single-sample; use the matching prepass variant.
			prepass_raw = traditional_pick(
				st.pipeline_depth_prepass_single,
				st.pipeline_depth_prepass_single_static,
			)
			if prepass_raw == nil {
				prepass_raw = traditional_pick(st.pipeline_depth_prepass, st.pipeline_depth_prepass_static)
			}
		}
		prepass_pipeline, prepass_layout := vulkan_pipeline_vk(prepass_raw)
		if prepass_pipeline != {} && prepass_layout != {} {
			depth_attachment := vk.RenderingAttachmentInfo {
				sType       = .RENDERING_ATTACHMENT_INFO,
				imageView   = depth_info.view,
				imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				loadOp      = .CLEAR,
				storeOp     = .STORE,
				clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = desc.depth_clear, stencil = 0}},
			}
			ri := vk.RenderingInfo {
				sType = .RENDERING_INFO,
				renderArea = vk.Rect2D{offset = {0, 0}, extent = extent},
				layerCount = 1,
				colorAttachmentCount = 0,
				pDepthAttachment = &depth_attachment,
				pStencilAttachment = &depth_attachment,
			}
			vk.CmdBeginRendering(cmd, &ri)
			vk.CmdSetViewport(cmd, 0, 1, &viewport)
			vk.CmdSetScissor(cmd, 0, 1, &scissor)
			if ib := traditional_index_buffer(); ib != {} {
				vk.CmdBindIndexBuffer(cmd, ib, 0, .UINT32)
			}
			vulkan_descriptor_bind_sets(cmd, .GRAPHICS, prepass_layout, 0, 3, fid)
			ok := true
			if split_opaque {
				ok = vulkan_traditional_draw_pass(cmd, fc, prepass_pipeline, prepass_layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK) &&
					vulkan_traditional_draw_pass(cmd, fc, prepass_pipeline, prepass_layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE)
			} else {
				ok = vulkan_traditional_draw_pass(cmd, fc, prepass_pipeline, prepass_layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK)
			}
			if ok && desc.include_terrain {
				_ = terrain_mesh_record_depth_prepass(cmd)
			}
			vk.CmdEndRendering(cmd)
			if !ok do return false
		}
	}

	// Main scene render.
	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = color_info.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = desc.color_clear}},
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = depth_info.view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD if desc.depth_prepass else .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = desc.depth_clear, stencil = 0}},
	}
	ri := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D{offset = {0, 0}, extent = extent},
		layerCount = 1,
		colorAttachmentCount = 1,
		pColorAttachments = &color_attachment,
		pDepthAttachment = &depth_attachment,
		pStencilAttachment = &depth_attachment,
	}
	vk.CmdBeginRendering(cmd, &ri)
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)
	if ib := traditional_index_buffer(); ib != {} {
		vk.CmdBindIndexBuffer(cmd, ib, 0, .UINT32)
	}

	if desc.include_opaque {
		if desc.color_pipeline != nil {
			pipeline, layout := vulkan_pipeline_vk(desc.color_pipeline)
			if pipeline == {} || layout == {} {
				vk.CmdEndRendering(cmd)
				return false
			}
			vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, fid)
			ok := true
			if split_opaque {
				ok = vulkan_traditional_draw_pass(cmd, fc, pipeline, layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK) &&
					vulkan_traditional_draw_pass(cmd, fc, pipeline, layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE)
			} else {
				ok = vulkan_traditional_draw_pass(cmd, fc, pipeline, layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK)
			}
			if !ok {
				vk.CmdEndRendering(cmd)
				return false
			}
		} else {
			opaque_raw := traditional_pick(st.pipeline_opaque, st.pipeline_opaque_static)
			back_raw := traditional_pick(st.pipeline_opaque_cull_back, st.pipeline_opaque_cull_back_static)
			if !traditional_backface_cull_enabled() do back_raw = nil
			opaque_pipeline, opaque_layout := vulkan_pipeline_vk(opaque_raw)
			back_pipeline, _ := vulkan_pipeline_vk(back_raw)
			if back_pipeline == {} do back_pipeline = opaque_pipeline
			if opaque_pipeline == {} || opaque_layout == {} {
				vk.CmdEndRendering(cmd)
				return false
			}
			vulkan_descriptor_bind_sets(cmd, .GRAPHICS, opaque_layout, 0, 3, fid)
			ok := true
			if !split_opaque {
				ok = vulkan_traditional_draw_pass(cmd, fc, opaque_pipeline, opaque_layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK)
			} else {
				ok = vulkan_traditional_draw_pass(cmd, fc, back_pipeline, opaque_layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK) &&
					vulkan_traditional_draw_pass(cmd, fc, opaque_pipeline, opaque_layout, base_pc, TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE)
			}
			if !ok {
				vk.CmdEndRendering(cmd)
				return false
			}
			vulkan_imposter_record(cmd, fc)
		}
	}

	if desc.include_sky {
		post_chain_draw_sky(cmd, fc)
	}

	if desc.include_transparent {
		transparent_raw := traditional_pick(st.pipeline_transparent, st.pipeline_transparent_static)
		transparent_pipeline, transparent_layout := vulkan_pipeline_vk(transparent_raw)
		if transparent_pipeline != {} && transparent_layout != {} {
			vulkan_descriptor_bind_sets(cmd, .GRAPHICS, transparent_layout, 0, 3, fid)
			if TR_TRANSPARENT_VALID {
				vulkan_traditional_draw_transparent(cmd, transparent_pipeline, transparent_layout, base_pc)
			} else {
				_ = vulkan_traditional_draw_pass(cmd, fc, transparent_pipeline, transparent_layout, base_pc, TR_PASS_TRANSPARENT, COMPACT_CLASS_TRANSPARENT)
			}
		}
	}

	if desc.include_terrain {
		terrain_consume_generated()
		if terrain_mesh_active() {
			_ = terrain_mesh_record_indirect(cmd, desc.terrain_pipeline)
		}
	}

	vk.CmdEndRendering(cmd)
	_ = extension_target_barrier(cmd, desc.color_target, .SHADER_READ_ONLY_OPTIMAL)
	_ = extension_target_barrier(cmd, desc.depth_target, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
	return true
}

// Generic tonemap composite: renders source target through the core composite
// pipeline into dest using a dedicated descriptor set.
extension_host_composite_view :: proc(desc: ^Extension_Composite_Desc) -> bool {
	if desc == nil || desc.cmd == {} do return false
	cmd := desc.cmd
	src: Extension_Target_Info
	dst: Extension_Target_Info
	depth: Extension_Target_Info
	if !extension_host_target_info(desc.source_target, &src) do return false
	if !extension_host_target_info(desc.dest_target, &dst) do return false
	has_depth := extension_host_target_info(desc.depth_target, &depth)

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_composite == nil || st.post_static_layout == {} do return false

	frame_addr := desc.frame_context_addr
	if frame_addr == 0 {
		fc := &BF_GPU_STATE.module.frame_ctx
		if desc.use_view_context {
			patched := fc.frame_ctx
			w := desc.screen_w > 0.0 ? u32(desc.screen_w) : src.extent.width
			h := desc.screen_h > 0.0 ? u32(desc.screen_h) : src.extent.height
			patched.screen_width = f32(max(w, 1))
			patched.screen_height = f32(max(h, 1))
			patched.tile_count_x = (max(w, 1) + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
			patched.tile_count_y = (max(h, 1) + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
			if desc.camera_entity != 0 && desc.camera_entity != INVALID_INDEX {
				if sparse_map_dense(&BF_GPU_STATE.module.gpu.sparse.cameras, desc.camera_entity) != INVALID_INDEX {
					patched.active_camera_entity = desc.camera_entity
				}
			}
			if desc.disable_forward_plus {
				patched.enable_forward_plus_point_lights = 0
				patched.enable_forward_plus_spot_lights = 0
				patched.forward_plus_full_pool = 1
			}
			if !extension_scene_upload_view_context(cmd, &patched) do return false
			frame_addr = fc.buffers[Gpu_Buffer_Kind.Extension_View_Frame_Context].device_addr
		} else {
			frame_addr = fc.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
		}
	}
	if EXTENSION_HOST_STATE.composite_pool == {} {
		pool_sizes := [1]vk.DescriptorPoolSize {
			{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = u32(MAX_FRAMES_IN_FLIGHT * POST_STATIC_BINDING_COUNT)},
		}
		pool_info := vk.DescriptorPoolCreateInfo {
			sType = .DESCRIPTOR_POOL_CREATE_INFO,
			maxSets = MAX_FRAMES_IN_FLIGHT,
			poolSizeCount = 1,
			pPoolSizes = &pool_sizes[0],
		}
		if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &EXTENSION_HOST_STATE.composite_pool) != .SUCCESS {
			return false
		}
		layouts: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSetLayout
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT do layouts[i] = st.post_static_layout
		alloc := vk.DescriptorSetAllocateInfo {
			sType = .DESCRIPTOR_SET_ALLOCATE_INFO,
			descriptorPool = EXTENSION_HOST_STATE.composite_pool,
			descriptorSetCount = MAX_FRAMES_IN_FLIGHT,
			pSetLayouts = &layouts[0],
		}
		if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc, &EXTENSION_HOST_STATE.composite_sets[0]) != .SUCCESS {
			vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, EXTENSION_HOST_STATE.composite_pool, nil)
			EXTENSION_HOST_STATE.composite_pool = {}
			return false
		}
	}
	if EXTENSION_HOST_STATE.composite_sets[slot] == {} do return false
	set := EXTENSION_HOST_STATE.composite_sets[slot]

	sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[st.post_sampler]; ok do sampler = s
	depth_sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[st.post_depth_sampler]; ok do depth_sampler = s
	fallback_view := st.hdr.view
	depth_view := fallback_view
	depth_layout := vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL
	if has_depth {
		depth_view = depth.sample_view
		depth_layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL
	}
	// Bindings mirror the core post static set (0..19).
	infos := [POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo {
		{sampler = sampler, imageView = src.sample_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = depth_sampler, imageView = depth_view, imageLayout = depth_layout},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_trans(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_multi(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_sky(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_aerial(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fallback_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
	}
	writes: [POST_STATIC_BINDING_COUNT]vk.WriteDescriptorSet
	for i in 0 ..< POST_STATIC_BINDING_COUNT {
		writes[i] = vk.WriteDescriptorSet {
			sType = .WRITE_DESCRIPTOR_SET,
			dstSet = set,
			dstBinding = u32(i),
			descriptorCount = 1,
			descriptorType = .COMBINED_IMAGE_SAMPLER,
			pImageInfo = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, POST_STATIC_BINDING_COUNT, &writes[0], 0, nil)

	if !extension_target_barrier(cmd, desc.source_target, .SHADER_READ_ONLY_OPTIMAL) do return false
	if has_depth {
		if !extension_target_barrier(cmd, desc.depth_target, .DEPTH_STENCIL_READ_ONLY_OPTIMAL) do return false
	}
	if !extension_target_barrier(cmd, desc.dest_target, .COLOR_ATTACHMENT_OPTIMAL) do return false

	attachment := vk.RenderingAttachmentInfo {
		sType = .RENDERING_ATTACHMENT_INFO,
		imageView = dst.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp = .CLEAR,
		storeOp = .STORE,
		clearValue = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0, 0, 0, 0}}},
	}
	ri := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D{offset = {0, 0}, extent = dst.extent},
		layerCount = 1,
		colorAttachmentCount = 1,
		pColorAttachments = &attachment,
	}
	vk.CmdBeginRendering(cmd, &ri)
	viewport := vk.Viewport {
		x = 0, y = 0,
		width = f32(dst.extent.width), height = f32(dst.extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = dst.extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)

	settings := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	exposure_state_addr: u64 = 0
	if desc.use_exposure_state do exposure_state_addr = desc.exposure_state_addr
	exposure := post_chain_resolved_exposure(settings, exposure_state_addr)
	PC := PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		exposure_state_buffer_addr       = exposure_state_addr,
		param                            = 0.0,
		param2                           = desc.display_px_ratio > 0.0 ? desc.display_px_ratio : 1.0,
		exposure                         = exposure,
		tonemap                          = u32(settings.tonemap),
		color_saturation                 = settings.color_saturation,
		color_contrast                   = settings.color_contrast,
		color_brightness                 = settings.color_brightness,
		color_gamma                      = settings.color_gamma,
		vignette_intensity               = settings.vignette_intensity,
		vignette_radius                  = settings.vignette_radius,
		color_tint_r                     = settings.color_tint[0],
		color_tint_g                     = settings.color_tint[1],
		color_tint_b                     = settings.color_tint[2],
		shadow_cascade_buffer_addr       = vulkan_shadow_cascade_buffer_addr(int(BF_GPU_STATE.vulkan.frame_index)),
	}
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_composite)
	if pipeline == {} || layout == {} {
		vk.CmdEndRendering(cmd)
		return false
	}
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	post_chain_draw_fullscreen(cmd, layout, set, PC)
	vk.CmdEndRendering(cmd)
	_ = extension_target_barrier(cmd, desc.dest_target, .SHADER_READ_ONLY_OPTIMAL)
	return true
}

extension_host_get_main_camera :: proc(out: ^Extension_Camera_Info) -> bool {
	if out == nil do return false
	gpu := &BF_GPU_STATE.module.gpu
	idx := int(gpu.frame_active_camera)
	if idx < 0 || idx >= len(gpu.cameras.data) do return false
	out.camera = gpu.cameras.data[idx]
	out.entity = gpu.frame_active_camera_entity
	return true
}

extension_host_add_secondary_camera :: proc(
	proj_vulkan: ^[16]f32,
	near, far: f32,
	out_dense, out_entity: ^u32,
) -> bool {
	if proj_vulkan == nil do return false
	gpu := &BF_GPU_STATE.module.gpu
	base_idx := int(gpu.frame_active_camera)
	if gpu.frame_active_camera == INVALID_INDEX || base_idx >= len(gpu.cameras.data) do return false
	base := gpu.cameras.data[base_idx]
	cam := base
	cam.proj_vulkan = proj_vulkan^
	if inv, ok := mat4_inverse(cam.proj_vulkan); ok do cam.proj_vulkan_inv = inv
	cam.view_proj_vulkan = mat4_mul(cam.proj_vulkan, cam.view)
	if inv, ok := mat4_inverse(cam.view_proj_vulkan); ok do cam.view_proj_vulkan_inv = inv
	cam.frustum = frustum_planes_from_view_proj(cam.view_proj_vulkan)
	cam.params = mth.Vec4{near, far, 0, 0}
	dense := u32(len(gpu.cameras.data))
	append(&gpu.cameras.data, cam)
	entity := EXTENSION_HOST_STATE.secondary_max_entity + u32(RENDER_MAX_VIEW_PANES) + 2 + EXTENSION_HOST_STATE.secondary_count
	EXTENSION_HOST_STATE.secondary_count += 1
	sparse_map_assign(&gpu.sparse.cameras, entity, dense)
	gpu.cameras.dense_used = u32(len(gpu.cameras.data))
	if out_dense != nil do out_dense^ = dense
	if out_entity != nil do out_entity^ = entity
	return true
}

extension_host_get_frame_context_addr :: proc() -> u64 {
	return BF_GPU_STATE.module.frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
}

	extension_host_aux_view_supported :: proc() -> bool {
	// Low-tier devices fall back to screen-space scope magnification instead of
	// paying for a second full geometry pass.
	if gpu_low_tier() do return false
	return vulkan_traditional_initialized() &&
		vulkan_traditional_geometry_ready() &&
		vulkan_traditional_msaa_samples() == 1
}

extension_host_view_panes_active :: proc() -> bool {
	return view_panes_frame_count() > 0
}

extension_host_wait_idle :: proc() {
	if BF_GPU_STATE.vulkan.device != nil {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}
}

// ---------------------------------------------------------------------------
// Frame info helpers
// ---------------------------------------------------------------------------

extension_frame_info_fill :: proc(
	cmd: vk.CommandBuffer,
	exposure: f32,
	exposure_state_addr: u64,
	debug_view: u32,
) -> Extension_Frame_Info {
	st := &BF_GPU_STATE.vulkan.post_chain
	fc := &BF_GPU_STATE.module.frame_ctx
	settings := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	state_addr := exposure_state_addr
	if state_addr == 0 && settings.exposure_mode == .Auto {
		state := fc.buffers[Gpu_Buffer_Kind.Exposure_State]
		if state.device_addr != 0 do state_addr = state.device_addr
	}
	info := Extension_Frame_Info {
		api_version           = EXTENSION_ABI_VERSION,
		cmd                   = cmd,
		frame_slot            = int(BF_GPU_STATE.vulkan.frame_index),
		image_index           = 0,
		render_extent         = st.render_extent,
		swapchain_extent      = BF_GPU_STATE.vulkan.swapchain.extent,
		dt                    = BF_GPU_STATE.module.frame_dt,
		time                  = BF_GPU_STATE.module.frame_time,
		exposure              = exposure,
		exposure_state_addr   = state_addr,
		frame_context_addr    = fc.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		display_px_per_target = 1.0,
		hdr_target            = EXTENSION_TARGET_CORE_HDR,
		ldr_target            = EXTENSION_TARGET_CORE_LDR,
		depth_target          = EXTENSION_TARGET_CORE_DEPTH,
		debug_view            = debug_view,
		tonemap               = u32(settings.tonemap),
		color_saturation      = settings.color_saturation,
		color_contrast        = settings.color_contrast,
		color_brightness      = settings.color_brightness,
		color_gamma           = settings.color_gamma,
		color_tint            = settings.color_tint,
		vignette_intensity    = settings.vignette_intensity,
		vignette_radius       = settings.vignette_radius,
	}
	if st.hdr.image != {} {
		info.hdr_bindless = vulkan_descriptor_bindless_index(st.hdr.handle)
		if info.hdr_bindless == INVALID_DESCRIPTOR_INDEX {
			info.hdr_bindless = vulkan_descriptor_bind_texture(st.hdr.handle, st.hdr.view, .SHADER_READ_ONLY_OPTIMAL)
		}
	}
	if st.ldr.image != {} {
		info.ldr_bindless = vulkan_descriptor_bindless_index(st.ldr.handle)
		if info.ldr_bindless == INVALID_DESCRIPTOR_INDEX {
			info.ldr_bindless = vulkan_descriptor_bind_texture(st.ldr.handle, st.ldr.view, .SHADER_READ_ONLY_OPTIMAL)
		}
		info.display_px_per_target = f32(max(BF_GPU_STATE.vulkan.swapchain.extent.height, 1)) /
			f32(max(st.ldr.extent.height, 1))
	}
	if st.bloom.image != {} {
		info.bloom_bindless = vulkan_descriptor_bindless_index(st.bloom.handle)
	}
	if di: Extension_Target_Info; extension_host_target_info(EXTENSION_TARGET_CORE_DEPTH, &di) {
		info.depth_bindless = di.bindless_index
	}
	if st.hdr.image != {} && st.hdr.extent.height > 0 {
		info.display_px_per_target = f32(max(BF_GPU_STATE.vulkan.swapchain.extent.height, 1)) /
			f32(max(st.hdr.extent.height, 1))
	}
	return info
}

post_chain_pc_for_frame :: proc() -> PC_Post_Pass {
	settings := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	fc := &BF_GPU_STATE.module.frame_ctx
	return PC_Post_Pass {
		frame_global_context_buffer_addr = fc.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		tonemap        = u32(settings.tonemap),
		color_saturation = settings.color_saturation,
		color_contrast = settings.color_contrast,
		color_brightness = settings.color_brightness,
		color_gamma = settings.color_gamma,
		vignette_intensity = settings.vignette_intensity,
		vignette_radius = settings.vignette_radius,
		color_tint_r = settings.color_tint[0],
		color_tint_g = settings.color_tint[1],
		color_tint_b = settings.color_tint[2],
		shadow_cascade_buffer_addr = vulkan_shadow_cascade_buffer_addr(int(BF_GPU_STATE.vulkan.frame_index)),
	}
}

// Records the extension scene hook as a Frame_Recorder pass between the main
// traditional geometry pass and the post chain.
extension_scene_record :: proc(rec: ^Frame_Recorder) -> bool {
	if rec == nil || rec.ctx == nil do return true
	cmd := frame_recorder_command_buffer(rec)
	if cmd == {} do return true
	settings := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	exposure := post_chain_resolved_exposure(settings, 0)
	info := extension_frame_info_fill(cmd, exposure, 0, debug_view_ordinal())
	info.image_index = rec.image_index
	return extension_hooks_on_geometry_complete(&info)
}

render_pass_extension_scene :: proc(ctx: ^Frame_Context_State, image_index: u32) -> Frame_Pass_Desc {
	_ = ctx
	_ = image_index
	return Frame_Pass_Desc {
		name   = "BF_GPU.Extensions.Scene",
		phase  = .Frame,
		record = extension_scene_record,
	}
}
