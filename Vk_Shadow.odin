// Cascaded directional shadow map and PCSS receiver data. D32_SFLOAT array of
// SHADOW_CASCADE_MAX layers; cascades fit the camera frustum slices with a
// practical split scheme, snap centres to light-space texel grid, and render the
// compact caster list once per cascade. Traditional.vert is reused with
// renderMode == 1 so vertex decode/skinning stay single-sourced. Traditional.frag
// computes penumbra = (receiver - blocker) * depthScale * tan(angularRadius) * softness.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:math"
import "core:os"
import "core:strings"
import mth "../../Core/BF_Math"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

SHADOW_MAP_SIZE :: 2048

// Per-cascade culling emits one command array and one payload array per cascade;
// scenes past either cap fall back to the shared caster list that frame.
SHADOW_CULL_MAX_GROUPS    :: 1024
SHADOW_CULL_MAX_INSTANCES :: 65536

// Frames between cull-effectiveness stat lines when BF_GPU_SHADOW_CASCADE_STATS=1.
SHADOW_CULL_STATS_LOG_INTERVAL :: 120

// Same direction as the key light in Traditional.frag (toward the light). Kept
// side-lit: near-vertical sun degrades to a roof-height map and occludes facades.
@(private)
SHADOW_LIGHT_DIR := mth.Vec3{0.60, 0.55, -0.45}

@(private)
SHADOW_PCSS_MAX_RADIUS_UV :: f32(16.0 / f32(SHADOW_MAP_SIZE))

@(private)
Vulkan_Shadow_State :: struct {
	initialized:    bool,
	image:          vk.Image,
	// Array view for forward/debug samplers.
	array_view:      vk.ImageView,
	// One 2D view per cascade for dynamic rendering targets.
	render_views:   [SHADOW_CASCADE_MAX]vk.ImageView,
	image_handle:   Gpu_Image_Handle,
	sampler_handle: Gpu_Sampler_Handle,
	// Packed (sampler << 24 | texture) bindless handle; INVALID_INDEX if unregistered.
	bindless:        u32,
	// Shading only samples the map when rendered this frame, so a skipped pass
	// cannot feed uninitialized depth.
	valid_this_frame: bool,
	pipeline:        rawptr,

	// Fitted cascade state for cascade_buffers.
	cascade_count:   u32,
	light_view_projs: [SHADOW_CASCADE_MAX]mth.Mat4,
	texel_worlds:    [SHADOW_CASCADE_MAX]f32,
	extents:         [SHADOW_CASCADE_MAX]f32,
	splits:          [SHADOW_CASCADE_MAX]f32,
	depth_near:      [SHADOW_CASCADE_MAX]f32,
	depth_far:       [SHADOW_CASCADE_MAX]f32,

	// One persistent host-visible buffer per frame slot; the frame-slot timeline
	// wait ensures previous GPU work finished reading it before overwrite.
	cascade_buffers: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	cascade_mapped:  [MAX_FRAMES_IN_FLIGHT]rawptr,

	// Created only when cull is enabled. cull_commands holds SHADOW_CASCADE_MAX
	// regions of SHADOW_CULL_MAX_GROUPS; cull_instances one payload array of
	// SHADOW_CULL_MAX_INSTANCES per cascade.
	cull_enabled:   bool,
	cull_pipeline:  rawptr,
	cull_shader:    rawptr,
	cull_commands:  [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	cull_instances: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,

	// Host-visible counters per cascade, written by cull and read back a couple
	// frames later to prove the pass reduces work. Only with CASCADE_STATS=1.
	cull_stats:         [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	cull_stats_mapped:  [MAX_FRAMES_IN_FLIGHT]rawptr,
	cull_stats_enabled: bool,

	// Static-map cache; see shadow_cache_key for dependencies.
	cache_valid:   bool,
	cache_key:     Shadow_Cache_Key,
	last_key:      Shadow_Cache_Key,
	stable_frames: u32,
}

// Every host-observable map input: fitted cascades, culling camera and scene
// change sets. `valid` is false when no camera resolved; cache never engages.
Shadow_Cache_Key :: struct {
	light:        [SHADOW_CASCADE_MAX]mth.Mat4,
	splits:       mth.Vec4,
	cascade_count:u32,
	view:         mth.Mat4, // culling camera view
	proj:         mth.Mat4, // culling camera projection (Vulkan clip space)
	live_count:   u32,
	added:        u32,
	updated:      u32,
	removed:      u32,
	// Terrain geometry/decal revision so sculpt edits invalidate the cached map.
	terrain:      u64,
	valid:        bool,
}

@(private)
VULKAN_SHADOW_STATE: Vulkan_Shadow_State

@(private)
shadow_destroy_map :: proc(
	handle: Gpu_Image_Handle,
	array_view: vk.ImageView,
	render_views: [SHADOW_CASCADE_MAX]vk.ImageView,
) {
	if BF_GPU_STATE.vulkan.device == nil do return
	for view in render_views {
		if view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
	}
	if array_view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, array_view, nil)
	if handle != GPU_IMAGE_INVALID do vulkan_backend_destroy_image(handle)
}

// Off by default; enables per-cascade caster culling before the shadow pass.
@(private)
shadow_cascade_cull_parse :: proc(env: string) -> bool {
	switch env {
	case "", "0", "off", "false":
		return false
	}
	return true
}

@(private)
shadow_cascade_cull_enabled :: proc() -> bool {
	return shadow_cascade_cull_parse(os.get_env_alloc("BF_GPU_SHADOW_CASCADE_CULL", context.temp_allocator))
}

@(private)
shadow_cascade_cull_stats_enabled :: proc() -> bool {
	return shadow_cascade_cull_parse(os.get_env_alloc("BF_GPU_SHADOW_CASCADE_STATS", context.temp_allocator))
}

// Called from vulkan_traditional_init; on failure the renderer shades no shadows.
vulkan_shadow_init :: proc() -> bool {
	st := &VULKAN_SHADOW_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil {
		return false
	}
	if !vulkan_descriptor_initialized() {
		return false
	}

	desc := image_description_default(
		.D32_Sfloat,
		{width = SHADOW_MAP_SIZE, height = SHADOW_MAP_SIZE},
		{.Depth_Stencil_Attachment, .Sampled, .Transfer_Src},
	)
	desc.array_layers = SHADOW_CASCADE_MAX
	handle := vulkan_backend_create_image(desc)
	if handle == GPU_IMAGE_INVALID {
		log.error("[BF_GPU/Vulkan] shadow: image creation failed")
		return false
	}
	img_entry, img_ok := VULKAN_IMAGE_MAP[handle]
	if !img_ok || img_entry == nil {
		log.error("[BF_GPU/Vulkan] shadow: image not registered")
		shadow_destroy_map(handle, {}, {})
		return false
	}

	array_desc := image_view_description_default(handle, .View_2D_Array, .D32_Sfloat)
	array_desc.base_mip = 0
	array_desc.mip_count = 1
	array_desc.base_layer = 0
	array_desc.layer_count = SHADOW_CASCADE_MAX
	array_view, array_ok := vulkan_create_image_view_for_image(img_entry, array_desc)
	if !array_ok || array_view == {} {
		log.error("[BF_GPU/Vulkan] shadow: array view creation failed")
		shadow_destroy_map(handle, {}, {})
		return false
	}

	render_views: [SHADOW_CASCADE_MAX]vk.ImageView
	for i in 0 ..< SHADOW_CASCADE_MAX {
		view_desc := image_view_description_default(handle, .View_2D, .D32_Sfloat)
		view_desc.base_mip = 0
		view_desc.mip_count = 1
		view_desc.base_layer = u32(i)
		view_desc.layer_count = 1
		view, view_ok := vulkan_create_image_view_for_image(img_entry, view_desc)
		if !view_ok || view == {} {
			log.errorf("[BF_GPU/Vulkan] shadow: render view %d creation failed", i)
			shadow_destroy_map(handle, array_view, render_views)
			return false
		}
		render_views[i] = view
	}

	sampler_desc := sampler_description_default()
	sampler_desc.min_filter = .Nearest
	sampler_desc.mag_filter = .Nearest
	sampler_desc.mipmap_mode = .Nearest
	sampler_desc.address_u = .Clamp_To_Edge
	sampler_desc.address_v = .Clamp_To_Edge
	sampler_desc.address_w = .Clamp_To_Edge
	sampler_handle := vulkan_backend_create_sampler(sampler_desc)
	if sampler_handle == GPU_SAMPLER_INVALID {
		log.error("[BF_GPU/Vulkan] shadow: sampler creation failed")
		shadow_destroy_map(handle, array_view, render_views)
		return false
	}

	texture_index := vulkan_descriptor_bind_texture(handle, array_view, .SHADER_READ_ONLY_OPTIMAL)
	sampler_index := vulkan_descriptor_bind_sampler(sampler_handle, VULKAN_SAMPLER_MAP[sampler_handle])
	if texture_index == INVALID_DESCRIPTOR_INDEX || sampler_index == INVALID_DESCRIPTOR_INDEX {
		log.error("[BF_GPU/Vulkan] shadow: bindless registration failed")
		vulkan_backend_destroy_sampler(sampler_handle)
		shadow_destroy_map(handle, array_view, render_views)
		return false
	}

	if !vulkan_shadow_build_pipeline() {
		vulkan_descriptor_unbind_texture(handle)
		vulkan_backend_destroy_sampler(sampler_handle)
		shadow_destroy_map(handle, array_view, render_views)
		return false
	}

	// CPU_TO_GPU keeps the write path allocation-free.
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, created := vulkan_create_buffer(
			vk.DeviceSize(size_of(Gpu_Shadow_Cascade_Data)),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.CPU_TO_GPU,
		)
		if !created {
			log.error("[BF_GPU/Vulkan] shadow: cascade buffer creation failed")
			vulkan_shadow_shutdown()
			return false
		}
		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS {
			vulkan_destroy_buffer_now(&buf)
			log.error("[BF_GPU/Vulkan] shadow: cascade buffer map failed")
			vulkan_shadow_shutdown()
			return false
		}
		st.cascade_buffers[slot] = buf
		st.cascade_mapped[slot] = mapped
	}

	st.image          = img_entry.image
	st.array_view     = array_view
	st.render_views   = render_views
	st.image_handle   = handle
	st.sampler_handle = sampler_handle
	st.bindless       = (sampler_index << 24) | (texture_index & 0x00FFFFFF)

	st.cull_enabled = shadow_cascade_cull_enabled()
	if st.cull_enabled && !vulkan_shadow_build_cull() {
		log.warn("[BF_GPU/Vulkan] shadow: per-cascade culling unavailable; using the shared caster list")
		st.cull_enabled = false
	}

	st.initialized    = true
	log.infof(
		"[BF_GPU/Vulkan] shadow map ready (%d² x %d cascades, bindless=0x%08X)",
		SHADOW_MAP_SIZE, SHADOW_CASCADE_MAX, st.bindless,
	)
	return true
}

// Shares descriptor set layouts and push-constant block with the traditional pass.
@(private)
vulkan_shadow_build_pipeline :: proc() -> bool {
	vert_path := strings.clone_to_cstring("Passes/Shading/Common/Traditional.vert")
	frag_path := strings.clone_to_cstring("Passes/Shading/Shadow/Shadow.frag")
	vert := vulkan_backend_compile_shader_impl(vert_path, "vertex")
	if vert == nil {
		log.error("[BF_GPU/Vulkan] shadow: failed to compile Traditional.vert")
		return false
	}
	frag := vulkan_backend_compile_shader_impl(frag_path, "fragment")
	if frag == nil {
		log.error("[BF_GPU/Vulkan] shadow: failed to compile Shadow.frag")
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.Shadow",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = TR_PC_BYTE_SIZE,
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		color_formats          = nil,
		depth_format           = .D32_SFLOAT,
		depth_test             = true,
		depth_write            = true,
		// Both faces: glTF materials are double-sided and the shell is thin, so a
		// single-sided shadow pass would leak light through it.
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
	}
	pipeline := vulkan_create_graphics_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] shadow: pipeline build failed")
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	VULKAN_SHADOW_STATE.pipeline = pipeline
	return true
}

// Failure disables the feature but keeps the shadow map.
@(private)
vulkan_shadow_build_cull :: proc() -> bool {
	st := &VULKAN_SHADOW_STATE

	path := strings.clone_to_cstring("Passes/Shadow/ShadowCascadeCull.comp", context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.error("[BF_GPU/Vulkan] shadow: failed to compile ShadowCascadeCull.comp")
		return false
	}
	desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.ShadowCascadeCull",
		compute_shader         = shader,
		push_constant_size     = u32(size_of(PC_Shadow_Cascade_Cull)),
		descriptor_set_layouts = nil, // buffer_reference only; no bindings
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] shadow: cascade cull pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}
	st.cull_pipeline = pipeline
	st.cull_shader = shader
	st.cull_stats_enabled = shadow_cascade_cull_stats_enabled()

	command_bytes  := vk.DeviceSize(SHADOW_CASCADE_MAX) * vk.DeviceSize(SHADOW_CULL_MAX_GROUPS) * vk.DeviceSize(size_of(GPU_Indirect_Command))
	instance_bytes := vk.DeviceSize(SHADOW_CASCADE_MAX) * vk.DeviceSize(SHADOW_CULL_MAX_INSTANCES) * 4
	stats_bytes    := vk.DeviceSize(SHADOW_CASCADE_MAX) * 2 * vk.DeviceSize(size_of(u32))
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		commands, commands_ok := vulkan_create_buffer(
			command_bytes,
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .INDIRECT_BUFFER},
			.GPU_ONLY,
		)
		if !commands_ok {
			log.error("[BF_GPU/Vulkan] shadow: cascade command buffer creation failed")
			vulkan_shadow_destroy_cull()
			return false
		}
		instances, instances_ok := vulkan_create_buffer(
			instance_bytes,
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.GPU_ONLY,
		)
		if !instances_ok {
			vulkan_destroy_buffer_now(&commands)
			log.error("[BF_GPU/Vulkan] shadow: cascade instance buffer creation failed")
			vulkan_shadow_destroy_cull()
			return false
		}
		st.cull_commands[slot] = commands
		st.cull_instances[slot] = instances

		if st.cull_stats_enabled {
			stats, stats_ok := vulkan_create_buffer(
				stats_bytes,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_ONLY,
			)
			if !stats_ok {
				st.cull_stats_enabled = false
				continue
			}
			mapped: rawptr
			if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, stats.allocation, &mapped) != .SUCCESS || mapped == nil {
				vulkan_destroy_buffer_now(&stats)
				st.cull_stats_enabled = false
				continue
			}
			st.cull_stats[slot] = stats
			st.cull_stats_mapped[slot] = mapped
		}
	}
	if st.cull_stats_enabled do log.info("[BF_GPU/Vulkan] shadow: per-cascade cull stats enabled")
	log.info("[BF_GPU/Vulkan] shadow: per-cascade culling enabled")
	return true
}

@(private)
vulkan_shadow_destroy_cull :: proc() {
	st := &VULKAN_SHADOW_STATE
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if st.cull_commands[slot].allocation != nil do vulkan_destroy_buffer_now(&st.cull_commands[slot])
		if st.cull_instances[slot].allocation != nil do vulkan_destroy_buffer_now(&st.cull_instances[slot])
		if st.cull_stats[slot].allocation != nil {
			if st.cull_stats_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.cull_stats[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.cull_stats[slot])
		}
	}
	st.cull_stats_mapped  = {}
	st.cull_stats_enabled = false
	if st.cull_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.cull_pipeline)
		st.cull_pipeline = nil
	}
	if st.cull_shader != nil {
		vulkan_backend_destroy_shader_impl(st.cull_shader)
		st.cull_shader = nil
	}
	st.cull_enabled = false
}

// Returns false when off or the scene exceeds fixed buffers; caller draws the
// shared caster list once per cascade instead.
@(private)
shadow_record_cascade_cull :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	fid: int,
	group_count: u32,
) -> bool {
	st := &VULKAN_SHADOW_STATE
	if !st.cull_enabled || st.cull_pipeline == nil do return false
	if group_count == 0 || group_count > u32(SHADOW_CULL_MAX_GROUPS) do return false
	if frame_ctx.buffers[Gpu_Buffer_Kind.Global_Instance_Index].capacity > u64(SHADOW_CULL_MAX_INSTANCES) do return false

	group_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Global_Draw_Group].device_addr
	if group_addr == 0 do return false
	pipeline, layout := vulkan_pipeline_vk(st.cull_pipeline)
	if pipeline == {} || layout == {} do return false

	pc := PC_Shadow_Cascade_Cull {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		draw_group_buffer_addr           = group_addr,
		cascade_buffer_addr              = u64(st.cascade_buffers[fid].device_address),
		shadow_command_buffer_addr       = u64(st.cull_commands[fid].device_address),
		shadow_instance_buffer_addr      = u64(st.cull_instances[fid].device_address),
		instance_stride                  = u32(SHADOW_CULL_MAX_INSTANCES),
		cascade_count                    = st.cascade_count,
		group_stride                     = u32(SHADOW_CULL_MAX_GROUPS),
		group_count                      = group_count,
	}
	// Previous use of this slot is complete via the frame-slot timeline wait;
	// report then zero for this frame's cull input.
	if st.cull_stats_enabled && st.cull_stats_mapped[fid] != nil {
		stats := cast([^]u32)st.cull_stats_mapped[fid]
		if BF_GPU_STATE.module.frame_ctx.frame_idx % SHADOW_CULL_STATS_LOG_INTERVAL == 0 {
			tested, kept: u64
			for c in 0 ..< int(st.cascade_count) {
				tested += u64(stats[c*2])
				kept += u64(stats[c*2+1])
			}
			if tested > 0 {
				fmt.printfln(
					"[BF_GPU/SHADOWCULL] casters tested=%d kept=%d culled=%.1f%%",
					tested, kept, 100.0 * f64(tested - kept) / f64(tested),
				)
			}
		}
		for i in 0 ..< int(SHADOW_CASCADE_MAX) * 2 do stats[i] = 0
		pc.shadow_stats_buffer_addr = u64(st.cull_stats[fid].device_address)
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline)
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(PC_Shadow_Cascade_Cull)), cast([^]u8)&pc)
	vk.CmdDispatch(cmd, st.cascade_count * group_count, 1, 1)
	return true
}

// Makes compute-written commands and instance lists visible to indirect draw
// and the shadow vertex stage.
@(private)
shadow_cascade_cull_barrier :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.DRAW_INDIRECT, .VERTEX_SHADER},
		dstAccessMask = {.INDIRECT_COMMAND_READ, .SHADER_READ},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

vulkan_shadow_shutdown :: proc() {
	st := &VULKAN_SHADOW_STATE
	if !st.initialized do return

	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if st.cascade_buffers[slot].allocation != nil {
			if st.cascade_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.cascade_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.cascade_buffers[slot])
		}
	}
	vulkan_shadow_destroy_cull()
	if st.pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline)
	}
	if st.image_handle != GPU_IMAGE_INVALID {
		vulkan_descriptor_unbind_texture(st.image_handle)
	}
	if st.sampler_handle != GPU_SAMPLER_INVALID {
		vulkan_backend_destroy_sampler(st.sampler_handle)
	}
	if BF_GPU_STATE.vulkan.device != nil {
		for view in st.render_views {
			if view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		}
		if st.array_view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, st.array_view, nil)
	}
	if st.image_handle != GPU_IMAGE_INVALID {
		vulkan_backend_destroy_image(st.image_handle)
	}
	st^ = Vulkan_Shadow_State{bindless = INVALID_INDEX}
}

// Packed shadow-map handle, or INVALID_INDEX when not rendered this frame.
vulkan_shadow_bindless :: proc() -> u32 {
	if !VULKAN_SHADOW_STATE.initialized do return INVALID_INDEX
	if !VULKAN_SHADOW_STATE.valid_this_frame do return INVALID_INDEX
	return VULKAN_SHADOW_STATE.bindless
}

// Layered view + sampler for the per-pass descriptor.
vulkan_shadow_static :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	st := &VULKAN_SHADOW_STATE
	if !st.initialized || st.array_view == {} do return {}, {}, false
	if s, found := VULKAN_SAMPLER_MAP[st.sampler_handle]; found do sampler = s
	if sampler == {} do return {}, {}, false
	return st.array_view, sampler, true
}

// This frame slot's cascade table address (shadow + shading push constants).
vulkan_shadow_cascade_buffer_addr :: proc(slot: int) -> u64 {
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(VULKAN_SHADOW_STATE.cascade_buffers[slot].device_address)
}


@(private)
vec3_dot :: proc(a, b: mth.Vec3) -> f32 {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

@(private)
vec3_cross :: proc(a, b: mth.Vec3) -> mth.Vec3 {
	return {
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	}
}

@(private)
vec3_normalize :: proc(a: mth.Vec3) -> mth.Vec3 {
	l := math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
	if l <= 1e-8 do return a
	return {a[0] / l, a[1] / l, a[2] / l}
}

@(private)
shadow_light_direction :: proc() -> (d: mth.Vec3, ok: bool) {
	d = SHADOW_LIGHT_DIR
	// Match the shading pass order: resolved frame sun (procedural time-of-day
	// or baked environment), then authored directional light, so cascades and
	// shaded key light agree.
	if sun := BF_GPU_STATE.module.resolved_sun_dir; sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2] > 1e-6 {
		d = sun
	}
	if d.x * d.x + d.y * d.y + d.z * d.z <= 1e-6 {
		if sun := BF_GPU_STATE.module.environment.sun_direction; sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2] > 1e-6 {
			d = sun
		}
	}
	for light in BF_GPU_STATE.module.scene.lights {
		if light.type != .Directional || light.intensity <= 0 do continue
		// world_direction points where light shines; fit expects surface-to-light.
		d = mth.Vec3{-light.world_direction[0], -light.world_direction[1], -light.world_direction[2]}
		break
	}
	d = vec3_normalize(d)
	return d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 1e-6
}

@(private)
shadow_make_light_view :: proc(light: mth.Vec3, eye: mth.Vec3) -> mth.Mat4 {
	f := mth.Vec3{-light[0], -light[1], -light[2]}
	up := mth.Vec3{0, 1, 0}
	if math.abs(f[1]) > 0.99 {
		up = mth.Vec3{1, 0, 0}
	}
	s := vec3_normalize(vec3_cross(f, up))
	u := vec3_cross(s, f)

	view: mth.Mat4
	view[0] = s[0]; view[1] = u[0]; view[2] = -f[0]; view[3] = 0
	view[4] = s[1]; view[5] = u[1]; view[6] = -f[1]; view[7] = 0
	view[8] = s[2]; view[9] = u[2]; view[10] = -f[2]; view[11] = 0
	view[12] = -vec3_dot(s, eye)
	view[13] = -vec3_dot(u, eye)
	view[14] = vec3_dot(f, eye)
	view[15] = 1
	return view
}

@(private)
shadow_transform_point :: proc(m: mth.Mat4, p: mth.Vec3) -> mth.Vec3 {
	x := m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]
	y := m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]
	z := m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
	w := m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]
	if math.abs(w) > 1e-8 {
		return {x / w, y / w, z / w}
	}
	return {x, y, z}
}

// Converts positive view-space depth to clip-space z (0..1 for Vulkan).
@(private)
shadow_view_depth_to_ndc :: proc(proj: mth.Mat4, depth: f32) -> f32 {
	z := proj[10] * (-depth) + proj[14]
	w := proj[11] * (-depth) + proj[15]
	if math.abs(w) <= 1e-8 do return 0
	return z / w
}

// Unprojects the eight corners of a camera frustum slice.
@(private)
shadow_slice_corners :: proc(
	camera: ^Gpu_Camera,
	near_depth, far_depth: f32,
) -> [8]mth.Vec3 {
	corners: [8]mth.Vec3
	index := 0
	for plane in 0 ..< 2 {
		depth := plane == 0 ? near_depth : far_depth
		z_ndc := shadow_view_depth_to_ndc(camera.proj_vulkan, depth)
		for yi in 0 ..< 2 {
			for xi in 0 ..< 2 {
				x: f32 = xi == 0 ? -1.0 : 1.0
				y: f32 = yi == 0 ? -1.0 : 1.0
				corners[index] = shadow_transform_point(
					camera.view_proj_vulkan_inv,
					mth.Vec3{x, y, z_ndc},
				)
				index += 1
			}
		}
	}
	return corners
}

// Fits one light-space ortho projection to a camera frustum slice (slice only,
// never scene bounds), snapping centre and extent to whole light-space texels
// so camera translation cannot shimmer cascade edges.
@(private)
shadow_fit_cascade :: proc(
	camera: ^Gpu_Camera,
	light: mth.Vec3,
	near_depth, far_depth, split: f32,
	index: int,
) -> bool {
	corners := shadow_slice_corners(camera, near_depth, far_depth)

	center := mth.Vec3{}
	for corner in corners do center += corner
	center /= f32(len(corners))

	radius: f32 = 0
	for corner in corners {
		d := corner - center
		radius = max(radius, math.sqrt(vec3_dot(d, d)))
	}
	radius = max(radius, 0.5)

	dist := radius * 2.0 + 1.0
	eye := center + light * dist
	view := shadow_make_light_view(light, eye)

	min_x, min_y, min_z: f32 = 1e30, 1e30, 1e30
	max_x, max_y, max_z: f32 = -1e30, -1e30, -1e30
	for corner in corners {
		p := shadow_transform_point(view, corner)
		min_x = min(min_x, p[0]); max_x = max(max_x, p[0])
		min_y = min(min_y, p[1]); max_y = max(max_y, p[1])
		min_z = min(min_z, p[2]); max_z = max(max_z, p[2])
	}

	extent := max(max_x - min_x, max_y - min_y) * 0.5 * 1.05
	extent = max(extent, 0.01)
	texel := (extent * 2.0) / f32(SHADOW_MAP_SIZE)
	// Whole-texel extent keeps projected footprint stable across frames.
	extent = math.ceil(extent / texel) * texel
	texel = (extent * 2.0) / f32(SHADOW_MAP_SIZE)

	center_x := (min_x + max_x) * 0.5
	center_y := (min_y + max_y) * 0.5
	snapped_x := math.floor(center_x / texel + 0.5) * texel
	snapped_y := math.floor(center_y / texel + 0.5) * texel
	// Move world-space centre along light-space basis so the snapped projection
	// is centred on the texel grid.
	delta_x := snapped_x - center_x
	delta_y := snapped_y - center_y
	if math.abs(delta_x) > 1e-6 || math.abs(delta_y) > 1e-6 {
		f := mth.Vec3{-light[0], -light[1], -light[2]}
		up := mth.Vec3{0, 1, 0}
		if math.abs(f[1]) > 0.99 do up = mth.Vec3{1, 0, 0}
		s := vec3_normalize(vec3_cross(f, up))
		u := vec3_cross(s, f)
		center += s * delta_x + u * delta_y
		eye = center + light * dist
		view = shadow_make_light_view(light, eye)
	}

	near := -max_z - 1.0
	far := -min_z + 1.0
	if far <= near do far = near + 1.0

	proj := mat4_orthographic(extent * 2.0, 1.0, near, far)

	st := &VULKAN_SHADOW_STATE
	st.light_view_projs[index] = mat4_mul(proj, view)
	st.texel_worlds[index] = texel
	st.extents[index] = extent * 2.0
	st.splits[index] = split
	st.depth_near[index] = near
	st.depth_far[index] = far
	return true
}

// No-camera fallback: one cascade fitted to renderer world bounds.
@(private)
shadow_fit_scene_bounds :: proc() -> bool {
	if !BF_GPU_STATE.module.scene_bounds_valid do return false

	lo := BF_GPU_STATE.module.scene_bounds_min
	hi := BF_GPU_STATE.module.scene_bounds_max
	center := mth.Vec3{(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5}
	ex := (hi[0] - lo[0]) * 0.5
	ey := (hi[1] - lo[1]) * 0.5
	ez := (hi[2] - lo[2]) * 0.5
	radius := math.sqrt(ex * ex + ey * ey + ez * ez)
	if radius <= 1e-4 do return false

	light, ok := shadow_light_direction()
	if !ok do return false

	dist := radius * 2.0
	eye := center + light * dist
	view := shadow_make_light_view(light, eye)
	extent := radius * 1.05
	proj := mat4_orthographic(extent * 2.0, 1.0, dist - extent, dist + extent)

	st := &VULKAN_SHADOW_STATE
	st.cascade_count = 1
	st.light_view_projs = {}
	st.light_view_projs[0] = mat4_mul(proj, view)
	st.texel_worlds = {}
	st.texel_worlds[0] = (extent * 2.0) / f32(SHADOW_MAP_SIZE)
	st.extents = {}
	st.extents[0] = extent * 2.0
	st.splits = {}
	st.splits[0] = 1e6
	st.depth_near = {}
	st.depth_near[0] = dist - extent
	st.depth_far = {}
	st.depth_far[0] = dist + extent
	return true
}

// Practical split scheme (Blinn-style log/uniform blend, lambda = 0.75).
@(private)
shadow_cascade_splits :: proc(near, far: f32, count: u32) -> [SHADOW_CASCADE_MAX]f32 {
	splits: [SHADOW_CASCADE_MAX]f32
	if count == 0 do return splits
	far_v := far
	if far_v <= near do far_v = near + 1.0
	lambda := f32(0.75)
	for i in 0 ..< count {
		f := f32(i + 1) / f32(count)
		log_split := near * f32(math.pow(f64(far_v / near), f64(f)))
		uniform_split := near + (far_v - near) * f
		splits[i] = lambda * log_split + (1.0 - lambda) * uniform_split
	}
	splits[count - 1] = far_v
	return splits
}


@(private)
vulkan_shadow_fit_cascades :: proc() -> bool {
	st := &VULKAN_SHADOW_STATE
	gpu := &BF_GPU_STATE.module.gpu
	index := int(gpu.frame_active_camera)
	if index < 0 || index >= len(gpu.cameras.data) {
		return shadow_fit_scene_bounds()
	}
	camera := &gpu.cameras.data[index]
	near := max(camera.params[0], 0.01)
	far := min(camera.params[1], BF_GPU_STATE.module.settings.shadow_max_distance)
	if far <= near {
		st.cascade_count = 0
		return true
	}

	light, ok := shadow_light_direction()
	if !ok do return false

	count := shadow_cascade_count_for_taps(BF_GPU_STATE.module.settings.shadow_pcf_taps)
	count = min(count, u32(SHADOW_CASCADE_MAX))
	if count == 0 {
		st.cascade_count = 0
		return true
	}

	splits := shadow_cascade_splits(near, far, count)
	st.cascade_count = count
	st.light_view_projs = {}
	st.texel_worlds = {}
	st.extents = {}
	st.splits = splits
	st.depth_near = {}
	st.depth_far = {}

	for i in 0 ..< count {
		slice_near := i == 0 ? near : splits[i - 1]
		slice_far := splits[i]
		if !shadow_fit_cascade(camera, light, slice_near, slice_far, splits[i], int(i)) {
			// Degenerate cascade: fall back to scene-bounds single map.
			return shadow_fit_scene_bounds()
		}
	}
	return true
}

// Caster set is the camera-culled compact command list, so a changed camera or
// scene is exactly a changed map; a static view keeps its map.
@(private)
shadow_cache_key :: proc() -> Shadow_Cache_Key {
	st := &VULKAN_SHADOW_STATE
	key := Shadow_Cache_Key{
		light = st.light_view_projs,
		splits = mth.Vec4{
			st.splits[0], st.splits[1], st.splits[2], st.splits[3],
		},
		cascade_count = st.cascade_count,
	}

	scene := &BF_GPU_STATE.module.scene
	key.live_count = scene.live_count
	key.added      = u32(len(scene.added))
	key.updated    = u32(len(scene.updated))
	key.removed    = u32(len(scene.removed))
	key.terrain    = terrain_mesh_shadow_revision()

	gpu := &BF_GPU_STATE.module.gpu
	index := int(gpu.frame_active_camera)
	if index < 0 || index >= len(gpu.cameras.data) do return key
	camera := gpu.cameras.data[index]
	key.view  = camera.view
	key.proj  = camera.proj_vulkan
	key.valid = true
	return key
}

// Reports whether the previously cached map may be reused. Culling samples a
// Hi-Z pyramid trailing the camera by MAX_FRAMES_IN_FLIGHT frames, so a key is
// only trusted after it has held long enough for the pyramid to catch up.
@(private)
shadow_cache_observe :: proc(
	st: ^Vulkan_Shadow_State,
	key: Shadow_Cache_Key,
	enabled: bool,
) -> bool {
	if key == st.last_key {
		st.stable_frames += 1
	} else {
		st.last_key      = key
		st.stable_frames = 0
	}
	return enabled && key.valid && st.cache_valid && key == st.cache_key
}

// Publishes the frame just rendered as reusable once its key held through the
// Hi-Z catch-up window.
@(private)
shadow_cache_store :: proc(st: ^Vulkan_Shadow_State, key: Shadow_Cache_Key) {
	if !key.valid do return
	if st.stable_frames < MAX_FRAMES_IN_FLIGHT + 1 do return
	// One line per renderer lifetime. The frame path runs on a scheduler thread
	// with no logger, so this prints rather than logging.
	if !st.cache_valid {
		fmt.printfln("[BF_GPU] shadow cascade map cached; an unchanged view now reuses it")
	}
	st.cache_key   = key
	st.cache_valid = true
}


@(private)
shadow_write_cascade_data :: proc(slot: int) -> bool {
	st := &VULKAN_SHADOW_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	mapped := st.cascade_mapped[slot]
	if mapped == nil do return false

	data := cast(^Gpu_Shadow_Cascade_Data)mapped
	data^ = {}
	for i in 0 ..< SHADOW_CASCADE_MAX {
		data.view_proj[i] = st.light_view_projs[i]
	}
	data.split_distance = mth.Vec4{st.splits[0], st.splits[1], st.splits[2], st.splits[3]}
	data.texel_world    = mth.Vec4{st.texel_worlds[0], st.texel_worlds[1], st.texel_worlds[2], st.texel_worlds[3]}
	data.extent         = mth.Vec4{st.extents[0], st.extents[1], st.extents[2], st.extents[3]}
	data.depth_near     = mth.Vec4{st.depth_near[0], st.depth_near[1], st.depth_near[2], st.depth_near[3]}
	data.depth_far      = mth.Vec4{st.depth_far[0], st.depth_far[1], st.depth_far[2], st.depth_far[3]}

	angular_radians := f32(BF_GPU_STATE.module.settings.shadow_light_angular_deg * 3.141592653589793 / 180.0)
	sun_tan := f32(math.tan(f64(angular_radians * 0.5))) * BF_GPU_STATE.module.settings.shadow_softness
	data.params = mth.Vec4{
		f32(st.cascade_count),
		sun_tan,
		BF_GPU_STATE.module.settings.shadow_blend_band,
		SHADOW_PCSS_MAX_RADIUS_UV,
	}
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		st.cascade_buffers[slot].allocation,
		0,
		vk.DeviceSize(vk.WHOLE_SIZE),
	)
	return true
}


// Must run inside the frame command buffer, after culling wrote indirect counts
// and before the traditional shading pass reads the map.
vulkan_shadow_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	st := &VULKAN_SHADOW_STATE
	st.valid_this_frame = false
	if !st.initialized || st.pipeline == nil do return false
	if cmd_buffer == {} || frame_ctx == nil do return false
	if !vulkan_shadow_fit_cascades() do return false
	if st.cascade_count == 0 do return false

	key := shadow_cache_key()
	// Skinned casters animate through the palette, not the transform/change sets,
	// so pose can change while the cache key stays identical; re-render while any
	// skinned instance is present.
	animated_casters := BF_GPU_STATE.module.gpu.skin_palette_joints > 0
	cache_enabled := BF_GPU_STATE.module.settings.static_shadow_cache && !animated_casters
	if shadow_cache_observe(st, key, cache_enabled) {
		st.valid_this_frame = true
		return true
	}

	pipeline, layout := vulkan_pipeline_vk(st.pipeline)
	if pipeline == {} || layout == {} do return false

	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return false
	if !shadow_write_cascade_data(fid) do return false

	// Per-cascade culling falls back to the shared list when the scene exceeds
	// the fixed command / instance buffers.
	group_count := BF_GPU_STATE.module.gpu.frame_draw_group_count
	cull_ok := shadow_record_cascade_cull(cmd_buffer, frame_ctx, fid, group_count)
	if cull_ok {
		shadow_cascade_cull_barrier(cmd_buffer)
	}

	// Render target -> depth attachment for every layer at once. oldLayout is
	// UNDEFINED because contents are fully rewritten; source stage pairs with
	// previous frame's fragment reads on this queue.
	vulkan_image_barrier(
		cmd_buffer,
		st.image,
		{.FRAGMENT_SHADER},
		{.SHADER_READ},
		{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
		{.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ},
		.UNDEFINED,
		.DEPTH_ATTACHMENT_OPTIMAL,
		{.DEPTH},
		layer_count = SHADOW_CASCADE_MAX,
	)

	vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)

	viewport := vk.Viewport {
		x        = 0.0,
		y        = 0.0,
		width    = f32(SHADOW_MAP_SIZE),
		height   = f32(SHADOW_MAP_SIZE),
		minDepth = 0.0,
		maxDepth = 1.0,
	}
	scissor := vk.Rect2D {
		offset = vk.Offset2D{x = 0, y = 0},
		extent = vk.Extent2D{width = SHADOW_MAP_SIZE, height = SHADOW_MAP_SIZE},
	}
	vk.CmdSetViewport(cmd_buffer, 0, 1, &viewport)
	vk.CmdSetScissor(cmd_buffer, 0, 1, &scissor)
	if ib := traditional_index_buffer(); ib != {} {
		vk.CmdBindIndexBuffer(cmd_buffer, ib, 0, .UINT32)
	}

	cascade_buffer_addr := st.cascade_buffers[fid].device_address
	recorded := false
	for cascade in 0 ..< st.cascade_count {
		depth_attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = st.render_views[cascade],
			imageLayout = .DEPTH_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
		}
		rendering_info := vk.RenderingInfo {
			sType = .RENDERING_INFO,
			renderArea = vk.Rect2D {
				offset = vk.Offset2D{x = 0, y = 0},
				extent = vk.Extent2D{width = SHADOW_MAP_SIZE, height = SHADOW_MAP_SIZE},
			},
			layerCount           = 1,
			colorAttachmentCount = 0,
			pColorAttachments    = nil,
			pDepthAttachment     = &depth_attachment,
		}
		vk.CmdBeginRendering(cmd_buffer, &rendering_info)

		// Two texels of slope-scaled bias keeps the shell from self-shadowing.
		texel := st.texel_worlds[cascade]
		vk.CmdSetDepthBias(cmd_buffer, 2.0 * texel, 0.0, 2.0 * texel)

		pc := PC_Traditional_Meshlet_Pass {
			frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
			render_mode                      = TR_MODE_SHADOW,
			shadow_enabled                   = 0,
			shadow_cascade_buffer_addr       = u64(cascade_buffer_addr),
			shadow_cascade_index             = cascade,
			override_entity                  = INVALID_INDEX,
		}
		if indirect_count_compaction_active(frame_ctx) {
			pc.compact_descriptor_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command_Descriptor].device_addr
		}
		if cull_ok {
			// Resolve descriptor from the draw group table; vertex shader reads the
			// cascade's compacted instance list.
			pc.shadow_instance_buffer_addr   = u64(st.cull_instances[fid].device_address)
			pc.shadow_draw_group_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Global_Draw_Group].device_addr
			pc.shadow_instance_stride        = u32(SHADOW_CULL_MAX_INSTANCES)
		}
		vk.CmdPushConstants(
			cmd_buffer,
			layout,
			{.VERTEX, .FRAGMENT},
			0,
			TR_PC_BYTE_SIZE,
			transmute([^]u8)&pc,
		)

		if cull_ok {
			// One draw over the cascade's compacted command region; empty groups stay
			// zero-instance and cost nothing.
			vk.CmdDrawIndexedIndirect(
				cmd_buffer,
				st.cull_commands[fid].buffer,
				vk.DeviceSize(u64(cascade) * u64(SHADOW_CULL_MAX_GROUPS) * u64(size_of(GPU_Indirect_Command))),
				group_count,
				u32(size_of(GPU_Indirect_Command)),
			)
			recorded = true
		} else if indirect_count_record_traditional(cmd_buffer, frame_ctx, TR_DRAW_CLASS_ALL, layout, &pc) {
			recorded = true
		}

		// Terrain casts into the cascades with the same light view-projection.
		if terrain_mesh_record_shadow(cmd_buffer, st.light_view_projs[cascade]) {
			recorded = true
		}
		// Restore the model draw state for the next cascade's caster pass.
		vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, pipeline)
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
		if ib := traditional_index_buffer(); ib != {} {
			vk.CmdBindIndexBuffer(cmd_buffer, ib, 0, .UINT32)
		}

		vk.CmdEndRendering(cmd_buffer)
	}

	// Depth attachment -> sampled array texture.
	vulkan_image_barrier(
		cmd_buffer,
		st.image,
		{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
		{.DEPTH_STENCIL_ATTACHMENT_WRITE},
		{.FRAGMENT_SHADER},
		{.SHADER_READ},
		.DEPTH_ATTACHMENT_OPTIMAL,
		.SHADER_READ_ONLY_OPTIMAL,
		{.DEPTH},
		layer_count = SHADOW_CASCADE_MAX,
	)

	st.valid_this_frame = true
	if recorded do shadow_cache_store(st, key)
	return recorded
}
