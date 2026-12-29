// BF_GPU/Vk_Imposter.odin
//
// Billboard / imposter proxy pass. A model whose per-asset LOD profile is pinned
// to the billboard or imposter mode (Asset_LOD_Override) has its mesh draws
// skipped by the culling shaders; this pass draws one camera-facing quad per
// instance instead, textured with the per-asset proxy texture or the material
// base colour until a texture is assigned.
//
// The camera is resolved through the frame context (see Billboard.vert), so the
// pipeline only needs the standard descriptor layout triple and a small push
// constant carrying the frame context and instance-buffer addresses.

package BF_GPU

import "core:log"
import "core:math"
import mth "../../Core/BF_Math"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"

BILLBOARD_INSTANCE_CAP :: 8192

// Gpu_Billboard_Instance mirrors BillboardInstance in Billboard.vert (std430:
// two vec4 then a uint + 3 padding uints, 48 bytes).
Gpu_Billboard_Instance :: struct {
	center_size: [4]f32, // xyz world centre, w diameter (metres)
	colour:      [4]f32, // fallback colour when texture == 0
	texture:     u32,    // packed bindless index
	_pad:        [3]u32,
}

#assert(size_of(Gpu_Billboard_Instance) == 48)

PC_Imposter_Draw :: struct {
	frame_global_context_buffer_addr: u64,
	instance_buffer_addr:             u64,
	count:                            u32,
	_pad:                             u32,
}

#assert(size_of(PC_Imposter_Draw) == 24)

@(private)
Vulkan_Imposter_State :: struct {
	initialized: bool,
	samples:     u32,
	pipeline:    rawptr,
	shader_vert: rawptr,
	shader_frag: rawptr,
	buffers:     [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	mapped:      [MAX_FRAMES_IN_FLIGHT]rawptr,
}

@(private)
VULKAN_IMPOSTER: Vulkan_Imposter_State

vulkan_imposter_initialized :: #force_inline proc() -> bool {
	return VULKAN_IMPOSTER.initialized
}

vulkan_imposter_init :: proc() -> bool {
	st := &VULKAN_IMPOSTER
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if BF_GPU_STATE.vulkan.post_chain.hdr.format == .UNDEFINED do return false

	st.shader_vert = vulkan_backend_compile_shader_impl(
		"Passes/Imposter/Billboard.vert", "vertex",
	)
	st.shader_frag = vulkan_backend_compile_shader_impl(
		"Passes/Imposter/Billboard.frag", "fragment",
	)
	if st.shader_vert == nil || st.shader_frag == nil {
		log.error("[BF_GPU/Vulkan] imposter: shader compile failed")
		vulkan_imposter_shutdown()
		return false
	}

	formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}
	st.samples = vulkan_traditional_msaa_samples()
	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Imposter.Billboard",
		vertex_shader          = st.shader_vert,
		fragment_shader        = st.shader_frag,
		push_constant_size     = u32(size_of(PC_Imposter_Draw)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		color_formats          = formats[:],
		depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
		depth_test             = true,
		depth_write            = true,
		depth_compare          = .LESS_OR_EQUAL,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = st.samples,
		blend_enable           = false,
	}
	st.pipeline = vulkan_create_graphics_pipeline(&desc)
	if st.pipeline == nil {
		log.error("[BF_GPU/Vulkan] imposter: pipeline build failed")
		vulkan_imposter_shutdown()
		return false
	}

	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, created := vulkan_create_buffer(
			vk.DeviceSize(BILLBOARD_INSTANCE_CAP * size_of(Gpu_Billboard_Instance)),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.CPU_TO_GPU,
		)
		if !created {
			vulkan_imposter_shutdown()
			return false
		}
		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS {
			vulkan_destroy_buffer_now(&buf)
			vulkan_imposter_shutdown()
			return false
		}
		st.buffers[slot] = buf
		st.mapped[slot] = mapped
	}

	st.initialized = true
	log.info("[BF_GPU/Vulkan] imposter: billboard proxy pass ready")
	return true
}

vulkan_imposter_shutdown :: proc() {
	st := &VULKAN_IMPOSTER
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if st.buffers[slot].buffer != {} do vulkan_destroy_buffer_now(&st.buffers[slot])
		st.mapped[slot] = nil
	}
	if st.pipeline != nil do vulkan_backend_destroy_pipeline_impl(st.pipeline)
	if st.shader_vert != nil do vulkan_backend_destroy_shader_impl(st.shader_vert)
	if st.shader_frag != nil do vulkan_backend_destroy_shader_impl(st.shader_frag)
	st^ = {}
}

// instance_proxy_mode resolves the proxy render mode for one instance using the
// model's baked global collider and the main camera eye. The proxy fill and the
// CPU visibility bridge both call it, so a suppressed mesh always has a proxy.
instance_proxy_mode :: proc(
	gpu: ^GPU_Scene,
	model_id: u32,
	alloc: Gpu_Model_Allocation,
	transform: mth.Mat4,
) -> u32 {
	if alloc.proxy_mode != 0 do return alloc.proxy_mode
	if int(gpu.frame_main_camera) >= len(gpu.cameras.data) do return 0
	if int(model_id) >= len(gpu.model_addresses.data) do return 0
	addr := gpu.model_addresses.data[model_id]
	if addr.is_ready == 0 do return 0
	eye := gpu.cameras.data[gpu.frame_main_camera].eye
	c := mat4_transform_point(transform, addr.global_collider.center)
	dx := c.x - eye.x
	dy := c.y - eye.y
	dz := c.z - eye.z
	return asset_lod_proxy_mode(alloc, math.sqrt(dx * dx + dy * dy + dz * dz))
}

// vulkan_imposter_fill writes one instance per model instance whose proxy mode
// is active. The distance uses the model's baked global collider transformed to
// world space and the main camera eye, matching the geometry culling's proxy
// decision exactly so a suppressed mesh always has a proxy drawn in its place.
@(private)
vulkan_imposter_fill :: proc(gpu: ^GPU_Scene, out: [^]Gpu_Billboard_Instance) -> int {
	if int(gpu.frame_main_camera) >= len(gpu.cameras.data) do return 0
	eye := gpu.cameras.data[gpu.frame_main_camera].eye

	count := 0
	for slot in 0 ..< len(gpu.models.data) {
		if count >= BILLBOARD_INSTANCE_CAP do break
		if slot >= len(gpu.transforms.data) do continue

		component := gpu.models.data[slot]
		if component.model_index == 0 || component.model_index == INVALID_INDEX do continue

		alloc_index := int(component.model_index) - 1
		if alloc_index < 0 || alloc_index >= len(gpu.model_allocations.data) do continue
		alloc := gpu.model_allocations.data[alloc_index]

		model_id := u32(component.model_index)
		if int(model_id) >= len(gpu.model_addresses.data) do continue
		addr := gpu.model_addresses.data[model_id]
		if addr.is_ready == 0 do continue

		transform := gpu.transforms.data[slot].transform
		local := addr.global_collider
		center := mat4_transform_point(transform, local.center)

		sx := math.sqrt(transform[0] * transform[0] + transform[1] * transform[1] + transform[2] * transform[2])
		sy := math.sqrt(transform[4] * transform[4] + transform[5] * transform[5] + transform[6] * transform[6])
		sz := math.sqrt(transform[8] * transform[8] + transform[9] * transform[9] + transform[10] * transform[10])
		scale := max(sx, max(sy, sz))
		radius := local.radius * scale
		if radius <= 0 do continue

		dist := math.sqrt(
			(center.x - eye.x) * (center.x - eye.x) +
			(center.y - eye.y) * (center.y - eye.y) +
			(center.z - eye.z) * (center.z - eye.z),
		)
		// The full-cull distance removes the model entirely, proxy included. The
		// model-level culling shader applies the same test before the proxy check.
		if alloc.cull_distance > 0 && dist > alloc.cull_distance do continue
		mode := asset_lod_proxy_mode(alloc, dist)
		if mode == 0 do continue

		texture := alloc.billboard_texture
		if mode == 2 do texture = alloc.imposter_texture

		colour := [4]f32{0.8, 0.8, 0.8, 1}
		lookup := int(component.material_offset)
		if lookup >= 0 && lookup < len(gpu.material_lookup.data) {
			dense := gpu.material_lookup.data[lookup]
			if int(dense) < len(gpu.materials.data) {
				material := gpu.materials.data[dense]
				c := material.color
				colour = {c.x, c.y, c.z, c.w}
				// Until a dedicated proxy texture is assigned, preview the model's
				// albedo on the quad instead of a flat card.
				if texture == 0 do texture = material.albedo_texture
			}
		}

		out[count] = Gpu_Billboard_Instance {
			center_size = {center.x, center.y, center.z, max(radius * 2, 0.05)},
			colour      = colour,
			texture     = texture,
		}
		count += 1
	}
	return count
}

// vulkan_imposter_record draws the proxy quads inside the traditional HDR scope.
// It is a no-op when nothing is pinned or the pass is unavailable.
vulkan_imposter_record :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) {
	if cmd == {} || frame_ctx == nil do return
	// Built at renderer init; never compile the pipeline from a frame pass.
	if !vulkan_imposter_initialized() do return
	st := &VULKAN_IMPOSTER
	// The pipeline bakes the multisample count; skip a frame if an AA change has
	// not rebuilt us yet (the AA switch tears the pass down for a lazy re-init).
	if vulkan_traditional_msaa_samples() != st.samples do return

	gpu := &BF_GPU_STATE.module.gpu
	if !gpu_scene_is_valid(gpu) do return

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	if st.mapped[slot] == nil || st.buffers[slot].buffer == {} do return

	instances := cast([^]Gpu_Billboard_Instance)st.mapped[slot]
	count := vulkan_imposter_fill(gpu, instances)
	if count <= 0 do return

	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		st.buffers[slot].allocation,
		0,
		vk.DeviceSize(count * size_of(Gpu_Billboard_Instance)),
	)

	pipeline, layout := vulkan_pipeline_vk(st.pipeline)
	if pipeline == {} || layout == {} do return
	vulkan_cmd_bind_graphics(cmd, pipeline)
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, slot)

	pc := PC_Imposter_Draw {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		instance_buffer_addr             = u64(st.buffers[slot].device_address),
		count                            = u32(count),
	}
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Imposter_Draw)),
		transmute([^]u8)&pc,
	)
	vk.CmdDraw(cmd, 6, u32(count), 0, 0)
}
