// BF_GPU/Atmosphere.odin
//
// Hillaire LUT-driven atmosphere: transmittance, isotropic multiple scattering,
// camera-altitude sky-view and the per-frame camera aerial-perspective volume.
// LUTs are compute-written storage images kept in GENERAL layout; the post
// static descriptor set samples them in Sky.frag and Composite.frag. Nothing
// here accumulates temporal history: LUTs rebuild when their inputs change.

package BF_GPU

import "core:log"
import "core:math"
import "core:strings"
import vk "vendor:vulkan"

ATMO_TRANSMITTANCE_HIGH_W :: u32(256)
ATMO_TRANSMITTANCE_HIGH_H :: u32(64)
ATMO_TRANSMITTANCE_LOW_W  :: u32(128)
ATMO_TRANSMITTANCE_LOW_H  :: u32(32)

ATMO_MULTISCATTER_HIGH :: u32(32)
ATMO_MULTISCATTER_LOW  :: u32(16)

ATMO_SKYVIEW_HIGH_W :: u32(192)
ATMO_SKYVIEW_HIGH_H :: u32(108)
ATMO_SKYVIEW_LOW_W  :: u32(96)
ATMO_SKYVIEW_LOW_H  :: u32(54)

ATMO_AERIAL_HIGH_W     :: u32(32)
ATMO_AERIAL_HIGH_H     :: u32(32)
ATMO_AERIAL_HIGH_DEPTH :: u32(32)
ATMO_AERIAL_LOW_W      :: u32(16)
ATMO_AERIAL_LOW_H      :: u32(16)
ATMO_AERIAL_LOW_DEPTH  :: u32(16)

ATMO_FLAG_LOW_TIER :: u32(1 << 0)
ATMO_FLAG_CLOUD_SHADOW_NEAR :: u32(1 << 1)

// Mirrors Shaders/Includes/PushConstants/AtmospherePC.glsl.
PC_Atmosphere :: struct {
	frame_global_context_buffer_addr: u64,
	width:                            u32,
	height:                           u32,
	depth:                            u32,
	flags:                            u32,
	camera_altitude:                  f32,
	pad0:                             f32,
	pad1:                             f32,
	pad2:                             f32,
}

#assert(size_of(PC_Atmosphere) == 40)

Atmo_Target :: struct {
	image:  Vulkan_Image,
	view:   vk.ImageView,
	width:  u32,
	height: u32,
	depth:  u32,
}

Atmosphere_State :: struct {
	available: bool,
	low_tier:  bool,

	transmittance: Atmo_Target,
	multiscatter:  Atmo_Target,
	skyview:       Atmo_Target,
	aerial:        Atmo_Target,
	dummy_2d:      Atmo_Target,
	dummy_3d:      Atmo_Target,

	sampler:    vk.Sampler,
	set_layout: vk.DescriptorSetLayout,
	pool:       vk.DescriptorPool,
	set:        vk.DescriptorSet,
	set_valid:  bool,

	pipeline_trans:   rawptr,
	pipeline_multi:   rawptr,
	pipeline_skyview: rawptr,
	pipeline_aerial:  rawptr,
	pipeline_irradiance: rawptr,
	pipeline_cloud_shadow: rawptr,
	shader_trans:     rawptr,
	shader_multi:     rawptr,
	shader_skyview:   rawptr,
	shader_aerial:    rawptr,
	shader_irradiance: rawptr,
	shader_cloud_shadow: rawptr,

	// Per-frame sky irradiance SH probe written by SkyIrradiance.comp.
	irradiance_buffers: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,

	layouts_ready: bool,

	// Input tracking so LUTs only rebake when their inputs change.
	trans_dirty:   bool,
	multi_dirty:   bool,
	skyview_dirty: bool,
	aerial_dirty:  bool,
	sh_dirty:      [MAX_FRAMES_IN_FLIGHT]bool,

	have_coeff: bool,
	rayleigh:   f32,
	mie:        f32,
	ozone:      f32,
	haze:       f32,
	ground_albedo: f32,
	have_sun:   bool,
	sun_dir:    [3]f32,
	have_altitude: bool,
	altitude:   f32,
	last_mode:  u32,
	have_overcast: bool,
	overcast:      f32,
	have_aerosol:  bool,
	aerosol_tint:  [3]f32,

	// Aerial volume cache key: skip the compute bake while the camera pose,
	// projection and atmosphere inputs are unchanged. Near/far are part of the
	// key because orthographic near-plane ray origins depend on them.
	have_aerial_cam: bool,
	aerial_eye:      [3]f32,
	aerial_forward:  [3]f32,
	aerial_proj0:    f32,
	aerial_proj1:    f32,
	aerial_near:     f32,
	aerial_far:      f32,
}

@(private)
atmo_state :: #force_inline proc() -> ^Atmosphere_State {
	return &BF_GPU_STATE.vulkan.post_chain.atmosphere
}

vulkan_atmosphere_available :: proc() -> bool {
	return atmo_state().available
}

// Device address of the per-frame sky irradiance SH probe, or 0 when the probe
// is unavailable (the shaders then fall back to the analytic sky ambient).
vulkan_atmosphere_sky_irradiance_addr :: proc(slot: int) -> u64 {
	st := atmo_state()
	if !st.available || st.pipeline_irradiance == nil || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(st.irradiance_buffers[slot].device_address)
}

@(private)
atmo_create_target :: proc(
	width, height, depth: u32,
	kind: Image_View_Kind,
) -> (Atmo_Target, bool) {
	if width == 0 || height == 0 || depth == 0 do return {}, false
	desc := image_description_default(
		.R16G16B16A16_Sfloat,
		Image_Extent_2D{width = width, height = height},
		{.Sampled, .Storage},
	)
	desc.depth = depth
	desc.name = "Atmosphere.Target"
	img, ok := vulkan_create_image(desc)
	if !ok do return {}, false

	view_desc := image_view_description_default(Gpu_Image_Handle(1), kind, .R16G16B16A16_Sfloat)
	view_desc.mip_count = 1
	view_desc.layer_count = 1
	view, view_ok := vulkan_create_image_view_for_image(&img, view_desc)
	if !view_ok || view == {} {
		vulkan_destroy_image_now(&img)
		return {}, false
	}
	return Atmo_Target{image = img, view = view, width = width, height = height, depth = depth}, true
}

@(private)
atmo_destroy_target :: proc(target: ^Atmo_Target) {
	if target == nil do return
	if target.view != {} && BF_GPU_STATE.vulkan.device != nil {
		vulkan_destroy_image_view_now(target.view)
	}
	if target.image.image != {} {
		vulkan_destroy_image_now(&target.image)
	}
	target^ = {}
}

@(private)
atmo_destroy_pipeline :: proc(shader: ^rawptr, pipeline: ^rawptr) {
	if pipeline^ != nil {
		vulkan_backend_destroy_pipeline_impl(pipeline^)
		pipeline^ = nil
	}
	if shader^ != nil {
		vulkan_backend_destroy_shader_impl(shader^)
		shader^ = nil
	}
}

vulkan_atmosphere_shutdown :: proc() {
	st := atmo_state()
	vulkan_cloud_shadow_shutdown()
	if BF_GPU_STATE.vulkan.device != nil {
		atmo_destroy_pipeline(&st.shader_trans, &st.pipeline_trans)
		atmo_destroy_pipeline(&st.shader_multi, &st.pipeline_multi)
		atmo_destroy_pipeline(&st.shader_skyview, &st.pipeline_skyview)
		atmo_destroy_pipeline(&st.shader_aerial, &st.pipeline_aerial)
		atmo_destroy_pipeline(&st.shader_irradiance, &st.pipeline_irradiance)
		atmo_destroy_pipeline(&st.shader_cloud_shadow, &st.pipeline_cloud_shadow)

		for &buf in st.irradiance_buffers {
			if buf.buffer != {} do vulkan_destroy_buffer_now(&buf)
		}

		if st.pool != {} {
			vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.pool, nil)
		}
		if st.set_layout != {} {
			vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.set_layout, nil)
		}
		if st.sampler != {} {
			vk.DestroySampler(BF_GPU_STATE.vulkan.device, st.sampler, nil)
		}
	}
	atmo_destroy_target(&st.transmittance)
	atmo_destroy_target(&st.multiscatter)
	atmo_destroy_target(&st.skyview)
	atmo_destroy_target(&st.aerial)
	atmo_destroy_target(&st.dummy_2d)
	atmo_destroy_target(&st.dummy_3d)
	st^ = {}
}

@(private)
atmo_create_set_layout_and_set :: proc() -> bool {
	st := atmo_state()
	if BF_GPU_STATE.vulkan.device == nil do return false

	bindings := [7]vk.DescriptorSetLayoutBinding {
		{binding = 0, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 1, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 2, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 3, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 4, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 5, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		// Sky-view LUT sampler for the irradiance SH probe bake.
		{binding = 6, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = u32(len(bindings)),
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &st.set_layout) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] atmosphere: set layout failed")
		return false
	}

	pool_sizes := [2]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = 3},
		{type = .STORAGE_IMAGE,          descriptorCount = 4},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = 1,
		poolSizeCount = u32(len(pool_sizes)),
		pPoolSizes    = &pool_sizes[0],
	}
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &st.pool) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] atmosphere: pool failed")
		return false
	}
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = st.pool,
		descriptorSetCount = 1,
		pSetLayouts        = &st.set_layout,
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.set) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] atmosphere: set allocation failed")
		return false
	}

	trans_view := st.transmittance.view
	multi_view := st.multiscatter.view
	sky_view := st.skyview.view
	aerial_view := st.aerial.view
	if !st.available {
		trans_view = st.dummy_2d.view
		multi_view = st.dummy_2d.view
		sky_view = st.dummy_2d.view
		aerial_view = st.dummy_3d.view
	}

	infos := [7]vk.DescriptorImageInfo {
		{sampler = st.sampler, imageView = trans_view,  imageLayout = .GENERAL},
		{sampler = st.sampler, imageView = multi_view,  imageLayout = .GENERAL},
		{sampler = {},         imageView = trans_view,  imageLayout = .GENERAL},
		{sampler = {},         imageView = multi_view,  imageLayout = .GENERAL},
		{sampler = {},         imageView = sky_view,    imageLayout = .GENERAL},
		{sampler = {},         imageView = aerial_view, imageLayout = .GENERAL},
		{sampler = st.sampler, imageView = sky_view,    imageLayout = .GENERAL},
	}
	writes: [7]vk.WriteDescriptorSet
	for i in 0 ..< 7 {
		dtype := vk.DescriptorType.COMBINED_IMAGE_SAMPLER if (i < 2 || i == 6) else .STORAGE_IMAGE
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = st.set,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = dtype,
			pImageInfo      = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(len(writes)), &writes[0], 0, nil)
	st.set_valid = true
	return true
}

@(private)
ATMO_INIT_LOG: bool

@(private)
atmo_build_compute :: proc(
	path: cstring,
	push_size: u32,
	layout: vk.DescriptorSetLayout,
	shader_out: ^rawptr,
	pipeline_out: ^rawptr,
) -> bool {
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] atmosphere: compile failed %s", path)
		return false
	}
	layouts := [1]vk.DescriptorSetLayout{layout}
	desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Atmosphere",
		compute_shader         = shader,
		push_constant_size     = push_size,
		descriptor_set_layouts = layouts[:],
		uses_classic_sets      = true,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		vulkan_backend_destroy_shader_impl(shader)
		log.errorf("[BF_GPU/Vulkan] atmosphere: pipeline failed %s", path)
		return false
	}
	shader_out^ = shader
	pipeline_out^ = pipeline
	return true
}

vulkan_atmosphere_init :: proc() -> bool {
	st := atmo_state()
	if st.available do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if st.pool != {} || st.transmittance.view != {} {
		// Retry after a partial failure.
		vulkan_atmosphere_shutdown()
	}

	low := gpu_low_tier()
	st.low_tier = low

	sampler_desc := sampler_description_default()
	sampler_desc.address_u = .Clamp_To_Edge
	sampler_desc.address_v = .Clamp_To_Edge
	sampler_desc.address_w = .Clamp_To_Edge
	sampler_desc.max_lod = 0.0
	sampler_desc.min_lod = 0.0
	sampler, sampler_ok := vulkan_create_sampler(sampler_desc)
	if !sampler_ok {
		log.error("[BF_GPU/Vulkan] atmosphere: sampler creation failed")
		return false
	}
	st.sampler = sampler

	// Dummy fallbacks are bound when the real LUTs fail to build.
	dummy2d, d2_ok := atmo_create_target(1, 1, 1, .View_2D)
	// A 3D view needs a 3D image (depth > 1), so the dummy is 1x1x2.
	dummy3d, d3_ok := atmo_create_target(1, 1, 2, .View_3D)
	if !d2_ok || !d3_ok {
		atmo_destroy_target(&dummy2d)
		atmo_destroy_target(&dummy3d)
		log.error("[BF_GPU/Vulkan] atmosphere: fallback targets failed")
		return false
	}
	st.dummy_2d = dummy2d
	st.dummy_3d = dummy3d

	trans_w := low ? ATMO_TRANSMITTANCE_LOW_W : ATMO_TRANSMITTANCE_HIGH_W
	trans_h := low ? ATMO_TRANSMITTANCE_LOW_H : ATMO_TRANSMITTANCE_HIGH_H
	multi_s := low ? ATMO_MULTISCATTER_LOW : ATMO_MULTISCATTER_HIGH
	sky_w := low ? ATMO_SKYVIEW_LOW_W : ATMO_SKYVIEW_HIGH_W
	sky_h := low ? ATMO_SKYVIEW_LOW_H : ATMO_SKYVIEW_HIGH_H
	air_w := low ? ATMO_AERIAL_LOW_W : ATMO_AERIAL_HIGH_W
	air_h := low ? ATMO_AERIAL_LOW_H : ATMO_AERIAL_HIGH_H
	air_d := low ? ATMO_AERIAL_LOW_DEPTH : ATMO_AERIAL_HIGH_DEPTH

	trans, trans_ok := atmo_create_target(trans_w, trans_h, 1, .View_2D)
	multi, multi_ok := atmo_create_target(multi_s, multi_s, 1, .View_2D)
	sky, sky_ok := atmo_create_target(sky_w, sky_h, 1, .View_2D)
	aerial, aerial_ok := atmo_create_target(air_w, air_h, air_d, .View_3D)
	if !trans_ok || !multi_ok || !sky_ok || !aerial_ok {
		atmo_destroy_target(&trans)
		atmo_destroy_target(&multi)
		atmo_destroy_target(&sky)
		atmo_destroy_target(&aerial)
		log.warn("[BF_GPU/Vulkan] atmosphere: LUT target creation failed; atmosphere disabled")
		return false
	}
	st.transmittance = trans
	st.multiscatter = multi
	st.skyview = sky
	st.aerial = aerial
	st.available = true

	if !atmo_create_set_layout_and_set() {
		st.available = false
		return false
	}

	shader_trans := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Atmosphere/Transmittance.comp"), cstring_source("compute"))
	shader_multi := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Atmosphere/Multiscatter.comp"), cstring_source("compute"))
	shader_sky := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Atmosphere/SkyView.comp"), cstring_source("compute"))
	shader_aerial := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Atmosphere/AerialPerspective.comp"), cstring_source("compute"))
	shader_irradiance := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Atmosphere/SkyIrradiance.comp"), cstring_source("compute"))

	build := proc(shader: rawptr, layout: vk.DescriptorSetLayout, out_pipeline: ^rawptr) -> bool {
		if shader == nil do return false
		layout_arr := [1]vk.DescriptorSetLayout{layout}
		desc := Compute_Pipeline_Description {
			name                   = "BF_GPU.Atmosphere",
			compute_shader         = shader,
			push_constant_size     = u32(size_of(PC_Atmosphere)),
			descriptor_set_layouts = layout_arr[:],
			uses_classic_sets      = true,
		}
		p := vulkan_create_compute_pipeline(&desc)
		if p == nil {
			vulkan_backend_destroy_shader_impl(shader)
			return false
		}
		out_pipeline^ = p
		return true
	}

	ok := shader_trans != nil && shader_multi != nil && shader_sky != nil && shader_aerial != nil
	if ok {
		ok = build(shader_trans, st.set_layout, &st.pipeline_trans) &&
		     build(shader_multi, st.set_layout, &st.pipeline_multi) &&
		     build(shader_sky, st.set_layout, &st.pipeline_skyview) &&
		     build(shader_aerial, st.set_layout, &st.pipeline_aerial)
	}
	if ok && shader_irradiance != nil {
		if !build(shader_irradiance, st.set_layout, &st.pipeline_irradiance) {
			log.warn("[BF_GPU/Vulkan] atmosphere: sky irradiance probe pipeline unavailable")
			shader_irradiance = nil
		}
	}
	if !ok {
		log.warn("[BF_GPU/Vulkan] atmosphere: LUT pipeline build failed; atmosphere disabled")
		if st.pipeline_trans == nil && shader_trans != nil do vulkan_backend_destroy_shader_impl(shader_trans)
		if st.pipeline_multi == nil && shader_multi != nil do vulkan_backend_destroy_shader_impl(shader_multi)
		if st.pipeline_skyview == nil && shader_sky != nil do vulkan_backend_destroy_shader_impl(shader_sky)
		if st.pipeline_aerial == nil && shader_aerial != nil do vulkan_backend_destroy_shader_impl(shader_aerial)
		if st.pipeline_irradiance == nil && shader_irradiance != nil do vulkan_backend_destroy_shader_impl(shader_irradiance)
		st.available = false
		return false
	}
	st.shader_trans = shader_trans
	st.shader_multi = shader_multi
	st.shader_skyview = shader_sky
	st.shader_aerial = shader_aerial
	st.shader_irradiance = shader_irradiance

	// Optional cloud-shadow bake. It owns no descriptor set: inputs come from
	// the frame context and the output grid is written through a buffer
	// reference, so the pipeline only needs push constants.
	if shader_cloud := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Atmosphere/CloudShadow.comp"), cstring_source("compute"),
	); shader_cloud != nil {
		cdesc := Compute_Pipeline_Description {
			name               = "BF_GPU.CloudShadow",
			compute_shader     = shader_cloud,
			push_constant_size = u32(size_of(PC_Atmosphere)),
			uses_classic_sets  = true,
		}
		if cp := vulkan_create_compute_pipeline(&cdesc); cp != nil {
			st.shader_cloud_shadow = shader_cloud
			st.pipeline_cloud_shadow = cp
		} else {
			vulkan_backend_destroy_shader_impl(shader_cloud)
			log.warn("[BF_GPU/Vulkan] atmosphere: cloud shadow pipeline unavailable")
		}
	}

	// The SH probe buffers stay GPU-only; the compute pass writes them through a
	// buffer reference and the shading passes read the same address.
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if buf, created := vulkan_create_buffer(
			vk.DeviceSize(9 * 16), {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY,
		); created {
			st.irradiance_buffers[slot] = buf
			vulkan_diag_set_object_name(u64(buf.buffer), .BUFFER, "Atmosphere.Irradiance")
		}
	}

	st.trans_dirty = true
	st.multi_dirty = true
	st.skyview_dirty = true
	st.aerial_dirty = true
	st.sh_dirty = {true, true}
	st.layouts_ready = false
	st.have_coeff = false
	st.have_sun = false
	st.have_altitude = false
	st.have_aerial_cam = false
	st.last_mode = 0xFFFFFFFF
	st.have_overcast = false
	st.overcast = 0.0
	st.have_aerosol = false
	st.aerosol_tint = {1, 1, 1}

	log.infof(
		"[BF_GPU/Vulkan] atmosphere LUTs ready (lowTier=%v trans=%dx%d multi=%dx%d sky=%dx%d aerial=%dx%dx%d)",
		low, trans_w, trans_h, multi_s, multi_s, sky_w, sky_h, air_w, air_h, air_d,
	)
	return true
}

// Views bound into the post static descriptor set. Always valid (fall back to
// the dummy targets when atmosphere init failed).
vulkan_atmosphere_view_trans :: proc() -> vk.ImageView {
	st := atmo_state()
	if st.available && st.transmittance.view != {} do return st.transmittance.view
	return st.dummy_2d.view
}

vulkan_atmosphere_view_multi :: proc() -> vk.ImageView {
	st := atmo_state()
	if st.available && st.multiscatter.view != {} do return st.multiscatter.view
	return st.dummy_2d.view
}

vulkan_atmosphere_view_sky :: proc() -> vk.ImageView {
	st := atmo_state()
	if st.available && st.skyview.view != {} do return st.skyview.view
	return st.dummy_2d.view
}

vulkan_atmosphere_view_aerial :: proc() -> vk.ImageView {
	st := atmo_state()
	if st.available && st.aerial.view != {} do return st.aerial.view
	return st.dummy_3d.view
}

@(private)
atmo_dispatch :: proc(
	cmd: vk.CommandBuffer,
	pipeline: rawptr,
	pc: PC_Atmosphere,
	gx, gy, gz: u32,
) {
	if pipeline == nil do return
	vk_pipeline, layout := vulkan_pipeline_vk(pipeline)
	if vk_pipeline == {} || layout == {} do return
	st := atmo_state()
	sets := [1]vk.DescriptorSet{st.set}
	vk.CmdBindPipeline(cmd, .COMPUTE, vk_pipeline)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout, 0, 1, &sets[0])
	pc_copy := pc
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(PC_Atmosphere)), transmute([^]u8)&pc_copy)
	vk.CmdDispatch(cmd, max(gx, 1), max(gy, 1), max(gz, 1))
}

// Records any LUT bakes required by the current frame and leaves a
// compute-to-graphics barrier so fragment sampling sees the new contents.
// (Cloud-shadow bake shares the same push constants but binds no set.)
@(private)
cloud_shadow_dispatch :: proc(
	cmd: vk.CommandBuffer,
	pipeline: rawptr,
	pc: PC_Atmosphere,
	gx, gy: u32,
) {
	if pipeline == nil do return
	vk_pipeline, layout := vulkan_pipeline_vk(pipeline)
	if vk_pipeline == {} || layout == {} do return
	vk.CmdBindPipeline(cmd, .COMPUTE, vk_pipeline)
	pc_copy := pc
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(PC_Atmosphere)), transmute([^]u8)&pc_copy)
	vk.CmdDispatch(cmd, max(gx, 1), max(gy, 1), 1)
}

vulkan_atmosphere_record :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) -> bool {
	st := atmo_state()
	if cmd == {} || frame_ctx == nil do return false
	if !st.available || st.pipeline_trans == nil || !st.set_valid do return false

	fc := &frame_ctx.frame_ctx
	low := st.low_tier
	flags: u32 = low ? ATMO_FLAG_LOW_TIER : 0

	// Atmosphere coefficients.
	coeff_changed := !st.have_coeff ||
		st.rayleigh != fc.sky_rayleigh ||
		st.mie != fc.sky_mie ||
		st.ozone != fc.sky_ozone ||
		st.haze != fc.sky_haze ||
		st.ground_albedo != fc.sky_ground_albedo
	if coeff_changed {
		st.rayleigh = fc.sky_rayleigh
		st.mie = fc.sky_mie
		st.ozone = fc.sky_ozone
		st.haze = fc.sky_haze
		st.ground_albedo = fc.sky_ground_albedo
		st.have_coeff = true
		st.trans_dirty = true
		st.multi_dirty = true
		st.skyview_dirty = true
		st.aerial_dirty = true
		st.sh_dirty = {true, true}
	}

	// Spectral aerosol tint changes the haze extinction/scattering baked into
	// the transmittance and sky LUTs. Overcast only affects the dome blend and
	// the SH probe, so it does not invalidate the LUTs.
	tint := [3]f32{fc.weather_aerosol_r, fc.weather_aerosol_g, fc.weather_aerosol_b}
	if tint[0] <= 0.0 && tint[1] <= 0.0 && tint[2] <= 0.0 {
		tint = {1, 1, 1}
	}
	tint_changed := !st.have_aerosol ||
		abs(st.aerosol_tint[0] - tint[0]) > 1e-4 ||
		abs(st.aerosol_tint[1] - tint[1]) > 1e-4 ||
		abs(st.aerosol_tint[2] - tint[2]) > 1e-4
	if tint_changed {
		st.aerosol_tint = tint
		st.have_aerosol = true
		st.trans_dirty = true
		st.multi_dirty = true
		st.skyview_dirty = true
		st.aerial_dirty = true
		st.sh_dirty = {true, true}
	}
	overcast := clamp(fc.weather_overcast, 0.0, 1.0)
	if !st.have_overcast || abs(st.overcast - overcast) > 1e-4 {
		st.overcast = overcast
		st.have_overcast = true
		st.sh_dirty = {true, true}
	}

	// Sun direction (same fallback as bf_atmosphere_from_ctx).
	sun := [3]f32{fc.sun_dir_x, fc.sun_dir_y, fc.sun_dir_z}
	len_sq := sun[0]*sun[0] + sun[1]*sun[1] + sun[2]*sun[2]
	if len_sq > 1e-4 {
		inv := 1.0 / math.sqrt(len_sq)
		sun[0] *= inv; sun[1] *= inv; sun[2] *= inv
	} else {
		sun = {0.55, 0.55, -0.45}
	}
	sun_changed := !st.have_sun ||
		abs(st.sun_dir[0] - sun[0]) > 1e-5 ||
		abs(st.sun_dir[1] - sun[1]) > 1e-5 ||
		abs(st.sun_dir[2] - sun[2]) > 1e-5
	if sun_changed {
		st.sun_dir = sun
		st.have_sun = true
		st.skyview_dirty = true
		st.aerial_dirty = true
		st.sh_dirty = {true, true}
	}

	// Camera altitude drives the sky-view parameterisation.
	altitude: f32 = 50.0
	cam_idx := int(BF_GPU_STATE.module.gpu.frame_active_camera)
	if cam_idx >= 0 && cam_idx < len(BF_GPU_STATE.module.gpu.cameras.data) {
		altitude = max(BF_GPU_STATE.module.gpu.cameras.data[cam_idx].eye.y, 0.0)
	}
	// Quantise the sky-view parameterisation to 16 m: the planet radius is
	// 6,360 km, so steps below this are visually indistinguishable and avoid a
	// compute bake on every step/bob.
	altitude_q := math.floor(altitude / 16.0) * 16.0
	altitude_changed := !st.have_altitude || abs(st.altitude - altitude_q) > 0.5
	if altitude_changed {
		st.altitude = altitude_q
		st.have_altitude = true
		st.skyview_dirty = true
		st.aerial_dirty = true
		st.sh_dirty = {true, true}
	}

	mode_changed := st.last_mode != fc.sky_mode
	if mode_changed {
		st.last_mode = fc.sky_mode
		st.skyview_dirty = true
		st.aerial_dirty = true
		st.sh_dirty = {true, true}
	}

	// LUTs only feed sky/atmosphere effects; HDRI maps skip the work entirely.
	if fc.sky_mode == 0 {
		return false
	}

	// First-use layout transitions: LUTs live in GENERAL for storage writes and
	// sampled reads.
	if !st.layouts_ready {
		targets := [4]^Atmo_Target{&st.transmittance, &st.multiscatter, &st.skyview, &st.aerial}
		for t in targets {
			vulkan_image_barrier(
				cmd,
				t.image.image,
				{.TOP_OF_PIPE}, {},
				{.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE},
				.UNDEFINED, .GENERAL,
				{.COLOR}, 0, max(t.image.mip_count, 1), 0, 1,
			)
		}
		st.layouts_ready = true
	}

	dispatched := false
	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr

	if st.trans_dirty {
		pc := PC_Atmosphere {
			frame_global_context_buffer_addr = frame_addr,
			width  = st.transmittance.width,
			height = st.transmittance.height,
			depth  = 1,
			flags  = flags,
		}
		atmo_dispatch(cmd, st.pipeline_trans, pc,
			(st.transmittance.width + 7) / 8, (st.transmittance.height + 7) / 8, 1)
		post_chain_compute_barrier(cmd)
		st.trans_dirty = false
		dispatched = true
	}

	if st.multi_dirty {
		pc := PC_Atmosphere {
			frame_global_context_buffer_addr = frame_addr,
			width  = st.multiscatter.width,
			height = st.multiscatter.height,
			depth  = 1,
			flags  = flags,
		}
		atmo_dispatch(cmd, st.pipeline_multi, pc,
			(st.multiscatter.width + 7) / 8, (st.multiscatter.height + 7) / 8, 1)
		post_chain_compute_barrier(cmd)
		st.multi_dirty = false
		dispatched = true
	}

	// Sky-view LUT is needed by the procedural sky; the aerial volume feeds the
	// composite's atmospheric perspective on geometry.
	if fc.sky_mode == 2 && st.skyview_dirty {
		pc := PC_Atmosphere {
			frame_global_context_buffer_addr = frame_addr,
			width  = st.skyview.width,
			height = st.skyview.height,
			depth  = 1,
			flags  = flags,
			camera_altitude = altitude_q,
		}
		atmo_dispatch(cmd, st.pipeline_skyview, pc,
			(st.skyview.width + 7) / 8, (st.skyview.height + 7) / 8, 1)
		post_chain_compute_barrier(cmd)
		st.skyview_dirty = false
		dispatched = true
	}

	// Sky irradiance SH probe: cosine-convolved diffuse irradiance derived from
	// the sky-view LUT. Each frame slot owns its probe buffer so in-flight frames
	// never sample a slot that was never written; input changes mark all slots.
	frame_slot := int(BF_GPU_STATE.vulkan.frame_index)
	if fc.sky_mode == 2 && st.pipeline_irradiance != nil &&
	   frame_slot >= 0 && frame_slot < MAX_FRAMES_IN_FLIGHT && st.sh_dirty[frame_slot] {
		pc := PC_Atmosphere {
			frame_global_context_buffer_addr = frame_addr,
			width  = 1,
			height = 1,
			depth  = 1,
			flags  = flags,
			camera_altitude = altitude_q,
		}
		atmo_dispatch(cmd, st.pipeline_irradiance, pc, 1, 1, 1)
		post_chain_compute_barrier(cmd)
		st.sh_dirty[frame_slot] = false
		dispatched = true
	}

	// The camera volume is view-dependent; skip the bake while the pose,
	// projection and atmosphere inputs are unchanged. Small moves (walking,
	// head bob) fall below the threshold so gameplay does not rebake it every
	// frame.
	rebuild_aerial := st.aerial_dirty
	cam_valid := cam_idx >= 0 && cam_idx < len(BF_GPU_STATE.module.gpu.cameras.data)
	aerial_eye: [3]f32
	aerial_forward: [3]f32
	aerial_proj0: f32
	aerial_proj1: f32
	aerial_near: f32
	aerial_far: f32
	if cam_valid {
		camera := &BF_GPU_STATE.module.gpu.cameras.data[cam_idx]
		aerial_eye = [3]f32{camera.eye[0], camera.eye[1], camera.eye[2]}
		aerial_forward = [3]f32{-camera.view[8], -camera.view[9], -camera.view[10]}
		aerial_proj0 = camera.proj_vulkan[0]
		aerial_proj1 = camera.proj_vulkan[5]
		aerial_near = camera.params[0]
		aerial_far = camera.params[1]
		dx := aerial_eye[0] - st.aerial_eye[0]
		dy := aerial_eye[1] - st.aerial_eye[1]
		dz := aerial_eye[2] - st.aerial_eye[2]
		forward_dot := aerial_forward[0] * st.aerial_forward[0] +
			aerial_forward[1] * st.aerial_forward[1] +
			aerial_forward[2] * st.aerial_forward[2]
		if !st.have_aerial_cam || dx*dx + dy*dy + dz*dz > 0.25 || forward_dot < 0.9995 ||
		   abs(st.aerial_proj0 - aerial_proj0) > 1e-4 ||
		   abs(st.aerial_proj1 - aerial_proj1) > 1e-4 ||
		   abs(st.aerial_near - aerial_near) > 1e-4 ||
		   abs(st.aerial_far - aerial_far) > 1e-2 {
			rebuild_aerial = true
		}
	}
	if rebuild_aerial {
		pc := PC_Atmosphere {
			frame_global_context_buffer_addr = frame_addr,
			width  = st.aerial.width,
			height = st.aerial.height,
			depth  = st.aerial.depth,
			flags  = flags,
			camera_altitude = altitude_q,
		}
		atmo_dispatch(cmd, st.pipeline_aerial, pc,
			(st.aerial.width + 7) / 8, (st.aerial.height + 7) / 8, (st.aerial.depth + 3) / 4)
		post_chain_compute_barrier(cmd)
		st.aerial_dirty = false
		dispatched = true
		if cam_valid {
			st.aerial_eye = aerial_eye
			st.aerial_forward = aerial_forward
			st.aerial_proj0 = aerial_proj0
			st.aerial_proj1 = aerial_proj1
			st.aerial_near = aerial_near
			st.aerial_far = aerial_far
			st.have_aerial_cam = true
		}
	}

	// Cloud-shadow grids: the far 8 km window rebakes every 8th frame and the
	// near 2 km window every 4th frame while the procedural deck is active. The
	// origins in the frame context are latched by Cloud_Shadow.odin to these
	// exact bake frames so receivers never sample an old grid with a new origin.
	if st.pipeline_cloud_shadow != nil && (fc.sky_flags & 4) != 0 {
		far_due := cloud_shadow_far_bake_due(frame_ctx.frame_idx)
		near_due := cloud_shadow_near_bake_due(frame_ctx.frame_idx)
		far_ready := far_due && fc.cloud_shadow_buffer_addr != 0 &&
			fc.cloud_shadow_size > 0
		if far_ready {
			pc := PC_Atmosphere {
				frame_global_context_buffer_addr = frame_addr,
				width  = fc.cloud_shadow_size,
				height = fc.cloud_shadow_size,
				depth  = 1,
				flags  = flags,
				pad0   = fc.cloud_shadow_origin_x,
				pad1   = fc.cloud_shadow_origin_z,
				pad2   = fc.cloud_shadow_extent,
			}
			groups := (fc.cloud_shadow_size + 7) / 8
			cloud_shadow_dispatch(cmd, st.pipeline_cloud_shadow, pc, groups, groups)
			cloud_shadow_mark_baked(false)
			dispatched = true
		}
		near_ready := near_due && fc.cloud_shadow_near_buffer_addr != 0 &&
			fc.cloud_shadow_near_size > 0
		if near_ready {
			pc := PC_Atmosphere {
				frame_global_context_buffer_addr = frame_addr,
				width  = fc.cloud_shadow_near_size,
				height = fc.cloud_shadow_near_size,
				depth  = 1,
				flags  = flags | ATMO_FLAG_CLOUD_SHADOW_NEAR,
				pad0   = fc.cloud_shadow_near_origin_x,
				pad1   = fc.cloud_shadow_near_origin_z,
				pad2   = fc.cloud_shadow_near_extent,
			}
			groups := (fc.cloud_shadow_near_size + 7) / 8
			cloud_shadow_dispatch(cmd, st.pipeline_cloud_shadow, pc, groups, groups)
			cloud_shadow_mark_baked(true)
			dispatched = true
		}
		if far_ready || near_ready {
			post_chain_compute_barrier(cmd)
		}
	}

	if dispatched {
		frame_recorder_compute_to_graphics_barrier(cmd)
	}
	return dispatched
}

