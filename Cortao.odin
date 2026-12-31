// BF_GPU/Cortao.odin
//
// CORTAO (Circular Occluder Ray-Traced Ambient Occlusion) integration.
// Three compute passes run at the internal render extent: a packed depth/normal
// prepass with a mip chain, the circular occluder main pass and a gather-based
// spatial filter. The packed data and raw occlusion targets stay in GENERAL;
// the final visibility lands in the post chain's AO target so Composite samples
// it like GTAO/SSAO. No temporal history is read or written.
//
// The prepass derives view-space normals from the full-resolution scene depth
// so the path needs no G-buffer and no MRT pipeline variants; geometry shaders
// stay untouched and every pass in the HDR scope remains single-target.

package BF_GPU

import "core:log"
import vk "vendor:vulkan"

CORTAO_PACKED_MIPS             :: u32(6)
CORTAO_LUT_SIZE                :: u32(24)
CORTAO_LUT_LAYERS              :: u32(16)

// CORTAOConfigurationParameters defaults (see the CORTAO reference docs).
CORTAO_MAX_SCREENSPACE_RADIUS_RATIO :: f32(0.20)
CORTAO_MIP_BIAS                     :: f32(-4.0)
CORTAO_MAX_SLOPE_COMPENSATION       :: f32(4.0)
CORTAO_BACKFACE_THRESHOLD           :: f32(0.5)
CORTAO_BACKFACE_BOOST               :: f32(0.0)
CORTAO_FILTER_DEPTH_SENSITIVITY     :: f32(512.0)
CORTAO_FILTER_NORMAL_SENSITIVITY    :: f32(128.0)

// Fixed seed: with no temporal filter the sample pattern must not animate.
CORTAO_RANDOM_SEED :: u32(0x9E3779B9)

CORTAO_OCCLUDER_LUT :: #load("Shaders/LUTs/CortaoOccluder24x24x16R16.bin")

// Mirrors Shaders/Passes/Post/CortaoPrepass.comp push constants.
PC_Cortao_Prepass :: struct {
	frame_global_context_buffer_addr: u64,
	width:                            u32,
	height:                           u32,
	mip_count:                        u32,
	random_seed:                      u32,
	near_z:                           f32,
	far_z:                            f32,
}

#assert(size_of(PC_Cortao_Prepass) == 32)

// Mirrors Shaders/Passes/Post/CortaoMain.comp push constants.
PC_Cortao_Main :: struct {
	frame_global_context_buffer_addr: u64,
	width:                            u32,
	height:                           u32,
	random_seed:                      u32,
	radius:                           f32,
	max_screenspace_radius_ratio:     f32,
	mip_bias:                         f32,
	max_slope_compensation:           f32,
	backface_threshold:               f32,
	backface_boost:                   f32,
	near_z:                           f32,
	far_z:                            f32,
	intensity:                        f32,
	power:                            f32,
	pad:                              u32,
}

#assert(size_of(PC_Cortao_Main) == 64)

// Mirrors Shaders/Passes/Post/CortaoFilter.comp push constants.
PC_Cortao_Filter :: struct {
	width:              u32,
	height:             u32,
	depth_sensitivity:  f32,
	normal_sensitivity: f32,
}

#assert(size_of(PC_Cortao_Filter) == 16)

Cortao_State :: struct {
	available: bool,

	width, height: u32,
	mip_count:     u32,

	// Packed linear depth + low-precision normal, R32_UINT with mip chain.
	packed_image:      Vulkan_Image,
	packed_full_view:  vk.ImageView,
	packed_mip_views:  [CORTAO_PACKED_MIPS]vk.ImageView,
	packed_layout:     vk.ImageLayout,
	// Temporary raw occlusion, R8_UNORM, storage-written and sampled.
	raw_ao:            Post_Target,
	// Final filtered AO, R8_UNORM storage-written and sampled. Kept separate
	// from the color-render-target AO so no render target needs STORAGE_BIT.
	ao_out:            Post_Target,

	// 24x24x16 R16_UINT occluder lookup table.
	lut_handle: Gpu_Image_Handle,
	lut_view:   vk.ImageView,

	packed_sampler: vk.Sampler,
	lut_sampler:    vk.Sampler,

	set_layout: vk.DescriptorSetLayout,
	pool:       vk.DescriptorPool,
	set:        vk.DescriptorSet,
	set_valid:  bool,

	shader_prepass:   rawptr,
	shader_main:      rawptr,
	shader_filter:    rawptr,
	pipeline_prepass: rawptr,
	pipeline_main:    rawptr,
	pipeline_filter:  rawptr,
	pipelines_ready:  bool,
}

@(private)
cortao_state :: #force_inline proc() -> ^Cortao_State {
	return &BF_GPU_STATE.vulkan.post_chain.cortao
}

vulkan_format_supports_storage :: proc(format: Image_Format) -> bool {
	if BF_GPU_STATE.vulkan.physical_device == nil do return false
	vkf := image_format_to_vk(format)
	if vkf == .UNDEFINED do return false
	props2 := vk.FormatProperties2 {
		sType = .FORMAT_PROPERTIES_2,
	}
	vk.GetPhysicalDeviceFormatProperties2(BF_GPU_STATE.vulkan.physical_device, vkf, &props2)
	feat := props2.formatProperties.optimalTilingFeatures
	return .STORAGE_IMAGE in feat && .SAMPLED_IMAGE in feat
}

@(private)
cortao_mip_count_for :: proc(width, height: u32) -> u32 {
	m: u32 = 1
	min_dim := min(width, height)
	for m < CORTAO_PACKED_MIPS && (min_dim >> m) >= 1 {
		m += 1
	}
	return max(m, 1)
}

@(private)
cortao_destroy_targets :: proc() {
	st := cortao_state()
	for i in 0 ..< CORTAO_PACKED_MIPS {
		if st.packed_mip_views[i] != {} {
			vulkan_destroy_image_view_now(st.packed_mip_views[i])
			st.packed_mip_views[i] = {}
		}
	}
	if st.packed_full_view != {} {
		vulkan_destroy_image_view_now(st.packed_full_view)
		st.packed_full_view = {}
	}
	if st.packed_image.image != {} {
		vulkan_destroy_image_now(&st.packed_image)
	}
	post_chain_destroy_target(&st.raw_ao)
	post_chain_destroy_target(&st.ao_out)
	st.packed_layout = .UNDEFINED
	st.width = 0
	st.height = 0
	st.mip_count = 0
	st.set_valid = false
}

// Exposed for vulkan_post_chain_recreate: post-chain targets are destroyed and
// recreated around this so the descriptor set can point at the new AO view.
vulkan_cortao_destroy_targets :: proc() {
	cortao_destroy_targets()
}

@(private)
cortao_write_set :: proc() -> bool {
	st := cortao_state()
	st.set_valid = false
	if st.set == {} || st.packed_full_view == {} || st.raw_ao.view == {} || st.ao_out.view == {} do return false

	chain := &BF_GPU_STATE.vulkan.post_chain
	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_view == {} do return false

	depth_sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[chain.post_depth_sampler]; ok do depth_sampler = s
	if depth_sampler == {} || st.packed_sampler == {} || st.lut_sampler == {} do return false

	bindings := [12]u32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	types := [12]vk.DescriptorType{
		.COMBINED_IMAGE_SAMPLER,
		.STORAGE_IMAGE,
		.STORAGE_IMAGE, .STORAGE_IMAGE, .STORAGE_IMAGE, .STORAGE_IMAGE, .STORAGE_IMAGE, .STORAGE_IMAGE,
		.COMBINED_IMAGE_SAMPLER,
		.COMBINED_IMAGE_SAMPLER,
		.COMBINED_IMAGE_SAMPLER,
		.STORAGE_IMAGE,
	}
	infos: [12]vk.DescriptorImageInfo
	infos[0] = {sampler = depth_sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL}
	// Main writes raw AO here; the filter samples the same image via binding 10.
	infos[1] = {sampler = {}, imageView = st.raw_ao.view, imageLayout = .GENERAL}
	for i in 0 ..< int(CORTAO_PACKED_MIPS) {
		infos[2 + i] = {
			sampler     = {},
			imageView   = st.packed_mip_views[i],
			imageLayout = .GENERAL,
		}
	}
	infos[8] = {sampler = st.packed_sampler, imageView = st.packed_full_view, imageLayout = .GENERAL}
	infos[9] = {sampler = st.lut_sampler, imageView = st.lut_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL}
	// Filter gathers raw AO with the same nearest/border-zero sampler as the packed data.
	infos[10] = {sampler = st.packed_sampler, imageView = st.raw_ao.view, imageLayout = .GENERAL}
	infos[11] = {sampler = {}, imageView = st.ao_out.view, imageLayout = .GENERAL}

	writes: [12]vk.WriteDescriptorSet
	for i in 0 ..< 12 {
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = st.set,
			dstBinding      = bindings[i],
			descriptorCount = 1,
			descriptorType  = types[i],
			pImageInfo      = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(len(writes)), &writes[0], 0, nil)
	st.set_valid = true
	return true
}

@(private)
cortao_create_targets :: proc() -> bool {
	st := cortao_state()
	chain := &BF_GPU_STATE.vulkan.post_chain
	// CORTAO expects the packed grid to match the depth buffer resolution;
	// running at the internal render extent keeps every fetch texel-aligned.
	extent := chain.render_extent
	if extent.width == 0 || extent.height == 0 do return false

	w := max(extent.width, 1)
	h := max(extent.height, 1)
	mips := cortao_mip_count_for(w, h)

	desc := image_description_default(.R32_Uint, {width = w, height = h}, {.Sampled, .Storage})
	desc.mip_count = mips
	desc.name = "Cortao.AO.Packed"
	packed_img, packed_ok := vulkan_create_image(desc)
	if !packed_ok do return false
	st.packed_image = packed_img

	full_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .R32_Uint)
	full_desc.base_mip = 0
	full_desc.mip_count = mips
	full_desc.layer_count = 1
	full_desc.samples = 1
	full_view, full_ok := vulkan_create_image_view_for_image(&st.packed_image, full_desc)
	if !full_ok || full_view == {} {
		cortao_destroy_targets()
		return false
	}
	st.packed_full_view = full_view

	for i in 0 ..< int(CORTAO_PACKED_MIPS) {
		vd := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .R32_Uint)
		vd.base_mip = u32(min(u32(i), mips - 1))
		vd.mip_count = 1
		vd.layer_count = 1
		vd.samples = 1
		view, view_ok := vulkan_create_image_view_for_image(&st.packed_image, vd)
		if !view_ok || view == {} {
			cortao_destroy_targets()
			return false
		}
		st.packed_mip_views[i] = view
	}

	raw, raw_ok := post_chain_create_target(
		.R8_Unorm,
		Image_Extent_2D{width = w, height = h},
		{.Sampled, .Storage},
		"Cortao.RawAO",
	)
	if !raw_ok {
		cortao_destroy_targets()
		return false
	}
	st.raw_ao = raw
	st.raw_ao.layout = .UNDEFINED
	ao_out, ao_out_ok := post_chain_create_target(
		.R8_Unorm,
		Image_Extent_2D{width = w, height = h},
		{.Sampled, .Storage},
		"Cortao.AOOut",
	)
	if !ao_out_ok {
		cortao_destroy_targets()
		return false
	}
	st.ao_out = ao_out
	st.ao_out.layout = .UNDEFINED
	st.packed_layout = .UNDEFINED
	st.width = w
	st.height = h
	st.mip_count = mips

	if !cortao_write_set() {
		cortao_destroy_targets()
		return false
	}
	return true
}

// Called after the post chain recreates its extent-bound targets.
vulkan_cortao_recreate_targets :: proc() {
	st := cortao_state()
	if !st.available do return
	cortao_destroy_targets()
	if !cortao_create_targets() {
		log.warn("[BF_GPU/Vulkan] CORTAO: target recreation failed; falling back to GTAO")
		st.available = false
	}
}

@(private)
cortao_build_pipeline :: proc(
	name: string,
	path: string,
	push_size: u32,
	out_shader: ^rawptr,
	out_pipeline: ^rawptr,
) -> bool {
	st := cortao_state()
	shader := vulkan_backend_compile_shader_impl(
		cstring_source(path),
		cstring_source("compute"),
	)
	if shader == nil do return false
	layouts := [1]vk.DescriptorSetLayout{st.set_layout}
	desc := Compute_Pipeline_Description {
		name                   = name,
		compute_shader         = shader,
		push_constant_size     = push_size,
		descriptor_set_layouts = layouts[:],
		uses_classic_sets      = true,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}
	out_shader^ = shader
	out_pipeline^ = pipeline
	return true
}

vulkan_cortao_available :: proc() -> bool {
	st := cortao_state()
	return st.available && st.set_valid && st.pipelines_ready
}

vulkan_cortao_init :: proc() -> bool {
	st := cortao_state()
	if st.available do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if gpu_low_tier() {
		log.info("[BF_GPU/Vulkan] CORTAO disabled on low-tier profile (GTAO fallback)")
		return false
	}
	if !vulkan_format_supports_storage(.R8_Unorm) || !vulkan_format_supports_storage(.R32_Uint) {
		log.warn("[BF_GPU/Vulkan] CORTAO unavailable: R8_UNORM/R32_UINT storage unsupported")
		return false
	}
	if st.set_layout != {} || st.packed_image.image != {} {
		vulkan_cortao_shutdown()
	}

	// Packed data sampling: nearest, zero border, full 6-mip range.
	packed_desc := sampler_description_default()
	packed_desc.min_filter = .Nearest
	packed_desc.mag_filter = .Nearest
	packed_desc.mipmap_mode = .Nearest
	packed_desc.address_u = .Clamp_To_Border
	packed_desc.address_v = .Clamp_To_Border
	packed_desc.address_w = .Clamp_To_Border
	packed_desc.min_lod = 0.0
	packed_desc.max_lod = f32(CORTAO_PACKED_MIPS - 1)
	packed_sampler, ps_ok := vulkan_create_sampler(packed_desc)
	if !ps_ok {
		log.warn("[BF_GPU/Vulkan] CORTAO: packed sampler creation failed")
		return false
	}
	st.packed_sampler = packed_sampler

	lut_desc := sampler_description_default()
	lut_desc.min_filter = .Nearest
	lut_desc.mag_filter = .Nearest
	lut_desc.mipmap_mode = .Nearest
	lut_desc.address_u = .Clamp_To_Edge
	lut_desc.address_v = .Clamp_To_Edge
	lut_desc.address_w = .Clamp_To_Edge
	lut_desc.min_lod = 0.0
	lut_desc.max_lod = 0.0
	lut_sampler, ls_ok := vulkan_create_sampler(lut_desc)
	if !ls_ok {
		log.warn("[BF_GPU/Vulkan] CORTAO: LUT sampler creation failed")
		vulkan_cortao_shutdown()
		return false
	}
	st.lut_sampler = lut_sampler

	// Occluder lookup table: 24x24x16 R16_UINT array. The raw 16-bit ray masks
	// are sampled directly as uint, matching the reference LUT payload.
	lut_image_desc := image_description_default(
		.R16_Uint,
		{width = CORTAO_LUT_SIZE, height = CORTAO_LUT_SIZE},
		{.Sampled, .Transfer_Dst},
	)
	lut_image_desc.array_layers = CORTAO_LUT_LAYERS
	lut_image_desc.name = "Cortao.LUT"
	lut_handle := vulkan_backend_create_image(lut_image_desc)
	if lut_handle == GPU_IMAGE_INVALID {
		log.warn("[BF_GPU/Vulkan] CORTAO: occluder LUT image creation failed")
		vulkan_cortao_shutdown()
		return false
	}
	lut_entry, lut_ok := VULKAN_IMAGE_MAP[lut_handle]
	if !lut_ok || lut_entry == nil {
		vulkan_backend_destroy_image(lut_handle)
		vulkan_cortao_shutdown()
		return false
	}
	lut_view_desc := image_view_description_default(lut_handle, .View_2D_Array, .R16_Uint)
	lut_view_desc.base_mip = 0
	lut_view_desc.mip_count = 1
	lut_view_desc.base_layer = 0
	lut_view_desc.layer_count = CORTAO_LUT_LAYERS
	lut_view_desc.samples = 1
	lut_view, lv_ok := vulkan_create_image_view_for_image(lut_entry, lut_view_desc)
	if !lv_ok || lut_view == {} {
		vulkan_backend_destroy_image(lut_handle)
		vulkan_cortao_shutdown()
		return false
	}
	st.lut_handle = lut_handle
	st.lut_view = lut_view
	if !vulkan_backend_upload_image(
		lut_handle,
		raw_data(CORTAO_OCCLUDER_LUT),
		u64(len(CORTAO_OCCLUDER_LUT)),
		1,
	) {
		log.warn("[BF_GPU/Vulkan] CORTAO: occluder LUT upload failed")
		vulkan_cortao_shutdown()
		return false
	}

	// Descriptor set layout / pool / set shared by all three passes.
	bindings := [12]vk.DescriptorSetLayoutBinding {
		{binding = 0, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 1, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 2, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 3, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 4, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 5, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 6, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 7, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 8, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 9, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 10, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 11, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = u32(len(bindings)),
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &st.set_layout) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] CORTAO: descriptor set layout failed")
		vulkan_cortao_shutdown()
		return false
	}
	pool_sizes := [2]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = 4},
		{type = .STORAGE_IMAGE,          descriptorCount = 8},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = 1,
		poolSizeCount = u32(len(pool_sizes)),
		pPoolSizes    = &pool_sizes[0],
	}
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &st.pool) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] CORTAO: descriptor pool failed")
		vulkan_cortao_shutdown()
		return false
	}
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = st.pool,
		descriptorSetCount = 1,
		pSetLayouts        = &st.set_layout,
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.set) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] CORTAO: descriptor set allocation failed")
		vulkan_cortao_shutdown()
		return false
	}

	ok := cortao_build_pipeline(
		"BF_GPU.CortaoPrepass", "Passes/Post/CortaoPrepass.comp",
		u32(size_of(PC_Cortao_Prepass)), &st.shader_prepass, &st.pipeline_prepass,
	) && cortao_build_pipeline(
		"BF_GPU.CortaoMain", "Passes/Post/CortaoMain.comp",
		u32(size_of(u64)), &st.shader_main, &st.pipeline_main, // scratch param pointer
	) && cortao_build_pipeline(
		"BF_GPU.CortaoFilter", "Passes/Post/CortaoFilter.comp",
		u32(size_of(PC_Cortao_Filter)), &st.shader_filter, &st.pipeline_filter,
	)
	if !ok {
		log.warn("[BF_GPU/Vulkan] CORTAO: pipeline build failed; GTAO fallback")
		vulkan_cortao_shutdown()
		return false
	}
	st.pipelines_ready = true
	st.available = true

	if !cortao_create_targets() {
		log.warn("[BF_GPU/Vulkan] CORTAO: targets failed; GTAO fallback")
		vulkan_cortao_shutdown()
		return false
	}

	log.infof(
		"[BF_GPU/Vulkan] CORTAO ready: %dx%d packed mips=%d lut=%dx%dx%d",
		st.width, st.height, st.mip_count, CORTAO_LUT_SIZE, CORTAO_LUT_SIZE, CORTAO_LUT_LAYERS,
	)
	return true
}

vulkan_cortao_shutdown :: proc() {
	st := cortao_state()
	if BF_GPU_STATE.vulkan.device != nil {
		for p in ([]rawptr{st.pipeline_prepass, st.pipeline_main, st.pipeline_filter}) {
			if p != nil do vulkan_backend_destroy_pipeline_impl(p)
		}
		for s in ([]rawptr{st.shader_prepass, st.shader_main, st.shader_filter}) {
			if s != nil do vulkan_backend_destroy_shader_impl(s)
		}
		if st.set_layout != {} do vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.set_layout, nil)
		if st.pool != {} do vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.pool, nil)
		if st.packed_sampler != {} do vulkan_destroy_sampler_now(st.packed_sampler)
		if st.lut_sampler != {} do vulkan_destroy_sampler_now(st.lut_sampler)
		if st.lut_view != {} do vulkan_destroy_image_view_now(st.lut_view)
		if st.lut_handle != GPU_IMAGE_INVALID do vulkan_backend_destroy_image(st.lut_handle)
	}
	cortao_destroy_targets()
	st^ = {}
}

@(private)
cortao_transition_general :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	layout: ^vk.ImageLayout,
	mips: u32 = 1,
	layers: u32 = 1,
) {
	if image == {} || layout^ == .GENERAL do return
	src_stage: vk.PipelineStageFlags2 = {.TOP_OF_PIPE}
	src_access: vk.AccessFlags2 = {}
	#partial switch layout^ {
	case .SHADER_READ_ONLY_OPTIMAL:
		src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access = {.SHADER_READ}
	case .COLOR_ATTACHMENT_OPTIMAL:
		src_stage = {.COLOR_ATTACHMENT_OUTPUT}
		src_access = {.COLOR_ATTACHMENT_WRITE}
	case .UNDEFINED:
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	}
	vulkan_image_barrier(
		cmd, image,
		src_stage, src_access,
		{.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE},
		layout^, .GENERAL,
		{.COLOR}, 0, mips, 0, layers,
	)
	layout^ = .GENERAL
}

// Records the prepass, main and filter passes into the post chain's command
// buffer. Returns false without touching the AO target when CORTAO is not
// ready, so the caller can fall back to GTAO.
vulkan_cortao_record :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	settings: Post_Settings,
) -> bool {
	st := cortao_state()
	if !st.available || !st.set_valid || !st.pipelines_ready do return false
	if st.width == 0 || st.height == 0 || st.mip_count == 0 do return false
	if cmd == {} || frame_ctx == nil do return false
	if gpu_low_tier() do return false

	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	if frame_addr == 0 do return false

	near_z := f32(0.1)
	far_z := f32(2000.0)
	gpu := &BF_GPU_STATE.module.gpu
	if gpu.frame_active_camera != INVALID_INDEX &&
	   int(gpu.frame_active_camera) < len(gpu.cameras.data) {
		cam := gpu.cameras.data[gpu.frame_active_camera]
		if cam.params.x > 0.0 && cam.params.y > cam.params.x {
			near_z = cam.params.x
			far_z = cam.params.y
		}
	}

	// Previous frame's composite sampled AO and previous compute passes wrote
	// packed/raw targets; make sure this frame's compute reads and writes are
	// ordered after both.
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.FRAGMENT_SHADER, .COMPUTE_SHADER},
		srcAccessMask = {.SHADER_READ, .SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)

	cortao_transition_general(cmd, st.packed_image.image, &st.packed_layout, st.mip_count, 1)
	cortao_transition_general(cmd, st.raw_ao.image, &st.raw_ao.layout, 1, 1)
	cortao_transition_general(cmd, st.ao_out.image, &st.ao_out.layout, 1, 1)

	pipeline_prepass, layout_prepass := vulkan_pipeline_vk(st.pipeline_prepass)
	pipeline_main, layout_main := vulkan_pipeline_vk(st.pipeline_main)
	pipeline_filter, layout_filter := vulkan_pipeline_vk(st.pipeline_filter)
	if pipeline_prepass == {} || pipeline_main == {} || pipeline_filter == {} ||
	   layout_prepass == {} || layout_main == {} || layout_filter == {} {
		return false
	}
	sets := [1]vk.DescriptorSet{st.set}

	// Prepass: full-res depth -> packed mip chain.
	pc_pre := PC_Cortao_Prepass {
		frame_global_context_buffer_addr = frame_addr,
		width                            = st.width,
		height                           = st.height,
		mip_count                        = st.mip_count,
		random_seed                      = CORTAO_RANDOM_SEED,
		near_z                           = near_z,
		far_z                            = far_z,
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline_prepass)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout_prepass, 0, 1, &sets[0])
	vk.CmdPushConstants(cmd, layout_prepass, {.COMPUTE}, 0, u32(size_of(pc_pre)), transmute([^]u8)&pc_pre)
	vk.CmdDispatch(cmd, (st.width + 7) / 8, (st.height + 7) / 8, 1)
	post_chain_compute_barrier(cmd)

	// Main pass: circular occluder raytrace into raw AO.
	pc_main := PC_Cortao_Main {
		frame_global_context_buffer_addr = frame_addr,
		width                            = st.width,
		height                           = st.height,
		random_seed                      = CORTAO_RANDOM_SEED,
		radius                           = settings.ao_radius,
		max_screenspace_radius_ratio     = CORTAO_MAX_SCREENSPACE_RADIUS_RATIO,
		mip_bias                         = CORTAO_MIP_BIAS,
		max_slope_compensation           = CORTAO_MAX_SLOPE_COMPENSATION,
		backface_threshold               = CORTAO_BACKFACE_THRESHOLD,
		backface_boost                   = CORTAO_BACKFACE_BOOST,
		near_z                           = near_z,
		far_z                            = far_z,
		intensity                        = settings.ao_intensity,
		power                            = settings.ao_power,
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline_main)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout_main, 0, 1, &sets[0])
	if !vulkan_push_scratch_params(cmd, layout_main, {.COMPUTE}, &pc_main, size_of(pc_main)) {
		return false
	}
	vk.CmdDispatch(cmd, (st.width + 15) / 16, (st.height + 15) / 16, 1)
	post_chain_compute_barrier(cmd)

	// Filter: sparse gather-based edge-aware blur into CORTAO's sampled AO target.
	// Each thread covers a 2x2 pixel block, so an 8x8 workgroup owns 16x16 pixels.
	pc_filter := PC_Cortao_Filter {
		width              = st.width,
		height             = st.height,
		depth_sensitivity  = CORTAO_FILTER_DEPTH_SENSITIVITY,
		normal_sensitivity = CORTAO_FILTER_NORMAL_SENSITIVITY,
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline_filter)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout_filter, 0, 1, &sets[0])
	vk.CmdPushConstants(cmd, layout_filter, {.COMPUTE}, 0, u32(size_of(pc_filter)), transmute([^]u8)&pc_filter)
	vk.CmdDispatch(cmd, (st.width + 15) / 16, (st.height + 15) / 16, 1)

	// Publish AO to the composite fragment shader.
	vulkan_image_barrier(
		cmd, st.ao_out.image,
		{.COMPUTE_SHADER}, {.SHADER_WRITE},
		{.FRAGMENT_SHADER, .COMPUTE_SHADER}, {.SHADER_READ},
		.GENERAL, .SHADER_READ_ONLY_OPTIMAL,
		{.COLOR}, 0, 1, 0, 1,
	)
	st.ao_out.layout = .SHADER_READ_ONLY_OPTIMAL
	return true
}
