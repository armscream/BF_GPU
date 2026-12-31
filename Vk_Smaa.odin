// Engine/src/Modules/BF_GPU/Vk_Smaa.odin
//
// SMAA 1x post-process anti-aliasing (Jimenez et al. 2011, MIT).
//
// Three fullscreen passes over the tone-mapped LDR target:
//   1. SMAAEdgeDetection.frag  LDR -> smaa_edges   (R8G8: horizontal/vertical)
//   2. SMAABlendWeights.frag   edges -> smaa_weights (RGBA8: left/top/bottom/right)
//   3. SMAANeighborhoodBlending.frag  LDR + weights -> swapchain
//
// The area/search LUTs are the reference textures from iryoku/smaa, embedded at
// compile time (#load). Attribution: Shaders/LUTs/LICENSE-SMAA.txt.

package BF_GPU

import "core:log"
import vk "vendor:vulkan"

// Reference LUT data, embedded at compile time.
SMAA_AREA_LUT :: #load("Shaders/LUTs/AreaTex.bin")
SMAA_SEARCH_LUT :: #load("Shaders/LUTs/SearchTex.bin")

SMAA_AREA_WIDTH :: u32(160)
SMAA_AREA_HEIGHT :: u32(560)
SMAA_SEARCH_WIDTH :: u32(64)
SMAA_SEARCH_HEIGHT :: u32(16)

// Descriptor bindings shared by the three passes.
SMAA_BINDING_COLOR :: u32(0)
SMAA_BINDING_EDGES :: u32(1)
SMAA_BINDING_WEIGHTS :: u32(2)
SMAA_BINDING_AREA :: u32(3)
SMAA_BINDING_SEARCH :: u32(4)
// Scene depth, sampled only by the silhouette edge-detection variant.
SMAA_BINDING_DEPTH :: u32(5)
SMAA_BINDING_COUNT :: 6

Smaa_State :: struct {
	// Full-resolution intermediates. RGBA8 rather than RG8: every device
	// guarantees RGBA8 as a colour attachment, and the weight target needs four
	// channels anyway.
	edges:   Post_Target,
	weights: Post_Target,
	// Immutable LUTs, uploaded once at init and left in SHADER_READ_ONLY.
	area:   Post_Target,
	search: Post_Target,

	layout: vk.DescriptorSetLayout,
	pool:   vk.DescriptorPool,
	set:    vk.DescriptorSet,

	pipeline_edge:    rawptr,
	pipeline_edge_depth: rawptr, // silhouette variant (adds depth edges)
	pipeline_weights: rawptr,
	pipeline_blend:   rawptr,
	shader_edge:      rawptr,
	shader_edge_depth: rawptr,
	shader_weights:   rawptr,
	shader_blend:     rawptr,

	// Whether binding 5 points at a real depth view (silhouette preset usable).
	depth_bound: bool,

	initialized: bool,
}

@(private)
SMAA_STATE: Smaa_State

// vulkan_smaa_ready reports whether the SMAA passes can be recorded this frame.
vulkan_smaa_ready :: proc() -> bool {
	return SMAA_STATE.initialized &&
		SMAA_STATE.pipeline_edge != nil &&
		SMAA_STATE.pipeline_weights != nil &&
		SMAA_STATE.pipeline_blend != nil
}

// Targets.

@(private)
smaa_create_lut_target :: proc(
	format: Image_Format,
	width, height: u32,
	data: rawptr,
	size: int,
) -> (Post_Target, bool) {
	if data == nil || size <= 0 do return {}, false

	desc := image_description_default(format, {width = width, height = height}, {.Sampled, .Transfer_Dst})
	desc.name = "SMAA.LUT"
	handle := vulkan_backend_create_image(desc)
	if handle == GPU_IMAGE_INVALID do return {}, false
	entry, ok := VULKAN_IMAGE_MAP[handle]
	if !ok || entry == nil {
		vulkan_backend_destroy_image(handle)
		return {}, false
	}

	view_desc := image_view_description_default(handle, .View_2D, format)
	view, view_ok := vulkan_create_image_view_for_image(entry, view_desc)
	if !view_ok || view == {} {
		vulkan_backend_destroy_image(handle)
		return {}, false
	}

	if !vulkan_backend_upload_image(handle, data, u64(size), 1) {
		if BF_GPU_STATE.vulkan.device != nil {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		}
		vulkan_backend_destroy_image(handle)
		return {}, false
	}

	return Post_Target {
		image  = entry.image,
		view   = view,
		handle = handle,
		format = entry.format,
		layout = .SHADER_READ_ONLY_OPTIMAL,
		extent = vk.Extent2D{width = width, height = height},
	}, true
}

@(private)
smaa_create_resolution_targets :: proc() -> bool {
	st := &SMAA_STATE
	extent := post_chain_ldr_extent()
	if extent.width == 0 || extent.height == 0 do return false

	edges, edges_ok := post_chain_create_target(
		.R8G8B8A8_Unorm,
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
		"SMAA.Edges",
	)
	if !edges_ok do return false

	weights, weights_ok := post_chain_create_target(
		.R8G8B8A8_Unorm,
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
		"SMAA.Weights",
	)
	if !weights_ok {
		post_chain_destroy_target(&edges)
		return false
	}

	st.edges = edges
	st.weights = weights
	return true
}

// Descriptors.

@(private)
smaa_write_descriptors :: proc() -> bool {
	st := &SMAA_STATE
	chain := &BF_GPU_STATE.vulkan.post_chain
	if st.set == {} do return false
	if chain.ldr.view == {} || st.edges.view == {} || st.weights.view == {} ||
	   st.area.view == {} || st.search.view == {} {
		return false
	}

	sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[chain.post_sampler]; ok do sampler = s
	if sampler == {} do return false

	// Binding 5: scene depth for the silhouette edge variant. Depth formats need
	// a nearest sampler and DEPTH_STENCIL_READ_ONLY_OPTIMAL. If depth is absent
	// the LDR view stands in so the set stays valid; record then falls back to
	// the colour-only edge pipeline.
	depth_sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[chain.post_depth_sampler]; ok do depth_sampler = s
	if depth_sampler == {} do depth_sampler = sampler
	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	depth_layout := vk.ImageLayout.DEPTH_STENCIL_READ_ONLY_OPTIMAL
	st.depth_bound = depth_view != {}
	if depth_view == {} {
		depth_view = chain.ldr.view
		depth_layout = .SHADER_READ_ONLY_OPTIMAL
	}

	infos: [SMAA_BINDING_COUNT]vk.DescriptorImageInfo
	infos[SMAA_BINDING_COLOR]   = {sampler = sampler, imageView = chain.ldr.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL}
	infos[SMAA_BINDING_EDGES]   = {sampler = sampler, imageView = st.edges.view,   imageLayout = .SHADER_READ_ONLY_OPTIMAL}
	infos[SMAA_BINDING_WEIGHTS] = {sampler = sampler, imageView = st.weights.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL}
	infos[SMAA_BINDING_AREA]    = {sampler = sampler, imageView = st.area.view,    imageLayout = .SHADER_READ_ONLY_OPTIMAL}
	infos[SMAA_BINDING_SEARCH]  = {sampler = sampler, imageView = st.search.view,  imageLayout = .SHADER_READ_ONLY_OPTIMAL}
	infos[SMAA_BINDING_DEPTH]   = {sampler = depth_sampler, imageView = depth_view, imageLayout = depth_layout}

	writes: [SMAA_BINDING_COUNT]vk.WriteDescriptorSet
	for i in 0 ..< SMAA_BINDING_COUNT {
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = st.set,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, SMAA_BINDING_COUNT, &writes[0], 0, nil)
	return true
}

// Pipelines.

@(private)
smaa_build_pipeline :: proc(
	name: string,
	fragment_shader: rawptr,
	color_format: vk.Format,
) -> rawptr {
	st := &SMAA_STATE
	if BF_GPU_STATE.vulkan.post_chain.post_vertex_shader == nil || fragment_shader == nil do return nil

	formats := [1]vk.Format{color_format}
	layouts := [1]vk.DescriptorSetLayout{st.layout}
	desc := Graphics_Pipeline_Description {
		name                   = name,
		vertex_shader          = BF_GPU_STATE.vulkan.post_chain.post_vertex_shader,
		fragment_shader        = fragment_shader,
		push_constant_size     = u32(size_of(PC_Post_Pass)),
		descriptor_set_layouts = layouts[:],
		color_formats          = formats[:],
		depth_format           = .UNDEFINED,
		depth_test             = false,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
		// The passes bind the dedicated SMAA set, not the renderer's
		// descriptor-buffer sets.
		uses_classic_sets      = true,
	}
	return vulkan_create_graphics_pipeline(&desc)
}

@(private)
smaa_build_pipelines :: proc() -> bool {
	st := &SMAA_STATE

	st.shader_edge = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/SMAAEdgeDetection.frag"),
		cstring_source("fragment"),
	)
	st.shader_weights = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/SMAABlendWeights.frag"),
		cstring_source("fragment"),
	)
	st.shader_blend = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/SMAANeighborhoodBlending.frag"),
		cstring_source("fragment"),
	)
	// Silhouette variant: same pass plus depth-discontinuity edges. Optional; if
	// it fails to compile the depth preset falls back to colour-only SMAA.
	st.shader_edge_depth = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/SMAAEdgeDetectionDepth.frag"),
		cstring_source("fragment"),
	)
	if st.shader_edge == nil || st.shader_weights == nil || st.shader_blend == nil {
		log.error("[BF_GPU/Vulkan] SMAA: shader compile failed")
		return false
	}

	st.pipeline_edge = smaa_build_pipeline(
		"BF_GPU.Post.SMAA.EdgeDetection",
		st.shader_edge,
		st.edges.format,
	)
	if st.shader_edge_depth != nil {
		st.pipeline_edge_depth = smaa_build_pipeline(
			"BF_GPU.Post.SMAA.EdgeDetectionDepth",
			st.shader_edge_depth,
			st.edges.format,
		)
		if st.pipeline_edge_depth == nil do log.warn("[BF_GPU/Vulkan] SMAA: depth edge pipeline failed; silhouette preset falls back to colour-only")
	} else {
		log.warn("[BF_GPU/Vulkan] SMAA: depth edge shader unavailable; silhouette preset falls back to colour-only")
	}
	st.pipeline_weights = smaa_build_pipeline(
		"BF_GPU.Post.SMAA.BlendWeights",
		st.shader_weights,
		st.weights.format,
	)
	st.pipeline_blend = smaa_build_pipeline(
		"BF_GPU.Post.SMAA.NeighborhoodBlending",
		st.shader_blend,
		BF_GPU_STATE.vulkan.swapchain.format,
	)
	if st.pipeline_edge == nil || st.pipeline_weights == nil || st.pipeline_blend == nil {
		log.error("[BF_GPU/Vulkan] SMAA: pipeline creation failed")
		return false
	}
	return true
}

// Lifecycle.

// vulkan_smaa_init builds the LUTs, the resolution-bound intermediates, the
// descriptor set and the pipelines. Called from vulkan_post_chain_init after the
// post chain's targets and vertex shader exist. Failure disables SMAA and the
// caller blits the LDR target to the swapchain.
vulkan_smaa_init :: proc() -> bool {
	st := &SMAA_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if BF_GPU_STATE.vulkan.post_chain.post_vertex_shader == nil || BF_GPU_STATE.vulkan.post_chain.ldr.view == {} {
		return false
	}

	area, area_ok := smaa_create_lut_target(
		.R8G8_Unorm,
		SMAA_AREA_WIDTH,
		SMAA_AREA_HEIGHT,
		raw_data(SMAA_AREA_LUT),
		len(SMAA_AREA_LUT),
	)
	if !area_ok {
		log.error("[BF_GPU/Vulkan] SMAA: area LUT upload failed")
		return false
	}
	search, search_ok := smaa_create_lut_target(
		.R8_Unorm,
		SMAA_SEARCH_WIDTH,
		SMAA_SEARCH_HEIGHT,
		raw_data(SMAA_SEARCH_LUT),
		len(SMAA_SEARCH_LUT),
	)
	if !search_ok {
		log.error("[BF_GPU/Vulkan] SMAA: search LUT upload failed")
		post_chain_destroy_target(&area)
		return false
	}
	st.area = area
	st.search = search

	if !smaa_create_resolution_targets() {
		log.error("[BF_GPU/Vulkan] SMAA: edge/weight targets failed")
		vulkan_smaa_shutdown()
		return false
	}

	bindings: [SMAA_BINDING_COUNT]vk.DescriptorSetLayoutBinding
	for i in 0 ..< SMAA_BINDING_COUNT {
		bindings[i] = vk.DescriptorSetLayoutBinding {
			binding         = u32(i),
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		}
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = SMAA_BINDING_COUNT,
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &st.layout) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] SMAA: descriptor set layout failed")
		vulkan_smaa_shutdown()
		return false
	}

	pool_size := [1]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = SMAA_BINDING_COUNT},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = 1,
		poolSizeCount = 1,
		pPoolSizes    = &pool_size[0],
	}
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &st.pool) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] SMAA: descriptor pool failed")
		vulkan_smaa_shutdown()
		return false
	}

	alloc_layouts := [1]vk.DescriptorSetLayout{st.layout}
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = st.pool,
		descriptorSetCount = 1,
		pSetLayouts        = &alloc_layouts[0],
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.set) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] SMAA: descriptor set allocation failed")
		vulkan_smaa_shutdown()
		return false
	}
	if !smaa_write_descriptors() {
		log.error("[BF_GPU/Vulkan] SMAA: descriptor write failed")
		vulkan_smaa_shutdown()
		return false
	}

	if !smaa_build_pipelines() {
		vulkan_smaa_shutdown()
		return false
	}

	st.initialized = true
	log.infof(
		"[BF_GPU/Vulkan] SMAA ready (%dx%d, area=%dx%d search=%dx%d)",
		st.edges.extent.width, st.edges.extent.height,
		SMAA_AREA_WIDTH, SMAA_AREA_HEIGHT,
		SMAA_SEARCH_WIDTH, SMAA_SEARCH_HEIGHT,
	)
	return true
}

// vulkan_smaa_recreate reallocates the resolution-bound intermediates after a
// swapchain / render-scale change and rebinds the descriptor set (the LDR view
// moves too).
vulkan_smaa_recreate :: proc() {
	st := &SMAA_STATE
	if !st.initialized do return
	post_chain_destroy_target(&st.edges)
	post_chain_destroy_target(&st.weights)
	if !smaa_create_resolution_targets() {
		log.error("[BF_GPU/Vulkan] SMAA: target recreation failed; disabling SMAA")
		// Tear the whole module down: the descriptor set still referenced the
		// views just destroyed, so it must not survive in that state.
		vulkan_smaa_shutdown()
		return
	}
	if !smaa_write_descriptors() {
		log.error("[BF_GPU/Vulkan] SMAA: descriptor rebind failed; disabling SMAA")
		vulkan_smaa_shutdown()
	}
}

vulkan_smaa_shutdown :: proc() {
	st := &SMAA_STATE
	if BF_GPU_STATE.vulkan.device != nil {
		for p in ([]rawptr{st.pipeline_edge, st.pipeline_edge_depth, st.pipeline_weights, st.pipeline_blend}) {
			if p != nil do vulkan_backend_destroy_pipeline_impl(p)
		}
		for s in ([]rawptr{st.shader_edge, st.shader_edge_depth, st.shader_weights, st.shader_blend}) {
			if s != nil do vulkan_backend_destroy_shader_impl(s)
		}
		if st.pool != {} do vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.pool, nil)
		if st.layout != {} do vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.layout, nil)
	}
	post_chain_destroy_target(&st.edges)
	post_chain_destroy_target(&st.weights)
	post_chain_destroy_target(&st.area)
	post_chain_destroy_target(&st.search)
	st^ = {}
}

// Recording.

@(private)
smaa_begin_pass :: proc(cmd: vk.CommandBuffer, target: ^Post_Target, extent: vk.Extent2D) {
	if target.layout != .COLOR_ATTACHMENT_OPTIMAL {
		post_chain_transition_color(cmd, target.image, target.layout, .COLOR_ATTACHMENT_OPTIMAL)
		target.layout = .COLOR_ATTACHMENT_OPTIMAL
	}
	post_chain_begin_rendering(cmd, target.view, .COLOR_ATTACHMENT_OPTIMAL, extent, {0, 0, 0, 0})
}

// vulkan_smaa_record runs the three passes and leaves the swapchain ready for
// present. The caller must have left the LDR target in SHADER_READ_ONLY_OPTIMAL.
// depth_edges selects the silhouette edge-detection variant (the depth preset);
// it falls back to colour-only SMAA if depth is not bound.
vulkan_smaa_record :: proc(cmd: vk.CommandBuffer, image_index: u32, frame_addr: u64, depth_edges: bool) -> bool {
	st := &SMAA_STATE
	chain := &BF_GPU_STATE.vulkan.post_chain
	if !vulkan_smaa_ready() do return false
	if chain.ldr.image == {} || st.set == {} do return false

	use_depth_edges := depth_edges && st.depth_bound && st.pipeline_edge_depth != nil

	extent := chain.ldr.extent
	if extent.width == 0 || extent.height == 0 {
		extent = chain.render_extent
	}
	if extent.width == 0 || extent.height == 0 do return false
	pc := PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		param  = 1.0 / f32(max(extent.width, 1)),
		param2 = 1.0 / f32(max(extent.height, 1)),
	}

	// 1. Edge detection: LDR (+ depth) -> edges.
	// The silhouette variant samples scene depth in the fragment stage; a memory
	// barrier makes the geometry pass's depth writes visible (it is already in
	// DEPTH_STENCIL_READ_ONLY_OPTIMAL, so this is a hazard barrier).
	if use_depth_edges {
		cmaa2_barrier(cmd, {.ALL_COMMANDS}, {.MEMORY_READ, .MEMORY_WRITE}, {.FRAGMENT_SHADER}, {.SHADER_READ})
	}
	edge_pipeline_ptr := st.pipeline_edge
	if use_depth_edges do edge_pipeline_ptr = st.pipeline_edge_depth
	edge_pipeline, edge_layout := vulkan_pipeline_vk(edge_pipeline_ptr)
	if edge_pipeline == {} || edge_layout == {} do return false
	smaa_begin_pass(cmd, &st.edges, extent)
	vulkan_cmd_bind_graphics(cmd, edge_pipeline)
	post_chain_set_viewport(cmd, extent)
	post_chain_draw_fullscreen(cmd, edge_layout, st.set, pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.edges.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	st.edges.layout = .SHADER_READ_ONLY_OPTIMAL

	// 2. Blend weights: edges -> weights.
	weights_pipeline, weights_layout := vulkan_pipeline_vk(st.pipeline_weights)
	if weights_pipeline == {} || weights_layout == {} do return false
	smaa_begin_pass(cmd, &st.weights, extent)
	vulkan_cmd_bind_graphics(cmd, weights_pipeline)
	post_chain_set_viewport(cmd, extent)
	post_chain_draw_fullscreen(cmd, weights_layout, st.set, pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.weights.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	st.weights.layout = .SHADER_READ_ONLY_OPTIMAL

	// 3. Neighborhood blending: LDR + weights -> swapchain.
	blend_pipeline, blend_layout := vulkan_pipeline_vk(st.pipeline_blend)
	if blend_pipeline == {} || blend_layout == {} do return false
	swap_extent := BF_GPU_STATE.vulkan.swapchain.extent
	clip := scene_clip_rect(swap_extent)
	vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
	post_chain_begin_rendering_rect(
		cmd,
		BF_GPU_STATE.vulkan.swapchain.image_views[image_index],
		.COLOR_ATTACHMENT_OPTIMAL,
		clip,
		{0, 0, 0, 0},
	)
	vulkan_cmd_bind_graphics(cmd, blend_pipeline)
	post_chain_set_viewport_rect(cmd, clip)
	post_chain_draw_fullscreen(cmd, blend_layout, st.set, pc)
	vk.CmdEndRendering(cmd)

	vulkan_transition_swapchain_to_present(cmd, image_index)
	return true
}
