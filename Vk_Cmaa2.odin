// Engine/src/Modules/BF_GPU/Vk_Cmaa2.odin
//
// CMAA2 (Conservative Morphological Anti-Aliasing, version 2.3) post-process
// anti-aliasing. Port of the Intel reference (GameTechDev/CMAA2, Apache-2.0).
//
// Three passes over the tone-mapped LDR target:
//   1. CMAA2Edges.comp   luma edge detection -> packed edge nibbles (SSBO)
//   2. CMAA2Shapes.comp   Z-shape candidates -> deferred proposals (SSBO)
//   3. CMAA2Resolve.frag local simple shapes + deferred proposals -> swapchain
//
// Buffers are per frame-in-flight to avoid cross-frame read/write hazards; the
// resolve writes the sRGB swapchain directly from a fullscreen fragment pass,
// so no storage-image format support is required.

package BF_GPU

import "core:log"
import vk "vendor:vulkan"

// Descriptor bindings shared by the three passes.
CMAA2_BINDING_SOURCE     :: u32(0)
CMAA2_BINDING_EDGES      :: u32(1)
CMAA2_BINDING_HEADS      :: u32(2)
CMAA2_BINDING_CONTROL    :: u32(3)
CMAA2_BINDING_ITEMS      :: u32(4)
CMAA2_BINDING_CANDIDATES :: u32(5)
// Scene depth, sampled for optional silhouette edges.
CMAA2_BINDING_DEPTH      :: u32(6)
CMAA2_BINDING_COUNT      :: 7

// Reference HIGH preset defaults. The extra-sharpness preset is toggled at
// runtime (Renderer_Post_Settings.cmaa2_extra_sharpness) and swaps the shader
// between these and the extra-sharpness variants; the values here are the default
// (non-sharpness) ones. The colour-edge threshold is a runtime setting
// (cmaa2_edge_threshold) defaulting to the ULTRA preset; CMAA2_EDGE_THRESHOLD is
// the reference HIGH value, kept for documentation.
CMAA2_EDGE_THRESHOLD  :: f32(0.07)
CMAA2_LOCAL_CONTRAST  :: f32(0.10) // extra-sharpness preset: 0.15
CMAA2_BLURINESS       :: f32(0.10) // extra-sharpness preset: 0.07
CMAA2_MAX_LINE_LENGTH :: 86 // reference c_maxLineLength

// Upper bound on the shapes-pass dispatch. The edge pass can emit up to one
// candidate per pixel, but real frames are far sparser; the shapes shader walks
// the live count with a grid stride, so capping the dispatch to a fixed number
// of groups avoids launching (candidate_capacity / 64) mostly-empty groups.
CMAA2_SHAPES_MAX_GROUPS :: u32(1024)

// Must match Cmaa2PC in Shaders/Includes/CMAA2.glsl (std430, 44 bytes).
PC_CMAA2 :: struct {
	width:              u32,
	height:             u32,
	edge_threshold:     f32,
	local_contrast:     f32,
	bluriness:          f32,
	item_capacity:      u32,
	max_line_length:    u32,
	candidate_capacity: u32,
	extra_sharpness:    u32,
	geometry_edges:     u32,
	geometry_threshold: f32,
}

#assert(size_of(PC_CMAA2) == 44)

// Cmaa2_Slot holds the extent-bound working set for one frame in flight.
Cmaa2_Slot :: struct {
	edges:      Vulkan_Buffer,
	heads:      Vulkan_Buffer,
	control:    Vulkan_Buffer,
	items:      Vulkan_Buffer,
	candidates: Vulkan_Buffer,
	set:        vk.DescriptorSet,
}

Cmaa2_State :: struct {
	slots: [MAX_FRAMES_IN_FLIGHT]Cmaa2_Slot,

	layout: vk.DescriptorSetLayout,
	pool:   vk.DescriptorPool,

	pipeline_edges:   rawptr,
	pipeline_shapes:  rawptr,
	pipeline_resolve: rawptr,
	shader_edges:     rawptr,
	shader_shapes:    rawptr,
	shader_resolve:   rawptr,

	item_capacity:      u32,
	candidate_capacity: u32,
	// True when a real scene-depth view is bound at binding 6; otherwise the
	// LDR target is bound as a safe placeholder and depth edges stay off.
	depth_bound:        bool,
	initialized:        bool,
}

@(private)
CMAA2_STATE: Cmaa2_State

// vulkan_cmaa2_ready reports whether the resolve can be recorded this frame.
vulkan_cmaa2_ready :: proc() -> bool {
	return CMAA2_STATE.initialized &&
		CMAA2_STATE.pipeline_edges != nil &&
		CMAA2_STATE.pipeline_shapes != nil &&
		CMAA2_STATE.pipeline_resolve != nil
}

// Buffers.

@(private)
cmaa2_create_buffer :: proc(size: u64, extra_usage: vk.BufferUsageFlags = {}) -> (Vulkan_Buffer, bool) {
	usage := vk.BufferUsageFlags{.STORAGE_BUFFER} + extra_usage
	return vulkan_create_buffer(vk.DeviceSize(max(size, 4)), usage, .GPU_ONLY)
}

@(private)
cmaa2_destroy_buffers :: proc() {
	st := &CMAA2_STATE
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		vulkan_destroy_buffer_now(&st.slots[slot].edges)
		vulkan_destroy_buffer_now(&st.slots[slot].heads)
		vulkan_destroy_buffer_now(&st.slots[slot].control)
		vulkan_destroy_buffer_now(&st.slots[slot].items)
		vulkan_destroy_buffer_now(&st.slots[slot].candidates)
	}
	st.item_capacity = 0
	st.candidate_capacity = 0
}

@(private)
cmaa2_create_slot :: proc(
	sl: ^Cmaa2_Slot,
	edges_bytes, heads_bytes, items_bytes, candidates_bytes: u64,
) -> bool {
	ok: bool
	sl.edges, ok = cmaa2_create_buffer(edges_bytes)
	if !ok do return false
	sl.heads, ok = cmaa2_create_buffer(heads_bytes)
	if !ok do return false
	sl.control, ok = cmaa2_create_buffer(u64(2 * size_of(u32)), {.TRANSFER_DST})
	if !ok do return false
	sl.items, ok = cmaa2_create_buffer(items_bytes)
	if !ok do return false
	sl.candidates, ok = cmaa2_create_buffer(candidates_bytes)
	if !ok do return false
	return true
}

@(private)
// One 2x2 block can emit four corner candidates. Size the list from the block
// grid: on odd extents blocks * 4 exceeds the pixel count, so a pixel-sized
// list would silently drop the last candidates.
cmaa2_candidate_capacity :: proc(width, height: u32) -> u32 {
	if width == 0 || height == 0 do return 1
	blocks := u64((width + 1) / 2) * u64((height + 1) / 2)
	return u32(min(max(4 * blocks, 4096), u64(1 << 26)))
}

cmaa2_create_buffers :: proc() -> bool {
	st := &CMAA2_STATE
	extent := post_chain_ldr_extent()
	if extent.width == 0 || extent.height == 0 do return false

	// One edge word (four nibbles) and one deferred head per 2x2 block.
	blocks_x := (extent.width + 1) / 2
	blocks_y := (extent.height + 1) / 2
	blocks := u64(blocks_x) * u64(blocks_y)
	if blocks == 0 do return false

	edges_bytes  := blocks * u64(size_of(u32))
	heads_bytes  := blocks * u64(size_of(u32))
	// The reference budgets resX*resY/2 deferred-blend items (blocks is
	// resX*resY/4), so allow twice the block count before proposals are dropped
	// in dense, high-contrast frames.
	item_capacity := u32(min(blocks*2, u64(1 << 26)))
	if item_capacity == 0 do item_capacity = 1
	items_bytes  := u64(item_capacity) * 8

	candidate_capacity := cmaa2_candidate_capacity(extent.width, extent.height)
	candidates_bytes := u64(candidate_capacity) * u64(size_of(u32))

	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if !cmaa2_create_slot(
			&st.slots[slot], edges_bytes, heads_bytes, items_bytes, candidates_bytes,
		) {
			log.error("[BF_GPU/Vulkan] CMAA2: working buffer creation failed")
			cmaa2_destroy_buffers()
			return false
		}
	}
	st.item_capacity = item_capacity
	st.candidate_capacity = candidate_capacity
	return true
}

// Descriptors.

@(private)
cmaa2_write_descriptors :: proc() -> bool {
	st := &CMAA2_STATE
	chain := &BF_GPU_STATE.vulkan.post_chain
	if chain.ldr.view == {} do return false

	sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[chain.post_sampler]; ok do sampler = s
	if sampler == {} do return false

	// Scene depth for the optional silhouette-edge path. Depth formats need a
	// nearest sampler, so use the chain's dedicated depth sampler.
	depth_sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[chain.post_depth_sampler]; ok do depth_sampler = s
	if depth_sampler == {} do depth_sampler = sampler
	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	depth_layout := vk.ImageLayout.DEPTH_STENCIL_READ_ONLY_OPTIMAL
	st.depth_bound = depth_view != {}
	if depth_view == {} {
		// No depth yet: bind the LDR view so the set is valid. Record forces
		// geometry edges off while st.depth_bound is false.
		depth_view = chain.ldr.view
		depth_layout = .SHADER_READ_ONLY_OPTIMAL
	}

	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		sl := &st.slots[slot]
		if sl.set == {} || sl.edges.buffer == {} || sl.heads.buffer == {} ||
		   sl.control.buffer == {} || sl.items.buffer == {} || sl.candidates.buffer == {} {
			return false
		}

		image_info := vk.DescriptorImageInfo {
			sampler     = sampler,
			imageView   = chain.ldr.view,
			imageLayout = .SHADER_READ_ONLY_OPTIMAL,
		}
		depth_info := vk.DescriptorImageInfo {
			sampler     = depth_sampler,
			imageView   = depth_view,
			imageLayout = depth_layout,
		}
		buffers := [5]vk.DescriptorBufferInfo {
			{buffer = sl.edges.buffer,      offset = 0, range = sl.edges.size},
			{buffer = sl.heads.buffer,      offset = 0, range = sl.heads.size},
			{buffer = sl.control.buffer,    offset = 0, range = sl.control.size},
			{buffer = sl.items.buffer,      offset = 0, range = sl.items.size},
			{buffer = sl.candidates.buffer, offset = 0, range = sl.candidates.size},
		}
		writes: [CMAA2_BINDING_COUNT]vk.WriteDescriptorSet
		writes[0] = {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = sl.set,
			dstBinding      = CMAA2_BINDING_SOURCE,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &image_info,
		}
		for i in 0 ..< len(buffers) {
			writes[i + 1] = {
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = sl.set,
				dstBinding      = u32(i + 1),
				descriptorCount = 1,
				descriptorType  = .STORAGE_BUFFER,
				pBufferInfo     = &buffers[i],
			}
		}
		writes[CMAA2_BINDING_DEPTH] = {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = sl.set,
			dstBinding      = CMAA2_BINDING_DEPTH,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &depth_info,
		}
		vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, CMAA2_BINDING_COUNT, &writes[0], 0, nil)
	}
	return true
}

// Pipelines.

@(private)
cmaa2_build_pipelines :: proc() -> bool {
	st := &CMAA2_STATE
	layouts := [1]vk.DescriptorSetLayout{st.layout}

	st.shader_edges = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/CMAA2Edges.comp"),
		cstring_source("compute"),
	)
	st.shader_shapes = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/CMAA2Shapes.comp"),
		cstring_source("compute"),
	)
	st.shader_resolve = vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/CMAA2Resolve.frag"),
		cstring_source("fragment"),
	)
	if st.shader_edges == nil || st.shader_shapes == nil || st.shader_resolve == nil {
		log.error("[BF_GPU/Vulkan] CMAA2: shader compile failed")
		return false
	}

	edges_desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Post.CMAA2.Edges",
		compute_shader         = st.shader_edges,
		push_constant_size     = u32(size_of(PC_CMAA2)),
		descriptor_set_layouts = layouts[:],
		uses_classic_sets      = true,
	}
	st.pipeline_edges = vulkan_create_compute_pipeline(&edges_desc)

	shapes_desc := edges_desc
	shapes_desc.name = "BF_GPU.Post.CMAA2.Shapes"
	shapes_desc.compute_shader = st.shader_shapes
	st.pipeline_shapes = vulkan_create_compute_pipeline(&shapes_desc)

	formats := [1]vk.Format{BF_GPU_STATE.vulkan.swapchain.format}
	resolve_desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Post.CMAA2.Resolve",
		vertex_shader          = BF_GPU_STATE.vulkan.post_chain.post_vertex_shader,
		fragment_shader        = st.shader_resolve,
		push_constant_size     = u32(size_of(PC_CMAA2)),
		descriptor_set_layouts = layouts[:],
		color_formats          = formats[:],
		depth_format           = .UNDEFINED,
		depth_test             = false,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
		uses_classic_sets      = true,
	}
	st.pipeline_resolve = vulkan_create_graphics_pipeline(&resolve_desc)

	if st.pipeline_edges == nil || st.pipeline_shapes == nil || st.pipeline_resolve == nil {
		log.error("[BF_GPU/Vulkan] CMAA2: pipeline creation failed")
		return false
	}
	return true
}

// Lifecycle.

// vulkan_cmaa2_init builds the working buffers, descriptor sets and pipelines.
// Built unconditionally at post-chain init so the mode is live-switchable; a
// failure only disables CMAA2.
vulkan_cmaa2_init :: proc() -> bool {
	st := &CMAA2_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if BF_GPU_STATE.vulkan.post_chain.post_vertex_shader == nil || BF_GPU_STATE.vulkan.post_chain.ldr.view == {} {
		return false
	}

	bindings: [CMAA2_BINDING_COUNT]vk.DescriptorSetLayoutBinding
	for i in 0 ..< CMAA2_BINDING_COUNT {
		bindings[i] = vk.DescriptorSetLayoutBinding {
			binding         = u32(i),
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER if (u32(i) == CMAA2_BINDING_SOURCE || u32(i) == CMAA2_BINDING_DEPTH) else .STORAGE_BUFFER,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		}
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = CMAA2_BINDING_COUNT,
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &st.layout) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] CMAA2: descriptor set layout failed")
		vulkan_cmaa2_shutdown()
		return false
	}

	pool_sizes := [2]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = MAX_FRAMES_IN_FLIGHT * 2}, // source + depth
		{type = .STORAGE_BUFFER,         descriptorCount = MAX_FRAMES_IN_FLIGHT * 5},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = MAX_FRAMES_IN_FLIGHT,
		poolSizeCount = 2,
		pPoolSizes    = &pool_sizes[0],
	}
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &st.pool) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] CMAA2: descriptor pool failed")
		vulkan_cmaa2_shutdown()
		return false
	}

	alloc_layouts: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSetLayout
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT do alloc_layouts[slot] = st.layout
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = st.pool,
		descriptorSetCount = MAX_FRAMES_IN_FLIGHT,
		pSetLayouts        = &alloc_layouts[0],
	}
	sets: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &sets[0]) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] CMAA2: descriptor set allocation failed")
		vulkan_cmaa2_shutdown()
		return false
	}
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT do st.slots[slot].set = sets[slot]

	if !cmaa2_create_buffers() {
		vulkan_cmaa2_shutdown()
		return false
	}
	if !cmaa2_write_descriptors() {
		log.error("[BF_GPU/Vulkan] CMAA2: descriptor write failed")
		vulkan_cmaa2_shutdown()
		return false
	}
	if !cmaa2_build_pipelines() {
		vulkan_cmaa2_shutdown()
		return false
	}

	st.initialized = true
	log.infof(
		"[BF_GPU/Vulkan] CMAA2 ready (%dx%d, items=%d candidates=%d)",
		BF_GPU_STATE.vulkan.post_chain.render_extent.width,
		BF_GPU_STATE.vulkan.post_chain.render_extent.height,
		st.item_capacity,
		st.candidate_capacity,
	)
	return true
}

// vulkan_cmaa2_recreate reallocates the extent-bound buffers after a swapchain
// or render-scale change and rebinds the descriptors (the LDR view moves too).
vulkan_cmaa2_recreate :: proc() {
	st := &CMAA2_STATE
	if !st.initialized do return
	cmaa2_destroy_buffers()
	if !cmaa2_create_buffers() {
		log.error("[BF_GPU/Vulkan] CMAA2: buffer recreation failed; disabling CMAA2")
		vulkan_cmaa2_shutdown()
		return
	}
	if !cmaa2_write_descriptors() {
		log.error("[BF_GPU/Vulkan] CMAA2: descriptor rebind failed; disabling CMAA2")
		vulkan_cmaa2_shutdown()
	}
}

vulkan_cmaa2_shutdown :: proc() {
	st := &CMAA2_STATE
	if BF_GPU_STATE.vulkan.device != nil {
		for p in ([]rawptr{st.pipeline_edges, st.pipeline_shapes, st.pipeline_resolve}) {
			if p != nil do vulkan_backend_destroy_pipeline_impl(p)
		}
		for s in ([]rawptr{st.shader_edges, st.shader_shapes, st.shader_resolve}) {
			if s != nil do vulkan_backend_destroy_shader_impl(s)
		}
		if st.pool != {} do vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.pool, nil)
		if st.layout != {} do vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.layout, nil)
	}
	cmaa2_destroy_buffers()
	st^ = {}
}

// Recording.

@(private)
cmaa2_barrier :: proc(
	cmd: vk.CommandBuffer,
	src_stage: vk.PipelineStageFlags2,
	src_access: vk.AccessFlags2,
	dst_stage: vk.PipelineStageFlags2,
	dst_access: vk.AccessFlags2,
) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = src_stage,
		srcAccessMask = src_access,
		dstStageMask  = dst_stage,
		dstAccessMask = dst_access,
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

@(private)
cmaa2_dispatch :: proc(cmd: vk.CommandBuffer, pipeline: rawptr, set: vk.DescriptorSet, pc: ^PC_CMAA2, groups_x, groups_y: u32) -> bool {
	vk_pipeline, layout := vulkan_pipeline_vk(pipeline)
	if vk_pipeline == {} || layout == {} do return false

	vk.CmdBindPipeline(cmd, .COMPUTE, vk_pipeline)
	sets := [1]vk.DescriptorSet{set}
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout, 0, 1, &sets[0])
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(PC_CMAA2)), transmute([^]u8)pc)
	vk.CmdDispatch(cmd, max(groups_x, 1), max(groups_y, 1), 1)
	return true
}

// vulkan_cmaa2_record runs the two compute passes and the resolve into the
// swapchain. The caller must have left the LDR target in
// SHADER_READ_ONLY_OPTIMAL; returns false without presenting if not ready.
vulkan_cmaa2_record :: proc(cmd: vk.CommandBuffer, image_index: u32, _frame_addr: u64) -> bool {
	st := &CMAA2_STATE
	chain := &BF_GPU_STATE.vulkan.post_chain
	if !vulkan_cmaa2_ready() do return false
	if chain.ldr.image == {} do return false

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	sl := &st.slots[slot]
	if sl.set == {} do return false

	extent := chain.ldr.extent
	if extent.width == 0 || extent.height == 0 {
		extent = chain.render_extent
	}
	if extent.width == 0 || extent.height == 0 do return false

	pc := PC_CMAA2 {
		width              = extent.width,
		height             = extent.height,
		// Runtime-tunable: the panel slider writes Renderer_Post_Settings via the
		// project; clamp defensively in case a raw value bypassed sanitize.
		edge_threshold     = clamp(
			BF_GPU_STATE.module.settings.post.cmaa2_edge_threshold,
			CMAA2_EDGE_THRESHOLD_MIN,
			CMAA2_EDGE_THRESHOLD_MAX,
		),
		local_contrast     = CMAA2_LOCAL_CONTRAST,
		bluriness          = CMAA2_BLURINESS,
		item_capacity      = st.item_capacity,
		max_line_length    = CMAA2_MAX_LINE_LENGTH,
		candidate_capacity = st.candidate_capacity,
		geometry_threshold = BF_GPU_STATE.module.settings.post.cmaa2_geometry_threshold,
	}
	if BF_GPU_STATE.module.settings.post.cmaa2_extra_sharpness do pc.extra_sharpness = 1
	if BF_GPU_STATE.module.settings.post.cmaa2_geometry_edges && st.depth_bound do pc.geometry_edges = 1

	// Reset the candidate and deferred-proposal counters. A transfer fill cannot
	// race a dispatch.
	vulkan_cmd_fill_buffer(cmd, sl.control.buffer, 0, vk.DeviceSize(2 * size_of(u32)), 0)
	cmaa2_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	// The edge pass samples scene depth in compute when silhouette edges are on.
	// Order it after the geometry depth writes (and the composite's depth read).
	if pc.geometry_edges != 0 {
		cmaa2_barrier(cmd, {.ALL_COMMANDS}, {.MEMORY_READ, .MEMORY_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})
	}

	// The edge pass owns one 2x2 block per thread (8x8 blocks per group).
	blocks_x := (extent.width + 1) / 2
	blocks_y := (extent.height + 1) / 2
	edge_groups_x := (blocks_x + 7) / 8
	edge_groups_y := (blocks_y + 7) / 8

	if !cmaa2_dispatch(cmd, st.pipeline_edges, sl.set, &pc, edge_groups_x, edge_groups_y) do return false
	cmaa2_barrier(cmd, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	// The shapes pass walks the live candidate count with a grid stride, so a
	// bounded dispatch is enough regardless of capacity.
	candidate_groups := (st.candidate_capacity + 63) / 64
	shapes_groups := min(candidate_groups, CMAA2_SHAPES_MAX_GROUPS)
	if !cmaa2_dispatch(cmd, st.pipeline_shapes, sl.set, &pc, shapes_groups, 1) do return false
	cmaa2_barrier(cmd, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.FRAGMENT_SHADER}, {.SHADER_READ})

	resolve_pipeline, resolve_layout := vulkan_pipeline_vk(st.pipeline_resolve)
	if resolve_pipeline == {} || resolve_layout == {} do return false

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
	vulkan_cmd_bind_graphics(cmd, resolve_pipeline)
	sets := [1]vk.DescriptorSet{sl.set}
	vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, resolve_layout, 0, 1, &sets[0])
	pc_copy := pc
	vk.CmdPushConstants(cmd, resolve_layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_CMAA2)), transmute([^]u8)&pc_copy)
	post_chain_set_viewport_rect(cmd, clip)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(cmd)

	vulkan_transition_swapchain_to_present(cmd, image_index)
	return true
}
