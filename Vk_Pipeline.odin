// BF_GPU/Vk_Pipeline.odin
//
// Graphics + compute pipeline creation. Unwraps Vulkan_Shader handles,
// assembles the shader stages and dynamic-rendering state, and builds through a
// shared VkPipelineCache. Descriptor set layouts are owned by the descriptor
// model; this file only stitches them into VkPipelineLayout objects.
//
// All entry points return an opaque rawptr compatible with GPU_Backend;
// Vulkan_Pipeline tracks the VkPipeline + VkPipelineLayout pair.

package BF_GPU

import "core:log"
import "core:mem"
import "core:sync"
import vk "vendor:vulkan"

@(private)
PIPELINE_KEY_HASHER_SEED: u64 = 0x9E3779B97F4A7C15

@(private)
Pipeline_Stage_Flags :: bit_set[Shader_Stage]
@(private)
PIPELINE_STAGE_ALL_GRAPHICS: Pipeline_Stage_Flags = {.Vertex, .Fragment, .Task, .Mesh}
@(private)
PIPELINE_STAGE_COMPUTE:     Pipeline_Stage_Flags = {.Compute}

// Pipeline_Handle is the opaque identity the renderer uses. 0 is invalid.
Pipeline_Handle :: distinct u64
PIPELINE_HANDLE_INVALID :: Pipeline_Handle(0)

@(private)
VULKAN_PIPELINE_NEXT_ID: u64 = 1

@(private)
Vulkan_Pipeline_Map :: map[u64]^Vulkan_Pipeline

@(private)
VULKAN_PIPELINE_MAP: Vulkan_Pipeline_Map

// Pipeline creation runs on worker threads during init, so every mutation of
// the map, the id counter and the audit counters is guarded. The (expensive)
// vkCreate*Pipelines call itself stays outside the lock; each worker uses a
// private cache (see Vk_Shader.odin) so the driver is never asked to share one.
@(private)
VULKAN_PIPELINE_MUTEX: sync.Mutex

// Pipeline audit: the renderer's identity is (domain, pipeline,
// material_class, cull_mode), so a scene builds a handful of pipelines. These
// counters prove it: built / hit / destroyed totals plus distinct raster-state
// and shader-stage variants.
Pipeline_Audit_Stats :: struct {
	active:              u32,
	active_graphics:     u32,
	active_compute:      u32,
	graphics_built:      u64,
	compute_built:       u64,
	cache_hits:          u64,
	cache_misses:        u64,
	destroyed:           u64,
	raster_combinations: u32,
	shader_variants:     u32,
}

PIPELINE_AUDIT_MAX_SHADER_VARIANTS :: 32

@(private)
Pipeline_Audit_State :: struct {
	graphics_built:        u64,
	compute_built:         u64,
	cache_hits:            u64,
	cache_misses:          u64,
	destroyed:             u64,
	active_graphics:       u32,
	active_compute:        u32,
	// Fewer than a few dozen hand-authored combinations, so a set stays exact.
	raster_keys:           map[u64]struct{},
	shader_variants:       [PIPELINE_AUDIT_MAX_SHADER_VARIANTS]u32,
	shader_variant_count:  u32,
}

@(private)
PIPELINE_AUDIT: Pipeline_Audit_State

// pipeline_audit_raster_key folds the static raster/blend/depth state into a
// hash. Dynamic state (viewport, scissor, blend constants) is excluded.
pipeline_audit_raster_key :: proc(d: ^Graphics_Pipeline_Description) -> u64 {
	h := PIPELINE_KEY_HASHER_SEED
	h = hash_combine_u64(h, u64(d.depth_test))
	h = hash_combine_u64(h, u64(d.depth_write))
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_compare))
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_bias_constant))
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_bias_slope))
	h = hash_combine_u64(h, u64(transmute(u32)d.cull_mode))
	h = hash_combine_u64(h, u64(transmute(u32)d.front_face))
	h = hash_combine_u64(h, u64(transmute(u32)d.polygon_mode))
	h = hash_combine_u64(h, u64(d.blend_enable))
	h = hash_combine_u64(h, u64(d.blend_additive))
	h = hash_combine_u64(h, u64(d.line_list))
	h = hash_combine_u64(h, u64(d.samples))
	h = hash_combine_u64(h, u64(d.alpha_to_coverage))
	return h
}

// pipeline_audit_shader_mask returns a bit mask over the declared stages; the
// count of distinct masks is the shader-variant count.
pipeline_audit_shader_mask :: proc(d: ^Graphics_Pipeline_Description) -> u32 {
	mask: u32 = 0
	if d.vertex_shader != nil do mask |= 1 << 0
	if d.fragment_shader != nil do mask |= 1 << 1
	if d.task_shader != nil do mask |= 1 << 2
	if d.mesh_shader != nil do mask |= 1 << 3
	return mask
}

@(private)
pipeline_audit_note_raster :: proc(key: u64) {
	if PIPELINE_AUDIT.raster_keys == nil {
		PIPELINE_AUDIT.raster_keys = make(map[u64]struct{})
	}
	PIPELINE_AUDIT.raster_keys[key] = {}
}

@(private)
pipeline_audit_note_shader :: proc(mask: u32) {
	for i in 0 ..< int(PIPELINE_AUDIT.shader_variant_count) {
		if PIPELINE_AUDIT.shader_variants[i] == mask do return
	}
	if PIPELINE_AUDIT.shader_variant_count < PIPELINE_AUDIT_MAX_SHADER_VARIANTS {
		PIPELINE_AUDIT.shader_variants[PIPELINE_AUDIT.shader_variant_count] = mask
		PIPELINE_AUDIT.shader_variant_count += 1
	}
}

@(private)
pipeline_audit_reset :: proc() {
	if PIPELINE_AUDIT.raster_keys != nil {
		delete(PIPELINE_AUDIT.raster_keys)
	}
	PIPELINE_AUDIT = {}
}

// vulkan_pipeline_audit_stats returns the audit snapshot (zeros when Vulkan
// never initialised; the active count still derives from the empty map).
PIPELINE_AUDIT_STATS_EMPTY :: Pipeline_Audit_Stats{}

vulkan_pipeline_audit_stats :: proc() -> Pipeline_Audit_Stats {
	return Pipeline_Audit_Stats {
		active              = u32(len(VULKAN_PIPELINE_MAP)),
		active_graphics     = PIPELINE_AUDIT.active_graphics,
		active_compute      = PIPELINE_AUDIT.active_compute,
		graphics_built      = PIPELINE_AUDIT.graphics_built,
		compute_built       = PIPELINE_AUDIT.compute_built,
		cache_hits          = PIPELINE_AUDIT.cache_hits,
		cache_misses        = PIPELINE_AUDIT.cache_misses,
		destroyed           = PIPELINE_AUDIT.destroyed,
		raster_combinations = u32(len(PIPELINE_AUDIT.raster_keys)),
		shader_variants     = PIPELINE_AUDIT.shader_variant_count,
	}
}

// Vulkan_Pipeline is the heap-allocated record tracked through
// VULKAN_PIPELINE_MAP so destroy_pipeline releases the layout too.
Vulkan_Pipeline :: struct {
	handle:        Pipeline_Handle,
	pipeline:      vk.Pipeline,
	layout:        vk.PipelineLayout,
	stages:        Pipeline_Stage_Flags,
	vertex_shader: rawptr,
	fragment_shader: rawptr,
	task_shader:   rawptr,
	mesh_shader:   rawptr,
	compute_shader: rawptr,
}

// Graphics_Pipeline_Description configures a graphics pipeline. When
// task_shader + mesh_shader are set the builder omits the vertex shader. All
// rawptr fields are opaque Vulkan_Shader handles from compile_shader.
Graphics_Pipeline_Description :: struct {
	name:               string,
	vertex_shader:      rawptr,
	fragment_shader:    rawptr,
	task_shader:        rawptr,
	mesh_shader:        rawptr,
	// Push constants shared across the bound stages.
	push_constant_size:  u32,
	// Descriptor set layouts for the pipeline layout. Owned by the
	// caller; the pipeline only borrows references.
	descriptor_set_layouts: []vk.DescriptorSetLayout,
	// Colour attachments the dynamic-rendering pass targets; empty means no
	// colour output (depth-only pre-passes).
	color_formats: []vk.Format,
	depth_format:  vk.Format,
	// Dynamic state is always enabled; the frame loop requires at least the
	// standard viewport / scissor / depth-bias / blend-constant set.
	depth_test:        bool,
	depth_write:       bool,
	// depth_compare overrides the compare op while depth_test is on. The zero
	// value means LESS_OR_EQUAL (the default every material pipeline uses). The
	// editor terrain surface sets LESS so a model drawn before it wins depth ties
	// instead of flickering where the two surfaces meet or quantize together.
	depth_compare:     vk.CompareOp,
	// depth_bias_constant/depth_bias_slope push fragments along the view depth
	// (positive is farther). Non-zero enables depthBiasEnable. The editor terrain
	// surface biases itself behind scene geometry so models resting on it win.
	depth_bias_constant: f32,
	depth_bias_slope:    f32,
	cull_mode:         vk.CullModeFlags,
	front_face:        vk.FrontFace,
	samples:           u32,
	// alpha_to_coverage turns the fragment's output alpha into a per-sample
	// coverage mask when rasterizing multisampled. Ignored at samples == 1.
	alpha_to_coverage: bool,
	// blend_enable turns on straight alpha blending for the colour
	// attachment. Material-driven passes that carry transparent materials
	// use it; opaque materials render identically because their alpha is 1.
	blend_enable:      bool,
	// blend_additive switches the blend equation to ONE / ONE for additive
	// accumulation (the debug overdraw target). Ignored unless blend_enable.
	blend_additive:    bool,
	// polygon_mode is FILL by default; LINE is the wireframe debug pipeline.
	// Only valid when the device reports fillModeNonSolid.
	polygon_mode:      vk.PolygonMode,
	// line_list selects LINE_LIST input assembly (chunk-bounds debug pass);
	// the default is TRIANGLE_LIST.
	line_list:         bool,
	// Optional classic vertex input. Empty (default) keeps the device-address /
	// storage-buffer pipelines that read gl_VertexIndex; the UI overlay is the
	// first pipeline to consume vertex attributes.
	vertex_bindings:   []vk.VertexInputBindingDescription,
	vertex_attributes: []vk.VertexInputAttributeDescription,
	// uses_classic_sets marks pipelines whose descriptor set layouts are NOT the
	// descriptor-buffer layouts (post static sets, debug line pass); they must
	// not be created with DESCRIPTOR_BUFFER_EXT.
	uses_classic_sets: bool,
	// no_color_write keeps the colour attachment bound but masks every channel;
	// the selection-outline stencil mark passes use it.
	no_color_write: bool,
	// Stencil state, disabled by default. Stencil formats are reflected into
	// pipelineRenderingCreateInfo automatically.
	stencil_test:         bool,
	stencil_compare:      vk.CompareOp,
	stencil_pass_op:      vk.StencilOp,
	stencil_fail_op:      vk.StencilOp,
	stencil_depth_fail_op: vk.StencilOp,
	stencil_compare_mask: u32,
	stencil_write_mask:   u32,
}

// Compute_Pipeline_Description configures a compute pipeline; its shader must
// have been compiled with Shader_Stage.Compute.
Compute_Pipeline_Description :: struct {
	name:                  string,
	compute_shader:        rawptr,
	push_constant_size:    u32,
	descriptor_set_layouts: []vk.DescriptorSetLayout,
	// Optional specialization constants. `entries` maps IDs to byte offsets in
	// `data`, which must stay alive for the duration of the create call.
	specialization_entries: []vk.SpecializationMapEntry,
	specialization_data:    rawptr,
	specialization_size:    int,
}

// Hashing for the pipeline map.

// pipeline_key derives a stable u64 key from a graphics descriptor so duplicate
// create calls return the existing entry. Dynamic state (which can change per
// frame) is excluded; sharing a pipeline keeps it per-bind.
pipeline_key :: proc(d: ^Graphics_Pipeline_Description) -> u64 {
	h := PIPELINE_KEY_HASHER_SEED
	h = hash_combine_u64(h, u64(cast(uintptr)d.vertex_shader))
	h = hash_combine_u64(h, u64(cast(uintptr)d.fragment_shader))
	h = hash_combine_u64(h, u64(cast(uintptr)d.task_shader))
	h = hash_combine_u64(h, u64(cast(uintptr)d.mesh_shader))
	h = hash_combine_u64(h, u64(d.push_constant_size))
	h = hash_combine_u64(h, u64(d.depth_test))
	h = hash_combine_u64(h, u64(d.depth_write))
	// bit_set / enum values are 4-byte backed; promote through u64.
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_compare))
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_bias_constant))
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_bias_slope))
	h = hash_combine_u64(h, u64(transmute(u32)d.cull_mode))
	h = hash_combine_u64(h, u64(transmute(u32)d.front_face))
	h = hash_combine_u64(h, u64(transmute(u32)d.polygon_mode))
	h = hash_combine_u64(h, u64(d.blend_enable))
	h = hash_combine_u64(h, u64(d.blend_additive))
	h = hash_combine_u64(h, u64(d.line_list))
	h = hash_combine_u64(h, u64(d.uses_classic_sets))
	h = hash_combine_u64(h, u64(d.no_color_write))
	h = hash_combine_u64(h, u64(d.stencil_test))
	h = hash_combine_u64(h, u64(transmute(u32)d.stencil_compare))
	h = hash_combine_u64(h, u64(transmute(u32)d.stencil_pass_op))
	h = hash_combine_u64(h, u64(d.stencil_compare_mask))
	h = hash_combine_u64(h, u64(d.stencil_write_mask))
	h = hash_combine_u64(h, u64(d.samples))
	h = hash_combine_u64(h, u64(d.alpha_to_coverage))
	h = hash_combine_u64(h, u64(transmute(u32)d.depth_format))
	h = hash_combine_u64(h, u64(len(d.vertex_bindings)))
	for binding in d.vertex_bindings {
		h = hash_combine_u64(h, u64(binding.binding))
		h = hash_combine_u64(h, u64(binding.stride))
		h = hash_combine_u64(h, u64(transmute(u32)binding.inputRate))
	}
	h = hash_combine_u64(h, u64(len(d.vertex_attributes)))
	for attribute in d.vertex_attributes {
		h = hash_combine_u64(h, u64(attribute.location))
		h = hash_combine_u64(h, u64(attribute.binding))
		h = hash_combine_u64(h, u64(transmute(u32)attribute.format))
		h = hash_combine_u64(h, u64(attribute.offset))
	}
	for f in d.color_formats {
		h = hash_combine_u64(h, u64(transmute(u32)f))
	}
	for layout in d.descriptor_set_layouts {
		h = hash_combine_u64(h, u64(cast(uintptr)layout))
	}
	h = hash_combine_u64(h, fnv1a_string(d.name))
	return h
}

pipeline_key_compute :: proc(d: ^Compute_Pipeline_Description) -> u64 {
	h := PIPELINE_KEY_HASHER_SEED
	h = hash_combine_u64(h, u64(cast(uintptr)d.compute_shader))
	h = hash_combine_u64(h, u64(d.push_constant_size))
	for layout in d.descriptor_set_layouts {
		h = hash_combine_u64(h, u64(cast(uintptr)layout))
	}
	// Specialization constants materially change the compiled pipeline, so a
	// different spec must not collide on the cache key.
	h = hash_combine_u64(h, u64(len(d.specialization_entries)))
	for entry in d.specialization_entries {
		h = hash_combine_u64(h, u64(entry.constantID))
		h = hash_combine_u64(h, u64(entry.offset))
		h = hash_combine_u64(h, u64(entry.size))
	}
	h = hash_combine_u64(h, u64(d.specialization_size))
	if d.specialization_data != nil && d.specialization_size > 0 {
		bytes := cast([^]u8)d.specialization_data
		for i in 0 ..< d.specialization_size {
			h = hash_combine_u64(h, u64(bytes[i]))
		}
	}
	h = hash_combine_u64(h, fnv1a_string(d.name))
	return h
}

hash_combine_u64 :: proc(h, v_in: u64) -> u64 {
	v := v_in
	v = (v ~ (v >> 30)) * 0xBF58476D1CE4E5B9
	v = (v ~ (v >> 27)) * 0x94D049BB133111EB
	v = v ~ (v >> 31)
	return h ~ v
}

// Validation helpers.

// vulkan_validate_graphics_descriptor rejects malformed descriptors: missing
// vertex / mesh stages, orphan task/mesh stages, or wrong-stage shaders.
vulkan_validate_graphics_descriptor :: proc(d: ^Graphics_Pipeline_Description) -> cstring {
	if d == nil {
		return "graphics descriptor is nil"
	}
	if d.push_constant_size > 128 {
		return "graphics push_constant_size exceeds the 128-byte Vulkan minimum"
	}
	if d.samples != 1 && d.samples != 2 && d.samples != 4 && d.samples != 8 && d.samples != 16 {
		return "graphics samples must be a power of two in {1, 2, 4, 8, 16}"
	}
	has_vert := d.vertex_shader != nil
	has_mesh := d.task_shader != nil && d.mesh_shader != nil
	has_task := d.task_shader != nil && d.mesh_shader == nil
	has_mesh_only := d.task_shader == nil && d.mesh_shader != nil
	if !has_vert && !has_mesh {
		return "graphics pipeline must declare either vertex_shader or task+mesh shader pair"
	}
	if has_task || has_mesh_only {
		return "graphics pipeline must declare both task and mesh shaders (or neither)"
	}
	if has_vert && d.fragment_shader == nil && len(d.color_formats) > 0 {
		return "graphics pipeline writes colour but is missing a fragment shader"
	}
	if !has_vert && d.fragment_shader == nil {
		return "graphics mesh pipeline is missing a fragment shader"
	}
	if d.vertex_shader != nil && vulkan_shader_stage(d.vertex_shader) != .Vertex {
		return "vertex shader stage mismatch"
	}
	if d.fragment_shader != nil && vulkan_shader_stage(d.fragment_shader) != .Fragment {
		return "fragment shader stage mismatch"
	}
	if d.task_shader != nil && vulkan_shader_stage(d.task_shader) != .Task {
		return "task shader stage mismatch"
	}
	if d.mesh_shader != nil && vulkan_shader_stage(d.mesh_shader) != .Mesh {
		return "mesh shader stage mismatch"
	}
	return ""
}

vulkan_validate_compute_descriptor :: proc(d: ^Compute_Pipeline_Description) -> cstring {
	if d == nil {
		return "compute descriptor is nil"
	}
	if d.compute_shader == nil {
		return "compute descriptor is missing the compute shader"
	}
	if vulkan_shader_stage(d.compute_shader) != .Compute {
		return "compute shader stage mismatch"
	}
	if d.push_constant_size > 128 {
		return "compute push_constant_size exceeds the 128-byte Vulkan minimum"
	}
	return ""
}

// Pipeline layout creation.

// vulkan_create_pipeline_layout wraps vkCreatePipelineLayout. The caller owns
// the descriptor set layouts; push constants are declared for every sharing
// stage.
vulkan_create_pipeline_layout :: proc(
	set_layouts: []vk.DescriptorSetLayout,
	push_constant_size: u32,
	push_stages: vk.ShaderStageFlags,
) -> (
	vk.PipelineLayout,
	bool,
) {
	ranges: [1]vk.PushConstantRange
	if push_constant_size > 0 {
		ranges[0] = vk.PushConstantRange {
			stageFlags = push_stages,
			offset     = 0,
			size       = push_constant_size,
		}
	}

	create_info := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount         = u32(len(set_layouts)),
		pSetLayouts            = raw_data(set_layouts) if len(set_layouts) > 0 else nil,
		pushConstantRangeCount = u32(1) if push_constant_size > 0 else 0,
		pPushConstantRanges     = &ranges[0] if push_constant_size > 0 else nil,
	}

	layout: vk.PipelineLayout
	result := vk.CreatePipelineLayout(VULKAN_STATE.device, &create_info, nil, &layout)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkCreatePipelineLayout failed: %v", result)
		return {}, false
	}
	return layout, true
}

// Graphics pipeline creation.

// vulkan_create_graphics_pipeline builds the VkPipeline + layout pair and
// inserts it into the cache keyed by the descriptor hash.
vulkan_create_graphics_pipeline :: proc(d: ^Graphics_Pipeline_Description) -> rawptr {
	if d == nil do return nil
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] create_graphics_pipeline before Vulkan device creation")
		return nil
	}
	if msg := vulkan_validate_graphics_descriptor(d); msg != "" {
		log.errorf("[BF_GPU/Vulkan] graphics pipeline rejected: %s", msg)
		return nil
	}

	key := pipeline_key(d)
	sync.mutex_lock(&VULKAN_PIPELINE_MUTEX)
	if entry, found := VULKAN_PIPELINE_MAP[key]; found && entry != nil {
		PIPELINE_AUDIT.cache_hits += 1
		sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)
		return rawptr(entry)
	}
	PIPELINE_AUDIT.cache_misses += 1
	sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)

	stages: Pipeline_Stage_Flags = {}
	push_stages: vk.ShaderStageFlags = {}
	if d.vertex_shader != nil {
		stages += {.Vertex}
		push_stages += {.VERTEX}
	}
	if d.fragment_shader != nil {
		stages += {.Fragment}
		push_stages += {.FRAGMENT}
	}
	if d.task_shader != nil {
		stages += {.Task}
		// Vulkan 1.3 exposes mesh / task stages under EXT names; NV is the
		// fallback and both are declared when the extension is enabled.
		push_stages += {.TASK_EXT}
		push_stages += {.TASK_NV}
	}
	if d.mesh_shader != nil {
		stages += {.Mesh}
		push_stages += {.MESH_EXT}
		push_stages += {.MESH_NV}
	}

	layout, layout_ok := vulkan_create_pipeline_layout(
		d.descriptor_set_layouts,
		d.push_constant_size,
		push_stages,
	)
	if !layout_ok {
		return nil
	}

	pipeline, pipeline_ok := vulkan_build_graphics_pipeline(d, layout, stages)
	if !pipeline_ok {
		vk.DestroyPipelineLayout(VULKAN_STATE.device, layout, nil)
		return nil
	}

	entry := new(Vulkan_Pipeline)
	entry^ = Vulkan_Pipeline {
		pipeline       = pipeline,
		layout         = layout,
		stages         = stages,
		vertex_shader  = d.vertex_shader,
		fragment_shader = d.fragment_shader,
		task_shader    = d.task_shader,
		mesh_shader    = d.mesh_shader,
	}

	sync.mutex_lock(&VULKAN_PIPELINE_MUTEX)
	// A sibling worker may have built the same key while this one compiled.
	if existing, found := VULKAN_PIPELINE_MAP[key]; found && existing != nil {
		sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)
		vulkan_destroy_pipeline_native(entry)
		free(entry)
		return rawptr(existing)
	}
	entry.handle = Pipeline_Handle(VULKAN_PIPELINE_NEXT_ID)
	VULKAN_PIPELINE_NEXT_ID += 1
	VULKAN_PIPELINE_MAP[key] = entry
	PIPELINE_AUDIT.graphics_built += 1
	PIPELINE_AUDIT.active_graphics += 1
	pipeline_audit_note_raster(pipeline_audit_raster_key(d))
	pipeline_audit_note_shader(pipeline_audit_shader_mask(d))
	sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)

	log.infof(
		"[BF_GPU/Vulkan] graphics pipeline %q built (stages=%v, handle=%d)",
		d.name,
		stages,
		u64(entry.handle),
	)
	return rawptr(entry)
}

// vulkan_build_graphics_pipeline assembles VkGraphicsPipelineCreateInfo with
// every dynamic state the renderer needs (viewport, scissor, depth bias, blend
// constants, stencil masks/reference).
vulkan_build_graphics_pipeline :: proc(
	d: ^Graphics_Pipeline_Description,
	layout: vk.PipelineLayout,
	stages: Pipeline_Stage_Flags,
) -> (
	vk.Pipeline,
	bool,
) {
	dynamic_states := []vk.DynamicState {
		.VIEWPORT,
		.SCISSOR,
		.DEPTH_BIAS,
		.BLEND_CONSTANTS,
		.STENCIL_COMPARE_MASK,
		.STENCIL_WRITE_MASK,
		.STENCIL_REFERENCE,
	}

	dynamic_state_info := vk.PipelineDynamicStateCreateInfo {
		sType             = .PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		dynamicStateCount = u32(len(dynamic_states)),
		pDynamicStates    = raw_data(dynamic_states),
	}

	// Shader stages.
	stage_infos: [4]vk.PipelineShaderStageCreateInfo
	stage_count: u32 = 0
	if d.vertex_shader != nil {
		stage_infos[stage_count] = vulkan_make_shader_stage(.Vertex, d.vertex_shader)
		stage_count += 1
	}
	if d.task_shader != nil {
		stage_infos[stage_count] = vulkan_make_shader_stage(.Task, d.task_shader)
		stage_count += 1
	}
	if d.mesh_shader != nil {
		stage_infos[stage_count] = vulkan_make_shader_stage(.Mesh, d.mesh_shader)
		stage_count += 1
	}
	if d.fragment_shader != nil {
		stage_infos[stage_count] = vulkan_make_shader_stage(.Fragment, d.fragment_shader)
		stage_count += 1
	}

	// Vertex input. Empty by default: the culling shaders read gl_VertexIndex and
	// take per-mesh data through buffer device address; supplying
	// vertex_bindings / attributes opts into classic vertex buffers (the UI pass).
	vertex_input_info := vk.PipelineVertexInputStateCreateInfo {
		sType                          = .PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		vertexBindingDescriptionCount  = u32(len(d.vertex_bindings)),
		pVertexBindingDescriptions     = raw_data(d.vertex_bindings) if len(d.vertex_bindings) > 0 else nil,
		vertexAttributeDescriptionCount = u32(len(d.vertex_attributes)),
		pVertexAttributeDescriptions   = raw_data(d.vertex_attributes) if len(d.vertex_attributes) > 0 else nil,
	}

	topology := vk.PrimitiveTopology.TRIANGLE_LIST
	if d.line_list do topology = .LINE_LIST
	input_assembly_info := vk.PipelineInputAssemblyStateCreateInfo {
		sType                  = .PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		topology               = topology,
		primitiveRestartEnable = false,
	}

	tessellation_info := vk.PipelineTessellationStateCreateInfo {
		sType                = .PIPELINE_TESSELLATION_STATE_CREATE_INFO,
		patchControlPoints   = 0,
	}

	viewport_info := vk.PipelineViewportStateCreateInfo {
		sType         = .PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		viewportCount = 1,
		scissorCount  = 1,
	}

	rasterization_info := vk.PipelineRasterizationStateCreateInfo {
		sType                    = .PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		depthClampEnable         = false,
		rasterizerDiscardEnable  = false,
		polygonMode              = d.polygon_mode,
		cullMode                 = d.cull_mode,
		frontFace                = d.front_face,
		depthBiasEnable          = b32(d.depth_bias_constant != 0 || d.depth_bias_slope != 0),
		depthBiasConstantFactor  = d.depth_bias_constant,
		depthBiasClamp           = 0.0,
		depthBiasSlopeFactor     = d.depth_bias_slope,
		lineWidth                = 1.0,
	}

	multisample_info := vk.PipelineMultisampleStateCreateInfo {
		sType                 = .PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		rasterizationSamples  = vulkan_samples_to_vk(d.samples),
		sampleShadingEnable   = false,
		minSampleShading      = 1.0,
		alphaToCoverageEnable = b32(d.alpha_to_coverage),
	}

	stencil_state := vk.StencilOpState {
		failOp      = d.stencil_fail_op,
		passOp      = d.stencil_pass_op,
		depthFailOp = d.stencil_depth_fail_op,
		compareOp   = d.stencil_compare,
		compareMask = d.stencil_compare_mask,
		writeMask   = d.stencil_write_mask,
		reference   = 0,
	}
	depth_stencil_info := vk.PipelineDepthStencilStateCreateInfo {
		sType                 = .PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		depthTestEnable       = b32(d.depth_test),
		depthWriteEnable      = b32(d.depth_write),
		depthCompareOp        = .LESS_OR_EQUAL if d.depth_test && d.depth_compare == .NEVER else (d.depth_compare if d.depth_test else .ALWAYS),
		depthBoundsTestEnable = false,
		stencilTestEnable     = b32(d.stencil_test),
		front                 = stencil_state,
		back                  = stencil_state,
		minDepthBounds        = 0.0,
		maxDepthBounds        = 1.0,
	}

	color_write: vk.ColorComponentFlags = {.R, .G, .B, .A}
	if d.no_color_write do color_write = {}
	color_blend_attachment := vk.PipelineColorBlendAttachmentState {
		blendEnable         = b32(d.blend_enable),
		srcColorBlendFactor = .ONE,
		dstColorBlendFactor = .ONE_MINUS_SRC_ALPHA,
		colorBlendOp        = .ADD,
		srcAlphaBlendFactor = .ONE,
		dstAlphaBlendFactor = .ONE_MINUS_SRC_ALPHA,
		alphaBlendOp        = .ADD,
		colorWriteMask      = color_write,
	}
	if d.blend_additive {
		color_blend_attachment.dstColorBlendFactor = .ONE
		color_blend_attachment.dstAlphaBlendFactor = .ONE
	}

	color_blend_info := vk.PipelineColorBlendStateCreateInfo {
		sType             = .PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		logicOpEnable     = false,
		logicOp           = .COPY,
		attachmentCount   = u32(len(d.color_formats)),
		pAttachments      = &color_blend_attachment if len(d.color_formats) > 0 else nil,
		blendConstants    = {0, 0, 0, 0},
	}

	// Dynamic rendering state. VUID 07878 requires pColorAttachmentFormats;
	// UNDEFINED signals "not used for colour".
	rendering_formats: [16]vk.Format
	rendering_format_count := u32(len(d.color_formats))
	if rendering_format_count > u32(len(rendering_formats)) {
		log.error("[BF_GPU/Vulkan] graphics pipeline exceeds 16 colour attachments")
		return {}, false
	}
	for fmt, i in d.color_formats {
		rendering_formats[i] = fmt
	}

	// A combined depth/stencil format must be named in both attachments so the
	// dynamic-rendering pipeline matches the render scope. Depth-only and
	// colour-only pipelines keep the stencil format UNDEFINED.
	stencil_attachment_format := vk.Format.UNDEFINED
	#partial switch d.depth_format {
	case .D24_UNORM_S8_UINT, .D32_SFLOAT_S8_UINT:
		stencil_attachment_format = d.depth_format
	}
	rendering_info := vk.PipelineRenderingCreateInfo {
		sType                        = .PIPELINE_RENDERING_CREATE_INFO,
		viewMask                     = 0,
		colorAttachmentCount         = rendering_format_count,
		pColorAttachmentFormats      = &rendering_formats[0] if rendering_format_count > 0 else nil,
		depthAttachmentFormat        = d.depth_format,
		stencilAttachmentFormat      = stencil_attachment_format,
	}

	// A pipeline that consumes descriptor buffers must carry
	// DESCRIPTOR_BUFFER_EXT, else every statically used set reads as unbound
	// (VUID-vkCmdDraw*-None-08600). Classic-set pipelines must not.
	pipeline_flags: vk.PipelineCreateFlags
	if vulkan_descriptor_backend() == .Buffer && !d.uses_classic_sets {
		pipeline_flags += {.DESCRIPTOR_BUFFER_EXT}
	}

	create_info := vk.GraphicsPipelineCreateInfo {
		sType               = .GRAPHICS_PIPELINE_CREATE_INFO,
		pNext               = &rendering_info,
		flags               = pipeline_flags,
		stageCount          = stage_count,
		pStages             = &stage_infos[0],
		pVertexInputState   = &vertex_input_info,
		pInputAssemblyState = &input_assembly_info,
		pTessellationState  = &tessellation_info,
		pViewportState      = &viewport_info,
		pRasterizationState = &rasterization_info,
		pMultisampleState   = &multisample_info,
		pDepthStencilState  = &depth_stencil_info,
		pColorBlendState    = &color_blend_info,
		pDynamicState       = &dynamic_state_info,
		layout              = layout,
		renderPass          = {},
		subpass             = 0,
		basePipelineHandle  = {},
		basePipelineIndex   = -1,
	}

	cache := vulkan_pipeline_cache_get()
	pipeline: vk.Pipeline
	result := vk.CreateGraphicsPipelines(
		VULKAN_STATE.device,
		cache,
		1,
		&create_info,
		nil,
		&pipeline,
	)
	if result != .SUCCESS {
		log.errorf(
			"[BF_GPU/Vulkan] vkCreateGraphicsPipelines failed for %q: %v",
			d.name,
			result,
		)
		return {}, false
	}
	return pipeline, true
}

// vulkan_make_shader_stage builds the stage info for one shader module. The
// entry point "main" matches the GLSL convention. `specialization` is optional
// and must stay alive until the pipeline is created.
vulkan_make_shader_stage :: proc(
	stage: Shader_Stage,
	shader: rawptr,
	specialization: ^vk.SpecializationInfo = nil,
) -> vk.PipelineShaderStageCreateInfo {
	info := vk.PipelineShaderStageCreateInfo {
		sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
		stage  = vulkan_shader_stage_to_vk(stage),
		module = vulkan_shader_module(shader),
		pName  = "main",
	}
	if specialization != nil {
		info.pSpecializationInfo = specialization
	}
	return info
}

vulkan_shader_stage_to_vk :: proc(s: Shader_Stage) -> vk.ShaderStageFlags {
	#partial switch s {
	case .Vertex:   return {.VERTEX}
	case .Fragment: return {.FRAGMENT}
	case .Compute:  return {.COMPUTE}
	case .Task:     return {.TASK_EXT} | {.TASK_NV}
	case .Mesh:     return {.MESH_EXT} | {.MESH_NV}
	}
	return {.VERTEX}
}

// Compute pipeline creation.

// vulkan_create_compute_pipeline builds the VkPipeline + layout pair for a
// single compute shader and inserts it into the cache.
vulkan_create_compute_pipeline :: proc(d: ^Compute_Pipeline_Description) -> rawptr {
	if d == nil do return nil
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] create_compute_pipeline before Vulkan device creation")
		return nil
	}
	if msg := vulkan_validate_compute_descriptor(d); msg != "" {
		log.errorf("[BF_GPU/Vulkan] compute pipeline rejected: %s", msg)
		return nil
	}

	key := pipeline_key_compute(d)
	sync.mutex_lock(&VULKAN_PIPELINE_MUTEX)
	if entry, found := VULKAN_PIPELINE_MAP[key]; found && entry != nil {
		PIPELINE_AUDIT.cache_hits += 1
		sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)
		return rawptr(entry)
	}
	PIPELINE_AUDIT.cache_misses += 1
	sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)

	layout, layout_ok := vulkan_create_pipeline_layout(
		d.descriptor_set_layouts,
		d.push_constant_size,
		{.COMPUTE},
	)
	if !layout_ok {
		return nil
	}

	stage := vulkan_make_shader_stage(.Compute, d.compute_shader)
	spec_info := vk.SpecializationInfo {}
	has_spec := len(d.specialization_entries) > 0 && d.specialization_size > 0 && d.specialization_data != nil
	if has_spec {
		spec_info = vk.SpecializationInfo {
			mapEntryCount = u32(len(d.specialization_entries)),
			pMapEntries   = raw_data(d.specialization_entries),
			dataSize      = d.specialization_size,
			pData         = d.specialization_data,
		}
		stage = vulkan_make_shader_stage(.Compute, d.compute_shader, &spec_info)
	}
	pipeline, pipeline_ok := vulkan_build_compute_pipeline(d, layout, &stage)
	if !pipeline_ok {
		vk.DestroyPipelineLayout(VULKAN_STATE.device, layout, nil)
		return nil
	}

	entry := new(Vulkan_Pipeline)
	entry^ = Vulkan_Pipeline {
		pipeline       = pipeline,
		layout         = layout,
		stages         = {.Compute},
		compute_shader = d.compute_shader,
	}

	sync.mutex_lock(&VULKAN_PIPELINE_MUTEX)
	// A sibling worker may have built the same key while this one compiled.
	if existing, found := VULKAN_PIPELINE_MAP[key]; found && existing != nil {
		sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)
		vulkan_destroy_pipeline_native(entry)
		free(entry)
		return rawptr(existing)
	}
	entry.handle = Pipeline_Handle(VULKAN_PIPELINE_NEXT_ID)
	VULKAN_PIPELINE_NEXT_ID += 1
	VULKAN_PIPELINE_MAP[key] = entry
	PIPELINE_AUDIT.compute_built += 1
	PIPELINE_AUDIT.active_compute += 1
	pipeline_audit_note_shader(1 << 4)
	sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)

	log.infof(
		"[BF_GPU/Vulkan] compute pipeline %q built (handle=%d)",
		d.name,
		u64(entry.handle),
	)
	return rawptr(entry)
}

vulkan_build_compute_pipeline :: proc(
	d: ^Compute_Pipeline_Description,
	layout: vk.PipelineLayout,
	stage: ^vk.PipelineShaderStageCreateInfo,
) -> (
	vk.Pipeline,
	bool,
) {
	pipeline_flags: vk.PipelineCreateFlags
	if vulkan_descriptor_backend() == .Buffer do pipeline_flags += {.DESCRIPTOR_BUFFER_EXT}

	create_info := vk.ComputePipelineCreateInfo {
		sType              = .COMPUTE_PIPELINE_CREATE_INFO,
		flags              = pipeline_flags,
		stage              = stage^,
		layout             = layout,
		basePipelineHandle = {},
		basePipelineIndex  = -1,
	}

	cache := vulkan_pipeline_cache_get()
	pipeline: vk.Pipeline
	result := vk.CreateComputePipelines(
		VULKAN_STATE.device,
		cache,
		1,
		&create_info,
		nil,
		&pipeline,
	)
	if result != .SUCCESS {
		log.errorf(
			"[BF_GPU/Vulkan] vkCreateComputePipelines failed for %q: %v",
			d.name,
			result,
		)
		return {}, false
	}
	return pipeline, true
}

// Backend hook + destruction.

// vulkan_backend_create_pipeline_impl dispatches on the descriptor header tag
// to the graphics or compute builder.
vulkan_backend_create_pipeline_impl :: proc(shader: rawptr, descriptor: rawptr) -> rawptr {
	// The renderer's pipeline_descriptors struct is a tagged union of
	// (graphics_descriptor, compute_descriptor) followed by a tag.
	// We read the tag through the descriptor pointer rather than
	// from `shader`; shader is the legacy single-shader input that
	// the existing GPU_Backend surface accepts.
	if descriptor == nil do return nil
	desc_tag := vulkan_pipeline_descriptor_tag(descriptor)
	switch desc_tag {
	case .Graphics:
		gd := vulkan_pipeline_descriptor_graphics(descriptor)
		if gd == nil {
			log.error("[BF_GPU/Vulkan] create_pipeline: graphics descriptor is nil")
			return nil
		}
		// The legacy single-shader argument supplies the fragment
		// shader for callers that pass only one. The descriptor's
		// fragment_shader field takes precedence when non-nil.
		if gd.fragment_shader == nil && shader != nil &&
		   vulkan_shader_stage(shader) == .Fragment {
			gd.fragment_shader = shader
		}
		return vulkan_create_graphics_pipeline(gd)
	case .Compute:
		cd := vulkan_pipeline_descriptor_compute(descriptor)
		if cd == nil {
			log.error("[BF_GPU/Vulkan] create_pipeline: compute descriptor is nil")
			return nil
		}
		if cd.compute_shader == nil && shader != nil &&
		   vulkan_shader_stage(shader) == .Compute {
			cd.compute_shader = shader
		}
		return vulkan_create_compute_pipeline(cd)
	}
	log.error("[BF_GPU/Vulkan] create_pipeline: unknown descriptor tag")
	return nil
}

// vulkan_backend_destroy_pipeline_impl tears down the VkPipeline +
// VkPipelineLayout and drops the cache slot. Shader modules are owned by the
// caller and are not destroyed here.
vulkan_backend_destroy_pipeline_impl :: proc(p: rawptr) {
	if p == nil do return
	entry := cast(^Vulkan_Pipeline)p

	// The map is keyed by descriptor hash, so walk it to find this entry.
	removed_key: u64
	removed := false
	sync.mutex_lock(&VULKAN_PIPELINE_MUTEX)
	for k, v in VULKAN_PIPELINE_MAP {
		if v == entry {
			removed_key = k
			removed = true
			break
		}
	}
	if removed {
		delete_key(&VULKAN_PIPELINE_MAP, removed_key)
		PIPELINE_AUDIT.destroyed += 1
		if .Compute in entry.stages {
			if PIPELINE_AUDIT.active_compute > 0 do PIPELINE_AUDIT.active_compute -= 1
		} else if PIPELINE_AUDIT.active_graphics > 0 {
			PIPELINE_AUDIT.active_graphics -= 1
		}
	}
	sync.mutex_unlock(&VULKAN_PIPELINE_MUTEX)

	if VULKAN_STATE.device != nil {
		vulkan_destroy_pipeline_native(entry)
	}
	free(entry)
}

// vulkan_pipeline_map_clear empties the map and destroys every entry after the
// device is idle.
vulkan_pipeline_map_clear :: proc() {
	for _, entry in VULKAN_PIPELINE_MAP {
		if entry == nil do continue
		if VULKAN_STATE.device != nil {
			vulkan_destroy_pipeline_native(entry)
		}
		free(entry)
	}
	clear(&VULKAN_PIPELINE_MAP)
	VULKAN_PIPELINE_NEXT_ID = 1
	pipeline_audit_reset()
}

// vulkan_destroy_pipeline_native releases the VkPipeline + layout handles.
@(private)
vulkan_destroy_pipeline_native :: proc(entry: ^Vulkan_Pipeline) {
	if entry.pipeline != {} {
		vk.DestroyPipeline(VULKAN_STATE.device, entry.pipeline, nil)
	}
	if entry.layout != {} {
		vk.DestroyPipelineLayout(VULKAN_STATE.device, entry.layout, nil)
	}
}

// Pipeline lookup helpers.

// vulkan_pipeline_handle returns the pipeline's identity handle.
vulkan_pipeline_handle :: proc(p: rawptr) -> Pipeline_Handle {
	if p == nil do return PIPELINE_HANDLE_INVALID
	entry := cast(^Vulkan_Pipeline)p
	return entry.handle
}

// vulkan_pipeline_vk returns the VkPipeline + VkPipelineLayout pair for
// binding; (zero, zero) when p is nil.
vulkan_pipeline_vk :: proc(p: rawptr) -> (vk.Pipeline, vk.PipelineLayout) {
	if p == nil do return {}, {}
	entry := cast(^Vulkan_Pipeline)p
	return entry.pipeline, entry.layout
}

vulkan_pipeline_map_len :: proc() -> int {
	if VULKAN_PIPELINE_MAP == nil do return 0
	return len(VULKAN_PIPELINE_MAP)
}

// Descriptor tagging.
//
// The create_pipeline contract is (shader, descriptor) -> rawptr. Because the
// descriptor can be graphics or compute, the pointer embeds a small header the
// backend reads to dispatch to the right builder.

Pipeline_Descriptor_Tag :: enum u8 {
	Graphics,
	Compute,
}

Pipeline_Descriptor_Header :: struct {
	tag:    Pipeline_Descriptor_Tag,
	// Total byte length of the descriptor block (including this header), so
	// vulkan_free_pipeline_descriptor can recover the slice without a side table.
	total_size: int,
}

vulkan_pipeline_descriptor_tag :: proc(descriptor: rawptr) -> Pipeline_Descriptor_Tag {
	header := cast(^Pipeline_Descriptor_Header)descriptor
	return header.tag
}

vulkan_pipeline_descriptor_graphics :: proc(descriptor: rawptr) -> ^Graphics_Pipeline_Description {
	header := cast(^Pipeline_Descriptor_Header)descriptor
	if header.tag != .Graphics do return nil
	ptr := cast(rawptr)(cast(uintptr)descriptor + size_of(Pipeline_Descriptor_Header))
	return cast(^Graphics_Pipeline_Description)ptr
}

vulkan_pipeline_descriptor_compute :: proc(descriptor: rawptr) -> ^Compute_Pipeline_Description {
	header := cast(^Pipeline_Descriptor_Header)descriptor
	if header.tag != .Compute do return nil
	ptr := cast(rawptr)(cast(uintptr)descriptor + size_of(Pipeline_Descriptor_Header))
	return cast(^Compute_Pipeline_Description)ptr
}

// vulkan_make_pipeline_descriptor copies a typed descriptor behind a header.
// The returned block must be freed with vulkan_free_pipeline_descriptor.
vulkan_make_graphics_descriptor :: proc(d: Graphics_Pipeline_Description) -> rawptr {
	// copy `d` into a local so the address-of expression is valid.
	local := d
	return vulkan_make_pipeline_descriptor(.Graphics, &local, size_of(Graphics_Pipeline_Description))
}

vulkan_make_compute_descriptor :: proc(d: Compute_Pipeline_Description) -> rawptr {
	local := d
	return vulkan_make_pipeline_descriptor(.Compute, &local, size_of(Compute_Pipeline_Description))
}

vulkan_make_pipeline_descriptor :: proc(
	tag: Pipeline_Descriptor_Tag,
	payload: rawptr,
	payload_size: int,
) -> rawptr {
	total_size := size_of(Pipeline_Descriptor_Header) + payload_size
	block := make([]byte, total_size)
	header := cast(^Pipeline_Descriptor_Header)raw_data(block)
	header.tag = tag
	header.total_size = total_size
	payload_dst := rawptr(uintptr(raw_data(block)) + size_of(Pipeline_Descriptor_Header))
	mem.copy(payload_dst, payload, payload_size)
	return raw_data(block)
}

// vulkan_free_pipeline_descriptor releases a wrapper from
// vulkan_make_pipeline_descriptor. Safe to pass nil; the size is in the header.
vulkan_free_pipeline_descriptor :: proc(descriptor: rawptr) {
	if descriptor == nil do return
	header := cast(^Pipeline_Descriptor_Header)descriptor
	total := header.total_size
	if total <= 0 {
		// Unknown / already freed; nothing to do.
		return
	}
	block := ([^]byte)(descriptor)[:total]
	delete(block)
}