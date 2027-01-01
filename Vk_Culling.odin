// GPU-driven geometry culling chain and Forward+ light culling. Passes read the
// Gpu_Frame_Global_Context SSBO via push-constant buffer_reference and bind set 2
// (binding 0 = Hi-Z pyramid); visibility stays GPU-side.

package BF_GPU

import "core:log"
import "core:mem"
import "core:os"
import "core:strconv"
import "core:strings"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

Culling_Pass :: enum u8 {
	Reset       = 0,
	StaticChunk = 1,
	StaticModel = 2,
	Mesh        = 3,
	Model       = 4, // chunkless: direct transform->model culling
	MortonChunk = 5, // GPU-built Morton chunks -> visible list
	MortonModel = 6, // per visible Morton chunk -> indirect draws
	COUNT       = 7,
}

Culling_Pipeline_Entry :: struct {
	pass:     Culling_Pass,
	pipeline: rawptr,
	shader:   rawptr,
	name:     string,
}

Vulkan_Culling_State :: struct {
	pipelines:      [Culling_Pass.COUNT]Culling_Pipeline_Entry,
	// 1x1 R32_SFLOAT placeholder at set 2 binding 0 so dispatches always have a
	// valid sampler; a real pyramid replaces it per frame.
	hiz_image:      vk.Image,
	hiz_image_view: vk.ImageView,
	hiz_sampler:    vk.Sampler,
	hiz_allocation: vma.Allocation,
	hiz_handle:     Gpu_Image_Handle,
	hiz_initialized: bool,
	// Terrain-as-occludee compaction (own push constant, shared per-pass layout).
	terrain_hzb_pipeline: rawptr,
	terrain_hzb_shader:   rawptr,
	// Terrain chunk cull / LOD selection from ctx.cullCameraEntity.
	terrain_cull_pipeline: rawptr,
	terrain_cull_shader:   rawptr,
	// GPU CDLOD leaf builder; emits Terrain_Cull_Chunk descriptors.
	terrain_build_pipeline: rawptr,
	terrain_build_shader:   rawptr,
	initialized:    bool,
}

@(private)
VULKAN_CULLING_STATE: Vulkan_Culling_State

// BF_GPU_NO_CHUNKS forces the chunkless path; Morton must respect it too.
@(private)
CULLING_NO_CHUNKS_READ: bool
@(private)
CULLING_NO_CHUNKS: bool

vulkan_culling_no_chunks :: proc() -> bool {
	if !CULLING_NO_CHUNKS_READ {
		CULLING_NO_CHUNKS_READ = true
		CULLING_NO_CHUNKS = len(os.get_env_alloc("BF_GPU_NO_CHUNKS", context.temp_allocator)) > 0
	}
	return CULLING_NO_CHUNKS
}

@(private)
CULLING_SHADER_PATHS := [Culling_Pass.COUNT]string {
	0 = "Passes/Culling/Geometry/GeometryCullingCommandReset.comp",
	1 = "Passes/Culling/Geometry/GeometryStaticChunkCulling.comp",
	2 = "Passes/Culling/Geometry/GeometryStaticModelCulling.comp",
	3 = "Passes/Culling/Geometry/GeometryMeshCulling.comp",
	4 = "Passes/Culling/Geometry/GeometryModelCulling.comp",
	5 = "Passes/Culling/Geometry/GeometryMortonChunkCulling.comp",
	6 = "Passes/Culling/Geometry/GeometryMortonModelCulling.comp",
}

// Fallback local_size_x; the GPU profile supplies the real size via specialization.
CULLING_WORKGROUP_SIZE :: 32

// Terrain-as-occludee compaction shader (own push-constant block).
TERRAIN_HZB_SHADER :: "Passes/Terrain/TerrainHzbCulling.comp"

// Terrain chunk cull / LOD selection shader.
TERRAIN_CULL_SHADER :: "Passes/Terrain/TerrainCull.comp"

// GPU CDLOD leaf builder shader.
TERRAIN_BUILD_SHADER :: "Passes/Terrain/TerrainBuild.comp"

// Compiles the seven culling shaders, builds compute pipelines against the
// per-pass layout, and creates the placeholder Hi-Z image. Called from
// vulkan_init, so the guard checks the device handle, not BF_GPU_STATE.vulkan.initialized.
vulkan_culling_init :: proc() -> bool {
	if VULKAN_CULLING_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] culling_init called twice; ignoring")
		return true
	}
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] culling_init before Vulkan device creation")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] culling_init before descriptor model init")
		return false
	}

	if !vulkan_culling_create_hiz_placeholder() {
		log.error("[BF_GPU/Vulkan] HiZ placeholder creation failed")
		vulkan_culling_shutdown()
		return false
	}
	if !vulkan_culling_build_pipelines() {
		log.error("[BF_GPU/Vulkan] culling pipeline creation failed")
		vulkan_culling_shutdown()
		return false
	}

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_update_per_pass_depth_pyramid(
			i,
			VULKAN_CULLING_STATE.hiz_image_view,
			.SHADER_READ_ONLY_OPTIMAL,
			VULKAN_CULLING_STATE.hiz_sampler,
		)
	}

	VULKAN_CULLING_STATE.initialized = true
	log.info("[BF_GPU/Vulkan] GPU culling pipeline initialized (7 compute shaders)")
	return true
}

vulkan_culling_shutdown :: proc() {
	if !VULKAN_CULLING_STATE.initialized do return

	for i in 0 ..< int(Culling_Pass.COUNT) {
		entry := &VULKAN_CULLING_STATE.pipelines[i]
		if entry.pipeline != nil {
			vulkan_backend_destroy_pipeline_impl(entry.pipeline)
			entry.pipeline = nil
		}
		if entry.shader != nil {
			vulkan_backend_destroy_shader_impl(entry.shader)
			entry.shader = nil
		}
		entry.name = ""
	}

	vulkan_culling_destroy_hiz_placeholder()

	if VULKAN_CULLING_STATE.terrain_hzb_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(VULKAN_CULLING_STATE.terrain_hzb_pipeline)
		VULKAN_CULLING_STATE.terrain_hzb_pipeline = nil
	}
	if VULKAN_CULLING_STATE.terrain_hzb_shader != nil {
		vulkan_backend_destroy_shader_impl(VULKAN_CULLING_STATE.terrain_hzb_shader)
		VULKAN_CULLING_STATE.terrain_hzb_shader = nil
	}

	if VULKAN_CULLING_STATE.terrain_cull_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(VULKAN_CULLING_STATE.terrain_cull_pipeline)
		VULKAN_CULLING_STATE.terrain_cull_pipeline = nil
	}
	if VULKAN_CULLING_STATE.terrain_cull_shader != nil {
		vulkan_backend_destroy_shader_impl(VULKAN_CULLING_STATE.terrain_cull_shader)
		VULKAN_CULLING_STATE.terrain_cull_shader = nil
	}
	if VULKAN_CULLING_STATE.terrain_build_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(VULKAN_CULLING_STATE.terrain_build_pipeline)
		VULKAN_CULLING_STATE.terrain_build_pipeline = nil
	}
	if VULKAN_CULLING_STATE.terrain_build_shader != nil {
		vulkan_backend_destroy_shader_impl(VULKAN_CULLING_STATE.terrain_build_shader)
		VULKAN_CULLING_STATE.terrain_build_shader = nil
	}

	VULKAN_CULLING_STATE.initialized = false
}

vulkan_culling_initialized :: proc() -> bool {
	return VULKAN_CULLING_STATE.initialized
}

@(private)
vulkan_culling_build_pipelines :: proc() -> bool {
	// Set indices are absolute: shaders declare `set = 2`, so the layout includes
	// sets 0, 1, and 2 even though culling only reads set 2.
	set_layouts := vulkan_descriptor_pipeline_layouts()[:]
	push_constant_size := u32(size_of(PC_ModelMeshCulling))

	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	workgroup_entry := [1]vk.SpecializationMapEntry {
		{constantID = COMPUTE_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
	}

	shaders: [Culling_Pass.COUNT]rawptr
	descs:   [Culling_Pass.COUNT]Compute_Pipeline_Description
	results: [Culling_Pass.COUNT]rawptr

	for pass in Culling_Pass {
		if pass == .COUNT do break
		path := CULLING_SHADER_PATHS[pass]
		cpath := strings.clone_to_cstring(path, context.temp_allocator)

		shader := vulkan_backend_compile_shader_impl(cpath, "compute")
		if shader == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to compile shader %s", path)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		shaders[pass] = shader
		descs[pass] = Compute_Pipeline_Description {
			name                   = path,
			compute_shader         = shader,
			push_constant_size     = push_constant_size,
			descriptor_set_layouts = set_layouts,
			specialization_entries = workgroup_entry[:],
			specialization_data    = rawptr(&workgroup),
			specialization_size    = size_of(u32),
		}
	}

	shared := Parallel_Build_Shared {
		compute    = descs[:],
		results    = results[:],
	}
	parallel_build_run(&shared)

	for pass in Culling_Pass {
		if pass == .COUNT do break
		if results[pass] == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to build pipeline for %s", CULLING_SHADER_PATHS[pass])
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
	}

	// Terrain-as-occludee compaction: same per-pass Hi-Z set, own larger push-constant block.
	{
		cpath := strings.clone_to_cstring(TERRAIN_HZB_SHADER, context.temp_allocator)
		shader := vulkan_backend_compile_shader_impl(cpath, "compute")
		if shader == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to compile %s", TERRAIN_HZB_SHADER)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		terrain_desc := [1]Compute_Pipeline_Description {
			{
				name                   = TERRAIN_HZB_SHADER,
				compute_shader         = shader,
				push_constant_size     = u32(size_of(u64)), // scratch param pointer
				descriptor_set_layouts = set_layouts,
				specialization_entries = workgroup_entry[:],
				specialization_data    = rawptr(&workgroup),
				specialization_size    = size_of(u32),
			},
		}
		terrain_results := [1]rawptr{nil}
		terrain_shared := Parallel_Build_Shared {
			compute    = terrain_desc[:],
			results    = terrain_results[:],
		}
		parallel_build_run(&terrain_shared)
		if terrain_results[0] == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to build %s", TERRAIN_HZB_SHADER)
			vulkan_backend_destroy_shader_impl(shader)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		VULKAN_CULLING_STATE.terrain_hzb_pipeline = terrain_results[0]
		VULKAN_CULLING_STATE.terrain_hzb_shader = shader
	}

	// GPU CDLOD leaf builder: all inputs are push-constant buffer addresses; the
	// per-pass layout is kept for consistency.
	{
		cpath := strings.clone_to_cstring(TERRAIN_BUILD_SHADER, context.temp_allocator)
		shader := vulkan_backend_compile_shader_impl(cpath, "compute")
		if shader == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to compile %s", TERRAIN_BUILD_SHADER)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		build_desc := [1]Compute_Pipeline_Description {
			{
				name                   = TERRAIN_BUILD_SHADER,
				compute_shader         = shader,
				push_constant_size     = u32(size_of(u64)), // scratch param pointer
				descriptor_set_layouts = set_layouts,
				specialization_entries = workgroup_entry[:],
				specialization_data    = rawptr(&workgroup),
				specialization_size    = size_of(u32),
			},
		}
		build_results := [1]rawptr{nil}
		build_shared := Parallel_Build_Shared {
			compute    = build_desc[:],
			results    = build_results[:],
		}
		parallel_build_run(&build_shared)
		if build_results[0] == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to build %s", TERRAIN_BUILD_SHADER)
			vulkan_backend_destroy_shader_impl(shader)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		VULKAN_CULLING_STATE.terrain_build_pipeline = build_results[0]
		VULKAN_CULLING_STATE.terrain_build_shader = shader
	}

	// Terrain chunk cull / LOD selection: same per-pass set, own larger push-constant block.
	{
		cpath := strings.clone_to_cstring(TERRAIN_CULL_SHADER, context.temp_allocator)
		shader := vulkan_backend_compile_shader_impl(cpath, "compute")
		if shader == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to compile %s", TERRAIN_CULL_SHADER)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		cull_desc := [1]Compute_Pipeline_Description {
			{
				name                   = TERRAIN_CULL_SHADER,
				compute_shader         = shader,
				push_constant_size     = u32(size_of(u64)), // scratch param pointer
				descriptor_set_layouts = set_layouts,
				specialization_entries = workgroup_entry[:],
				specialization_data    = rawptr(&workgroup),
				specialization_size    = size_of(u32),
			},
		}
		cull_results := [1]rawptr{nil}
		cull_shared := Parallel_Build_Shared {
			compute    = cull_desc[:],
			results    = cull_results[:],
		}
		parallel_build_run(&cull_shared)
		if cull_results[0] == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to build %s", TERRAIN_CULL_SHADER)
			vulkan_backend_destroy_shader_impl(shader)
			vulkan_culling_build_cleanup(shaders[:], results[:])
			return false
		}
		VULKAN_CULLING_STATE.terrain_cull_pipeline = cull_results[0]
		VULKAN_CULLING_STATE.terrain_cull_shader = shader
	}

	// Store the batch only after every pipeline built, so a failure cannot leave
	// state pointing at freed handles.
	for pass in Culling_Pass {
		if pass == .COUNT do break
		VULKAN_CULLING_STATE.pipelines[pass] = Culling_Pipeline_Entry {
			pass     = pass,
			pipeline = results[pass],
			shader   = shaders[pass],
			name     = CULLING_SHADER_PATHS[pass],
		}
	}

	return true
}

// Releases the partial batch after a failed parallel build (not yet stored in state).
@(private)
vulkan_culling_build_cleanup :: proc(shaders: []rawptr, pipelines: []rawptr) {
	for i in 0 ..< len(pipelines) {
		if pipelines[i] != nil do vulkan_backend_destroy_pipeline_impl(pipelines[i])
	}
	for i in 0 ..< len(shaders) {
		if shaders[i] != nil do vulkan_backend_destroy_shader_impl(shaders[i])
	}
}

@(private)
vulkan_culling_create_hiz_placeholder :: proc() -> bool {
	// Use the handle-registering backend path so view validation and VMA-tracked
	// destruction can resolve the image.
	desc := image_description_default(
		.R32_Sfloat,
		{width = 1, height = 1},
		{.Sampled, .Transfer_Dst},
	)
	desc.name = "Culling.HiZPlaceholder"
	img_handle := vulkan_backend_create_image(desc)
	if img_handle == Gpu_Image_Handle(0) {
		log.error("[BF_GPU/Vulkan] culling: failed to create HiZ placeholder image")
		return false
	}
	img_entry, img_ok := VULKAN_IMAGE_MAP[img_handle]
	if !img_ok || img_entry == nil {
		log.error("[BF_GPU/Vulkan] culling: HiZ placeholder image not registered")
		return false
	}
	VULKAN_CULLING_STATE.hiz_image      = img_entry.image
	VULKAN_CULLING_STATE.hiz_allocation = img_entry.allocation
	VULKAN_CULLING_STATE.hiz_handle     = img_handle

	img_desc := Image_View_Description {
		image       = img_handle,
		kind        = .View_2D,
		format      = .R32_Sfloat,
		base_mip    = 0,
		mip_count   = 1,
		base_layer  = 0,
		layer_count = 1,
	}
	view, view_ok := vulkan_create_image_view_for_image(img_entry, img_desc)
	if !view_ok || view == {} {
		log.error("[BF_GPU/Vulkan] culling: failed to create HiZ placeholder image view")
		return false
	}
	VULKAN_CULLING_STATE.hiz_image_view = view

	sampler, sampler_ok := vulkan_create_sampler(sampler_description_default())
	if !sampler_ok || sampler == {} {
		log.error("[BF_GPU/Vulkan] culling: failed to create HiZ placeholder sampler")
		return false
	}
	VULKAN_CULLING_STATE.hiz_sampler = sampler

	// Route through GENERAL: direct UNDEFINED -> read-only is a discarding layout change.
	if !vulkan_culling_init_hiz_layout() {
		log.warn("[BF_GPU/Vulkan] culling: HiZ placeholder layout transition failed")
	}

	VULKAN_CULLING_STATE.hiz_initialized = true
	return true
}

@(private)
vulkan_culling_init_hiz_layout :: proc() -> bool {
	if VULKAN_CULLING_STATE.hiz_image == {} do return false

	cmd := vulkan_culling_acquire_one_shot_command_buffer()
	if cmd == {} do return false
	defer vulkan_culling_release_one_shot_command_buffer(cmd)

	vulkan_image_barrier(
		cmd,
		VULKAN_CULLING_STATE.hiz_image,
		{.TOP_OF_PIPE},
		{},
		{.COMPUTE_SHADER, .FRAGMENT_SHADER},
		{.SHADER_READ},
		.UNDEFINED,
		.GENERAL,
	)

	// Second step: GENERAL -> SHADER_READ_ONLY_OPTIMAL, the layout descriptors declare.
	vulkan_image_barrier(
		cmd,
		VULKAN_CULLING_STATE.hiz_image,
		{.COMPUTE_SHADER, .FRAGMENT_SHADER},
		{.SHADER_READ},
		{.COMPUTE_SHADER, .FRAGMENT_SHADER},
		{.SHADER_READ},
		.GENERAL,
		.SHADER_READ_ONLY_OPTIMAL,
	)
	return true
}

@(private)
vulkan_culling_destroy_hiz_placeholder :: proc() {
	state := &VULKAN_CULLING_STATE
	if state.hiz_sampler != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroySampler(BF_GPU_STATE.vulkan.device, state.hiz_sampler, nil)
	}
	if state.hiz_image_view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, state.hiz_image_view, nil)
	}
	if state.hiz_handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(state.hiz_handle)
	}
	state.hiz_image = {}
	state.hiz_image_view = {}
	state.hiz_sampler = {}
	state.hiz_allocation = nil
	state.hiz_handle = Gpu_Image_Handle(0)
	state.hiz_initialized = false
}

// Reports whether the direct model pass must own the dynamic subset because
// chunks own statics and Morton cannot cover it. Otherwise dynamics never draw.
culling_dynamic_fallback :: proc(morton_active: bool, chunk_count, dynamic_count: u32) -> bool {
	return !morton_active && chunk_count > 0 && dynamic_count > 0
}

// Temporal (N-1) culling: when the resident previous-frame pyramid was built
// from a near viewpoint, the prepass may cull conservatively against it, cutting
// prepass raster work. The shade cull refines against this frame's fresh pyramid,
// so a temporal omission only drops a potential occluder (more overdraw, never a
// missing visible object). Set once per frame from render_upload_frame_step.
@(private)
TEMPORAL_CULL_VALID: bool

// Whether this frame's depth-prepass cull may sample the previous-frame pyramid.
// False on camera cuts, when Hi-Z is off, and while CullingBounds is frozen.
renderer_temporal_cull_valid :: proc() -> bool {
	return TEMPORAL_CULL_VALID
}

renderer_set_temporal_cull_valid :: proc(valid: bool) {
	TEMPORAL_CULL_VALID = valid
}

// BF_GPU_TEMPORAL_CULL=0 disables the temporal prepass overlap cull (default on).
@(private)
TEMPORAL_CULL_READ: bool
@(private)
TEMPORAL_CULL_ENABLED: bool

// Only an explicit "0" disables temporal culling; unset or any other value keeps it on.
temporal_cull_parse :: proc(value: string) -> bool {
	return value != "0"
}

temporal_cull_env_enabled :: proc() -> bool {
	if !TEMPORAL_CULL_READ {
		TEMPORAL_CULL_READ = true
		value := os.get_env_alloc("BF_GPU_TEMPORAL_CULL", context.temp_allocator)
		TEMPORAL_CULL_ENABLED = temporal_cull_parse(value)
	}
	return TEMPORAL_CULL_ENABLED
}

// Chooses the occlusion test for one culling dispatch.
//   0 = this frame's fresh pyramid (tight test, shade pass)
//   1 = occlusion off (prepass before any usable pyramid exists)
//   2 = conservative stale-pyramid test (fallback shade, or temporal prepass)
// `disable_occlusion` marks the prepass cull; `temporal` says a matched previous
// pyramid is available for it; `fresh_pyramid` says the shade pass has one.
culling_occlusion_mode :: proc(disable_occlusion, temporal, fresh_pyramid: bool) -> u32 {
	if disable_occlusion {
		return temporal ? 2 : 1
	}
	return fresh_pyramid ? 0 : 2
}

// Issues the reset + culling dispatches: reset, static chunk/model, Morton or
// direct model, mesh, then terrain. Zero counts early-out without dispatch.
vulkan_record_culling_passes :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	// Depth-prepass mode: frustum + LOD, producing the prepass list. A matched
	// previous-frame pyramid enables conservative temporal occlusion; otherwise
	// occlusion is off. The shade pass re-runs against the fresh pyramid.
	disable_occlusion: bool = false,
) -> bool {
	if cmd_buffer == nil do return false
	if !VULKAN_CULLING_STATE.initialized do return true // no-op, but not an error
	if frame == nil || gpu == nil do return false

	if gpu.cpu_visibility {
		// CPU bridge owns geometry indirect buffers; still GPU-cull terrain so the
		// heightfield draws. Prepass fills the prepass output set, else shade set.
		_ = terrain_mesh_record_gpu_cull(cmd_buffer, frame, gpu, disable_occlusion)
		return true
	}

	chunk_count := gpu.frame_static_chunk_count
	if vulkan_culling_no_chunks() {
		chunk_count = 0
	}
	model_count := gpu.frame_model_count
	morton_active := vulkan_morton_active()
	dynamic_fallback := culling_dynamic_fallback(morton_active, chunk_count, vulkan_morton_cluster_count())
	// Static/dynamic split: BF_ECS chunks emit only statics; Morton or direct
	// model pass emits only dynamics. A chunkless scene has no chunk owner.
	dynamic_split := (morton_active || dynamic_fallback) && chunk_count > 0

	// BF_GPU_FORCE_LOD0 pins the GPU selector to LOD0 for CPU/GPU comparison.
	lod_count := lod_select_threshold_count(gpu.settings.lod_count)
	if force_lod0_enabled() do lod_count = 1

	// Off during prepass; aggressive when the depth prepass rebuilt this frame's
	// pyramid; conservative when the fallback reads an old pyramid. While frozen
	// the pinned pyramid came from the same camera, so the tight test still applies.
	frozen := renderer_get_culling_debug_frozen()
	fresh_pyramid := vulkan_traditional_hzb_prepass_available()
	// The prepass depth is loaded by the traditional pass. When the prepass cull
	// samples the matched previous-frame pyramid it can omit a visible caster
	// from the prepass depth; the traditional pass then has to fall back to the
	// LEQUAL + depth-write pipeline, which disables early-Z for the heavy opaque
	// shader. A fresh prepass is cheap, so keep it frustum-only (a superset of
	// the shade list) and let shading use the EQUAL no-depth early-Z path.
	temporal := renderer_temporal_cull_valid() && !fresh_pyramid
	occlusion_mode := culling_occlusion_mode(disable_occlusion, temporal, fresh_pyramid)

	static_model_workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	static_model_splits := max(
		(gpu.frame_static_chunk_max_entities + static_model_workgroup - 1) / static_model_workgroup,
		1,
	)
	pc := PC_ModelMeshCulling {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		lod_count                        = lod_count,
		lod_bias                         = gpu.settings.lod_bias,
		dynamic_split                    = dynamic_split ? 1 : 0,
		active_command_buffer_addr       = frame.buffers[Gpu_Buffer_Kind.Global_Draw_Group].device_addr,
		active_command_count             = u32(len(gpu.draw_groups.table)),
		occlusion_mode                   = occlusion_mode,
		static_model_splits              = static_model_splits,
	}
	pc_bytes := transmute([^]u8)&pc
	pc_size := u32(size_of(PC_ModelMeshCulling))

	fid := int(BF_GPU_STATE.vulkan.frame_index)

	// 1. Reset indirect commands: must run even with zero visible objects so a stale
	//    count from the previous frame cannot leak through.
	if !vulkan_culling_dispatch_reset(cmd_buffer, pc_bytes, pc_size, fid) {
		return false
	}
	culling_stage_barrier(cmd_buffer, frame)

	// 2. BF_ECS chunk path: static chunk -> static model (statics only).
	if chunk_count > 0 {
		if !vulkan_culling_dispatch_static_chunk(cmd_buffer, chunk_count, pc_bytes, pc_size, fid) {
			return false
		}
		culling_stage_barrier(cmd_buffer, frame)

		if model_count > 0 {
			if !vulkan_culling_dispatch_static_model(cmd_buffer, pc_bytes, pc_size, fid, static_model_splits) {
				return false
			}
			culling_stage_barrier(cmd_buffer, frame)
		}
	}

	// 3. GPU-built Morton chunks: the sort/builder chain ran immediately before.
	//    The model dispatch is bounded by chunk count; the shader guards on visible count.
	if morton_active {
		if !vulkan_culling_dispatch_morton_chunk(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		culling_stage_barrier(cmd_buffer, frame)
		if !vulkan_culling_dispatch_morton_model(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		culling_stage_barrier(cmd_buffer, frame)
	} else if dynamic_fallback && model_count > 0 {
		// No Morton coverage for dynamics: walk them directly. The shader skips statics.
		if !vulkan_culling_dispatch_model(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		culling_stage_barrier(cmd_buffer, frame)
	} else if chunk_count == 0 && model_count > 0 {
		// Chunkless, non-Morton scene: build the visible-model list from the link table.
		if !vulkan_culling_dispatch_model(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		culling_stage_barrier(cmd_buffer, frame)
	}

	// 4. Mesh culling. Reads the visible-model list written above.
	if model_count > 0 {
		if !vulkan_culling_dispatch_mesh(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		culling_stage_barrier(cmd_buffer, frame)
	}

	// 5. Terrain: build the candidate list on GPU after the reset so counters
	//    survive. The builder is frustum-only and the prepass must draw the whole
	//    set: temporal overlap culling would reject a visible chunk, the prepass
	//    would omit it from the pyramid, and the shade pass would confirm the false
	//    rejection (a one-frame hole under camera motion). Terrain-as-occludee
	//    therefore compacts only the shade pass, against this frame's pyramid.
	_ = terrain_mesh_record_gpu_cull(cmd_buffer, frame, gpu, disable_occlusion)
	if !disable_occlusion {
		_ = terrain_mesh_record_hzb_cull(cmd_buffer, frame)
	}

	return true
}

// Binds a culling pass, publishes the push constant and dispatches `groups` workgroups.
@(private)
vulkan_culling_dispatch :: proc(
	cmd_buffer: vk.CommandBuffer,
	pass: Culling_Pass,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
	groups: u32,
) -> bool {
	entry := &VULKAN_CULLING_STATE.pipelines[pass]
	if entry.pipeline == nil do return true

	pipeline, layout := vulkan_pipeline_vk(entry.pipeline)
	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, frame_index, true)
	vk.CmdPushConstants(cmd_buffer, layout, {.COMPUTE}, 0, pc_size, pc_bytes)
	if groups > 0 do vk.CmdDispatch(cmd_buffer, groups, 1, 1)
	return true
}

// Runs the terrain-as-occludee compaction dispatch against set 2.
@(private)
vulkan_culling_dispatch_terrain_hzb :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc: ^PC_Terrain_HZB,
	frame_index: int,
	groups: u32,
) -> bool {
	pipeline_ptr := VULKAN_CULLING_STATE.terrain_hzb_pipeline
	if pipeline_ptr == nil do return false
	pipeline, layout := vulkan_pipeline_vk(pipeline_ptr)
	if pipeline == {} || layout == {} do return false
	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, frame_index, true)
	if !vulkan_push_scratch_params(cmd_buffer, layout, {.COMPUTE}, pc, size_of(PC_Terrain_HZB)) {
		return false
	}
	if groups > 0 do vk.CmdDispatch(cmd_buffer, groups, 1, 1)
	return true
}

// Runs one TerrainBuild.comp level dispatch (push constants only).
@(private)
vulkan_culling_dispatch_terrain_build :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc: ^PC_Terrain_Build,
	frame_index: int,
	groups: u32,
) -> bool {
	pipeline_ptr := VULKAN_CULLING_STATE.terrain_build_pipeline
	if pipeline_ptr == nil do return false
	pipeline, layout := vulkan_pipeline_vk(pipeline_ptr)
	if pipeline == {} || layout == {} do return false
	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, frame_index, true)
	if !vulkan_push_scratch_params(cmd_buffer, layout, {.COMPUTE}, pc, size_of(PC_Terrain_Build)) {
		return false
	}
	if groups > 0 do vk.CmdDispatch(cmd_buffer, groups, 1, 1)
	return true
}
@(private)
vulkan_culling_dispatch_terrain_cull :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc: ^PC_Terrain_Cull,
	frame_index: int,
	groups: u32,
) -> bool {
	pipeline_ptr := VULKAN_CULLING_STATE.terrain_cull_pipeline
	if pipeline_ptr == nil do return false
	pipeline, layout := vulkan_pipeline_vk(pipeline_ptr)
	if pipeline == {} || layout == {} do return false
	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, frame_index, true)
	if !vulkan_push_scratch_params(cmd_buffer, layout, {.COMPUTE}, pc, size_of(PC_Terrain_Cull)) {
		return false
	}
	if groups > 0 do vk.CmdDispatch(cmd_buffer, groups, 1, 1)
	return true
}

// Active command rows the reset must clear. The table excludes evicted / inactive
// allocations, so the pass scales with the live command set.
@(private)
culling_reset_dispatch_count :: proc(gpu: ^GPU_Scene) -> u32 {
	if gpu == nil do return 1
	// Also clears the multi-cell claim table, so cover every render slot too.
	return max(max(u32(len(gpu.draw_groups.table)), gpu.frame_instance_slots), 1)
}

@(private)
vulkan_culling_dispatch_reset :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	// Always issued: a stale previous-frame count must be cleared to 0.
	count := culling_reset_dispatch_count(&BF_GPU_STATE.module.gpu)
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	if groups == 0 do groups = 1 // id 0 still resets the counts / stats
	return vulkan_culling_dispatch(cmd_buffer, .Reset, pc_bytes, pc_size, frame_index, groups)
}

@(private)
vulkan_culling_dispatch_static_chunk :: proc(
	cmd_buffer: vk.CommandBuffer,
	chunk_count: u32,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	// A host octree candidate list bounds the dispatch; the shader reads ids from it.
	count := chunk_count
	if BF_GPU_STATE.module.gpu.frame_chunk_hierarchy {
		count = BF_GPU_STATE.module.gpu.frame_chunk_candidates
	}
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	return vulkan_culling_dispatch(cmd_buffer, .StaticChunk, pc_bytes, pc_size, frame_index, groups)
}

// Runs `splits` workgroups per chunk. frame_static_chunk_count is a conservative
// upper bound; the shader returns for workgroups past the published visible count.
@(private)
vulkan_culling_dispatch_static_model :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
	splits: u32,
) -> bool {
	count := u32(BF_GPU_STATE.module.gpu.frame_static_chunk_count)
	return vulkan_culling_dispatch(cmd_buffer, .StaticModel, pc_bytes, pc_size, frame_index, count * max(splits, 1))
}

// Runs a quarter-wavefront per deferred model (four models per workgroup);
// frame_model_count upper-bounds the visible list.
@(private)
vulkan_culling_dispatch_mesh :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := u32(BF_GPU_STATE.module.gpu.frame_model_count)
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	models_per_group := max(workgroup / max(workgroup / 4, 1), 1)
	groups := (count + models_per_group - 1) / models_per_group
	return vulkan_culling_dispatch(cmd_buffer, .Mesh, pc_bytes, pc_size, frame_index, groups)
}

// Direct model pass, walking the transform->model link table across every
// render slot (slots are sparse, so the live count is not the slot span).
@(private)
vulkan_culling_dispatch_model :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := max(u32(BF_GPU_STATE.module.gpu.frame_all_transforms), u32(BF_GPU_STATE.module.gpu.frame_model_count))
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	return vulkan_culling_dispatch(cmd_buffer, .Model, pc_bytes, pc_size, frame_index, groups)
}

// Covers every possible chunk; shaders bound themselves against published counts.
@(private)
vulkan_culling_dispatch_morton_chunk :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := (vulkan_morton_cluster_count() + MORTON_CHUNK_SIZE - 1) / MORTON_CHUNK_SIZE
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	return vulkan_culling_dispatch(cmd_buffer, .MortonChunk, pc_bytes, pc_size, frame_index, groups)
}

@(private)
vulkan_culling_dispatch_morton_model :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := (vulkan_morton_cluster_count() + MORTON_CHUNK_SIZE - 1) / MORTON_CHUNK_SIZE
	return vulkan_culling_dispatch(cmd_buffer, .MortonModel, pc_bytes, pc_size, frame_index, count)
}

// Resolves a frame-owned persistent buffer to its VkBuffer ({} if not backed).
@(private)
vulkan_frame_buffer_vk :: proc(frame: ^Frame_Context_State, kind: Gpu_Buffer_Kind) -> vk.Buffer {
	entry := frame.buffers[kind]
	if entry.handle == 0 do return {}
	vk_entry, ok := VULKAN_BUFFER_MAP[entry.handle]
	if !ok || vk_entry == nil do return {}
	return vk_entry.buffer
}

// Coarse COMPUTE -> COMPUTE barrier between culling stages. Everything a stage
// writes is read by the next dispatch.
vulkan_culling_barrier_compute_to_compute :: proc(cmd_buffer: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &dep)
}

// Geometry-chain barrier between dispatches. Default is the coarse global barrier;
// BF_GPU_CULL_SCOPED_BARRIERS=1 barriers only the chain's written buffers, avoiding
// a device-wide memory flush per stage on UMA / tiled GPUs.
@(private)
CULLING_SCOPED_BARRIER_INIT: bool
@(private)
CULLING_SCOPED_BARRIER: bool

@(private)
culling_scoped_barrier_enabled :: proc() -> bool {
	if !CULLING_SCOPED_BARRIER_INIT {
		CULLING_SCOPED_BARRIER_INIT = true
		env := os.get_env_alloc("BF_GPU_CULL_SCOPED_BARRIERS", context.temp_allocator)
		CULLING_SCOPED_BARRIER = env == "1" || env == "on" || env == "true"
	}
	return CULLING_SCOPED_BARRIER
}

// Superset of every stage's writes, so barriering all after each dispatch is correct.
CULLING_WRITE_KINDS :: []Gpu_Buffer_Kind {
	.Global_Instance_Index,
	.Global_Indirect_Command,
	.Global_Draw_Count,
	.Camera_Visible_Index,
	.Model_Visible_Index,
	.Static_Chunk_Visible_Index,
	.Static_Chunk_Count,
	.Static_Chunk_Claim,
	.Model_Count,
	.Morton_Chunk_Visible_Indirect_Dispatch,
	.Morton_Chunk_Visible_Index,
}

@(private)
culling_stage_barrier :: proc(cmd_buffer: vk.CommandBuffer, frame: ^Frame_Context_State) {
	if !culling_scoped_barrier_enabled() || frame == nil {
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		return
	}

	barriers: [11]vk.BufferMemoryBarrier2 // len(CULLING_WRITE_KINDS)
	count := 0
	for kind in CULLING_WRITE_KINDS {
		buffer := vulkan_frame_buffer_vk(frame, kind)
		if buffer == {} do continue
		barriers[count] = vk.BufferMemoryBarrier2 {
			sType               = .BUFFER_MEMORY_BARRIER_2,
			srcStageMask        = {.COMPUTE_SHADER},
			srcAccessMask       = {.SHADER_WRITE},
			dstStageMask        = {.COMPUTE_SHADER},
			dstAccessMask       = {.SHADER_READ, .SHADER_WRITE},
			srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			buffer              = buffer,
			offset              = 0,
			size                = vk.DeviceSize(vk.WHOLE_SIZE),
		}
		count += 1
	}

	if count == 0 {
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		return
	}
	dep := vk.DependencyInfo {
		sType                    = .DEPENDENCY_INFO,
		bufferMemoryBarrierCount = u32(count),
		pBufferMemoryBarriers    = &barriers[0],
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &dep)
}

// HiZ placeholder needs one layout transition at init; reuse the current frame's
// graphics command buffer, which the frame loop ends and submits as usual.
@(private)
vulkan_culling_acquire_one_shot_command_buffer :: proc() -> vk.CommandBuffer {
	frame := &BF_GPU_STATE.vulkan.frames[BF_GPU_STATE.vulkan.frame_index]
	if frame.command_buffer == {} || BF_GPU_STATE.vulkan.device == nil do return {}
	if !vulkan_begin_command_buffer(frame.command_buffer) do return {}
	return frame.command_buffer
}

@(private)
vulkan_culling_release_one_shot_command_buffer :: proc(cmd: vk.CommandBuffer) {
	// Deliberately empty: ending / submitting is the frame loop's job.
}

// Forward+ light culling: one workgroup per 16x16 tile admits point/spot lights
// into a per-frame list, then the cluster pass refines per depth slice into the
// global pools. Each frame-in-flight owns its buffers; counts are host-visible
// and CPU-zeroed before recording.

@(private)
Light_Culling_Tile_Slot :: struct {
	point_indices:  Vulkan_Buffer,
	spot_indices:   Vulkan_Buffer,
	counts:         Vulkan_Buffer,
	tile_depth:     Vulkan_Buffer,
	// Compact active-cluster queue + state buffer (indirect dispatch command).
	cluster_queue:  Vulkan_Buffer,
	queue_state:    Vulkan_Buffer,
	tile_capacity:  u32,
	light_capacity: u32,
	queue_capacity: u32,
	queue_state_initialized: bool,
}

@(private)
Vulkan_Light_Culling_State :: struct {
	pipeline:    rawptr,
	shader:      rawptr,
	slots:       [MAX_FRAMES_IN_FLIGHT]Light_Culling_Tile_Slot,
	initialized: bool,
}

@(private)
VULKAN_LIGHT_CULLING_STATE: Vulkan_Light_Culling_State

@(private)
LIGHT_CULLING_SHADER_PATH :: "Passes/Culling/Lights/ForwardPlusLightCulling.comp"

// Matches the fallback local_size_x; the GPU profile supplies the real size.
LIGHT_CULLING_WORKGROUP_SIZE :: u32(64)

// Spec constant 1 keeps the cache-sized declaration stable.
LIGHT_CULLING_CACHE_SPEC_ID :: u32(1)

// Per-tile admitted-light cap. Exceeding it writes an overflow sentinel and the
// clusters fall back to the full pool scan (a memory/throughput knob only).
LIGHT_CULLING_TILE_LIGHT_CAP_MAX :: u32(64)
LIGHT_CULLING_MODE_TILE          :: u32(0)
LIGHT_CULLING_MODE_CLUSTER       :: u32(1)
LIGHT_CULLING_MODE_FINALIZE      :: u32(2)

vulkan_light_culling_init :: proc() -> bool {
	st := &VULKAN_LIGHT_CULLING_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] light culling init before Vulkan device creation")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] light culling init before descriptor model init")
		return false
	}

	path := strings.clone_to_cstring(LIGHT_CULLING_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] light culling: failed to compile %s", LIGHT_CULLING_SHADER_PATH)
		return false
	}

	// Wavefront-sized workgroup (local_size_x_id = 0); also sizes the shared cache.
	workgroup := vulkan_compute_workgroup(LIGHT_CULLING_WORKGROUP_SIZE)
	spec_data := [2]u32{ workgroup, workgroup }
	workgroup_entry := [2]vk.SpecializationMapEntry {
		{constantID = COMPUTE_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
		{constantID = LIGHT_CULLING_CACHE_SPEC_ID, offset = 4, size = size_of(u32)},
	}
	descriptor := Compute_Pipeline_Description {
		name                   = LIGHT_CULLING_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(PC_Light_Culling)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts()[:],
		specialization_entries = workgroup_entry[:],
		specialization_data    = rawptr(&spec_data),
		specialization_size    = size_of(spec_data),
	}
	pipeline := vulkan_create_compute_pipeline(&descriptor)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] light culling: pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}

	st.shader = shader
	st.pipeline = pipeline
	st.initialized = true
	log.info("[BF_GPU/Vulkan] Forward+ light culling pipeline ready")
	return true
}

vulkan_light_culling_shutdown :: proc() {
	st := &VULKAN_LIGHT_CULLING_STATE
	if !st.initialized do return
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		vulkan_light_culling_destroy_slot(&st.slots[i])
	}
	if st.pipeline != nil do vulkan_backend_destroy_pipeline_impl(st.pipeline)
	if st.shader != nil do vulkan_backend_destroy_shader_impl(st.shader)
	st^ = {}
}

@(private)
vulkan_light_culling_destroy_slot :: proc(slot: ^Light_Culling_Tile_Slot) {
	if slot.point_indices.buffer != {} do vulkan_destroy_buffer_now(&slot.point_indices)
	if slot.spot_indices.buffer != {} do vulkan_destroy_buffer_now(&slot.spot_indices)
	if slot.counts.buffer != {} do vulkan_destroy_buffer_now(&slot.counts)
	if slot.tile_depth.buffer != {} do vulkan_destroy_buffer_now(&slot.tile_depth)
	if slot.cluster_queue.buffer != {} do vulkan_destroy_buffer_now(&slot.cluster_queue)
	if slot.queue_state.buffer != {} do vulkan_destroy_buffer_now(&slot.queue_state)
	slot^ = {}
}

// Retires a replaced slot buffer via the deferred queue: the slot's previous
// submission may still reference it.
@(private)
vulkan_light_culling_retire_buffer :: proc(buf: ^Vulkan_Buffer) {
	if buf.buffer == {} do return
	old := new(Vulkan_Buffer)
	old^ = buf^
	vulkan_defer_buffer_destruction(old, BF_GPU_STATE.vulkan.graphics_timeline_value)
	buf^ = {}
}

@(private)
vulkan_light_culling_ensure_tile_buffers :: proc(
	st: ^Vulkan_Light_Culling_State,
	slot_index: int,
	tile_count, light_cap, slices: u32,
) -> bool {
	if slot_index < 0 || slot_index >= MAX_FRAMES_IN_FLIGHT do return false
	slot := &st.slots[slot_index]
	queue_needed := u64(tile_count) * u64(max(slices, 1))
	if slot.counts.buffer != {} &&
	   slot.tile_depth.buffer != {} &&
	   slot.cluster_queue.buffer != {} &&
	   slot.queue_state.buffer != {} &&
	   slot.tile_capacity >= tile_count &&
	   slot.light_capacity >= light_cap &&
	   u64(slot.queue_capacity) >= queue_needed {
		return true
	}

	new_tile_capacity := max(tile_count, slot.tile_capacity)
	new_light_capacity := max(light_cap, slot.light_capacity)
	new_queue_capacity := u32(max(queue_needed, u64(slot.queue_capacity)))
	if new_tile_capacity == 0 || new_light_capacity == 0 || new_queue_capacity == 0 do return false

	indices_bytes := u64(new_tile_capacity) * u64(new_light_capacity) * 4
	counts_bytes := u64(new_tile_capacity) * 2 * 4
	tile_depth_bytes := u64(new_tile_capacity) * 4
	cluster_queue_bytes := u64(new_queue_capacity) * 4

	point, point_ok := vulkan_create_buffer(
		vk.DeviceSize(indices_bytes),
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !point_ok do return false
	spot, spot_ok := vulkan_create_buffer(
		vk.DeviceSize(indices_bytes),
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !spot_ok {
		vulkan_destroy_buffer_now(&point)
		return false
	}
	counts, counts_ok := vulkan_create_buffer(
		vk.DeviceSize(counts_bytes),
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !counts_ok {
		vulkan_destroy_buffer_now(&point)
		vulkan_destroy_buffer_now(&spot)
		return false
	}
	tile_depth, depth_ok := vulkan_create_buffer(
		vk.DeviceSize(tile_depth_bytes),
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !depth_ok {
		vulkan_destroy_buffer_now(&point)
		vulkan_destroy_buffer_now(&spot)
		vulkan_destroy_buffer_now(&counts)
		return false
	}
	cluster_queue, queue_ok := vulkan_create_buffer(
		vk.DeviceSize(cluster_queue_bytes),
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !queue_ok {
		vulkan_destroy_buffer_now(&point)
		vulkan_destroy_buffer_now(&spot)
		vulkan_destroy_buffer_now(&counts)
		vulkan_destroy_buffer_now(&tile_depth)
		return false
	}
	queue_state, state_ok := vulkan_create_buffer(
		vk.DeviceSize(size_of(Light_Culling_Queue_State)),
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .INDIRECT_BUFFER},
		.GPU_ONLY,
	)
	if !state_ok {
		vulkan_destroy_buffer_now(&point)
		vulkan_destroy_buffer_now(&spot)
		vulkan_destroy_buffer_now(&counts)
		vulkan_destroy_buffer_now(&tile_depth)
		vulkan_destroy_buffer_now(&cluster_queue)
		return false
	}

	vulkan_light_culling_retire_buffer(&slot.point_indices)
	vulkan_light_culling_retire_buffer(&slot.spot_indices)
	vulkan_light_culling_retire_buffer(&slot.counts)
	vulkan_light_culling_retire_buffer(&slot.tile_depth)
	vulkan_light_culling_retire_buffer(&slot.cluster_queue)
	vulkan_light_culling_retire_buffer(&slot.queue_state)

	slot.point_indices = point
	slot.spot_indices = spot
	slot.counts = counts
	slot.tile_depth = tile_depth
	slot.cluster_queue = cluster_queue
	slot.queue_state = queue_state
	slot.tile_capacity = new_tile_capacity
	slot.light_capacity = new_light_capacity
	slot.queue_capacity = new_queue_capacity
	slot.queue_state_initialized = false
	return true
}

vulkan_light_culling_initialized :: proc() -> bool {
	return VULKAN_LIGHT_CULLING_STATE.initialized
}

@(private)
LIGHT_CULLING_DEPTH_BOUNDS_READ: bool
@(private)
LIGHT_CULLING_DEPTH_BOUNDS: bool

// BF_GPU_LIGHT_DEPTH_BOUNDS=0 disables depth-bounded clusters for same-build A/B.
@(private)
light_culling_depth_bounds_enabled :: proc() -> bool {
	if !LIGHT_CULLING_DEPTH_BOUNDS_READ {
		LIGHT_CULLING_DEPTH_BOUNDS_READ = true
		LIGHT_CULLING_DEPTH_BOUNDS = true
		if raw := os.get_env_alloc("BF_GPU_LIGHT_DEPTH_BOUNDS", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			LIGHT_CULLING_DEPTH_BOUNDS = !(v == "0" || v == "off" || v == "false")
		}
	}
	return LIGHT_CULLING_DEPTH_BOUNDS
}

@(private)
LIGHT_CULLING_COMPACT_READ: bool
@(private)
LIGHT_CULLING_COMPACT: bool

// BF_GPU_LIGHT_CLUSTER_COMPACT=0 disables the active-cluster queue/indirect
// dispatch path for same-build A/B.
@(private)
light_culling_cluster_compact_enabled :: proc() -> bool {
	if !LIGHT_CULLING_COMPACT_READ {
		LIGHT_CULLING_COMPACT_READ = true
		LIGHT_CULLING_COMPACT = true
		if raw := os.get_env_alloc("BF_GPU_LIGHT_CLUSTER_COMPACT", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			LIGHT_CULLING_COMPACT = !(v == "0" || v == "off" || v == "false")
		}
	}
	return LIGHT_CULLING_COMPACT
}

// Per-frame slot tile-depth buffer address for the Hi-Z linearize pass, or 0
// when depth bounds are disabled, the slot has no buffer yet, or that buffer
// is smaller than the current tile grid (viewport grew since allocation).
vulkan_light_culling_tile_depth_addr :: proc(tile_count_x, tile_count_y: u32) -> u64 {
	st := &VULKAN_LIGHT_CULLING_STATE
	if !st.initialized || !light_culling_depth_bounds_enabled() do return 0
	slot_index := int(BF_GPU_STATE.vulkan.frame_index)
	if slot_index < 0 || slot_index >= MAX_FRAMES_IN_FLIGHT do return 0
	slot := &st.slots[slot_index]
	if slot.tile_depth.buffer == {} do return 0
	if u64(tile_count_x) * u64(tile_count_y) > u64(slot.tile_capacity) do return 0
	return u64(slot.tile_depth.device_address)
}

@(private)
LIGHT_TILE_DEPTH_WRITTEN_FRAME: u64 = ~u64(0)
@(private)
LIGHT_TILE_DEPTH_WRITTEN_ADDR: u64

// Records that the Hi-Z linearize pass wrote frame_idx's tile depths into the
// slot buffer backing device address addr. Light culling only consumes the
// data when both the frame and the buffer address still match; a viewport
// resize reallocates the slot after Hi-Z ran, so the fresh buffer is empty.
vulkan_light_culling_mark_tile_depth_written :: proc(frame_idx: u64, addr: u64) {
	LIGHT_TILE_DEPTH_WRITTEN_FRAME = frame_idx
	LIGHT_TILE_DEPTH_WRITTEN_ADDR = addr
}

@(private)
light_culling_tile_depth_written :: proc(frame_idx: u64, addr: u64) -> bool {
	return LIGHT_TILE_DEPTH_WRITTEN_FRAME == frame_idx &&
	       LIGHT_TILE_DEPTH_WRITTEN_ADDR != 0 &&
	       LIGHT_TILE_DEPTH_WRITTEN_ADDR == addr
}

// Validation/A-B switch: skip the tile pass and force the cluster pass to scan
// the full light pools to prove the fallback matches the normal path.
@(private)
LIGHT_CULLING_TILE_FALLBACK_READ: bool
@(private)
LIGHT_CULLING_TILE_FALLBACK: bool

@(private)
light_culling_tile_fallback :: proc() -> bool {
	if !LIGHT_CULLING_TILE_FALLBACK_READ {
		LIGHT_CULLING_TILE_FALLBACK_READ = true
		LIGHT_CULLING_TILE_FALLBACK =
			len(os.get_env_alloc("BF_GPU_LIGHT_TILE_FALLBACK", context.temp_allocator)) > 0
	}
	return LIGHT_CULLING_TILE_FALLBACK
}

// Validation switch: cap the admitted list per tile column to force overflow.
// 0 (default) uses the full light count up to the hard cap.
@(private)
LIGHT_CULLING_TILE_CAP_OVERRIDE_READ: bool
@(private)
LIGHT_CULLING_TILE_CAP_OVERRIDE: u32

@(private)
light_culling_tile_cap_override :: proc() -> u32 {
	if !LIGHT_CULLING_TILE_CAP_OVERRIDE_READ {
		LIGHT_CULLING_TILE_CAP_OVERRIDE_READ = true
		if raw := os.get_env_alloc("BF_GPU_LIGHT_TILE_CAP", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_uint(raw, 10);
			   ok && v <= uint(LIGHT_CULLING_TILE_LIGHT_CAP_MAX) {
				LIGHT_CULLING_TILE_CAP_OVERRIDE = u32(v)
			}
		}
	}
	return LIGHT_CULLING_TILE_CAP_OVERRIDE
}

// Point+spot count at or below which the cluster pass is skipped and shading
// scans the small light pools directly. BF_GPU_LIGHT_MIN_LIGHTS overrides the
// default for same-build A/B; 0 disables the full-pool path.
@(private)
LIGHT_CULLING_MIN_LIGHTS_READ: bool
@(private)
LIGHT_CULLING_MIN_LIGHTS: u32

// Default cut-off. Measured on Bistro (4 point lights, 800x600, fixed dt):
// BF_GPU.Traditional avg 0.42-0.44 ms with clusters vs 0.32-0.35 ms scanning the
// pools directly, and the LightCulling pass disappears.
LIGHT_CULLING_TINY_LIGHT_THRESHOLD :: u32(4)

@(private)
light_culling_min_lights :: proc() -> u32 {
	if !LIGHT_CULLING_MIN_LIGHTS_READ {
		LIGHT_CULLING_MIN_LIGHTS_READ = true
		LIGHT_CULLING_MIN_LIGHTS = LIGHT_CULLING_TINY_LIGHT_THRESHOLD
		if raw := os.get_env_alloc("BF_GPU_LIGHT_MIN_LIGHTS", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_uint(raw, 10); ok {
				LIGHT_CULLING_MIN_LIGHTS = u32(v)
			}
		}
	}
	return LIGHT_CULLING_MIN_LIGHTS
}

// True when the point+spot pool is small enough that scanning it in the shader
// beats building cluster ranges; the light culling pass is skipped then.
light_culling_full_pool_for :: proc(point_lights, spot_lights, min_lights: u32) -> bool {
	total := point_lights + spot_lights
	return total > 0 && total <= min_lights
}

vulkan_light_culling_full_pool :: proc(point_lights, spot_lights: u32) -> bool {
	return light_culling_full_pool_for(point_lights, spot_lights, light_culling_min_lights())
}

// Records the column prefilter and per-cluster refine as two dispatches of one
// pipeline, with a compute->compute barrier between them.
vulkan_record_light_culling :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	st := &VULKAN_LIGHT_CULLING_STATE
	if !st.initialized do return true
	if cmd_buffer == {} || frame == nil || gpu == nil do return false

	tile_x := frame.frame_ctx.tile_count_x
	tile_y := frame.frame_ctx.tile_count_y
	if tile_x == 0 || tile_y == 0 do return true
	// Tiny light counts take the full-pool shading path and skip this pass.
	if frame.frame_ctx.forward_plus_full_pool != 0 do return true
	if frame.frame_ctx.point_light_count == 0 && frame.frame_ctx.spot_light_count == 0 {
		return true
	}

	tile_count := tile_x * tile_y
	if tile_count == 0 do return true
	slices := max(frame.frame_ctx.cluster_slice_count, 1)
	cluster_count := forward_plus_cluster_count(tile_x, tile_y, slices)
	if cluster_count == 0 do return true

	slot_index := int(BF_GPU_STATE.vulkan.frame_index)
	if slot_index < 0 || slot_index >= MAX_FRAMES_IN_FLIGHT do return false

	light_cap := max(frame.frame_ctx.point_light_count, frame.frame_ctx.spot_light_count)
	if override := light_culling_tile_cap_override(); override > 0 && override < light_cap {
		light_cap = override
	}
	light_cap = min(max(light_cap, 1), LIGHT_CULLING_TILE_LIGHT_CAP_MAX)
	if !vulkan_light_culling_ensure_tile_buffers(st, slot_index, tile_count, light_cap, slices) {
		log.error("[BF_GPU/Vulkan] light culling: tile buffer creation failed")
		return false
	}
	slot := &st.slots[slot_index]

	// The tile pass owns and seeds the tile counters on the GPU; no host clear
	// or flush is needed. Fallback skips the tile pass and flags the cluster
	// pass to scan the full pools.
	force_fallback := light_culling_tile_fallback()
	compact := light_culling_cluster_compact_enabled() && !force_fallback &&
		slices <= LIGHT_CULLING_COMPACT_MAX_SLICES &&
		slot.cluster_queue.buffer != {} && slot.queue_state.buffer != {}

	pipeline, layout := vulkan_pipeline_vk(st.pipeline)
	if pipeline == {} || layout == {} do return true

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, int(BF_GPU_STATE.vulkan.frame_index), true)

	depth_bounds := light_culling_depth_bounds_enabled() &&
		slot.tile_depth.buffer != {} &&
		light_culling_tile_depth_written(frame.frame_idx, u64(slot.tile_depth.device_address))
	if compact && !slot.queue_state_initialized {
		// GPU_ONLY memory arrives uninitialised; zero the build counter once.
		// The finalize dispatch resets it for every subsequent frame.
		vulkan_cmd_fill_buffer(
			cmd_buffer,
			slot.queue_state.buffer,
			0,
			vk.DeviceSize(size_of(Light_Culling_Queue_State)),
			0,
		)
		fill_barrier := vk.MemoryBarrier2 {
			sType         = .MEMORY_BARRIER_2,
			srcStageMask  = {.TRANSFER},
			srcAccessMask = {.TRANSFER_WRITE},
			dstStageMask  = {.COMPUTE_SHADER},
			dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
		}
		fill_dep := vk.DependencyInfo {
			sType              = .DEPENDENCY_INFO,
			memoryBarrierCount = 1,
			pMemoryBarriers    = &fill_barrier,
		}
		vk.CmdPipelineBarrier2(cmd_buffer, &fill_dep)
		slot.queue_state_initialized = true
	}
	pc := PC_Light_Culling {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		tile_point_indices_addr          = u64(slot.point_indices.device_address),
		tile_spot_indices_addr           = u64(slot.spot_indices.device_address),
		tile_counts_addr                 = u64(slot.counts.device_address),
		tile_depth_addr                  = depth_bounds ? u64(slot.tile_depth.device_address) : 0,
		cluster_queue_addr               = compact ? u64(slot.cluster_queue.device_address) : 0,
		cluster_state_addr               = compact ? u64(slot.queue_state.device_address) : 0,
		tile_light_cap                   = light_cap,
		mode                             = LIGHT_CULLING_MODE_TILE,
		fallback                         = force_fallback ? 1 : 0,
		depth_bounds                     = depth_bounds ? 1 : 0,
	}

	workgroup := vulkan_compute_workgroup(LIGHT_CULLING_WORKGROUP_SIZE)
	tile_groups := (tile_count + workgroup - 1) / workgroup
	cluster_groups := (cluster_count + workgroup - 1) / workgroup

	if !force_fallback {
		pc.mode = LIGHT_CULLING_MODE_TILE
		vk.CmdPushConstants(
			cmd_buffer,
			layout,
			{.COMPUTE},
			0,
			u32(size_of(PC_Light_Culling)),
			transmute([^]u8)&pc,
		)
		vk.CmdDispatch(cmd_buffer, tile_groups, 1, 1)

		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
	}

	if compact {
		pc.mode = LIGHT_CULLING_MODE_FINALIZE
		vk.CmdPushConstants(
			cmd_buffer,
			layout,
			{.COMPUTE},
			0,
			u32(size_of(PC_Light_Culling)),
			transmute([^]u8)&pc,
		)
		vk.CmdDispatch(cmd_buffer, 1, 1, 1)

		// The indirect command and the queue/state reads follow the finalize write.
		indirect_barrier := vk.MemoryBarrier2 {
			sType         = .MEMORY_BARRIER_2,
			srcStageMask  = {.COMPUTE_SHADER},
			srcAccessMask = {.SHADER_WRITE},
			dstStageMask  = {.COMPUTE_SHADER, .DRAW_INDIRECT},
			dstAccessMask = {.SHADER_READ, .INDIRECT_COMMAND_READ},
		}
		indirect_dep := vk.DependencyInfo {
			sType              = .DEPENDENCY_INFO,
			memoryBarrierCount = 1,
			pMemoryBarriers    = &indirect_barrier,
		}
		vk.CmdPipelineBarrier2(cmd_buffer, &indirect_dep)

		pc.mode = LIGHT_CULLING_MODE_CLUSTER
		vk.CmdPushConstants(
			cmd_buffer,
			layout,
			{.COMPUTE},
			0,
			u32(size_of(PC_Light_Culling)),
			transmute([^]u8)&pc,
		)
		vk.CmdDispatchIndirect(cmd_buffer, slot.queue_state.buffer, 0)
		return true
	}

	pc.mode = LIGHT_CULLING_MODE_CLUSTER
	vk.CmdPushConstants(
		cmd_buffer,
		layout,
		{.COMPUTE},
		0,
		u32(size_of(PC_Light_Culling)),
		transmute([^]u8)&pc,
	)
	vk.CmdDispatch(cmd_buffer, cluster_groups, 1, 1)
	return true
}
// Host-visible GPU culling counters: one array per frame in flight, zeroed by the
// reset pass and sampled one frame later after that slot's submission completes.
CULLING_STATS_BYTES :: u32(size_of(Culling_Gpu_Stats))

Vulkan_Culling_Stats_Slot :: struct {
	buffer: Vulkan_Buffer,
	mapped: ^Culling_Gpu_Stats,
}

Vulkan_Culling_Stats_State :: struct {
	slots:       [MAX_FRAMES_IN_FLIGHT]Vulkan_Culling_Stats_Slot,
	initialized: bool,
}

@(private)
VULKAN_CULLING_STATS_STATE: Vulkan_Culling_Stats_State

// Most recent sample, read by the renderer after gpu_scene_update.
@(private)
LATEST_GPU_CULLING_STATS: Culling_Gpu_Stats

@(private)
LATEST_GPU_CULLING_STATS_VALID: bool

vulkan_culling_stats_initialized :: proc() -> bool {
	return VULKAN_CULLING_STATS_STATE.initialized
}

vulkan_gpu_culling_stats_available :: proc() -> bool {
	return VULKAN_CULLING_STATS_STATE.initialized && LATEST_GPU_CULLING_STATS_VALID
}

vulkan_gpu_culling_stats_latest :: proc() -> Culling_Gpu_Stats {
	return LATEST_GPU_CULLING_STATS
}

// Failure is non-fatal: shaders skip the bumps and diagnostics keep the CPU mirror.
vulkan_culling_stats_init :: proc() -> bool {
	state := &VULKAN_CULLING_STATS_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if BF_GPU_STATE.vulkan.allocator == nil do return false

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, ok := vulkan_create_buffer(
			vk.DeviceSize(CULLING_STATS_BYTES),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.CPU_ONLY,
		)
		if !ok {
			log.errorf("[BF_GPU/Vulkan] culling stats buffer %d creation failed", i)
			vulkan_culling_stats_shutdown()
			return false
		}

		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS ||
		   mapped == nil {
			log.errorf("[BF_GPU/Vulkan] culling stats buffer %d map failed", i)
			vulkan_destroy_buffer_now(&buf)
			vulkan_culling_stats_shutdown()
			return false
		}
		mem.set(mapped, 0, int(CULLING_STATS_BYTES))

		state.slots[i] = Vulkan_Culling_Stats_Slot {
			buffer = buf,
			mapped = cast(^Culling_Gpu_Stats)mapped,
		}
	}

	state.initialized = true
	log.info("[BF_GPU/Vulkan] GPU culling counters ready (host-visible, per frame in flight)")
	return true
}

vulkan_culling_stats_shutdown :: proc() {
	state := &VULKAN_CULLING_STATS_STATE
	for &slot, i in state.slots {
		if slot.mapped != nil && slot.buffer.allocation != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, slot.buffer.allocation)
		}
		if slot.buffer.buffer != {} {
			vulkan_destroy_buffer_now(&slot.buffer)
		}
		slot = {}
	}
	state^ = {}
	LATEST_GPU_CULLING_STATS = {}
	LATEST_GPU_CULLING_STATS_VALID = false
}

vulkan_culling_stats_addr :: proc(slot: int) -> u64 {
	state := &VULKAN_CULLING_STATS_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(state.slots[slot].buffer.device_address)
}

// Call only after that slot's graphics submission has completed.
vulkan_culling_stats_sample :: proc(slot: int) {
	state := &VULKAN_CULLING_STATS_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	mapped := state.slots[slot].mapped
	if mapped == nil do return
	LATEST_GPU_CULLING_STATS = mapped^
	LATEST_GPU_CULLING_STATS_VALID = true
}

// The geometry reset shader clears this on GPU; host clear covers the CPU bridge
// path where the geometry reset does not run.
vulkan_culling_stats_clear :: proc(slot: int) {
	state := &VULKAN_CULLING_STATS_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	mapped := state.slots[slot].mapped
	if mapped == nil do return
	mem.set(mapped, 0, int(CULLING_STATS_BYTES))
}
