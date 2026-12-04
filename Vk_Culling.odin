// BF_GPU/Vk_Culling.odin
//
// GPU-driven culling: the geometry chain (reset -> static chunk -> static model
// -> mesh, plus the chunkless / Morton variants) and the Forward+ light culling
// pass.
//
// All passes read the Gpu_Frame_Global_Context SSBO through a buffer_reference
// passed in the push constant and bind only the per-pass descriptor set (set 2,
// binding 0 = Hi-Z depth pyramid). Visibility stays GPU-side: the shaders
// atomicAdd into the indirect-command slots and nothing here reads the result
// back.

package BF_GPU

import "core:log"
import "core:mem"
import "core:os"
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
	// 1x1 R32_SFLOAT placeholder bound at set 2 binding 0 so the culling
	// dispatches always have a valid sampler. A real Hi-Z pyramid replaces it
	// via vulkan_descriptor_update_per_pass_depth_pyramid.
	hiz_image:      vk.Image,
	hiz_image_view: vk.ImageView,
	hiz_sampler:    vk.Sampler,
	hiz_allocation: vma.Allocation,
	hiz_handle:     Gpu_Image_Handle,
	hiz_initialized: bool,
	initialized:    bool,
}

@(private)
VULKAN_CULLING_STATE: Vulkan_Culling_State

// BF_GPU_NO_CHUNKS forces the chunkless path. Morton must respect it too: with
// the BF_ECS chunk pass disabled, Morton is the only owner of the static
// instances.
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

// Fallback local_size_x for the culling shaders; the actual size comes from the
// GPU profile through the `local_size_x_id` specialization constant.
CULLING_WORKGROUP_SIZE :: 32

// vulkan_culling_init compiles the seven culling shaders, builds the matching
// compute pipelines against the per-pass descriptor set, and creates the
// placeholder Hi-Z image. Called from vulkan_init, so the guard checks the
// device handle rather than VULKAN_STATE.initialized.
vulkan_culling_init :: proc() -> bool {
	if VULKAN_CULLING_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] culling_init called twice; ignoring")
		return true
	}
	if VULKAN_STATE.device == nil {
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
	VULKAN_CULLING_STATE.initialized = false
}

vulkan_culling_initialized :: proc() -> bool {
	return VULKAN_CULLING_STATE.initialized
}

@(private)
vulkan_culling_build_pipelines :: proc() -> bool {
	// Set indices are absolute: the shaders declare `set = 2`, so the pipeline
	// layout must include sets 0, 1, and 2 even though the culling shaders only
	// read set 2.
	set_layouts := vulkan_descriptor_pipeline_layouts()[:]
	push_constant_size := u32(size_of(PC_ModelMeshCulling))

	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	workgroup_entry := [1]vk.SpecializationMapEntry {
		{constantID = COMPUTE_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
	}

	for pass in Culling_Pass {
		if pass == .COUNT {break}
		path := CULLING_SHADER_PATHS[pass]
		cpath := strings.clone_to_cstring(path, context.temp_allocator)

		shader := vulkan_backend_compile_shader_impl(cpath, "compute")
		if shader == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to compile shader %s", path)
			return false
		}

		descriptor := Compute_Pipeline_Description {
			name                   = path,
			compute_shader         = shader,
			push_constant_size     = push_constant_size,
			descriptor_set_layouts = set_layouts,
			specialization_entries = workgroup_entry[:],
			specialization_data    = rawptr(&workgroup),
			specialization_size    = size_of(u32),
		}
		pipeline := vulkan_create_compute_pipeline(&descriptor)
		if pipeline == nil {
			log.errorf("[BF_GPU/Vulkan] culling: failed to build pipeline for %s", path)
			vulkan_backend_destroy_shader_impl(shader)
			return false
		}

		VULKAN_CULLING_STATE.pipelines[pass] = Culling_Pipeline_Entry {
			pass     = pass,
			pipeline = pipeline,
			shader   = shader,
			name     = path,
		}
	}

	return true
}

@(private)
vulkan_culling_create_hiz_placeholder :: proc() -> bool {
	// Use the handle-registering backend path so the view validation and the
	// VMA-tracked destruction can resolve the image.
	img_handle := vulkan_backend_create_image(image_description_default(
		.R32_Sfloat,
		{width = 1, height = 1},
		{.Sampled, .Transfer_Dst},
	))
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

	// Route through GENERAL: a direct UNDEFINED -> read-only transition is a
	// discarding layout change.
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

	// Second step: GENERAL -> SHADER_READ_ONLY_OPTIMAL, the layout the culling
	// descriptors declare.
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
	if state.hiz_sampler != {} && VULKAN_STATE.device != nil {
		vk.DestroySampler(VULKAN_STATE.device, state.hiz_sampler, nil)
	}
	if state.hiz_image_view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, state.hiz_image_view, nil)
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

// culling_dynamic_fallback reports whether the direct model pass must own the
// dynamic subset because chunks own the statics and Morton cannot cover it
// (too large for the sort buffers, or clustering disabled). Without this the
// dynamic instances would have no culling owner and never draw.
culling_dynamic_fallback :: proc(morton_active: bool, chunk_count, dynamic_count: u32) -> bool {
	return !morton_active && chunk_count > 0 && dynamic_count > 0
}

// vulkan_record_culling_passes issues the reset + culling dispatches into the
// current frame's command buffer. Frame ordering (Vulkan 1.3 synchronization2):
//
//   1. reset dispatch (writable: indirect commands, count buffers)
//   2. barrier: COMPUTE write -> COMPUTE shader read
//   3. static chunk dispatch, then static model dispatch
//   4. Morton chunk / model dispatches (or the direct model pass, which
//      covers either a chunkless scene or the split-off dynamic subset)
//   5. mesh dispatch
//
// Zero counts early-out without recording the dispatch so idle frames stay
// cheap.
vulkan_record_culling_passes :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	if cmd_buffer == nil do return false
	if !VULKAN_CULLING_STATE.initialized do return true // no-op, but not an error
	if frame == nil || gpu == nil do return false
	if gpu.cpu_visibility do return true // CPU bridge owns the indirect buffers

	chunk_count := gpu.frame_static_chunk_count
	if vulkan_culling_no_chunks() {
		chunk_count = 0
	}
	model_count := gpu.frame_model_count
	morton_active := vulkan_morton_active()
	dynamic_fallback := culling_dynamic_fallback(morton_active, chunk_count, vulkan_morton_cluster_count())
	// The static/dynamic split keeps every instance in exactly one system: the
	// BF_ECS chunk pass emits only statics, the Morton or direct model pass only
	// dynamics. A chunkless scene has no chunk owner, so nothing is split.
	dynamic_split := (morton_active || dynamic_fallback) && chunk_count > 0

	// BF_GPU_FORCE_LOD0 pins the GPU selector to LOD0 so the CPU visibility
	// bridge (which does not select LOD) and the GPU path can be compared.
	lod_count := lod_select_threshold_count(gpu.settings.lod_count)
	if force_lod0_enabled() do lod_count = 1

	pc := PC_ModelMeshCulling {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		lod_count                        = lod_count,
		lod_bias                         = gpu.settings.lod_bias,
		dynamic_split                    = dynamic_split ? 1 : 0,
	}
	pc_bytes := transmute([^]u8)&pc
	pc_size := u32(size_of(PC_ModelMeshCulling))

	fid := int(VULKAN_STATE.frame_index)

	// 1. Reset indirect commands. Even with zero visible objects the reset must
	//    run so a stale count from the previous frame cannot leak through.
	if !vulkan_culling_dispatch_reset(cmd_buffer, pc_bytes, pc_size, fid) {
		return false
	}
	vulkan_culling_barrier_compute_to_compute(cmd_buffer)

	// 2. BF_ECS chunk path: static chunk -> static model. Runs alongside Morton
	//    when the split is active, emitting only static models from the chunk
	//    membership.
	if chunk_count > 0 {
		if !vulkan_culling_dispatch_static_chunk(cmd_buffer, chunk_count, pc_bytes, pc_size, fid) {
			return false
		}
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)

		if model_count > 0 {
			if !vulkan_culling_dispatch_static_model(cmd_buffer, pc_bytes, pc_size, fid) {
				return false
			}
			vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		}
	}

	// 3. GPU-built Morton chunks: the key / sort / chunk-builder chain was
	//    recorded immediately before this pass. The model dispatch is bounded by
	//    the chunk count and the shader guards against the visible count the
	//    chunk pass published.
	if morton_active {
		if !vulkan_culling_dispatch_morton_chunk(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		if !vulkan_culling_dispatch_morton_model(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
	} else if dynamic_fallback && model_count > 0 {
		// No Morton coverage for the dynamic subset: walk it directly so the
		// instances still get culled and drawn. The shader skips statics.
		if !vulkan_culling_dispatch_model(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
	} else if chunk_count == 0 && model_count > 0 {
		// Chunkless, non-Morton scene: build the visible-model list directly
		// from the transform->model link table.
		if !vulkan_culling_dispatch_model(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
	}

	// 4. Mesh culling. Reads the visible-model list written above.
	if model_count > 0 {
		if !vulkan_culling_dispatch_mesh(cmd_buffer, pc_bytes, pc_size, fid) {
			return false
		}
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
	}

	return true
}

// vulkan_culling_dispatch binds a culling pass, publishes the push constant and
// dispatches `groups` workgroups (a zero count skips the dispatch only).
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
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, frame_index)
	vk.CmdPushConstants(cmd_buffer, layout, {.COMPUTE}, 0, pc_size, pc_bytes)
	if groups > 0 do vk.CmdDispatch(cmd_buffer, groups, 1, 1)
	return true
}

@(private)
vulkan_culling_dispatch_reset :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	// Always issued: a stale count from the previous frame must be cleared to
	// instanceCount == 0 even when this frame has no visible objects.
	count := max(u32(MODULE_STATE_VALUE.gpu.frame_indirect_cmd_count), 1)
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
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
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (chunk_count + workgroup - 1) / workgroup
	return vulkan_culling_dispatch(cmd_buffer, .StaticChunk, pc_bytes, pc_size, frame_index, groups)
}

// vulkan_culling_dispatch_static_model runs one workgroup per chunk. The number
// of *visible* chunks is only known GPU-side, so frame_static_chunk_count is a
// conservative upper bound and the shader returns for workgroups past the
// published count.
@(private)
vulkan_culling_dispatch_static_model :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := u32(MODULE_STATE_VALUE.gpu.frame_static_chunk_count)
	return vulkan_culling_dispatch(cmd_buffer, .StaticModel, pc_bytes, pc_size, frame_index, count)
}

// vulkan_culling_dispatch_mesh runs one workgroup per deferred model;
// frame_model_count upper-bounds the visible-model list written by the
// static/direct pass.
@(private)
vulkan_culling_dispatch_mesh :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := u32(MODULE_STATE_VALUE.gpu.frame_model_count)
	return vulkan_culling_dispatch(cmd_buffer, .Mesh, pc_bytes, pc_size, frame_index, count)
}

// vulkan_culling_dispatch_model runs the direct (chunkless) model pass, walking
// the dense transform->model link table into the same visible-model list the
// static-model pass uses.
@(private)
vulkan_culling_dispatch_model :: proc(
	cmd_buffer: vk.CommandBuffer,
	pc_bytes: [^]u8,
	pc_size: u32,
	frame_index: int,
) -> bool {
	count := u32(MODULE_STATE_VALUE.gpu.frame_model_count)
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	return vulkan_culling_dispatch(cmd_buffer, .Model, pc_bytes, pc_size, frame_index, groups)
}

// The Morton dispatches cover every possible chunk; the shaders bound themselves
// against the counts the chunk builder / chunk pass published.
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

// vulkan_frame_buffer_vk resolves a frame-owned persistent buffer to its
// VkBuffer. Returns {} when the kind is not backed by the backend.
@(private)
vulkan_frame_buffer_vk :: proc(frame: ^Frame_Context_State, kind: Gpu_Buffer_Kind) -> vk.Buffer {
	entry := frame.buffers[kind]
	if entry.handle == 0 do return {}
	vk_entry, ok := VULKAN_BUFFER_MAP[entry.handle]
	if !ok || vk_entry == nil do return {}
	return vk_entry.buffer
}

// Coarse COMPUTE -> COMPUTE write -> read barrier between the culling stages.
// The chain is short (4 dispatches) so naming every individual buffer is not
// worth it; everything it writes is read by the next dispatch.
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

// The HiZ placeholder needs one layout transition at init. Reuse the current
// frame's graphics command buffer: we only begin it here, and the owning frame
// loop ends + submits it as usual.
@(private)
vulkan_culling_acquire_one_shot_command_buffer :: proc() -> vk.CommandBuffer {
	frame := &VULKAN_STATE.frames[VULKAN_STATE.frame_index]
	if frame.command_buffer == {} || VULKAN_STATE.device == nil do return {}
	if !vulkan_begin_command_buffer(frame.command_buffer) do return {}
	return frame.command_buffer
}

@(private)
vulkan_culling_release_one_shot_command_buffer :: proc(cmd: vk.CommandBuffer) {
	// Deliberately empty: ending / submitting is the frame loop's job.
}

// Forward+ light culling.
//
// One workgroup owns one 16x16 screen tile and appends the point / spot lights
// intersecting its tile frustum to fixed-capacity per-tile index lists, which
// the traditional fragment shader then resolves from gl_FragCoord. The upload
// pass sizes the tile buffers and zeroes the overflow counter; the per-tile
// counts need no reset because each workgroup overwrites its own entry.

@(private)
Vulkan_Light_Culling_State :: struct {
	pipeline:    rawptr,
	shader:      rawptr,
	initialized: bool,
}

@(private)
VULKAN_LIGHT_CULLING_STATE: Vulkan_Light_Culling_State

@(private)
LIGHT_CULLING_SHADER_PATH :: "Passes/Culling/Lights/ForwardPlusLightCulling.comp"

// Matches the fallback local_size_x in the light culling shader; the actual
// size comes from the GPU profile.
LIGHT_CULLING_WORKGROUP_SIZE :: u32(64)

vulkan_light_culling_init :: proc() -> bool {
	st := &VULKAN_LIGHT_CULLING_STATE
	if st.initialized do return true
	if VULKAN_STATE.device == nil {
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

	// Wavefront-sized workgroup (the shader declares local_size_x_id = 0).
	workgroup := vulkan_compute_workgroup(LIGHT_CULLING_WORKGROUP_SIZE)
	workgroup_entry := [1]vk.SpecializationMapEntry {
		{constantID = COMPUTE_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
	}
	descriptor := Compute_Pipeline_Description {
		name                   = LIGHT_CULLING_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(PC_Frame_Context_Only)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts()[:],
		specialization_entries = workgroup_entry[:],
		specialization_data    = rawptr(&workgroup),
		specialization_size    = size_of(u32),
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
	if st.pipeline != nil do vulkan_backend_destroy_pipeline_impl(st.pipeline)
	if st.shader != nil do vulkan_backend_destroy_shader_impl(st.shader)
	st^ = {}
}

vulkan_light_culling_initialized :: proc() -> bool {
	return VULKAN_LIGHT_CULLING_STATE.initialized
}

// vulkan_record_light_culling runs after the upload pass (which sized the tile
// buffers) and before the traditional geometry pass (which consumes the tile
// lists).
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
	if frame.frame_ctx.point_light_count == 0 && frame.frame_ctx.spot_light_count == 0 {
		return true
	}

	pipeline, layout := vulkan_pipeline_vk(st.pipeline)
	if pipeline == {} || layout == {} do return true

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 2, 1, int(VULKAN_STATE.frame_index))

	pc := PC_Frame_Context_Only {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
	}
	vk.CmdPushConstants(
		cmd_buffer,
		layout,
		{.COMPUTE},
		0,
		u32(size_of(PC_Frame_Context_Only)),
		transmute([^]u8)&pc,
	)

	// One invocation per cluster (tile x depth slice), wavefront per workgroup.
	cluster_count := forward_plus_cluster_count(tile_x, tile_y, frame.frame_ctx.cluster_slice_count)
	workgroup := vulkan_compute_workgroup(LIGHT_CULLING_WORKGROUP_SIZE)
	groups := (cluster_count + workgroup - 1) / workgroup
	vk.CmdDispatch(cmd_buffer, groups, 1, 1)
	return true
}
// Host-visible GPU culling counters: one small array per frame in flight. The
// reset pass zeroes it, the other passes atomically bump it, and the host samples
// a slot only after that slot's submission completed (so it reads frame N-1).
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

// Most recent sample copied out of the mapped slot, read by the renderer after
// gpu_scene_update to replace the CPU frustum mirror.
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

// Failure is non-fatal: the shaders skip the bumps (the address stays 0) and
// the diagnostics keep the CPU mirror.
vulkan_culling_stats_init :: proc() -> bool {
	state := &VULKAN_CULLING_STATS_STATE
	if state.initialized do return true
	if VULKAN_STATE.device == nil do return false
	if VULKAN_STATE.allocator == nil do return false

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
		if vma.MapMemory(VULKAN_STATE.allocator, buf.allocation, &mapped) != .SUCCESS ||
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
		if slot.mapped != nil && slot.buffer.allocation != nil && VULKAN_STATE.allocator != nil {
			vma.UnmapMemory(VULKAN_STATE.allocator, slot.buffer.allocation)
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

// The geometry reset shader also clears the array on the GPU path; this host
// clear keeps the Forward+ light slots at zero on the CPU visibility bridge,
// where the geometry reset does not run.
vulkan_culling_stats_clear :: proc(slot: int) {
	state := &VULKAN_CULLING_STATS_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	mapped := state.slots[slot].mapped
	if mapped == nil do return
	mem.set(mapped, 0, int(CULLING_STATS_BYTES))
}
