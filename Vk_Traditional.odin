// BF_GPU/Vk_Traditional.odin
//
// Traditional indirect rendering pass. Owns the opaque / transparent /
// prepass / debug graphics pipelines built from Traditional.vert + .frag, the
// render-extent depth attachment (recreated with the swapchain), the MSAA
// resolve pass and the selection-outline pipelines.
//
// Pipelines consume descriptor sets 0 (frame UBO), 1 (persistent / bindless)
// and 2 (per-pass Hi-Z) from vulkan_descriptor_pipeline_layouts, and one
// PC_Traditional_Meshlet_Pass push constant per draw. The vertex stage reads
// the GPU instance pools through buffer_device_address; the fragment stage
// writes scene-referred radiance into the Post_Chain HDR target.
//
// vulkan_record_traditional_passes runs after the culling chain and the shadow
// pass: it transitions depth + HDR, fills depth (optionally in a prepass),
// shades opaque + sky + transparent, draws the outline and leaves the targets
// sampled for the post chain.

package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:log"
import "core:os"
import "core:slice"
import "core:strings"
import vk "vendor:vulkan"

// State.

Vulkan_Traditional_State :: struct {
	// Shader handles (VULKAN_SHADER_MAP) and pipeline handles
	// (VULKAN_PIPELINE_MAP).
	vertex_shader:   rawptr,
	fragment_shader: rawptr,
	// Static-geometry vertex stage (no skinning / animation). Used when the
	// frame contains no skinned or animated instances, which keeps the per-vertex
	// register footprint and dependent-load chain small.
	vertex_shader_static: rawptr,

	// Opaque: depth write on, blending off (opaque + alpha-tested). Transparent:
	// depth write off, premultiplied blending, drawn after opaque.
	pipeline_opaque:      rawptr,
	pipeline_transparent: rawptr,

	// Depth-only prepass over the opaque bucket. The shading pipelines then test
	// LESS_OR_EQUAL with depth write off, so each covered pixel runs the full
	// shader once instead of once per covered fragment.
	pipeline_depth_prepass: rawptr,
	depth_prepass_shader:   rawptr,
	pipeline_opaque_no_depth: rawptr,
	// Single-sided opaque variants with hardware backface culling. The compact
	// list splits opaque draws into a cull-back region (single-sided) and a
	// no-cull region (double-sided), so the opaque pass binds one of these per
	// region. Null when the pipeline failed to build; the pass then falls back
	// to the no-cull pipeline.
	pipeline_opaque_cull_back:          rawptr,
	pipeline_opaque_no_depth_cull_back: rawptr,

	// Static-vertex siblings of the base pipelines (see vertex_shader_static).
	pipeline_opaque_static:               rawptr,
	pipeline_opaque_cull_back_static:     rawptr,
	pipeline_transparent_static:          rawptr,
	pipeline_opaque_no_depth_static:      rawptr,
	pipeline_opaque_no_depth_cull_back_static: rawptr,
	pipeline_depth_prepass_static:        rawptr,

	// Debug pipelines (DEBUG builds only): wireframe (fillModeNonSolid) and
	// overdraw (additive minimal fragment shader into the post chain target).
	pipeline_wireframe_opaque:      rawptr,
	pipeline_wireframe_transparent: rawptr,
	pipeline_overdraw:              rawptr,
	overdraw_shader:                rawptr,
	// Lazy-variant build outcomes. A failed build is not retried until the
	// pipelines are torn down (AA switch or shutdown), so a missing capability
	// cannot warn every frame.
	outline_failed:   bool,
	wireframe_failed: bool,
	overdraw_failed:  bool,

	// 1x1x6 cube bound to the environment slot when nothing is baked; the shader
	// then takes its procedural fallback path.
	fallback_cube_handle: Gpu_Image_Handle,
	fallback_cube_view:   vk.ImageView,

	// Depth attachment, lifetime bound to the swapchain extent.
	depth_image:      vk.Image,
	depth_image_view: vk.ImageView,
	// DEPTH-only views for descriptor sampling: a combined depth/stencil view
	// cannot be bound as a sampled image.
	depth_sample_view: vk.ImageView,
	depth_allocation: vma.Allocation,
	depth_format:     vk.Format,
	depth_handle:     Gpu_Image_Handle,

	// Multisampled depth sibling, resolved into depth_image (which every post
	// effect and Hi-Z consume) at the end of the geometry pass.
	depth_msaa_image:      vk.Image,
	depth_msaa_view:       vk.ImageView,
	depth_msaa_sample_view: vk.ImageView,
	depth_msaa_allocation: vma.Allocation,
	depth_msaa_handle:     Gpu_Image_Handle,
	depth_msaa_layout:     vk.ImageLayout,

	// Geometry-pass sample count, snapped to 1 when the device or targets cannot
	// honour the requested Msaa* mode.
	msaa_samples: u32,

	// MSAA resolve: one fullscreen pass averages the colour samples and writes
	// the closest depth sample into the single-sample targets.
	msaa_resolve_pipeline: rawptr,
	msaa_resolve_vertex:   rawptr,
	msaa_resolve_fragment: rawptr,
	msaa_resolve_layout:   vk.DescriptorSetLayout,
	msaa_resolve_pool:     vk.DescriptorPool,
	msaa_resolve_set:      vk.DescriptorSet,

	// Selection outline: the depth attachment's stencil aspect carries the marks;
	// drawing inside the main geometry scope lets the mark pass depth-test.
	pipeline_outline_mark:      rawptr,
	pipeline_outline_composite: rawptr,
	outline_mark_shader:        rawptr,
	outline_composite_vertex:   rawptr,
	outline_composite_fragment: rawptr,
	// Entities drawn with the outline (the selected object's subtree).
	selection_outline_entities: [TR_OUTLINE_MAX_ENTITIES]u32,
	selection_outline_count:    u32,

	identity_index_buffer:     vk.Buffer,
	identity_index_allocation: vma.Allocation,

	initialized: bool,
}

@(private)
VULKAN_TRADITIONAL_STATE: Vulkan_Traditional_State

// traditional_static_vertices_active reports whether this frame can use the
// static-vertex pipeline set: the scene must contain no skinned or animated
// instances, and the static pipelines must have built successfully.
@(private)
traditional_static_vertices_active :: proc() -> bool {
	if VULKAN_TRADITIONAL_STATE.pipeline_opaque_static == nil do return false
	gpu := &MODULE_STATE_VALUE.gpu
	// frame_has_skinned is set only when a live instance actually resolved a
	// skinned model (Gpu_Skin.odin); skin_instance_count is the draw-slot count
	// and is non-zero for every scene.
	return !gpu.frame_has_skinned
}

// traditional_pick returns the static-vertex sibling when this frame is fully
// static and the sibling built, else the full-vertex pipeline. Both are rawptr
// handles; callers resolve via vulkan_pipeline_vk.
@(private)
traditional_pick :: proc(full, static: rawptr) -> rawptr {
	if static != nil && traditional_static_vertices_active() do return static
	return full
}

// TR_BUCKET_TRADITIONAL_FIRST / _LAST mark the inclusive range of traditional
// bucket indices (PIPELINE_TRADITIONAL == 0).
TR_BUCKET_TRADITIONAL_FIRST :: 0
TR_BUCKET_TRADITIONAL_LAST  :: 3

// Byte width of the TraditionalMeshletPassPC push-constant block as the shader
// sees it.
TR_PC_BYTE_SIZE :: u32(size_of(PC_Traditional_Meshlet_Pass))

// vulkan_traditional_render_extent is the internal render resolution: the
// swapchain extent scaled by render_scale and rounded to whole pixels. The
// depth attachment, HDR / bloom targets, Hi-Z pyramid, Forward+ tile grid and
// geometry viewport all derive from it; only the final composite writes the
// full-size swapchain image.
vulkan_traditional_render_extent :: proc() -> vk.Extent2D {
	extent := VULKAN_STATE.swapchain.extent
	if extent.width == 0 || extent.height == 0 do return extent

	scale := render_scale_sanitize(MODULE_STATE_VALUE.settings.render_scale)
	if scale < 0.999 {
		extent = vk.Extent2D {
			width  = max(u32(f32(extent.width) * scale + 0.5), 1),
			height = max(u32(f32(extent.height) * scale + 0.5), 1),
		}
	}

	// The editor clips the 3D scene to the viewport cell; render at the clip
	// resolution so the camera aspect, post targets and tile grid all follow it.
	clip := scene_clip_rect(extent)
	if clip.extent.width > 0 && clip.extent.height > 0 {
		return clip.extent
	}
	return extent
}

// Pass ids written into PC.material_render_type: the fragment shader discards
// geometry belonging to the other pass.
TR_PASS_OPAQUE :: u32(1)
TR_PASS_TRANSPARENT :: u32(2)

// Render modes written into PC.render_mode. Zero is the indirect path, which
// appends gl_DrawIDARB to the descriptor offset; the shadow and sorted
// transparent passes name the descriptor directly.
TR_MODE_INDIRECT :: u32(0)
TR_MODE_SHADOW :: u32(1)
TR_MODE_DIRECT :: u32(2)
// Draws the selected entity expanded in screen space so the silhouette mark
// covers a few pixels around the object.
TR_MODE_OUTLINE :: u32(3)

// TR_OUTLINE_MAX_ENTITIES bounds how many entities of a selected object's
// subtree the outline tracks.
TR_OUTLINE_MAX_ENTITIES :: 64

// The vertex shader reads indices through a buffer_reference, so the
// fixed-function index buffer is only the draw-id pump. It must be an identity
// sequence: gl_VertexIndex then equals the element index the shader fetches.
// Draws keep firstIndex at 0 and name their model index base in the draw
// descriptor, so this only has to cover the largest single-LOD index count.
TR_IDENTITY_INDEX_COUNT :: 1 << 21

// TR_TRANSPARENT_MAX caps the CPU-sorted transparent pass, which is small by
// construction (glass, decals, foliage).
TR_TRANSPARENT_MAX :: 256

// TR_Transparent_Draw snapshots one transparent draw: the CPU mirrors of the
// asset pools belong to the loader thread and must not be read while recording.
TR_Transparent_Draw :: struct {
	// Indirect command / mesh-descriptor index.
	descriptor:    u32,
	entity:        u32,
	index_count:   u32,
	first_index:   u32,
	vertex_offset: i32,
	sort_key:      f32,
}

@(private)
TR_TRANSPARENT_DRAWS: [TR_TRANSPARENT_MAX]TR_Transparent_Draw

// TR_TRANSPARENT_COUNT is how many entries of TR_TRANSPARENT_DRAWS are live;
// TR_TRANSPARENT_VALID records whether that snapshot is usable this frame.
@(private)
TR_TRANSPARENT_COUNT: int

@(private)
TR_TRANSPARENT_VALID: bool

@(private)
TRADITIONAL_BACKFACE_CULL_ENV_INIT: bool
@(private)
TRADITIONAL_BACKFACE_CULL: bool

// traditional_backface_cull_enabled reports whether hardware culling of the
// away-facing side is used. On by default: the asset loader normalises every
// submesh's winding to its vertex normals, so one global cull side is correct
// for all assets. Set BF_GPU_BACKFACE_CULL=0 to fall back to the no-cull
// pipeline (the fragment shader still flips backface normals).
@(private)
traditional_backface_cull_enabled :: proc() -> bool {
	if !TRADITIONAL_BACKFACE_CULL_ENV_INIT {
		TRADITIONAL_BACKFACE_CULL_ENV_INIT = true
		env := os.get_env_alloc("BF_GPU_BACKFACE_CULL", context.temp_allocator)
		TRADITIONAL_BACKFACE_CULL = !(env == "0" || env == "off" || env == "false")
	}
	return TRADITIONAL_BACKFACE_CULL
}

// Lifecycle.

// vulkan_traditional_init compiles the traditional shaders, builds the
// graphics pipeline against the bindless descriptor layouts, and
// creates the depth attachment sized to the current swapchain extent.
// Returns false on any failure; the renderer falls back to a clear-only
// pass in that case.
//
// Called from within vulkan_init, so the guard checks the device
// handle rather than VULKAN_STATE.initialized (which is only flipped
// at the very end of vulkan_init).
vulkan_traditional_init :: proc() -> bool {
	if VULKAN_TRADITIONAL_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] traditional_init called twice; ignoring")
		return true
	}
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] traditional_init before Vulkan device creation")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] traditional_init before descriptor model init")
		return false
	}
	if VULKAN_STATE.swapchain.handle == {} {
		log.error("[BF_GPU/Vulkan] traditional_init before swapchain exists")
		return false
	}

	// The AA mode is fixed for the lifetime of the renderer: the geometry
	// pipelines and the multisampled targets are built once. Switching between
	// Msaa* and the other modes requires a restart (renderer_apply_settings logs
	// it).
	VULKAN_TRADITIONAL_STATE.msaa_samples =
		anti_aliasing_samples(MODULE_STATE_VALUE.settings.post.aa)

	if !vulkan_traditional_create_depth_attachment() {
		log.error("[BF_GPU/Vulkan] traditional: depth attachment creation failed")
		vulkan_traditional_shutdown()
		return false
	}

	// Build the resolve pipeline before the post chain (and its sky pipeline)
	// so the sample count it uses is already final. The descriptor set is
	// written later, once the post chain has created hdr_msaa.
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 {
		if !vulkan_traditional_build_msaa_resolve() {
			log.warn("[BF_GPU/Vulkan] traditional: MSAA resolve unavailable; falling back to single-sample")
			VULKAN_TRADITIONAL_STATE.msaa_samples = 1
		}
	}

	if !vulkan_post_chain_init() {
		log.error("[BF_GPU/Vulkan] traditional: post chain init failed")
		vulkan_traditional_shutdown()
		return false
	}

	// The post chain embeds the same sample count in the sky pipeline, so if
	// the MSAA colour target could not be created both sides must drop to 1.
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 && POST_CHAIN_STATE.hdr_msaa.image == {} {
		VULKAN_TRADITIONAL_STATE.msaa_samples = 1
	}
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 {
		vulkan_traditional_write_msaa_resolve_descriptor()
	}

	// Keeps the forward pass's environment binding well-formed when no HDRI
	// has been baked.
	if !vulkan_traditional_create_fallback_cube() {
		log.error("[BF_GPU/Vulkan] traditional: fallback environment cube failed")
		vulkan_traditional_shutdown()
		return false
	}

	if !vulkan_traditional_build_pipeline() {
		log.error("[BF_GPU/Vulkan] traditional: pipeline build failed")
		vulkan_traditional_shutdown()
		return false
	}

	if !vulkan_traditional_create_identity_indices() {
		log.error("[BF_GPU/Vulkan] traditional: identity index buffer failed")
		vulkan_traditional_shutdown()
		return false
	}

	// Optional directional shadow map. Failure only loses the shadow term.
	vulkan_shadow_init()

	VULKAN_TRADITIONAL_STATE.initialized = true
	VULKAN_TRADITIONAL_STATE.selection_outline_count = 0
	log.info("[BF_GPU/Vulkan] traditional indirect renderer initialized")
	return true
}

vulkan_traditional_shutdown :: proc() {
	// Idempotent: the failure paths in vulkan_traditional_init call this before
	// `initialized` is set, and the post chain may already be up.
	vulkan_shadow_shutdown()
	vulkan_traditional_destroy_pipelines()

	vulkan_traditional_destroy_msaa_resolve()
	vulkan_traditional_destroy_depth_attachment()
	vulkan_post_chain_shutdown()
	vulkan_traditional_destroy_fallback_cube()

	if VULKAN_TRADITIONAL_STATE.identity_index_buffer != {} {
		vma.DestroyBuffer(
			VULKAN_STATE.allocator,
			VULKAN_TRADITIONAL_STATE.identity_index_buffer,
			VULKAN_TRADITIONAL_STATE.identity_index_allocation,
		)
	}

	VULKAN_TRADITIONAL_STATE = {}
}

// vulkan_traditional_destroy_pipelines releases the geometry, outline, prepass
// and debug pipelines plus their shader modules, leaving the depth attachments,
// resolve pass, post chain, shadow cache and fallback resources alone.
@(private)
vulkan_traditional_destroy_pipelines :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	for p in ([]rawptr{
		state.pipeline_opaque,
		state.pipeline_opaque_cull_back,
		state.pipeline_transparent,
		state.pipeline_opaque_no_depth,
		state.pipeline_opaque_no_depth_cull_back,
		state.pipeline_depth_prepass,
		state.pipeline_opaque_static,
		state.pipeline_opaque_cull_back_static,
		state.pipeline_transparent_static,
		state.pipeline_opaque_no_depth_static,
		state.pipeline_opaque_no_depth_cull_back_static,
		state.pipeline_depth_prepass_static,
		state.pipeline_wireframe_opaque,
		state.pipeline_wireframe_transparent,
		state.pipeline_overdraw,
		state.pipeline_outline_mark,
		state.pipeline_outline_composite,
	}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{
		state.vertex_shader,
		state.vertex_shader_static,
		state.fragment_shader,
		state.depth_prepass_shader,
		state.overdraw_shader,
		state.outline_mark_shader,
		state.outline_composite_vertex,
		state.outline_composite_fragment,
	}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
	state.pipeline_opaque                = nil
	state.pipeline_opaque_cull_back      = nil
	state.pipeline_transparent           = nil
	state.pipeline_opaque_no_depth       = nil
	state.pipeline_opaque_no_depth_cull_back = nil
	state.pipeline_depth_prepass         = nil
	state.pipeline_opaque_static         = nil
	state.pipeline_opaque_cull_back_static = nil
	state.pipeline_transparent_static      = nil
	state.pipeline_opaque_no_depth_static  = nil
	state.pipeline_opaque_no_depth_cull_back_static = nil
	state.pipeline_depth_prepass_static    = nil
	state.pipeline_wireframe_opaque      = nil
	state.pipeline_wireframe_transparent = nil
	state.pipeline_overdraw              = nil
	state.pipeline_outline_mark          = nil
	state.pipeline_outline_composite     = nil
	state.vertex_shader                  = nil
	state.vertex_shader_static           = nil
	state.fragment_shader                = nil
	state.depth_prepass_shader           = nil
	state.overdraw_shader                = nil
	state.outline_mark_shader            = nil
	state.outline_composite_vertex       = nil
	state.outline_composite_fragment     = nil
	state.outline_failed                = false
	state.wireframe_failed              = false
	state.overdraw_failed               = false
}

// vulkan_traditional_set_msaa_samples switches the geometry sample count at
// runtime, rebuilding exactly the state that bakes the count: the multisampled
// depth attachment, the resolve pass, the geometry pipelines, hdr_msaa and the
// sky pipeline. The single-sample depth, shadow maps, buffers and descriptor
// sets survive, so Hi-Z and every bindless index stay valid.
//
// The caller must have drained the GPU and must not be recording a frame;
// vulkan_apply_pending_aa_mode does both.
vulkan_traditional_set_msaa_samples :: proc(samples: u32) -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	if !state.initialized do return false
	if samples != 1 && samples != 2 && samples != 4 {
		log.warnf("[BF_GPU/Vulkan] traditional: %dx MSAA is not a supported count", samples)
		return false
	}
	if state.msaa_samples == samples &&
	   (samples == 1 || (state.depth_msaa_image != {} && POST_CHAIN_STATE.hdr_msaa.image != {})) {
		return true
	}

	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 do return false

	vulkan_traditional_destroy_pipelines()
	vulkan_traditional_destroy_msaa_resolve()
	vulkan_traditional_destroy_msaa_depth_attachment()

	state.msaa_samples = samples
	if samples > 1 {
		if !vulkan_traditional_create_msaa_depth_attachment(extent) {
			log.warn("[BF_GPU/Vulkan] traditional: MSAA depth unavailable; falling back to single-sample")
			state.msaa_samples = 1
		}
	}
	if state.msaa_samples > 1 && !vulkan_traditional_build_msaa_resolve() {
		log.warn("[BF_GPU/Vulkan] traditional: MSAA resolve unavailable; falling back to single-sample")
		vulkan_traditional_destroy_msaa_resolve()
		vulkan_traditional_destroy_msaa_depth_attachment()
		state.msaa_samples = 1
	}

	// hdr_msaa mirrors the count; the sky pipeline is built against it.
	vulkan_post_chain_rebuild_msaa_target()
	if state.msaa_samples > 1 && POST_CHAIN_STATE.hdr_msaa.image == {} {
		log.warn("[BF_GPU/Vulkan] traditional: MSAA colour target unavailable; falling back to single-sample")
		vulkan_traditional_destroy_msaa_resolve()
		vulkan_traditional_destroy_msaa_depth_attachment()
		state.msaa_samples = 1
	}
	vulkan_post_chain_rebuild_sky_pipeline()

	if !vulkan_traditional_build_pipeline() && state.msaa_samples > 1 {
		log.warn("[BF_GPU/Vulkan] traditional: multisampled pipeline rebuild failed; falling back to single-sample")
		vulkan_traditional_destroy_pipelines()
		vulkan_traditional_destroy_msaa_resolve()
		vulkan_traditional_destroy_msaa_depth_attachment()
		state.msaa_samples = 1
		vulkan_post_chain_rebuild_msaa_target()
		vulkan_post_chain_rebuild_sky_pipeline()
	}
	if state.pipeline_opaque == nil || state.pipeline_transparent == nil {
		log.error("[BF_GPU/Vulkan] traditional: pipeline rebuild failed after the AA switch")
		return false
	}

	if state.msaa_samples > 1 {
		vulkan_traditional_write_msaa_resolve_descriptor()
	}

	log.infof("[BF_GPU/Vulkan] traditional: anti-aliasing switched live to %dx MSAA", state.msaa_samples)
	return true
}

// vulkan_apply_pending_aa_mode consumes a pending AA change at the start of a
// frame. The rebuild destroys images and pipelines that in-flight submissions
// may still reference, so the GPU is drained first. Run from the upload stage,
// before any command buffer is recorded.
vulkan_apply_pending_aa_mode :: proc() {
	if VULKAN_STATE.device == nil do return
	if !VULKAN_TRADITIONAL_STATE.initialized do return

	mode := MODULE_STATE_VALUE.settings.post.aa
	want := anti_aliasing_samples(mode)
	if want == VULKAN_TRADITIONAL_STATE.msaa_samples do return

	vk.DeviceWaitIdle(VULKAN_STATE.device)

	// The proxy pass bakes the sample count; tear it down so it lazily re-inits
	// against the new targets on the next recorded frame.
	vulkan_imposter_shutdown()

	// The debug line pipeline is drawn inside the geometry scope and bakes the
	// same sample count.
	vulkan_debug_shutdown()
	ok := vulkan_traditional_set_msaa_samples(want)
	_ = vulkan_debug_init()

	got := vulkan_traditional_msaa_samples()
	if !ok {
		log.errorf("[BF_GPU] anti-aliasing switch to %v failed; renderer state is degraded", mode)
	} else if got != want {
		log.warnf("[BF_GPU] anti-aliasing: %v wants %dx MSAA; running at %dx", mode, want, got)
	}
}

// vulkan_traditional_initialized exposes the state flag for tests and the frame
// recording path.
vulkan_traditional_initialized :: proc() -> bool {
	return VULKAN_TRADITIONAL_STATE.initialized
}

// vulkan_traditional_msaa_samples returns the geometry-pass sample count the
// current pipelines and attachments were built for (1 when MSAA is off or was
// rejected).
vulkan_traditional_msaa_samples :: proc() -> u32 {
	samples := VULKAN_TRADITIONAL_STATE.msaa_samples
	if samples > 1 do return samples
	return 1
}

// vulkan_traditional_msaa_active reports whether the geometry pass renders
// multisampled this frame: the requested count, both MSAA targets and the
// resolve pipeline all have to be present.
vulkan_traditional_msaa_active :: proc() -> bool {
	st := &VULKAN_TRADITIONAL_STATE
	return st.msaa_samples > 1 &&
		st.depth_msaa_image != {} && st.depth_msaa_view != {} &&
		POST_CHAIN_STATE.hdr_msaa.image != {} && POST_CHAIN_STATE.hdr_msaa.view != {} &&
		st.msaa_resolve_pipeline != nil
}

// vulkan_traditional_geometry_ready reports whether the geometry pass has
// everything it needs to record; the shadow and traditional pass builders gate
// on it identically.
vulkan_traditional_geometry_ready :: proc() -> bool {
	return VULKAN_TRADITIONAL_STATE.initialized &&
		VULKAN_TRADITIONAL_STATE.pipeline_opaque != nil &&
		VULKAN_TRADITIONAL_STATE.pipeline_transparent != nil &&
		VULKAN_TRADITIONAL_STATE.depth_image != {} &&
		VULKAN_TRADITIONAL_STATE.depth_image_view != {}
}

@(private)
vulkan_traditional_create_identity_indices :: proc() -> bool {
	size := vk.DeviceSize(TR_IDENTITY_INDEX_COUNT * size_of(u32))

	// The fixed-function index buffer is read by the GPU for every indexed draw,
	// so it must live in device-local memory. A CPU_ONLY (host-visible) buffer
	// here makes every index fetch traverse PCIe and dominates geometry cost.
	vbuf, ok := vulkan_create_buffer(
		size,
		{.INDEX_BUFFER, .TRANSFER_DST, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !ok do return false

	indices := make([]u32, TR_IDENTITY_INDEX_COUNT, context.temp_allocator)
	for i in 0 ..< TR_IDENTITY_INDEX_COUNT do indices[i] = u32(i)
	staging, staging_alloc, staging_ok := vulkan_create_staging_buffer(raw_data(indices), u64(size))
	delete(indices, context.temp_allocator)
	if !staging_ok {
		vulkan_destroy_buffer_now(&vbuf)
		return false
	}

	pool := vulkan_asset_upload_pool()
	if pool == {} {
		vulkan_destroy_staging_buffer(staging, staging_alloc)
		vulkan_destroy_buffer_now(&vbuf)
		return false
	}

	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(VULKAN_STATE.device, &alloc_info, &cmd) != .SUCCESS {
		vulkan_destroy_staging_buffer(staging, staging_alloc)
		vulkan_destroy_buffer_now(&vbuf)
		return false
	}

	submitted := false
	if vulkan_begin_command_buffer(cmd) {
		copy := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = size}
		vk.CmdCopyBuffer(cmd, staging, vbuf.buffer, 1, &copy)
		record_buffer_upload_barrier(cmd, vbuf.buffer, 0, size)
		if vulkan_end_command_buffer(cmd) {
			submitted = vulkan_submit_graphics_and_wait(cmd)
		}
	}
	vk.FreeCommandBuffers(VULKAN_STATE.device, pool, 1, &cmd)
	vulkan_destroy_staging_buffer(staging, staging_alloc)
	if !submitted {
		vulkan_destroy_buffer_now(&vbuf)
		return false
	}

	VULKAN_TRADITIONAL_STATE.identity_index_buffer = vbuf.buffer
	VULKAN_TRADITIONAL_STATE.identity_index_allocation = vbuf.allocation
	return true
}

// vulkan_traditional_depth_view_for_frame returns the shared depth image view
// (zero before the depth attachment is initialized).
vulkan_traditional_depth_view_for_frame :: proc() -> vk.ImageView {
	if !VULKAN_TRADITIONAL_STATE.initialized do return {}
	return VULKAN_TRADITIONAL_STATE.depth_image_view
}

// Depth attachment.

// vulkan_traditional_create_depth_attachment creates the D32_SFLOAT_S8_UINT
// depth target sized to the internal render extent.
vulkan_traditional_create_depth_attachment :: proc() -> bool {
	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 {
		log.error("[BF_GPU/Vulkan] traditional: cannot create depth at zero extent")
		return false
	}

	desc := image_description_default(
		.D32_Sfloat_S8_Uint,
		{width = extent.width, height = extent.height},
		{.Depth_Stencil_Attachment, .Sampled},
	)
	// Register the depth image in the backend handle map so the view validation
	// can resolve the handle; the backend path keeps this symmetric with the
	// destruction path.
	img_handle := vulkan_backend_create_image(desc)
	if img_handle == Gpu_Image_Handle(0) {
		log.error("[BF_GPU/Vulkan] traditional: depth image creation failed")
		return false
	}
	img_entry, img_ok := VULKAN_IMAGE_MAP[img_handle]
	if !img_ok || img_entry == nil {
		log.error("[BF_GPU/Vulkan] traditional: depth image not registered")
		return false
	}
	vimg := img_entry

	view_desc := image_view_description_default(
		img_handle,
		.View_2D,
		.D32_Sfloat_S8_Uint,
	)
	view_desc.base_mip = 0
	view_desc.mip_count = 1
	view_desc.base_layer = 0
	view_desc.layer_count = 1

	view, view_ok := vulkan_create_image_view_for_image(img_entry, view_desc)
	if !view_ok || view == {} {
		log.error("[BF_GPU/Vulkan] traditional: depth image view creation failed")
		vulkan_backend_destroy_image(img_handle)
		return false
	}
	sample_view, sample_ok := vulkan_create_image_view_for_image(img_entry, view_desc, {.DEPTH})
	if !sample_ok || sample_view == {} {
		log.error("[BF_GPU/Vulkan] traditional: depth sample view creation failed")
		vk.DestroyImageView(VULKAN_STATE.device, view, nil)
		vulkan_backend_destroy_image(img_handle)
		return false
	}

	VULKAN_TRADITIONAL_STATE.depth_image       = vimg.image
	VULKAN_TRADITIONAL_STATE.depth_image_view  = view
	VULKAN_TRADITIONAL_STATE.depth_sample_view = sample_view
	VULKAN_TRADITIONAL_STATE.depth_allocation  = vimg.allocation
	VULKAN_TRADITIONAL_STATE.depth_format      = vimg.format
	VULKAN_TRADITIONAL_STATE.depth_handle      = img_handle

	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 {
		if !vulkan_traditional_create_msaa_depth_attachment(extent) {
			log.warn("[BF_GPU/Vulkan] traditional: MSAA depth attachment unavailable; falling back to single-sample")
			VULKAN_TRADITIONAL_STATE.msaa_samples = 1
		}
	}

	log.infof(
		"[BF_GPU/Vulkan] traditional depth attachment: %dx%d, format=%v samples=%d",
		extent.width, extent.height, vimg.format, vulkan_traditional_msaa_samples(),
	)
	return true
}

// vulkan_traditional_create_msaa_depth_attachment creates the multisampled
// depth sibling of depth_image; the post chain creates the matching colour
// target (hdr_msaa) and the resolve folds both into the single-sample targets.
@(private)
vulkan_traditional_create_msaa_depth_attachment :: proc(extent: vk.Extent2D) -> bool {
	samples := VULKAN_TRADITIONAL_STATE.msaa_samples
	desc := image_description_default(
		.D32_Sfloat_S8_Uint,
		{width = extent.width, height = extent.height},
		{.Depth_Stencil_Attachment, .Sampled},
	)
	desc.samples = samples

	handle := vulkan_backend_create_image(desc)
	if handle == Gpu_Image_Handle(0) {
		log.error("[BF_GPU/Vulkan] traditional: MSAA depth image creation failed")
		return false
	}
	entry, ok := VULKAN_IMAGE_MAP[handle]
	if !ok || entry == nil {
		log.error("[BF_GPU/Vulkan] traditional: MSAA depth image not registered")
		vulkan_backend_destroy_image(handle)
		return false
	}

	view_desc := image_view_description_default(handle, .View_2D, .D32_Sfloat_S8_Uint)
	view_desc.base_mip    = 0
	view_desc.mip_count   = 1
	view_desc.base_layer  = 0
	view_desc.layer_count = 1
	view_desc.samples     = samples
	view, view_ok := vulkan_create_image_view_for_image(entry, view_desc)
	if !view_ok || view == {} {
		log.error("[BF_GPU/Vulkan] traditional: MSAA depth view creation failed")
		vulkan_backend_destroy_image(handle)
		return false
	}
	sample_view, sample_ok := vulkan_create_image_view_for_image(entry, view_desc, {.DEPTH})
	if !sample_ok || sample_view == {} {
		log.error("[BF_GPU/Vulkan] traditional: MSAA depth sample view creation failed")
		vk.DestroyImageView(VULKAN_STATE.device, view, nil)
		vulkan_backend_destroy_image(handle)
		return false
	}

	VULKAN_TRADITIONAL_STATE.depth_msaa_image      = entry.image
	VULKAN_TRADITIONAL_STATE.depth_msaa_view       = view
	VULKAN_TRADITIONAL_STATE.depth_msaa_sample_view = sample_view
	VULKAN_TRADITIONAL_STATE.depth_msaa_allocation = entry.allocation
	VULKAN_TRADITIONAL_STATE.depth_msaa_handle     = handle
	VULKAN_TRADITIONAL_STATE.depth_msaa_layout     = .UNDEFINED
	return true
}

@(private)
vulkan_traditional_destroy_msaa_depth_attachment :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	if state.depth_msaa_sample_view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, state.depth_msaa_sample_view, nil)
	}
	if state.depth_msaa_view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, state.depth_msaa_view, nil)
	}
	if state.depth_msaa_handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(state.depth_msaa_handle)
	}
	state.depth_msaa_image      = {}
	state.depth_msaa_view       = {}
	state.depth_msaa_sample_view = {}
	state.depth_msaa_allocation = nil
	state.depth_msaa_handle     = Gpu_Image_Handle(0)
	state.depth_msaa_layout     = {}
}

// vulkan_traditional_destroy_depth_attachment releases the depth image + view.
// Safe from a partial-init failure path; safe to call multiple times.
vulkan_traditional_destroy_depth_attachment :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	vulkan_traditional_destroy_msaa_depth_attachment()
	if state.depth_sample_view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, state.depth_sample_view, nil)
	}
	if state.depth_image_view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, state.depth_image_view, nil)
	}
	// The image is owned by the backend (registered through the
	// handle map); destroy via the backend path so the VMA
	// allocation and the map entry are both released.
	if state.depth_handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(state.depth_handle)
	}
	state.depth_image = {}
	state.depth_image_view = {}
	state.depth_sample_view = {}
	state.depth_allocation = nil
	state.depth_format = {}
	state.depth_handle = Gpu_Image_Handle(0)
}

// vulkan_traditional_recreate_depth_attachment is the swapchain recreation
// hook: tears down the depth image + view and rebuilds at the new extent. On
// failure the state stays half-broken; the frame path checks the view handle
// and skips the rendering scope.
vulkan_traditional_recreate_depth_attachment :: proc() {
	if !VULKAN_TRADITIONAL_STATE.initialized do return
	vulkan_traditional_destroy_depth_attachment()
	if !vulkan_traditional_create_depth_attachment() {
		log.error("[BF_GPU/Vulkan] traditional: failed to recreate depth attachment")
	}
	vulkan_post_chain_recreate()
	// The post chain recreated hdr_msaa; rebind the resolve descriptor to the
	// new colour/depth views.
	if vulkan_traditional_msaa_active() {
		vulkan_traditional_write_msaa_resolve_descriptor()
	}
}

// MSAA resolve.

// vulkan_traditional_build_msaa_resolve compiles the resolve shaders and builds
// the fullscreen pipeline that folds the multisampled colour and depth
// attachments into hdr and depth_image. Descriptor contents are written later.
@(private)
vulkan_traditional_build_msaa_resolve :: proc() -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	if VULKAN_STATE.device == nil do return false

	vert := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Post/Fullscreen.vert", context.temp_allocator),
		strings.clone_to_cstring("vertex", context.temp_allocator),
	)
	if vert == nil {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve vertex shader failed")
		return false
	}
	frag := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Post/MSAAResolve.frag", context.temp_allocator),
		strings.clone_to_cstring("fragment", context.temp_allocator),
	)
	if frag == nil {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve fragment shader failed")
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	bindings: [2]vk.DescriptorSetLayoutBinding
	for i in 0 ..< len(bindings) {
		bindings[i] = vk.DescriptorSetLayoutBinding {
			binding         = u32(i),
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		}
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = u32(len(bindings)),
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(VULKAN_STATE.device, &layout_info, nil, &state.msaa_resolve_layout) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve set layout failed")
		vulkan_backend_destroy_shader_impl(vert)
		vulkan_backend_destroy_shader_impl(frag)
		return false
	}

	pool_size := [1]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = u32(len(bindings))},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = 1,
		poolSizeCount = 1,
		pPoolSizes    = &pool_size[0],
	}
	if vk.CreateDescriptorPool(VULKAN_STATE.device, &pool_info, nil, &state.msaa_resolve_pool) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve pool failed")
		vulkan_backend_destroy_shader_impl(vert)
		vulkan_backend_destroy_shader_impl(frag)
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, state.msaa_resolve_layout, nil)
		state.msaa_resolve_layout = {}
		return false
	}

	layouts := [1]vk.DescriptorSetLayout{state.msaa_resolve_layout}
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = state.msaa_resolve_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &layouts[0],
	}
	if vk.AllocateDescriptorSets(VULKAN_STATE.device, &alloc_info, &state.msaa_resolve_set) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve set allocation failed")
		vulkan_backend_destroy_shader_impl(vert)
		vulkan_backend_destroy_shader_impl(frag)
		vk.DestroyDescriptorPool(VULKAN_STATE.device, state.msaa_resolve_pool, nil)
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, state.msaa_resolve_layout, nil)
		state.msaa_resolve_pool = {}
		state.msaa_resolve_layout = {}
		return false
	}

	formats := [1]vk.Format{image_format_to_vk(post_chain_hdr_format())}
	set_layouts := [1]vk.DescriptorSetLayout{state.msaa_resolve_layout}
	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.MSAAResolve",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = u32(size_of(u32)),
		descriptor_set_layouts = set_layouts[:],
		color_formats          = formats[:],
		depth_format           = state.depth_format,
		// Vulkan ignores depthWriteEnable when the depth test is disabled, so the
		// resolve would clear depth to 1.0 and never store gl_FragDepth. That left
		// the post chain (fog, GTAO, Hi-Z) seeing the whole scene as sky under
		// MSAA. Enable the test (compare is ALWAYS at test=false, LESS_OR_EQUAL
		// here, and the target is cleared to 1.0) so the resolved depth lands.
		depth_test             = true,
		depth_write            = true,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
		uses_classic_sets      = true,
	}
	pipeline := vulkan_create_graphics_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve pipeline failed")
		vulkan_backend_destroy_shader_impl(vert)
		vulkan_backend_destroy_shader_impl(frag)
		vk.DestroyDescriptorPool(VULKAN_STATE.device, state.msaa_resolve_pool, nil)
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, state.msaa_resolve_layout, nil)
		state.msaa_resolve_pool = {}
		state.msaa_resolve_layout = {}
		return false
	}

	state.msaa_resolve_vertex   = vert
	state.msaa_resolve_fragment = frag
	state.msaa_resolve_pipeline = pipeline
	log.info("[BF_GPU/Vulkan] traditional: MSAA resolve pipeline built")
	return true
}

@(private)
vulkan_traditional_destroy_msaa_resolve :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	if state.msaa_resolve_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(state.msaa_resolve_pipeline)
	}
	if state.msaa_resolve_vertex != nil do vulkan_backend_destroy_shader_impl(state.msaa_resolve_vertex)
	if state.msaa_resolve_fragment != nil do vulkan_backend_destroy_shader_impl(state.msaa_resolve_fragment)
	if state.msaa_resolve_pool != {} && VULKAN_STATE.device != nil {
		vk.DestroyDescriptorPool(VULKAN_STATE.device, state.msaa_resolve_pool, nil)
	}
	if state.msaa_resolve_layout != {} && VULKAN_STATE.device != nil {
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, state.msaa_resolve_layout, nil)
	}
	state.msaa_resolve_pipeline = nil
	state.msaa_resolve_vertex   = nil
	state.msaa_resolve_fragment = nil
	state.msaa_resolve_pool     = {}
	state.msaa_resolve_layout   = {}
	state.msaa_resolve_set      = {}
}

@(private)
vulkan_traditional_write_msaa_resolve_descriptor :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	if state.msaa_resolve_set == {} do return
	if POST_CHAIN_STATE.hdr_msaa.view == {} || state.depth_msaa_view == {} do return

	sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[POST_CHAIN_STATE.post_depth_sampler]; ok do sampler = s

	depth_sample := state.depth_msaa_sample_view
	if depth_sample == {} do depth_sample = state.depth_msaa_view
	infos := [2]vk.DescriptorImageInfo {
		{sampler = sampler, imageView = POST_CHAIN_STATE.hdr_msaa.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = depth_sample, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL},
	}
	writes: [2]vk.WriteDescriptorSet
	for i in 0 ..< len(writes) {
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = state.msaa_resolve_set,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(VULKAN_STATE.device, u32(len(writes)), &writes[0], 0, nil)
}

// vulkan_traditional_record_msaa_resolve resolves hdr_msaa + depth_msaa into the
// single-sample hdr + depth_image the post chain and Hi-Z read. It performs the
// full set of layout transitions around its rendering scope.
@(private)
vulkan_traditional_record_msaa_resolve :: proc(cmd: vk.CommandBuffer) -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	st := &POST_CHAIN_STATE
	pipeline, layout := vulkan_pipeline_vk(state.msaa_resolve_pipeline)
	if pipeline == {} || layout == {} do return false

	// Multisampled sources -> sampled layouts.
	post_chain_transition_color(cmd, st.hdr_msaa.image, st.hdr_msaa.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.hdr_msaa.layout = .SHADER_READ_ONLY_OPTIMAL
	vulkan_traditional_transition_depth_image(cmd, state.depth_msaa_image, state.depth_msaa_layout, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
	state.depth_msaa_layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL

	// Single-sample destinations -> attachment layouts.
	post_chain_transition_color(cmd, st.hdr.image, st.hdr.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.hdr.layout = .COLOR_ATTACHMENT_OPTIMAL
	vulkan_traditional_transition_depth_image(cmd, state.depth_image, .UNDEFINED, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)

	extent := st.render_extent
	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = st.hdr.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0, 0, 0, 1}}},
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = state.depth_image_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
	}
	// The depth format is combined, so dynamic rendering expects a stencil
	// attachment whenever the depth attachment declares one. The resolve never
	// touches stencil, so both ops are DONT_CARE.
	stencil_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = state.depth_image_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .DONT_CARE,
		storeOp     = .DONT_CARE,
	}
	rendering_info := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D {
			offset = vk.Offset2D{x = 0, y = 0},
			extent = extent,
		},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &color_attachment,
		pDepthAttachment     = &depth_attachment,
		pStencilAttachment   = &stencil_attachment,
	}
	vk.CmdBeginRendering(cmd, &rendering_info)
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)

	viewport := vk.Viewport {
		x = 0, y = 0,
		width    = f32(extent.width),
		height   = f32(extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)

	if state.msaa_resolve_set != {} {
		sets := [1]vk.DescriptorSet{state.msaa_resolve_set}
		vk.CmdBindDescriptorSets(cmd, .GRAPHICS, layout, 0, 1, &sets[0], 0, nil)
	}
	samples := state.msaa_samples
	vk.CmdPushConstants(cmd, layout, {.FRAGMENT}, 0, u32(size_of(u32)), transmute([^]u8)&samples)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(cmd)

	// Leave the single-sample targets in the layouts the rest of the frame
	// reads them in (Hi-Z and the post chain).
	post_chain_transition_color(cmd, st.hdr.image, st.hdr.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.hdr.layout = .SHADER_READ_ONLY_OPTIMAL
	vulkan_traditional_transition_depth_image(cmd, state.depth_image, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
	return true
}

// vulkan_traditional_destroy_fallback_cube releases the placeholder cube.
@(private)
vulkan_traditional_destroy_fallback_cube :: proc() {
	st := &VULKAN_TRADITIONAL_STATE
	if st.fallback_cube_view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, st.fallback_cube_view, nil)
	}
	if st.fallback_cube_handle != GPU_IMAGE_INVALID && st.fallback_cube_handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(st.fallback_cube_handle)
	}
	st.fallback_cube_handle = Gpu_Image_Handle(0)
	st.fallback_cube_view = {}
}

// vulkan_traditional_create_fallback_cube builds the 1x1x6 cube that keeps the
// forward pass's environment binding well-formed when nothing is baked.
@(private)
vulkan_traditional_create_fallback_cube :: proc() -> bool {
	st := &VULKAN_TRADITIONAL_STATE

	desc := image_description_default(.R16G16B16A16_Sfloat, {width = 1, height = 1}, {.Sampled})
	desc.array_layers = 6
	desc.cube = true
	handle := vulkan_backend_create_image(desc)
	if handle == GPU_IMAGE_INVALID {
		return false
	}
	entry, ok := VULKAN_IMAGE_MAP[handle]
	if !ok || entry == nil {
		vulkan_backend_destroy_image(handle)
		return false
	}

	view_desc := image_view_description_default(handle, .View_Cube, .R16G16B16A16_Sfloat)
	view_desc.base_layer = 0
	view_desc.layer_count = 6
	view_desc.mip_count = 1
	view, view_ok := vulkan_create_image_view_for_image(entry, view_desc)
	if !view_ok || view == {} {
		vulkan_backend_destroy_image(handle)
		return false
	}

	st.fallback_cube_handle = handle
	st.fallback_cube_view = view
	return true
}

// traditional_environment_sampled resolves the bound environment cubemaps to
// the Vulkan views + sampler the static combined samplers need. `ok` is false
// when no environment has been baked.
@(private)
traditional_environment_sampled :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &MODULE_STATE_VALUE.environment
	if env.view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

@(private)
traditional_environment_irradiance :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &MODULE_STATE_VALUE.environment
	if env.irradiance_view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.irradiance_view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

@(private)
traditional_environment_sky :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &MODULE_STATE_VALUE.environment
	if env.sky_view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.sky_view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

// vulkan_traditional_write_scene_sets refreshes this frame slot's per-pass
// shadow-map and environment descriptors for the forward pass. Called during
// recording, after the slot's previous submission was waited on.
@(private)
vulkan_traditional_write_scene_sets :: proc(slot: int) {
	env_view, env_sampler, _ := traditional_environment_sampled()
	irr_view, irr_sampler, irr_ok := traditional_environment_irradiance()
	if env_view == {} {
		env_view = VULKAN_TRADITIONAL_STATE.fallback_cube_view
		if s, ok := VULKAN_SAMPLER_MAP[POST_CHAIN_STATE.post_sampler]; ok do env_sampler = s
		irr_view = env_view
		irr_sampler = env_sampler
	}
	if !irr_ok {
		irr_view = env_view
		irr_sampler = env_sampler
	}

	shadow_view, shadow_sampler, shadow_ok := vulkan_shadow_static()
	if !shadow_ok {
		// Nothing rendered yet: point the binding at the environment cube. The
		// shader checks shadowEnabled before sampling, so the value is unused.
		shadow_view = env_view
		shadow_sampler = env_sampler
	}

	vulkan_descriptor_update_per_pass_scene(slot, shadow_view, shadow_sampler, env_view, env_sampler, irr_view, irr_sampler)
}

// vulkan_traditional_prepare_frame_sets refreshes this frame slot's per-pass
// and post descriptor sets. It must run before the slot's command buffer
// starts recording: updating a descriptor set that a recording command buffer
// already bound invalidates that buffer (VUID-vkEndCommandBuffer-...).
vulkan_traditional_prepare_frame_sets :: proc(slot: int) {
	vulkan_post_chain_prepare_frame_sets(slot)
	vulkan_traditional_write_scene_sets(slot)
}

// Pipeline construction.

// vulkan_traditional_release_outline_shaders releases the shader modules the
// selection-outline pipelines own; safe after a partial build.
@(private)
vulkan_traditional_release_outline_shaders :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	for s in ([]rawptr{
		state.outline_mark_shader,
		state.outline_composite_vertex,
		state.outline_composite_fragment,
	}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
	state.outline_mark_shader        = nil
	state.outline_composite_vertex   = nil
	state.outline_composite_fragment = nil
}

// vulkan_traditional_build_outline_pipelines builds the two pipelines the
// selection outline needs: a stencil mark pass that re-draws the selected
// entity (expanded, then normal) without writing colour, and a fullscreen
// composite that paints the ring where the stencil survived.
//
// Built lazily on the first selection (see renderer_deferred_pipelines_step).
// Returns false after a failure and latches `outline_failed` so the frame loop
// does not retry the compile.
@(private)
vulkan_traditional_build_outline_pipelines :: proc() -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	if state.pipeline_outline_mark != nil && state.pipeline_outline_composite != nil do return true
	if state.outline_failed do return false
	if state.vertex_shader == nil || state.depth_image_view == {} {
		state.outline_failed = true
		return false
	}

	mark_path := strings.clone_to_cstring(
		"Passes/Shading/Traditional/OutlineMark.frag",
		context.temp_allocator,
	)
	state.outline_mark_shader = vulkan_backend_compile_shader_impl(mark_path, "fragment")
	vert_path := strings.clone_to_cstring(
		"Passes/Shading/Traditional/OutlineComposite.vert",
		context.temp_allocator,
	)
	state.outline_composite_vertex = vulkan_backend_compile_shader_impl(vert_path, "vertex")
	frag_path := strings.clone_to_cstring(
		"Passes/Shading/Traditional/OutlineComposite.frag",
		context.temp_allocator,
	)
	state.outline_composite_fragment = vulkan_backend_compile_shader_impl(frag_path, "fragment")
	if state.outline_mark_shader == nil ||
	   state.outline_composite_vertex == nil ||
	   state.outline_composite_fragment == nil {
		log.warn("[BF_GPU/Vulkan] traditional: outline shaders unavailable; selection outline disabled")
		vulkan_traditional_release_outline_shaders()
		state.outline_failed = true
		return false
	}

	color_formats := [1]vk.Format{POST_CHAIN_STATE.hdr.format}
	set_layouts := vulkan_descriptor_pipeline_layouts()
	depth_format := state.depth_format
	samples := vulkan_traditional_msaa_samples()

	mark_desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.OutlineMark",
		vertex_shader          = state.vertex_shader,
		fragment_shader        = state.outline_mark_shader,
		push_constant_size     = TR_PC_BYTE_SIZE,
		descriptor_set_layouts = set_layouts,
		color_formats          = color_formats[:],
		depth_format           = depth_format,
		// Depth-test against the scene so occluded parts of the silhouette are not
		// marked; do not write depth.
		depth_test             = true,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = samples,
		alpha_to_coverage      = false,
		blend_enable           = false,
		no_color_write         = true,
		stencil_test           = true,
		stencil_compare        = .ALWAYS,
		stencil_pass_op        = .REPLACE,
		stencil_fail_op        = .KEEP,
		stencil_depth_fail_op  = .KEEP,
		stencil_compare_mask   = 0xFF,
		stencil_write_mask     = 0xFF,
	}
	mark := vulkan_create_graphics_pipeline(&mark_desc)
	if mark == nil {
		log.warn("[BF_GPU/Vulkan] traditional: outline mark pipeline failed")
		vulkan_traditional_release_outline_shaders()
		state.outline_failed = true
		return false
	}
	state.pipeline_outline_mark = mark

	composite_desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.OutlineComposite",
		vertex_shader          = state.outline_composite_vertex,
		fragment_shader        = state.outline_composite_fragment,
		push_constant_size     = 0,
		descriptor_set_layouts = nil,
		color_formats          = color_formats[:],
		depth_format           = depth_format,
		depth_test             = false,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = samples,
		blend_enable           = false,
		uses_classic_sets      = true,
		stencil_test           = true,
		stencil_compare        = .EQUAL,
		stencil_pass_op        = .KEEP,
		stencil_fail_op        = .KEEP,
		stencil_depth_fail_op  = .KEEP,
		stencil_compare_mask   = 0xFF,
		stencil_write_mask     = 0,
	}
	composite := vulkan_create_graphics_pipeline(&composite_desc)
	if composite == nil {
		log.warn("[BF_GPU/Vulkan] traditional: outline composite pipeline failed")
		vulkan_backend_destroy_pipeline_impl(mark)
		state.pipeline_outline_mark = nil
		vulkan_traditional_release_outline_shaders()
		state.outline_failed = true
		return false
	}
	state.pipeline_outline_composite = composite
	log.info("[BF_GPU/Vulkan] traditional: selection outline pipelines built")
	return true
}

// vulkan_traditional_build_wireframe_pipelines builds the fillModeNonSolid
// variants on demand when the Wireframe debug view is selected.
@(private)
vulkan_traditional_build_wireframe_pipelines :: proc() -> bool {
	when ODIN_DEBUG {
		state := &VULKAN_TRADITIONAL_STATE
		if state.pipeline_wireframe_opaque != nil && state.pipeline_wireframe_transparent != nil do return true
		if state.wireframe_failed do return false
		if !VULKAN_STATE.fill_mode_non_solid_available do return false
		if state.vertex_shader == nil || state.fragment_shader == nil {
			state.wireframe_failed = true
			return false
		}

		color_formats := [1]vk.Format{POST_CHAIN_STATE.hdr.format}
		set_layouts := vulkan_descriptor_pipeline_layouts()
		samples := vulkan_traditional_msaa_samples()
		base := Graphics_Pipeline_Description {
			vertex_shader          = state.vertex_shader,
			fragment_shader        = state.fragment_shader,
			push_constant_size     = TR_PC_BYTE_SIZE,
			descriptor_set_layouts = set_layouts,
			color_formats          = color_formats[:],
			depth_format           = state.depth_format,
			depth_test             = true,
			depth_write            = true,
			cull_mode              = {},
			front_face             = .CLOCKWISE,
			samples                = samples,
			alpha_to_coverage      = state.msaa_samples > 1,
			blend_enable           = false,
			polygon_mode           = .LINE,
		}

		wire_opaque_desc := base
		wire_opaque_desc.name = "BF_GPU.Traditional.Opaque.Wireframe"
		wire_opaque := vulkan_create_graphics_pipeline(&wire_opaque_desc)
		if wire_opaque == nil {
			log.warn("[BF_GPU/Vulkan] traditional: wireframe opaque pipeline failed")
			state.wireframe_failed = true
			return false
		}

		wire_trans_desc := base
		wire_trans_desc.name              = "BF_GPU.Traditional.Transparent.Wireframe"
		wire_trans_desc.depth_write       = false
		wire_trans_desc.blend_enable      = true
		wire_trans_desc.alpha_to_coverage = false
		wire_trans := vulkan_create_graphics_pipeline(&wire_trans_desc)
		if wire_trans == nil {
			log.warn("[BF_GPU/Vulkan] traditional: wireframe transparent pipeline failed")
			vulkan_backend_destroy_pipeline_impl(wire_opaque)
			state.wireframe_failed = true
			return false
		}

		state.pipeline_wireframe_opaque      = wire_opaque
		state.pipeline_wireframe_transparent = wire_trans
		return true
	}
	return false
}

// vulkan_traditional_build_overdraw_pipeline builds the additive overdraw
// variant on demand when the Overdraw debug view is selected.
@(private)
vulkan_traditional_build_overdraw_pipeline :: proc() -> bool {
	when ODIN_DEBUG {
		state := &VULKAN_TRADITIONAL_STATE
		if state.pipeline_overdraw != nil do return true
		if state.overdraw_failed do return false
		if state.vertex_shader == nil do return false

		overdraw_format := POST_CHAIN_STATE.overdraw.format
		if overdraw_format == .UNDEFINED || POST_CHAIN_STATE.overdraw.image == {} do return false

		overdraw_path := strings.clone_to_cstring("Passes/Debug/Overdraw.frag", context.temp_allocator)
		overdraw_frag := vulkan_backend_compile_shader_impl(overdraw_path, "fragment")
		if overdraw_frag == nil {
			state.overdraw_failed = true
			return false
		}

		overdraw_formats := [1]vk.Format{overdraw_format}
		overdraw_desc := Graphics_Pipeline_Description {
			name                   = "BF_GPU.Traditional.Overdraw",
			vertex_shader          = state.vertex_shader,
			fragment_shader        = overdraw_frag,
			push_constant_size     = TR_PC_BYTE_SIZE,
			descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
			color_formats          = overdraw_formats[:],
			depth_format           = .UNDEFINED,
			depth_test             = false,
			depth_write            = false,
			cull_mode              = {},
			front_face             = .CLOCKWISE,
			samples                = 1,
			blend_enable           = true,
			blend_additive         = true,
		}
		overdraw_pipeline := vulkan_create_graphics_pipeline(&overdraw_desc)
		if overdraw_pipeline == nil {
			log.warn("[BF_GPU/Vulkan] traditional: overdraw pipeline failed")
			vulkan_backend_destroy_shader_impl(overdraw_frag)
			state.overdraw_failed = true
			return false
		}

		state.pipeline_overdraw = overdraw_pipeline
		state.overdraw_shader  = overdraw_frag
		return true
	}
	return false
}

// Indices in the parallel base-pipeline batch.
@(private) TR_BUILD_OPAQUE               :: 0
@(private) TR_BUILD_CULL_BACK            :: 1
@(private) TR_BUILD_TRANSPARENT          :: 2
@(private) TR_BUILD_NO_DEPTH             :: 3
@(private) TR_BUILD_NO_DEPTH_CULL_BACK   :: 4
@(private) TR_BUILD_DEPTH_PREPASS        :: 5
// Static-vertex siblings (same fragment stages, TraditionalStatic.vert).
@(private) TR_BUILD_OPAQUE_STATIC              :: 6
@(private) TR_BUILD_CULL_BACK_STATIC           :: 7
@(private) TR_BUILD_TRANSPARENT_STATIC         :: 8
@(private) TR_BUILD_NO_DEPTH_STATIC            :: 9
@(private) TR_BUILD_NO_DEPTH_CULL_BACK_STATIC  :: 10
@(private) TR_BUILD_DEPTH_PREPASS_STATIC       :: 11
@(private) TR_BUILD_JOB_COUNT                  :: 12

// vulkan_traditional_build_pipeline compiles the vert + frag shaders and builds
// the base graphics pipelines in parallel. The outline / wireframe / overdraw
// variants are built lazily on demand (see
// vulkan_traditional_build_outline_pipelines and friends).
vulkan_traditional_build_pipeline :: proc() -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	vertex_path := strings.clone_to_cstring(
		"Passes/Shading/Common/Traditional.vert",
	)
	fragment_path := strings.clone_to_cstring(
		"Passes/Shading/Traditional/Traditional.frag",
		context.temp_allocator,
	)

	vert := vulkan_backend_compile_shader_impl(vertex_path, "vertex")
	if vert == nil {
		log.error("[BF_GPU/Vulkan] traditional: failed to compile Traditional.vert")
		return false
	}
	frag_defines: cstring = nil
	when ODIN_DEBUG {
		frag_defines = "BF_SHADING_DEBUG_VIEWS"
	}
	frag := vulkan_backend_compile_shader_impl_defines(fragment_path, "fragment", frag_defines)
	if frag == nil {
		log.error("[BF_GPU/Vulkan] traditional: failed to compile Traditional.frag")
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	vert_static := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Shading/Common/TraditionalStatic.vert"),
		"vertex",
	)
	if vert_static == nil {
		log.warn("[BF_GPU/Vulkan] traditional: TraditionalStatic.vert unavailable; static-vertex path disabled")
	}

	depth_frag: rawptr
	depth_fresh: bool
	depth_frag_path := strings.clone_to_cstring(
		"Passes/Shading/Traditional/TraditionalDepth.frag",
		context.temp_allocator,
	)
	depth_frag = vulkan_backend_compile_shader_impl(depth_frag_path, "fragment")
	if depth_frag == nil {
		log.warn("[BF_GPU/Vulkan] traditional: depth prepass shader unavailable; prepass disabled")
	} else {
		depth_fresh = true
	}

	layouts := vulkan_descriptor_pipeline_layouts()
	set_layouts := layouts
	push_constant_size := TR_PC_BYTE_SIZE
	depth_format := state.depth_format
	hdr_formats := [1]vk.Format{POST_CHAIN_STATE.hdr.format}
	samples := vulkan_traditional_msaa_samples()

	descs:   [TR_BUILD_JOB_COUNT]Graphics_Pipeline_Description
	results: [TR_BUILD_JOB_COUNT]rawptr
	job_count := TR_BUILD_JOB_COUNT

	base := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.Opaque",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = push_constant_size,
		descriptor_set_layouts = set_layouts,
		// The shading pipelines render into the scene-referred HDR target, not
		// the swapchain; the composite owns the swapchain format.
		color_formats          = hdr_formats[:],
		depth_format           = depth_format,
		depth_test             = true,
		depth_write            = true,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = samples,
		// Enabled whenever the pass is multisampled. Individual materials opt in
		// via MATERIAL_FLAG_ALPHA_TO_COVERAGE; a non-opted fragment writes alpha
		// 1.0 so coverage is unaffected. Ignored at samples == 1.
		alpha_to_coverage      = state.msaa_samples > 1,
		blend_enable           = false,
	}
	descs[TR_BUILD_OPAQUE] = base

	// Single-sided opaque with hardware culling of the away-facing side. The
	// authored winding makes the camera-facing face the shader's `!gl_FrontFacing`
	// side, so culling the away side is CULL_FRONT with the same frontFace as the
	// no-cull pipeline. Double-sided materials stay on the no-cull pipeline above;
	// the compact list separates them by class. Failure is non-fatal: the opaque
	// pass falls back to no-cull.
	cull_back_desc := base
	cull_back_desc.name      = "BF_GPU.Traditional.Opaque.CullBack"
	cull_back_desc.cull_mode = {.FRONT}
	descs[TR_BUILD_CULL_BACK] = cull_back_desc

	transparent_desc := base
	transparent_desc.name              = "BF_GPU.Traditional.Transparent"
	transparent_desc.depth_write       = false
	transparent_desc.blend_enable      = true
	// Blended transparency must not be coverage-masked.
	transparent_desc.alpha_to_coverage = false
	descs[TR_BUILD_TRANSPARENT] = transparent_desc

	// Depth prepass. Non-fatal: without it the shading pass keeps writing depth.
	no_depth_desc := base
	no_depth_desc.name        = "BF_GPU.Traditional.Opaque.NoDepth"
	no_depth_desc.depth_write = false
	// The opaque depth prepass wrote these fragments' depth, so the shading
	// pass only needs to shade where depth is exactly equal. EQUAL rejects
	// everything the prepass culled (including alpha-tested discard holes, which
	// never wrote depth) at early-Z, so hidden pixels never run the heavy
	// PCSS/IBL fragment shader.
	no_depth_desc.depth_compare = .EQUAL
	descs[TR_BUILD_NO_DEPTH] = no_depth_desc

	// Cull-back sibling for the single-sided opaque region when the depth prepass
	// already filled depth and the shading pass must not write it again.
	no_depth_back_desc := no_depth_desc
	no_depth_back_desc.name      = "BF_GPU.Traditional.Opaque.NoDepth.CullBack"
	no_depth_back_desc.cull_mode = {.FRONT}
	descs[TR_BUILD_NO_DEPTH_CULL_BACK] = no_depth_back_desc

	depth_desc := base
	if depth_fresh {
		depth_desc = Graphics_Pipeline_Description {
			name                   = "BF_GPU.Traditional.DepthPrepass",
			vertex_shader          = vert,
			fragment_shader        = depth_frag,
			push_constant_size     = push_constant_size,
			descriptor_set_layouts = set_layouts,
			color_formats          = nil,
			depth_format           = depth_format,
			depth_test             = true,
			depth_write            = true,
			cull_mode              = {},
			front_face             = .CLOCKWISE,
			samples                = samples,
			blend_enable           = false,
		}
	}
	descs[TR_BUILD_DEPTH_PREPASS] = depth_desc

	// Static-vertex siblings. When TraditionalStatic.vert failed to compile we
	// still populate the batch with valid descriptors and leave the stored
	// handles nil so the recorder falls back to the full vertex stage.
	static_opaque := base
	static_cull_back := cull_back_desc
	static_transparent := transparent_desc
	static_no_depth := no_depth_desc
	static_no_depth_back := no_depth_back_desc
	static_depth := depth_desc
	if vert_static != nil {
		static_opaque.vertex_shader = vert_static
		static_cull_back.vertex_shader = vert_static
		static_transparent.vertex_shader = vert_static
		static_no_depth.vertex_shader = vert_static
		static_no_depth_back.vertex_shader = vert_static
		static_depth.vertex_shader = vert_static
		static_opaque.name = "BF_GPU.Traditional.Opaque.Static"
		static_cull_back.name = "BF_GPU.Traditional.Opaque.CullBack.Static"
		static_transparent.name = "BF_GPU.Traditional.Transparent.Static"
		static_no_depth.name = "BF_GPU.Traditional.Opaque.NoDepth.Static"
		static_no_depth_back.name = "BF_GPU.Traditional.Opaque.NoDepth.CullBack.Static"
		static_depth.name = "BF_GPU.Traditional.DepthPrepass.Static"
	}
	descs[TR_BUILD_OPAQUE_STATIC]             = static_opaque
	descs[TR_BUILD_CULL_BACK_STATIC]          = static_cull_back
	descs[TR_BUILD_TRANSPARENT_STATIC]        = static_transparent
	descs[TR_BUILD_NO_DEPTH_STATIC]           = static_no_depth
	descs[TR_BUILD_NO_DEPTH_CULL_BACK_STATIC] = static_no_depth_back
	descs[TR_BUILD_DEPTH_PREPASS_STATIC]      = static_depth

	cache_data, _ := vulkan_load_pipeline_cache_file()
	defer if cache_data != nil do delete(cache_data)

	shared := Parallel_Build_Shared {
		graphics   = descs[:job_count],
		results    = results[:job_count],
		cache_data = cache_data,
	}
	parallel_build_run(&shared)

	state.vertex_shader                        = vert
	state.vertex_shader_static                 = nil
	if vert_static != nil && results[TR_BUILD_OPAQUE_STATIC] != nil {
		state.vertex_shader_static = vert_static
	}
	state.fragment_shader                      = frag
	state.pipeline_opaque                      = results[TR_BUILD_OPAQUE]
	state.pipeline_opaque_cull_back            = results[TR_BUILD_CULL_BACK]
	state.pipeline_transparent                 = results[TR_BUILD_TRANSPARENT]
	state.pipeline_opaque_no_depth             = results[TR_BUILD_NO_DEPTH]
	state.pipeline_opaque_no_depth_cull_back   = results[TR_BUILD_NO_DEPTH_CULL_BACK]
	if depth_fresh {
		state.pipeline_depth_prepass = results[TR_BUILD_DEPTH_PREPASS]
		state.pipeline_depth_prepass_static = results[TR_BUILD_DEPTH_PREPASS_STATIC]
		if state.pipeline_depth_prepass != nil {
			state.depth_prepass_shader = depth_frag
		} else {
			log.warn("[BF_GPU/Vulkan] traditional: depth prepass pipeline failed; prepass disabled")
			vulkan_backend_destroy_shader_impl(depth_frag)
		}
	}

	if results[TR_BUILD_OPAQUE_STATIC] != nil {
		state.pipeline_opaque_static                 = results[TR_BUILD_OPAQUE_STATIC]
		state.pipeline_opaque_cull_back_static       = results[TR_BUILD_CULL_BACK_STATIC]
		state.pipeline_transparent_static            = results[TR_BUILD_TRANSPARENT_STATIC]
		state.pipeline_opaque_no_depth_static        = results[TR_BUILD_NO_DEPTH_STATIC]
		state.pipeline_opaque_no_depth_cull_back_static = results[TR_BUILD_NO_DEPTH_CULL_BACK_STATIC]
	} else if vert_static != nil {
		// The batch would have failed the whole build; keep the full-vertex path.
		vulkan_backend_destroy_shader_impl(vert_static)
		state.vertex_shader_static = nil
	}

	if results[TR_BUILD_OPAQUE] == nil {
		log.error("[BF_GPU/Vulkan] traditional: opaque vkCreateGraphicsPipelines failed")
		vulkan_traditional_destroy_pipelines()
		return false
	}
	if results[TR_BUILD_TRANSPARENT] == nil {
		log.error("[BF_GPU/Vulkan] traditional: transparent vkCreateGraphicsPipelines failed")
		vulkan_traditional_destroy_pipelines()
		return false
	}
	if results[TR_BUILD_CULL_BACK] == nil {
		log.warn("[BF_GPU/Vulkan] traditional: cull-back opaque pipeline failed; single-sided uses no cull")
	}
	if results[TR_BUILD_NO_DEPTH] == nil {
		log.warn("[BF_GPU/Vulkan] traditional: no-depth opaque pipeline failed; prepass reuses the writing one")
	}

	log.info("[BF_GPU/Vulkan] traditional graphics pipelines built (opaque + transparent)")
	return true
}

// Frame recording.

// traditional_shading_flags packs the per-frame shading toggles into the push
// constant's `shading_flags` word (one place so shader and host cannot drift).
traditional_shading_flags :: proc() -> u32 {
	flags: u32 = 0
	if MODULE_STATE_VALUE.settings.specular_antialiasing do flags |= TR_SHADING_SPECULAR_AA
	if MODULE_STATE_VALUE.bindless_ab_bypass do flags |= TR_SHADING_BINDLESS_BYPASS
	// Gates the shader's opt-in A2C path; only meaningful while multisampled.
	if vulkan_traditional_msaa_active() do flags |= TR_SHADING_ALPHA_TO_COVERAGE
	return flags
}

// vulkan_traditional_base_pc builds the per-frame push-constant block both the
// shading pass and the Hi-Z depth prepass start from.
@(private)
vulkan_traditional_base_pc :: proc(frame_ctx: ^Frame_Context_State) -> PC_Traditional_Meshlet_Pass {
	pc := PC_Traditional_Meshlet_Pass {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		base_descriptor_offset           = 0,
		material_render_type             = 0,
		disable_cone_culling             = 1,
		shadow_enabled                   = vulkan_shadow_bindless() != INVALID_INDEX ? 1 : 0,
		shadow_pcf_taps                  = MODULE_STATE_VALUE.settings.shadow_pcf_taps,
		shadow_cascade_buffer_addr       = vulkan_shadow_cascade_buffer_addr(int(VULKAN_STATE.frame_index)),
		shadow_cascade_index             = 0,
		override_entity                  = INVALID_INDEX,
		debug_view                       = debug_view_geometry_code(),
		shading_flags                    = traditional_shading_flags(),
	}
	if indirect_count_compaction_active(frame_ctx) {
		pc.compact_descriptor_buffer_addr =
			frame_ctx.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command_Descriptor].device_addr
	}
	return pc
}

@(private)
HZB_PREPASS_OVERRIDE_READ: bool
// -1 = unset (auto), 0 = forced off, 1 = forced on.
@(private)
HZB_PREPASS_OVERRIDE: i8 = -1

// hzb_prepass_env_enabled gates the current-frame Hi-Z depth prepass.
//
// The prepass renders the opaque + terrain bucket a second time (depth only) to
// seed the pyramid from *this* frame. Its fresh pyramid is what makes terrain
// self-occlusion sound under camera motion: the temporal N-1 fallback projects
// with this frame's camera but samples last frame's depth, so a quick look up
// falsely rejects chunks that just became visible (they pop in a frame late) and
// a static hill is under-rejected. So it defaults ON whenever terrain occlusion
// is active; BF_GPU_HZB_PREPASS=0/off forces the temporal path, =1/on forces it.
@(private)
hzb_prepass_env_enabled :: proc() -> bool {
	if !HZB_PREPASS_OVERRIDE_READ {
		HZB_PREPASS_OVERRIDE_READ = true
		env := os.get_env_alloc("BF_GPU_HZB_PREPASS", context.temp_allocator)
		switch {
		case env == "0" || env == "off" || env == "false":
			HZB_PREPASS_OVERRIDE = 0
		case env == "1" || env == "on" || env == "true":
			HZB_PREPASS_OVERRIDE = 1
		}
	}
	switch HZB_PREPASS_OVERRIDE {
	case 0: return false
	case 1: return true
	}
	// Auto: only needed when terrain self-occlusion is enabled and terrain is live.
	return terrain_hzb_env_enabled() && terrain_mesh_active()
}

// vulkan_traditional_hzb_prepass_available reports whether this frame should
// render a depth prepass so the Hi-Z pyramid is built from the current frame.
// MSAA and the mesh-shader path fall back to the end-of-frame pyramid.
// Static per frame: the culling and pass-order decisions all read it once.
vulkan_traditional_hzb_prepass_available :: proc() -> bool {
	if !MODULE_STATE_VALUE.settings.hiz_occlusion do return false
	if !MODULE_STATE_VALUE.settings.depth_prepass do return false
	if !vulkan_hiz_initialized() do return false
	if !vulkan_culling_initialized() do return false
	if !vulkan_compaction_initialized() do return false
	if !vulkan_traditional_initialized() do return false
	if !vulkan_traditional_geometry_ready() do return false
	if VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass == nil do return false
	if vulkan_traditional_msaa_active() do return false
	if vulkan_meshlet_initialized() do return false
	// Async compute is fine here: the frame records a leading compute submission
	// (upload + prepass cull + compaction) and a graphics submission (prepass ->
	// Hi-Z -> shade cull -> draw). The recorder redirects any compute pass after
	// the first graphics pass onto the graphics buffer, so the shade cull that
	// samples this frame's pyramid runs on the graphics queue after Hi-Z.
	if MODULE_STATE_VALUE.gpu.cpu_visibility do return false
	if render_probe_skip_geometry() do return false
	if !hzb_prepass_env_enabled() do return false
	return true
}

// traditional_index_buffer returns the buffer the compact indirect draws index
// from. Real-index draws bind the shared index arena, whose absolute offsets the
// commands carry as firstIndex; the identity buffer is only a last resort when
// the arena does not exist yet (no geometry loaded).
@(private)
traditional_index_buffer :: proc() -> vk.Buffer {
	arena := gpu_arena_for_class(.Index)
	if arena != nil && arena.initialized && arena.buffer != {} {
		return arena.buffer
	}
	return VULKAN_TRADITIONAL_STATE.identity_index_buffer
}

// vulkan_traditional_record_hzb_prepass renders the opaque bucket into the
// scene depth attachment before the Hi-Z pass, using the prepass cull's
// frustum-only compact list. It is a superset of the shade list, so the depth
// it writes is never farther than the geometry the shading pass will draw.
// The traditional pass clears and re-renders depth afterwards; only Hi-Z reads
// this result.
vulkan_traditional_record_hzb_prepass :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	if !vulkan_traditional_hzb_prepass_available() do return true
	if cmd_buffer == {} || frame_ctx == nil do return false

	st := &POST_CHAIN_STATE
	if st.hdr.image == {} do return true
	// Apply a pending graph material (surface + depth sibling) before the prepass
	// binds its pipeline, so the Hi-Z pass matches the mask this frame instead of
	// one frame late.
	terrain_consume_generated()
	depth_image := VULKAN_TRADITIONAL_STATE.depth_image
	depth_view := VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_image == {} || depth_view == {} do return true

	pipeline, layout := vulkan_pipeline_vk(traditional_pick(
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass,
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_static,
	))
	if pipeline == {} || layout == {} do return true

	fid := int(VULKAN_STATE.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return true

	vulkan_traditional_transition_depth_image(
		cmd_buffer,
		depth_image,
		.UNDEFINED,
		.DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
	)

	render_viewport := vk.Viewport {
		x        = 0.0,
		y        = 0.0,
		width    = cast(f32)st.render_extent.width,
		height   = cast(f32)st.render_extent.height,
		minDepth = 0.0,
		maxDepth = 1.0,
	}
	render_scissor := vk.Rect2D{offset = vk.Offset2D{x = 0, y = 0}, extent = st.render_extent}
	vk.CmdSetViewport(cmd_buffer, 0, 1, &render_viewport)
	vk.CmdSetScissor(cmd_buffer, 0, 1, &render_scissor)
	if ib := traditional_index_buffer(); ib != {} {
		vk.CmdBindIndexBuffer(
			cmd_buffer,
			ib,
			0,
			.UINT32,
		)
	}

	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = depth_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
	}
	render_info := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D {
			offset = vk.Offset2D{x = 0, y = 0},
			extent = st.render_extent,
		},
		layerCount           = 1,
		colorAttachmentCount = 0,
		pColorAttachments    = nil,
		pDepthAttachment     = &depth_attachment,
		pStencilAttachment   = &depth_attachment,
	}
	vk.CmdBeginRendering(cmd_buffer, &render_info)
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)

	base_pc := vulkan_traditional_base_pc(frame_ctx)
	split_opaque := !MODULE_STATE_VALUE.gpu.cpu_visibility && indirect_count_compaction_active(frame_ctx)
	ok := vulkan_traditional_draw_pass(
		cmd_buffer, frame_ctx, pipeline, layout, base_pc,
		TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
	)
	if ok && split_opaque {
		ok = vulkan_traditional_draw_pass(
			cmd_buffer, frame_ctx, pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE,
		)
	}
	// Terrain is drawn by the traditional pass, not the compact map list, so
	// replay it depth-only here to put the heightfield in the pyramid.
	if ok {
		_ = terrain_mesh_record_depth_prepass(cmd_buffer)
	}
	vk.CmdEndRendering(cmd_buffer)
	if !ok {
		log.error("[BF_GPU/Vulkan] traditional: Hi-Z depth prepass draw failed")
		return false
	}

	// Attachment -> sampled. Also publishes the depth writes to the Hi-Z
	// linearize compute dispatch that runs next.
	vulkan_traditional_transition_depth_image(
		cmd_buffer,
		depth_image,
		.DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	)
	return true
}

// vulkan_record_traditional_passes records the geometry half of the frame:
// optional depth prepass, opaque + depth-tested sky + transparent, then the
// selection outline. The post chain (AO, bloom, composite, FXAA, present) is
// recorded in the following Frame_Recorder pass.
//
// The compute-to-indirect barrier the culling pass inserted earlier is the only
// synchronization needed before the indirect draws.
vulkan_record_traditional_passes :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Vulkan_Frame,
	image_index: u32,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	if !VULKAN_TRADITIONAL_STATE.initialized do return true
	if cmd_buffer == {} || frame == nil || frame_ctx == nil do return false
	if !vulkan_traditional_geometry_ready() do return true

	st := &POST_CHAIN_STATE
	if st.hdr.image == {} do return true

	// With MSAA the geometry pass targets the multisampled colour/depth pair
	// and the resolve below folds them into the single-sample st.hdr +
	// depth_image; otherwise it targets st.hdr + depth_image directly.
	msaa := vulkan_traditional_msaa_active()
	color_target := &st.hdr
	if msaa do color_target = &st.hdr_msaa
	depth_image := VULKAN_TRADITIONAL_STATE.depth_image
	depth_view := VULKAN_TRADITIONAL_STATE.depth_image_view
	if msaa {
		depth_image = VULKAN_TRADITIONAL_STATE.depth_msaa_image
		depth_view  = VULKAN_TRADITIONAL_STATE.depth_msaa_view
	}

	// 1. Depth+stencil -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL. The prepass below
	// opens its own depth-only scope when it runs; either way the geometry scope
	// consumes the same layout and the scene depth carries the stencil the
	// selection outline marks. When the Hi-Z prepass already sampled this depth,
	// it is in the read-only layout and the WAR is synchronized here.
	depth_old_layout: vk.ImageLayout = .UNDEFINED
	if vulkan_traditional_hzb_prepass_available() {
		depth_old_layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL
	}
	vulkan_traditional_transition_depth_image(cmd_buffer, depth_image, depth_old_layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
	if msaa do VULKAN_TRADITIONAL_STATE.depth_msaa_layout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL

	// Wireframe swaps in the fillModeNonSolid pipelines when the view is
	// selected; missing pipelines degrade to normal shading.
	use_wireframe := false
	when ODIN_DEBUG {
		use_wireframe = MODULE_STATE_VALUE.debug.view == .Wireframe &&
			debug_wireframe_pipeline_available()
	}
	opaque_raw := traditional_pick(
		VULKAN_TRADITIONAL_STATE.pipeline_opaque,
		VULKAN_TRADITIONAL_STATE.pipeline_opaque_static,
	)
	transparent_raw := traditional_pick(
		VULKAN_TRADITIONAL_STATE.pipeline_transparent,
		VULKAN_TRADITIONAL_STATE.pipeline_transparent_static,
	)
	if use_wireframe {
		opaque_raw = VULKAN_TRADITIONAL_STATE.pipeline_wireframe_opaque
		transparent_raw = VULKAN_TRADITIONAL_STATE.pipeline_wireframe_transparent
	}

	// Depth prepass over the opaque bucket: it fills depth so the shading pass
	// can test LESS_OR_EQUAL and reject hidden fragments before shading. Under
	// MSAA it also discards opted-in A2C materials (see TraditionalDepth.frag),
	// whose per-sample depth the shading pass writes instead.
	prepass_pipeline, prepass_layout := vulkan_pipeline_vk(traditional_pick(
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass,
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_static,
	))
	prepass_active := MODULE_STATE_VALUE.settings.depth_prepass &&
		!use_wireframe &&
		!render_probe_skip_geometry() &&
		prepass_pipeline != {} &&
		prepass_layout != {}
	// Under MSAA the shading pass keeps writing depth (the A2C materials rely on
	// it); single-sample can skip the write since the prepass already filled it.
	if prepass_active && !msaa && VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth != nil {
		opaque_raw = traditional_pick(
			VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth,
			VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_static,
		)
	}

	opaque_pipeline, layout := vulkan_pipeline_vk(opaque_raw)
	transparent_pipeline, _ := vulkan_pipeline_vk(transparent_raw)
	if opaque_pipeline == {} || transparent_pipeline == {} || layout == {} {
		log.error("[BF_GPU/Vulkan] traditional: pipeline or layout is nil")
		return false
	}

	// Single-sided opaque pipeline: hardware backface culling. Wireframe keeps
	// the no-cull variant; a missing pipeline falls back to no-cull so the scene
	// still renders correctly (just without the fragment saving).
	opaque_back_raw := traditional_pick(
		VULKAN_TRADITIONAL_STATE.pipeline_opaque_cull_back,
		VULKAN_TRADITIONAL_STATE.pipeline_opaque_cull_back_static,
	)
	if !traditional_backface_cull_enabled() {
		opaque_back_raw = nil
	} else if use_wireframe {
		opaque_back_raw = VULKAN_TRADITIONAL_STATE.pipeline_wireframe_opaque
	} else if prepass_active && !msaa && VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_cull_back != nil {
		opaque_back_raw = traditional_pick(
			VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_cull_back,
			VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_cull_back_static,
		)
	}
	opaque_back_pipeline, _ := vulkan_pipeline_vk(opaque_back_raw)
	if opaque_back_pipeline == {} do opaque_back_pipeline = opaque_pipeline

	// Two opaque class draws (cull-back / no-cull) are only valid when compaction
	// produced separate class regions. The sparse fallback draws the whole
	// command array per call, so it must run once with the no-cull pipeline.
	split_opaque := !MODULE_STATE_VALUE.gpu.cpu_visibility && indirect_count_compaction_active(frame_ctx)

	render_viewport := vk.Viewport {
		x        = 0.0,
		y        = 0.0,
		width    = cast(f32)st.render_extent.width,
		height   = cast(f32)st.render_extent.height,
		minDepth = 0.0,
		maxDepth = 1.0,
	}
	render_scissor := vk.Rect2D{offset = vk.Offset2D{x = 0, y = 0}, extent = st.render_extent}
	vk.CmdSetViewport(cmd_buffer, 0, 1, &render_viewport)
	vk.CmdSetScissor(cmd_buffer, 0, 1, &render_scissor)

	if ib := traditional_index_buffer(); ib != {} {
		vk.CmdBindIndexBuffer(cmd_buffer, ib, 0, .UINT32)
	}

	base_pc := vulkan_traditional_base_pc(frame_ctx)

	fid := int(VULKAN_STATE.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT {
		log.errorf("[BF_GPU/Vulkan] traditional: invalid frame_index %d", fid)
		return false
	}

	// 2. Depth-only prepass when it is active (see prepass_active above).
	depth_load: vk.AttachmentLoadOp = .CLEAR
	if prepass_active {
		// The depth+stencil format needs a stencil attachment whenever a depth
		// attachment is declared; same struct for both since the clear values match.
		prepass_depth := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = depth_view,
			imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
		}
		prepass_info := vk.RenderingInfo {
			sType = .RENDERING_INFO,
			renderArea = vk.Rect2D {
				offset = vk.Offset2D{x = 0, y = 0},
				extent = st.render_extent,
			},
			layerCount           = 1,
			colorAttachmentCount = 0,
			pColorAttachments    = nil,
			pDepthAttachment     = &prepass_depth,
			pStencilAttachment   = &prepass_depth,
		}
		vk.CmdBeginRendering(cmd_buffer, &prepass_info)
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, prepass_layout, 0, 3, fid)
		// The prepass covers both opaque classes. The depth result is identical
		// for a no-cull pass over closed meshes (front faces are nearer), so the
		// prepass pipeline stays no-cull for both. The CPU bridge draws every
		// command in one pass, so it must not be called twice.
		prepass_ok := true
		if !split_opaque {
			prepass_ok = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, prepass_pipeline, prepass_layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
			)
		} else {
			prepass_ok = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, prepass_pipeline, prepass_layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
			) && vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, prepass_pipeline, prepass_layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE,
			)
		}
		if !prepass_ok {
			vk.CmdEndRendering(cmd_buffer)
			log.error("[BF_GPU/Vulkan] traditional: depth prepass failed")
			return false
		}
		vk.CmdEndRendering(cmd_buffer)
		depth_load = .LOAD
	}

	// 3. HDR colour target: previous layout -> COLOR_ATTACHMENT_OPTIMAL.
	post_chain_transition_color(cmd_buffer, color_target.image, color_target.layout, .COLOR_ATTACHMENT_OPTIMAL)
	color_target.layout = .COLOR_ATTACHMENT_OPTIMAL

	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = color_target.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue {
			color = vk.ClearColorValue{float32 = [4]f32{0.0, 0.0, 0.0, 1.0}},
		},
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = depth_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = depth_load,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
	}
	// Stencil is cleared here so the selection-outline mark pass starts at 0,
	// even when the depth prepass already wrote depth.
	stencil_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = depth_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
	}
	rendering_info := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D {
			offset = vk.Offset2D{x = 0, y = 0},
			extent = st.render_extent,
		},
		layerCount            = 1,
		colorAttachmentCount  = 1,
		pColorAttachments     = &color_attachment,
		pDepthAttachment      = &depth_attachment,
		pStencilAttachment    = &stencil_attachment,
	}
	vk.CmdBeginRendering(cmd_buffer, &rendering_info)
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)

	// Opaque first: it is the only pass that can feed the sky's depth test.
	// The compact list separates single-sided (cull back) from double-sided
	// (no cull) opaque geometry; each region binds its own pipeline. The CPU
	// bridge draws every command in one pass with the no-cull pipeline.
	if !render_probe_skip_geometry() {
		opaque_ok := true
		if !split_opaque {
			opaque_ok = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, opaque_pipeline, layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
			)
		} else {
			opaque_ok = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, opaque_back_pipeline, layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
			) && vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, opaque_pipeline, layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE,
			)
		}
		if !opaque_ok {
			vk.CmdEndRendering(cmd_buffer)
			log.error("[BF_GPU/Vulkan] traditional: opaque dispatch failed")
			return false
		}
	}

	// Billboard/imposter proxies. Models pinned to a proxy render mode have their
	// meshes skipped by the culling; this draws one camera-facing quad each, drawn
	// with the opaque bucket so the sky depth-tests against it.
	if !render_probe_skip_geometry() {
		vulkan_imposter_record(cmd_buffer, frame_ctx)
	}

	// Sky after the opaque bucket, depth-tested against it, so pixels the
	// geometry already covers never run the environment shader. Geometry debug
	// views clear to black instead so the channel is readable. The geometry
	// sets are re-bound afterwards: the sky uses its own pipeline layout.
	if !debug_view_raw_geometry() {
		post_chain_draw_sky(cmd_buffer, frame_ctx)
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
	}

	if !render_probe_skip_geometry() {
		if TR_TRANSPARENT_VALID {
			vulkan_traditional_draw_transparent(cmd_buffer, transparent_pipeline, layout, base_pc)
		} else if !vulkan_traditional_draw_pass(
			cmd_buffer,
			frame_ctx,
			transparent_pipeline,
			layout,
			base_pc,
			TR_PASS_TRANSPARENT,
			COMPACT_CLASS_TRANSPARENT,
		) {
			vk.CmdEndRendering(cmd_buffer)
			log.error("[BF_GPU/Vulkan] traditional: transparent dispatch failed")
			return false
		}
	}

	// Solid editor overlay mesh (the terrain surface) draws depth-tested first,
	// so the chunk-bounds / layer grid lines pass on top of it.
	terrain_mesh_record(cmd_buffer)

	// Chunk-bounds overlay draws inside the same HDR scope. Depth testing is
	// disabled by the line pipeline so bounds stay visible through geometry.
	debug_record_lines(cmd_buffer)

	// Particle billboards. Drawn after the transparent bucket so alpha particles
	// layer over glass, and before the debug overlays so editor lines stay on
	// top. Skipped under MSAA, whose multisampled targets the draw pipeline does
	// not target.
	if !render_probe_skip_geometry() && !debug_view_raw_geometry() {
		vulkan_particles_record_draw(cmd_buffer, frame_ctx)
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
	}

	// Selection outline, drawn inside the main scope so its mark pass depth-tests
	// against the scene and is occluded by anything in front of the object.
	if !render_probe_skip_geometry() && !debug_view_raw_geometry() {
		if outline := vulkan_traditional_selection_draw(); outline.valid {
			vulkan_traditional_record_outline(cmd_buffer, base_pc, outline)
		}
	}

	vk.CmdEndRendering(cmd_buffer)

	// Depth+stencil -> DEPTH_STENCIL_READ_ONLY_OPTIMAL for next frame's culling
	// and the AO pass.
	if msaa {
		// Resolve hdr_msaa + depth_msaa into the single-sample targets that Hi-Z
		// and the post chain read. The resolve also leaves them in the sampled
		// layouts this function previously established here.
		if !vulkan_traditional_record_msaa_resolve(cmd_buffer) {
			log.error("[BF_GPU/Vulkan] traditional: MSAA resolve failed")
			return false
		}
	} else {
		vulkan_traditional_transition_depth(cmd_buffer, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)

		// HDR -> sampled; the post chain consumes it.
		post_chain_transition_color(cmd_buffer, st.hdr.image, st.hdr.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.hdr.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	// Overdraw re-records the geometry into the additive debug target. It runs
	// after the HDR scope so the normal scene and the accumulation target never
	// share a render pass.
	when ODIN_DEBUG {
		if debug_overdraw_active() {
			vulkan_traditional_record_overdraw(cmd_buffer, frame_ctx, base_pc)
		}
	}

	_ = image_index
	return true
}

// vulkan_traditional_draw_pass binds one pipeline and issues the draw set for a
// single transparency pass. The fragment shader discards geometry that does not
// match `pass_id`, and `material_class` selects the matching region of the
// compacted command list.
@(private)
traditional_push_pc :: proc(
	cmd_buffer: vk.CommandBuffer,
	layout: vk.PipelineLayout,
	pc: ^PC_Traditional_Meshlet_Pass,
) {
	vk.CmdPushConstants(cmd_buffer, layout, {.VERTEX, .FRAGMENT}, 0, TR_PC_BYTE_SIZE, transmute([^]u8)pc)
}

@(private)
vulkan_traditional_draw_pass :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	pipeline: vk.Pipeline,
	layout: vk.PipelineLayout,
	base_pc: PC_Traditional_Meshlet_Pass,
	pass_id: u32,
	material_class: u32,
) -> bool {
	vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, pipeline)

	pc := base_pc
	pc.material_render_type = pass_id

	if MODULE_STATE_VALUE.gpu.cpu_visibility {
		commands := MODULE_STATE_VALUE.gpu.indirect_commands
		for i in 0 ..< len(commands) {
			command := commands[i]
			if command.instance_count == 0 do continue
			pc_i := pc
			pc_i.base_descriptor_offset = u32(i)
			traditional_push_pc(cmd_buffer, layout, &pc_i)
			vk.CmdDrawIndexed(
				cmd_buffer,
				command.index_count,
				command.instance_count,
				command.first_index,
				command.vertex_offset,
				command.first_instance,
			)
		}
		return true
	}

	traditional_push_pc(cmd_buffer, layout, &pc)
	return indirect_count_record_traditional(cmd_buffer, frame_ctx, material_class, layout, &pc)
}

// vulkan_traditional_record_overdraw re-records the geometry draws into the
// post chain's additive debug target. It needs no depth (fragment-counting
// overdraw ignores visibility), so it runs in its own colour-only render scope.
@(private)
vulkan_traditional_record_overdraw :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	base_pc: PC_Traditional_Meshlet_Pass,
) {
	when ODIN_DEBUG {
		st := &VULKAN_TRADITIONAL_STATE
		target := POST_CHAIN_STATE.overdraw
		if st.pipeline_overdraw == nil || target.image == {} do return

		pipeline, layout := vulkan_pipeline_vk(st.pipeline_overdraw)
		if pipeline == {} || layout == {} do return

		post_chain_transition_color(cmd_buffer, target.image, target.layout, .COLOR_ATTACHMENT_OPTIMAL)
		target.layout = .COLOR_ATTACHMENT_OPTIMAL

		attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = target.view,
			imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0, 0, 0, 1}}},
		}
		rendering_info := vk.RenderingInfo {
			sType                = .RENDERING_INFO,
			renderArea           = vk.Rect2D{offset = {0, 0}, extent = target.extent},
			layerCount           = 1,
			colorAttachmentCount = 1,
			pColorAttachments    = &attachment,
		}
		vk.CmdBeginRendering(cmd_buffer, &rendering_info)

		viewport := vk.Viewport {
			x        = 0.0,
			y        = 0.0,
			width    = cast(f32)target.extent.width,
			height   = cast(f32)target.extent.height,
			minDepth = 0.0,
			maxDepth = 1.0,
		}
		scissor := vk.Rect2D{offset = {0, 0}, extent = target.extent}
		vk.CmdSetViewport(cmd_buffer, 0, 1, &viewport)
		vk.CmdSetScissor(cmd_buffer, 0, 1, &scissor)

		if ib := traditional_index_buffer(); ib != {} {
			vk.CmdBindIndexBuffer(cmd_buffer, ib, 0, .UINT32)
		}

		fid := int(VULKAN_STATE.frame_index)
		if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
			vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
		}

		pc := base_pc
		pc.debug_view = 0
		_ = vulkan_traditional_draw_pass(cmd_buffer, frame_ctx, pipeline, layout, pc, 0, TR_DRAW_CLASS_ALL)

		// The terrain surface is not part of the map draw pass, so replay it here
		// with the step fragment to include the heightfield in the accumulation.
		terrain_overdraw_record(cmd_buffer)

		vk.CmdEndRendering(cmd_buffer)

		post_chain_transition_color(cmd_buffer, target.image, target.layout, .SHADER_READ_ONLY_OPTIMAL)
		target.layout = .SHADER_READ_ONLY_OPTIMAL
	}
}

// vulkan_traditional_prepare_transparent collects every transparent instance
// of the traditional geometry domain and sorts it back-to-front by the distance
// from the camera eye to the instance's world AABB.
//
// Distance to the *nearest* AABB point is the key that matters here: an
// enclosing shell (window glass) is closer than the geometry it contains
// (blinds, interior), so drawing the farther boxes first gives the blend the
// order it needs even when both are centred on the same point.
//
// Runs in the upload stage. The asset pools it reads are owned by the loader
// thread, so the record path must consume the resulting snapshot instead.
// Returns false when no camera is available (the caller then falls back to the
// indirect transparent pass).
vulkan_traditional_prepare_transparent :: proc() -> bool {
	gpu := &MODULE_STATE_VALUE.gpu
	TR_TRANSPARENT_COUNT = 0

	camera_index := int(gpu.frame_active_camera)
	if camera_index >= len(gpu.cameras.data) {
		TR_TRANSPARENT_VALID = false
		return false
	}
	eye := gpu.cameras.data[camera_index].eye
	TR_TRANSPARENT_VALID = true

	dropped := false
	for slot in 0 ..< len(gpu.models.data) {
		component := gpu.models.data[slot]
		if component.model_index == 0 do continue

		// Resolve the material exactly like Traditional.vert does:
		// materialLookup[material_offset + meshIndex]. Every model here is
		// single-mesh, so meshIndex is 0.
		lookup_index := int(component.material_offset)
		if lookup_index >= len(gpu.material_lookup.data) do continue
		material_dense := gpu.material_lookup.data[lookup_index]
		if int(material_dense) >= len(gpu.materials.data) do continue
		if gpu.materials.data[material_dense].packed_flags & MATERIAL_FLAG_TRANSPARENT == 0 do continue

		alloc_index := int(component.model_index) - 1
		if alloc_index >= len(gpu.model_allocations.data) do continue
		// A proxy-mode model draws through the proxy pass, not the transparent
		// bucket.
		if slot < len(gpu.transforms.data) &&
		   instance_proxy_mode(gpu, u32(component.model_index), gpu.model_allocations.data[alloc_index], gpu.transforms.data[slot].transform) != 0 {
			continue
		}
		mesh_alloc_index := int(gpu.model_allocations.data[alloc_index].mesh_alloc_offset)
		if mesh_alloc_index >= len(gpu.mesh_allocations.data) do continue
		mesh_alloc := gpu.mesh_allocations.data[mesh_alloc_index]
		// The draw-descriptor pool and the indirect-command pool are separate
		// arrays with the same append order. The shader reads the draw
		// descriptor through pc.baseDescriptorOffset, but the index range
		// comes from the indirect command.
		descriptor := mesh_alloc.descriptor_index
		if int(descriptor) >= len(gpu.draw_descriptors.data) do continue
		command_index := mesh_alloc.indirect_indices[0][0]
		if int(command_index) >= len(gpu.indirect_commands) do continue
		command := gpu.indirect_commands[command_index]
		if command.index_count == 0 do continue

		if TR_TRANSPARENT_COUNT >= TR_TRANSPARENT_MAX {
			dropped = true
			continue
		}

		// Squared distance from the eye to the nearest point of the
		// instance's world AABB.
		sort_key: f32 = 0
		if slot < len(gpu.culling) {
			bounds := gpu.culling[slot].bounds
			dx := clamp(eye[0], bounds.min.x, bounds.max.x) - eye[0]
			dy := clamp(eye[1], bounds.min.y, bounds.max.y) - eye[1]
			dz := clamp(eye[2], bounds.min.z, bounds.max.z) - eye[2]
			sort_key = dx * dx + dy * dy + dz * dz
		}

		TR_TRANSPARENT_DRAWS[TR_TRANSPARENT_COUNT] = TR_Transparent_Draw {
			descriptor    = descriptor,
			entity        = component.entity_index,
			index_count   = command.index_count,
			first_index   = command.first_index,
			vertex_offset = command.vertex_offset,
			sort_key      = sort_key,
		}
		TR_TRANSPARENT_COUNT += 1
	}

	if dropped {
		log.warnf(
			"[BF_GPU/Vulkan] transparent pass: more than %d instances; extra geometry dropped",
			TR_TRANSPARENT_MAX,
		)
	}
	if TR_TRANSPARENT_COUNT > 1 {
		slice.sort_by(TR_TRANSPARENT_DRAWS[:TR_TRANSPARENT_COUNT], proc(a, b: TR_Transparent_Draw) -> bool {
			// Back-to-front: farther instances first. Entities break ties so the
			// order is deterministic frame to frame.
			if a.sort_key != b.sort_key do return a.sort_key > b.sort_key
			return a.entity < b.entity
		})
	}
	return true
}

// vulkan_traditional_draw_transparent emits the sorted per-instance
// transparent draws. Each draw names its own entity through the push
// constants, so it is independent of the culled instance ranges.
@(private)
vulkan_traditional_draw_transparent :: proc(
	cmd_buffer: vk.CommandBuffer,
	pipeline: vk.Pipeline,
	layout: vk.PipelineLayout,
	base_pc: PC_Traditional_Meshlet_Pass,
) {
	if TR_TRANSPARENT_COUNT == 0 do return
	vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, pipeline)

	for draw in TR_TRANSPARENT_DRAWS[:TR_TRANSPARENT_COUNT] {
		pc := base_pc
		pc.material_render_type = TR_PASS_TRANSPARENT
		pc.render_mode = TR_MODE_DIRECT
		pc.base_descriptor_offset = draw.descriptor
		pc.override_entity = draw.entity
		vk.CmdPushConstants(
			cmd_buffer,
			layout,
			{.VERTEX, .FRAGMENT},
			0,
			TR_PC_BYTE_SIZE,
			transmute([^]u8)&pc,
		)
		vk.CmdDrawIndexed(
			cmd_buffer,
			draw.index_count,
			1,
			draw.first_index,
			draw.vertex_offset,
			0,
		)
	}
}

// TR_Outline_Mesh is one drawable mesh of the selected object.
TR_Outline_Mesh :: struct {
	entity:        u32,
	descriptor:    u32,
	index_count:   u32,
	first_index:   u32,
	vertex_offset: i32,
}

// TR_OUTLINE_MAX_MESHES bounds how many meshes the outline marks across the
// selected object's whole subtree.
TR_OUTLINE_MAX_MESHES :: 64

// TR_Outline_Draw snapshots every mesh of the selected object's subtree.
TR_Outline_Draw :: struct {
	meshes: [TR_OUTLINE_MAX_MESHES]TR_Outline_Mesh,
	count:  u32,
	valid:  bool,
}

@(private)
selection_outline_has :: proc(entity: u32) -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	for i in 0 ..< state.selection_outline_count {
		if state.selection_outline_entities[i] == entity do return true
	}
	return false
}

// vulkan_traditional_selection_draw resolves every mesh of every entity in the
// selected object's subtree from the GPU scene snapshot, using each mesh's LOD
// 0 direct-draw parameters. It mirrors the CPU visibility walk's per-mesh
// iteration and records the owning entity so each mesh is marked with its own
// world transform.
@(private)
vulkan_traditional_selection_draw :: proc() -> (out: TR_Outline_Draw) {
	state := &VULKAN_TRADITIONAL_STATE
	if state.selection_outline_count == 0 do return
	gpu := &MODULE_STATE_VALUE.gpu

	for slot in 0 ..< len(gpu.models.data) {
		component := gpu.models.data[slot]
		if !selection_outline_has(component.entity_index) do continue
		if component.model_index == 0 do continue

		alloc_index := int(component.model_index) - 1
		if alloc_index >= len(gpu.model_allocations.data) do continue
		model_alloc := gpu.model_allocations.data[alloc_index]
		if model_alloc.mesh_alloc_count < ASSET_LOD_SLOTS do continue

		mesh_count := model_alloc.mesh_alloc_count / ASSET_LOD_SLOTS
		available := (len(gpu.mesh_allocations.data) - int(model_alloc.mesh_alloc_offset)) / int(ASSET_LOD_SLOTS)
		if available <= 0 do continue
		if mesh_count > u32(available) do mesh_count = u32(available)

		for mesh_i in 0 ..< mesh_count {
			if out.count >= TR_OUTLINE_MAX_MESHES do break
			mesh_alloc_index := int(model_alloc.mesh_alloc_offset) + int(mesh_i) * int(ASSET_LOD_SLOTS)
			if mesh_alloc_index >= len(gpu.mesh_allocations.data) do break
			mesh_alloc := gpu.mesh_allocations.data[mesh_alloc_index]
			// Only meshes the traditional pass actually submits have a usable
			// command range and draw descriptor here.
			if mesh_alloc.active_types[PIPELINE_TRADITIONAL][0] == 0 do continue

			descriptor := mesh_alloc.descriptor_index
			if int(descriptor) >= len(gpu.draw_descriptors.data) do continue
			command_index := mesh_alloc.indirect_indices[PIPELINE_TRADITIONAL][0]
			if int(command_index) >= len(gpu.indirect_commands) do continue
			command := gpu.indirect_commands[command_index]
			if command.index_count == 0 do continue

			out.meshes[out.count] = TR_Outline_Mesh {
				entity        = component.entity_index,
				descriptor    = descriptor,
				index_count   = command.index_count,
				first_index   = command.first_index,
				vertex_offset = command.vertex_offset,
			}
			out.count += 1
		}
	}

	out.valid = out.count > 0
	return
}

// vulkan_traditional_record_outline draws the selection outline inside the
// main geometry scope so the mark pass depth-tests against the scene:
//   1. every mesh writes its expanded silhouette to stencil = 1,
//   2. every mesh clears its normal silhouette back to 0, leaving a ring,
//   3. a fullscreen triangle paints the ring where stencil == 1.
// Two phases (not per mesh) so one mesh's expansion cannot paint a ring inside
// another mesh's silhouette. Stencil is cleared to 0 at the start of the main
// scope, so no per-frame stencil transition is needed here.
@(private)
vulkan_traditional_record_outline :: proc(
	cmd_buffer: vk.CommandBuffer,
	base_pc: PC_Traditional_Meshlet_Pass,
	draw: TR_Outline_Draw,
) {
	state := &VULKAN_TRADITIONAL_STATE
	mark, mark_layout := vulkan_pipeline_vk(state.pipeline_outline_mark)
	composite, _ := vulkan_pipeline_vk(state.pipeline_outline_composite)
	if mark == {} || composite == {} || draw.count == 0 do return

	pc := base_pc
	pc.material_render_type   = TR_PASS_OPAQUE

	fid := int(VULKAN_STATE.frame_index)
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, mark_layout, 0, 3, fid)
	vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, mark)

	// The pipeline keeps the compare/write masks dynamic, so they must be set
	// explicitly: an unset dynamic mask is zero, and a zero compare mask makes
	// EQUAL match every stencil value.
	vk.CmdSetStencilCompareMask(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 0xFF)
	vk.CmdSetStencilWriteMask(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 0xFF)

	// Every mesh first writes its expanded silhouette to the stencil, then every
	// mesh clears its normal silhouette back to 0; the surviving ring is the
	// union outline. Each mesh is marked with its own entity transform.
	vk.CmdSetStencilReference(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 1)
	pc.render_mode = TR_MODE_OUTLINE
	for mesh_i in 0 ..< draw.count {
		mesh := draw.meshes[mesh_i]
		pc.override_entity        = mesh.entity
		pc.base_descriptor_offset = mesh.descriptor
		traditional_push_pc(cmd_buffer, mark_layout, &pc)
		vk.CmdDrawIndexed(cmd_buffer, mesh.index_count, 1, mesh.first_index, mesh.vertex_offset, 0)
	}

	// Normal silhouettes -> stencil = 0, so only the expanded ring survives.
	vk.CmdSetStencilReference(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 0)
	pc.render_mode = TR_MODE_DIRECT
	for mesh_i in 0 ..< draw.count {
		mesh := draw.meshes[mesh_i]
		pc.override_entity        = mesh.entity
		pc.base_descriptor_offset = mesh.descriptor
		traditional_push_pc(cmd_buffer, mark_layout, &pc)
		vk.CmdDrawIndexed(cmd_buffer, mesh.index_count, 1, mesh.first_index, mesh.vertex_offset, 0)
	}

	// Paint the surviving ring (no depth test: the ring is either visible or was
	// not marked).
	vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, composite)
	vk.CmdSetStencilReference(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 1)
	vk.CmdDraw(cmd_buffer, 3, 1, 0, 0)
}

// vulkan_traditional_transition_depth inserts a synchronization2
// image-memory barrier on the depth+stencil attachment. Used at the entry
// (UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL) and the exit
// (DEPTH_STENCIL_ATTACHMENT_OPTIMAL -> DEPTH_STENCIL_READ_ONLY_OPTIMAL) of the
// rendering scope.
vulkan_traditional_transition_depth :: proc(
	cmd_buffer: vk.CommandBuffer,
	old_layout, new_layout: vk.ImageLayout,
) {
	vulkan_traditional_transition_depth_image(
		cmd_buffer,
		VULKAN_TRADITIONAL_STATE.depth_image,
		old_layout,
		new_layout,
	)
}

// vulkan_traditional_transition_depth_image is the depth-barrier helper for an
// arbitrary depth-stencil image (the single-sample target or the multisampled
// resolver source).
@(private)
vulkan_traditional_transition_depth_image :: proc(
	cmd_buffer: vk.CommandBuffer,
	image: vk.Image,
	old_layout, new_layout: vk.ImageLayout,
) {
	if image == {} do return

	// Depth writes happen in BOTH the early and late fragment-test stages
	// (the clear is an early-test write, the per-fragment test is late).
	// Naming only LATE_FRAGMENT_TESTS triggers a WRITE_AFTER_WRITE hazard
	// against the loadOp=CLEAR at vkCmdBeginRendering.
	src_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	src_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}
	dst_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	dst_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}

	if old_layout == .UNDEFINED {
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	} else if old_layout == .DEPTH_STENCIL_READ_ONLY_OPTIMAL {
		// The depth was last sampled (the Hi-Z linearize); wait for those reads
		// before reusing it as an attachment (WAR).
		src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access = {.SHADER_READ, .DEPTH_STENCIL_ATTACHMENT_READ}
	}

	#partial switch new_layout {
	case .DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		dst_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		dst_access = {.DEPTH_STENCIL_ATTACHMENT_READ, .SHADER_READ}
	}

	vulkan_image_barrier(
		cmd_buffer,
		image,
		src_stage,
		src_access,
		dst_stage,
		dst_access,
		old_layout,
		new_layout,
		{.DEPTH, .STENCIL},
	)
}