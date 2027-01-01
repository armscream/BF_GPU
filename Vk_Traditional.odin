// Traditional indirect rendering pass: opaque / transparent / prepass / debug
// pipelines from Traditional.vert + .frag, render-extent depth, MSAA resolve and
// selection outline. Pipelines consume descriptor sets 0 (frame), 1 (bindless),
// 2 (per-pass Hi-Z) and one PC_Traditional_Meshlet_Pass push constant per draw.
// Vertex reads GPU pools via buffer_device_address; fragment writes HDR radiance.

package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:log"
import "core:os"
import "core:slice"
import "core:strings"
import vk "vendor:vulkan"


Vulkan_Traditional_State :: struct {

	vertex_shader:         rawptr,
	// Depth-only caster variants (Hi-Z prepass): skip normal/tangent work.
	vertex_depth_shader:        rawptr,
	vertex_depth_static_shader: rawptr,
	fragment_shader:       rawptr,
	// Early-fragment-test variant for depth-write-off pipelines (depth-prepass
	// EQUAL test, blended transparent), so rejected fragments skip the shader.
	fragment_early_shader: rawptr,
	// Static-geometry vertex stage (no skinning / animation); used when the frame
	// contains no skinned or animated instances, keeping register footprint small.
	vertex_shader_static: rawptr,

	// Opaque: depth write on, no blend. Transparent: depth write off,
	// premultiplied blending, drawn after opaque.
	pipeline_opaque:      rawptr,
	pipeline_transparent: rawptr,

	// Depth-only prepass over the opaque bucket; shading tests LESS_OR_EQUAL with
	// depth write off, so each covered pixel runs the full shader once.
	pipeline_depth_prepass: rawptr,
	// Single-sample sibling for extension scene passes (thermal G-buffer) whose
	// targets are not multisampled.
	pipeline_depth_prepass_single: rawptr,
	depth_prepass_shader:   rawptr,
	// Temperature G-buffer pass; single-sample, depth-tested against resolved depth.
	pipeline_opaque_no_depth: rawptr,
	// Single-sided opaque variants with hardware backface culling. Compact list
	// splits opaque draws into cull-back (single-sided) and no-cull
	// (double-sided) regions. Null on build failure: falls back to no-cull.
	pipeline_opaque_cull_back:          rawptr,
	pipeline_opaque_no_depth_cull_back: rawptr,

	// Static-vertex siblings of the base pipelines.
	pipeline_opaque_static:               rawptr,
	pipeline_opaque_cull_back_static:     rawptr,
	pipeline_transparent_static:          rawptr,
	pipeline_opaque_no_depth_static:      rawptr,
	pipeline_opaque_no_depth_cull_back_static: rawptr,
	pipeline_depth_prepass_static:        rawptr,
	pipeline_depth_prepass_single_static: rawptr,
	// Single-sample depth prepass siblings that also write the R8 leaf-card
	// mask target (Hi-Z prepass and single-sample main prepass).
	pipeline_depth_prepass_mask:          rawptr,
	pipeline_depth_prepass_mask_static:   rawptr,
	depth_prepass_mask_shader:            rawptr,

	// Debug pipelines (DEBUG only): wireframe (fillModeNonSolid) and overdraw.
	pipeline_wireframe_opaque:      rawptr,
	pipeline_wireframe_transparent: rawptr,
	wireframe_fragment_shader:      rawptr,
	pipeline_overdraw:              rawptr,
	// Depth-aware overdraw siblings (prepass-equal opaque, blended transparent).
	pipeline_overdraw_opaque_cull:    rawptr,
	pipeline_overdraw_opaque_nocull:  rawptr,
	pipeline_overdraw_transparent:    rawptr,
	overdraw_shader:                rawptr,
	// Lazy-variant build outcomes; a failure latches until teardown so a missing
	// capability does not warn every frame.
	outline_failed:   bool,
	wireframe_failed: bool,
	overdraw_failed:  bool,

	// 1x1x6 cube bound when no environment is baked; shader falls back to procedural.
	fallback_cube_handle: Gpu_Image_Handle,
	fallback_cube_view:   vk.ImageView,

	// Depth attachment, lifetime bound to swapchain extent.
	depth_image:      vk.Image,
	depth_image_view: vk.ImageView,
	// DEPTH-only views for sampling: combined depth/stencil views cannot be bound.
	depth_sample_view: vk.ImageView,
	depth_allocation: vma.Allocation,
	depth_format:     vk.Format,
	depth_handle:     Gpu_Image_Handle,

	// Multisampled depth sibling resolved into depth_image at end of geometry pass.
	depth_msaa_image:      vk.Image,
	depth_msaa_view:       vk.ImageView,
	depth_msaa_sample_view: vk.ImageView,
	depth_msaa_allocation: vma.Allocation,
	depth_msaa_handle:     Gpu_Image_Handle,
	depth_msaa_layout:     vk.ImageLayout,

	// Geometry sample count, snapped to 1 when device/targets cannot honour Msaa*.
	msaa_samples: u32,

	// Fullscreen pass averaging colour samples and writing closest depth sample.
	msaa_resolve_pipeline: rawptr,
	msaa_resolve_vertex:   rawptr,
	msaa_resolve_fragment: rawptr,
	msaa_resolve_layout:   vk.DescriptorSetLayout,
	msaa_resolve_pool:     vk.DescriptorPool,
	msaa_resolve_set:      vk.DescriptorSet,

	// Depth stencil aspect carries marks; marked inside main geometry scope so
	// the pass depth-tests.
	pipeline_outline_mark:      rawptr,
	pipeline_outline_composite: rawptr,
	outline_mark_shader:        rawptr,
	outline_composite_vertex:   rawptr,
	outline_composite_fragment: rawptr,
	// Selected object's subtree.
	selection_outline_entities: [TR_OUTLINE_MAX_ENTITIES]u32,
	selection_outline_count:    u32,

	identity_index_buffer:     vk.Buffer,
	identity_index_allocation: vma.Allocation,

	initialized: bool,
}

@(private)
VULKAN_TRADITIONAL_STATE: Vulkan_Traditional_State

// Static-vertex path requires no skinned/animated instances and successful build.
@(private)
traditional_static_vertices_active :: proc() -> bool {
	if VULKAN_TRADITIONAL_STATE.pipeline_opaque_static == nil do return false
	gpu := &BF_GPU_STATE.module.gpu
	// frame_has_skinned is only set when a live instance resolved a skinned model
	// (Gpu_Skin.odin); skin_instance_count is non-zero for every scene.
	return !gpu.frame_has_skinned
}

// Static-vertex sibling when fully static and built, else full-vertex pipeline.
@(private)
traditional_pick :: proc(full, static: rawptr) -> rawptr {
	if static != nil && traditional_static_vertices_active() do return static
	return full
}

// Opaque compact classes 0/1 hold only non-skinned draws, so their pipelines can
// take the static-vertex variant even when a frame also contains skinned actors.
@(private)
traditional_static_compact_class :: proc(material_class: u32) -> bool {
	return material_class == COMPACT_CLASS_OPAQUE_BACK ||
	       material_class == COMPACT_CLASS_OPAQUE_NONE
}

@(private)
traditional_pick_class :: proc(full, static: rawptr, material_class: u32) -> rawptr {
	if static != nil && traditional_static_compact_class(material_class) do return static
	return full
}

// True when any host draw-group row targets this compact class. Empty classes
// can skip their indirect draw entirely, keeping the split from adding calls.
@(private)
traditional_compact_class_has_rows :: proc(material_class: u32) -> bool {
	gpu := &BF_GPU_STATE.module.gpu
	for &row in gpu.draw_groups.table {
		if row.pipeline == u32(PIPELINE_TRADITIONAL) && row.material_class == material_class {
			return true
		}
	}
	return false
}

// Draws the four opaque compact classes (back/none, static then skinned) with
// the matching vertex pipeline, skipping classes that own no draw groups.
@(private)
traditional_draw_split_opaque :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	base_pc: PC_Traditional_Meshlet_Pass,
	pass_id: u32,
	full_no_cull: rawptr,
	static_no_cull: rawptr,
	full_back: rawptr,
	static_back: rawptr,
) -> bool {
	ok := true
	entries := [?]struct {
		class: u32,
		back:  bool,
	}{
		{COMPACT_CLASS_OPAQUE_BACK, true},
		{COMPACT_CLASS_OPAQUE_NONE, false},
		{COMPACT_CLASS_OPAQUE_BACK_SKINNED, true},
		{COMPACT_CLASS_OPAQUE_NONE_SKINNED, false},
	}
	for e in entries {
		if !traditional_compact_class_has_rows(e.class) do continue
		raw_full := e.back ? full_back : full_no_cull
		raw_static := e.back ? static_back : static_no_cull
		if e.back {
			if raw_full == nil do raw_full = full_no_cull
			if raw_static == nil do raw_static = static_no_cull
		}
		raw := traditional_pick_class(raw_full, raw_static, e.class)
		if raw == nil do raw = full_no_cull
		pipeline, layout := vulkan_pipeline_vk(raw)
		if pipeline == {} || layout == {} do continue
		ok = vulkan_traditional_draw_pass(
			cmd_buffer, frame_ctx, pipeline, layout, base_pc, pass_id, e.class,
		) && ok
	}
	return ok
}

// Inclusive range of traditional bucket indices (PIPELINE_TRADITIONAL == 0).
TR_BUCKET_TRADITIONAL_FIRST :: 0
TR_BUCKET_TRADITIONAL_LAST  :: 3

// Byte width of TraditionalMeshletPassPC as the shader sees it.
TR_PC_BYTE_SIZE :: u32(size_of(PC_Traditional_Meshlet_Pass))

// Internal render resolution: swapchain extent scaled by render_scale, rounded
// to whole pixels. Depth, HDR/bloom, Hi-Z, Forward+ tiles and viewport derive
// from it; only final composite writes the full-size swapchain.
vulkan_traditional_render_extent :: proc() -> vk.Extent2D {
	extent := BF_GPU_STATE.vulkan.swapchain.extent
	if extent.width == 0 || extent.height == 0 do return extent

	scale := low_tier_effective_render_scale(
		BF_GPU_STATE.module.settings.render_scale,
		BF_GPU_STATE.vulkan.swapchain.extent.width,
		BF_GPU_STATE.vulkan.swapchain.extent.height,
		gpu_low_tier(),
	)
	if scale < 0.999 || scale > 1.001 {
		extent = vk.Extent2D {
			width  = max(u32(f32(extent.width) * scale + 0.5), 1),
			height = max(u32(f32(extent.height) * scale + 0.5), 1),
		}
	}

	// Split viewports render every pane at the shared maximum pane extent; one
	// post chain target set then serves all panes.
	if pane_extent, pane_active := view_panes_target_extent(extent); pane_active {
		return pane_extent
	}

	// Editor clips 3D scene to the viewport cell; render at clip resolution so
	// aspect, post targets and tile grid follow it.
	clip := scene_clip_rect(extent)
	if clip.extent.width > 0 && clip.extent.height > 0 {
		return clip.extent
	}
	return extent
}

// Fragment shader discards geometry belonging to the other pass.
TR_PASS_OPAQUE :: u32(1)
TR_PASS_TRANSPARENT :: u32(2)

// Zero is indirect (appends gl_DrawIDARB to descriptor offset); shadow and
// sorted transparent passes name the descriptor directly.
TR_MODE_INDIRECT :: u32(0)
TR_MODE_SHADOW :: u32(1)
TR_MODE_DIRECT :: u32(2)
// Expands the selected entity in screen space so the silhouette covers a few pixels.
TR_MODE_OUTLINE :: u32(3)

// Bounds entities tracked for a selected object's subtree.
TR_OUTLINE_MAX_ENTITIES :: 64

// Vertex shader reads indices via buffer_reference; the fixed-function index
// buffer is only the draw-id pump and must be identity so gl_VertexIndex ==
// element index. Draws keep firstIndex=0 and name model base in the descriptor,
// so this covers the largest single-LOD index count.
TR_IDENTITY_INDEX_COUNT :: 1 << 21

// Caps the CPU-sorted transparent pass (glass, decals, foliage).
TR_TRANSPARENT_MAX :: 256

// Snapshots one transparent draw: asset pools belong to the loader thread and
// must not be read while recording.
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

// Live entries in TR_TRANSPARENT_DRAWS and whether the snapshot is usable.
@(private)
TR_TRANSPARENT_COUNT: int

@(private)
TR_TRANSPARENT_VALID: bool

@(private)
TRADITIONAL_BACKFACE_CULL_ENV_INIT: bool
@(private)
TRADITIONAL_BACKFACE_CULL: bool

// On by default: loader normalizes submesh winding to vertex normals, so one
// global cull side is correct. BF_GPU_BACKFACE_CULL=0 falls back to no-cull
// (fragment shader still flips backface normals).
@(private)
traditional_backface_cull_enabled :: proc() -> bool {
	if !TRADITIONAL_BACKFACE_CULL_ENV_INIT {
		TRADITIONAL_BACKFACE_CULL_ENV_INIT = true
		env := os.get_env_alloc("BF_GPU_BACKFACE_CULL", context.temp_allocator)
		TRADITIONAL_BACKFACE_CULL = !(env == "0" || env == "off" || env == "false")
	}
	return TRADITIONAL_BACKFACE_CULL
}


// Returns false on failure; renderer falls back to clear-only.
// Called from within vulkan_init, so guard checks device handle rather than
// BF_GPU_STATE.vulkan.initialized (flipped at the end of vulkan_init).
vulkan_traditional_init :: proc() -> bool {
	if VULKAN_TRADITIONAL_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] traditional_init called twice; ignoring")
		return true
	}
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] traditional_init before Vulkan device creation")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] traditional_init before descriptor model init")
		return false
	}
	if BF_GPU_STATE.vulkan.swapchain.handle == {} {
		log.error("[BF_GPU/Vulkan] traditional_init before swapchain exists")
		return false
	}

	// AA mode is fixed for the renderer lifetime (pipelines and MSAA targets are
	// built once); switching Msaa* requires a restart.
	VULKAN_TRADITIONAL_STATE.msaa_samples =
		anti_aliasing_samples(BF_GPU_STATE.module.settings.post.aa)

	if !vulkan_traditional_create_depth_attachment() {
		log.error("[BF_GPU/Vulkan] traditional: depth attachment creation failed")
		vulkan_traditional_shutdown()
		return false
	}

	// Resolve pipeline must exist before the post chain (sky pipeline bakes the
	// sample count); descriptor is written after hdr_msaa exists.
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

	// Sky pipeline embeds the same count; drop both sides to 1 if hdr_msaa failed.
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 && BF_GPU_STATE.vulkan.post_chain.hdr_msaa.image == {} {
		VULKAN_TRADITIONAL_STATE.msaa_samples = 1
	}
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 {
		vulkan_traditional_write_msaa_resolve_descriptor()
	}

	// Keeps the forward pass environment binding well-formed without an HDRI.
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

	// Optional shadow map. Failure only loses the shadow term.
	vulkan_shadow_init()

	// Build the billboard/imposter proxy pass up front. Compiling its pipeline
	// lazily from a frame pass (frames already in flight) crashes the NVIDIA
	// driver's background compiler thread on the current driver.
	if !vulkan_imposter_init() {
		log.warn("[BF_GPU/Vulkan] imposter: billboard proxy pass unavailable")
	}

	VULKAN_TRADITIONAL_STATE.initialized = true
	VULKAN_TRADITIONAL_STATE.selection_outline_count = 0
	log.info("[BF_GPU/Vulkan] traditional indirect renderer initialized")
	return true
}

vulkan_traditional_shutdown :: proc() {
	// Idempotent: init failure paths call this before `initialized` is set.
	vulkan_shadow_shutdown()
	vulkan_wind_field_shutdown()
	vulkan_terrain_height_field_shutdown()
	vulkan_weather_roof_shutdown()
	vulkan_traditional_destroy_pipelines()

	vulkan_traditional_destroy_msaa_resolve()
	vulkan_traditional_destroy_depth_attachment()
	vulkan_post_chain_shutdown()
	vulkan_traditional_destroy_fallback_cube()

	if VULKAN_TRADITIONAL_STATE.identity_index_buffer != {} {
		vma.DestroyBuffer(
			BF_GPU_STATE.vulkan.allocator,
			VULKAN_TRADITIONAL_STATE.identity_index_buffer,
			VULKAN_TRADITIONAL_STATE.identity_index_allocation,
		)
	}

	VULKAN_TRADITIONAL_STATE = {}
}

// Leaves depth, resolve, post chain, shadow cache and fallback resources alone.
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
		state.pipeline_depth_prepass_single,
		state.pipeline_opaque_static,
		state.pipeline_opaque_cull_back_static,
		state.pipeline_transparent_static,
		state.pipeline_opaque_no_depth_static,
		state.pipeline_opaque_no_depth_cull_back_static,
		state.pipeline_depth_prepass_static,
		state.pipeline_depth_prepass_single_static,
		state.pipeline_depth_prepass_mask,
		state.pipeline_depth_prepass_mask_static,
		state.pipeline_wireframe_opaque,
		state.pipeline_wireframe_transparent,
		state.pipeline_overdraw,
		state.pipeline_overdraw_opaque_cull,
		state.pipeline_overdraw_opaque_nocull,
		state.pipeline_overdraw_transparent,
		state.pipeline_outline_mark,
		state.pipeline_outline_composite,
	}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{
		state.vertex_shader,
		state.vertex_shader_static,
		state.vertex_depth_shader,
		state.vertex_depth_static_shader,
		state.fragment_shader,
		state.fragment_early_shader,
		state.depth_prepass_shader,
		state.depth_prepass_mask_shader,
		state.overdraw_shader,
		state.wireframe_fragment_shader,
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
	state.pipeline_depth_prepass_single  = nil
	state.pipeline_opaque_static         = nil
	state.pipeline_opaque_cull_back_static = nil
	state.pipeline_transparent_static      = nil
	state.pipeline_opaque_no_depth_static  = nil
	state.pipeline_opaque_no_depth_cull_back_static = nil
	state.pipeline_depth_prepass_static    = nil
	state.pipeline_depth_prepass_single_static = nil
	state.pipeline_depth_prepass_mask      = nil
	state.pipeline_depth_prepass_mask_static = nil
	state.pipeline_wireframe_opaque      = nil
	state.pipeline_wireframe_transparent = nil
	state.wireframe_fragment_shader      = nil
	state.pipeline_overdraw              = nil
	state.pipeline_overdraw_opaque_cull   = nil
	state.pipeline_overdraw_opaque_nocull = nil
	state.pipeline_overdraw_transparent   = nil
	state.pipeline_outline_mark          = nil
	state.pipeline_outline_composite     = nil
	state.vertex_shader                  = nil
	state.vertex_shader_static           = nil
	state.vertex_depth_shader            = nil
	state.vertex_depth_static_shader     = nil
	state.fragment_shader                = nil
	state.fragment_early_shader          = nil
	state.depth_prepass_shader           = nil
	state.depth_prepass_mask_shader      = nil
	state.overdraw_shader                = nil
	state.outline_mark_shader            = nil
	state.outline_composite_vertex       = nil
	state.outline_composite_fragment     = nil
	state.outline_failed                = false
	state.wireframe_failed              = false
	state.overdraw_failed               = false
}

// Rebuilds state that bakes the count: MSAA depth, resolve, geometry pipelines,
// hdr_msaa and sky. Single-sample depth, shadow maps, buffers and sets survive,
// keeping Hi-Z and bindless indices valid. Caller must drain GPU and not record.
vulkan_traditional_set_msaa_samples :: proc(samples: u32) -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	if !state.initialized do return false
	if samples != 1 && samples != 2 && samples != 4 {
		log.warnf("[BF_GPU/Vulkan] traditional: %dx MSAA is not a supported count", samples)
		return false
	}
	if state.msaa_samples == samples &&
	   (samples == 1 || (state.depth_msaa_image != {} && BF_GPU_STATE.vulkan.post_chain.hdr_msaa.image != {})) {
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

	// hdr_msaa mirrors the count; sky pipeline is built against it.
	vulkan_post_chain_rebuild_msaa_target()
	if state.msaa_samples > 1 && BF_GPU_STATE.vulkan.post_chain.hdr_msaa.image == {} {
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

// Consumes a pending AA change at frame start. Rebuild destroys images and
// pipelines in-flight work may reference, so drain GPU first. Runs from upload
// stage before any command buffer records.
vulkan_apply_pending_aa_mode :: proc() {
	if BF_GPU_STATE.vulkan.device == nil do return
	if !VULKAN_TRADITIONAL_STATE.initialized do return

	mode := BF_GPU_STATE.module.settings.post.aa
	want := anti_aliasing_samples(mode)
	if want == VULKAN_TRADITIONAL_STATE.msaa_samples do return

	vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)

	// Proxy pass bakes the sample count; tear down so it lazily re-inits later.
	vulkan_imposter_shutdown()

	ok := vulkan_traditional_set_msaa_samples(want)
	// Terrain and debug pipelines bake the same count. Rebuild only those
	// pipelines in place so terrain buffers, upload caches and the generated
	// terrain material survive the switch.
	vulkan_debug_rebuild_msaa_pipelines()

	got := vulkan_traditional_msaa_samples()
	if !ok {
		log.errorf("[BF_GPU] anti-aliasing switch to %v failed; renderer state is degraded", mode)
	} else if got != want {
		log.warnf("[BF_GPU] anti-aliasing: %v wants %dx MSAA; running at %dx", mode, want, got)
	}
}


vulkan_traditional_initialized :: proc() -> bool {
	return VULKAN_TRADITIONAL_STATE.initialized
}

// Built for the current pipelines / attachments; 1 when off or rejected.
vulkan_traditional_msaa_samples :: proc() -> u32 {
	samples := VULKAN_TRADITIONAL_STATE.msaa_samples
	if samples > 1 do return samples
	return 1
}

// Requested count, both MSAA targets and resolve pipeline must be present.
vulkan_traditional_msaa_active :: proc() -> bool {
	st := &VULKAN_TRADITIONAL_STATE
	return st.msaa_samples > 1 &&
		st.depth_msaa_image != {} && st.depth_msaa_view != {} &&
		BF_GPU_STATE.vulkan.post_chain.hdr_msaa.image != {} && BF_GPU_STATE.vulkan.post_chain.hdr_msaa.view != {} &&
		st.msaa_resolve_pipeline != nil
}

// Shadow and traditional pass builders gate on this identically.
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

	// Read for every indexed draw, so device-local is required; CPU_ONLY makes
	// every index fetch traverse PCIe and dominates geometry cost.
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
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS {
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
	vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
	vulkan_destroy_staging_buffer(staging, staging_alloc)
	if !submitted {
		vulkan_destroy_buffer_now(&vbuf)
		return false
	}

	VULKAN_TRADITIONAL_STATE.identity_index_buffer = vbuf.buffer
	VULKAN_TRADITIONAL_STATE.identity_index_allocation = vbuf.allocation
	return true
}


vulkan_traditional_depth_view_for_frame :: proc() -> vk.ImageView {
	if !VULKAN_TRADITIONAL_STATE.initialized do return {}
	return VULKAN_TRADITIONAL_STATE.depth_image_view
}


// D24_UNORM_S8_UINT depth target sized to the internal render extent.
vulkan_traditional_create_depth_attachment :: proc() -> bool {
	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 {
		log.error("[BF_GPU/Vulkan] traditional: cannot create depth at zero extent")
		return false
	}

	desc := image_description_default(
		.D24_Unorm_S8_Uint,
		{width = extent.width, height = extent.height},
		{.Depth_Stencil_Attachment, .Sampled},
	)
	desc.name = "Traditional.Depth"
	// Register in the backend handle map so view validation can resolve it.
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
		.D24_Unorm_S8_Uint,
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
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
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

// Multisampled depth sibling of depth_image; post chain creates matching
// hdr_msaa and the resolve folds both into single-sample targets.
@(private)
vulkan_traditional_create_msaa_depth_attachment :: proc(extent: vk.Extent2D) -> bool {
	samples := VULKAN_TRADITIONAL_STATE.msaa_samples
	desc := image_description_default(
		.D24_Unorm_S8_Uint,
		{width = extent.width, height = extent.height},
		{.Depth_Stencil_Attachment, .Sampled},
	)
	desc.samples = samples
	desc.name = "Traditional.DepthMSAA"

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

	view_desc := image_view_description_default(handle, .View_2D, .D24_Unorm_S8_Uint)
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
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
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
	if state.depth_msaa_sample_view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, state.depth_msaa_sample_view, nil)
	}
	if state.depth_msaa_view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, state.depth_msaa_view, nil)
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

// Safe from a partial-init path; safe to call multiple times.
vulkan_traditional_destroy_depth_attachment :: proc() {
	state := &VULKAN_TRADITIONAL_STATE
	vulkan_traditional_destroy_msaa_depth_attachment()
	if state.depth_sample_view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, state.depth_sample_view, nil)
	}
	if state.depth_image_view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, state.depth_image_view, nil)
	}
	// Image is owned by the backend handle map; destroy via backend path to free
	// VMA allocation and map entry.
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

// Swapchain recreation: rebuild depth at the new extent. On failure the frame
// path checks the view handle and skips the rendering scope.
vulkan_traditional_recreate_depth_attachment :: proc() {
	if !VULKAN_TRADITIONAL_STATE.initialized do return
	vulkan_traditional_destroy_depth_attachment()
	if !vulkan_traditional_create_depth_attachment() {
		log.error("[BF_GPU/Vulkan] traditional: failed to recreate depth attachment")
	}
	vulkan_post_chain_recreate()
	// Post chain recreated hdr_msaa; rebind resolve descriptor to new views.
	if vulkan_traditional_msaa_active() {
		vulkan_traditional_write_msaa_resolve_descriptor()
	}
}


// Folds multisampled colour and depth into hdr and depth_image; descriptors
// are written later.
@(private)
vulkan_traditional_build_msaa_resolve :: proc() -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	if BF_GPU_STATE.vulkan.device == nil do return false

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
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &state.msaa_resolve_layout) != .SUCCESS {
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
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &state.msaa_resolve_pool) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve pool failed")
		vulkan_backend_destroy_shader_impl(vert)
		vulkan_backend_destroy_shader_impl(frag)
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, state.msaa_resolve_layout, nil)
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
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &state.msaa_resolve_set) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] traditional: MSAA resolve set allocation failed")
		vulkan_backend_destroy_shader_impl(vert)
		vulkan_backend_destroy_shader_impl(frag)
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, state.msaa_resolve_pool, nil)
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, state.msaa_resolve_layout, nil)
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
		// Vulkan ignores depthWriteEnable when depth test is off, so resolve would
		// clear depth to 1.0 and never store gl_FragDepth; post chain (fog, GTAO,
		// Hi-Z) saw the whole scene as sky under MSAA. Enable test (compare
		// LESS_OR_EQUAL, target cleared to 1.0) so resolved depth lands.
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
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, state.msaa_resolve_pool, nil)
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, state.msaa_resolve_layout, nil)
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
	if state.msaa_resolve_pool != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, state.msaa_resolve_pool, nil)
	}
	if state.msaa_resolve_layout != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, state.msaa_resolve_layout, nil)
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
	if BF_GPU_STATE.vulkan.post_chain.hdr_msaa.view == {} || state.depth_msaa_view == {} do return

	sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[BF_GPU_STATE.vulkan.post_chain.post_depth_sampler]; ok do sampler = s

	depth_sample := state.depth_msaa_sample_view
	if depth_sample == {} do depth_sample = state.depth_msaa_view
	infos := [2]vk.DescriptorImageInfo {
		{sampler = sampler, imageView = BF_GPU_STATE.vulkan.post_chain.hdr_msaa.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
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
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(len(writes)), &writes[0], 0, nil)
}

// Resolves hdr_msaa + depth_msaa into single-sample hdr + depth_image; performs
// all layout transitions around its rendering scope.
@(private)
vulkan_traditional_record_msaa_resolve :: proc(cmd: vk.CommandBuffer, hzb_prepass_ran: bool) -> bool {
	state := &VULKAN_TRADITIONAL_STATE
	st := &BF_GPU_STATE.vulkan.post_chain
	pipeline, layout := vulkan_pipeline_vk(state.msaa_resolve_pipeline)
	if pipeline == {} || layout == {} do return false

	// Multisampled sources -> sampled layouts.
	post_chain_transition_color(cmd, st.hdr_msaa.image, st.hdr_msaa.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.hdr_msaa.layout = .SHADER_READ_ONLY_OPTIMAL
	vulkan_traditional_transition_depth_image(cmd, state.depth_msaa_image, state.depth_msaa_layout, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
	state.depth_msaa_layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL

	// Single-sample destinations -> attachment layouts. When the Hi-Z prepass
	// ran, the depth image was read by Hi-Z linearize; wait for that read before
	// overwriting it (WAR).
	post_chain_transition_color(cmd, st.hdr.image, st.hdr.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.hdr.layout = .COLOR_ATTACHMENT_OPTIMAL
	depth_resolve_old_layout: vk.ImageLayout = .UNDEFINED
	if hzb_prepass_ran {
		depth_resolve_old_layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL
	}
	vulkan_traditional_transition_depth_image(cmd, state.depth_image, depth_resolve_old_layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)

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
	// Combined depth format needs a stencil attachment; resolve never touches
	// stencil, so both ops are DONT_CARE.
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
	vulkan_cmd_bind_graphics(cmd, pipeline)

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
		vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 1, &sets[0])
	}
	samples := state.msaa_samples
	vk.CmdPushConstants(cmd, layout, {.FRAGMENT}, 0, u32(size_of(u32)), transmute([^]u8)&samples)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(cmd)

	// Leave targets in layouts the rest of the frame reads (Hi-Z / post chain).
	post_chain_transition_color(cmd, st.hdr.image, st.hdr.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.hdr.layout = .SHADER_READ_ONLY_OPTIMAL
	vulkan_traditional_transition_depth_image(cmd, state.depth_image, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
	return true
}

	// Releases the placeholder cube.
@(private)
vulkan_traditional_destroy_fallback_cube :: proc() {
	st := &VULKAN_TRADITIONAL_STATE
	if st.fallback_cube_view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, st.fallback_cube_view, nil)
	}
	if st.fallback_cube_handle != GPU_IMAGE_INVALID && st.fallback_cube_handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(st.fallback_cube_handle)
	}
	st.fallback_cube_handle = Gpu_Image_Handle(0)
	st.fallback_cube_view = {}
}

	// 1x1x6 cube keeps the forward pass environment binding well-formed.
@(private)
vulkan_traditional_create_fallback_cube :: proc() -> bool {
	st := &VULKAN_TRADITIONAL_STATE

	desc := image_description_default(.R16G16B16A16_Sfloat, {width = 1, height = 1}, {.Sampled})
	desc.array_layers = 6
	desc.cube = true
	desc.name = "Traditional.FallbackCube"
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

// Resolves bound environment cubemaps to Vulkan views + sampler; ok=false when
// no environment has been baked.
@(private)
traditional_environment_sampled :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &BF_GPU_STATE.module.environment
	if env.view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

@(private)
traditional_environment_irradiance :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &BF_GPU_STATE.module.environment
	if env.irradiance_view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.irradiance_view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

@(private)
traditional_environment_sky :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &BF_GPU_STATE.module.environment
	if env.sky_view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.sky_view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

@(private)
traditional_environment_brdf_lut :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	env := &BF_GPU_STATE.module.environment
	if env.brdf_lut_view == Gpu_Image_View_Handle(0) do return {}, {}, false
	v, v_ok := VULKAN_IMAGE_VIEW_MAP[env.brdf_lut_view]
	s, s_ok := VULKAN_SAMPLER_MAP[env.sampler]
	if !v_ok || !s_ok do return {}, {}, false
	return v, s, true
}

// Refreshes this frame slot's per-pass shadow/env descriptors during recording,
// after the slot's previous submission was waited on.
@(private)
vulkan_traditional_write_scene_sets :: proc(slot: int) {
	env_view, env_sampler, _ := traditional_environment_sampled()
	irr_view, irr_sampler, irr_ok := traditional_environment_irradiance()
	if env_view == {} {
		env_view = VULKAN_TRADITIONAL_STATE.fallback_cube_view
		if s, ok := VULKAN_SAMPLER_MAP[BF_GPU_STATE.vulkan.post_chain.post_sampler]; ok do env_sampler = s
		irr_view = env_view
		irr_sampler = env_sampler
	}
	if !irr_ok {
		irr_view = env_view
		irr_sampler = env_sampler
	}

	brdf_view, brdf_sampler, brdf_ok := traditional_environment_brdf_lut()
	if !brdf_ok {
		// A 2D post target keeps the descriptor well-formed until the LUT exists;
		// the shader falls back to the analytic split-sum when the sample is unavailable.
		brdf_view = BF_GPU_STATE.vulkan.post_chain.hdr.view
		if s, ok := VULKAN_SAMPLER_MAP[BF_GPU_STATE.vulkan.post_chain.post_sampler]; ok {
			brdf_sampler = s
		}
	}

	shadow_view, shadow_sampler, shadow_ok := vulkan_shadow_static()
	if !shadow_ok {
		// Nothing rendered yet: point at the environment cube; shader checks
		// shadowEnabled before sampling.
		shadow_view = env_view
		shadow_sampler = env_sampler
	}
	shadow_dynamic_view, shadow_dynamic_sampler, dynamic_ok := vulkan_shadow_dynamic()
	if !dynamic_ok {
		shadow_dynamic_view = shadow_view
		shadow_dynamic_sampler = shadow_sampler
	}

	// Screen-space sun contact shadows: fall back to the HDR view so the
	// descriptor stays well-formed when the feature is off/unavailable; the
	// shading flag prevents any fetch in that case.
	chain := &BF_GPU_STATE.vulkan.post_chain
	sun_contact_view := chain.sun_contact.view
	sun_contact_sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[chain.post_sampler]; ok do sun_contact_sampler = s
	if sun_contact_view == {} do sun_contact_view = chain.hdr.view

	vulkan_descriptor_update_per_pass_scene(
		slot,
		shadow_view, shadow_sampler,
		shadow_dynamic_view, shadow_dynamic_sampler,
		env_view, env_sampler,
		irr_view, irr_sampler,
		brdf_view, brdf_sampler,
		sun_contact_view, sun_contact_sampler,
	)
}

// Must run before the slot's command buffer records: updating a bound
// descriptor set invalidates that buffer (VUID-vkEndCommandBuffer-...).
vulkan_traditional_prepare_frame_sets :: proc(slot: int) {
	vulkan_post_chain_prepare_frame_sets(slot)
	vulkan_traditional_write_scene_sets(slot)
}


// Safely releases selection-outline shader modules after a partial build.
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

// Two pipelines: stencil mark redraws the selected entity (expanded, then
// normal) without colour; fullscreen composite paints the surviving ring.
// Built lazily on first selection; failure latches `outline_failed`.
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

	color_formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}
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
		// Depth-test against scene so occluded silhouette parts are not marked;
		// no depth write.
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

// Builds fillModeNonSolid variants on demand for the Wireframe debug view.
@(private)
vulkan_traditional_build_wireframe_pipelines :: proc() -> bool {
	when ODIN_DEBUG {
		state := &VULKAN_TRADITIONAL_STATE
		if state.pipeline_wireframe_opaque != nil && state.pipeline_wireframe_transparent != nil do return true
		if state.wireframe_failed do return false
		if !BF_GPU_STATE.vulkan.fill_mode_non_solid_available do return false
		if state.vertex_shader == nil || state.fragment_shader == nil {
			state.wireframe_failed = true
			return false
		}

		// The view only draws flat white edges; the dedicated fragment stage avoids
		// running the full shading program in a no-cull LINE pipeline, which
		// crashes the NVIDIA driver's background thread on dense foliage scenes.
		// It also keeps material sampling and virtual-texture requests out of the
		// debug view.
		wire_frag := state.wireframe_fragment_shader
		if wire_frag == nil {
			wire_frag = vulkan_backend_compile_shader_impl(
				strings.clone_to_cstring("Passes/Debug/Wireframe.frag", context.temp_allocator),
				"fragment",
			)
			if wire_frag == nil {
				log.warn("[BF_GPU/Vulkan] traditional: wireframe fragment shader unavailable; wireframe disabled")
				state.wireframe_failed = true
				return false
			}
			state.wireframe_fragment_shader = wire_frag
		}

		color_formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}
		set_layouts := vulkan_descriptor_pipeline_layouts()
		samples := vulkan_traditional_msaa_samples()
		base := Graphics_Pipeline_Description {
			vertex_shader          = state.vertex_shader,
			fragment_shader        = wire_frag,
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

// Builds additive overdraw variant on demand for the Overdraw debug view.
@(private)
vulkan_traditional_build_overdraw_pipeline :: proc() -> bool {
	when ODIN_DEBUG {
		state := &VULKAN_TRADITIONAL_STATE
		if state.pipeline_overdraw != nil do return true
		if state.overdraw_failed do return false
		if state.vertex_shader == nil do return false

		overdraw_format := BF_GPU_STATE.vulkan.post_chain.overdraw.format
		if overdraw_format == .UNDEFINED || BF_GPU_STATE.vulkan.post_chain.overdraw.image == {} do return false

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

		// Depth-aware replay siblings. Opaque matches the prepass-equal shading
		// pipeline and its single-sided culling; transparent keeps the scene depth
		// test so hidden fragments are not counted. Null results fall back to the
		// raw overdraw replay above.
		depth_aware := overdraw_desc
		depth_aware.depth_format = state.depth_format
		depth_aware.depth_test = true
		depth_aware.depth_write = false
		depth_aware.depth_compare = .EQUAL

		opaque_nocull_desc := depth_aware
		opaque_nocull_desc.name = "BF_GPU.Traditional.Overdraw.OpaqueDepth"
		opaque_nocull := vulkan_create_graphics_pipeline(&opaque_nocull_desc)

		opaque_cull_desc := depth_aware
		opaque_cull_desc.name = "BF_GPU.Traditional.Overdraw.OpaqueDepth.CullBack"
		opaque_cull_desc.cull_mode = {.FRONT}
		opaque_cull := vulkan_create_graphics_pipeline(&opaque_cull_desc)

		transparent_desc := depth_aware
		transparent_desc.name = "BF_GPU.Traditional.Overdraw.TransparentDepth"
		transparent_desc.depth_compare = .LESS_OR_EQUAL
		transparent := vulkan_create_graphics_pipeline(&transparent_desc)

		if opaque_nocull == nil || opaque_cull == nil || transparent == nil {
			if opaque_nocull != nil do vulkan_backend_destroy_pipeline_impl(opaque_nocull)
			if opaque_cull != nil do vulkan_backend_destroy_pipeline_impl(opaque_cull)
			if transparent != nil do vulkan_backend_destroy_pipeline_impl(transparent)
			opaque_nocull = nil
			opaque_cull = nil
			transparent = nil
			log.warn("[BF_GPU/Vulkan] traditional: depth-aware overdraw pipelines failed; using raw overdraw")
		}

		state.pipeline_overdraw = overdraw_pipeline
		state.pipeline_overdraw_opaque_cull = opaque_cull
		state.pipeline_overdraw_opaque_nocull = opaque_nocull
		state.pipeline_overdraw_transparent = transparent
		state.overdraw_shader  = overdraw_frag
		return true
	}
	return false
}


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
@(private) TR_BUILD_DEPTH_PREPASS_SINGLE        :: 12
@(private) TR_BUILD_DEPTH_PREPASS_SINGLE_STATIC :: 13
@(private) TR_BUILD_DEPTH_PREPASS_MASK          :: 14
@(private) TR_BUILD_DEPTH_PREPASS_MASK_STATIC   :: 15
@(private) TR_BUILD_JOB_COUNT                   :: 16

// Compiles vert + frag and builds base graphics pipelines in parallel.
// Outline / wireframe / overdraw variants are built lazily on demand.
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

	frag_early := vulkan_backend_compile_shader_impl_defines(
		strings.clone_to_cstring(
			"Passes/Shading/Traditional/TraditionalEarly.frag",
			context.temp_allocator,
		),
		"fragment",
		frag_defines,
	)
	if frag_early == nil {
		log.warn("[BF_GPU/Vulkan] traditional: TraditionalEarly.frag unavailable; depth-write-off pipelines keep the normal fragment shader")
	}
	early_frag := frag if frag_early == nil else frag_early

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

	// Leaf-card mask sibling of the depth prepass fragment. Optional: without it
	// the prepass runs depth-only and AO foliage routing stays off.
	depth_mask_frag: rawptr
	depth_mask_fresh := false
	if depth_fresh {
		depth_mask_frag = vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring(
				"Passes/Shading/Traditional/TraditionalDepthMask.frag",
				context.temp_allocator,
			),
			"fragment",
		)
		if depth_mask_frag == nil {
			log.warn("[BF_GPU/Vulkan] traditional: leaf-mask prepass shader unavailable; AO foliage routing disabled")
		} else {
			depth_mask_fresh = true
		}
	}

	// Depth prepass only needs position + UV/material for alpha test; the
	// depth-only vertex body skips normal/tangent decode and transforms.
	depth_vert := vert
	depth_vert_static := vert_static
	depth_vert_owned: rawptr = nil
	depth_vert_static_owned: rawptr = nil
	if depth_fresh {
		if v := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Shading/Common/TraditionalDepth.vert", context.temp_allocator),
			"vertex",
		); v != nil {
			depth_vert = v
			depth_vert_owned = v
		} else {
			log.warn("[BF_GPU/Vulkan] traditional: TraditionalDepth.vert unavailable; depth prepass keeps full vertex shader")
		}
		if vert_static != nil {
			if v := vulkan_backend_compile_shader_impl(
				strings.clone_to_cstring("Passes/Shading/Common/TraditionalDepthStatic.vert", context.temp_allocator),
				"vertex",
			); v != nil {
				depth_vert_static = v
				depth_vert_static_owned = v
			}
		}
	}

	layouts := vulkan_descriptor_pipeline_layouts()
	set_layouts := layouts
	push_constant_size := TR_PC_BYTE_SIZE
	depth_format := state.depth_format
	hdr_formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}
	leaf_mask_formats := [1]vk.Format{.R8_UNORM}
	samples := vulkan_traditional_msaa_samples()

	descs:   [TR_BUILD_JOB_COUNT]Graphics_Pipeline_Description
	results: [TR_BUILD_JOB_COUNT]rawptr
	job_count := TR_BUILD_JOB_COUNT
	if !depth_mask_fresh do job_count = TR_BUILD_DEPTH_PREPASS_MASK

	base := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.Opaque",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = push_constant_size,
		descriptor_set_layouts = set_layouts,
		// Shading renders into scene-referred HDR, not the swapchain.
		color_formats          = hdr_formats[:],
		depth_format           = depth_format,
		depth_test             = true,
		depth_write            = true,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = samples,
		// Enabled when multisampled; materials opt in via MATERIAL_FLAG_ALPHA_TO_COVERAGE,
		// non-opted fragments write alpha 1.0. Ignored at samples == 1.
		alpha_to_coverage      = state.msaa_samples > 1,
		blend_enable           = false,
	}
	descs[TR_BUILD_OPAQUE] = base

	// Single-sided opaque with hardware culling. Authored winding makes the
	// camera-facing face the shader's `!gl_FrontFacing` side, so culling the away
	// side is CULL_FRONT with same frontFace as the no-cull pipeline. Double-sided
	// stays no-cull. Failure falls back to no-cull.
	cull_back_desc := base
	cull_back_desc.name      = "BF_GPU.Traditional.Opaque.CullBack"
	cull_back_desc.cull_mode = {.FRONT}
	descs[TR_BUILD_CULL_BACK] = cull_back_desc

	transparent_desc := base
	transparent_desc.name              = "BF_GPU.Traditional.Transparent"
	transparent_desc.fragment_shader   = early_frag
	transparent_desc.depth_write       = false
	transparent_desc.blend_enable      = true
	// Blended transparency must not be coverage-masked.
	transparent_desc.alpha_to_coverage = false
	descs[TR_BUILD_TRANSPARENT] = transparent_desc

	// Depth prepass. Non-fatal: without it the shading pass keeps writing depth.
	no_depth_desc := base
	no_depth_desc.name            = "BF_GPU.Traditional.Opaque.NoDepth"
	no_depth_desc.fragment_shader = early_frag
	no_depth_desc.depth_write     = false
	// Prepass wrote these fragments' depth, so shading tests EQUAL and rejects
	// everything the prepass culled (including alpha-test holes) at early-Z
	// before the heavy PCSS/IBL shader.
	no_depth_desc.depth_compare = .EQUAL
	descs[TR_BUILD_NO_DEPTH] = no_depth_desc

	// Cull-back sibling for the single-sided region with prepass depth.
	no_depth_back_desc := no_depth_desc
	no_depth_back_desc.name      = "BF_GPU.Traditional.Opaque.NoDepth.CullBack"
	no_depth_back_desc.cull_mode = {.FRONT}
	descs[TR_BUILD_NO_DEPTH_CULL_BACK] = no_depth_back_desc

	depth_desc := base
	if depth_fresh {
		depth_desc = Graphics_Pipeline_Description {
			name                   = "BF_GPU.Traditional.DepthPrepass",
			vertex_shader          = depth_vert,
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

	// Single-sample sibling used by extension scene passes whose targets are
	// not multisampled (the MSAA pipeline above mismatches those render passes).
	depth_single_desc := depth_desc
	depth_single_desc.name = "BF_GPU.Traditional.DepthPrepass.Single"
	depth_single_desc.samples = 1
	descs[TR_BUILD_DEPTH_PREPASS_SINGLE] = depth_single_desc

	// Single-sample prepass that also writes the full-res R8 leaf-card mask, so
	// the composite can route screen-space AO off foliage leaves.
	depth_mask_desc := Graphics_Pipeline_Description {}
	if depth_mask_fresh {
		depth_mask_desc = Graphics_Pipeline_Description {
			name                   = "BF_GPU.Traditional.DepthPrepass.Mask",
			vertex_shader          = depth_vert,
			fragment_shader        = depth_mask_frag,
			push_constant_size     = push_constant_size,
			descriptor_set_layouts = set_layouts,
			color_formats          = leaf_mask_formats[:],
			depth_format           = depth_format,
			depth_test             = true,
			depth_write            = true,
			cull_mode              = {},
			front_face             = .CLOCKWISE,
			samples                = 1,
			blend_enable           = false,
		}
	}
	descs[TR_BUILD_DEPTH_PREPASS_MASK] = depth_mask_desc
	depth_mask_static := depth_mask_desc
	if depth_mask_fresh {
		depth_mask_static.name = "BF_GPU.Traditional.DepthPrepass.Mask.Static"
		if depth_vert_static != nil {
			depth_mask_static.vertex_shader = depth_vert_static
		}
	}
	descs[TR_BUILD_DEPTH_PREPASS_MASK_STATIC] = depth_mask_static

	// Static-vertex siblings. If TraditionalStatic.vert failed, descriptors stay
	// valid with nil stored handles so the recorder falls back to full vertex.
	static_opaque := base
	static_cull_back := cull_back_desc
	static_transparent := transparent_desc
	static_no_depth := no_depth_desc
	static_no_depth_back := no_depth_back_desc
	static_depth := depth_desc
	static_depth_single := depth_single_desc
	if vert_static != nil {
		static_opaque.vertex_shader = vert_static
		static_cull_back.vertex_shader = vert_static
		static_transparent.vertex_shader = vert_static
		static_no_depth.vertex_shader = vert_static
		static_no_depth_back.vertex_shader = vert_static
		static_depth.vertex_shader = depth_vert_static if depth_vert_static != nil else vert_static
		static_depth_single.vertex_shader = static_depth.vertex_shader
		static_opaque.name = "BF_GPU.Traditional.Opaque.Static"
		static_cull_back.name = "BF_GPU.Traditional.Opaque.CullBack.Static"
		static_transparent.name = "BF_GPU.Traditional.Transparent.Static"
		static_no_depth.name = "BF_GPU.Traditional.Opaque.NoDepth.Static"
		static_no_depth_back.name = "BF_GPU.Traditional.Opaque.NoDepth.CullBack.Static"
		static_depth.name = "BF_GPU.Traditional.DepthPrepass.Static"
		static_depth_single.name = "BF_GPU.Traditional.DepthPrepass.Single.Static"
	}
	descs[TR_BUILD_OPAQUE_STATIC]             = static_opaque
	descs[TR_BUILD_CULL_BACK_STATIC]          = static_cull_back
	descs[TR_BUILD_TRANSPARENT_STATIC]        = static_transparent
	descs[TR_BUILD_NO_DEPTH_STATIC]           = static_no_depth
	descs[TR_BUILD_NO_DEPTH_CULL_BACK_STATIC] = static_no_depth_back
	descs[TR_BUILD_DEPTH_PREPASS_STATIC]      = static_depth
	descs[TR_BUILD_DEPTH_PREPASS_SINGLE_STATIC] = static_depth_single

	shared := Parallel_Build_Shared {
		graphics   = descs[:job_count],
		results    = results[:job_count],
	}
	parallel_build_run(&shared)

	state.vertex_shader                        = vert
	state.vertex_shader_static                 = nil
	if vert_static != nil && results[TR_BUILD_OPAQUE_STATIC] != nil {
		state.vertex_shader_static = vert_static
	}
	state.vertex_depth_shader                  = depth_vert_owned
	state.vertex_depth_static_shader           = depth_vert_static_owned
	state.fragment_shader                      = frag
	state.fragment_early_shader                = frag_early
	state.pipeline_opaque                      = results[TR_BUILD_OPAQUE]
	state.pipeline_opaque_cull_back            = results[TR_BUILD_CULL_BACK]
	state.pipeline_transparent                 = results[TR_BUILD_TRANSPARENT]
	state.pipeline_opaque_no_depth             = results[TR_BUILD_NO_DEPTH]
	state.pipeline_opaque_no_depth_cull_back   = results[TR_BUILD_NO_DEPTH_CULL_BACK]
	if depth_fresh {
		state.pipeline_depth_prepass = results[TR_BUILD_DEPTH_PREPASS]
		state.pipeline_depth_prepass_static = results[TR_BUILD_DEPTH_PREPASS_STATIC]
		state.pipeline_depth_prepass_single = results[TR_BUILD_DEPTH_PREPASS_SINGLE]
		state.pipeline_depth_prepass_single_static = results[TR_BUILD_DEPTH_PREPASS_SINGLE_STATIC]
		if state.pipeline_depth_prepass != nil {
			state.depth_prepass_shader = depth_frag
		} else {
			log.warn("[BF_GPU/Vulkan] traditional: depth prepass pipeline failed; prepass disabled")
			vulkan_backend_destroy_shader_impl(depth_frag)
		}
	}
	if depth_mask_fresh {
		state.pipeline_depth_prepass_mask = results[TR_BUILD_DEPTH_PREPASS_MASK]
		state.pipeline_depth_prepass_mask_static = results[TR_BUILD_DEPTH_PREPASS_MASK_STATIC]
		if state.pipeline_depth_prepass_mask != nil {
			state.depth_prepass_mask_shader = depth_mask_frag
		} else {
			log.warn("[BF_GPU/Vulkan] traditional: leaf-mask prepass pipeline failed; AO foliage routing disabled")
			vulkan_backend_destroy_shader_impl(depth_mask_frag)
		}
	}

	if results[TR_BUILD_OPAQUE_STATIC] != nil {
		state.pipeline_opaque_static                 = results[TR_BUILD_OPAQUE_STATIC]
		state.pipeline_opaque_cull_back_static       = results[TR_BUILD_CULL_BACK_STATIC]
		state.pipeline_transparent_static            = results[TR_BUILD_TRANSPARENT_STATIC]
		state.pipeline_opaque_no_depth_static        = results[TR_BUILD_NO_DEPTH_STATIC]
		state.pipeline_opaque_no_depth_cull_back_static = results[TR_BUILD_NO_DEPTH_CULL_BACK_STATIC]
	} else if vert_static != nil {
		// The batch would have failed the whole build; keep full-vertex path.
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


// Screen-space sun contact shadows need the depth prepass, single-sample depth
// (the map samples depth_sample_view) and the post chain's march/filter
// resources. When any prerequisite is missing the feature is inert and the
// shading flag stays clear so nothing is sampled.
vulkan_traditional_sun_contact_shadows_active :: proc() -> bool {
	s := &BF_GPU_STATE.module.settings
	st := &BF_GPU_STATE.vulkan.post_chain
	if !s.sun_contact_shadows || gpu_low_tier() do return false
	if vulkan_traditional_msaa_active() do return false
	if VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass == nil do return false
	if !st.initialized do return false
	if st.pipeline_sun_contact == nil || st.pipeline_sun_contact_filter == nil do return false
	if st.sun_contact.image == {} || st.sun_contact_raw.image == {} do return false
	return true
}

// Packs per-frame shading toggles into the `shading_flags` word (shader parity).
traditional_shading_flags :: proc() -> u32 {
	flags: u32 = 0
	if BF_GPU_STATE.module.settings.specular_antialiasing do flags |= TR_SHADING_SPECULAR_AA
	if BF_GPU_STATE.module.bindless_ab_bypass do flags |= TR_SHADING_BINDLESS_BYPASS
	// Gates shader's opt-in A2C path; only meaningful while multisampled.
	if vulkan_traditional_msaa_active() do flags |= TR_SHADING_ALPHA_TO_COVERAGE
	// Screenspace sun contact-shadow map bound this frame.
	if vulkan_traditional_sun_contact_shadows_active() do flags |= TR_SHADING_SUN_CONTACT_SHADOWS
	return flags
}

// Base push-constant block shared by shading and the Hi-Z depth prepass.
@(private)
vulkan_traditional_base_pc :: proc(frame_ctx: ^Frame_Context_State) -> PC_Traditional_Meshlet_Pass {
	return PC_Traditional_Meshlet_Pass {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		base_descriptor_offset           = 0,
		material_render_type             = 0,
		disable_cone_culling             = 1,
		shadow_cascade_index             = 0,
		override_entity                  = INVALID_INDEX,
		debug_view                       = debug_view_geometry_code(),
		shading_flags                    = traditional_shading_flags(),
		foliage_wind_plant_buffer_addr   = vulkan_foliage_wind_plant_addr(frame_ctx),
	}
}

@(private)
HZB_PREPASS_OVERRIDE_READ: bool
	// -1 = unset (auto), 0 = forced off, 1 = forced on.
@(private)
HZB_PREPASS_OVERRIDE: i8 = -1

// Terrain shading can consume the Hi-Z prepass depth (no depth write, early
// fragment tests); BF_GPU_TERRAIN_PREPASS_EARLY=0 keeps the writing pipeline.
@(private)
TERRAIN_PREPASS_EARLY_OVERRIDE: i8 = -1
@(private)
terrain_prepass_early_enabled :: proc() -> bool {
	if TERRAIN_PREPASS_EARLY_OVERRIDE < 0 {
		TERRAIN_PREPASS_EARLY_OVERRIDE = 1
		env := os.get_env_alloc("BF_GPU_TERRAIN_PREPASS_EARLY", context.temp_allocator)
		if env == "0" || env == "off" || env == "false" do TERRAIN_PREPASS_EARLY_OVERRIDE = 0
	}
	return TERRAIN_PREPASS_EARLY_OVERRIDE != 0
}
// Frame id whose depth image was filled by the Hi-Z depth prepass this frame.
// The main Traditional pass reuses that depth instead of running a second
// identical opaque depth prepass; ~= no frame.
@(private)
HZB_PREPASS_FRAME: u64 = ~u64(0)

// Prepass renders opaque + terrain depth-only to seed the pyramid from *this*
// frame. The temporal N-1 fallback projects with this frame's camera but samples
// last frame's depth, so a quick look up falsely rejects newly visible chunks
// and static hills are under-rejected. Defaults ON for discrete GPUs with
// terrain occlusion; integrated GPUs stay on the temporal pyramid.
// BF_GPU_HZB_PREPASS=0 forces temporal, =1 forces prepass.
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
	// Auto: integrated GPUs stay on the previous-frame pyramid; discrete GPUs
	// get the fresh prepass.
	if !gpu_profile_prefers_fresh_hiz_prepass(BF_GPU_STATE.vulkan.profile) do return false
	// Auto: only with terrain self-occlusion enabled and terrain live.
	return terrain_hzb_env_enabled() && terrain_mesh_active()
}

// The Hi-Z prepass renders single-sample depth even when geometry is multisampled
// (see vulkan_traditional_record_hzb_prepass); only the mesh-shader path falls
// back to the end-of-frame pyramid.
// Static per frame: culling and pass-order decisions read it once.
vulkan_traditional_hzb_prepass_available :: proc() -> bool {
	if !BF_GPU_STATE.module.settings.hiz_occlusion do return false
	if !BF_GPU_STATE.module.settings.depth_prepass do return false
	if !vulkan_hiz_initialized() do return false
	if !vulkan_culling_initialized() do return false
	if !vulkan_compaction_initialized() do return false
	if !vulkan_traditional_initialized() do return false
	if !vulkan_traditional_geometry_ready() do return false
	if VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass == nil do return false
	if vulkan_traditional_msaa_active() && VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_single == nil do return false
	if vulkan_meshlet_initialized() do return false
	// Async compute: frame records leading compute (upload + prepass cull +
	// compaction) then graphics (prepass -> Hi-Z -> shade cull -> draw). The
	// recorder redirects later compute onto the graphics buffer, so shade cull
	// runs on graphics after Hi-Z.
	if BF_GPU_STATE.module.gpu.cpu_visibility do return false
	if render_probe_skip_geometry() do return false
	if !hzb_prepass_env_enabled() do return false
	return true
}

// Real-index draws bind the shared index arena whose absolute offsets the
// commands carry as firstIndex; identity buffer is last resort when empty.
@(private)
traditional_index_buffer :: proc() -> vk.Buffer {
	arena := gpu_arena_for_class(.Index)
	if arena != nil && arena.initialized && arena.buffer != {} {
		return arena.buffer
	}
	return VULKAN_TRADITIONAL_STATE.identity_index_buffer
}

// Frame id whose leaf-card mask was filled by a prepass this frame; ~= none.
@(private)
TRADITIONAL_LEAF_MASK_FRAME: u64 = ~u64(0)

traditional_leaf_mask_frame_valid :: proc(frame_idx: u64) -> bool {
	return TRADITIONAL_LEAF_MASK_FRAME == frame_idx &&
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask != nil
}

// Renders opaque bucket into scene depth before Hi-Z using the frustum-only
// compact list (superset of shade list, so depth is never farther than shading
// draws). Traditional pass clears and re-renders depth afterwards; only Hi-Z reads.
vulkan_traditional_record_hzb_prepass :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	if !vulkan_traditional_hzb_prepass_available() do return true
	if cmd_buffer == {} || frame_ctx == nil do return false

	st := &BF_GPU_STATE.vulkan.post_chain
	if st.hdr.image == {} do return true
	// Apply pending graph material before binding so Hi-Z matches this frame.
	terrain_consume_generated()
	depth_image := VULKAN_TRADITIONAL_STATE.depth_image
	depth_view := VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_image == {} || depth_view == {} do return true

	// The Hi-Z target and linearize consume single-sample depth, so under MSAA
	// use the single-sample depth-only pipelines instead of the multisampled
	// ones; the main geometry pass still owns its own multisampled prepass.
	hzb_msaa := vulkan_traditional_msaa_active()
	full_depth := VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass
	static_depth := VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_static
	if hzb_msaa {
		full_depth = VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_single
		static_depth = VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_single_static
	}
	// Mark leaf-card pixels in the shared mask target while the single-sample
	// prepass already visits every opaque fragment (MSAA too: the Hi-Z prepass
	// is single-sample even when the main pass is multisampled).
	mask_ready := post_ao_foliage_route_enabled() &&
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask != nil &&
		st.foliage_mask.image != {} && st.foliage_mask.view != {}
	if mask_ready {
		mask_static := VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask_static
		if mask_static == nil do mask_static = VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask
		full_depth = VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask
		static_depth = mask_static
	}
	pipeline, layout := vulkan_pipeline_vk(traditional_pick(full_depth, static_depth))
	if pipeline == {} || layout == {} do return true

	fid := int(BF_GPU_STATE.vulkan.frame_index)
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
	mask_attachment: vk.RenderingAttachmentInfo
	if mask_ready {
		post_chain_transition_color(cmd_buffer, st.foliage_mask.image, st.foliage_mask.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.foliage_mask.layout = .COLOR_ATTACHMENT_OPTIMAL
		mask_attachment = vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = st.foliage_mask.view,
			imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0.0, 0.0, 0.0, 0.0}}},
		}
		render_info.colorAttachmentCount = 1
		render_info.pColorAttachments = &mask_attachment
	}
	vk.CmdBeginRendering(cmd_buffer, &render_info)
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)

	base_pc := vulkan_traditional_base_pc(frame_ctx)
	// This single-sample pass seeds occlusion only; keep A2C materials in the
	// depth image instead of discarding them as the multisampled prepass does.
	if hzb_msaa do base_pc.shading_flags &= ~TR_SHADING_ALPHA_TO_COVERAGE
	split_opaque := !BF_GPU_STATE.module.gpu.cpu_visibility && indirect_count_compaction_active(frame_ctx)
	ok := true
	if split_opaque {
		ok = traditional_draw_split_opaque(
			cmd_buffer, frame_ctx, base_pc, TR_PASS_OPAQUE,
			full_depth, static_depth, full_depth, static_depth,
		)
	} else {
		ok = vulkan_traditional_draw_pass(
			cmd_buffer, frame_ctx, pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
		)
	}
	// Terrain is not in the compact map list; replay depth-only for the pyramid.
	// The mask scope carries a colour attachment the terrain depth pipeline does
	// not declare, so terrain runs in its own depth-only scope after it.
	if ok && !mask_ready {
		_ = terrain_mesh_record_depth_prepass(cmd_buffer)
	}
	vk.CmdEndRendering(cmd_buffer)
	if mask_ready {
		post_chain_transition_color(cmd_buffer, st.foliage_mask.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.foliage_mask.layout = .SHADER_READ_ONLY_OPTIMAL
		if ok {
			terrain_depth_attachment := vk.RenderingAttachmentInfo {
				sType       = .RENDERING_ATTACHMENT_INFO,
				imageView   = depth_view,
				imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				loadOp      = .LOAD,
				storeOp     = .STORE,
			}
			terrain_info := vk.RenderingInfo {
				sType = .RENDERING_INFO,
				renderArea = vk.Rect2D {
					offset = vk.Offset2D{x = 0, y = 0},
					extent = st.render_extent,
				},
				layerCount           = 1,
				colorAttachmentCount = 0,
				pColorAttachments    = nil,
				pDepthAttachment     = &terrain_depth_attachment,
				pStencilAttachment   = &terrain_depth_attachment,
			}
			vk.CmdBeginRendering(cmd_buffer, &terrain_info)
			_ = terrain_mesh_record_depth_prepass(cmd_buffer)
			vk.CmdEndRendering(cmd_buffer)
		}
	}
	if !ok {
		log.error("[BF_GPU/Vulkan] traditional: Hi-Z depth prepass draw failed")
		return false
	}
	if mask_ready do TRADITIONAL_LEAF_MASK_FRAME = frame_ctx.frame_idx

	// Attachment -> sampled, publishing depth writes to Hi-Z linearize next.
	vulkan_traditional_transition_depth_image(
		cmd_buffer,
		depth_image,
		.DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	)
	HZB_PREPASS_FRAME = frame_ctx.frame_idx
	return true
}

// Records geometry: optional depth prepass, opaque + sky + transparent, then
// selection outline. Post chain records in the next Frame_Recorder pass.
// The culling pass's compute-to-indirect barrier is the only sync needed.
vulkan_record_traditional_passes :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Vulkan_Frame,
	image_index: u32,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	if !VULKAN_TRADITIONAL_STATE.initialized do return true
	if cmd_buffer == {} || frame == nil || frame_ctx == nil do return false
	if !vulkan_traditional_geometry_ready() do return true

	st := &BF_GPU_STATE.vulkan.post_chain
	if st.hdr.image == {} do return true

	// Atmosphere LUT bakes must complete before the sky is drawn into the
	// geometry target and before the composite samples the aerial volume.
	_ = vulkan_atmosphere_record(cmd_buffer, frame_ctx)

	// With MSAA geometry targets the multisampled pair; resolve folds into
	// single-sample hdr + depth_image. Otherwise targets them directly.
	msaa := vulkan_traditional_msaa_active()
	hzb_prepass_ran := HZB_PREPASS_FRAME == frame_ctx.frame_idx
	color_target := &st.hdr
	if msaa do color_target = &st.hdr_msaa
	depth_image := VULKAN_TRADITIONAL_STATE.depth_image
	depth_view := VULKAN_TRADITIONAL_STATE.depth_image_view
	if msaa {
		depth_image = VULKAN_TRADITIONAL_STATE.depth_msaa_image
		depth_view  = VULKAN_TRADITIONAL_STATE.depth_msaa_view
	}

	// Depth+stencil -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL; prepass opens its own
	// depth-only scope. The Hi-Z prepass leaves the single-sample depth in
	// read-only layout, while the MSAA sibling tracks its own layout.
	depth_old_layout: vk.ImageLayout = .UNDEFINED
	if msaa {
		depth_old_layout = VULKAN_TRADITIONAL_STATE.depth_msaa_layout
	} else if hzb_prepass_ran {
		depth_old_layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL
	}
	vulkan_traditional_transition_depth_image(cmd_buffer, depth_image, depth_old_layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
	if msaa do VULKAN_TRADITIONAL_STATE.depth_msaa_layout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL

	// Wireframe swaps in fillModeNonSolid pipelines; missing degrades to normal.
	use_wireframe := false
	when ODIN_DEBUG {
		use_wireframe = BF_GPU_STATE.module.debug.view == .Wireframe &&
			debug_wireframe_pipeline_available()
	}
	opaque_full_raw := VULKAN_TRADITIONAL_STATE.pipeline_opaque
	opaque_static_raw := VULKAN_TRADITIONAL_STATE.pipeline_opaque_static
	transparent_raw := traditional_pick(
		VULKAN_TRADITIONAL_STATE.pipeline_transparent,
		VULKAN_TRADITIONAL_STATE.pipeline_transparent_static,
	)
	if use_wireframe {
		opaque_full_raw = VULKAN_TRADITIONAL_STATE.pipeline_wireframe_opaque
		opaque_static_raw = nil
		transparent_raw = VULKAN_TRADITIONAL_STATE.pipeline_wireframe_transparent
	}

	// Depth prepass fills depth so shading tests LESS_OR_EQUAL and rejects hidden
	// fragments. Under MSAA it also discards opted-in A2C materials.
	full_depth := VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass
	static_depth := VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_static
	prepass_pipeline, prepass_layout := vulkan_pipeline_vk(traditional_pick(
		full_depth,
		static_depth,
	))
	// The Hi-Z prepass already filled this frame's depth with the frustum-visible
	// opaque superset + terrain, so the main pass can load it instead of
	// re-rendering the same depths. The shade-cull list is a subset, and every
	// visible surface's nearest depth matches; this removes the duplicate pass.
	reuse_hzb_depth := hzb_prepass_ran &&
		!use_wireframe &&
		!vulkan_traditional_msaa_active()
	prepass_active := (BF_GPU_STATE.module.settings.depth_prepass ||
		vulkan_traditional_sun_contact_shadows_active()) &&
		!use_wireframe &&
		!render_probe_skip_geometry() &&
		prepass_pipeline != {} &&
		prepass_layout != {}
	// Under MSAA shading keeps writing depth (A2C relies on it); single-sample
	// can skip since prepass filled it. The prepass list is kept a frustum-only
	// superset of the shade list (temporal overlap culling is disabled whenever
	// a fresh prepass runs), so EQUAL + no depth write is always safe here and
	// lets the early-fragment-test shader reject covered pixels before shading.
	// Single-sample main prepass can also fill the leaf-card mask when the Hi-Z
	// prepass did not run this frame.
	prepass_writes_mask := prepass_active && !reuse_hzb_depth && !msaa &&
		post_ao_foliage_route_enabled() &&
		VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask != nil &&
		st.foliage_mask.image != {} && st.foliage_mask.view != {}
	if prepass_writes_mask {
		mask_static := VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask_static
		if mask_static == nil do mask_static = VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask
		mp, ml := vulkan_pipeline_vk(traditional_pick(
			VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask, mask_static,
		))
		if mp != {} && ml != {} {
			full_depth = VULKAN_TRADITIONAL_STATE.pipeline_depth_prepass_mask
			static_depth = mask_static
			prepass_pipeline = mp
			prepass_layout = ml
		} else {
			prepass_writes_mask = false
		}
	}
	prepass_equal := prepass_active && !msaa
	if prepass_equal && VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth != nil {
		opaque_full_raw = VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth
		opaque_static_raw = VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_static
	}

	opaque_raw := traditional_pick(opaque_full_raw, opaque_static_raw)
	opaque_pipeline, layout := vulkan_pipeline_vk(opaque_raw)
	transparent_pipeline, _ := vulkan_pipeline_vk(transparent_raw)
	if opaque_pipeline == {} || transparent_pipeline == {} || layout == {} {
		log.error("[BF_GPU/Vulkan] traditional: pipeline or layout is nil")
		return false
	}

	// Single-sided opaque pipeline: hardware backface culling; missing falls back
	// to no-cull (wireframe keeps no-cull).
	back_full_raw := VULKAN_TRADITIONAL_STATE.pipeline_opaque_cull_back
	back_static_raw := VULKAN_TRADITIONAL_STATE.pipeline_opaque_cull_back_static
	if !traditional_backface_cull_enabled() {
		back_full_raw = nil
		back_static_raw = nil
	} else if use_wireframe {
		back_full_raw = VULKAN_TRADITIONAL_STATE.pipeline_wireframe_opaque
		back_static_raw = nil
	} else if prepass_equal && VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_cull_back != nil {
		back_full_raw = VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_cull_back
		back_static_raw = VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth_cull_back_static
	}

	// Two opaque class draws are only valid with compaction class regions; sparse
	// fallback draws the whole array per call, so run once with no-cull.
	split_opaque := !BF_GPU_STATE.module.gpu.cpu_visibility && indirect_count_compaction_active(frame_ctx)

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
	// The contact-shadow flag is only valid when this frame actually marches
	// the prepass depth (skip wireframe/debug paths that disable the prepass).
	contact_shadows_active := vulkan_traditional_sun_contact_shadows_active() && prepass_active && !msaa
	if !contact_shadows_active {
		base_pc.shading_flags &= ~TR_SHADING_SUN_CONTACT_SHADOWS
	}

	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT {
		log.errorf("[BF_GPU/Vulkan] traditional: invalid frame_index %d", fid)
		return false
	}


	depth_load: vk.AttachmentLoadOp = .CLEAR
	if prepass_active && reuse_hzb_depth {
		depth_load = .LOAD
	} else if prepass_active {
		// Combined depth+stencil format needs a stencil attachment; same struct.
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
		prepass_mask_attachment: vk.RenderingAttachmentInfo
		if prepass_writes_mask {
			post_chain_transition_color(cmd_buffer, st.foliage_mask.image, st.foliage_mask.layout, .COLOR_ATTACHMENT_OPTIMAL)
			st.foliage_mask.layout = .COLOR_ATTACHMENT_OPTIMAL
			prepass_mask_attachment = vk.RenderingAttachmentInfo {
				sType       = .RENDERING_ATTACHMENT_INFO,
				imageView   = st.foliage_mask.view,
				imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
				loadOp      = .CLEAR,
				storeOp     = .STORE,
				clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0.0, 0.0, 0.0, 0.0}}},
			}
			prepass_info.colorAttachmentCount = 1
			prepass_info.pColorAttachments = &prepass_mask_attachment
		}
		vk.CmdBeginRendering(cmd_buffer, &prepass_info)
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, prepass_layout, 0, 3, fid)
		// Covers both opaque classes: no-cull depth is identical for closed meshes
		// (front faces nearer), and CPU bridge draws all commands once.
		prepass_ok := true
		if !split_opaque {
			prepass_ok = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, prepass_pipeline, prepass_layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
			)
		} else {
			prepass_ok = traditional_draw_split_opaque(
				cmd_buffer, frame_ctx, base_pc, TR_PASS_OPAQUE,
				full_depth, static_depth, full_depth, static_depth,
			)
		}
		vk.CmdEndRendering(cmd_buffer)
		if prepass_writes_mask {
			post_chain_transition_color(cmd_buffer, st.foliage_mask.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
			st.foliage_mask.layout = .SHADER_READ_ONLY_OPTIMAL
		}
		if !prepass_ok {
			log.error("[BF_GPU/Vulkan] traditional: depth prepass failed")
			return false
		}
		if prepass_writes_mask do TRADITIONAL_LEAF_MASK_FRAME = frame_ctx.frame_idx
		depth_load = .LOAD
	}

	// Screen-space sun contact shadows: the prepass depth is complete and in
	// DEPTH_STENCIL_ATTACHMENT_OPTIMAL. Sample it for the march and spatial
	// filter, then hand the depth back to the shading scope. Off by default: no
	// pass, transition or shader fetch happens when the setting is disabled.
	if contact_shadows_active {
		vulkan_traditional_transition_depth_image(
			cmd_buffer, depth_image,
			.DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		)
		if !post_chain_record_sun_contact(cmd_buffer, frame_ctx) {
			log.warn("[BF_GPU/Vulkan] traditional: sun contact-shadow pass failed; skipping")
			base_pc.shading_flags &= ~TR_SHADING_SUN_CONTACT_SHADOWS
		}
		vulkan_traditional_transition_depth_image(
			cmd_buffer, depth_image,
			.DEPTH_STENCIL_READ_ONLY_OPTIMAL, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		)
	}

	// HDR colour target: previous layout -> COLOR_ATTACHMENT_OPTIMAL.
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
	// Stencil cleared here so outline mark starts at 0 even if prepass wrote depth.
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

	// Opaque first: only pass that feeds sky's depth test. Compact list splits
	// single-sided (cull back) and double-sided (no cull); CPU bridge draws all
	// commands in one pass with the no-cull pipeline.
	if !render_probe_skip_geometry() {
		opaque_ok := true
		if !split_opaque {
			opaque_ok = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, opaque_pipeline, layout, base_pc,
				TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
			)
		} else {
			opaque_ok = traditional_draw_split_opaque(
				cmd_buffer, frame_ctx, base_pc, TR_PASS_OPAQUE,
				opaque_full_raw, opaque_static_raw, back_full_raw, back_static_raw,
			)
		}
		if !opaque_ok {
			vk.CmdEndRendering(cmd_buffer)
			log.error("[BF_GPU/Vulkan] traditional: opaque dispatch failed")
			return false
		}
	}

	// Proxies pin models to a camera-facing quad drawn with the opaque bucket so
	// sky depth-tests against it (culling skips their meshes).
	if !render_probe_skip_geometry() {
		vulkan_imposter_record(cmd_buffer, frame_ctx)
	}

	// Sky after opaque, depth-tested so covered pixels skip the environment
	// shader. Debug views clear to black instead. Rebind geometry sets afterwards
	// because sky uses its own layout.
	if !debug_view_raw_geometry() {
		post_chain_draw_sky(cmd_buffer, frame_ctx)
		// Editor ground grid after the sky so it shares scene depth and the
		// resolved HDR colour, and before transparents so glass blends over it.
		post_chain_draw_editor_grid(cmd_buffer, frame_ctx)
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

	// Solid editor overlay mesh (terrain surface) depth-tests first so grid
	// lines draw on top. When the Hi-Z prepass loaded its depth, shade it with
	// the no-depth early-test pipeline so occluded terrain skips lighting.
	terrain_mesh_record(cmd_buffer, reuse_hzb_depth && terrain_prepass_early_enabled())

	// Chunk-bounds lines draw inside HDR scope; depth test disabled so bounds
	// stay visible through geometry.
	debug_record_lines(cmd_buffer)

	// Particle billboards after transparent (alpha over glass), before debug
	// overlays. Skipped under MSAA, whose targets draw pipeline lacks.
	if !render_probe_skip_geometry() && !debug_view_raw_geometry() {
		vulkan_particles_record_draw(cmd_buffer, frame_ctx)
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
	}

	// Selection outline inside main scope so its mark pass depth-tests.
	if !render_probe_skip_geometry() && !debug_view_raw_geometry() {
		if outline := vulkan_traditional_selection_draw(); outline.valid {
			vulkan_traditional_record_outline(cmd_buffer, base_pc, outline)
		}
	}

	vk.CmdEndRendering(cmd_buffer)

	// Held until next frame's culling and AO pass.
	if msaa {
		// Resolve unfolds into single-sample targets and leaves sampled layouts.
		if !vulkan_traditional_record_msaa_resolve(cmd_buffer, hzb_prepass_ran) {
			log.error("[BF_GPU/Vulkan] traditional: MSAA resolve failed")
			return false
		}
	}

	if !msaa {
		vulkan_traditional_transition_depth(cmd_buffer, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
		post_chain_transition_color(cmd_buffer, st.hdr.image, st.hdr.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.hdr.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	// Runs after HDR scope so scene and accumulation target never share a render pass.
	when ODIN_DEBUG {
		if debug_overdraw_active() {
			depth_aware := prepass_equal &&
				VULKAN_TRADITIONAL_STATE.pipeline_opaque_no_depth != nil &&
				VULKAN_TRADITIONAL_STATE.pipeline_overdraw_opaque_nocull != nil &&
				VULKAN_TRADITIONAL_STATE.pipeline_overdraw_opaque_cull != nil &&
				VULKAN_TRADITIONAL_STATE.pipeline_overdraw_transparent != nil &&
				VULKAN_TRADITIONAL_STATE.depth_image_view != {}
			terrain_prepared_depth := reuse_hzb_depth && terrain_prepass_early_enabled()
			vulkan_traditional_record_overdraw(
				cmd_buffer, frame_ctx, base_pc, depth_aware, terrain_prepared_depth,
			)
		}
	}

	_ = image_index
	return true
}

// Binds one pipeline and issues the draw set for a pass: fragment shader
// discards geometry not matching `pass_id`; `material_class` selects the
// matching region of the compacted command list.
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
	vulkan_cmd_bind_graphics(cmd_buffer, pipeline)

	pc := base_pc
	pc.material_render_type = pass_id

	if BF_GPU_STATE.module.gpu.cpu_visibility {
		commands := BF_GPU_STATE.module.gpu.indirect_commands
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

// Re-records geometry into the additive debug target. With the Hi-Z prepass
// depth available, the replay matches the real shading passes: opaque uses the
// prepass EQUAL test and its cull mode, transparent tests against opaque depth,
// and terrain tests against the prepared heightfield depth. Without that depth
// the raw fragment-count replay remains as a fallback.
@(private)
vulkan_traditional_record_overdraw :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	base_pc: PC_Traditional_Meshlet_Pass,
	depth_aware: bool,
	terrain_prepared_depth: bool,
) {
	when ODIN_DEBUG {
		st := &VULKAN_TRADITIONAL_STATE
		target := BF_GPU_STATE.vulkan.post_chain.overdraw
		if st.pipeline_overdraw == nil || target.image == {} do return

		raw_pipeline, raw_layout := vulkan_pipeline_vk(st.pipeline_overdraw)
		if raw_pipeline == {} || raw_layout == {} do return

		use_depth := depth_aware &&
			indirect_count_compaction_active(frame_ctx) &&
			st.pipeline_overdraw_opaque_nocull != nil &&
			st.pipeline_overdraw_opaque_cull != nil &&
			st.pipeline_overdraw_transparent != nil &&
			st.depth_image_view != {}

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
		depth_attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = st.depth_image_view,
			imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			loadOp      = .LOAD,
			storeOp     = .NONE,
		}
		rendering_info := vk.RenderingInfo {
			sType                = .RENDERING_INFO,
			renderArea           = vk.Rect2D{offset = {0, 0}, extent = target.extent},
			layerCount           = 1,
			colorAttachmentCount = 1,
			pColorAttachments    = &attachment,
		}
		if use_depth {
			rendering_info.pDepthAttachment   = &depth_attachment
			rendering_info.pStencilAttachment = &depth_attachment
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

		fid := int(BF_GPU_STATE.vulkan.frame_index)
		pc := base_pc
		pc.debug_view = 0
		if use_depth {
			entries := [?]struct {
				class: u32,
				back:  bool,
			}{
				{COMPACT_CLASS_OPAQUE_BACK, true},
				{COMPACT_CLASS_OPAQUE_NONE, false},
				{COMPACT_CLASS_OPAQUE_BACK_SKINNED, true},
				{COMPACT_CLASS_OPAQUE_NONE_SKINNED, false},
			}
			cull_back := traditional_backface_cull_enabled() &&
				st.pipeline_opaque_no_depth_cull_back != nil
			for e in entries {
				if !traditional_compact_class_has_rows(e.class) do continue
				raw := st.pipeline_overdraw_opaque_nocull
				if e.back && cull_back do raw = st.pipeline_overdraw_opaque_cull
				pipeline, layout := vulkan_pipeline_vk(raw)
				if pipeline == {} || layout == {} do continue
				if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
					vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
				}
				_ = vulkan_traditional_draw_pass(
					cmd_buffer, frame_ctx, pipeline, layout, pc, TR_PASS_OPAQUE, e.class,
				)
			}
			tp, tl := vulkan_pipeline_vk(st.pipeline_overdraw_transparent)
			if tp != {} && tl != {} {
				if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
					vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, tl, 0, 3, fid)
				}
				if TR_TRANSPARENT_VALID {
					vulkan_traditional_draw_transparent(cmd_buffer, tp, tl, pc)
				} else {
					_ = vulkan_traditional_draw_pass(
						cmd_buffer, frame_ctx, tp, tl, pc,
						TR_PASS_TRANSPARENT, COMPACT_CLASS_TRANSPARENT,
					)
				}
			}
			if terrain_prepared_depth {
				terrain_overdraw_record(cmd_buffer, true)
			}
		} else {
			if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
				vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, raw_layout, 0, 3, fid)
			}
			_ = vulkan_traditional_draw_pass(
				cmd_buffer, frame_ctx, raw_pipeline, raw_layout, pc, 0, TR_DRAW_CLASS_ALL,
			)
			// Terrain is not in map draw pass; replay to include heightfield.
			terrain_overdraw_record(cmd_buffer, false)
		}

		vk.CmdEndRendering(cmd_buffer)

		// Terrain without prepared depth shades through its writing pipeline, so
		// replay it raw in a second color-only scope after the depth-tested passes.
		if use_depth && !terrain_prepared_depth {
			load_attachment := attachment
			load_attachment.loadOp = .LOAD
			load_info := vk.RenderingInfo {
				sType                = .RENDERING_INFO,
				renderArea           = vk.Rect2D{offset = {0, 0}, extent = target.extent},
				layerCount           = 1,
				colorAttachmentCount = 1,
				pColorAttachments    = &load_attachment,
			}
			vk.CmdBeginRendering(cmd_buffer, &load_info)
			vk.CmdSetViewport(cmd_buffer, 0, 1, &viewport)
			vk.CmdSetScissor(cmd_buffer, 0, 1, &scissor)
			if ib := traditional_index_buffer(); ib != {} {
				vk.CmdBindIndexBuffer(cmd_buffer, ib, 0, .UINT32)
			}
			terrain_overdraw_record(cmd_buffer, false)
			vk.CmdEndRendering(cmd_buffer)
		}

		post_chain_transition_color(cmd_buffer, target.image, target.layout, .SHADER_READ_ONLY_OPTIMAL)
		target.layout = .SHADER_READ_ONLY_OPTIMAL
	}
}

// Collects transparent instances and sorts back-to-front by distance from eye
// to nearest world AABB point: enclosing shells (glass) are closer than their
// contents (interiors), so drawing farther boxes first gives the right blend
// order. Runs in upload stage; asset pools are loader-owned, so record uses the
// snapshot. False when no camera (caller falls back to indirect transparent).
vulkan_traditional_prepare_transparent :: proc() -> bool {
	gpu := &BF_GPU_STATE.module.gpu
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

		// Resolve material like Traditional.vert: materialLookup[material_offset +
		// meshIndex]; every model here is single-mesh.
		lookup_index := int(component.material_offset)
		if lookup_index >= len(gpu.material_lookup.data) do continue
		material_dense := gpu.material_lookup.data[lookup_index]
		if int(material_dense) >= len(gpu.materials.data) do continue
		if gpu.materials.data[material_dense].packed_flags & MATERIAL_FLAG_TRANSPARENT == 0 do continue

		alloc_index := int(component.model_index) - 1
		if alloc_index >= len(gpu.model_allocations.data) do continue
		// Proxy-mode models draw through the proxy pass.
		if slot < len(gpu.transforms.data) &&
		   instance_proxy_mode(gpu, u32(component.model_index), gpu.model_allocations.data[alloc_index], gpu.transforms.data[slot].transform) != 0 {
			continue
		}
		mesh_alloc_index := int(gpu.model_allocations.data[alloc_index].mesh_alloc_offset)
		if mesh_alloc_index >= len(gpu.mesh_allocations.data) do continue
		mesh_alloc := gpu.mesh_allocations.data[mesh_alloc_index]
		// Draw-descriptor and indirect-command pools are separate arrays with the
		// same append order; shader reads descriptor via pc.baseDescriptorOffset,
		// index range comes from the indirect command.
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

		// Squared distance to nearest point of instance world AABB.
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
			// Back-to-front: farther first; entities break ties deterministically.
			if a.sort_key != b.sort_key do return a.sort_key > b.sort_key
			return a.entity < b.entity
		})
	}
	return true
}

// Emits sorted per-instance transparent draws; each names its own entity via
// push constants, independent of culled instance ranges.
@(private)
vulkan_traditional_draw_transparent :: proc(
	cmd_buffer: vk.CommandBuffer,
	pipeline: vk.Pipeline,
	layout: vk.PipelineLayout,
	base_pc: PC_Traditional_Meshlet_Pass,
) {
	if TR_TRANSPARENT_COUNT == 0 do return
	vulkan_cmd_bind_graphics(cmd_buffer, pipeline)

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


TR_Outline_Mesh :: struct {
	entity:        u32,
	descriptor:    u32,
	index_count:   u32,
	first_index:   u32,
	vertex_offset: i32,
}

// Bounds meshes marked across the selected object's subtree.
TR_OUTLINE_MAX_MESHES :: 64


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

// Resolves every mesh of every selected entity using each mesh's LOD0
// direct-draw params; records owning entity for per-mesh world transform.
@(private)
vulkan_traditional_selection_draw :: proc() -> (out: TR_Outline_Draw) {
	state := &VULKAN_TRADITIONAL_STATE
	if state.selection_outline_count == 0 do return
	gpu := &BF_GPU_STATE.module.gpu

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
			// Only meshes the traditional pass submits have a usable range/descriptor.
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

// Draws inside main scope so mark depth-tests: expanded silhouettes -> stencil=1,
// normal silhouettes -> 0 leaving a ring, fullscreen triangle paints ring.
// Two phases so one mesh's expansion cannot paint inside another. Stencil is
// cleared at main scope start, so no transition needed here.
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

	fid := int(BF_GPU_STATE.vulkan.frame_index)
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, mark_layout, 0, 3, fid)
	vulkan_cmd_bind_graphics(cmd_buffer, mark)

	// Masks are dynamic; unset is zero, and zero compare mask makes EQUAL match all.
	vk.CmdSetStencilCompareMask(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 0xFF)
	vk.CmdSetStencilWriteMask(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 0xFF)

	// Expanded silhouette -> stencil=1, each mesh with its own entity transform.
	vk.CmdSetStencilReference(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 1)
	pc.render_mode = TR_MODE_OUTLINE
	for mesh_i in 0 ..< draw.count {
		mesh := draw.meshes[mesh_i]
		pc.override_entity        = mesh.entity
		pc.base_descriptor_offset = mesh.descriptor
		traditional_push_pc(cmd_buffer, mark_layout, &pc)
		vk.CmdDrawIndexed(cmd_buffer, mesh.index_count, 1, mesh.first_index, mesh.vertex_offset, 0)
	}

	// Normal silhouettes -> 0, leaving only the expanded ring.
	vk.CmdSetStencilReference(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 0)
	pc.render_mode = TR_MODE_DIRECT
	for mesh_i in 0 ..< draw.count {
		mesh := draw.meshes[mesh_i]
		pc.override_entity        = mesh.entity
		pc.base_descriptor_offset = mesh.descriptor
		traditional_push_pc(cmd_buffer, mark_layout, &pc)
		vk.CmdDrawIndexed(cmd_buffer, mesh.index_count, 1, mesh.first_index, mesh.vertex_offset, 0)
	}

	// Paint ring (no depth test: ring is visible or wasn't marked).
	vulkan_cmd_bind_graphics(cmd_buffer, composite)
	vk.CmdSetStencilReference(cmd_buffer, vk.StencilFaceFlags_FRONT_AND_BACK, 1)
	vk.CmdDraw(cmd_buffer, 3, 1, 0, 0)
}

// Synchronization2 barrier on the depth+stencil attachment for scope entry/exit.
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

// Depth-barrier helper for any depth-stencil image.
@(private)
vulkan_traditional_transition_depth_image :: proc(
	cmd_buffer: vk.CommandBuffer,
	image: vk.Image,
	old_layout, new_layout: vk.ImageLayout,
) {
	if image == {} do return

	// Depth writes happen in BOTH early and late fragment-test stages; naming only
	// LATE_FRAGMENT_TESTS triggers a WRITE_AFTER_WRITE hazard against loadOp=CLEAR.
	src_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	src_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}
	dst_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	dst_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}

	if old_layout == .UNDEFINED {
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	} else if old_layout == .DEPTH_STENCIL_READ_ONLY_OPTIMAL {
		// Depth last sampled by Hi-Z linearize; wait for reads before reuse (WAR).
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