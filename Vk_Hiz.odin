// BF_GPU/Vk_Hiz.odin
//
// Hierarchical-Z depth pyramid for GPU occlusion culling.
//
// The pyramid is an RGBA32F mip chain over the main camera's view:
//   channel 0 = max linear-normalized depth per tile   (occlusion test)
//   channel 1 = min linear-normalized depth per tile   (populated, unused)
//
// Rebuilt at the END of a frame from the depth attachment the traditional pass
// just wrote, so the NEXT frame's culling samples the completed pyramid (no
// depth prepass). A moving camera can conservatively miss a newly exposed
// object for one frame, which is the accepted trade for not re-rendering.
//
// The image stays in VK_IMAGE_LAYOUT_GENERAL for its whole life: imageStore in
// the compute shaders and sampler reads by the culling shaders share the layout,
// so only memory barriers are needed between levels. It is cleared to (1,1,0,0)
// on creation ("everything at the far plane") so frame 1 is occlusion-free.

package BF_GPU

import "core:log"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"
import mth "../../Core/BF_Math"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Shader paths, resolved through the BF_GPU shader root ("Passes/...").
HIZ_SHADER_LINEARIZE  :: "Passes/Hiz/HizLinearizeDepth.comp"
HIZ_SHADER_DOWNSAMPLE :: "Passes/Hiz/HizDownSample.comp"

// HIZ_WORKGROUP_SIZE matches `local_size_x/y = 16` in both shaders.
HIZ_WORKGROUP_SIZE :: u32(16)

// HIZ_MAX_MIP_COUNT matches the backend's image mip-count ceiling.
HIZ_MAX_MIP_COUNT :: u32(16)

// Vulkan_Hiz_Slot is one physical depth pyramid. There is one per frame slot so
// the culling submission of frame N can sample the pyramid frame N-2 built (same
// slot) while frame N-1 uses the other one. Hi-Z is therefore two frames old at
// cull time, which is the price of running culling off the graphics queue; the
// camera-cut check compares against the snapshot stored in the same slot.
Vulkan_Hiz_Slot :: struct {
	image:      vk.Image,
	allocation: vma.Allocation,
	handle:     Gpu_Image_Handle,

	// sampled_view spans every mip and is what the culling shaders sample.
	// mip_views[m] is a single-mip view used as both the downsample input for
	// mip m and the storage target for mip m (a view carries no usage flags).
	sampled_view: vk.ImageView,
	mip_views:    []vk.ImageView,

	lin_set:   vk.DescriptorSet,
	down_sets: []vk.DescriptorSet,

	// Descriptor-buffer backend: byte offset of this slot's linearize and
	// downsample sets inside the auxiliary descriptor buffer. Zeroed in the
	// descriptor-set backend.
	lin_offset:  vk.DeviceSize,
	down_offsets: []vk.DeviceSize,

	// Viewpoint the pyramid was built from.
	camera_snapshot_valid: bool,
	camera_view:           mth.Mat4,
	camera_proj:           mth.Mat4,
	camera_eye:            mth.Vec4,
}

Vulkan_Hiz_State :: struct {
	initialized: bool,

	slots: [MAX_FRAMES_IN_FLIGHT]Vulkan_Hiz_Slot,
	sampler: vk.Sampler,

	extent:    Image_Extent_2D,
	mip_count: u32,

	lin_pipeline:  rawptr,
	lin_shader:    rawptr,
	down_pipeline: rawptr,
	down_shader:   rawptr,

	lin_set_layout:  vk.DescriptorSetLayout,
	down_set_layout: vk.DescriptorSetLayout,
	pool:            vk.DescriptorPool,

	command_pool: vk.CommandPool,

	camera_cut_count:      u64,
	last_camera_cut:       bool,

	// True once the CullingBounds freeze transition has copied the current
	// camera's pyramid into every frame slot. Frozen frames then leave the
	// pyramids alone so culling keeps using the pinned occlusion result.
	frozen_ready: bool,
}

@(private)
VULKAN_HIZ_STATE: Vulkan_Hiz_State

// vulkan_hiz_slot returns the pyramid belonging to the frame slot being
// recorded. Culling samples it; the end-of-frame rebuild writes it.
@(private)
vulkan_hiz_slot :: proc() -> ^Vulkan_Hiz_Slot {
	return &VULKAN_HIZ_STATE.slots[int(VULKAN_STATE.frame_index) % MAX_FRAMES_IN_FLIGHT]
}

// vulkan_hiz_slot_at is the bounds-checked accessor used by callers that carry
// their own slot index (post-chain descriptor sets, pass declarations).
vulkan_hiz_slot_at :: proc(slot: int) -> ^Vulkan_Hiz_Slot {
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return nil
	return &VULKAN_HIZ_STATE.slots[slot]
}

// vulkan_hiz_active_image is the pyramid image the current frame's Hi-Z pass
// rebuilds. Used by the pass declaration.
vulkan_hiz_active_image :: proc() -> vk.Image {
	slot := vulkan_hiz_slot()
	return slot != nil ? slot.image : vk.Image{}
}

// vulkan_hiz_active_sampled_view is the all-mip view of the current frame's
// pyramid.
vulkan_hiz_active_sampled_view :: proc() -> vk.ImageView {
	slot := vulkan_hiz_slot()
	return slot != nil ? slot.sampled_view : vk.ImageView{}
}

// vulkan_hiz_frozen_build_pending reports the frame that builds the pinned
// CullingBounds pyramid into every slot. Used by the pass declaration so every
// written pyramid is declared.
vulkan_hiz_frozen_build_pending :: proc() -> bool {
	state := &VULKAN_HIZ_STATE
	if !state.initialized do return false
	return renderer_get_culling_debug_frozen() && !state.frozen_ready
}

	vulkan_hiz_initialized :: proc() -> bool {
	return VULKAN_HIZ_STATE.initialized
}

// vulkan_hiz_init builds the pyramid, its sampler/descriptors and the two
// compute pipelines, then binds the pyramid into every frame-in-flight's
// per-pass descriptor set. Must run after vulkan_traditional_init (it needs the
// depth attachment) and after vulkan_descriptor_init.
vulkan_hiz_init :: proc() -> bool {
	state := &VULKAN_HIZ_STATE
	if state.initialized do return true
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] hiz_init before device creation")
		return false
	}
	if VULKAN_TRADITIONAL_STATE.depth_image == {} ||
	   VULKAN_TRADITIONAL_STATE.depth_image_view == {} {
		log.error("[BF_GPU/Vulkan] hiz_init before the depth attachment exists")
		return false
	}
	// The pyramid mirrors the depth attachment, which is built at the internal
	// render extent (swapchain extent x render_scale).
	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 {
		log.error("[BF_GPU/Vulkan] hiz_init at zero render extent")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] hiz_init before descriptor model init")
		return false
	}

	if !vulkan_hiz_create_set_layouts() {
		vulkan_hiz_shutdown()
		return false
	}
	if !vulkan_hiz_create_pipelines() {
		vulkan_hiz_shutdown()
		return false
	}
	if !vulkan_hiz_create_resources() {
		vulkan_hiz_shutdown()
		return false
	}

	state.initialized = true
	log.infof(
		"[BF_GPU/Vulkan] Hi-Z pyramid ready (%dx%d, %d mips)",
		state.extent.width,
		state.extent.height,
		state.mip_count,
	)
	return true
}

vulkan_hiz_shutdown :: proc() {
	state := &VULKAN_HIZ_STATE
	if VULKAN_STATE.device == nil {
		state^ = {}
		return
	}

	vulkan_hiz_destroy_resources()

	for p in ([]rawptr{state.lin_pipeline, state.down_pipeline}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{state.lin_shader, state.down_shader}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
	if state.lin_set_layout != {} {
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, state.lin_set_layout, nil)
	}
	if state.down_set_layout != {} {
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, state.down_set_layout, nil)
	}

	state^ = {}
}

// Camera-cut invalidation: the pyramid is rebuilt at the end of each frame from
// that frame's depth, and each frame slot owns one pyramid, so culling samples a
// pyramid MAX_FRAMES_IN_FLIGHT frames old. Between a cut (teleport / large turn)
// and the first rebuild from the new viewpoint the stored depth is not a sound
// occluder, so the host disables the occlusion flags until the slot's pyramid
// has been rebuilt. The cleared pyramid already means "no occlusion" on the
// first frames and after a resize.

vulkan_hiz_camera_cut_count :: proc() -> u64 {
	return VULKAN_HIZ_STATE.camera_cut_count
}

// vulkan_hiz_mip_count reports the number of pyramid levels the culling
// shaders can sample (0 while the pyramid is unavailable).
vulkan_hiz_mip_count :: proc() -> u32 {
	if !VULKAN_HIZ_STATE.initialized do return 0
	return VULKAN_HIZ_STATE.mip_count
}

vulkan_hiz_last_camera_cut :: proc() -> bool {
	return VULKAN_HIZ_STATE.last_camera_cut
}

// vulkan_hiz_camera_matches reports whether the pyramid the current frame slot
// samples is a usable occluder for `camera`. It compares against the viewpoint
// stored in the same slot, which is the one that produced that pyramid. No
// snapshot / an uninitialised pyramid is treated as valid because the pyramid is
// cleared to far depth.
//
// This is the coarse wheel-frame "camera cut" test: a teleport or a large turn
// that makes the stored depth unsound for the whole geometry pass. It is
// deliberately loose (far * 0.1, ~60 deg) so normal motion does not thrash the
// occlusion flags off every frame.
vulkan_hiz_camera_matches :: proc(camera: ^Gpu_Camera) -> bool {
	return vulkan_hiz_camera_matches_with(camera, 0.1, 0.5)
}

// vulkan_hiz_camera_matches_temporal is the tight match for reusing a previous
// frame's pyramid in the depth-prepass temporal overlap cull. That cull performs
// a conservative occlude test against an N-1 pyramid, so a viewpoint that has
// moved even slightly relative to the stored depth can reject newly disoccluded
// geometry (one-frame pop-in). The tolerance here is deliberately small
// (far * 0.02, ~11 deg) so the temporal cull only engages while the viewpoint is
// effectively unchanged.
vulkan_hiz_camera_matches_temporal :: proc(camera: ^Gpu_Camera) -> bool {
	return vulkan_hiz_camera_matches_with(camera, 0.02, 0.98)
}

@(private)
vulkan_hiz_camera_matches_with :: proc(camera: ^Gpu_Camera, pos_frac, min_dot: f32) -> bool {
	state := &VULKAN_HIZ_STATE
	if !state.initialized do return true
	slot := vulkan_hiz_slot()
	if slot == nil || !slot.camera_snapshot_valid do return true
	if camera == nil do return true

	// Projection change (resize / FOV edit): the projected UVs no longer
	// correspond to the stored depth. The Vulkan matrix is the one the shaders
	// and HIZ projection use; its sign flip does not affect the change test.
	if abs(camera.proj_vulkan[0] - slot.camera_proj[0]) > 1e-3 ||
	   abs(camera.proj_vulkan[5] - slot.camera_proj[5]) > 1e-3 {
		return false
	}

	// Translation jump. The threshold is relative to the far plane so the
	// check scales with the scene.
	far := max(camera.params[1], 1.0)
	dx := camera.eye[0] - slot.camera_eye[0]
	dy := camera.eye[1] - slot.camera_eye[1]
	dz := camera.eye[2] - slot.camera_eye[2]
	if dx*dx + dy*dy + dz*dz > (far*pos_frac)*(far*pos_frac) {
		return false
	}

	// Orientation jump: the third view column is the camera's world +Z
	// (backward), so the forward axes are its negation.
	fwd_old := mth.Vec3{-slot.camera_view[8], -slot.camera_view[9], -slot.camera_view[10]}
	fwd_new := mth.Vec3{-camera.view[8], -camera.view[9], -camera.view[10]}
	old_len := fwd_old[0]*fwd_old[0] + fwd_old[1]*fwd_old[1] + fwd_old[2]*fwd_old[2]
	new_len := fwd_new[0]*fwd_new[0] + fwd_new[1]*fwd_new[1] + fwd_new[2]*fwd_new[2]
	if old_len > 1e-8 && new_len > 1e-8 {
		dot := fwd_old[0]*fwd_new[0] + fwd_old[1]*fwd_new[1] + fwd_old[2]*fwd_new[2]
		if dot / math.sqrt(old_len*new_len) < min_dot {
			return false
		}
	}

	return true
}

// vulkan_hiz_snapshot_camera records the viewpoint the current slot's next
// pyramid build will be derived from. Call once per frame with the main camera,
// after vulkan_hiz_camera_matches.
vulkan_hiz_snapshot_camera :: proc(camera: ^Gpu_Camera) {
	state := &VULKAN_HIZ_STATE
	if !state.initialized || camera == nil do return
	slot := vulkan_hiz_slot()
	if slot == nil do return
	slot.camera_view = camera.view
	slot.camera_proj = camera.proj_vulkan
	slot.camera_eye = camera.eye
	slot.camera_snapshot_valid = true
}

// vulkan_hiz_invalidate_camera drops every slot's camera snapshot without
// counting a cut. Used when occlusion is disabled so a later re-enable starts
// from the cleared pyramids instead of a stale viewpoint.
vulkan_hiz_invalidate_camera :: proc() {
	for &slot in VULKAN_HIZ_STATE.slots {
		slot.camera_snapshot_valid = false
	}
	VULKAN_HIZ_STATE.last_camera_cut = false
}

// vulkan_hiz_note_camera_cut increments the cut telemetry when the caller
// disables occlusion for this frame.
vulkan_hiz_note_camera_cut :: proc() {
	state := &VULKAN_HIZ_STATE
	state.last_camera_cut = true
	state.camera_cut_count += 1
}

// vulkan_hiz_clear_camera_cut_flag resets the one-frame telemetry flag.
vulkan_hiz_clear_camera_cut_flag :: proc() {
	VULKAN_HIZ_STATE.last_camera_cut = false
}

// vulkan_hiz_recreate is the swapchain-recreation hook. The pyramid is
// extent-sized, so this tears it down and rebuilds it; the pipelines and set
// layouts survive because they do not reference images.
vulkan_hiz_recreate :: proc() {
	state := &VULKAN_HIZ_STATE
	if !state.initialized do return

	// The rebuilt pyramids are cleared to far depth, so the new projection is
	// valid immediately; drop the old snapshots instead of reporting a cut.
	for &slot in state.slots {
		slot.camera_snapshot_valid = false
	}
	state.last_camera_cut = false

	vulkan_hiz_destroy_resources()
	if !vulkan_hiz_create_resources() {
		log.error("[BF_GPU/Vulkan] hiz: failed to recreate the depth pyramid")
		vulkan_hiz_destroy_resources()
		state.initialized = false
		return
	}
	log.infof(
		"[BF_GPU/Vulkan] Hi-Z pyramid recreated (%dx%d, %d mips)",
		state.extent.width,
		state.extent.height,
		state.mip_count,
	)
}

// Descriptor layouts + pipelines.

@(private)
vulkan_hiz_set_layout_flags :: proc() -> vk.DescriptorSetLayoutCreateFlags {
	if vulkan_descriptor_backend() == .Buffer {
		return {.DESCRIPTOR_BUFFER_EXT}
	}
	return {}
}

// vulkan_hiz_pipeline_set_layouts returns the three-element set layout list for
// a Hi-Z pipeline. The shaders only declare set 2; in descriptor-buffer mode
// every set entry must be a descriptor-buffer layout (VUID 08008), so the Hi-Z
// layout is repeated for the unused sets 0 and 1.
@(private)
vulkan_hiz_pipeline_set_layouts :: proc(
	hiz_layout: vk.DescriptorSetLayout,
) -> [3]vk.DescriptorSetLayout {
	if vulkan_descriptor_backend() == .Buffer {
		return {hiz_layout, hiz_layout, hiz_layout}
	}
	base := vulkan_descriptor_pipeline_layouts()
	return {base[0], base[1], hiz_layout}
}

@(private)
vulkan_hiz_create_layout :: proc(
	bindings: []vk.DescriptorSetLayoutBinding,
	out: ^vk.DescriptorSetLayout,
) -> bool {
	info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		flags        = vulkan_hiz_set_layout_flags(),
		bindingCount = u32(len(bindings)),
		pBindings    = &bindings[0],
	}
	return vk.CreateDescriptorSetLayout(VULKAN_STATE.device, &info, nil, out) == .SUCCESS
}

@(private)
vulkan_hiz_create_set_layouts :: proc() -> bool {
	state := &VULKAN_HIZ_STATE

	lin_bindings := [3]vk.DescriptorSetLayoutBinding {
		{binding = 0, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 1, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 2, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
	}
	if !vulkan_hiz_create_layout(lin_bindings[:], &state.lin_set_layout) {
		log.error("[BF_GPU/Vulkan] hiz: linearize set layout creation failed")
		return false
	}

	down_bindings := [2]vk.DescriptorSetLayoutBinding {
		{binding = 0, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 1, descriptorType = .STORAGE_IMAGE,          descriptorCount = 1, stageFlags = {.COMPUTE}},
	}
	if !vulkan_hiz_create_layout(down_bindings[:], &state.down_set_layout) {
		log.error("[BF_GPU/Vulkan] hiz: downsample set layout creation failed")
		return false
	}

	return true
}

@(private)
vulkan_hiz_build_pipeline :: proc(
	name: string,
	set_layout: vk.DescriptorSetLayout,
	push_size: u32,
	out_pipeline: ^rawptr,
	out_shader: ^rawptr,
) -> bool {
	cpath := strings.clone_to_cstring(name, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(cpath, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] hiz: failed to compile %s", name)
		return false
	}
	layouts := vulkan_hiz_pipeline_set_layouts(set_layout)
	desc := Compute_Pipeline_Description {
		name                   = name,
		compute_shader         = shader,
		push_constant_size     = push_size,
		descriptor_set_layouts = layouts[:],
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.errorf("[BF_GPU/Vulkan] hiz: failed to build %s", name)
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}
	out_pipeline^ = pipeline
	out_shader^ = shader
	return true
}

@(private)
vulkan_hiz_create_pipelines :: proc() -> bool {
	state := &VULKAN_HIZ_STATE
	if !vulkan_hiz_build_pipeline(HIZ_SHADER_LINEARIZE, state.lin_set_layout, u32(size_of(PC_Hiz_Linearize_Depth)), &state.lin_pipeline, &state.lin_shader) {
		return false
	}
	return vulkan_hiz_build_pipeline(HIZ_SHADER_DOWNSAMPLE, state.down_set_layout, u32(size_of(PC_Hiz_Down_Sample)), &state.down_pipeline, &state.down_shader)
}

// Resources.

// vulkan_hiz_mip_extent returns the extent of mip `mip`, clamped to 1.
@(private)
vulkan_hiz_mip_extent :: proc(extent: Image_Extent_2D, mip: u32) -> Image_Extent_2D {
	return Image_Extent_2D {
		width  = max(extent.width >> mip, 1),
		height = max(extent.height >> mip, 1),
	}
}

// vulkan_hiz_create_resources builds one pyramid per frame slot plus the
// shared per-mip views, the clamp/nearest sampler and the descriptor pool +
// sets, clears every pyramid to "no occlusion" and binds slot N's pyramid into
// slot N's per-pass descriptor set.
@(private)
vulkan_hiz_create_resources :: proc() -> bool {
	state := &VULKAN_HIZ_STATE
	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 do return false

	state.extent = Image_Extent_2D{width = extent.width, height = extent.height}
	mip_count := vulkan_derive_mip_count(extent.width, extent.height)
	state.mip_count = min(mip_count, HIZ_MAX_MIP_COUNT)
	// BF_GPU_HIZ_MIPS caps the pyramid depth for A/B tuning. A shallower
	// pyramid rejects less but costs fewer downsample dispatches; the
	// camera-cut and reject counters show which side dominates.
	if v, ok := os.lookup_env_alloc("BF_GPU_HIZ_MIPS", context.temp_allocator); ok {
		if n, parsed := strconv.parse_int(v); parsed && n > 0 {
			state.mip_count = min(state.mip_count, u32(n))
		}
	}

	for &slot, i in state.slots {
		if !vulkan_hiz_create_slot_resources(&slot, i) do return false
	}

	// Min/max pyramid: nearest filtering (linear would UNDER-estimate the
	// stored maximum and cull visible geometry). max_lod must cover every
	// level, otherwise textureLod clamps the culling reads to mip 0.
	sampler_desc := Sampler_Description {
		min_filter     = .Nearest,
		mag_filter     = .Nearest,
		mipmap_mode    = .Nearest,
		address_u      = .Clamp_To_Edge,
		address_v      = .Clamp_To_Edge,
		address_w      = .Clamp_To_Edge,
		max_anisotropy = 1.0,
		min_lod        = 0.0,
		max_lod        = f32(state.mip_count),
	}
	sampler, sampler_ok := vulkan_create_sampler(sampler_desc)
	if !sampler_ok || sampler == {} {
		log.error("[BF_GPU/Vulkan] hiz: sampler creation failed")
		return false
	}
	state.sampler = sampler

	if !vulkan_hiz_create_descriptor_sets() {
		return false
	}
	if !vulkan_hiz_clear_pyramid() {
		log.warn("[BF_GPU/Vulkan] hiz: pyramid clear failed; occlusion may start from garbage depth")
	}

	// Replace the culling placeholder in every frame's per-pass set with that
	// slot's own pyramid. The mapping is static, so it never needs updating.
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		view := state.slots[i].sampled_view
		if view == {} do continue
		vulkan_descriptor_update_per_pass_depth_pyramid(
			i,
			view,
			.GENERAL,
			state.sampler,
		)
	}

	return true
}

// vulkan_hiz_create_slot_resources builds one pyramid image + its views.
@(private)
vulkan_hiz_create_slot_resources :: proc(slot: ^Vulkan_Hiz_Slot, index: int) -> bool {
	state := &VULKAN_HIZ_STATE

	desc := image_description_default(
		.R32G32B32A32_Sfloat,
		state.extent,
		{.Sampled, .Storage, .Transfer_Dst},
	)
	desc.mip_count = state.mip_count
	slot.handle = vulkan_backend_create_image(desc)
	if slot.handle == GPU_IMAGE_INVALID {
		log.errorf("[BF_GPU/Vulkan] hiz: pyramid %d image creation failed", index)
		return false
	}
	entry, found := VULKAN_IMAGE_MAP[slot.handle]
	if !found || entry == nil {
		log.errorf("[BF_GPU/Vulkan] hiz: pyramid %d image not registered", index)
		return false
	}
	slot.image = entry.image
	slot.allocation = entry.allocation

	// All-mip view the culling chain samples.
	sampled_desc := image_view_description_default(
		slot.handle,
		.View_2D,
		.R32G32B32A32_Sfloat,
	)
	sampled_desc.mip_count = state.mip_count
	view, view_ok := vulkan_create_image_view_for_image(entry, sampled_desc)
	if !view_ok || view == {} {
		log.errorf("[BF_GPU/Vulkan] hiz: pyramid %d sampled view creation failed", index)
		return false
	}
	slot.sampled_view = view

	// One single-mip view per level: downsample input and storage target.
	slot.mip_views = make([]vk.ImageView, int(state.mip_count))
	for m in 0 ..< state.mip_count {
		mip_desc := image_view_description_default(
			slot.handle,
			.View_2D,
			.R32G32B32A32_Sfloat,
		)
		mip_desc.base_mip = m
		mip_desc.mip_count = 1
		mip_view, ok := vulkan_create_image_view_for_image(entry, mip_desc)
		if !ok || mip_view == {} {
			log.errorf("[BF_GPU/Vulkan] hiz: pyramid %d mip %d view creation failed", index, m)
			return false
		}
		slot.mip_views[m] = mip_view
	}

	return true
}

@(private)
vulkan_hiz_destroy_resources :: proc() {
	state := &VULKAN_HIZ_STATE
	if VULKAN_STATE.device == nil do return

	if state.pool != {} {
		vk.DestroyDescriptorPool(VULKAN_STATE.device, state.pool, nil)
		state.pool = {}
	}

	for &slot in state.slots {
		slot.lin_set = {}
		delete(slot.down_sets)
		slot.down_sets = nil
		delete(slot.down_offsets)
		slot.down_offsets = nil
		slot.lin_offset = 0
		for view in slot.mip_views {
			if view != {} {
				vk.DestroyImageView(VULKAN_STATE.device, view, nil)
			}
		}
		delete(slot.mip_views)
		slot.mip_views = nil
		if slot.sampled_view != {} {
			vk.DestroyImageView(VULKAN_STATE.device, slot.sampled_view, nil)
			slot.sampled_view = {}
		}
		if slot.handle != Gpu_Image_Handle(0) {
			vulkan_backend_destroy_image(slot.handle)
			slot.handle = Gpu_Image_Handle(0)
		}
		slot.image = {}
		slot.allocation = nil
		slot.camera_snapshot_valid = false
	}

	if state.sampler != {} {
		vk.DestroySampler(VULKAN_STATE.device, state.sampler, nil)
		state.sampler = {}
	}
	vulkan_descriptor_buffer_release_hiz()
	state.extent = {}
	state.mip_count = 0
	state.frozen_ready = false

	if state.command_pool != {} {
		vk.DestroyCommandPool(VULKAN_STATE.device, state.command_pool, nil)
		state.command_pool = {}
	}
}

@(private)
vulkan_hiz_create_descriptor_sets :: proc() -> bool {
	state := &VULKAN_HIZ_STATE

	if vulkan_descriptor_backend() == .Buffer {
		return vulkan_hiz_create_descriptor_sets_buffer()
	}

	slots := u32(MAX_FRAMES_IN_FLIGHT)
	sizes := [2]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = (state.mip_count + 1) * slots},
		{type = .STORAGE_IMAGE,          descriptorCount = state.mip_count * slots},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = state.mip_count * slots,
		poolSizeCount = u32(len(sizes)),
		pPoolSizes    = &sizes[0],
	}
	if vk.CreateDescriptorPool(
		VULKAN_STATE.device,
		&pool_info,
		nil,
		&state.pool,
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] hiz: descriptor pool creation failed")
		return false
	}

	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_view == {} {
		log.error("[BF_GPU/Vulkan] hiz: depth view missing while writing descriptors")
		return false
	}

	// Linearize: depth (opaque) + depth (opaque+transparent) -> mip 0.
	// The renderer has a single depth target, so both inputs alias it; the
	// shader's second channel is simply unused. The traditional pass leaves
	// the depth attachment in DEPTH_READ_ONLY_OPTIMAL (its exit barrier
	// already makes it visible to COMPUTE_SHADER), so no extra transition
	// is required before the dispatch. One linearize set per slot, each
	// targeting that slot's own mip 0; the input depth image is shared.
	for &slot in state.slots {
		if len(slot.mip_views) != int(state.mip_count) || state.mip_count == 0 {
			log.error("[BF_GPU/Vulkan] hiz: pyramid views missing while creating sets")
			return false
		}

		lin_layouts := [1]vk.DescriptorSetLayout{state.lin_set_layout}
		lin_alloc := vk.DescriptorSetAllocateInfo {
			sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
			descriptorPool     = state.pool,
			descriptorSetCount = 1,
			pSetLayouts        = &lin_layouts[0],
		}
		if vk.AllocateDescriptorSets(VULKAN_STATE.device, &lin_alloc, &slot.lin_set) != .SUCCESS {
			log.error("[BF_GPU/Vulkan] hiz: linearize set allocation failed")
			return false
		}

		down_count := int(state.mip_count) - 1
		slot.down_sets = make([]vk.DescriptorSet, down_count)
		for m in 0 ..< down_count {
			down_layouts := [1]vk.DescriptorSetLayout{state.down_set_layout}
			down_alloc := vk.DescriptorSetAllocateInfo {
				sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
				descriptorPool     = state.pool,
				descriptorSetCount = 1,
				pSetLayouts        = &down_layouts[0],
			}
			if vk.AllocateDescriptorSets(VULKAN_STATE.device, &down_alloc, &slot.down_sets[m]) != .SUCCESS {
				log.errorf("[BF_GPU/Vulkan] hiz: downsample set %d allocation failed", m)
				return false
			}
		}

		lin_depth := [2]vk.DescriptorImageInfo {
			{sampler = state.sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL},
			{sampler = state.sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL},
		}
		lin_out := vk.DescriptorImageInfo {
			imageView   = slot.mip_views[0],
			imageLayout = .GENERAL,
		}
		lin_writes := [3]vk.WriteDescriptorSet {
			{
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = slot.lin_set,
				dstBinding      = 0,
				descriptorCount = 1,
				descriptorType  = .COMBINED_IMAGE_SAMPLER,
				pImageInfo      = &lin_depth[0],
			},
			{
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = slot.lin_set,
				dstBinding      = 1,
				descriptorCount = 1,
				descriptorType  = .COMBINED_IMAGE_SAMPLER,
				pImageInfo      = &lin_depth[1],
			},
			{
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = slot.lin_set,
				dstBinding      = 2,
				descriptorCount = 1,
				descriptorType  = .STORAGE_IMAGE,
				pImageInfo      = &lin_out,
			},
		}
		vk.UpdateDescriptorSets(VULKAN_STATE.device, u32(len(lin_writes)), &lin_writes[0], 0, nil)

		for m in 0 ..< down_count {
			in_info := vk.DescriptorImageInfo {
				sampler     = state.sampler,
				imageView   = slot.mip_views[m],
				imageLayout = .GENERAL,
			}
			out_info := vk.DescriptorImageInfo {
				imageView   = slot.mip_views[m + 1],
				imageLayout = .GENERAL,
			}
			writes := [2]vk.WriteDescriptorSet {
				{
					sType           = .WRITE_DESCRIPTOR_SET,
					dstSet          = slot.down_sets[m],
					dstBinding      = 0,
					descriptorCount = 1,
					descriptorType  = .COMBINED_IMAGE_SAMPLER,
					pImageInfo      = &in_info,
				},
				{
					sType           = .WRITE_DESCRIPTOR_SET,
					dstSet          = slot.down_sets[m],
					dstBinding      = 1,
					descriptorCount = 1,
					descriptorType  = .STORAGE_IMAGE,
					pImageInfo      = &out_info,
				},
			}
			vk.UpdateDescriptorSets(VULKAN_STATE.device, u32(len(writes)), &writes[0], 0, nil)
		}
	}

	return true
}

// vulkan_hiz_create_descriptor_sets_buffer is the VK_EXT_descriptor_buffer
// counterpart: the linearize / downsample sets live in the auxiliary
// descriptor buffer instead of a descriptor pool. The layouts carry the
// DESCRIPTOR_BUFFER bit and are written with vkGetDescriptorEXT, so the
// descriptor-set path and the buffer path share the same binding numbers the
// shaders already declare.
@(private)
vulkan_hiz_create_descriptor_sets_buffer :: proc() -> bool {
	state := &VULKAN_HIZ_STATE
	if state.mip_count == 0 do return false

	alignment := VULKAN_DESCRIPTOR_BUFFER_STATE.offset_alignment
	if alignment < 1 do alignment = 64

	lin_size: vk.DeviceSize
	vk.GetDescriptorSetLayoutSizeEXT(VULKAN_STATE.device, state.lin_set_layout, &lin_size)
	down_size: vk.DeviceSize
	vk.GetDescriptorSetLayoutSizeEXT(VULKAN_STATE.device, state.down_set_layout, &down_size)
	lin_size  = vulkan_descriptor_buffer_align_up(lin_size, alignment)
	down_size = vulkan_descriptor_buffer_align_up(down_size, alignment)

	down_count := int(state.mip_count) - 1
	per_slot := lin_size + vk.DeviceSize(down_count) * down_size
	total := vulkan_descriptor_buffer_align_up(per_slot * vk.DeviceSize(MAX_FRAMES_IN_FLIGHT), alignment)
	if !vulkan_descriptor_buffer_reserve_hiz(total) {
		log.error("[BF_GPU/Vulkan] hiz: descriptor buffer allocation failed")
		return false
	}

	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_view == {} {
		log.error("[BF_GPU/Vulkan] hiz: depth view missing while writing descriptors")
		return false
	}

	for &slot, slot_index in state.slots {
		if len(slot.mip_views) != int(state.mip_count) {
			log.error("[BF_GPU/Vulkan] hiz: pyramid views missing while writing descriptors")
			return false
		}
		base := vk.DeviceSize(slot_index) * per_slot
		slot.lin_offset = base
		slot.down_offsets = make([]vk.DeviceSize, down_count)

		// Linearize: depth (opaque) + depth (opaque+transparent) -> mip 0.
		vulkan_descriptor_buffer_write_hiz_image(
			base, state.lin_set_layout, 0, .COMBINED_IMAGE_SAMPLER,
			depth_view, .DEPTH_STENCIL_READ_ONLY_OPTIMAL, state.sampler,
		)
		vulkan_descriptor_buffer_write_hiz_image(
			base, state.lin_set_layout, 1, .COMBINED_IMAGE_SAMPLER,
			depth_view, .DEPTH_STENCIL_READ_ONLY_OPTIMAL, state.sampler,
		)
		vulkan_descriptor_buffer_write_hiz_image(
			base, state.lin_set_layout, 2, .STORAGE_IMAGE,
			slot.mip_views[0], .GENERAL, {},
		)

		for m in 0 ..< down_count {
			offset := base + lin_size + vk.DeviceSize(m) * down_size
			slot.down_offsets[m] = offset
			vulkan_descriptor_buffer_write_hiz_image(
				offset, state.down_set_layout, 0, .COMBINED_IMAGE_SAMPLER,
				slot.mip_views[m], .GENERAL, state.sampler,
			)
			vulkan_descriptor_buffer_write_hiz_image(
				offset, state.down_set_layout, 1, .STORAGE_IMAGE,
				slot.mip_views[m + 1], .GENERAL, {},
			)
		}
	}
	return true
}

// vulkan_hiz_clear_pyramid transitions every slot's mip chain to GENERAL and
// clears it to (1,1,0,0): max depth 1.0 == far plane, so the first frames of
// culling cannot reject anything before a frame of depth exists.
@(private)
vulkan_hiz_clear_pyramid :: proc() -> bool {
	state := &VULKAN_HIZ_STATE
	if state.slots[0].image == {} do return false

	if state.command_pool == {} {
		pool_info := vk.CommandPoolCreateInfo {
			sType            = .COMMAND_POOL_CREATE_INFO,
			flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
			queueFamilyIndex = VULKAN_STATE.queues.graphics,
		}
		if vk.CreateCommandPool(
			VULKAN_STATE.device,
			&pool_info,
			nil,
			&state.command_pool,
		) != .SUCCESS {
			log.error("[BF_GPU/Vulkan] hiz: command pool creation failed")
			return false
		}
	}

	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = state.command_pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	cmd: vk.CommandBuffer
	if vk.AllocateCommandBuffers(VULKAN_STATE.device, &alloc_info, &cmd) != .SUCCESS {
		return false
	}
	defer vk.FreeCommandBuffers(VULKAN_STATE.device, state.command_pool, 1, &cmd)
	if !vulkan_begin_command_buffer(cmd) do return false

	range := vk.ImageSubresourceRange {
		aspectMask     = {.COLOR},
		baseMipLevel   = 0,
		levelCount     = state.mip_count,
		baseArrayLayer = 0,
		layerCount     = 1,
	}

	clear := vk.ClearColorValue {
		float32 = [4]f32{1.0, 1.0, 0.0, 0.0},
	}

	for &slot in state.slots {
		if slot.image == {} do continue

		vulkan_image_barrier(
			cmd,
			slot.image,
			{.TOP_OF_PIPE},
			{},
			{.TRANSFER},
			{.TRANSFER_WRITE},
			.UNDEFINED,
			.GENERAL,
			mip_count = state.mip_count,
		)

		vk.CmdClearColorImage(cmd, slot.image, .GENERAL, &clear, 1, &range)

		vulkan_image_barrier(
			cmd,
			slot.image,
			{.TRANSFER},
			{.TRANSFER_WRITE},
			{.COMPUTE_SHADER},
			{.SHADER_READ, .SHADER_WRITE},
			.GENERAL,
			.GENERAL,
			mip_count = state.mip_count,
		)
	}

	if !vulkan_end_command_buffer(cmd) do return false
	return vulkan_submit_graphics_and_wait(cmd)
}

// Per-frame recording.

// vulkan_hiz_record rebuilds the pyramid from the depth attachment the
// traditional pass wrote earlier in this command buffer (it leaves the depth in
// DEPTH_READ_ONLY_OPTIMAL).
vulkan_hiz_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	state := &VULKAN_HIZ_STATE
	if !state.initialized do return true
	// When occlusion culling is disabled (BF_GPU_HIZ=0) the pyramid is not
	// consumed, so skip rebuilding it entirely.
	if !MODULE_STATE_VALUE.settings.hiz_occlusion do return true
	if cmd_buffer == {} || frame_ctx == nil do return false
	if VULKAN_TRADITIONAL_STATE.depth_image == {} do return true
	if VULKAN_TRADITIONAL_STATE.pipeline_opaque == nil do return true
	if state.lin_pipeline == nil || state.down_pipeline == nil do return true

	frozen := renderer_get_culling_debug_frozen()
	if !frozen do state.frozen_ready = false
	// Frozen with a pinned pyramid: keep the occlusion result fixed.
	if frozen && state.frozen_ready do return true
	build_frozen := frozen && !state.frozen_ready

	// The traditional pass already left the depth attachment in
	// DEPTH_READ_ONLY_OPTIMAL with a COMPUTE_SHADER / SHADER_READ
	// dependency, so the linearize dispatch can sample it directly.

	// Make earlier readers of the pyramid (the culling dispatches and the
	// optional Hi-Z debug composite) visible before the linearize pass writes
	// mip 0.
	hiz_read_barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER, .FRAGMENT_SHADER},
		srcAccessMask = {.SHADER_READ},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_WRITE},
	}
	hiz_read_dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &hiz_read_barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &hiz_read_dep)

	lin_pipeline, lin_layout := vulkan_pipeline_vk(state.lin_pipeline)
	if lin_pipeline == {} || lin_layout == {} {
		log.error("[BF_GPU/Vulkan] hiz: linearize pipeline handle is nil")
		return false
	}
	down_pipeline, down_layout := vulkan_pipeline_vk(state.down_pipeline)
	if down_pipeline == {} || down_layout == {} {
		log.error("[BF_GPU/Vulkan] hiz: downsample pipeline handle is nil")
		return false
	}

	slot_count := 1
	if build_frozen do slot_count = MAX_FRAMES_IN_FLIGHT
	descriptor_backend := vulkan_descriptor_backend()
	for si in 0 ..< slot_count {
		slot: ^Vulkan_Hiz_Slot
		if build_frozen {
			slot = &state.slots[si]
		} else {
			slot = vulkan_hiz_slot()
			if slot == nil do return false
		}
		if len(slot.mip_views) == 0 do return true
		switch descriptor_backend {
		case .Set:
			if len(slot.down_sets) != len(slot.mip_views) - 1 do return true
		case .Buffer:
			if len(slot.down_offsets) != len(slot.mip_views) - 1 do return true
		}

		// 1. Depth -> mip 0 (max/min linearized depth).
		vk.CmdBindPipeline(cmd_buffer, .COMPUTE, lin_pipeline)
		if descriptor_backend == .Buffer {
			vulkan_descriptor_buffer_bind_hiz(cmd_buffer, .COMPUTE, lin_layout, 2, slot.lin_offset)
		} else {
			vk.CmdBindDescriptorSets(cmd_buffer, .COMPUTE, lin_layout, 2, 1, &slot.lin_set, 0, nil)
		}
		lin_pc := PC_Hiz_Linearize_Depth {
			frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
			out_image_size                   = {f32(state.extent.width), f32(state.extent.height)},
		}
		vulkan_hiz_push_constants(cmd_buffer, lin_layout, &lin_pc)
		vulkan_hiz_dispatch_for_extent(cmd_buffer, state.extent)

		// 2. mip m-1 -> mip m.
		for m in 1 ..< state.mip_count {
			vulkan_hiz_compute_barrier(cmd_buffer)
			vk.CmdBindPipeline(cmd_buffer, .COMPUTE, down_pipeline)
			if descriptor_backend == .Buffer {
				vulkan_descriptor_buffer_bind_hiz(cmd_buffer, .COMPUTE, down_layout, 2, slot.down_offsets[m - 1])
			} else {
				vk.CmdBindDescriptorSets(
					cmd_buffer,
					.COMPUTE,
					down_layout,
					2,
					1,
					&slot.down_sets[m - 1],
					0,
					nil,
				)
			}
			in_extent := vulkan_hiz_mip_extent(state.extent, m - 1)
			out_extent := vulkan_hiz_mip_extent(state.extent, m)
			down_pc := PC_Hiz_Down_Sample {
				in_image_size  = {f32(in_extent.width), f32(in_extent.height)},
				out_image_size = {f32(out_extent.width), f32(out_extent.height)},
			}
			vulkan_hiz_push_constants(cmd_buffer, down_layout, &down_pc)
			vulkan_hiz_dispatch_for_extent(cmd_buffer, out_extent)
		}
	}

	if build_frozen do state.frozen_ready = true
	// 3. Make the writes available to the next frame's culling dispatches.
	vulkan_hiz_compute_barrier(cmd_buffer)
	return true
}

// Barrier + dispatch helpers.

@(private)
vulkan_hiz_compute_barrier :: proc(cmd: vk.CommandBuffer) {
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
	vk.CmdPipelineBarrier2(cmd, &dep)
}

@(private)
vulkan_hiz_push_constants :: proc(cmd: vk.CommandBuffer, layout: vk.PipelineLayout, pc: ^$T) {
	bytes := transmute([^]u8)pc
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(T)), bytes)
}

@(private)
vulkan_hiz_dispatch_for_extent :: proc(cmd: vk.CommandBuffer, extent: Image_Extent_2D) {
	groups_x := (extent.width + HIZ_WORKGROUP_SIZE - 1) / HIZ_WORKGROUP_SIZE
	groups_y := (extent.height + HIZ_WORKGROUP_SIZE - 1) / HIZ_WORKGROUP_SIZE
	vk.CmdDispatch(cmd, max(groups_x, 1), max(groups_y, 1), 1)
}
