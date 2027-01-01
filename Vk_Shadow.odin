// Cascaded directional shadow map and PCSS receiver data. D24_UNORM_S8_UINT array of
// SHADOW_CASCADE_MAX layers; cascades fit the camera frustum slices with a
// practical split scheme, snap centres to light-space texel grid, and render the
// compact caster list once per cascade. Traditional.vert is reused with
// renderMode == 1 so vertex decode/skinning stay single-sourced. Traditional.frag
// computes penumbra = (receiver - blocker) * depthScale * tan(angularRadius) * softness.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"
import Core "../../Core"
import mth "../../Core/BF_Math"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Low-tier devices use 1/16 of the high-tier map memory (10 vs 160 MiB for
// both maps across all cascade layers, including the far layer).
SHADOW_MAP_SIZE_HIGH :: 2048
SHADOW_MAP_SIZE_LOW  :: 512

// Same direction as the key light in Traditional.frag (toward the light). Kept
// side-lit: near-vertical sun degrades to a roof-height map and occludes facades.
@(private)
SHADOW_LIGHT_DIR := mth.Vec3{0.60, 0.55, -0.45}

@(private)
Vulkan_Shadow_State :: struct {
	initialized:    bool,
	map_size:       u32,
	// Static caster map (terrain + non-animated solid geometry).
	image:          vk.Image,
	// Array view for forward/debug samplers.
	array_view:      vk.ImageView,
	// One 2D view per cascade (plus the far layer) for dynamic rendering targets.
	render_views:   [SHADOW_LAYER_COUNT]vk.ImageView,
	image_handle:   Gpu_Image_Handle,
	// Dynamic caster map (wind foliage + skinned actors), separate from static.
	dynamic_image:         vk.Image,
	dynamic_array_view:    vk.ImageView,
	dynamic_render_views:  [SHADOW_LAYER_COUNT]vk.ImageView,
	dynamic_image_handle:  Gpu_Image_Handle,
	sampler_handle: Gpu_Sampler_Handle,
	// Packed (sampler << 24 | texture) bindless handle; INVALID_INDEX if unregistered.
	bindless:        u32,
	// Sticky once both maps hold valid content; shading checks this instead of
	// per-frame output so skipped cascades keep sampling their cached layers.
	valid_this_frame: bool,
	pipeline:        rawptr,
	// Static-vertex sibling for non-skinned caster classes.
	pipeline_static: rawptr,
	// Alpha/foliage static casters: keeps UV/material/wind, drops lit-only outputs.
	pipeline_static_alpha:      rawptr,
	pipeline_static_alpha_back: rawptr,
	// Back-face-culled siblings for single-sided solid and skinned casters.
	pipeline_back:        rawptr,
	pipeline_static_back: rawptr,
	// Opaque static casters: depth-only fragment, no attribute/material work.
	pipeline_solid_static:      rawptr,
	pipeline_solid_static_back: rawptr,

	// Fitted cascade state for cascade_buffers. Camera cascades occupy
	// 0..cascade_count-1; SHADOW_FAR_LAYER holds the cached world-fixed far
	// cascade.
	cascade_count:   u32,
	light_view_projs: [SHADOW_LAYER_COUNT]mth.Mat4,
	texel_worlds:    [SHADOW_LAYER_COUNT]f32,
	extents:         [SHADOW_LAYER_COUNT]f32,
	splits:          [SHADOW_LAYER_COUNT]f32,
	depth_near:      [SHADOW_LAYER_COUNT]f32,
	depth_far:       [SHADOW_LAYER_COUNT]f32,

	// Per-cascade staggering and cache bookkeeping.
	cascade_fit_valid: [SHADOW_LAYER_COUNT]bool,
	static_layer_valid: [SHADOW_LAYER_COUNT]bool,
	dynamic_layer_valid: [SHADOW_LAYER_COUNT]bool,
	// Far cascade: the frustum slice just past the last camera cascade. It
	// follows the camera (texel-snapped like the camera cascades) and only
	// holds non-animated casters, so canopy shadows persist past the last
	// camera cascade without re-rendering every frame while the camera is still.
	far_enabled:    bool,
	far_fit_valid:  bool,
	have_last_fit:     bool,
	last_fit_eye:      [3]f32,
	last_fit_forward:  [3]f32,
	last_fit_proj0:    f32,
	last_fit_proj1:    f32,
	last_fit_near:     f32,
	last_fit_far:      f32,
	last_fit_count:    u32,
	last_fit_light:    mth.Vec3,
	have_scene_rev:    bool,
	last_scene_live:   u32,
	last_scene_change_hash: u64,
	last_scene_terrain: u64,
	static_layout:     vk.ImageLayout,
	dynamic_layout:    vk.ImageLayout,
	maps_cleared:      bool,
	// CPU prep results from vulkan_shadow_prepare; consumed by
	// vulkan_shadow_record so fitting and hashing stay off the record path.
	prepared_frame:         u64,
	prepared_valid:         bool,
	prepared_skip:          bool,
	prepared_count:         u32,
	prepared_any_static:    bool,
	prepared_any_dynamic:   bool,
	prepared_static_needs:  [SHADOW_LAYER_COUNT]bool,
	prepared_dynamic_needs: [SHADOW_LAYER_COUNT]bool,
	clear_pending:          bool,
	// Calm-wind gate state: previous frame's wind activity, so the transition
	// to calm forces one last dynamic-layer refresh.
	have_wind_state:  bool,
	last_wind_active: bool,
	// Last-frame work counters surfaced through Diagnostics.
	diag_static_updates:   u32,
	diag_dynamic_updates:  u32,
	diag_total_cascades:   u32,
	diag_skipped_cascades: u32,

	// One persistent host-visible buffer per frame slot; the frame-slot timeline
	// wait ensures previous GPU work finished reading it before overwrite.
	cascade_buffers: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	cascade_mapped:  [MAX_FRAMES_IN_FLIGHT]rawptr,
}

// Dynamic-caster refresh cadence. Wind foliage moves every frame in every
// camera cascade; a slower far cascade makes its shadow step against the
// swaying leaves, and skipping the far cascade drops wind foliage shadows
// entirely so they pop as a tree crosses the cascade 2/3 split. The far layer
// holds only non-animated casters (static solids plus wind foliage drawn in the
// static pass), so it has no dynamic pass to refresh.
@(private)
SHADOW_DYNAMIC_PERIOD := [SHADOW_LAYER_COUNT]u64{1, 1, 1, 1, 0}

@(private)
VULKAN_SHADOW_STATE: Vulkan_Shadow_State

@(private)
shadow_destroy_map :: proc(
	handle: Gpu_Image_Handle,
	array_view: vk.ImageView,
	render_views: [SHADOW_LAYER_COUNT]vk.ImageView,
) {
	if BF_GPU_STATE.vulkan.device == nil do return
	for view in render_views {
		if view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
	}
	if array_view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, array_view, nil)
	if handle != GPU_IMAGE_INVALID do vulkan_backend_destroy_image(handle)
}

@(private)
shadow_create_map :: proc(
	size: u32,
) -> (
	image: vk.Image,
	array_view: vk.ImageView,
	render_views: [SHADOW_LAYER_COUNT]vk.ImageView,
	handle: Gpu_Image_Handle,
	ok: bool,
) {
	desc := image_description_default(
		.D24_Unorm_S8_Uint,
		{width = size, height = size},
		{.Depth_Stencil_Attachment, .Sampled, .Transfer_Src},
	)
	desc.array_layers = SHADOW_LAYER_COUNT
	desc.name = "Shadow.Map"
	handle = vulkan_backend_create_image(desc)
	if handle == GPU_IMAGE_INVALID {
		log.error("[BF_GPU/Vulkan] shadow: image creation failed")
		handle = GPU_IMAGE_INVALID
		return
	}
	img_entry, img_ok := VULKAN_IMAGE_MAP[handle]
	if !img_ok || img_entry == nil {
		log.error("[BF_GPU/Vulkan] shadow: image not registered")
		shadow_destroy_map(handle, {}, {})
		handle = GPU_IMAGE_INVALID
		return
	}

	array_desc := image_view_description_default(handle, .View_2D_Array, .D24_Unorm_S8_Uint)
	array_desc.base_mip = 0
	array_desc.mip_count = 1
	array_desc.base_layer = 0
	array_desc.layer_count = SHADOW_LAYER_COUNT
	av, array_ok := vulkan_create_image_view_for_image(img_entry, array_desc, {.DEPTH})
	if !array_ok || av == {} {
		log.error("[BF_GPU/Vulkan] shadow: array view creation failed")
		shadow_destroy_map(handle, {}, {})
		handle = GPU_IMAGE_INVALID
		return
	}
	array_view = av

	for i in 0 ..< SHADOW_LAYER_COUNT {
		view_desc := image_view_description_default(handle, .View_2D, .D24_Unorm_S8_Uint)
		view_desc.base_mip = 0
		view_desc.mip_count = 1
		view_desc.base_layer = u32(i)
		view_desc.layer_count = 1
		view, view_ok := vulkan_create_image_view_for_image(img_entry, view_desc)
		if !view_ok || view == {} {
			log.errorf("[BF_GPU/Vulkan] shadow: render view %d creation failed", i)
			shadow_destroy_map(handle, array_view, render_views)
			handle = GPU_IMAGE_INVALID
			return
		}
		render_views[i] = view
	}
	image = img_entry.image
	ok = true
	return
}

// Called from vulkan_traditional_init; on failure the renderer shades no shadows.
vulkan_shadow_init :: proc() -> bool {
	st := &VULKAN_SHADOW_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil {
		return false
	}
	if !vulkan_descriptor_initialized() {
		return false
	}

	low := gpu_low_tier() ||
		BF_GPU_STATE.module.settings.quality_preset_resolved == Core.Quality_Preset.Low
	map_size: u32 = low ? SHADOW_MAP_SIZE_LOW : SHADOW_MAP_SIZE_HIGH

	static_image, static_array_view, static_render_views, handle, static_ok := shadow_create_map(map_size)
	if !static_ok {
		return false
	}

	dynamic_image, dynamic_array_view, dynamic_render_views, dynamic_handle, dynamic_ok := shadow_create_map(map_size)
	if !dynamic_ok {
		shadow_destroy_map(handle, static_array_view, static_render_views)
		return false
	}

	sampler_desc := sampler_description_default()
	sampler_desc.min_filter = .Nearest
	sampler_desc.mag_filter = .Nearest
	sampler_desc.mipmap_mode = .Nearest
	sampler_desc.address_u = .Clamp_To_Edge
	sampler_desc.address_v = .Clamp_To_Edge
	sampler_desc.address_w = .Clamp_To_Edge
	sampler_handle := vulkan_backend_create_sampler(sampler_desc)
	if sampler_handle == GPU_SAMPLER_INVALID {
		log.error("[BF_GPU/Vulkan] shadow: sampler creation failed")
		shadow_destroy_map(dynamic_handle, dynamic_array_view, dynamic_render_views)
		shadow_destroy_map(handle, static_array_view, static_render_views)
		return false
	}

	texture_index := vulkan_descriptor_bind_texture(handle, static_array_view, .SHADER_READ_ONLY_OPTIMAL)
	sampler_index := vulkan_descriptor_bind_sampler(sampler_handle, VULKAN_SAMPLER_MAP[sampler_handle])
	if texture_index == INVALID_DESCRIPTOR_INDEX || sampler_index == INVALID_DESCRIPTOR_INDEX {
		log.error("[BF_GPU/Vulkan] shadow: bindless registration failed")
		vulkan_backend_destroy_sampler(sampler_handle)
		shadow_destroy_map(dynamic_handle, dynamic_array_view, dynamic_render_views)
		shadow_destroy_map(handle, static_array_view, static_render_views)
		return false
	}

	if !vulkan_shadow_build_pipeline() {
		vulkan_descriptor_unbind_texture(handle)
		vulkan_backend_destroy_sampler(sampler_handle)
		shadow_destroy_map(dynamic_handle, dynamic_array_view, dynamic_render_views)
		shadow_destroy_map(handle, static_array_view, static_render_views)
		return false
	}

	// CPU_TO_GPU keeps the write path allocation-free.
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, created := vulkan_create_buffer(
			vk.DeviceSize(size_of(Gpu_Shadow_Cascade_Data)),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.CPU_TO_GPU,
		)
		if !created {
			log.error("[BF_GPU/Vulkan] shadow: cascade buffer creation failed")
			vulkan_shadow_shutdown()
			return false
		}
		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS {
			vulkan_destroy_buffer_now(&buf)
			log.error("[BF_GPU/Vulkan] shadow: cascade buffer map failed")
			vulkan_shadow_shutdown()
			return false
		}
		st.cascade_buffers[slot] = buf
		st.cascade_mapped[slot] = mapped
	}

	st.image                = static_image
	st.array_view           = static_array_view
	st.render_views         = static_render_views
	st.image_handle         = handle
	st.dynamic_image        = dynamic_image
	st.dynamic_array_view   = dynamic_array_view
	st.dynamic_render_views = dynamic_render_views
	st.dynamic_image_handle = dynamic_handle
	st.sampler_handle       = sampler_handle
	st.bindless             = (sampler_index << 24) | (texture_index & 0x00FFFFFF)
	st.static_layout        = .UNDEFINED
	st.dynamic_layout       = .UNDEFINED
	st.maps_cleared         = false
	st.map_size             = map_size

	// The post-chain descriptor set samples both maps as SHADER_READ_ONLY even
	// before the first shadow pass writes them; prime their layout so early
	// frames never bind an UNDEFINED-layout descriptor.
	if pool := vulkan_asset_upload_pool(); pool != {} {
		cmd: vk.CommandBuffer
		alloc_info := vk.CommandBufferAllocateInfo {
			sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
			commandPool        = pool,
			level              = .PRIMARY,
			commandBufferCount = 1,
		}
		if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) == .SUCCESS {
			defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
			if vulkan_begin_command_buffer(cmd) {
				for image in ([2]vk.Image{static_image, dynamic_image}) {
					// Initialise through the depth-attachment layout first: a direct
					// UNDEFINED -> SHADER_READ_ONLY_OPTIMAL transition is flagged by
					// best practices.
					vulkan_image_barrier(
						cmd, image,
						{.TOP_OF_PIPE}, {},
						{.FRAGMENT_SHADER, .COMPUTE_SHADER}, {},
						.UNDEFINED, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, {.DEPTH, .STENCIL},
						layer_count = SHADOW_LAYER_COUNT,
					)
					vulkan_image_barrier(
						cmd, image,
						{.FRAGMENT_SHADER, .COMPUTE_SHADER}, {},
						{.FRAGMENT_SHADER, .COMPUTE_SHADER}, {.SHADER_READ},
						.DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL, {.DEPTH, .STENCIL},
						layer_count = SHADOW_LAYER_COUNT,
					)
				}
				if vulkan_end_command_buffer(cmd) && vulkan_submit_graphics_and_wait(cmd) {
					st.static_layout = .SHADER_READ_ONLY_OPTIMAL
					st.dynamic_layout = .SHADER_READ_ONLY_OPTIMAL
				}
			}
		}
	}

	st.initialized    = true
	log.infof(
		"[BF_GPU/Vulkan] shadow maps ready (%d² x %d layers, static+dynamic, bindless=0x%08X)",
		map_size, SHADOW_LAYER_COUNT, st.bindless,
	)
	return true
}

@(private)
SHADOW_PCF_SIMPLE_READ: bool
@(private)
SHADOW_PCF_SIMPLE: bool

// BF_GPU_PCSS_SIMPLE=1 forces the single-tap shadow path while keeping the
// cascade layout and shadow renders unchanged; same-build A/B reference for the
// PCSS kernels (upper bound for tile-classification savings).
@(private)
shadow_pcf_simple_enabled :: proc() -> bool {
	if !SHADOW_PCF_SIMPLE_READ {
		SHADOW_PCF_SIMPLE_READ = true
		if raw := os.get_env_alloc("BF_GPU_PCSS_SIMPLE", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_PCF_SIMPLE = v == "1" || v == "on" || v == "true"
		}
	}
	return SHADOW_PCF_SIMPLE
}

// Taps value handed to the shading shaders; 1 selects the single-tap path.
shadow_shader_pcf_taps :: proc() -> u32 {
	if shadow_pcf_simple_enabled() do return 1
	return BF_GPU_STATE.module.settings.shadow_pcf_taps
}

@(private)
SHADOW_ALPHA_FAST_READ: bool
@(private)
SHADOW_ALPHA_FAST_ENABLED: bool

// BF_GPU_SHADOW_ALPHA_FAST=0 keeps the pre-alpha-fast static vertex path for
// same-build A/B runs.
@(private)
shadow_alpha_fast_enabled :: proc() -> bool {
	if !SHADOW_ALPHA_FAST_READ {
		SHADOW_ALPHA_FAST_READ = true
		SHADOW_ALPHA_FAST_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_ALPHA_FAST", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_ALPHA_FAST_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_ALPHA_FAST_ENABLED
}

@(private)
SHADOW_ALPHA_LOD_READ: bool
@(private)
SHADOW_ALPHA_LOD_BIAS: f32

// BF_GPU_SHADOW_ALPHA_LOD sets the shadow alpha-test mip bias (default off:
// StressField A/B showed no shadow-pass delta at bias 1-2, so the coarser
// silhouette stays opt-in).
@(private)
shadow_alpha_lod_bias :: proc() -> f32 {
	if !SHADOW_ALPHA_LOD_READ {
		SHADOW_ALPHA_LOD_READ = true
		SHADOW_ALPHA_LOD_BIAS = 0.0
		if raw := os.get_env_alloc("BF_GPU_SHADOW_ALPHA_LOD", context.temp_allocator); len(raw) > 0 {
			v := strings.trim_space(raw)
			if parsed, ok := strconv.parse_f32(v); ok {
				SHADOW_ALPHA_LOD_BIAS = clamp(parsed, 0.0, 4.0)
			} else {
				lower := strings.to_lower(v, context.temp_allocator)
				if lower == "off" || lower == "false" do SHADOW_ALPHA_LOD_BIAS = 0
			}
		}
	}
	return SHADOW_ALPHA_LOD_BIAS
}

@(private)
SHADOW_CALM_GATE_READ: bool
@(private)
SHADOW_CALM_GATE_ENABLED: bool
@(private)
SHADOW_WIND_FORCE_CALM_READ: bool
@(private)
SHADOW_WIND_FORCE_CALM: bool

// BF_GPU_SHADOW_CALM_GATE=0 keeps refreshing the dynamic layers every frame for
// same-build A/B runs. BF_GPU_SHADOW_CALM_FORCE=1 forces the wind probe calm so
// the gate's skip path can be measured on a windy scene.
@(private)
shadow_calm_gate_enabled :: proc() -> bool {
	if !SHADOW_CALM_GATE_READ {
		SHADOW_CALM_GATE_READ = true
		SHADOW_CALM_GATE_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_CALM_GATE", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_CALM_GATE_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_CALM_GATE_ENABLED
}

@(private)
shadow_wind_calmed :: proc() -> bool {
	if !SHADOW_WIND_FORCE_CALM_READ {
		SHADOW_WIND_FORCE_CALM_READ = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_CALM_FORCE", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_WIND_FORCE_CALM = v == "1" || v == "on" || v == "true"
		}
	}
	return SHADOW_WIND_FORCE_CALM
}

// Shares descriptor set layouts and push-constant block with the traditional pass.
@(private)
vulkan_shadow_build_pipeline :: proc() -> bool {
	vert_path := strings.clone_to_cstring("Passes/Shading/Common/TraditionalDepth.vert")
	frag_path := strings.clone_to_cstring("Passes/Shading/Shadow/Shadow.frag")
	vert := vulkan_backend_compile_shader_impl(vert_path, "vertex")
	if vert == nil {
		log.error("[BF_GPU/Vulkan] shadow: failed to compile TraditionalDepth.vert")
		return false
	}
	frag := vulkan_backend_compile_shader_impl(frag_path, "fragment")
	if frag == nil {
		log.error("[BF_GPU/Vulkan] shadow: failed to compile Shadow.frag")
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Traditional.Shadow",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = TR_PC_BYTE_SIZE,
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		color_formats          = nil,
		depth_format           = .D24_UNORM_S8_UINT,
		depth_test             = true,
		depth_write            = true,
		// Non-zero factors enable depthBiasEnable so the per-cascade
		// CmdSetDepthBias values take effect.
		depth_bias_constant    = 1.0,
		depth_bias_slope       = 1.0,
		// Both faces: glTF materials are double-sided and the shell is thin, so a
		// single-sided shadow pass would leak light through it.
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
	}
	pipeline := vulkan_create_graphics_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] shadow: pipeline build failed")
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	VULKAN_SHADOW_STATE.pipeline = pipeline

	back_desc := desc
	back_desc.name      = "BF_GPU.Traditional.Shadow.Back"
	back_desc.cull_mode = {.BACK}
	if bp := vulkan_create_graphics_pipeline(&back_desc); bp != nil {
		VULKAN_SHADOW_STATE.pipeline_back = bp
	} else {
		log.warn("[BF_GPU/Vulkan] shadow: cull-back pipeline build failed; single-sided casters stay two-sided")
	}

	if static_vert := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Shading/Common/TraditionalDepthStatic.vert", context.temp_allocator),
		"vertex",
	); static_vert != nil {
		static_desc := desc
		static_desc.name = "BF_GPU.Traditional.Shadow.Static"
		static_desc.vertex_shader = static_vert
		if sp := vulkan_create_graphics_pipeline(&static_desc); sp != nil {
			VULKAN_SHADOW_STATE.pipeline_static = sp
			static_back_desc := static_desc
			static_back_desc.name      = "BF_GPU.Traditional.Shadow.Static.Back"
			static_back_desc.cull_mode = {.BACK}
			if sbp := vulkan_create_graphics_pipeline(&static_back_desc); sbp != nil {
				VULKAN_SHADOW_STATE.pipeline_static_back = sbp
			} else {
				log.warn("[BF_GPU/Vulkan] shadow: static cull-back pipeline build failed; single-sided static casters stay two-sided")
			}
		} else {
			log.warn("[BF_GPU/Vulkan] shadow: static pipeline build failed; static casters keep full vertex shader")
			vulkan_backend_destroy_shader_impl(static_vert)
		}
	} else {
		log.warn("[BF_GPU/Vulkan] shadow: TraditionalDepthStatic.vert unavailable; static casters keep full vertex shader")
	}

	alpha_vert: rawptr
	if shadow_alpha_fast_enabled() {
		alpha_vert = vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Shading/Common/TraditionalShadowAlphaStatic.vert", context.temp_allocator),
			"vertex",
		)
	}
	if alpha_vert != nil {
		alpha_desc := desc
		alpha_desc.name = "BF_GPU.Traditional.Shadow.StaticAlpha"
		alpha_desc.vertex_shader = alpha_vert
		if ap := vulkan_create_graphics_pipeline(&alpha_desc); ap != nil {
			VULKAN_SHADOW_STATE.pipeline_static_alpha = ap
			alpha_back_desc := alpha_desc
			alpha_back_desc.name      = "BF_GPU.Traditional.Shadow.StaticAlpha.Back"
			alpha_back_desc.cull_mode = {.BACK}
			if abp := vulkan_create_graphics_pipeline(&alpha_back_desc); abp != nil {
				VULKAN_SHADOW_STATE.pipeline_static_alpha_back = abp
			} else {
				log.warn("[BF_GPU/Vulkan] shadow: alpha static cull-back pipeline build failed")
			}
		} else {
			log.warn("[BF_GPU/Vulkan] shadow: alpha static pipeline build failed; alpha casters keep the full static vertex shader")
			vulkan_backend_destroy_shader_impl(alpha_vert)
		}
	} else if shadow_alpha_fast_enabled() {
		log.warn("[BF_GPU/Vulkan] shadow: TraditionalShadowAlphaStatic.vert unavailable; alpha casters keep the full static vertex shader")
	}

	if solid_vert := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Shading/Common/TraditionalShadowSolidStatic.vert", context.temp_allocator),
		"vertex",
	); solid_vert != nil {
		if solid_frag := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Shading/Shadow/ShadowSolid.frag", context.temp_allocator),
			"fragment",
		); solid_frag != nil {
			solid_desc := Graphics_Pipeline_Description {
				name                   = "BF_GPU.Traditional.Shadow.Solid.Static",
				vertex_shader          = solid_vert,
				fragment_shader        = solid_frag,
				push_constant_size     = TR_PC_BYTE_SIZE,
				descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
				color_formats          = nil,
				depth_format           = .D24_UNORM_S8_UINT,
				depth_test             = true,
				depth_write            = true,
				depth_bias_constant    = 1.0,
				depth_bias_slope       = 1.0,
				cull_mode              = {},
				front_face             = .CLOCKWISE,
				samples                = 1,
				blend_enable           = false,
			}
			if sp := vulkan_create_graphics_pipeline(&solid_desc); sp != nil {
				VULKAN_SHADOW_STATE.pipeline_solid_static = sp
				solid_back := solid_desc
				solid_back.name      = "BF_GPU.Traditional.Shadow.Solid.Static.Back"
				solid_back.cull_mode = {.BACK}
				if sbp := vulkan_create_graphics_pipeline(&solid_back); sbp != nil {
					VULKAN_SHADOW_STATE.pipeline_solid_static_back = sbp
				} else {
					log.warn("[BF_GPU/Vulkan] shadow: solid cull-back pipeline build failed")
				}
			} else {
				log.warn("[BF_GPU/Vulkan] shadow: solid static pipeline build failed; opaque casters keep the alpha-test path")
				vulkan_backend_destroy_shader_impl(solid_vert)
				vulkan_backend_destroy_shader_impl(solid_frag)
			}
		} else {
			log.warn("[BF_GPU/Vulkan] shadow: ShadowSolid.frag unavailable; opaque casters keep full vertex shader")
			vulkan_backend_destroy_shader_impl(solid_vert)
		}
	} else {
		log.warn("[BF_GPU/Vulkan] shadow: TraditionalShadowSolidStatic.vert unavailable; opaque casters keep full vertex shader")
	}
	return true
}

vulkan_shadow_shutdown :: proc() {
	st := &VULKAN_SHADOW_STATE
	if !st.initialized do return

	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if st.cascade_buffers[slot].allocation != nil {
			if st.cascade_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.cascade_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.cascade_buffers[slot])
		}
	}
	if st.pipeline_solid_static_back != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_solid_static_back)
	}
	if st.pipeline_static_alpha_back != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_static_alpha_back)
	}
	if st.pipeline_static_alpha != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_static_alpha)
	}
	if st.pipeline_solid_static != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_solid_static)
	}
	if st.pipeline_static_back != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_static_back)
	}
	if st.pipeline_back != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_back)
	}
	if st.pipeline_static != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_static)
	}
	if st.pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline)
	}
	if st.image_handle != GPU_IMAGE_INVALID {
		vulkan_descriptor_unbind_texture(st.image_handle)
	}
	if st.sampler_handle != GPU_SAMPLER_INVALID {
		vulkan_backend_destroy_sampler(st.sampler_handle)
	}
	if BF_GPU_STATE.vulkan.device != nil {
		for view in st.render_views {
			if view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		}
		if st.array_view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, st.array_view, nil)
		for view in st.dynamic_render_views {
			if view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		}
		if st.dynamic_array_view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, st.dynamic_array_view, nil)
	}
	if st.image_handle != GPU_IMAGE_INVALID {
		vulkan_backend_destroy_image(st.image_handle)
	}
	if st.dynamic_image_handle != GPU_IMAGE_INVALID {
		vulkan_backend_destroy_image(st.dynamic_image_handle)
	}
	st^ = Vulkan_Shadow_State{bindless = INVALID_INDEX}
}

// Packed shadow-map handle, or INVALID_INDEX when not rendered this frame.
vulkan_shadow_bindless :: proc() -> u32 {
	if !VULKAN_SHADOW_STATE.initialized do return INVALID_INDEX
	if !VULKAN_SHADOW_STATE.valid_this_frame do return INVALID_INDEX
	return VULKAN_SHADOW_STATE.bindless
}

// Layered view + sampler for the per-pass descriptor.
vulkan_shadow_static :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	st := &VULKAN_SHADOW_STATE
	if !st.initialized || st.array_view == {} do return {}, {}, false
	if s, found := VULKAN_SAMPLER_MAP[st.sampler_handle]; found do sampler = s
	if sampler == {} do return {}, {}, false
	return st.array_view, sampler, true
}

// Dynamic caster map view + shared sampler for the per-pass/post descriptors.
vulkan_shadow_dynamic :: proc() -> (view: vk.ImageView, sampler: vk.Sampler, ok: bool) {
	st := &VULKAN_SHADOW_STATE
	if !st.initialized || st.dynamic_array_view == {} do return {}, {}, false
	if s, found := VULKAN_SAMPLER_MAP[st.sampler_handle]; found do sampler = s
	if sampler == {} do return {}, {}, false
	return st.dynamic_array_view, sampler, true
}

// This frame slot's cascade table address (shadow + shading push constants).
vulkan_shadow_cascade_buffer_addr :: proc(slot: int) -> u64 {
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(VULKAN_SHADOW_STATE.cascade_buffers[slot].device_address)
}


@(private)
vec3_dot :: proc(a, b: mth.Vec3) -> f32 {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

@(private)
vec3_cross :: proc(a, b: mth.Vec3) -> mth.Vec3 {
	return {
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	}
}

@(private)
vec3_normalize :: proc(a: mth.Vec3) -> mth.Vec3 {
	l := math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
	if l <= 1e-8 do return a
	return {a[0] / l, a[1] / l, a[2] / l}
}

@(private)
shadow_light_direction :: proc() -> (d: mth.Vec3, ok: bool) {
	d = SHADOW_LIGHT_DIR
	// Match the shading pass: procedural time-of-day resolves its own sun/moon
	// and ignores authored directional lights; HDRI/hybrid uses the first
	// shadow-casting directional light, then the baked environment sun.
	authored_used := false
	if !BF_GPU_STATE.module.procedural_sky {
		for light in BF_GPU_STATE.module.scene.lights {
			if light.type != .Directional || light.intensity <= 0 || !light.casts_shadow do continue
			// world_direction points where light shines; fit expects surface-to-light.
			d = mth.Vec3{-light.world_direction[0], -light.world_direction[1], -light.world_direction[2]}
			authored_used = true
			break
		}
	}
	if !authored_used {
		if sun := BF_GPU_STATE.module.resolved_sun_dir; sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2] > 1e-6 {
			d = sun
			if BF_GPU_STATE.module.procedural_sky && sun[1] <= 0.02 {
				mod := &BF_GPU_STATE.module
				moon := Core.atmosphere_moon_direction(
					mod.effective_atmosphere, mod.weather_climate, mod.weather.moon_phase)
				// Only fit the cascades to the moon while it is actually above the
				// horizon; a moon below it lights nothing.
				if moon[1] > 0.02 do d = moon
			}
		}
	}
	if d.x * d.x + d.y * d.y + d.z * d.z <= 1e-6 {
		if sun := BF_GPU_STATE.module.environment.sun_direction; sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2] > 1e-6 {
			d = sun
		}
	}
	d = vec3_normalize(d)
	return d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 1e-6
}

@(private)
shadow_make_light_view :: proc(light: mth.Vec3, eye: mth.Vec3) -> mth.Mat4 {
	f := mth.Vec3{-light[0], -light[1], -light[2]}
	up := mth.Vec3{0, 1, 0}
	if math.abs(f[1]) > 0.99 {
		up = mth.Vec3{1, 0, 0}
	}
	s := vec3_normalize(vec3_cross(f, up))
	u := vec3_cross(s, f)

	view: mth.Mat4
	view[0] = s[0]; view[1] = u[0]; view[2] = -f[0]; view[3] = 0
	view[4] = s[1]; view[5] = u[1]; view[6] = -f[1]; view[7] = 0
	view[8] = s[2]; view[9] = u[2]; view[10] = -f[2]; view[11] = 0
	view[12] = -vec3_dot(s, eye)
	view[13] = -vec3_dot(u, eye)
	view[14] = vec3_dot(f, eye)
	view[15] = 1
	return view
}

@(private)
shadow_transform_point :: proc(m: mth.Mat4, p: mth.Vec3) -> mth.Vec3 {
	x := m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]
	y := m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]
	z := m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
	w := m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]
	if math.abs(w) > 1e-8 {
		return {x / w, y / w, z / w}
	}
	return {x, y, z}
}

// Converts positive view-space depth to clip-space z (0..1 for Vulkan).
@(private)
shadow_view_depth_to_ndc :: proc(proj: mth.Mat4, depth: f32) -> f32 {
	z := proj[10] * (-depth) + proj[14]
	w := proj[11] * (-depth) + proj[15]
	if math.abs(w) <= 1e-8 do return 0
	return z / w
}

// Unprojects the eight corners of a camera frustum slice.
@(private)
shadow_slice_corners :: proc(
	camera: ^Gpu_Camera,
	near_depth, far_depth: f32,
) -> [8]mth.Vec3 {
	corners: [8]mth.Vec3
	index := 0
	for plane in 0 ..< 2 {
		depth := plane == 0 ? near_depth : far_depth
		z_ndc := shadow_view_depth_to_ndc(camera.proj_vulkan, depth)
		for yi in 0 ..< 2 {
			for xi in 0 ..< 2 {
				x: f32 = xi == 0 ? -1.0 : 1.0
				y: f32 = yi == 0 ? -1.0 : 1.0
				corners[index] = shadow_transform_point(
					camera.view_proj_vulkan_inv,
					mth.Vec3{x, y, z_ndc},
				)
				index += 1
			}
		}
	}
	return corners
}

// Fits one light-space ortho projection to a camera frustum slice (slice only,
// never scene bounds), snapping centre and extent to whole light-space texels
// so camera translation cannot shimmer cascade edges.
@(private)
shadow_fit_cascade :: proc(
	camera: ^Gpu_Camera,
	light: mth.Vec3,
	near_depth, far_depth, split: f32,
	index: int,
) -> bool {
	corners := shadow_slice_corners(camera, near_depth, far_depth)

	center := mth.Vec3{}
	for corner in corners do center += corner
	center /= f32(len(corners))

	radius: f32 = 0
	for corner in corners {
		d := corner - center
		radius = max(radius, math.sqrt(vec3_dot(d, d)))
	}
	radius = max(radius, 0.5)

	dist := radius * 2.0 + 1.0
	eye := center + light * dist
	view := shadow_make_light_view(light, eye)

	min_x, min_y, min_z: f32 = 1e30, 1e30, 1e30
	max_x, max_y, max_z: f32 = -1e30, -1e30, -1e30
	for corner in corners {
		p := shadow_transform_point(view, corner)
		min_x = min(min_x, p[0]); max_x = max(max_x, p[0])
		min_y = min(min_y, p[1]); max_y = max(max_y, p[1])
		min_z = min(min_z, p[2]); max_z = max(max_z, p[2])
	}

	extent := max(max_x - min_x, max_y - min_y) * 0.5 * 1.05
	extent = max(extent, 0.01)
	map_size := f32(VULKAN_SHADOW_STATE.map_size)
	texel := (extent * 2.0) / map_size
	// Whole-texel extent keeps projected footprint stable across frames.
	extent = math.ceil(extent / texel) * texel
	texel = (extent * 2.0) / map_size

	// Snap the slice's world-space AABB centre on an absolute light-space
	// texel grid. The light view origin follows centre, so the slice's relative
	// light coordinates (center_x/y) are translation-invariant; snapping those
	// quantizes nothing and lets the world texel grid slide continuously under
	// the camera. Anchoring the snap in the fixed light basis makes pure camera
	// translation shift each cascade by whole texels only.
	center_x := (min_x + max_x) * 0.5
	center_y := (min_y + max_y) * 0.5
	f := mth.Vec3{-light[0], -light[1], -light[2]}
	up := mth.Vec3{0, 1, 0}
	if math.abs(f[1]) > 0.99 do up = mth.Vec3{1, 0, 0}
	s := vec3_normalize(vec3_cross(f, up))
	u := vec3_cross(s, f)
	aabb_center := center + s * center_x + u * center_y
	abs_x := vec3_dot(s, aabb_center)
	abs_y := vec3_dot(u, aabb_center)
	snapped_x := math.floor(abs_x / texel + 0.5) * texel
	snapped_y := math.floor(abs_y / texel + 0.5) * texel
	center = aabb_center + s * (snapped_x - abs_x) + u * (snapped_y - abs_y)
	eye = center + light * dist
	view = shadow_make_light_view(light, eye)

	near := -max_z - 1.0
	far := -min_z + 1.0
	if far <= near do far = near + 1.0

	proj := mat4_orthographic(extent * 2.0, 1.0, near, far)

	st := &VULKAN_SHADOW_STATE
	st.light_view_projs[index] = mat4_mul(proj, view)
	st.texel_worlds[index] = texel
	st.extents[index] = extent * 2.0
	st.splits[index] = split
	st.depth_near[index] = near
	st.depth_far[index] = far
	return true
}

@(private)
shadow_bounds_sphere :: proc(lo, hi: mth.Vec3) -> (center: mth.Vec3, radius: f32) {
	center = mth.Vec3{(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5}
	ex := (hi[0] - lo[0]) * 0.5
	ey := (hi[1] - lo[1]) * 0.5
	ez := (hi[2] - lo[2]) * 0.5
	return center, math.sqrt(ex * ex + ey * ey + ez * ez)
}

// Fits one light-space ortho shadow map to a world-space bounding sphere. Used
// by the no-camera fallback and by the cached world-fixed far cascade.
@(private)
shadow_fit_sphere_bounds :: proc(
	center: mth.Vec3,
	radius: f32,
	light: mth.Vec3,
	index: int,
	split: f32,
) -> bool {
	if radius <= 1e-4 do return false
	dist := radius * 2.0
	eye := center + light * dist
	view := shadow_make_light_view(light, eye)
	extent := radius * 1.05
	proj := mat4_orthographic(extent * 2.0, 1.0, dist - extent, dist + extent)

	st := &VULKAN_SHADOW_STATE
	st.light_view_projs[index] = mat4_mul(proj, view)
	st.texel_worlds[index] = (extent * 2.0) / f32(st.map_size)
	st.extents[index] = extent * 2.0
	st.splits[index] = split
	st.depth_near[index] = dist - extent
	st.depth_far[index] = dist + extent
	return true
}

// No-camera fallback: one cascade fitted to renderer world bounds.
@(private)
shadow_fit_scene_bounds :: proc() -> bool {
	if !BF_GPU_STATE.module.scene_bounds_valid do return false
	center, radius := shadow_bounds_sphere(
		BF_GPU_STATE.module.scene_bounds_min,
		BF_GPU_STATE.module.scene_bounds_max,
	)
	if radius <= 1e-4 do return false
	light, ok := shadow_light_direction()
	if !ok do return false

	st := &VULKAN_SHADOW_STATE
	st.cascade_count = 1
	st.light_view_projs = {}
	st.texel_worlds = {}
	st.extents = {}
	st.splits = {}
	st.depth_near = {}
	st.depth_far = {}
	return shadow_fit_sphere_bounds(center, radius, light, 0, 1e6)
}


// Practical split scheme (Blinn-style log/uniform blend, lambda = 0.75).
@(private)
shadow_cascade_splits :: proc(near, far: f32, count: u32) -> [SHADOW_CASCADE_MAX]f32 {
	splits: [SHADOW_CASCADE_MAX]f32
	if count == 0 do return splits
	far_v := far
	if far_v <= near do far_v = near + 1.0
	lambda := f32(0.75)
	for i in 0 ..< count {
		f := f32(i + 1) / f32(count)
		log_split := near * f32(math.pow(f64(far_v / near), f64(f)))
		uniform_split := near + (far_v - near) * f
		splits[i] = lambda * log_split + (1.0 - lambda) * uniform_split
	}
	splits[count - 1] = far_v
	return splits
}

@(private)
SHADOW_FIT_DUMP_READ: bool
@(private)
SHADOW_FIT_DUMP: bool

@(private)
shadow_fit_dump_enabled :: proc() -> bool {
	if !SHADOW_FIT_DUMP_READ {
		SHADOW_FIT_DUMP_READ = true
		SHADOW_FIT_DUMP = len(os.get_env_alloc("BF_GPU_DUMP_SHADOW_FIT", context.temp_allocator)) > 0
	}
	return SHADOW_FIT_DUMP
}

@(private)
shadow_write_cascade_data :: proc(slot: int) -> bool {
	st := &VULKAN_SHADOW_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	mapped := st.cascade_mapped[slot]
	if mapped == nil do return false

	data := cast(^Gpu_Shadow_Cascade_Data)mapped
	data^ = {}
	for i in 0 ..< SHADOW_LAYER_COUNT {
		data.view_proj[i] = st.light_view_projs[i]
	}
	data.split_distance = mth.Vec4{st.splits[0], st.splits[1], st.splits[2], st.splits[3]}
	data.texel_world    = mth.Vec4{st.texel_worlds[0], st.texel_worlds[1], st.texel_worlds[2], st.texel_worlds[3]}
	data.extent         = mth.Vec4{st.extents[0], st.extents[1], st.extents[2], st.extents[3]}
	data.depth_near     = mth.Vec4{st.depth_near[0], st.depth_near[1], st.depth_near[2], st.depth_near[3]}
	data.depth_far      = mth.Vec4{st.depth_far[0], st.depth_far[1], st.depth_far[2], st.depth_far[3]}

	angular_radians := f32(BF_GPU_STATE.module.settings.shadow_light_angular_deg * 3.141592653589793 / 180.0)
	sun_tan := f32(math.tan(f64(angular_radians * 0.5))) * BF_GPU_STATE.module.settings.shadow_softness
	inv_map_size := 1.0 / f32(st.map_size)
	data.params = mth.Vec4{
		f32(st.cascade_count),
		sun_tan,
		BF_GPU_STATE.module.settings.shadow_blend_band,
		16.0 * inv_map_size,
	}
	low_tier: f32 = gpu_low_tier() ? 1.0 : 0.0
	data.params2 = mth.Vec4{inv_map_size, f32(st.map_size), low_tier, st.far_enabled ? 1.0 : 0.0}
	data.far_params = mth.Vec4{
		st.texel_worlds[SHADOW_FAR_LAYER],
		st.extents[SHADOW_FAR_LAYER],
		st.depth_near[SHADOW_FAR_LAYER],
		st.depth_far[SHADOW_FAR_LAYER],
	}
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		st.cascade_buffers[slot].allocation,
		0,
		vk.DeviceSize(vk.WHOLE_SIZE),
	)
	if shadow_fit_dump_enabled() {
		fmt.printfln("[SHADOWFIT] map=%d count=%d far=%d", st.map_size, st.cascade_count, st.far_enabled ? 1 : 0)
		for i in 0 ..< SHADOW_LAYER_COUNT {
			vp := st.light_view_projs[i]
			fmt.printfln(
				"[SHADOWFIT] layer=%d texel=%.9f m=%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f",
				i, st.texel_worlds[i],
				vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7],
				vp[8], vp[9], vp[10], vp[11], vp[12], vp[13], vp[14], vp[15],
			)
		}
	}
	return true
}


@(private)
shadow_transition_map :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	layout: ^vk.ImageLayout,
	target: vk.ImageLayout,
) {
	if layout^ == target do return
	from: vk.ImageLayout = layout^
	if from == .UNDEFINED {
		vulkan_image_barrier(
			cmd, image,
			{.TOP_OF_PIPE}, {},
			{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
			{.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ},
			.UNDEFINED, target, {.DEPTH, .STENCIL},
			layer_count = SHADOW_LAYER_COUNT,
		)
	} else {
		src_stage: vk.PipelineStageFlags2 = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access: vk.AccessFlags2 = {.SHADER_READ}
		dst_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
		dst_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ}
		if target == .SHADER_READ_ONLY_OPTIMAL {
			src_stage = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
			src_access = {.DEPTH_STENCIL_ATTACHMENT_WRITE}
			dst_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
			dst_access = {.SHADER_READ}
		}
		vulkan_image_barrier(
			cmd, image, src_stage, src_access, dst_stage, dst_access,
			from, target, {.DEPTH, .STENCIL}, layer_count = SHADOW_LAYER_COUNT,
		)
	}
	layout^ = target
}

@(private)
shadow_clear_map_layers :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	layout: ^vk.ImageLayout,
	render_views: [SHADOW_LAYER_COUNT]vk.ImageView,
) {
	shadow_transition_map(cmd, image, layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
	map_size := VULKAN_SHADOW_STATE.map_size
	for cascade in 0 ..< SHADOW_LAYER_COUNT {
		depth_attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = render_views[cascade],
			imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
		}
		rendering_info := vk.RenderingInfo {
			sType = .RENDERING_INFO,
			renderArea = vk.Rect2D {
				offset = vk.Offset2D{x = 0, y = 0},
				extent = vk.Extent2D{width = map_size, height = map_size},
			},
			layerCount           = 1,
			colorAttachmentCount = 0,
			pColorAttachments    = nil,
			pDepthAttachment     = &depth_attachment,
			pStencilAttachment   = &depth_attachment,
		}
		vk.CmdBeginRendering(cmd, &rendering_info)
		vk.CmdEndRendering(cmd)
	}
	shadow_transition_map(cmd, image, layout, .SHADER_READ_ONLY_OPTIMAL)
}

// Hashes the scene change sets that can alter the static shadow map. Dynamic
// instances are skipped so a moving character does not invalidate the cached
// static cascades every frame. hash_combine_u64 is a commutative XOR mix, so a
// large update list folds in chunks with the same result as the serial loop.
SHADOW_HASH_PARALLEL_MIN :: 8192
SHADOW_HASH_GRAIN_MIN    :: 512
SHADOW_HASH_CHUNKS       :: 32

@(private)
shadow_update_hash_value :: #force_inline proc(scene: ^Render_Scene, id: Render_Instance_ID) -> (u64, bool) {
	slot := render_instance_index(id)
	if int(slot) < len(scene.instances) {
		instance := scene.instances[slot]
		if .Dynamic in instance.flags do return 0, false
		return u64(instance.entity.ix), true
	}
	return u64(id), true
}

@(private)
Shadow_Update_Hash_Ctx :: struct {
	scene:  ^Render_Scene,
	hashes: ^[SHADOW_HASH_CHUNKS]u64,
	grain:  int,
}

@(private)
shadow_update_hash_chunk :: proc(user: rawptr, begin, end, worker_id: int) {
	_ = worker_id
	ctx := cast(^Shadow_Update_Hash_Ctx) user
	if ctx == nil || ctx.scene == nil do return
	lo := max(begin, 0)
	hi := min(end, len(ctx.scene.updated))
	h := u64(0)
	for i in lo ..< hi {
		if v, ok := shadow_update_hash_value(ctx.scene, ctx.scene.updated[i]); ok {
			h = hash_combine_u64(h, v)
		}
	}
	if ctx.grain > 0 {
		chunk := begin / ctx.grain
		if chunk >= 0 && chunk < SHADOW_HASH_CHUNKS do ctx.hashes[chunk] = h
	}
}

@(private)
shadow_scene_change_hash :: proc(scene: ^Render_Scene, worker_id: int) -> u64 {
	h := u64(0x9E3779B97F4A7C15)
	for id in scene.added {
		h = hash_combine_u64(h, u64(id))
	}
	for removal in scene.removed {
		h = hash_combine_u64(h, u64(removal.entity.ix))
	}
	updated := scene.updated[:]
	if len(updated) >= SHADOW_HASH_PARALLEL_MIN && worker_id >= 0 &&
	   BF_GPU_STATE.module.scheduler != nil &&
	   BF_GPU_STATE.module.scheduler.parallel_for != nil {
		grain := max(SHADOW_HASH_GRAIN_MIN, (len(updated) + SHADOW_HASH_CHUNKS - 1) / SHADOW_HASH_CHUNKS)
		chunk_count := (len(updated) + grain - 1) / grain
		hashes: [SHADOW_HASH_CHUNKS]u64
		ctx := Shadow_Update_Hash_Ctx{scene = scene, hashes = &hashes, grain = grain}
		BF_GPU_STATE.module.scheduler.parallel_for(
			BF_GPU_STATE.module.scheduler,
			0,
			len(updated),
			grain,
			shadow_update_hash_chunk,
			rawptr(&ctx),
			worker_id,
		)
		for i in 0 ..< chunk_count do h ~= hashes[i]
	} else {
		for id in updated {
			if v, ok := shadow_update_hash_value(scene, id); ok {
				h = hash_combine_u64(h, v)
			}
		}
	}
	return h
}

// vulkan_shadow_prepare runs the CPU-only shadow prep (change hash, cascade
// fitting, per-cascade update plan) in Render_Upload so the record pass only
// records commands. worker_id >= 0 lets the update hash use BF_DAG workers.
vulkan_shadow_prepare :: proc(worker_id: int = -1) {
	st := &VULKAN_SHADOW_STATE
	st.prepared_valid = false
	if !st.initialized || st.pipeline == nil do return

	if !st.maps_cleared {
		st.clear_pending = true
		for i in 0 ..< SHADOW_LAYER_COUNT {
			st.cascade_fit_valid[i] = false
			st.static_layer_valid[i] = false
			st.dynamic_layer_valid[i] = false
		}
		st.far_fit_valid = false
		st.have_last_fit = false
		st.have_scene_rev = false
	}

	frame_idx := BF_GPU_STATE.module.frame_ctx.frame_idx
	st.prepared_frame = frame_idx
	st.prepared_valid = true
	st.prepared_skip = true
	st.far_enabled = false
	st.diag_total_cascades = 0
	st.diag_skipped_cascades = 0

	matrix_changed: [SHADOW_LAYER_COUNT]bool
	static_needs: [SHADOW_LAYER_COUNT]bool
	dynamic_needs: [SHADOW_LAYER_COUNT]bool
	fallback_bounds := false
	far_matrix_changed := false
	far_camera_changed := false

	gpu := &BF_GPU_STATE.module.gpu
	camera_index := int(gpu.frame_active_camera)
	scene := &BF_GPU_STATE.module.scene
	terrain_rev := terrain_mesh_shadow_revision()
	change_hash := shadow_scene_change_hash(scene, worker_id)
	scene_changed := !st.have_scene_rev ||
		st.last_scene_live != scene.live_count ||
		st.last_scene_change_hash != change_hash ||
		st.last_scene_terrain != terrain_rev
	if scene_changed {
		st.have_scene_rev = true
		st.last_scene_live = scene.live_count
		st.last_scene_change_hash = change_hash
		st.last_scene_terrain = terrain_rev
	}

	camera_ok := camera_index >= 0 && camera_index < len(gpu.cameras.data)
	if camera_ok {
		camera := &gpu.cameras.data[camera_index]
		near := max(camera.params[0], 0.01)
		far := min(camera.params[1], BF_GPU_STATE.module.settings.shadow_max_distance)
		count := min(
			shadow_cascade_count_for_taps(BF_GPU_STATE.module.settings.shadow_pcf_taps),
			SHADOW_CASCADE_MAX,
		)
		if far <= near || count == 0 {
			st.cascade_count = 0
			st.valid_this_frame = false
			return
		}
		light, light_ok := shadow_light_direction()
		if !light_ok do return
		splits := shadow_cascade_splits(near, far, count)

		eye := [3]f32{camera.eye.x, camera.eye.y, camera.eye.z}
		fwd := mth.Vec3{-camera.view[8], -camera.view[9], -camera.view[10]}
		camera_changed := !st.have_last_fit ||
			abs(eye[0] - st.last_fit_eye[0]) > 1e-4 ||
			abs(eye[1] - st.last_fit_eye[1]) > 1e-4 ||
			abs(eye[2] - st.last_fit_eye[2]) > 1e-4 ||
			vec3_dot(fwd, st.last_fit_forward) < 0.999999 ||
			abs(camera.proj_vulkan[0] - st.last_fit_proj0) > 1e-5 ||
			abs(camera.proj_vulkan[5] - st.last_fit_proj1) > 1e-5 ||
			abs(near - st.last_fit_near) > 1e-5 ||
			abs(far - st.last_fit_far) > 1e-5
		light_changed := !st.have_last_fit || vec3_dot(light, st.last_fit_light) < 0.999999
		dx := eye[0] - st.last_fit_eye[0]
		dy := eye[1] - st.last_fit_eye[1]
		dz := eye[2] - st.last_fit_eye[2]
		teleport := !st.have_last_fit || dx*dx + dy*dy + dz*dz > 144.0 || vec3_dot(fwd, st.last_fit_forward) < 0.94
		reload_all := teleport || light_changed || st.cascade_count != count
		st.cascade_count = count
		st.have_last_fit = true
		st.last_fit_eye = eye
		st.last_fit_forward = fwd
		st.last_fit_proj0 = camera.proj_vulkan[0]
		st.last_fit_proj1 = camera.proj_vulkan[5]
		st.last_fit_near = near
		st.last_fit_far = far
		st.last_fit_light = light

		always_refit := !BF_GPU_STATE.module.settings.static_shadow_cache
		for i in 0 ..< int(count) {
			need_fit := reload_all || !st.cascade_fit_valid[i] || camera_changed || always_refit
			if need_fit {
				slice_near := i == 0 ? near : splits[i - 1]
				slice_far := splits[i]
				if !shadow_fit_cascade(camera, light, slice_near, slice_far, splits[i], i) {
					fallback_bounds = true
					break
				}
				st.cascade_fit_valid[i] = true
				matrix_changed[i] = true
			}
		}
		if fallback_bounds {
			st.cascade_count = 1
			if !shadow_fit_scene_bounds() do return
			matrix_changed[0] = true
		} else {
			for i in int(count) ..< SHADOW_CASCADE_MAX do st.cascade_fit_valid[i] = false
		}

		// Far cascade: the frustum slice just past the last camera cascade,
		// fitted to the camera instead of the world bounds. A large terrain
		// makes world bounds span kilometres, which at 2048² turns far texels
		// into 7 m blobs that no canopy or trunk can cast through. The slice
		// fit snaps centre/extent to whole texels like the camera cascades, so
		// the far shadow map stays world-anchored as the camera moves.
		far_camera_changed = camera_changed
		if !fallback_bounds && st.map_size > SHADOW_MAP_SIZE_LOW {
			far_start := splits[count - 1]
			far_end := max(far_start * 1.5, far_start + 100.0)
			if camera.params[1] > far_start do far_end = min(far_end, camera.params[1])
			need_far := reload_all || !st.far_fit_valid ||
				!st.cascade_fit_valid[SHADOW_FAR_LAYER] || camera_changed
			if need_far {
				if shadow_fit_cascade(camera, light, far_start, far_end, far_start, SHADOW_FAR_LAYER) {
					st.cascade_fit_valid[SHADOW_FAR_LAYER] = true
					st.far_fit_valid = true
					far_matrix_changed = true
				} else {
					st.cascade_fit_valid[SHADOW_FAR_LAYER] = false
					st.far_fit_valid = false
				}
			}
			st.far_enabled = st.far_fit_valid && st.cascade_fit_valid[SHADOW_FAR_LAYER]
		}
	} else {
		st.cascade_count = 1
		if !shadow_fit_scene_bounds() do return
		matrix_changed[0] = true
	}

	count := st.cascade_count
	any_static := false
	any_dynamic := false
	// Calm wind parks the dynamic layers: FoliageWind.glsl returns identity below
	// the wind field threshold, so after one transition refresh the cached maps
	// match the visible pose. Animated casters and scene changes still want the
	// per-frame dynamic refresh.
	wind_active := wind_field_active() && !shadow_wind_calmed()
	wind_changed := !st.have_wind_state || st.last_wind_active != wind_active
	st.have_wind_state = true
	st.last_wind_active = wind_active
	dynamic_wanted := true
	if shadow_calm_gate_enabled() {
		rows := shadow_region_rows_present()
		foliage_rows := rows[SHADOW_REGION_FOLIAGE] || rows[SHADOW_REGION_FROND] ||
			rows[SHADOW_REGION_BRANCH_OPAQUE]
		animated_rows := rows[SHADOW_REGION_ANIMATED] || rows[SHADOW_REGION_ANIMATED_BACK]
		dynamic_wanted = wind_changed || scene_changed ||
			(wind_active && foliage_rows) || animated_rows
	}
	for i in 0 ..< int(count) {
		static_needs[i] = matrix_changed[i] || !st.static_layer_valid[i] || scene_changed
		dyn_period := SHADOW_DYNAMIC_PERIOD[i]
		dyn_due := dyn_period > 0 && (frame_idx % dyn_period) == 0
		dynamic_needs[i] = dyn_period > 0 &&
			(matrix_changed[i] || !st.dynamic_layer_valid[i] || (dyn_due && dynamic_wanted))
		if static_needs[i] do any_static = true
		if dynamic_needs[i] do any_dynamic = true
		if !static_needs[i] && !dynamic_needs[i] do st.diag_skipped_cascades += 1
		st.diag_total_cascades += 1
	}
	if st.far_enabled {
		// The far map holds non-animated casters (static solids and wind foliage).
		// Re-render when its fit changes, the scene changes, or the camera moves
		// (the culling set is camera-frustum based); a still camera keeps it cached.
		far_static := far_matrix_changed || !st.static_layer_valid[SHADOW_FAR_LAYER] ||
			scene_changed || far_camera_changed
		static_needs[SHADOW_FAR_LAYER] = far_static
		dynamic_needs[SHADOW_FAR_LAYER] = false
		if far_static do any_static = true
		if !far_static do st.diag_skipped_cascades += 1
		st.diag_total_cascades += 1
	}

	st.prepared_count = count
	st.prepared_any_static = any_static
	st.prepared_any_dynamic = any_dynamic
	st.prepared_static_needs = static_needs
	st.prepared_dynamic_needs = dynamic_needs
	st.prepared_skip = false
}

// Nested debug label around one shadow region draw so Nsight markers split the
// pass by cascade kind/index and caster region. No-op without debug labels.
@(private)
shadow_region_label_begin :: proc(cmd: vk.CommandBuffer, kind: string, index: u32, region: string) {
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported do return
	name := fmt.tprintf("BF_GPU.Shadow.%s%d.%s", kind, index, region)
	vulkan_diag_begin_frame_label(cmd, strings.clone_to_cstring(name, context.temp_allocator))
}

@(private)
shadow_region_draw :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	class: u32,
	layout: vk.PipelineLayout,
	pc: ^PC_Traditional_Meshlet_Pass,
	kind: string,
	index: u32,
	region: string,
) -> bool {
	shadow_region_label_begin(cmd, kind, index, region)
	ok := indirect_count_record_compact_region(cmd, frame_ctx, class, layout, pc)
	vulkan_diag_end_frame_label(cmd)
	return ok
}

// Which shadow compaction regions have at least one draw-group row.
@(private)
shadow_region_rows_present :: proc() -> [SHADOW_REGION_COUNT]bool {
	rows: [SHADOW_REGION_COUNT]bool
	gpu := &BF_GPU_STATE.module.gpu
	for &row in gpu.draw_groups.table {
		if row.pipeline != u32(PIPELINE_TRADITIONAL) do continue
		sc := row.shadow_class
		back := ((sc >> SHADOW_CULL_SHIFT) & 3) == SHADOW_CULL_BACK
		if (sc & SHADOW_CASTER_CLASS_SOLID) != 0 {
			if (sc & SHADOW_CASTER_CLASS_ALPHA) != 0 {
				rows[back ? SHADOW_REGION_STATIC_BACK : SHADOW_REGION_STATIC] = true
			} else {
				rows[back ? SHADOW_REGION_STATIC_OPAQUE_BACK : SHADOW_REGION_STATIC_OPAQUE] = true
			}
		} else if (sc & SHADOW_CASTER_CLASS_FROND) != 0 {
			rows[SHADOW_REGION_FROND] = true
		} else if (sc & SHADOW_CASTER_CLASS_BRANCH) != 0 &&
		          (sc & (SHADOW_CASTER_CLASS_LEAF | SHADOW_CASTER_CLASS_ALPHA)) == 0 {
			// Opaque bark/branch/trunk/root slots: solid-pipeline dynamic region;
			// mirrors ShadowCompaction.comp's dynamicCull bit 2.
			if shadow_branch_solid_enabled() {
				rows[SHADOW_REGION_BRANCH_OPAQUE] = true
			} else {
				rows[SHADOW_REGION_FOLIAGE] = true
			}
		} else if (sc & (SHADOW_CASTER_CLASS_LEAF | SHADOW_CASTER_CLASS_BRANCH)) != 0 {
			rows[SHADOW_REGION_FOLIAGE] = true
		} else if (sc & SHADOW_CASTER_CLASS_ANIMATED) != 0 {
			rows[back ? SHADOW_REGION_ANIMATED_BACK : SHADOW_REGION_ANIMATED] = true
		}
	}
	return rows
}

// True when the shading passes must sample the dynamic shadow map. Defaults to
// whether any dynamic caster class has draw-group rows; BF_GPU_SHADOW_DYNAMIC_SKIP
// overrides it for A/B runs (0 = always sample, 1 = always skip).
@(private)
SHADOW_DYNAMIC_SKIP_ENV_READ: bool
@(private)
SHADOW_DYNAMIC_SKIP_ENV: i32

@(private)
shadow_dynamic_skip_override :: proc() -> i32 {
	if !SHADOW_DYNAMIC_SKIP_ENV_READ {
		SHADOW_DYNAMIC_SKIP_ENV_READ = true
		SHADOW_DYNAMIC_SKIP_ENV = -1
		if env := os.get_env_alloc("BF_GPU_SHADOW_DYNAMIC_SKIP", context.temp_allocator); len(env) > 0 {
			switch env {
			case "0", "off", "false": SHADOW_DYNAMIC_SKIP_ENV = 0
			case "1", "on", "true":   SHADOW_DYNAMIC_SKIP_ENV = 1
			}
		}
	}
	return SHADOW_DYNAMIC_SKIP_ENV
}

shadow_has_dynamic_map_samples :: proc() -> bool {
	switch shadow_dynamic_skip_override() {
	case 0: return true
	case 1: return false
	}
	rows := shadow_region_rows_present()
	return rows[SHADOW_REGION_FOLIAGE] || rows[SHADOW_REGION_FROND] ||
		rows[SHADOW_REGION_BRANCH_OPAQUE] ||
		rows[SHADOW_REGION_ANIMATED] || rows[SHADOW_REGION_ANIMATED_BACK]
}

// Binds the region pipeline and records one per-layer shadow compact region.
@(private)
shadow_layer_region_draw :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	pipe: vk.Pipeline,
	layer: u32,
	region: u32,
	layout: vk.PipelineLayout,
	pc: ^PC_Traditional_Meshlet_Pass,
	kind: string,
	label: string,
) -> bool {
	if pipe == {} do return false
	vulkan_cmd_bind_graphics(cmd, pipe)
	shadow_region_label_begin(cmd, kind, layer, label)
	ok := indirect_count_record_shadow_region(cmd, frame_ctx, layer, region, layout, pc)
	vulkan_diag_end_frame_label(cmd)
	return ok
}

// True when a draw-group row of this caster class carries the cull-back bucket.
// Lets the record path skip the extra region draw when no caster qualifies.
@(private)
shadow_cull_back_class_has_rows :: proc(caster_bit: u32) -> bool {
	gpu := &BF_GPU_STATE.module.gpu
	for &row in gpu.draw_groups.table {
		if row.pipeline != u32(PIPELINE_TRADITIONAL) do continue
		if (row.shadow_class & caster_bit) == 0 do continue
		if (row.shadow_class & SHADOW_CULL_MASK) == (SHADOW_CULL_BACK << SHADOW_CULL_SHIFT) do return true
	}
	return false
}

// Must run inside the frame command buffer, after culling wrote indirect counts
// and before the traditional shading pass reads the maps.
vulkan_shadow_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	st := &VULKAN_SHADOW_STATE
	if !st.initialized || st.pipeline == nil do return false
	if cmd_buffer == {} || frame_ctx == nil do return false
	st.diag_static_updates = 0
	st.diag_dynamic_updates = 0

	if !st.prepared_valid || st.prepared_frame != frame_ctx.frame_idx ||
	   view_panes_frame_count() > 0 {
		// Split-view panes patch frame_active_camera per pane, so each pane's
		// shadow pass refits inline; single-view uses the Render_Upload plan.
		vulkan_shadow_prepare(-1)
	}

	// First-frame GPU clear stays here; prepare only marked it and reset the
	// CPU-side cache flags.
	if st.clear_pending {
		shadow_clear_map_layers(cmd_buffer, st.image, &st.static_layout, st.render_views)
		shadow_clear_map_layers(cmd_buffer, st.dynamic_image, &st.dynamic_layout, st.dynamic_render_views)
		st.maps_cleared = true
		st.clear_pending = false
	}

	if !st.prepared_valid || st.prepared_skip do return false

	count := st.prepared_count
	any_static := st.prepared_any_static
	any_dynamic := st.prepared_any_dynamic
	static_needs := st.prepared_static_needs
	dynamic_needs := st.prepared_dynamic_needs

	pipeline, layout := vulkan_pipeline_vk(st.pipeline)
	if pipeline == {} || layout == {} do return false
	static_pipe: vk.Pipeline = {}
	if st.pipeline_static != nil {
		static_pipe, _ = vulkan_pipeline_vk(st.pipeline_static)
	}
	if static_pipe == {} do static_pipe = pipeline
	back_pipe: vk.Pipeline = {}
	if st.pipeline_back != nil {
		back_pipe, _ = vulkan_pipeline_vk(st.pipeline_back)
	}
	if back_pipe == {} do back_pipe = pipeline
	static_back_pipe: vk.Pipeline = {}
	if st.pipeline_static_back != nil {
		static_back_pipe, _ = vulkan_pipeline_vk(st.pipeline_static_back)
	}
	if static_back_pipe == {} do static_back_pipe = static_pipe
	static_alpha_pipe: vk.Pipeline = {}
	if st.pipeline_static_alpha != nil {
		static_alpha_pipe, _ = vulkan_pipeline_vk(st.pipeline_static_alpha)
	}
	if static_alpha_pipe == {} do static_alpha_pipe = static_pipe
	static_alpha_back_pipe: vk.Pipeline = {}
	if st.pipeline_static_alpha_back != nil {
		static_alpha_back_pipe, _ = vulkan_pipeline_vk(st.pipeline_static_alpha_back)
	}
	if static_alpha_back_pipe == {} do static_alpha_back_pipe = static_back_pipe
	solid_pipe: vk.Pipeline = {}
	if st.pipeline_solid_static != nil {
		solid_pipe, _ = vulkan_pipeline_vk(st.pipeline_solid_static)
	}
	solid_back_pipe: vk.Pipeline = {}
	if st.pipeline_solid_static_back != nil {
		solid_back_pipe, _ = vulkan_pipeline_vk(st.pipeline_solid_static_back)
	}
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return false
	if !shadow_write_cascade_data(fid) do return false


	map_size := st.map_size
	viewport := vk.Viewport {
		x        = 0.0,
		y        = 0.0,
		width    = f32(map_size),
		height   = f32(map_size),
		minDepth = 0.0,
		maxDepth = 1.0,
	}
	scissor := vk.Rect2D {
		offset = vk.Offset2D{x = 0, y = 0},
		extent = vk.Extent2D{width = map_size, height = map_size},
	}
	compaction_active := indirect_count_compaction_active(frame_ctx)
	shadow_compact := indirect_count_shadow_compaction_active(frame_ctx) && solid_pipe != {} && solid_back_pipe != {}
	present: [SHADOW_REGION_COUNT]bool
	if shadow_compact do present = shadow_region_rows_present()
	has_static_back := compaction_active && !shadow_compact && shadow_cull_back_class_has_rows(SHADOW_CASTER_CLASS_SOLID)
	has_animated_back := compaction_active && !shadow_compact && shadow_cull_back_class_has_rows(SHADOW_CASTER_CLASS_ANIMATED)
	recorded := false

	if any_static {
		shadow_transition_map(cmd_buffer, st.image, &st.static_layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
	}
	if any_dynamic {
		shadow_transition_map(cmd_buffer, st.dynamic_image, &st.dynamic_layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
	}
	if any_static || any_dynamic {
		if !compaction_active {
			fallback_pipe, _ := vulkan_pipeline_vk(traditional_pick(st.pipeline, st.pipeline_static))
			if fallback_pipe == {} do fallback_pipe = pipeline
			vulkan_cmd_bind_graphics(cmd_buffer, fallback_pipe)
		}
		vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)
		vk.CmdSetViewport(cmd_buffer, 0, 1, &viewport)
		vk.CmdSetScissor(cmd_buffer, 0, 1, &scissor)
		if ib := traditional_index_buffer(); ib != {} {
			vk.CmdBindIndexBuffer(cmd_buffer, ib, 0, .UINT32)
		}
	}

	if any_static {
		for layer in 0 ..< SHADOW_LAYER_COUNT {
			if layer == SHADOW_FAR_LAYER {
				if !static_needs[layer] do continue
			} else {
				if layer >= int(count) || !static_needs[layer] do continue
			}
			depth_attachment := vk.RenderingAttachmentInfo {
				sType       = .RENDERING_ATTACHMENT_INFO,
				imageView   = st.render_views[layer],
				imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				loadOp      = .CLEAR,
				storeOp     = .STORE,
				clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
			}
			rendering_info := vk.RenderingInfo {
				sType = .RENDERING_INFO,
				renderArea = vk.Rect2D {
					offset = vk.Offset2D{x = 0, y = 0},
					extent = vk.Extent2D{width = map_size, height = map_size},
				},
				layerCount           = 1,
				colorAttachmentCount = 0,
				pColorAttachments    = nil,
				pDepthAttachment     = &depth_attachment,
				pStencilAttachment   = &depth_attachment,
			}
			vk.CmdBeginRendering(cmd_buffer, &rendering_info)
			texel := st.texel_worlds[layer]
			depth_range := max(st.depth_far[layer] - st.depth_near[layer], 1e-4)
			vk.CmdSetDepthBias(cmd_buffer, 2.0 * texel / depth_range, 0.0, 1.0)
			pc := PC_Traditional_Meshlet_Pass {
				frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
				render_mode                      = TR_MODE_SHADOW,
				shadow_cascade_index             = u32(layer),
				override_entity                  = INVALID_INDEX,
				shadow_alpha_lod                 = shadow_alpha_lod_bias(),
				foliage_wind_plant_buffer_addr   = vulkan_foliage_wind_plant_addr(frame_ctx),
			}
			if shadow_compact {
				layer_u := u32(layer)
				if present[SHADOW_REGION_STATIC] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, static_alpha_pipe, layer_u, SHADOW_REGION_STATIC, layout, &pc, "Static", "Static") do recorded = true
				}
				if present[SHADOW_REGION_STATIC_BACK] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, static_alpha_back_pipe, layer_u, SHADOW_REGION_STATIC_BACK, layout, &pc, "Static", "StaticBack") do recorded = true
				}
				if present[SHADOW_REGION_STATIC_OPAQUE] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, solid_pipe, layer_u, SHADOW_REGION_STATIC_OPAQUE, layout, &pc, "Static", "StaticOpaque") do recorded = true
				}
				if present[SHADOW_REGION_STATIC_OPAQUE_BACK] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, solid_back_pipe, layer_u, SHADOW_REGION_STATIC_OPAQUE_BACK, layout, &pc, "Static", "StaticOpaqueBack") do recorded = true
				}
				if layer == SHADOW_FAR_LAYER {
					// The far layer is cached and static-only, but canopy shadows must
					// still reach beyond the last camera cascade. Wind foliage and fronds
					// are unskinned, so they draw with the same static-vertex pipeline.
					if present[SHADOW_REGION_FOLIAGE] {
						if shadow_layer_region_draw(cmd_buffer, frame_ctx, static_alpha_pipe, layer_u, SHADOW_REGION_FOLIAGE, layout, &pc, "Static", "Foliage") do recorded = true
					}
					if present[SHADOW_REGION_FROND] {
						if shadow_layer_region_draw(cmd_buffer, frame_ctx, static_alpha_pipe, layer_u, SHADOW_REGION_FROND, layout, &pc, "Static", "Frond") do recorded = true
					}
					if present[SHADOW_REGION_BRANCH_OPAQUE] {
						if shadow_layer_region_draw(cmd_buffer, frame_ctx, solid_pipe, layer_u, SHADOW_REGION_BRANCH_OPAQUE, layout, &pc, "Static", "BranchOpaque") do recorded = true
					}
				}
			} else if compaction_active {
				vulkan_cmd_bind_graphics(cmd_buffer, static_alpha_pipe)
				if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_STATIC, layout, &pc, "Static", u32(layer), "Static") {
					recorded = true
				}
				if layer == SHADOW_FAR_LAYER {
					if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_FOLIAGE, layout, &pc, "Static", u32(layer), "Foliage") {
						recorded = true
					}
					if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_FROND, layout, &pc, "Static", u32(layer), "Frond") {
						recorded = true
					}
				}
				if has_static_back {
					vulkan_cmd_bind_graphics(cmd_buffer, static_alpha_back_pipe)
					if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_STATIC_BACK, layout, &pc, "Static", u32(layer), "StaticBack") {
						recorded = true
					}
				}
			} else if indirect_count_record_traditional(cmd_buffer, frame_ctx, TR_DRAW_CLASS_ALL, layout, &pc) {
				recorded = true
			}
			vk.CmdEndRendering(cmd_buffer)
			st.static_layer_valid[layer] = true
			st.diag_static_updates += 1
		}
	}

	if any_dynamic {
		for i in 0 ..< int(count) {
			if !dynamic_needs[i] do continue
			depth_attachment := vk.RenderingAttachmentInfo {
				sType       = .RENDERING_ATTACHMENT_INFO,
				imageView   = st.dynamic_render_views[i],
				imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				loadOp      = .CLEAR,
				storeOp     = .STORE,
				clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
			}
			rendering_info := vk.RenderingInfo {
				sType = .RENDERING_INFO,
				renderArea = vk.Rect2D {
					offset = vk.Offset2D{x = 0, y = 0},
					extent = vk.Extent2D{width = map_size, height = map_size},
				},
				layerCount           = 1,
				colorAttachmentCount = 0,
				pColorAttachments    = nil,
				pDepthAttachment     = &depth_attachment,
				pStencilAttachment   = &depth_attachment,
			}
			vk.CmdBeginRendering(cmd_buffer, &rendering_info)
			texel := st.texel_worlds[i]
			depth_range := max(st.depth_far[i] - st.depth_near[i], 1e-4)
			vk.CmdSetDepthBias(cmd_buffer, 2.0 * texel / depth_range, 0.0, 1.0)
			pc := PC_Traditional_Meshlet_Pass {
				frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
				render_mode                      = TR_MODE_SHADOW,
				shadow_cascade_index             = u32(i),
				override_entity                  = INVALID_INDEX,
				shadow_alpha_lod                 = shadow_alpha_lod_bias(),
				foliage_wind_plant_buffer_addr   = vulkan_foliage_wind_plant_addr(frame_ctx),
			}
			if shadow_compact {
				i_u := u32(i)
				if present[SHADOW_REGION_FOLIAGE] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, static_alpha_pipe, i_u, SHADOW_REGION_FOLIAGE, layout, &pc, "Dynamic", "Foliage") do recorded = true
				}
				if present[SHADOW_REGION_BRANCH_OPAQUE] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, solid_pipe, i_u, SHADOW_REGION_BRANCH_OPAQUE, layout, &pc, "Dynamic", "BranchOpaque") do recorded = true
				}
				if present[SHADOW_REGION_FROND] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, static_alpha_pipe, i_u, SHADOW_REGION_FROND, layout, &pc, "Dynamic", "Frond") do recorded = true
				}
				if present[SHADOW_REGION_ANIMATED] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, pipeline, i_u, SHADOW_REGION_ANIMATED, layout, &pc, "Dynamic", "Animated") do recorded = true
				}
				if present[SHADOW_REGION_ANIMATED_BACK] {
					if shadow_layer_region_draw(cmd_buffer, frame_ctx, back_pipe, i_u, SHADOW_REGION_ANIMATED_BACK, layout, &pc, "Dynamic", "AnimatedBack") do recorded = true
				}
			} else if compaction_active {
				// Every camera cascade draws every dynamic class so a caster crossing a
				// cascade split never loses its shadow; each layer keeps its own cached
				// map and refreshes per the frame's dynamic plan. Wind foliage is
				// unskinned, so its classes use the static-vertex pipeline.
				vulkan_cmd_bind_graphics(cmd_buffer, static_alpha_pipe)
				if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_FOLIAGE, layout, &pc, "Dynamic", u32(i), "Foliage") {
					recorded = true
				}
				if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_FROND, layout, &pc, "Dynamic", u32(i), "Frond") {
					recorded = true
				}
				vulkan_cmd_bind_graphics(cmd_buffer, pipeline)
				if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_ANIMATED, layout, &pc, "Dynamic", u32(i), "Animated") {
					recorded = true
				}
				if has_animated_back {
					vulkan_cmd_bind_graphics(cmd_buffer, back_pipe)
					if shadow_region_draw(cmd_buffer, frame_ctx, COMPACT_CLASS_SHADOW_ANIMATED_BACK, layout, &pc, "Dynamic", u32(i), "AnimatedBack") {
						recorded = true
					}
				}
			} else if indirect_count_record_traditional(cmd_buffer, frame_ctx, TR_DRAW_CLASS_ALL, layout, &pc) {
				// No compaction: draw the whole resident list so foliage still casts
				// through the wind displacement. Static casters duplicate harmlessly
				// (the receiver takes the nearer of the two maps).
				recorded = true
			}
			vk.CmdEndRendering(cmd_buffer)
			st.dynamic_layer_valid[i] = true
			st.diag_dynamic_updates += 1
		}
		shadow_transition_map(cmd_buffer, st.dynamic_image, &st.dynamic_layout, .SHADER_READ_ONLY_OPTIMAL)
	}

	// Terrain casters use a separate shadow pipeline. Reopen each updated static
	// layer with LOAD so the terrain pipeline is bound once for all cascades.
	if any_static {
		for layer in 0 ..< SHADOW_LAYER_COUNT {
			if layer == SHADOW_FAR_LAYER {
				if !static_needs[layer] do continue
			} else {
				if layer >= int(count) || !static_needs[layer] do continue
			}
			depth_attachment := vk.RenderingAttachmentInfo {
				sType       = .RENDERING_ATTACHMENT_INFO,
				imageView   = st.render_views[layer],
				imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				loadOp      = .LOAD,
				storeOp     = .STORE,
			}
			rendering_info := vk.RenderingInfo {
				sType = .RENDERING_INFO,
				renderArea = vk.Rect2D {
					offset = vk.Offset2D{x = 0, y = 0},
					extent = vk.Extent2D{width = map_size, height = map_size},
				},
				layerCount           = 1,
				colorAttachmentCount = 0,
				pColorAttachments    = nil,
				pDepthAttachment     = &depth_attachment,
				pStencilAttachment   = &depth_attachment,
			}
			vk.CmdBeginRendering(cmd_buffer, &rendering_info)
			if terrain_mesh_record_shadow(cmd_buffer, st.light_view_projs[layer]) {
				recorded = true
			}
			vk.CmdEndRendering(cmd_buffer)
		}
		shadow_transition_map(cmd_buffer, st.image, &st.static_layout, .SHADER_READ_ONLY_OPTIMAL)
	}

	st.valid_this_frame = st.maps_cleared
	return recorded || st.valid_this_frame
}
