// BF_GPU/tests_culling.odin
//
// CPU-only tests for the pure hierarchy / LOD helpers. The GPU chain is
// validated by the diagnostics counters and the capture gate; these tests
// pin the deterministic decisions the shaders mirror.

package BF_GPU

import "core:testing"
import "core:math"
import "core:mem"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"
import ECS "../BF_ECS"

@(test)
mat4_inverse_round_trips :: proc(t: ^testing.T) {
	// The Forward+ tile frustum unprojects with viewProjVulkanInv, so a wrong
	// inverse would mis-tile every light. Check M * M^-1 == I on an affine
	// matrix with non-uniform scale and a translation.
	m := mth.Mat4 {
		 2, 0, 0, 0,
		 0, 3, 0, 0,
		 0, 0, 0.5, 0,
		 5, 6, 7, 1,
	}
	inv, ok := mat4_inverse(m)
	testing.expect(t, ok)
	product := mat4_mul(m, inv)
	identity := mth.MAT4_IDENTITY
	for i in 0 ..< 16 {
		testing.expectf(t, math.abs(product[i] - identity[i]) < 1e-4, "product[%d] = %v", i, product[i])
	}

	// A singular matrix must report failure rather than return garbage.
	_, singular_ok := mat4_inverse(mth.Mat4{})
	testing.expect(t, !singular_ok)
}

@(test)
light_ref_pack_round_trips_type_and_index :: proc(t: ^testing.T) {
	types := []ECS.Light_Type{.Directional, .Point, .Spot}
	indices := []u32{0, 1, 31, 1024, GPU_LIGHT_REF_INDEX_MASK}
	for type in types {
		for index in indices {
			ref := gpu_light_ref_pack(type, index)
			testing.expect_value(t, gpu_light_ref_index(ref), index)
			testing.expect_value(t, u32(ref) >> GPU_LIGHT_REF_TYPE_SHIFT, u32(type))
		}
	}
}

@(test)
light_ref_pack_masks_overflowing_index :: proc(t: ^testing.T) {
	// Bits above the 30-bit index field are dropped, so an index that spills
	// into the type field can never corrupt the packed type.
	ref := gpu_light_ref_pack(.Spot, GPU_LIGHT_REF_INDEX_MASK + 5)
	testing.expect_value(t, gpu_light_ref_index(ref), u32(4))
	testing.expect_value(t, u32(ref) >> GPU_LIGHT_REF_TYPE_SHIFT, u32(ECS.Light_Type.Spot))
}

@(test)
culling_reset_count_covers_every_indirect_command_slot :: proc(t: ^testing.T) {
	// The reset pass clears instanceCount on each slot. It must be bounded by
	// the resident command-table rows (and the multi-cell claim table), never by
	// the live instance count: a scene with one instance and many (mesh, lod)
	// commands would otherwise leave most slots unreset, and their instanceCount
	// would grow every frame.
	gpu: GPU_Scene
	defer delete(gpu.draw_groups.table)
	for _ in 0 ..< 304 do append(&gpu.draw_groups.table, Gpu_Draw_Group{})
	gpu.frame_indirect_cmd_count = 1 // one live instance
	gpu.frame_instance_slots = 0

	testing.expect_value(t, culling_reset_dispatch_count(&gpu), u32(304))

	// The reset also clears the multi-cell claim table, so the larger of the two
	// bounds wins.
	gpu.frame_instance_slots = 400
	testing.expect_value(t, culling_reset_dispatch_count(&gpu), u32(400))

	// An empty command list still needs one thread to publish the zero draw count.
	clear(&gpu.draw_groups.table)
	gpu.frame_instance_slots = 0
	testing.expect_value(t, culling_reset_dispatch_count(&gpu), u32(1))
}

@(test)
frame_scalar_state_tiles_the_screen_and_publishes_lights :: proc(t: ^testing.T) {
	state: Frame_Context_State
	settings: GPU_Runtime_Settings
	update_frame_scalar_state(&state, &settings, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1920, 1080, 1, 2, 3, 0.1, 500.0)

	fc := &state.frame_ctx
	testing.expect_value(t, fc.tile_size, FORWARD_PLUS_TILE_SIZE)
	testing.expect_value(t, fc.cluster_slice_count, FORWARD_PLUS_CLUSTER_SLICES)
	testing.expect_value(t, fc.cluster_near, f32(0.1))
	testing.expect_value(t, fc.cluster_far, f32(500.0))
	testing.expect_value(t, fc.tile_count_x, u32(120)) // ceil(1920 / 16)
	testing.expect_value(t, fc.tile_count_y, u32(68))  // ceil(1080 / 16)
	testing.expect_value(t, fc.direction_light_count, u32(1))
	testing.expect_value(t, fc.active_direction_light_count, u32(1))
	testing.expect_value(t, fc.point_light_count, u32(2))
	testing.expect_value(t, fc.spot_light_count, u32(3))
	testing.expect_value(t, fc.enable_forward_plus_directional_lights, u32(1))
	testing.expect_value(t, fc.enable_forward_plus_point_lights, u32(1))
	testing.expect_value(t, fc.enable_forward_plus_spot_lights, u32(1))

	// A single-pixel viewport still owns one tile on each axis.
	update_frame_scalar_state(&state, &settings, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0.1, 500.0)
	testing.expect_value(t, fc.tile_count_x, u32(1))
	testing.expect_value(t, fc.tile_count_y, u32(1))
	testing.expect_value(t, fc.enable_forward_plus_point_lights, u32(0))
	testing.expect_value(t, fc.enable_forward_plus_spot_lights, u32(0))
}

@(test)
clustered_light_grid_and_pools_size_consistently :: proc(t: ^testing.T) {
	// Every consumer of the cluster grid must agree on its size: the upload
	// pass reserves the pools with forward_plus_cluster_count, the culling
	// dispatch divides the same value by the workgroup size, and the shader
	// derives its logical list capacity from it.
	testing.expect_value(t, size_of(Gpu_Cluster_Light_Range), 20) // mirrors Light.glsl
	testing.expect_value(t, forward_plus_cluster_count(120, 68, FORWARD_PLUS_CLUSTER_SLICES), u32(120*68*16))

	// A zero slice count still produces a valid grid instead of a zero-sized
	// buffer or a divide-by-zero dispatch.
	testing.expect_value(t, forward_plus_cluster_count(120, 68, 0), u32(120*68))

	clusters := forward_plus_cluster_count(120, 68, FORWARD_PLUS_CLUSTER_SLICES)
	point_pool := clusters * FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR
	spot_pool := clusters * FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR
	// The pools must hold more than one index per cluster, otherwise the
	// global-list design would be no better than the old per-tile cap.
	testing.expect(t, point_pool > clusters)
	testing.expect(t, spot_pool > clusters)
}

@(test)
forward_plus_light_budget_clamps_dense_scenes :: proc(t: ^testing.T) {
	// Sparse scenes keep the historical factor; dense scenes grow the pool up to
	// the ceiling, and every cluster is clamped to the same budget the host sizes
	// the buffer with.
	testing.expect_value(t, forward_plus_cluster_light_budget(
		0, FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR, FORWARD_PLUS_CLUSTER_POINT_LIST_MAX,
	), FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR)
	testing.expect_value(t, forward_plus_cluster_light_budget(
		20, FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR, FORWARD_PLUS_CLUSTER_POINT_LIST_MAX,
	), u32(20))
	testing.expect_value(t, forward_plus_cluster_light_budget(
		96, FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR, FORWARD_PLUS_CLUSTER_POINT_LIST_MAX,
	), FORWARD_PLUS_CLUSTER_POINT_LIST_MAX)
	testing.expect(t, FORWARD_PLUS_CLUSTER_POINT_LIST_MAX >= FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR)
	testing.expect(t, FORWARD_PLUS_CLUSTER_SPOT_LIST_MAX >= FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR)
}

@(test)
lod_select_from_screen_error_prefers_error_budget :: proc(t: ^testing.T) {
	// Cooked target_error is meshopt's relative deviation (fraction of extent).
	errors := []f32{0.0, 0.01, 0.03, 0.06}

	// 100 px: LOD 1's 1% deviation is 1 px and fits the 2 px budget; LOD 2 is 3 px.
	testing.expect_value(t, lod_select_from_screen_error(errors, 100.0, 10.0, 0.0, 4), u32(1))

	// lod_bias = 1 halves the allowed error to 1 px; LOD 1 (1 px) still fits
	// exactly, so the selector stops there instead of dropping to the base LOD.
	testing.expect_value(t, lod_select_from_screen_error(errors, 100.0, 10.0, 1.0, 4), u32(1))

	// A small footprint admits the coarsest level: 16 px * 6% < 2 px.
	testing.expect_value(t, lod_select_from_screen_error(errors, 16.0, 10.0, 0.0, 4), u32(3))
}

@(test)
lod_select_from_screen_error_falls_back_without_cooked_error :: proc(t: ^testing.T) {
	errors := []f32{0.0, 0.0, 0.0, 0.0}
	sizes := []f32{64.0, 200.0, 300.0, 600.0}
	for size in sizes {
		expected := lod_select_from_screen_size(size, 0.0, 4)
		got := lod_select_from_screen_error(errors, size, 1.0, 0.0, 4)
		testing.expect_value(t, got, expected)
	}
}

@(test)
lod_select_from_screen_error_guards_degenerate_inputs :: proc(t: ^testing.T) {
	errors := []f32{0.0, 0.1, 0.2, 0.3}
	testing.expect_value(t, lod_select_from_screen_error(errors, 100.0, 0.0, 0.0, 4), u32(0))
	testing.expect_value(t, lod_select_from_screen_error(errors, 0.0, 1.0, 0.0, 4), u32(0))
	testing.expect_value(t, lod_select_from_screen_error(errors, 100000.0, 1.0, 0.0, 4), u32(0))
}

@(test)
lod_transition_fade_widens_over_the_band :: proc(t: ^testing.T) {
	// switch at 100 px, 15% band -> [100, 115] px. Outside the band the coarse
	// level is not emitted, so the fade is zero on both sides.
	testing.expect_value(t, lod_transition_fade(120.0, 100.0, 0.15), u32(0))
	testing.expect_value(t, lod_transition_fade(115.0, 100.0, 0.15), u32(0))
	testing.expect_value(t, lod_transition_fade(100.0, 100.0, 0.15), u32(0))
	testing.expect_value(t, lod_transition_fade(90.0, 100.0, 0.15), u32(0))

	// Halfway through the band quantizes to half coverage (+0.5 rounding).
	testing.expect_value(t, lod_transition_fade(107.5, 100.0, 0.15), u32(128))

	// The weight grows monotonically as the surface shrinks toward the switch.
	a := lod_transition_fade(114.0, 100.0, 0.15)
	b := lod_transition_fade(112.0, 100.0, 0.15)
	c := lod_transition_fade(105.0, 100.0, 0.15)
	// 105 px is two thirds of the way into the band: 0.6667 * 255 -> 170.
	testing.expect(t, a < b && b < c)
	testing.expect_value(t, c, u32(170))
}

// asset_lod_proxy_mode is the CPU mirror of Culling.glsl::BfProxyMode. The mesh
// suppress (GPU) and the proxy fill (CPU) must agree on the same thresholds, or
// a model would either vanish (mesh skipped, no proxy) or draw twice.
@(test)
asset_lod_proxy_mode_matches_distance_and_pin_semantics :: proc(t: ^testing.T) {
	// No pin, no thresholds: always the mesh.
	alloc := Gpu_Model_Allocation{}
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 1_000.0), u32(0))

	// Billboard at 50 m, imposter at 100 m. Thresholds are inclusive and the
	// imposter wins once both are exceeded.
	alloc.billboard_distance = 50.0
	alloc.imposter_distance = 100.0
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 49.9), u32(0))
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 50.0), u32(1))
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 99.9), u32(1))
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 100.0), u32(2))

	// A pinned mode wins over any distance threshold (editor preview).
	alloc.proxy_mode = 1
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 0.0), u32(1))
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 1_000.0), u32(1))
	alloc.proxy_mode = 2
	testing.expect_value(t, asset_lod_proxy_mode(alloc, 0.0), u32(2))
}

@(test)
culling_stats_from_gpu_preserves_rejection_split :: proc(t: ^testing.T) {
	stats: Culling_Stats
	gpu := Culling_Gpu_Stats {
		chunk_candidates       = 10,
		chunk_visible          = 6,
		chunk_frustum_culled   = 3,
		chunk_occlusion_culled = 1,
		model_candidates       = 20,
		model_visible          = 12,
		model_frustum_culled   = 5,
		model_occlusion_culled = 3,
		mesh_candidates        = 40,
		mesh_visible           = 30,
		mesh_frustum_culled    = 6,
		mesh_occlusion_culled  = 4,
	}
	culling_stats_from_gpu(&stats, gpu)

	testing.expect_value(t, stats.chunk_culled, u32(4))
	testing.expect_value(t, stats.chunk_hiz_culled, u32(1))
	testing.expect_value(t, stats.model_culled, u32(8))
	testing.expect_value(t, stats.model_hiz_culled, u32(3))
	testing.expect_value(t, stats.mesh_culled, u32(10))
	testing.expect_value(t, stats.mesh_hiz_culled, u32(4))
	testing.expect(t, !stats.meshlet_active)
}

@(test)
culling_stats_from_gpu_reports_meshlet_and_lod_levels :: proc(t: ^testing.T) {
	stats: Culling_Stats
	gpu := Culling_Gpu_Stats {
		meshlet_candidates       = 12,
		meshlet_visible          = 7,
		meshlet_frustum_culled   = 3,
		meshlet_occlusion_culled = 2,
		lod_selected             = {5, 3, 2, 1},
	}
	culling_stats_from_gpu(&stats, gpu)

	testing.expect(t, stats.meshlet_active)
	testing.expect_value(t, stats.meshlet_candidates, u32(12))
	testing.expect_value(t, stats.meshlet_visible, u32(7))
	testing.expect_value(t, stats.meshlet_culled, u32(5))
	testing.expect_value(t, stats.meshlet_hiz_culled, u32(2))
	testing.expect_value(t, stats.lod_selected, [LOD_BUCKET_COUNT]u32{5, 3, 2, 1})
}

// Mirrors the MortonSort tie-break: equal keys order by dense index so the
// chunk set is deterministic across runs and Morton on/off A/Bs.
@(private)
morton_key_before :: #force_inline proc(ka, va, kb, vb: u32) -> bool {
	if ka != kb do return ka < kb
	return va < vb
}

@(test)
morton_key_order_is_stable_across_equal_keys :: proc(t: ^testing.T) {
	for a in u32(0) ..< 8 {
		for b in u32(0) ..< 8 {
			testing.expect_value(t, morton_key_before(7, a, 7, b), a < b)
		}
	}
	testing.expect(t, morton_key_before(1, 9, 2, 0))
	testing.expect(t, !morton_key_before(2, 0, 1, 9))
}

@(test)
hiz_camera_cut_detection :: proc(t: ^testing.T) {
	state := &VULKAN_HIZ_STATE
	previous := state^
	defer state^ = previous

	state.initialized = true
	slot := vulkan_hiz_slot()
	testing.expect(t, slot != nil)
	if slot == nil do return
	slot.camera_snapshot_valid = false

	camera := Gpu_Camera {
		view        = mth.MAT4_IDENTITY,
		proj_vulkan = mth.MAT4_IDENTITY,
		eye         = {0, 0, 0, 1},
		params      = {0.1, 1000, 0, 0},
	}

	// No snapshot / cleared pyramid is always valid.
	testing.expect(t, vulkan_hiz_camera_matches(&camera))
	vulkan_hiz_snapshot_camera(&camera)
	testing.expect(t, vulkan_hiz_camera_matches(&camera))

	// A teleport beyond 10% of the far plane invalidates the pyramid.
	camera.eye = {200, 0, 0, 1}
	testing.expect(t, !vulkan_hiz_camera_matches(&camera))
	camera.eye = {0, 0, 0, 1}

	// A projection / resize change invalidates it too.
	camera.proj_vulkan[0] = 2.0
	testing.expect(t, !vulkan_hiz_camera_matches(&camera))
	camera.proj_vulkan[0] = 1.0

	// A large turn invalidates it.
		camera.view[8] = 1.0
		camera.view[10] = 0.0
		testing.expect(t, !vulkan_hiz_camera_matches(&camera))
	}

	// The depth-prepass temporal overlap cull must only reuse an N-1 pyramid while
	// the viewpoint is effectively unchanged: a small drift that the coarse
	// camera-cut test still tolerates must not reuse stale occluder depth (that
	// rejects newly disoccluded geometry for a frame). Pin the tight match.
	@(test)
	temporal_cull_match_is_tighter_than_camera_cut :: proc(t: ^testing.T) {
		state := &VULKAN_HIZ_STATE
		previous := state^
		defer state^ = previous

		state.initialized = true
		slot := vulkan_hiz_slot()
		testing.expect(t, slot != nil)
		if slot == nil do return

		camera := Gpu_Camera {
			view        = mth.MAT4_IDENTITY,
			proj_vulkan = mth.MAT4_IDENTITY,
			eye         = {0, 0, 0, 1},
			params      = {0.1, 1000, 0, 0}, // far = 1000
		}
		vulkan_hiz_snapshot_camera(&camera)

		// The coarse cut test tolerates a 50 m drift (far * 0.1 = 100 m).
		camera.eye = {50, 0, 0, 1}
		testing.expect(t, vulkan_hiz_camera_matches(&camera), "cut test still matches 50 m")
		// The temporal cull must not: 50 m > far * 0.02 = 20 m.
		testing.expect(t, !vulkan_hiz_camera_matches_temporal(&camera), "temporal rejects 50 m drift")

		// Within the tight tolerance both agree.
		camera.eye = {10, 0, 0, 1}
		testing.expect(t, vulkan_hiz_camera_matches(&camera))
		testing.expect(t, vulkan_hiz_camera_matches_temporal(&camera), "temporal matches 10 m drift")

		// A ~20 deg turn is fine for the coarse cut (dot 0.94 > 0.5) but not for the
		// temporal cull (dot 0.94 < 0.98).
		camera.eye = {0, 0, 0, 1}
		sin20 := f32(0.3420201)
		cos20 := f32(0.9396926)
		camera.view[8] = -sin20
		camera.view[10] = cos20
		testing.expect(t, vulkan_hiz_camera_matches(&camera), "cut test tolerates 20 deg")
		testing.expect(t, !vulkan_hiz_camera_matches_temporal(&camera), "temporal rejects 20 deg")
	}

// culling_occlusion_mode selects the Hi-Z test a pass uses. The depth-prepass
// cull stays occlusion-off unless temporal culling has a matched previous
// pyramid, in which case it runs the conservative stale test; the shade pass
// uses the tight fresh test when the prepass rebuilt the pyramid.
@(test)
culling_occlusion_mode_matches_pyramid_freshness :: proc(t: ^testing.T) {
	// Prepass: no matched previous pyramid -> occlusion off.
	testing.expect(t, culling_occlusion_mode(true, false, false) == 1)
	testing.expect(t, culling_occlusion_mode(true, false, true) == 1)
	// Prepass with a matched previous pyramid -> conservative temporal test.
	testing.expect(t, culling_occlusion_mode(true, true, false) == 2)
	testing.expect(t, culling_occlusion_mode(true, true, true) == 2)
	// Shade pass: fresh pyramid -> tight test; stale fallback -> conservative.
	testing.expect(t, culling_occlusion_mode(false, false, true) == 0)
	testing.expect(t, culling_occlusion_mode(false, false, false) == 2)
	// A temporal flag never changes the shade pass: the shade cull refines
	// against this frame's pyramid and must not reuse the prepass cache.
	testing.expect(t, culling_occlusion_mode(false, true, true) == 0)
	testing.expect(t, culling_occlusion_mode(false, true, false) == 2)
}

// temporal_cull_parse follows the other A/B knobs: only an explicit "0" turns
// the temporal prepass cull off.
@(test)
temporal_cull_parse_only_zero_disables :: proc(t: ^testing.T) {
	testing.expect(t, temporal_cull_parse("0") == false)
	testing.expect(t, temporal_cull_parse("") == true)
	testing.expect(t, temporal_cull_parse("1") == true)
	testing.expect(t, temporal_cull_parse("true") == true)
}

// culling_dynamic_fallback names the case where chunks own the statics but
// Morton cannot cover the dynamic subset, so the direct model pass must render
// the dynamics instead of leaving them unowned.
@(test)
culling_dynamic_fallback_requires_uncovered_dynamic_subset :: proc(t: ^testing.T) {
	// Morton active: it owns the dynamics, no fallback needed.
	testing.expect(t, !culling_dynamic_fallback(true, 8, 100))
	// Chunked, Morton inactive, dynamics present: fallback owns them.
	testing.expect(t, culling_dynamic_fallback(false, 8, 100))
	// Chunked but every instance is static: nothing to fall back to.
	testing.expect(t, !culling_dynamic_fallback(false, 8, 0))
	// Chunkless: the plain model pass already covers every transform.
	testing.expect(t, !culling_dynamic_fallback(false, 0, 100))
	testing.expect(t, !culling_dynamic_fallback(false, 0, 0))
}


@(test)
morton_split_clusters_dynamic_or_everything :: proc(t: ^testing.T) {
	gpu := &BF_GPU_STATE.module.gpu
	old_all := gpu.frame_all_transforms
	old_static := gpu.frame_static_transforms
	old_chunks := gpu.frame_static_chunk_count
	defer {
		gpu.frame_all_transforms = old_all
		gpu.frame_static_transforms = old_static
		gpu.frame_static_chunk_count = old_chunks
	}

	gpu.frame_all_transforms = 100
	gpu.frame_static_transforms = 60
	gpu.frame_static_chunk_count = 1
	testing.expect(t, vulkan_morton_dynamic_only())
	testing.expect_value(t, vulkan_morton_cluster_count(), u32(40))
	// The sort covers the compacted dynamic prefix, not every transform slot.
	testing.expect_value(t, vulkan_morton_sort_count(), u32(64))

	// Chunkless scenes have no other owner for static instances.
	gpu.frame_static_chunk_count = 0
	testing.expect(t, !vulkan_morton_dynamic_only())
	testing.expect_value(t, vulkan_morton_cluster_count(), u32(100))
	testing.expect_value(t, vulkan_morton_sort_count(), u32(128))

	// A chunked scene far larger than the sort buffer still clusters its small
	// dynamic subset; the total transform count must not disable the path.
	gpu.frame_all_transforms = 20000
	gpu.frame_static_transforms = 19900
	gpu.frame_static_chunk_count = 1
	testing.expect_value(t, vulkan_morton_cluster_count(), u32(100))

	old_init := VULKAN_MORTON_STATE.initialized
	old_morton := BF_GPU_STATE.module.settings.morton_clustering
	VULKAN_MORTON_STATE.initialized = true
	BF_GPU_STATE.module.settings.morton_clustering = true
	testing.expect(t, vulkan_morton_active())
	// A chunkless scene over the cap cannot be covered and stays inactive.
	gpu.frame_static_chunk_count = 0
	gpu.frame_static_transforms = 0
	testing.expect(t, !vulkan_morton_active())
	VULKAN_MORTON_STATE.initialized = old_init
	BF_GPU_STATE.module.settings.morton_clustering = old_morton
}

@(test)
morton_mode_from_env_parses_auto :: proc(t: ^testing.T) {
	testing.expect_value(t, morton_mode_from_env(""), Morton_Env_Mode{enabled = true, auto = true})
	testing.expect_value(t, morton_mode_from_env("auto"), Morton_Env_Mode{enabled = true, auto = true})
	testing.expect_value(t, morton_mode_from_env("1"), Morton_Env_Mode{enabled = true, auto = false})
	testing.expect_value(t, morton_mode_from_env("on"), Morton_Env_Mode{enabled = true, auto = false})
	testing.expect_value(t, morton_mode_from_env("0"), Morton_Env_Mode{enabled = false, auto = false})
	testing.expect_value(t, morton_mode_from_env("off"), Morton_Env_Mode{enabled = false, auto = false})
}

// The auto-selector only keeps Morton when the measured culling window is
// cheaper by the deadband, and never when the direct pass is too cheap to
// matter or a sample is missing.
@(test)
morton_autotune_choose_requires_measured_gain :: proc(t: ^testing.T) {
	testing.expect(t, !morton_autotune_choose(MORTON_AUTOTUNE_MIN_CULL_NS - 1, 1))
	testing.expect(t, !morton_autotune_choose(1_000_000, 980_000))
	testing.expect(t, morton_autotune_choose(1_000_000, 900_000))
	testing.expect(t, !morton_autotune_choose(0, 900_000))
	testing.expect(t, !morton_autotune_choose(1_000_000, 0))
}

@(test)
culling_hierarchy_short_circuits_culled_chunk :: proc(t: ^testing.T) {
	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	gpu: GPU_Scene
	gpu_scene_init(&gpu, {})
	defer gpu_scene_destroy(&gpu)

	append(
		&scene.chunks,
		Render_Chunk {
			bounds = mth.AABB{min = {100, 100, 100}, max = {101, 101, 101}},
			first_instance = 0,
			instance_count = 0,
		},
	)

	planes := [6]mth.Vec4{
		{-1, 0, 0, -10},
		{1, 0, 0, -10},
		{0, -1, 0, -10},
		{0, 1, 0, -10},
		{0, 0, -1, -10},
		{0, 0, 1, -10},
	}

	stats: Culling_Stats
	culling_stats_evaluate(&stats, &gpu, &scene, nil, planes, false)
	testing.expect_value(t, stats.chunk_candidates, u32(1))
	testing.expect_value(t, stats.chunk_culled, u32(1))
	testing.expect_value(t, stats.chunk_visible, u32(0))
	testing.expect_value(t, stats.model_candidates, u32(0))
}

@(test)
frustum_mirror_matches_plane_side :: proc(t: ^testing.T) {
	// The CPU mirror must keep the dot(n, p) - w convention the shaders use.
	// Inward normals with w = -d, matching frustum_planes_from_view_proj.
	planes := [6]mth.Vec4{
		{-1, 0, 0, -10}, // x <= 10 is inside
		{1, 0, 0, -10},  // x >= -10 is inside
		{0, -1, 0, -10},
		{0, 1, 0, -10},
		{0, 0, -1, -10},
		{0, 0, 1, -10},
	}
	testing.expect(t, !sphere_outside_frustum({0, 0, 0}, 1, planes))
	testing.expect(t, sphere_outside_frustum({100, 0, 0}, 1, planes))

	// The bridge skips per-mesh tests only for a fully-inside instance.
	testing.expect(t, sphere_inside_frustum({0, 0, 0}, 1, planes))
	testing.expect(t, !sphere_inside_frustum({9.5, 0, 0}, 1, planes))
	testing.expect(t, !sphere_inside_frustum({100, 0, 0}, 1, planes))
}

// Guards the GPU terrain AABB frustum path headlessly: "counter-clockwise" planes
// extracted from a real perspective VP must reject a chunk behind the camera and
// one far off to the side, while keeping a chunk in front. TerrainCull.comp uses
// exactly this AABB test (mirrored by aabb_frustum_state) after building the leaf
// bounds from coord/size/cellSize.
@(test)
terrain_chunk_aabb_frustum_rejects_outside :: proc(t: ^testing.T) {
	vp := mat4_mul(mat4_perspective(math.PI / 3, 1.0, 0.1, 1000.0), mth.MAT4_IDENTITY)
	planes := frustum_planes_from_view_proj(vp)

	front_min := mth.Vec3{-10, -2, -60}
	front_max := mth.Vec3{10, 2, -40}
	testing.expect(
		t,
		aabb_frustum_state(front_min, front_max, planes) != 0,
		"chunk in front of the camera must survive",
	)

	back_min := mth.Vec3{-10, -2, 40}
	back_max := mth.Vec3{10, 2, 60}
	testing.expect_value(t, aabb_frustum_state(back_min, back_max, planes), u8(0))

	side_min := mth.Vec3{1000, -2, -60}
	side_max := mth.Vec3{1100, 2, -40}
	testing.expect_value(t, aabb_frustum_state(side_min, side_max, planes), u8(0))
}

@(test)
aabb_containing_camera_is_never_frustum_culled :: proc(t: ^testing.T) {
	vp := mat4_mul(mat4_perspective(math.PI / 3, 1.0, 0.1, 1000.0), mth.MAT4_IDENTITY)
	planes := frustum_planes_from_view_proj(vp)
	// The eye is inside this box, but the box's forward extent is inside the near
	// plane, so the plane-only test rejects it.
	box_min := mth.Vec3{-0.05, -0.05, -0.05}
	box_max := mth.Vec3{1, 1, 1}
	testing.expect_value(t, aabb_frustum_state(box_min, box_max, planes), u8(0))
	testing.expect_value(t, aabb_frustum_state(box_min, box_max, mth.Vec3{0, 0, 0}, planes), u8(2))
}

@(test)
chunk_encoder_never_emits_the_invalid_sentinel :: proc(t: ^testing.T) {
	// Regression: the (-1,-1,-1) cell packed to all-ones, which is exactly
	// CHUNK_INVALID. Scene art that crosses the origin then failed to stream
	// ("CHUNK_INVALID") and lost a whole chunk.
	positions := []mth.Vec3 {
		{0, 0, 0},
		{-0.5, -0.5, -0.5},
		{63.9, 63.9, 63.9},
		{-1.0e6, -1.0e6, -1.0e6},
		{1.0e6, 1.0e6, 1.0e6},
	}
	for size in ([]f32{1.0, 4.0, 64.0}) {
		for p in positions {
			id := ECS.chunk_calculate_from_position(p, size)
			testing.expect(t, id != ECS.CHUNK_INVALID, "encoder produced CHUNK_INVALID")
		}
	}
}

@(test)
chunk_bounds_round_trip_negative_axes :: proc(t: ^testing.T) {
	// Regression: y is a 20-bit field but the decoder sign-extended it as 22
	// bits, so every negative-y chunk decoded to a ~67M-unit offset and the
	// GPU chunk culling rejected visible geometry.
	positions := []mth.Vec3 {
		{-0.5, -0.5, -0.5},
		{0.5, -0.5, 0.5},
		{-0.1, -0.1, -0.1},
		{-100.0, -100.0, -100.0},
		{100.0, 100.0, 100.0},
	}
	size := f32(4.0)
	for p in positions {
		id := ECS.chunk_calculate_from_position(p, size)
		b := ECS.chunk_calculate_bounds(id, size)
		for axis in 0 ..< 3 {
			testing.expectf(
				t,
				b.min[axis] <= p[axis] && p[axis] <= b.max[axis],
				"position %v outside its chunk bounds %v..%v",
				p,
				b.min,
				b.max,
			)
		}
	}
}

@(test)
shadow_quality_maps_to_cascades_and_pcss_taps :: proc(t: ^testing.T) {
	testing.expect_value(t, shadow_cascade_count_for_taps(0), u32(0))
	testing.expect_value(t, shadow_cascade_count_for_taps(1), u32(2))
	testing.expect_value(t, shadow_cascade_count_for_taps(4), u32(3))
	testing.expect_value(t, shadow_cascade_count_for_taps(9), u32(4))
	testing.expect_value(t, shadow_pcss_taps_for_quality(0), u32(0))
	testing.expect_value(t, shadow_pcss_taps_for_quality(1), u32(1))
	testing.expect_value(t, shadow_pcss_taps_for_quality(4), u32(24))
	testing.expect_value(t, shadow_pcss_taps_for_quality(9), u32(32))
	// Low-tier replaces the 8/4 kernel with 4/2; discrete stays unchanged.
	testing.expect_value(t, shadow_pcss_taps_for_quality(0, true), u32(0))
	testing.expect_value(t, shadow_pcss_taps_for_quality(1, true), LOW_TIER_PCSS_TAPS)
	testing.expect_value(t, LOW_TIER_PCSS_TAPS, u32(4))
	testing.expect_value(t, LOW_TIER_PCSS_BLOCKER_TAPS, u32(2))
}

@(test)
shadow_cascade_splits_are_monotonic_and_end_at_far :: proc(t: ^testing.T) {
	splits := shadow_cascade_splits(0.1, 200.0, 4)
	testing.expect(t, splits[0] > 0.1 && splits[0] < splits[1])
	testing.expect(t, splits[1] < splits[2] && splits[2] < splits[3])
	testing.expect_value(t, splits[3], f32(200.0))
}

@(test)
shadow_instance_ranges_reserve_one_slot_per_camera_cascade :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, GPU_Runtime_Settings{lod_count = 4})
	defer gpu_scene_destroy(&gpu)

	CAPACITY :: u32(64)
	for d in 0 ..< 2 {
		append(&gpu.draw_descriptors.data, Gpu_Mesh_Draw_Descriptor{max_instances = CAPACITY})
		alloc := Gpu_Mesh_Allocation {
			descriptor_index = u32(d),
		}
		alloc.active_types[PIPELINE_TRADITIONAL][0] = 1
		append(&gpu.mesh_allocations.data, alloc)
	}
	append(&gpu.model_allocations.data, Gpu_Model_Allocation{
		mesh_alloc_offset = 0,
		mesh_alloc_count  = 2,
		lod_count         = 1,
	})

	cursor := gpu_scene_assign_instance_ranges(&gpu, []u32{CAPACITY})
	testing.expect_value(t, INSTANCE_RANGE_SHADOW_STRIDE, u32(1 + SHADOW_CASCADE_MAX))
	testing.expect_value(t, cursor, 2 * CAPACITY * INSTANCE_RANGE_SHADOW_STRIDE)
	// Camera list keeps [0, capacity); each camera cascade's shadow copy owns the
	// following capacity slots, matching ShadowCompaction.comp's firstInstance.
	testing.expect_value(t, gpu.draw_descriptors.data[0].instance_offset, u32(0))
	testing.expect_value(t, gpu.mesh_allocations.data[1].instance_offsets[PIPELINE_TRADITIONAL][0],
		CAPACITY * INSTANCE_RANGE_SHADOW_STRIDE)
	testing.expect_value(t, gpu.draw_descriptors.data[1].max_instances, CAPACITY)
}

@(test)
shadow_view_depth_to_ndc_maps_near_to_zero_and_far_to_one :: proc(t: ^testing.T) {
	proj := mat4_perspective(1.0, 1.0, 0.1, 200.0)
	z_near := shadow_view_depth_to_ndc(proj, 0.1)
	z_far := shadow_view_depth_to_ndc(proj, 200.0)
	testing.expect(t, abs(z_near) < 1e-3)
	testing.expect(t, abs(z_far - 1.0) < 1e-3)
}

@(test)
shadow_fit_cascade_produces_finite_projection :: proc(t: ^testing.T) {
	defer VULKAN_SHADOW_STATE = {}
	VULKAN_SHADOW_STATE.map_size = SHADOW_MAP_SIZE_HIGH
	camera := Gpu_Camera {
		view             = mth.MAT4_IDENTITY,
		view_inv         = mth.MAT4_IDENTITY,
		proj_vulkan      = mat4_perspective(1.0, 1.0, 0.1, 200.0),
		view_proj_vulkan = mat4_mul(mat4_perspective(1.0, 1.0, 0.1, 200.0), mth.MAT4_IDENTITY),
		params           = mth.Vec4{0.1, 200.0, 0, 0},
	}
	camera.proj_vulkan_inv, _ = mat4_inverse(camera.proj_vulkan)
	camera.view_proj_vulkan_inv, _ = mat4_inverse(camera.view_proj_vulkan)

	light := vec3_normalize(mth.Vec3{0.6, 0.55, -0.45})
	testing.expect(t, shadow_fit_cascade(&camera, light, 0.1, 10.0, 10.0, 0))
	for value in VULKAN_SHADOW_STATE.light_view_projs[0] {
		testing.expect(t, value == value && math.abs(value) < 1e30)
	}
	testing.expect(t, VULKAN_SHADOW_STATE.texel_worlds[0] > 0)
	testing.expect(t, VULKAN_SHADOW_STATE.extents[0] > 0)
	testing.expect(t, VULKAN_SHADOW_STATE.depth_far[0] > VULKAN_SHADOW_STATE.depth_near[0])
}

@(test)
shadow_fit_cascade_snaps_to_whole_texels_under_camera_translation :: proc(t: ^testing.T) {
	// Camera translation must move a cascade by whole shadow-map texels only.
	// Snapping in the moving light-view frame quantized nothing and let the
	// world texel grid slide continuously, shimmering foliage shadow edges.
	defer VULKAN_SHADOW_STATE = {}
	VULKAN_SHADOW_STATE.map_size = SHADOW_MAP_SIZE_HIGH
	make_camera :: proc(eye: mth.Vec3) -> Gpu_Camera {
		view := mth.MAT4_IDENTITY
		view[12] = -eye.x
		view[13] = -eye.y
		view[14] = -eye.z
		proj := mat4_y_flip(mat4_perspective(1.0, 4.0 / 3.0, 0.1, 200.0))
		vp := mat4_mul(proj, view)
		camera := Gpu_Camera {
			view                 = view,
			proj_vulkan          = proj,
			view_proj_vulkan     = vp,
			eye                  = mth.Vec4{eye.x, eye.y, eye.z, 1},
			params               = mth.Vec4{0.1, 200.0, 0, 0},
		}
		camera.proj_vulkan_inv, _ = mat4_inverse(proj)
		camera.view_proj_vulkan_inv, _ = mat4_inverse(vp)
		return camera
	}
	texel_pos :: proc(camera: ^Gpu_Camera, light: mth.Vec3, near, far: f32, layer: int, p: mth.Vec3) -> (mth.Vec2, f32) {
		ok := shadow_fit_cascade(camera, light, near, far, far, layer)
		if !ok do return {}, -1
		lp := mat4_transform_point(VULKAN_SHADOW_STATE.light_view_projs[layer], p)
		uv := mth.Vec2{lp.x * 0.5 + 0.5, lp.y * 0.5 + 0.5}
		return uv * f32(VULKAN_SHADOW_STATE.map_size), VULKAN_SHADOW_STATE.texel_worlds[layer]
	}
	light := vec3_normalize(mth.Vec3{0.4, 0.8, 0.3})
	base_eye := mth.Vec3{0, 2, 0}
	near, far, layer := f32(45.3), f32(200.0), 2
	base_camera := make_camera(base_eye)
	base_texel, _ := texel_pos(&base_camera, light, near, far, layer, {0, 2, -100})
	for offset in ([2]mth.Vec3{{0.5, 0, 0}, {0, 0.5, 0}}) {
		translated := base_eye + offset
		camera := make_camera(translated)
		texel, _ := texel_pos(&camera, light, near, far, layer, {0, 2, -100})
		delta := texel - base_texel
		frac_x := delta.x - math.round(delta.x)
		frac_y := delta.y - math.round(delta.y)
		testing.expectf(t, abs(frac_x) < 1e-3, "camera offset %v shifted cascade X by %.4f texels", offset, delta.x)
		testing.expectf(t, abs(frac_y) < 1e-3, "camera offset %v shifted cascade Y by %.4f texels", offset, delta.y)
	}
}


@(test)
cpu_screen_size_projection_tracks_distance_and_fov :: proc(t: ^testing.T) {
	// The CPU visibility bridge must reproduce ProjectSpherePerspective; a
	// sign or axis mistake selects the wrong LOD for the whole scene.
	camera := Gpu_Camera{}
	camera.view = mth.MAT4_IDENTITY
	camera.proj_vulkan = mth.MAT4_IDENTITY
	camera.proj_vulkan[0] = 1
	camera.proj_vulkan[5] = 1
	camera.params = mth.Vec4{0.1, 100, 0, 0}

	near_size := cpu_screen_size_pixels(&camera, {0, 0, -5}, 1, 1000, 1000)
	far_size := cpu_screen_size_pixels(&camera, {0, 0, -20}, 1, 1000, 1000)
	testing.expect(t, near_size > far_size)
	testing.expect(t, near_size > 0)
	testing.expect(t, far_size > 0)

	// Behind the near plane and degenerate colliders keep LOD0.
	testing.expect_value(t, cpu_screen_size_pixels(&camera, {0, 0, -0.05}, 1, 1000, 1000), f32(0))
	testing.expect_value(t, cpu_screen_size_pixels(&camera, {0, 0, -10}, 0, 1000, 1000), f32(0))

	// A wider projection covers more pixels at the same distance.
	camera.proj_vulkan[0] = 2
	camera.proj_vulkan[5] = 2
	wide := cpu_screen_size_pixels(&camera, {0, 0, -10}, 1, 1000, 1000)
	testing.expect(t, wide > near_size * 0.5)
}

@(test)
cpu_bridge_cache_key_invalidates_on_camera_and_scene_changes :: proc(t: ^testing.T) {
	// The static-camera cache may only skip a rebuild when every input the
	// bridge reads is unchanged. A camera move, a chunk-layout change or a
	// scene change set must all produce a different key.
	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	gpu: GPU_Scene
	gpu_scene_init(&gpu, {})
	defer gpu_scene_destroy(&gpu)

	camera := Gpu_Camera{}
	camera.view = mth.MAT4_IDENTITY
	camera.proj_vulkan = mth.MAT4_IDENTITY
	camera.params = mth.Vec4{0.1, 100, 0, 0}

	key := cpu_bridge_key(&gpu, &scene, &camera, 1920, 1080, 0, 4, false)
	testing.expect(t, key == cpu_bridge_key(&gpu, &scene, &camera, 1920, 1080, 0, 4, false))

	camera.view[12] = 1
	testing.expect(t, key != cpu_bridge_key(&gpu, &scene, &camera, 1920, 1080, 0, 4, false))
	camera.view = mth.MAT4_IDENTITY

	append(&scene.chunks, Render_Chunk{ id = 1, first_instance = 0, instance_count = 5 })
	with_chunk := cpu_bridge_key(&gpu, &scene, &camera, 1920, 1080, 0, 4, false)
	testing.expect(t, key != with_chunk)

	append(&scene.added, Render_Instance_ID(1))
	testing.expect(t, with_chunk != cpu_bridge_key(&gpu, &scene, &camera, 1920, 1080, 0, 4, false))
}

@(test)
compact_draw_regions_split_by_material_class :: proc(t: ^testing.T) {
	// The compact command list is split into equal regions, one per compact
	// class (static and skinned opaque cull-back/no-cull, transparent, plus
	// shadow static, foliage, frond, animated and the cull-back static/animated
	// regions). The compaction push constant and the draw offsets both derive
	// from compact_draw_class_capacity, so a mismatch would let a pass read
	// another class's region (or run past the buffer).
	testing.expect_value(t, COMPACT_DRAW_CLASS_COUNT, u32(12))
	// 8 x u32: command_index, instance_offset, instance_capacity, descriptor_index,
	// material_class, pipeline, shadow_class, lod_base. DrawCompaction.comp and
	// GeometryCullingCommandReset.comp index these rows as raw u32 offsets.
	testing.expect_value(t, size_of(Gpu_Draw_Group), 32)
	testing.expect_value(t, offset_of(Gpu_Draw_Group, command_index), 0)
	testing.expect_value(t, offset_of(Gpu_Draw_Group, pipeline), 20)
	testing.expect_value(t, offset_of(Gpu_Draw_Group, shadow_class), 24)
	testing.expect_value(t, offset_of(Gpu_Draw_Group, lod_base), 28)
	testing.expect_value(t, size_of(PC_Draw_Compaction), 48)

	total := u64(2048)
	class_capacity := compact_draw_class_capacity(total)
	testing.expect_value(t, class_capacity, u64(170))
	testing.expect_value(t, compact_draw_class_region(total, 0), u64(0))
	testing.expect_value(t, compact_draw_class_region(total, 1), u64(170))
	// An out-of-range class clamps to the last region instead of indexing past
	// the buffer.
	testing.expect_value(t, compact_draw_class_region(total, 11), u64(1870))
	testing.expect_value(t, compact_draw_class_region(total, 12), u64(1870))
	testing.expect_value(t, compact_draw_class_region(total, 15), u64(1870))

	// gl_DrawID restarts at zero for each class's indirect draw, so the shader
	// adds the class region base to it. The host-side base must match the
	// region the compaction pass wrote the descriptor into.
	for class in u32(0) ..< COMPACT_DRAW_CLASS_COUNT {
		testing.expect_value(t, compact_descriptor_class_base(total, class), u32(compact_draw_class_region(total, class)))
	}
	testing.expect_value(t, compact_descriptor_class_base(total, 0), u32(0))
	testing.expect_value(t, compact_descriptor_class_base(total, 1), u32(170))

	for class in u32(0) ..< COMPACT_DRAW_CLASS_COUNT {
		offset := compact_draw_class_region(total, class)
		testing.expect(t, offset + class_capacity <= total)
	}
}

@(test)
winding_flip_matches_triangle_normal_orientation :: proc(t: ^testing.T) {
	// Two triangles in the z=0 plane, wound opposite ways, with stored normals
	// pointing +Z. Only the clockwise one winds against its normals and must be
	// flipped so a single hardware cull side stays correct.
	pos := [3]Gpu_Vertex_Position {
		{packed = {0, 0}},         // (0, 0, 0)
		{packed = {1 << 16, 0}},   // (1, 0, 0): x in the high half of packed[0]
		{packed = {1, 0}},         // (0, 1, 0): y in the low half of packed[0]
	}
	// Octahedral nx=ny=128 decodes to a near-unit +Z normal; tangent/uv are 0.
	attr := [3]Gpu_Vertex_Attributes {
		{packed = {0x00008080, 0}},
		{packed = {0x00008080, 0}},
		{packed = {0x00008080, 0}},
	}
	dequant := formats.Gpu_Mesh_Dequant {
		position_scale = {65535, 65535, 65535, 0},
		position_bias  = {0, 0, 0, 0},
	}
	view := formats.Bmesh_View {
		info           = {index_format = 0},
		gpu_positions  = mem.slice_to_bytes(pos[:]),
		gpu_attributes = mem.slice_to_bytes(attr[:]),
		has_dequant    = true,
	}
	lods := [1]formats.BMESH_LOD_Entry{{index_offset = 0, index_count = 3}}

	ccw := [3]u16{0, 1, 2}
	view.indices = mem.slice_to_bytes(ccw[:])
	testing.expect(t, !submesh_winding_flip(&view, dequant, lods[:]))

	cw := [3]u16{0, 2, 1}
	view.indices = mem.slice_to_bytes(cw[:])
	testing.expect(t, submesh_winding_flip(&view, dequant, lods[:]))
}

@(test)
chunk_hierarchy_compacts_every_chunk_exactly_once :: proc(t: ^testing.T) {
	h: Chunk_Hierarchy
	chunk_hierarchy_init(&h, context.allocator)
	defer chunk_hierarchy_destroy(&h)

	chunks := make([]Gpu_Static_Chunk, 1000)
	defer delete(chunks)
	for i in 0 ..< len(chunks) {
		x := f32(i % 20) * 2
		z := f32((i / 20) % 20) * 2
		y := f32(i / 400) * 4
		chunks[i] = Gpu_Static_Chunk {
			min_bounds = mth.Vec3{x, y, z},
			max_bounds = mth.Vec3{x + 1, y + 1, z + 1},
		}
	}
	chunk_hierarchy_build(&h, chunks)
	testing.expect(t, h.valid)
	testing.expect_value(t, h.chunk_count, len(chunks))

	out: [dynamic]u32
	defer delete(out)

	// All-zero planes have signed distance 0, which never exceeds a positive
	// radius, so this frustum keeps every subtree.
	all_in := cpu_frustum_from_planes([6]mth.Vec4{})
	count := chunk_hierarchy_compact(&h, all_in, &out)
	testing.expect_value(t, int(count), len(chunks))

	seen := make([]bool, len(chunks))
	defer delete(seen)
	for id in out {
		testing.expect(t, int(id) < len(chunks), "candidate id out of range")
		if int(id) < len(chunks) {
			testing.expect(t, !seen[int(id)], "duplicate candidate chunk id")
			seen[int(id)] = true
		}
	}
	for i in 0 ..< len(chunks) {
		testing.expectf(t, seen[i], "chunk %d dropped by the keep-all frustum", i)
	}
}

@(test)
chunk_hierarchy_rejects_fully_outside_subtree :: proc(t: ^testing.T) {
	h: Chunk_Hierarchy
	chunk_hierarchy_init(&h, context.allocator)
	defer chunk_hierarchy_destroy(&h)

	chunks := make([]Gpu_Static_Chunk, 64)
	defer delete(chunks)
	for i in 0 ..< len(chunks) {
		chunks[i] = Gpu_Static_Chunk {
			min_bounds = mth.Vec3{100 + f32(i), 0, 0},
			max_bounds = mth.Vec3{101 + f32(i), 1, 1},
		}
	}
	chunk_hierarchy_build(&h, chunks)

	out: [dynamic]u32
	defer delete(out)

	// A single +X plane far to the right of every chunk rejects them all.
	planes: [6]mth.Vec4
	planes[0] = {1, 0, 0, 1000}
	count := chunk_hierarchy_compact(&h, cpu_frustum_from_planes(planes), &out)
	testing.expect_value(t, count, u32(0))
}

@(test)
tiny_light_counts_skip_the_cluster_pass :: proc(t: ^testing.T) {
	// Point+spot counts at or below the threshold shade from the pools directly
	// and skip the cluster pass; above it the clusters are built as usual.
	testing.expect_value(t, LIGHT_CULLING_TINY_LIGHT_THRESHOLD, u32(4))
	threshold := LIGHT_CULLING_TINY_LIGHT_THRESHOLD
	testing.expect(t, light_culling_full_pool_for(4, 0, threshold))
	testing.expect(t, light_culling_full_pool_for(2, 2, threshold))
	testing.expect(t, light_culling_full_pool_for(0, 1, threshold))
	testing.expect(t, !light_culling_full_pool_for(5, 0, threshold))
	testing.expect(t, !light_culling_full_pool_for(0, 0, threshold))
	// 0 thresholds the full-pool path off for same-build A/B.
	testing.expect(t, !light_culling_full_pool_for(1, 0, 0))
}
