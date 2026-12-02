// BF_GPU/tests_culling.odin
//
// CPU-only tests for the pure hierarchy / LOD helpers. The GPU chain is
// validated by the diagnostics counters and the capture gate; these tests
// pin the deterministic decisions the shaders mirror.

package BF_GPU

import "core:testing"
import "core:math"
import mth "../../Core/BF_Math"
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
frame_scalar_state_tiles_the_screen_and_publishes_lights :: proc(t: ^testing.T) {
	state: Frame_Context_State
	settings: GPU_Runtime_Settings
	update_frame_scalar_state(&state, &settings, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1920, 1080, 1, 2, 3)

	fc := &state.frame_ctx
	testing.expect_value(t, fc.tile_size, FORWARD_PLUS_TILE_SIZE)
	testing.expect_value(t, fc.cluster_slice_count, FORWARD_PLUS_CLUSTER_SLICES)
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
	update_frame_scalar_state(&state, &settings, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0)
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
	testing.expect_value(t, size_of(Gpu_Cluster_Light_Range), 16) // mirrors Light.glsl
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
lod_select_from_screen_error_prefers_error_budget :: proc(t: ^testing.T) {
	errors := []f32{0.0, 0.05, 0.5, 1.0}

	// 100 px over a 10-unit radius is 10 px per world unit. Only LOD 1
	// (0.05 * 10 = 0.5 px) fits the one-pixel budget.
	testing.expect_value(t, lod_select_from_screen_error(errors, 100.0, 10.0, 0.0, 4), u32(1))

	// Half the pixels doubles the budget in world units: LOD 2 (0.5 * 10 =
	// 5 px) no longer fits, so LOD 1 remains the choice.
	testing.expect_value(t, lod_select_from_screen_error(errors, 100.0, 10.0, 1.0, 4), u32(1))

	// A smaller projected footprint admits coarser levels: at 10 px / 10
	// units the budget is 1 px per unit, so LOD 3 (1.0) is the coarsest
	// acceptable level.
	testing.expect_value(t, lod_select_from_screen_error(errors, 10.0, 10.0, 0.0, 4), u32(3))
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
		view   = mth.MAT4_IDENTITY,
		proj   = mth.MAT4_IDENTITY,
		eye    = {0, 0, 0, 1},
		params = {0.1, 1000, 0, 0},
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
	camera.proj[0] = 2.0
	testing.expect(t, !vulkan_hiz_camera_matches(&camera))
	camera.proj[0] = 1.0

	// A large turn invalidates it.
	camera.view[8] = 1.0
	camera.view[10] = 0.0
	testing.expect(t, !vulkan_hiz_camera_matches(&camera))
}

@(test)
morton_split_clusters_dynamic_or_everything :: proc(t: ^testing.T) {
	gpu := &MODULE_STATE_VALUE.gpu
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
	testing.expect_value(t, shadow_pcss_taps_for_quality(1), u32(8))
	testing.expect_value(t, shadow_pcss_taps_for_quality(4), u32(16))
	testing.expect_value(t, shadow_pcss_taps_for_quality(9), u32(24))
}

@(test)
shadow_cascade_splits_are_monotonic_and_end_at_far :: proc(t: ^testing.T) {
	splits := shadow_cascade_splits(0.1, 200.0, 4)
	testing.expect(t, splits[0] > 0.1 && splits[0] < splits[1])
	testing.expect(t, splits[1] < splits[2] && splits[2] < splits[3])
	testing.expect_value(t, splits[3], f32(200.0))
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
shadow_cache_reuses_only_a_settled_map :: proc(t: ^testing.T) {
	// The directional shadow map is only reused once its key (light fit,
	// culling camera, scene change sets) has held through the Hi-Z catch-up
	// window, and any change to one of those restarts that window.
	st: Vulkan_Shadow_State
	key := Shadow_Cache_Key {
		light      = {mth.MAT4_IDENTITY, mth.MAT4_IDENTITY, mth.MAT4_IDENTITY, mth.MAT4_IDENTITY},
		cascade_count = 1,
		view       = mth.MAT4_IDENTITY,
		proj       = mth.MAT4_IDENTITY,
		live_count = 3,
		valid      = true,
	}

	// The first frames of a run only start the counter.
	settle := MAX_FRAMES_IN_FLIGHT + 1
	for _ in 0 ..< settle {
		testing.expect(t, !shadow_cache_observe(&st, key, true))
		shadow_cache_store(&st, key)
	}
	testing.expect(t, !st.cache_valid)

	_ = shadow_cache_observe(&st, key, true)
	shadow_cache_store(&st, key)
	testing.expect(t, st.cache_valid)
	testing.expect(t, shadow_cache_observe(&st, key, true))

	// The toggle pins it off without forgetting the cached key.
	testing.expect(t, !shadow_cache_observe(&st, key, false))
	testing.expect(t, shadow_cache_observe(&st, key, true))

	// A camera move invalidates immediately and restarts the window.
	moved := key
	moved.view[12] = 1.0
	testing.expect(t, !shadow_cache_observe(&st, moved, true))
	testing.expect(t, st.stable_frames == 0)

	// So does a scene change (one updated instance).
	edited := moved
	edited.updated = 1
	testing.expect(t, !shadow_cache_observe(&st, edited, true))

	// A frame with no resolvable camera never caches and never overwrites the
	// cached key.
	invalid := edited
	invalid.valid = false
	for _ in 0 ..< settle {
		testing.expect(t, !shadow_cache_observe(&st, invalid, true))
		shadow_cache_store(&st, invalid)
	}
	testing.expect(t, !shadow_cache_observe(&st, invalid, true))
	testing.expect(t, st.cache_key == key)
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
	// The compact command list is split into two equal regions, one per
	// Render_Material_Class. The compaction push constant and the draw offsets
	// both derive from compact_draw_class_capacity, so a mismatch would let the
	// opaque pass read the transparent region (or run past the buffer).
	testing.expect_value(t, COMPACT_DRAW_CLASS_COUNT, u32(2))
	testing.expect_value(t, size_of(Gpu_Draw_Group), 20) // command + class + descriptor
	testing.expect_value(t, size_of(PC_Draw_Compaction), 48)

	total := u64(2048)
	class_capacity := compact_draw_class_capacity(total)
	testing.expect_value(t, class_capacity, u64(1024))
	testing.expect_value(t, compact_draw_class_region(total, 0), u64(0))
	testing.expect_value(t, compact_draw_class_region(total, 1), u64(1024))
	// An out-of-range class clamps to the last region instead of indexing past
	// the buffer.
	testing.expect_value(t, compact_draw_class_region(total, 9), u64(1024))

	// gl_DrawID restarts at zero for each class's indirect draw, so the shader
	// adds the class region base to it. The host-side base must match the
	// region the compaction pass wrote the descriptor into.
	for class in u32(0) ..< COMPACT_DRAW_CLASS_COUNT {
		testing.expect_value(t, compact_descriptor_class_base(total, class), u32(compact_draw_class_region(total, class)))
	}
	testing.expect_value(t, compact_descriptor_class_base(total, 0), u32(0))
	testing.expect_value(t, compact_descriptor_class_base(total, 1), u32(1024))

	for class in u32(0) ..< COMPACT_DRAW_CLASS_COUNT {
		offset := compact_draw_class_region(total, class)
		testing.expect(t, offset + class_capacity <= total)
	}
}
