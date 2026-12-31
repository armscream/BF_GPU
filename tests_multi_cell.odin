// Pins multi-cell chunk membership: an instance whose AABB crosses a cell
// boundary is listed under every visible cell it overlaps, each emitting
// chunk's cull bounds cover its members, and the chunk cache keeps spill entries
// across frames.

package BF_GPU

import "core:testing"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"

@(private)
multi_cell_staged :: proc(
	entity_ix: int,
	chunk: ECS.Chunk_ID,
	bounds: mth.AABB,
) -> Staged_Entity {
	return Staged_Entity {
		entity    = ECS.Entity{ix = entity_ix},
		gpu_model = GPU_Model_ID(1),
		chunk     = chunk,
		flags     = {.Live, .Static},
		bounds    = bounds,
		class     = .New,
	}
}

@(test)
spill_cell_range_covers_every_overlapped_cell :: proc(t: ^testing.T) {
	size := f32(64)

	lo, hi, ok := spill_cell_range(mth.AABB {
		min = {8, 0, 8},
		max = {40, 4, 40},
	}, size)
	testing.expect(t, ok)
	testing.expect_value(t, lo, [3]i64{0, 0, 0})
	testing.expect_value(t, hi, [3]i64{0, 0, 0})

	// Touching the upper boundary includes the next cell; the duplicate is
	// harmless because the GPU claim table collapses it.
	lo, hi, ok = spill_cell_range(mth.AABB {
		min = {48, 0, 16},
		max = {80, 4, 48},
	}, size)
	testing.expect(t, ok)
	testing.expect_value(t, lo, [3]i64{0, 0, 0})
	testing.expect_value(t, hi, [3]i64{1, 0, 0})

	// An unbounded instance expands its home chunk instead of listing every cell.
	_, _, ok = spill_cell_range(mth.AABB {
		min = {-1e30, -1e30, -1e30},
		max = {1e30, 1e30, 1e30},
	}, size)
	testing.expect(t, !ok)
}

@(test)
oversized_finite_instance_is_listed_by_visible_chunk_overlap :: proc(t: ^testing.T) {
	size := f32(64)
	// Finite but spans more than MULTI_CELL_MAX_CELLS cells along X, so the fast
	// per-cell path is rejected while the AABB is still spatially listable.
	bounds := mth.AABB {
		min = {0, 0, 16},
		max = {20000, 4, 48},
	}

	_, _, fast := spill_cell_range(bounds, size)
	testing.expect(t, !fast)

	lo, hi, finite := spill_cell_range_finite(bounds, size)
	testing.expect(t, finite)
	testing.expect_value(t, lo, [3]i64{0, 0, 0})
	testing.expect_value(t, hi, [3]i64{312, 0, 0})
	testing.expect(t, !spill_cell_range_within_cap(lo, hi))

	world, _ := extract_test_world(t)
	if world == nil do return
	defer ECS.world_destroy(world)

	scene: Render_Scene
	store: GPU_Resource_Store
	src: Extraction_Source
	defer render_scene_destroy(&scene)
	defer gpu_store_destroy(&store)
	if !extract_test_begin(t, &scene, &store, &src, world) do return

	a := ECS.chunk_calculate_from_coords(0, 0, 0)
	b := ECS.chunk_calculate_from_coords(1, 0, 0)
	d := ECS.chunk_calculate_from_coords(100, 0, 0)
	a_bounds := ECS.chunk_calculate_bounds(a, 64)
	b_bounds := ECS.chunk_calculate_bounds(b, 64)
	d_bounds := ECS.chunk_calculate_bounds(d, 64)

	plan: Extraction_Plan
	extraction_plan_init(&plan)
	defer extraction_plan_destroy(&plan)
	append(&plan.chunks, Chunk_Plan {
		id            = a,
		bounds        = a_bounds,
		render_bounds = a_bounds,
		first         = 0,
		capacity      = 1,
		accepted      = 1,
		emit          = true,
		version       = 1,
	})
	// Empty visible cells that the oversized instance reaches; their own base
	// lists stay empty and the instance arrives as a spill.
	append(&plan.chunks, Chunk_Plan {
		id            = b,
		bounds        = b_bounds,
		render_bounds = b_bounds,
		first         = 1,
		capacity      = 0,
		emit          = true,
		version       = 1,
	})
	append(&plan.chunks, Chunk_Plan {
		id            = d,
		bounds        = d_bounds,
		render_bounds = d_bounds,
		first         = 1,
		capacity      = 0,
		emit          = true,
		version       = 1,
	})
	append(&plan.staging, multi_cell_staged(0, a, bounds))
	plan.staging_count = 1

	_ = extraction_merge(&scene, &src, &plan)

	testing.expect_value(t, len(scene.chunks), 3)
	// The owning chunk widens to cover its member; empty spill-only cells keep
	// their grid cell.
	owner_bounds := a_bounds
	owner_bounds.max.x = max(owner_bounds.max.x, bounds.max.x)
	testing.expect_value(t, scene.chunks[0].bounds, owner_bounds)
	testing.expect_value(t, scene.chunks[1].bounds, b_bounds)
	testing.expect_value(t, scene.chunks[2].bounds, d_bounds)

	// The source cell owns the instance; the two visible overlapped cells carry
	// it as a spill (the far one is far outside the fast cell range).
	testing.expect_value(t, scene.chunks[0].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[0].spill_count, u32(0))
	testing.expect_value(t, scene.chunks[1].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[1].spill_count, u32(1))
	testing.expect_value(t, scene.chunks[2].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[2].spill_count, u32(1))
	testing.expect_value(t, scene.chunk_instances[scene.chunks[1].first_instance], u32(0))
	testing.expect_value(t, scene.chunk_instances[scene.chunks[2].first_instance], u32(0))
}

@(test)
new_chunk_pulls_spills_from_skipped_neighbor_without_full_walk :: proc(t: ^testing.T) {
	world, _ := extract_test_world(t)
	if world == nil do return
	defer ECS.world_destroy(world)

	scene: Render_Scene
	store: GPU_Resource_Store
	src: Extraction_Source
	defer render_scene_destroy(&scene)
	defer gpu_store_destroy(&store)
	if !extract_test_begin(t, &scene, &store, &src, world) do return

	a := ECS.chunk_calculate_from_coords(0, 0, 0)
	b := ECS.chunk_calculate_from_coords(1, 0, 0)
	a_bounds := ECS.chunk_calculate_bounds(a, 64)
	b_bounds := ECS.chunk_calculate_bounds(b, 64)

	// Frame 1: A was visible with one instance whose AABB reaches into B's cell.
	// B was not visible, so no spill into it was ever recorded.
	crossing := mth.AABB {
		min = {48, 0, 16},
		max = {80, 4, 48},
	}
	seed_previous_frame(&scene, a)
	scene.origins[0].chunk = a
	scene.spatial[0].bounds = crossing

	plan: Extraction_Plan
	extraction_plan_init(&plan)
	defer extraction_plan_destroy(&plan)

	// Frame 2: A is unchanged and replays; B becomes newly visible. Replaying A
	// cannot publish its spill into B, so B must pull it without a full walk.
	append(&plan.chunks, Chunk_Plan {
		id               = a,
		bounds           = a_bounds,
		render_bounds    = a_bounds,
		first            = 0,
		capacity         = 0,
		emit             = true,
		skip             = true,
		reuse_first      = 0,
		reuse_count      = 1,
		prev_spill_count = 0,
		version          = 2,
	})
	append(&plan.chunks, Chunk_Plan {
		id            = b,
		bounds        = b_bounds,
		render_bounds = b_bounds,
		first         = 0,
		capacity      = 0,
		accepted      = 0,
		emit          = true,
		version       = 1,
	})

	stats := extraction_merge(&scene, &src, &plan)
	testing.expect_value(t, len(scene.chunks), 2)
	// A replayed instead of being re-walked.
	testing.expect_value(t, stats.chunks_skipped, u32(1))
	testing.expect_value(t, stats.entities_visited, u32(1))
	// B's own list is empty; the skipped neighbour's straddling instance arrives
	// as a spill pulled directly into the new target.
	testing.expect_value(t, scene.chunks[1].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[1].spill_count, u32(1))
	testing.expect_value(t, scene.chunk_instances[scene.chunks[1].first_instance], u32(0))
	// A keeps its own instance and no spills.
	testing.expect_value(t, scene.chunks[0].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[0].spill_count, u32(0))
}

@(test)
straddling_instance_is_listed_in_every_cell_and_bounds_cover_members :: proc(t: ^testing.T) {
	world, _ := extract_test_world(t)
	if world == nil do return
	defer ECS.world_destroy(world)

	scene: Render_Scene
	store: GPU_Resource_Store
	src: Extraction_Source
	defer render_scene_destroy(&scene)
	defer gpu_store_destroy(&store)
	if !extract_test_begin(t, &scene, &store, &src, world) do return

	a := ECS.chunk_calculate_from_coords(0, 0, 0)
	b := ECS.chunk_calculate_from_coords(1, 0, 0)
	a_bounds := ECS.chunk_calculate_bounds(a, 64)
	b_bounds := ECS.chunk_calculate_bounds(b, 64)

	// Entity 0's home is cell A, but its AABB reaches into cell B.
	crossing := mth.AABB {
		min = {48, 0, 16},
		max = {80, 4, 48},
	}
	inside_b := mth.AABB {
		min = {70, 0, 20},
		max = {90, 4, 40},
	}

	plan: Extraction_Plan
	extraction_plan_init(&plan)
	defer extraction_plan_destroy(&plan)
	append(&plan.chunks, Chunk_Plan {
		id            = a,
		bounds        = a_bounds,
		render_bounds = a_bounds,
		first         = 0,
		capacity      = 1,
		accepted      = 1,
		emit          = true,
		version       = 1,
	})
	append(&plan.chunks, Chunk_Plan {
		id            = b,
		bounds        = b_bounds,
		render_bounds = b_bounds,
		first         = 1,
		capacity      = 1,
		accepted      = 1,
		emit          = true,
		version       = 1,
	})
	append(&plan.staging, multi_cell_staged(0, a, crossing))
	append(&plan.staging, multi_cell_staged(1, b, inside_b))
	plan.staging_count = 2

	_ = extraction_merge(&scene, &src, &plan)

	testing.expect_value(t, len(scene.chunks), 2)
	// Cell A widens to cover its straddling member; cell B keeps its grid cell
	// because its own member lies inside it.
	owner_bounds := a_bounds
	owner_bounds.max.x = max(owner_bounds.max.x, crossing.max.x)
	testing.expect_value(t, scene.chunks[0].bounds, owner_bounds)
	testing.expect_value(t, scene.chunks[1].bounds, b_bounds)

	// Cell A owns entity 0. Cell B owns entity 1 and also lists the straddling
	// entity 0.
	testing.expect_value(t, scene.chunks[0].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[0].spill_count, u32(0))
	testing.expect_value(t, scene.chunk_instances[scene.chunks[0].first_instance], u32(0))
	testing.expect_value(t, scene.chunks[1].instance_count, u32(2))
	testing.expect_value(t, scene.chunks[1].spill_count, u32(1))
	first_b := int(scene.chunks[1].first_instance)
	testing.expect_value(t, scene.chunk_instances[first_b], u32(1))
	testing.expect_value(t, scene.chunk_instances[first_b + 1], u32(0))

	// Second frame: the home chunk is re-walked while the spill target replays.
	// The stale spill must be dropped and re-added from the walk, not duplicated.
	if !extraction_begin(&scene, &src) do return
	clear(&plan.chunks)
	append(&plan.chunks, Chunk_Plan {
		id            = a,
		bounds        = a_bounds,
		render_bounds = a_bounds,
		first         = 0,
		capacity      = 1,
		accepted      = 1,
		emit          = true,
		version       = 2,
	})
	prev_b := scene.prev_chunks[1]
	append(&plan.chunks, Chunk_Plan {
		id               = b,
		bounds           = prev_b.bounds,
		render_bounds    = prev_b.bounds,
		first            = 1,
		capacity         = 0,
		emit             = true,
		skip             = true,
		reuse_first      = prev_b.first_instance,
		reuse_count      = prev_b.instance_count,
		prev_spill_count = prev_b.spill_count,
		version          = 2,
	})
	// The staging slot for the walked chunk still holds the crossing instance.
	plan.staging[0] = multi_cell_staged(0, a, crossing)
	plan.staging_count = 1

	_ = extraction_merge(&scene, &src, &plan)

	testing.expect_value(t, len(scene.chunks), 2)
	testing.expect_value(t, scene.chunks[0].instance_count, u32(1))
	testing.expect_value(t, scene.chunks[1].instance_count, u32(2))
	testing.expect_value(t, scene.chunks[1].spill_count, u32(1))
	first_b = int(scene.chunks[1].first_instance)
	testing.expect_value(t, scene.chunk_instances[first_b], u32(1))
	testing.expect_value(t, scene.chunk_instances[first_b + 1], u32(0))
}
