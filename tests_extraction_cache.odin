// Pins the per-chunk extraction cache: an unchanged chunk is not walked, its
// previous instance list is replayed so slots stay live, and no change-set
// entries are produced. Touching the chunk or leaving an instance pending on an
// asset vetoes the replay.

package BF_GPU

import "core:testing"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"

@(private)
EXTRACT_TEST_CHUNK_SETTINGS: ECS.Chunk_Index_Settings = {
	chunk_size       = 64,
	initial_capacity = 8,
}

@(private)
EXTRACT_TEST_SCALE_CHUNK_SETTINGS: ECS.Chunk_Index_Settings = {
	chunk_size       = 32,
	initial_capacity = 136,
}

@(private)
extract_test_world :: proc(t: ^testing.T) -> (world: ^ECS.World, chunk_id: ECS.Chunk_ID) {
	settings := ECS.WORLD_DEFAULT_SETTINGS
	settings.entities_capacity = 64
	settings.builtin_capacity = 64
	settings.chunk_index = &EXTRACT_TEST_CHUNK_SETTINGS

	world = ECS.world_create(settings)
	if world == nil {
		testing.fail(t)
		return nil, ECS.CHUNK_INVALID
	}
	chunk_id = ECS.chunk_calculate_from_position(mth.Vec3{32, 0, 32}, 64)
	if ECS.chunk_index_register(ECS.world_chunk_index(world), chunk_id, mth.AABB{}) == nil {
		testing.fail(t)
		return nil, ECS.CHUNK_INVALID
	}
	if !ECS.world_chunk_set_visible(world, chunk_id, true) {
		testing.fail(t)
		return nil, ECS.CHUNK_INVALID
	}
	return world, chunk_id
}

@(private)
seed_previous_frame :: proc(scene: ^Render_Scene, chunk_id: ECS.Chunk_ID) {
	append(&scene.instances, Render_Instance {
		flags           = {.Live},
		last_seen_frame = 0,
		gpu_model       = GPU_Model_ID(1),
	})
	append(&scene.transforms, Render_Transform{})
	append(&scene.spatial, Render_Spatial_Metadata{})
	scene.live_count = 1

	append(&scene.prev_chunks, Render_Chunk {
		id             = chunk_id,
		first_instance = 0,
		instance_count = 1,
	})
	append(&scene.prev_chunk_instances, u32(0))
}

@(private)
extract_test_begin :: proc(
	t: ^testing.T,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
	src: ^Extraction_Source,
	world: ^ECS.World,
	capacity := RENDER_SCENE_DEFAULT_CAPACITY,
) -> bool {
	render_scene_init(scene, capacity = capacity)
	if !gpu_store_init(store) {
		testing.fail(t)
		return false
	}
	extraction_source_init(src, world, store)
	if !extraction_begin(scene, src) {
		testing.fail(t)
		return false
	}
	return true
}

@(test)
unchanged_chunk_replays_previous_instances_without_change_sets :: proc(t: ^testing.T) {
	world, chunk_id := extract_test_world(t)
	if world == nil do return
	defer ECS.world_destroy(world)

	entity := ECS.world_create_entity(world)
	if entity == ECS.ENTITY_INVALID {
		testing.fail(t)
		return
	}
	if !ECS.chunk_index_set_entity_chunk(ECS.world_chunk_index(world), entity, chunk_id) {
		testing.fail(t)
		return
	}

	scene: Render_Scene
	store: GPU_Resource_Store
	src: Extraction_Source
	defer render_scene_destroy(&scene)
	defer gpu_store_destroy(&store)
	if !extract_test_begin(t, &scene, &store, &src, world) do return

	seed_previous_frame(&scene, chunk_id)

	plan: Extraction_Plan
	extraction_plan_init(&plan)
	defer extraction_plan_destroy(&plan)
	// Pretend the previous extraction consumed the current version.
	plan.chunk_versions[chunk_id] =
		ECS.chunk_index_content_version(ECS.world_chunk_index(world), chunk_id)

	testing.expect(t, extraction_plan(&scene, &src, &plan))
	testing.expect_value(t, len(plan.chunks), 1)
	if len(plan.chunks) != 1 do return
	testing.expect(t, plan.chunks[0].skip)
	testing.expect_value(t, plan.chunks[0].reuse_count, u32(1))
	// A replayed chunk reserves no staging capacity.
	testing.expect_value(t, plan.chunks[0].capacity, u32(0))

	for stripe in 0 ..< EXTRACTION_STRIPES do extraction_stripe(&scene, &src, &plan, u32(stripe))

	stats := extraction_merge(&scene, &src, &plan)
	testing.expect_value(t, stats.chunks_skipped, u32(1))
	testing.expect_value(t, stats.chunks_visited, u32(1))
	testing.expect_value(t, stats.instances_unchanged, u32(1))
	testing.expect_value(t, stats.instances_retained, u32(1))
	testing.expect_value(t, stats.instances_added, u32(0))
	testing.expect_value(t, stats.instances_updated, u32(0))
	testing.expect_value(t, stats.instances_removed, u32(0))
	testing.expect_value(t, len(scene.added), 0)
	testing.expect_value(t, len(scene.updated), 0)
	testing.expect_value(t, len(scene.removed), 0)
	testing.expect_value(t, len(scene.chunk_instances), 1)
	testing.expect_value(t, len(scene.chunks), 1)
	testing.expect_value(t, scene.chunks[0].instance_count, u32(1))
	testing.expect(t, .Live in scene.instances[0].flags)
	testing.expect_value(t, scene.instances[0].last_seen_frame, scene.frame_index)
	testing.expect_value(t, plan.chunk_versions[chunk_id], plan.chunks[0].version)

	// Touching the chunk (a component write in place) forces a full walk.
	if !ECS.chunk_index_touch(ECS.world_chunk_index(world), chunk_id) do testing.fail(t)
	testing.expect(t, extraction_plan(&scene, &src, &plan))
	testing.expect_value(t, len(plan.chunks), 1)
	if len(plan.chunks) != 1 do return
	testing.expect(t, !plan.chunks[0].skip)
	testing.expect_value(t, plan.chunks[0].capacity, u32(1))
}

@(test)
pending_asset_vetoes_the_chunk_replay :: proc(t: ^testing.T) {
	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	seed_previous_frame(&scene, ECS.Chunk_ID(7))
	testing.expect(t, chunk_skip_allowed(&scene, 0, 1))

	// The store resolved nothing yet: the chunk must be re-read so the upload can
	// land even though the ECS content version will not change.
	scene.instances[0].flags |= {.Pending_Asset}
	testing.expect(t, !chunk_skip_allowed(&scene, 0, 1))

	scene.instances[0].flags -= {.Pending_Asset}
	scene.instances[0].gpu_model = GPU_MODEL_INVALID
	testing.expect(t, !chunk_skip_allowed(&scene, 0, 1))

	// Out-of-range reuse is never allowed.
	scene.instances[0].gpu_model = GPU_Model_ID(1)
	testing.expect(t, !chunk_skip_allowed(&scene, 0, 2))
	testing.expect(t, !chunk_skip_allowed(&scene, 0, 0))
}

@(test)
unchanged_chunks_replay_at_scale_without_change_sets :: proc(t: ^testing.T) {
	CHUNKS_X := 16
	CHUNKS_Z := 8
	PER_CHUNK := 32
	CHUNK_SIZE := f32(32.0)
	CHUNKS := CHUNKS_X * CHUNKS_Z
	TOTAL := CHUNKS * PER_CHUNK

	settings := ECS.WORLD_DEFAULT_SETTINGS
	settings.entities_capacity = u32(TOTAL)
	settings.builtin_capacity = TOTAL
	settings.chunk_index = &EXTRACT_TEST_SCALE_CHUNK_SETTINGS

	world := ECS.world_create(settings)
	if world == nil {
		testing.fail(t)
		return
	}
	defer ECS.world_destroy(world)

	idx := ECS.world_chunk_index(world)
	chunk_ids := make([dynamic]ECS.Chunk_ID, 0, CHUNKS, context.temp_allocator)
	defer delete(chunk_ids)

	for z in 0 ..< CHUNKS_Z {
		for x in 0 ..< CHUNKS_X {
			pos := mth.Vec3 {
				f32(x) * CHUNK_SIZE + CHUNK_SIZE * 0.5,
				0,
				f32(z) * CHUNK_SIZE + CHUNK_SIZE * 0.5,
			}
			id := ECS.chunk_calculate_from_position(pos, CHUNK_SIZE)
			if ECS.chunk_index_register(idx, id, mth.AABB{}) == nil {
				testing.fail(t)
				return
			}
			if !ECS.world_chunk_set_visible(world, id, true) {
				testing.fail(t)
				return
			}
			append(&chunk_ids, id)
		}
	}
	testing.expect_value(t, len(chunk_ids), CHUNKS)

	for id in chunk_ids {
		for _ in 0 ..< PER_CHUNK {
			entity := ECS.world_create_entity(world)
			if entity == ECS.ENTITY_INVALID {
				testing.fail(t)
				return
			}
			if !ECS.chunk_index_set_entity_chunk(idx, entity, id) {
				testing.fail(t)
				return
			}
		}
	}

	scene: Render_Scene
	store: GPU_Resource_Store
	src: Extraction_Source
	defer render_scene_destroy(&scene)
	defer gpu_store_destroy(&store)
	if !extract_test_begin(t, &scene, &store, &src, world, capacity = TOTAL) do return

	// Seed the previous frame the way merge would have: chunk-major order,
	// PER_CHUNK consecutive slots each.
	for c in 0 ..< CHUNKS {
		for k in 0 ..< PER_CHUNK {
			slot := u32(c * PER_CHUNK + k)
			append(&scene.instances, Render_Instance {
				flags           = {.Live},
				last_seen_frame = 0,
				gpu_model       = GPU_Model_ID(1),
			})
			append(&scene.transforms, Render_Transform{})
			append(&scene.spatial, Render_Spatial_Metadata{})
			append(&scene.prev_chunk_instances, slot)
		}
		append(&scene.prev_chunks, Render_Chunk {
			id             = chunk_ids[c],
			first_instance = u32(c * PER_CHUNK),
			instance_count = u32(PER_CHUNK),
		})
	}
	scene.live_count = u32(TOTAL)

	plan: Extraction_Plan
	extraction_plan_init(&plan)
	defer extraction_plan_destroy(&plan)
	for id in chunk_ids {
		plan.chunk_versions[id] = ECS.chunk_index_content_version(idx, id)
	}

	testing.expect(t, extraction_plan(&scene, &src, &plan))
	testing.expect_value(t, len(plan.chunks), CHUNKS)
	for chunk in plan.chunks {
		testing.expect(t, chunk.skip)
		testing.expect_value(t, chunk.capacity, u32(0))
		testing.expect_value(t, chunk.reuse_count, u32(PER_CHUNK))
	}
	// Nothing was staged, so the staging cursor stays at zero.
	testing.expect_value(t, plan.staging_count, u32(0))

	for stripe in 0 ..< EXTRACTION_STRIPES do extraction_stripe(&scene, &src, &plan, u32(stripe))

	stats := extraction_merge(&scene, &src, &plan)
	testing.expect_value(t, stats.chunks_skipped, u32(CHUNKS))
	testing.expect_value(t, stats.instances_unchanged, u32(TOTAL))
	testing.expect_value(t, stats.instances_added, u32(0))
	testing.expect_value(t, stats.instances_updated, u32(0))
	testing.expect_value(t, stats.instances_removed, u32(0))
	testing.expect_value(t, len(scene.added), 0)
	testing.expect_value(t, len(scene.updated), 0)
	testing.expect_value(t, len(scene.removed), 0)
	testing.expect_value(t, len(scene.chunks), CHUNKS)
	testing.expect_value(t, len(scene.chunk_instances), TOTAL)
	testing.expect_value(t, scene.live_count, u32(TOTAL))

	// The replayed list must be byte-for-byte the previous chunk ordering.
	for c in 0 ..< CHUNKS {
		chunk := scene.chunks[c]
		testing.expect_value(t, chunk.id, chunk_ids[c])
		testing.expect_value(t, chunk.first_instance, u32(c * PER_CHUNK))
		testing.expect_value(t, chunk.instance_count, u32(PER_CHUNK))
		for k in 0 ..< PER_CHUNK {
			testing.expect_value(t, scene.chunk_instances[c * PER_CHUNK + k], u32(c * PER_CHUNK + k))
			testing.expect_value(t, scene.instances[c * PER_CHUNK + k].last_seen_frame, scene.frame_index)
		}
	}
}
