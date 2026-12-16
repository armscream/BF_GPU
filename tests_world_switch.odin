// Pins the editor PIE renderer world switch: entity and chunk ids are
// world-local, so GPU mirrors and extraction caches must not carry across.

package BF_GPU

import "core:testing"
import ECS "../BF_ECS"

@(test)
world_switch_resets_scene_gpu_mirrors_and_extraction_cache :: proc(t: ^testing.T) {
	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	gpu: GPU_Scene
	gpu_scene_init(&gpu, {})
	defer gpu_scene_destroy(&gpu)

	entity := ECS.Entity{ix = 5}
	append(&scene.instances, Render_Instance{flags = {.Live}, entity = entity})
	append(&scene.origins, Render_Instance_Origin{})
	append(&scene.transforms, Render_Transform{})
	append(&scene.spatial, Render_Spatial_Metadata{})
	scene.live_count = 1
	append(&scene.prev_chunks, Render_Chunk{id = ECS.Chunk_ID(1)})
	append(&scene.chunk_instances, u32(0))

	append(&gpu.culling, GPU_Culling_Instance{})
	append(&gpu.transforms.data, Gpu_Transform_Component{})
	append(&gpu.models.data, Gpu_Model_Component{})
	append(&gpu.transform_model_links, Gpu_Transform_Model_Link{})
	sparse_map_assign(&gpu.sparse.transforms, 5, 0)
	sparse_map_assign(&gpu.sparse.models, 5, 0)
	sparse_map_assign(&gpu.sparse.cameras, 7, 0)
	append(&gpu.cameras.data, Gpu_Camera{})
	gpu.cameras.dense_used = 1
	append(&gpu.directional_lights, Gpu_Directional_Light{})
	append(&gpu.light_sparse_map, u32(0))
	append(&gpu.static_chunks, Gpu_Static_Chunk{})
	append(&gpu.chunk_instances, u32(0))
	append(&gpu.chunk_mirror_scratch, Gpu_Static_Chunk{})
	append(&gpu.chunk_instances_scratch, u32(0))
	gpu.chunk_layout_signature = 123
	gpu.draw_groups_cache_valid = true
	gpu.frame_static_chunk_count = 1

	gpu_scene_reset_world_switch(&gpu, &scene)

	testing.expect_value(t, len(scene.instances), 0)
	testing.expect_value(t, len(scene.prev_chunks), 0)
	testing.expect_value(t, len(scene.chunk_instances), 0)
	testing.expect_value(t, scene.live_count, u32(0))
	testing.expect_value(t, gpu.sparse.transforms.live_entity_count, u32(0))
	testing.expect_value(t, gpu.sparse.models.live_entity_count, u32(0))
	testing.expect_value(t, gpu.sparse.cameras.live_entity_count, u32(0))
	testing.expect_value(t, sparse_map_dense(&gpu.sparse.transforms, 5), INVALID_INDEX)
	testing.expect_value(t, sparse_map_dense(&gpu.sparse.cameras, 7), INVALID_INDEX)
	testing.expect_value(t, len(gpu.cameras.data), 0)
	testing.expect_value(t, gpu.cameras.dense_used, u32(0))
	testing.expect_value(t, len(gpu.directional_lights), 0)
	testing.expect_value(t, len(gpu.light_sparse_map), 0)
	testing.expect_value(t, len(gpu.static_chunks), 0)
	testing.expect_value(t, len(gpu.chunk_instances), 0)
	testing.expect_value(t, gpu.chunk_layout_signature, ~u64(0))
	testing.expect_value(t, gpu.draw_groups_cache_valid, false)
	testing.expect_value(t, gpu.frame_static_chunk_count, u32(0))

	plan: Extraction_Plan
	extraction_plan_init(&plan)
	defer extraction_plan_destroy(&plan)
	chunk := ECS.Chunk_ID(42)
	plan.chunk_versions[chunk] = 1
	plan.prev_index[chunk] = 0
	plan.chunk_by_id[chunk] = 0

	extraction_plan_invalidate_cache(&plan)

	testing.expect_value(t, len(plan.chunk_versions), 0)
	testing.expect_value(t, len(plan.prev_index), 0)
	testing.expect_value(t, len(plan.chunk_by_id), 0)
}
