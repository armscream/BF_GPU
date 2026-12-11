// CPU-only large-scene validation. The GPU chain is covered by diagnostics and
// the capture gate; these tests pin the scaling invariants:
//   * culling work follows visible chunks, not the total entity count;
//   * draw grouping follows state-compatible groups, not entities.

package BF_GPU

import "core:testing"
import mth "../../Core/BF_Math"

@(private)
box_frustum :: proc(half_extent: f32) -> [6]mth.Vec4 {
	// Matches the in-tree convention: normal points at the inside side and
	// w = -d, so dot(n, p) - w >= 0 keeps the point inside.
	return {
		{-1, 0, 0, -half_extent},
		{1, 0, 0, -half_extent},
		{0, -1, 0, -half_extent},
		{0, 1, 0, -half_extent},
		{0, 0, -1, -half_extent},
		{0, 0, 1, -half_extent},
	}
}

@(test)
retired_slots_are_reported_and_returned_to_the_free_list :: proc(t: ^testing.T) {
	// Chunk unload frees ECS entities; extraction must retire the renderer slot,
	// report it once for the GPU clear path, and return it for reuse.
	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	for i in 0 ..< 128 {
		append(&scene.instances, Render_Instance {
			flags           = {.Live},
			last_seen_frame = 0,
		})
		append(&scene.origins, Render_Instance_Origin{})
		append(&scene.transforms, Render_Transform{})
		append(&scene.spatial, Render_Spatial_Metadata{})
	}
	scene.live_count = 128
	scene.frame_index = 1

	removed := render_scene_sweep(&scene)
	testing.expect_value(t, removed, u32(128))
	testing.expect_value(t, len(scene.removed), 128)
	testing.expect_value(t, len(scene.free_slots), 128)
	testing.expect_value(t, scene.live_count, u32(0))
	for &instance in scene.instances {
		testing.expect(t, .Live not_in instance.flags)
	}
}

@(test)
culling_work_follows_visible_chunks_not_entity_count :: proc(t: ^testing.T) {
	CHUNKS := 64
	PER_CHUNK := 64

	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	gpu: GPU_Scene
	gpu_scene_init(&gpu, {})
	defer gpu_scene_destroy(&gpu)

	// Every chunk sits far off screen except chunk 0 at the origin. Each chunk
	// owns PER_CHUNK instances whose bounds mirror the chunk.
	for chunk_i in 0 ..< CHUNKS {
		base := u32(chunk_i * PER_CHUNK)
		x := chunk_i == 0 ? f32(0) : f32(1000 + chunk_i * 8)
		centre := mth.Vec3{x, 0, 0}
		bounds := mth.AABB{min = centre - {2, 2, 2}, max = centre + {2, 2, 2}}
		append(&scene.chunks, Render_Chunk {
			bounds = bounds,
			first_instance = base,
			instance_count = u32(PER_CHUNK),
		})
		for j in 0 ..< PER_CHUNK {
			append(&scene.chunk_instances, base + u32(j))
			append(&gpu.culling, GPU_Culling_Instance {
				instance = base + u32(j),
				bounds = Culling_Bounds{centre = centre, radius = 2, min = bounds.min, max = bounds.max},
			})
		}
	}

	stats: Culling_Stats
	culling_stats_evaluate(&stats, &gpu, &scene, nil, box_frustum(10), false)

	testing.expect_value(t, stats.chunk_candidates, u32(CHUNKS))
	testing.expect_value(t, stats.chunk_visible, u32(1))
	testing.expect_value(t, stats.chunk_culled, u32(CHUNKS - 1))
	// The off-screen chunks must not contribute model candidates. If the walk
	// visited every instance this would be CHUNKS * PER_CHUNK.
	testing.expect_value(t, stats.model_candidates, u32(PER_CHUNK))
	testing.expect_value(t, stats.model_visible, u32(PER_CHUNK))
}

@(test)
draw_groups_instance_by_state_not_by_entity :: proc(t: ^testing.T) {
	INSTANCES := 4096

	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	gpu: GPU_Scene
	gpu_scene_init(&gpu, {})
	defer gpu_scene_destroy(&gpu)

	store: GPU_Resource_Store
	gpu_store_init(&store)
	defer gpu_store_destroy(&store)

	// Sentinel slot 0 is reserved; one model / mesh and two opaque materials
	// share a pipeline identity, so the two groups differ only by material.
	append(&store.models, GPU_Model{meshes_offset = 1, meshes_count = 1})
	append(&store.meshes, GPU_Mesh{material = GPU_Material_ID(1)})
	append(&store.materials, GPU_Material{flags = 0})
	append(&store.materials, GPU_Material{flags = 0})

	model := GPU_Model_ID(1)
	for i in 0 ..< INSTANCES {
		override := GPU_MATERIAL_INVALID
		if i % 2 == 1 do override = GPU_Material_ID(2)
		append(&scene.instances, Render_Instance {
			gpu_model = model,
			gpu_material_override = override,
			spatial_index = u32(i),
			flags = {.Live},
		})
		append(&scene.origins, Render_Instance_Origin{})
	}

	draw_group_set_build(&gpu.draw_groups, &gpu, &scene, &store)

	testing.expect_value(t, draw_group_set_total_count(&gpu.draw_groups), u32(2))
	total_instances: u32 = 0
	for &group in gpu.draw_groups.groups {
		total_instances += group.instance_count
		testing.expect_value(t, group.key.pipeline, Render_Pipeline.Traditional)
		testing.expect_value(t, group.key.material_class, Render_Material_Class.Opaque)
		testing.expect_value(t, group.key.cull_mode, Render_Cull_Mode.Back)
	}
	testing.expect_value(t, total_instances, u32(INSTANCES))
	testing.expect_value(t, draw_group_indirect_count(&gpu.draw_groups, .Geometry, .Traditional), u32(2))
}

@(test)
draw_group_table_prunes_folds_and_batches_by_pipeline_state :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, {})
	defer gpu_scene_destroy(&gpu)

	// Four candidate commands: two opaque single-sided, one transparent, and one
	// owned by a model that has since been evicted.
	for _ in 0 ..< 4 {
		append(&gpu.indirect_commands, GPU_Indirect_Command{index_count = 3})
		append(&gpu.draw_descriptors.data, Gpu_Mesh_Draw_Descriptor{max_instances = 8})
	}

	// Insert the opaque commands around the transparent one so the table has to
	// sort into pipeline-state batches; the last allocation belongs to the dead
	// model and must not reach the table.
	append(&gpu.mesh_allocations.data, batch_test_mesh_alloc(2, COMPACT_CLASS_TRANSPARENT))
	append(&gpu.mesh_allocations.data, batch_test_mesh_alloc(1, COMPACT_CLASS_OPAQUE_BACK))
	append(&gpu.mesh_allocations.data, batch_test_mesh_alloc(0, COMPACT_CLASS_OPAQUE_BACK))
	append(&gpu.mesh_allocations.data, batch_test_mesh_alloc(3, COMPACT_CLASS_OPAQUE_BACK))

	append(&gpu.model_allocations.data, Gpu_Model_Allocation{max_instances = 8, mesh_alloc_offset = 0, mesh_alloc_count = 1})
	append(&gpu.model_allocations.data, Gpu_Model_Allocation{max_instances = 8, mesh_alloc_offset = 1, mesh_alloc_count = 1})
	append(&gpu.model_allocations.data, Gpu_Model_Allocation{max_instances = 8, mesh_alloc_offset = 2, mesh_alloc_count = 1})
	append(&gpu.model_allocations.data, Gpu_Model_Allocation{max_instances = 0, mesh_alloc_offset = 3, mesh_alloc_count = 1})

	draw_group_set_build_table(&gpu.draw_groups, &gpu)

	// An evicted model owns no instance range, so its command is pruned.
	testing.expect_value(t, len(gpu.draw_groups.table), 3)
	testing.expect_value(t, draw_group_set_batch_count(&gpu.draw_groups), u32(2))

	// Rows are grouped by pipeline state (opaque back before transparent) and
	// ordered by command within the batch.
	testing.expect_value(t, gpu.draw_groups.table[0].material_class, COMPACT_CLASS_OPAQUE_BACK)
	testing.expect_value(t, gpu.draw_groups.table[0].command_index, u32(0))
	testing.expect_value(t, gpu.draw_groups.table[1].command_index, u32(1))
	testing.expect_value(t, gpu.draw_groups.table[2].material_class, COMPACT_CLASS_TRANSPARENT)
	testing.expect_value(t, gpu.draw_groups.table[2].command_index, u32(2))

	// A duplicate allocation of the same command/instance range folds to one row,
	// so a reached-through copy cannot add a second draw or instance region.
	append(&gpu.mesh_allocations.data, batch_test_mesh_alloc(0, COMPACT_CLASS_OPAQUE_BACK))
	append(&gpu.model_allocations.data, Gpu_Model_Allocation{max_instances = 8, mesh_alloc_offset = 4, mesh_alloc_count = 1})
	draw_group_set_build_table(&gpu.draw_groups, &gpu)
	testing.expect_value(t, len(gpu.draw_groups.table), 3)
}

@(private)
batch_test_mesh_alloc :: proc(command: u32, material_class: u32) -> Gpu_Mesh_Allocation {
	mesh: Gpu_Mesh_Allocation
	mesh.descriptor_index = command
	mesh.material_class = material_class
	mesh.indirect_indices[PIPELINE_TRADITIONAL][0] = command
	mesh.instance_offsets[PIPELINE_TRADITIONAL][0] = command * 8
	mesh.active_types[PIPELINE_TRADITIONAL][0] = 1
	return mesh
}

@(test)
many_materials_share_the_same_pipeline_identity :: proc(t: ^testing.T) {
	// Pipeline identity is (domain, pipeline, material_class, cull_mode); material
	// parameters travel through the bindless table.
	base := Draw_Group_Key {
		domain         = .Geometry,
		pipeline       = .Traditional,
		material_class = .Opaque,
		cull_mode      = .Back,
		lod            = 0,
		material       = GPU_Material_ID(1),
		mesh           = GPU_Mesh_ID(1),
	}
	same := base
	same.material = GPU_Material_ID(999)

	base_bucket := render_bucket_index(Render_Bucket_Key {
		domain = base.domain, pipeline = base.pipeline,
		material_class = base.material_class, cull_mode = base.cull_mode,
	})
	same_bucket := render_bucket_index(Render_Bucket_Key {
		domain = same.domain, pipeline = same.pipeline,
		material_class = same.material_class, cull_mode = same.cull_mode,
	})
	testing.expect_value(t, base_bucket, same_bucket)
	testing.expect(t, draw_group_key_hash(base) != draw_group_key_hash(same))

	// Every triple maps to a distinct bucket, the whole pipeline-state space
	// the geometry domain needs.
	seen: [GEOMETRY_BUCKET_COUNT]bool
	for pipeline in Render_Pipeline {
		for material_class in Render_Material_Class {
			for cull_mode in Render_Cull_Mode {
				index := render_bucket_index(Render_Bucket_Key {
					domain = .Geometry,
					pipeline = pipeline,
					material_class = material_class,
					cull_mode = cull_mode,
				})
				testing.expect(t, index < GEOMETRY_BUCKET_COUNT)
				testing.expect(t, !seen[index])
				seen[index] = true
			}
		}
	}
}

@(test)
raster_state_combinations_track_state_not_shaders :: proc(t: ^testing.T) {
	a := Graphics_Pipeline_Description {
		vertex_shader   = rawptr(uintptr(0x1000)),
		fragment_shader = rawptr(uintptr(0x2000)),
		depth_test      = true,
		depth_write     = true,
		cull_mode       = {.BACK},
		samples         = 1,
	}
	b := a
	b.vertex_shader = rawptr(uintptr(0x3000))
	b.fragment_shader = rawptr(uintptr(0x4000))
	testing.expect_value(t, pipeline_audit_raster_key(&a), pipeline_audit_raster_key(&b))

	c := a
	c.cull_mode = {}
	testing.expect(t, pipeline_audit_raster_key(&a) != pipeline_audit_raster_key(&c))

	d := a
	d.blend_enable = true
	testing.expect(t, pipeline_audit_raster_key(&a) != pipeline_audit_raster_key(&d))

	testing.expect_value(t, pipeline_audit_shader_mask(&a), u32(0b0011))
	task_mesh := a
	task_mesh.task_shader = rawptr(uintptr(0x5000))
	task_mesh.mesh_shader = rawptr(uintptr(0x6000))
	testing.expect_value(t, pipeline_audit_shader_mask(&task_mesh), u32(0b1111))
}
