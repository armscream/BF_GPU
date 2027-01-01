// BF_GPU/tests_model_instances.odin
//
// Pins the modular model-instance path: a shared base mesh drawn once per
// socket placement. The GPU layout must match Mesh.glsl::GpuMeshInstance and
// the CPU visibility bridge must expand one entity into one GPU instance per
// placement, packing the instance index into the lodFade meta word.

package BF_GPU

import "core:math"
import "core:testing"
import Core "../../Core"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"

@(test)
gpu_model_instance_layout_matches_shader :: proc(t: ^testing.T) {
	testing.expect_value(t, size_of(Gpu_Mesh_Instance), 176)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, transform), 0)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, transform_it), 64)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, wind_pivot), 128)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, wind_packed), 140)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, bounds_min), 144)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, lod_mask), 156)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, bounds_max), 160)
	testing.expect_value(t, offset_of(Gpu_Mesh_Instance, wind_extra), 172)
	// GpuModelAddresses.meshInstances sits where Culling.glsl reads it.
	testing.expect_value(t, offset_of(Gpu_Model_Addresses, mesh_instances), 184)
	testing.expect_value(t, size_of(Gpu_Model_Addresses), 240)
}

@(test)
loader_instance_bounds_cover_transformed_mesh :: proc(t: ^testing.T) {
	transform := mth.mat4_from_trs(
		{10, 0, 0},
		quaternion(w = 1, x = 0, y = 0, z = 0),
		{2, 2, 2},
	)
	min, max := loader_transform_bounds({-1, -1, -1}, {1, 1, 1}, transform)
	testing.expect_value(t, min, [3]f32{8, -2, -2})
	testing.expect_value(t, max, [3]f32{12, 2, 2})

	collider := loader_collider_from_bounds(min, max)
	testing.expect_value(t, collider.center.x, f32(10))
	testing.expect_value(t, collider.center.y, f32(0))
	testing.expect_value(t, collider.center.z, f32(0))
	testing.expect_value(t, collider.radius, math.sqrt(f32(12)))
	testing.expect_value(t, collider.aabb_min.x, f32(8))
	testing.expect_value(t, collider.aabb_max.x, f32(12))
}

@(test)
cpu_visibility_expands_mesh_instances_per_entity :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, GPU_Runtime_Settings{lod_count = 4})
	defer gpu_scene_destroy(&gpu)
	gpu.cpu_visibility = true

	// Mirrors gpu_scene_assign_instance_ranges: the assigned range cursor bounds
	// the live instance slots the CPU bridge resets and uploads.
	INSTANCE_START :: u32(9)
	SLOT_COUNT :: u32(3)
	INSTANCE_BASE :: u32(32)
	gpu.instance_cursor = INSTANCE_BASE + 2 * SLOT_COUNT

	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	MATERIAL_OFFSET :: u32(4)

	append(&gpu.indirect_commands, GPU_Indirect_Command{index_count = 6})
	append(&gpu.draw_descriptors.data, Gpu_Mesh_Draw_Descriptor{max_instances = 16})
	for lod in 0 ..< ASSET_LOD_SLOTS {
		alloc := Gpu_Mesh_Allocation {
			descriptor_index = 0,
			instance_start   = INSTANCE_START,
			instance_count   = SLOT_COUNT,
		}
		if lod == 0 {
			alloc.active_types[PIPELINE_TRADITIONAL][0] = 1
			alloc.indirect_indices[PIPELINE_TRADITIONAL][0] = 0
			alloc.instance_offsets[PIPELINE_TRADITIONAL][0] = INSTANCE_BASE
		}
		append(&gpu.mesh_allocations.data, alloc)
	}
	append(&gpu.model_allocations.data, Gpu_Model_Allocation{
		max_instances     = 16,
		mesh_alloc_offset = 0,
		mesh_alloc_count  = ASSET_LOD_SLOTS,
		lod_count         = 1,
	})
	append(&gpu.model_instance_scales, SLOT_COUNT)

	for i in 0 ..< 2 {
		entity_ix := 10 + i
		append(&scene.instances, Render_Instance{
			entity    = Entity{ix = entity_ix},
			gpu_model = GPU_Model_ID(1),
			flags     = {.Live},
		})
		append(&scene.origins, Render_Instance_Origin{})
		append(&scene.transforms, Render_Transform{world = mth.MAT4_IDENTITY})
		append(&scene.spatial, Render_Spatial_Metadata{})
		append(&gpu.transforms.data, Gpu_Transform_Component{
			transform    = mth.MAT4_IDENTITY,
			transform_it = mth.MAT4_IDENTITY,
		})
		append(&gpu.models.data, Gpu_Model_Component{
			entity_index    = u32(entity_ix),
			model_index     = 1,
			material_offset = MATERIAL_OFFSET,
		})
		append(&gpu.culling, GPU_Culling_Instance{
			instance = u32(i),
			bounds = Culling_Bounds{
				centre = {0, 0, 0},
				radius = 1,
				min    = {-1, -1, -1},
				max    = {1, 1, 1},
			},
		})
	}

	gpu_scene_build_cpu_visibility(&gpu, &scene)

	testing.expect_value(t, gpu.indirect_commands[0].instance_count, 2 * SLOT_COUNT)
	for entity_k in u32(0) ..< 2 {
		for k in u32(0) ..< SLOT_COUNT {
			slot := INSTANCE_BASE + entity_k * SLOT_COUNT + k
			testing.expect_value(t, gpu.instance_indices[slot], u32(10 + entity_k))
			meta := gpu.instance_meta[slot]
			testing.expect_value(t, meta.model_dense, entity_k)
			testing.expect_value(t, meta.transform_dense, entity_k)
			testing.expect_value(t, meta.material_offset, MATERIAL_OFFSET)
			testing.expect_value(t, meta.lod_fade, (INSTANCE_START + k) << 8)
		}
	}
}

@(test)
cpu_visibility_culls_and_selects_instances_individually :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, GPU_Runtime_Settings{lod_count = 4})
	defer gpu_scene_destroy(&gpu)
	gpu.cpu_visibility = true

	SLICE0_BASE :: u32(32)
	SLICE1_BASE :: u32(64)
	gpu.instance_cursor = 128

	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)

	append(&gpu.cameras.data, Gpu_Camera{
		view = mth.MAT4_IDENTITY,
		proj_vulkan = mth.MAT4_IDENTITY,
		params = mth.Vec4{0.1, 1000, 0, 0},
	})
	gpu.cameras.data[0].frustum[0] = mth.Vec4{-1, 0, 0, -10}
	gpu.frame_active_camera = 0

	append(&gpu.indirect_commands, GPU_Indirect_Command{index_count = 6})
	append(&gpu.indirect_commands, GPU_Indirect_Command{index_count = 6})
	append(&gpu.draw_descriptors.data, Gpu_Mesh_Draw_Descriptor{max_instances = 16})
	append(&gpu.draw_descriptors.data, Gpu_Mesh_Draw_Descriptor{max_instances = 16})
	for lod in 0 ..< ASSET_LOD_SLOTS {
		alloc := Gpu_Mesh_Allocation{}
		if lod == 0 {
			alloc.descriptor_index = 0
			alloc.instance_start = 0
			alloc.instance_count = 3
			alloc.active_types[PIPELINE_TRADITIONAL][0] = 1
			alloc.indirect_indices[PIPELINE_TRADITIONAL][0] = 0
			alloc.instance_offsets[PIPELINE_TRADITIONAL][0] = SLICE0_BASE
		} else if lod == 1 {
			alloc.descriptor_index = 1
			alloc.instance_start = 3
			alloc.instance_count = 1
			alloc.active_types[PIPELINE_TRADITIONAL][0] = 1
			alloc.indirect_indices[PIPELINE_TRADITIONAL][0] = 1
			alloc.instance_offsets[PIPELINE_TRADITIONAL][0] = SLICE1_BASE
		}
		append(&gpu.mesh_allocations.data, alloc)
	}
	append(&gpu.mesh_colliders, Gpu_Mesh_Collider{
		center = {0, 0, -5},
		radius = 1,
		aabb_min = {-1, -1, -6},
		aabb_max = {1, 1, -4},
	})
	append(&gpu.mesh_lod_errors, [ASSET_LOD_SLOTS]f32{})

	model_alloc := Gpu_Model_Allocation{
		max_instances = 16,
		mesh_alloc_offset = 0,
		mesh_alloc_count = ASSET_LOD_SLOTS,
		lod_count = 2,
		lod_override = Core.ASSET_LOD_AUTO,
	}
	model_alloc.lod_distance[0] = 10
	model_alloc.lod_distance[1] = 1000
	append(&gpu.model_allocations.data, model_alloc)
	append(&gpu.model_instance_scales, u32(3))

	make_inst :: proc(x: f32, z: f32, mask: u32) -> Gpu_Mesh_Instance {
		return Gpu_Mesh_Instance {
			transform = mth.MAT4_IDENTITY,
			transform_it = mth.MAT4_IDENTITY,
			bounds_min = {x - 1, -1, z - 1},
			bounds_max = {x + 1, 1, z + 1},
			lod_mask = mask,
		}
	}
	// Slice0: near single-LOD, off-frustum single-LOD, shared LOD0/1.
	// Slice1: shared LOD0/1 copy (same placement, duplicated by the loader).
	append(&gpu.cpu_mesh_instances, make_inst(0, -5, 1))
	append(&gpu.cpu_mesh_instances, make_inst(100, -5, 1))
	append(&gpu.cpu_mesh_instances, make_inst(0, -50, 3))
	append(&gpu.cpu_mesh_instances, make_inst(0, -50, 3))
	append(&gpu.model_instance_bases, u32(0))

	append(&scene.instances, Render_Instance{
		entity = Entity{ix = 10},
		gpu_model = GPU_Model_ID(1),
		flags = {.Live},
	})
	append(&scene.origins, Render_Instance_Origin{})
	append(&scene.transforms, Render_Transform{world = mth.MAT4_IDENTITY})
	append(&scene.spatial, Render_Spatial_Metadata{})
	append(&gpu.transforms.data, Gpu_Transform_Component{
		transform = mth.MAT4_IDENTITY,
		transform_it = mth.MAT4_IDENTITY,
	})
	append(&gpu.models.data, Gpu_Model_Component{
		entity_index = 10,
		model_index = 1,
		material_offset = 4,
	})
	append(&gpu.culling, GPU_Culling_Instance{
		instance = 0,
		bounds = Culling_Bounds{
			centre = {0, 0, -5},
			radius = 1000,
			min = {-1000, -1000, -1000},
			max = {1000, 1000, 1000},
		},
	})

	gpu_scene_build_cpu_visibility(&gpu, &scene)

	// Near single-LOD placement emits at slice0; off-frustum placement is culled;
	// shared placement selects LOD1 by its own distance and emits at slice1.
	testing.expect_value(t, gpu.indirect_commands[0].instance_count, 1)
	testing.expect_value(t, gpu.indirect_commands[1].instance_count, 1)
	testing.expect_value(t, gpu.instance_indices[SLICE0_BASE], u32(10))
	testing.expect_value(t, gpu.instance_meta[SLICE0_BASE].lod_fade, u32(0) << 8)
	testing.expect_value(t, gpu.instance_indices[SLICE1_BASE], u32(10))
	testing.expect_value(t, gpu.instance_meta[SLICE1_BASE].lod_fade, u32(3) << 8)
}

@(test)
bmodel_instance_lod_mask_and_slicing :: proc(t: ^testing.T) {
	testing.expect_value(t, formats.bmodel_instance_lod_mask(0), formats.BMODEL_INSTANCE_ALL_LODS)
	lod0_flag :: (u32(1) << formats.BMODEL_INSTANCE_LOD_SHIFT)
	testing.expect_value(
		t,
		formats.bmodel_instance_lod_mask(lod0_flag | formats.BMODEL_INSTANCE_FLAG_WIND),
		u32(1),
	)
	lod12_flag :: ((u32(1) | (u32(1) << 1)) << formats.BMODEL_INSTANCE_LOD_SHIFT)
	testing.expect_value(t, formats.bmodel_instance_lod_mask(lod12_flag), u32(3))

	slots := make([]Model_Slot, 1)
	defer delete(slots)
	slots[0].lod_count = 4
	slots[0].bounds_min = {-1, -1, -1}
	slots[0].bounds_max = {1, 1, 1}

	wind_packed :: u32(0x11223344)
	explicit := [?]formats.BMODEL_Mesh_Instance {
		{
			mesh_index  = 0,
			flags       = formats.BMODEL_INSTANCE_FLAG_WIND | lod0_flag,
			position    = {2, 0, 0},
			rotation    = {0, 0, 0, 1},
			scale       = {1, 1, 1},
			wind_pivot  = {0, 1, 0},
			wind_packed = wind_packed,
		},
		{
			mesh_index  = 0,
			flags       = formats.BMODEL_INSTANCE_FLAG_WIND | lod12_flag,
			position    = {0, 3, 0},
			rotation    = {0, 0, 0, 1},
			scale       = {2, 2, 2},
			wind_pivot  = {0, 2, 0},
			wind_packed = wind_packed,
		},
		{
			mesh_index  = 0,
			flags       = (u32(1) << 2) << formats.BMODEL_INSTANCE_LOD_SHIFT,
			position    = {0, 0, 4},
			rotation    = {0, 0, 0, 1},
			scale       = {1, 1, 1},
			wind_pivot  = {},
			wind_packed = 0,
		},
	}

	instances, has_wind, err, ok := loader_expand_mesh_instances(slots, explicit[:], context.allocator)
	defer if instances != nil do delete(instances, context.allocator)
	testing.expectf(t, ok, "instance expansion succeeds: %s", err)
	if !ok do return
	testing.expect(t, has_wind)
	testing.expect(t, slots[0].has_instance_wind)
	testing.expect_value(t, slots[0].instance_counts[0], u32(2))
	testing.expect_value(t, slots[0].instance_counts[1], u32(1))
	testing.expect_value(t, slots[0].instance_counts[2], u32(1))
	testing.expect_value(t, slots[0].instance_counts[3], u32(0))
	testing.expect_value(t, slots[0].instance_starts[0], u32(0))
	testing.expect_value(t, slots[0].instance_starts[1], u32(2))
	testing.expect_value(t, slots[0].instance_starts[2], u32(3))
	testing.expect_value(t, len(instances), 4)

	// LOD0 slice: A then B; LOD1 slice: B; LOD2 slice: C.
	testing.expect_value(t, instances[0].transform[12], f32(2))
	testing.expect_value(t, instances[1].transform[12], f32(0))
	testing.expect_value(t, instances[1].transform[13], f32(3))
	testing.expect_value(t, instances[1].wind_packed, wind_packed)
	testing.expect_value(t, instances[2].transform[13], f32(3))
	testing.expect_value(t, instances[2].transform[5], f32(2))
	testing.expect_value(t, instances[3].transform[14], f32(4))
	testing.expect_value(t, instances[3].wind_packed, u32(0))

	// Per-placement transformed bounds and LOD mask travel with the instance for
	// the culling shaders.
	testing.expect_value(t, instances[0].lod_mask, u32(1))
	testing.expect_value(t, instances[0].bounds_min[0], f32(1))
	testing.expect_value(t, instances[0].bounds_max[0], f32(3))
	testing.expect_value(t, instances[1].lod_mask, u32(3))
	testing.expect_value(t, instances[1].bounds_min[1], f32(1))
	testing.expect_value(t, instances[1].bounds_max[1], f32(5))
	testing.expect_value(t, instances[2].lod_mask, u32(3))
	testing.expect_value(t, instances[2].bounds_max[0], f32(2))
	testing.expect_value(t, instances[3].lod_mask, u32(4))
	testing.expect_value(t, instances[3].bounds_min[2], f32(3))
	testing.expect_value(t, instances[3].bounds_max[2], f32(5))

	// Union of transformed bounds across all placements.
	testing.expect_value(t, slots[0].submesh_collider.aabb_min.x, f32(-2))
	testing.expect_value(t, slots[0].submesh_collider.aabb_max.x, f32(3))
	testing.expect_value(t, slots[0].submesh_collider.aabb_min.y, f32(-1))
	testing.expect_value(t, slots[0].submesh_collider.aabb_max.y, f32(5))
	testing.expect_value(t, slots[0].submesh_collider.aabb_min.z, f32(-2))
	testing.expect_value(t, slots[0].submesh_collider.aabb_max.z, f32(5))
}

@(test)
bmodel_all_lod_instances_share_one_slice_range :: proc(t: ^testing.T) {
	// Cooked foliage procedural slots carry one all-LOD placement each. Sharing
	// the placement across LOD slices keeps them identical to the shadow LOD
	// substitution's placement check, so a coarser shadow LOD can reuse the
	// camera instance list.
	slots := make([]Model_Slot, 2)
	defer delete(slots)
	for slot_i in 0 ..< len(slots) {
		slots[slot_i].lod_count = 4
		slots[slot_i].bounds_min = {-1, -1, -1}
		slots[slot_i].bounds_max = {1, 1, 1}
	}
	explicit := [?]formats.BMODEL_Mesh_Instance {
		{mesh_index = 0, flags = 0, rotation = {0, 0, 0, 1}, scale = {1, 1, 1}},
		{mesh_index = 1, flags = 0, rotation = {0, 0, 0, 1}, scale = {1, 1, 1}},
	}
	instances, _, err, ok := loader_expand_mesh_instances(slots, explicit[:], context.allocator)
	defer if instances != nil do delete(instances, context.allocator)
	testing.expectf(t, ok, "expansion succeeds: %s", err)
	if !ok do return
	testing.expect_value(t, len(instances), 2)
	for lod in 0 ..< ASSET_LOD_SLOTS {
		testing.expect_value(t, slots[0].instance_starts[lod], u32(0))
		testing.expect_value(t, slots[0].instance_counts[lod], u32(1))
		testing.expect_value(t, slots[1].instance_starts[lod], u32(1))
		testing.expect_value(t, slots[1].instance_counts[lod], u32(1))
	}
}

@(test)
bmodel_mixed_lod_mask_instances_keep_per_lod_ranges :: proc(t: ^testing.T) {
	// A slot with any LOD-restricted placement keeps its per-LOD ranges so the
	// shadow LOD substitution cannot swap geometry under a different socket set.
	slots := make([]Model_Slot, 1)
	defer delete(slots)
	slots[0].lod_count = 4
	slots[0].bounds_min = {-1, -1, -1}
	slots[0].bounds_max = {1, 1, 1}
	lod0_flag :: (u32(1) << formats.BMODEL_INSTANCE_LOD_SHIFT)
	explicit := [?]formats.BMODEL_Mesh_Instance {
		{mesh_index = 0, flags = 0, rotation = {0, 0, 0, 1}, scale = {1, 1, 1}},
		{mesh_index = 0, flags = lod0_flag, rotation = {0, 0, 0, 1}, scale = {1, 1, 1}, position = {2, 0, 0}},
	}
	instances, _, err, ok := loader_expand_mesh_instances(slots, explicit[:], context.allocator)
	defer if instances != nil do delete(instances, context.allocator)
	testing.expectf(t, ok, "expansion succeeds: %s", err)
	if !ok do return
	testing.expect_value(t, slots[0].instance_starts[0], u32(0))
	testing.expect_value(t, slots[0].instance_starts[1], u32(2))
	testing.expect_value(t, slots[0].instance_starts[2], u32(3))
	testing.expect_value(t, slots[0].instance_counts[0], u32(2))
	testing.expect_value(t, slots[0].instance_counts[1], u32(1))
}
