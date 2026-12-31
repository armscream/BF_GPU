// Engine/src/Modules/BF_GPU/tests_material_reload.odin
//
// Material graph rebakes update the shared material container in place. These
// tests pin the two host-side refresh steps a reload relies on: the dense
// shader pool entry is replaced for the same GPU material id, and mesh
// allocations referencing that material pick up a changed compact class.
package BF_GPU

import "core:testing"
import mth "../../Core/BF_Math"

@(test)
material_sync_refreshes_dense_pool_in_place :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, GPU_Runtime_Settings{})
	defer gpu_scene_destroy(&gpu)

	store: GPU_Resource_Store
	if !gpu_store_init(&store) do testing.fail(t)
	defer gpu_store_destroy(&store)

	asset := Asset_ID(0x4D41_5401)
	cooked := Cooked_Material_Asset {
		base_colour   = mth.Vec4{0.5, 0.5, 0.5, 1},
		metalness     = 0.1,
		roughness     = 0.8,
		ao_strength   = 1,
	}
	id := gpu_asset_sync_material_slot(&store, asset, 0, "Reloaded", &cooked)
	testing.expect(t, id != GPU_MATERIAL_INVALID)
	dense := gpu_scene_register_material(&gpu, &store, id)
	testing.expect(t, dense != 0xFFFFFFFF)

	cooked.base_colour = mth.Vec4{0.9, 0.1, 0.2, 1}
	cooked.metalness = 0.75
	cooked.roughness = 0.2
	cooked.double_sided = true
	updated := gpu_asset_sync_material_slot(&store, asset, 0, "Reloaded", &cooked)
	testing.expect_value(t, updated, id)
	updated_dense := gpu_scene_register_material(&gpu, &store, id)
	testing.expect_value(t, updated_dense, dense)

	entry := gpu.materials.data[dense]
	testing.expect_value(t, entry.color.x, f32(0.9))
	testing.expect_value(t, entry.metalness, f32(0.75))
	testing.expect_value(t, entry.roughness, f32(0.2))
	testing.expect(t, entry.packed_flags & MATERIAL_FLAG_DOUBLE_SIDED != 0, "double-sided flag refreshes")
}

@(test)
material_reload_refreshes_mesh_allocation_class :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, GPU_Runtime_Settings{})
	defer gpu_scene_destroy(&gpu)

	store: GPU_Resource_Store
	if !gpu_store_init(&store) do testing.fail(t)
	defer gpu_store_destroy(&store)

	asset := Asset_ID(0x4D41_5402)
	cooked := Cooked_Material_Asset {
		base_colour = mth.Vec4{0.5, 0.5, 0.5, 1},
		metalness   = 0.0,
		roughness   = 0.8,
		ao_strength = 1,
	}
	id := gpu_asset_sync_material_slot(&store, asset, 0, "Flags", &cooked)
	testing.expect(t, id != GPU_MATERIAL_INVALID)
	_ = gpu_scene_register_material(&gpu, &store, id)

	// One model allocation with one mesh allocation per LOD slot.
	model_id := gpu_model_register(&store, Asset_ID(0x4D4F_4401), GPU_Model {
		meshes_offset = 1,
		meshes_count  = 1,
	})
	mesh_id := gpu_mesh_register(&store, Asset_ID(0x4D45_5301), GPU_Mesh {
		material = id,
	})
	if store.models[u32(model_id)].meshes_offset == 0 {
		store.models[u32(model_id)].meshes_offset = u32(mesh_id)
	}
	append(&gpu.model_allocations.data, Gpu_Model_Allocation {
		max_instances     = 1,
		mesh_alloc_offset = 0,
		mesh_alloc_count  = ASSET_LOD_SLOTS,
	})
	for _ in 0 ..< ASSET_LOD_SLOTS {
		append(&gpu.mesh_allocations.data, Gpu_Mesh_Allocation {
			material_class = COMPACT_CLASS_OPAQUE_BACK,
			shadow_class   = SHADOW_CASTER_CLASS_SOLID,
		})
	}
	gpu.mesh_allocations.dense_used = u32(len(gpu.mesh_allocations.data))

	loader_refresh_material_allocations(&store, &gpu, id)
	testing.expect_value(t, gpu.mesh_allocations.data[0].material_class, COMPACT_CLASS_OPAQUE_BACK)
	testing.expect_value(t,
		gpu.mesh_allocations.data[0].shadow_class,
		SHADOW_CASTER_CLASS_SOLID | (SHADOW_CULL_BACK << SHADOW_CULL_SHIFT))

	cooked.transparent = true
	updated := gpu_asset_sync_material_slot(&store, asset, 0, "Flags", &cooked)
	testing.expect_value(t, updated, id)
	_ = gpu_scene_register_material(&gpu, &store, id)
	loader_refresh_material_allocations(&store, &gpu, id)
	for lod in 0 ..< ASSET_LOD_SLOTS {
		testing.expect_value(t, gpu.mesh_allocations.data[lod].material_class, COMPACT_CLASS_TRANSPARENT)
		testing.expect_value(t, gpu.mesh_allocations.data[lod].shadow_class, SHADOW_CASTER_CLASS_SOLID | SHADOW_CASTER_CLASS_ALPHA)
	}

	cooked.transparent = false
	cooked.double_sided = true
	updated = gpu_asset_sync_material_slot(&store, asset, 0, "Flags", &cooked)
	testing.expect_value(t, updated, id)
	_ = gpu_scene_register_material(&gpu, &store, id)
	loader_refresh_material_allocations(&store, &gpu, id)
	for lod in 0 ..< ASSET_LOD_SLOTS {
		testing.expect_value(t, gpu.mesh_allocations.data[lod].material_class, COMPACT_CLASS_OPAQUE_NONE)
		testing.expect_value(t, gpu.mesh_allocations.data[lod].shadow_class, SHADOW_CASTER_CLASS_SOLID)
	}
}
