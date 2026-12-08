// BF_GPU/tests_asset_lod.odin
//
// Pins the per-asset LOD profile fold: a profile published by the editor must
// reach the model allocation the GPU selector reads. This is the wiring behind
// the Inspector's Culling Settings, so a regression here silently makes
// "View LOD" change nothing.

package BF_GPU

import "core:testing"
import Core "../../Core"

@(test)
asset_lod_apply_writes_pinned_override :: proc(t: ^testing.T) {
	gpu: GPU_Scene
	gpu_scene_init(&gpu, GPU_Runtime_Settings{lod_count = 4})
	defer gpu_scene_destroy(&gpu)

	store: GPU_Resource_Store
	if !gpu_store_init(&store) do testing.fail(t)
	defer gpu_store_destroy(&store)

	asset := Core.Asset_ID(0xA55E7)
	model_id := gpu_model_register(&store, asset, GPU_Model{})
	testing.expect(t, model_id == GPU_Model_ID(1))

	// loader_build_allocations appends one allocation per model registration;
	// the selector indexes it as model_id - 1.
	append(&gpu.model_allocations.data, Gpu_Model_Allocation {
		max_instances = 1,
		lod_count     = 4,
		lod_override  = Core.ASSET_LOD_AUTO,
	})

	profile := Core.Asset_LOD_Settings {
		lod_bias      = 2,
		cull_distance = 50,
		lod_override  = 1,
	}
	set_asset_lod_settings(asset, profile)
	asset_lod_apply(&gpu, &store)

	alloc := &gpu.model_allocations.data[0]
	testing.expect_value(t, alloc.lod_override, u32(1))
	testing.expect_value(t, alloc.lod_bias, f32(2))
	testing.expect_value(t, alloc.cull_distance, f32(50))
}
