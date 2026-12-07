// Engine/src/Modules/BF_GPU/tests_scene_bounds.odin
//
// Pins the three inputs the auto-framing camera relies on: the store fallback
// for an instance extraction has not linked yet, the conservative extent for a
// skinned model whose world transform carries the node's unit scale, and the
// plain world transform for a static model.

package BF_GPU

import "core:testing"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"

@(private)
bounds_test_trs :: proc(position: mth.Vec3, scale: f32) -> mth.Mat4 {
	m := mth.MAT4_IDENTITY
	m[0] = scale
	m[5] = scale
	m[10] = scale
	m[12] = position.x
	m[13] = position.y
	m[14] = position.z
	return m
}

@(private)
bounds_test_add :: proc(
	s: ^Module_State,
	asset: Asset_ID,
	world: mth.Mat4,
	spatial: mth.AABB,
	gpu_model: GPU_Model_ID,
) {
	append(&s.scene.instances, Render_Instance {
		gpu_model      = gpu_model,
		transform_index = u32(len(s.scene.transforms)),
		spatial_index  = u32(len(s.scene.spatial)),
		flags          = {.Live},
	})
	append(&s.scene.origins, Render_Instance_Origin {
		model = {id = asset, type = .Model},
	})
	append(&s.scene.transforms, Render_Transform{world = world})
	append(&s.scene.spatial, Render_Spatial_Metadata{bounds = spatial})
}

@(private)
bounds_test_begin :: proc(t: ^testing.T) -> Module_State {
	s: Module_State
	render_scene_init(&s.scene)
	if !gpu_store_init(&s.store) do testing.fail(t)
	return s
}

@(test)
scene_bounds_fall_back_to_the_source_asset :: proc(t: ^testing.T) {
	s := bounds_test_begin(t)
	defer {
		render_scene_destroy(&s.scene)
		gpu_store_destroy(&s.store)
	}

	asset := Asset_ID(7)
	_ = gpu_model_register(&s.store, asset, GPU_Model {
		bounds = {min = {-1, 0, -1}, max = {1, 2, 1}},
	})

	// Extraction has not resolved the instance yet (gpu_model invalid) and the
	// spatial box is a point, so only the origin-asset lookup can supply the
	// extent.
	bounds_test_add(&s, asset, mth.MAT4_IDENTITY, {}, GPU_MODEL_INVALID)
	renderer_update_scene_bounds(&s)

	testing.expect(t, s.scene_bounds_valid)
	testing.expect_value(t, s.scene_bounds_min, mth.Vec3{-1, 0, -1})
	testing.expect_value(t, s.scene_bounds_max, mth.Vec3{1, 2, 1})
}

@(test)
skinned_bounds_keep_the_cooked_extent_under_a_unit_scale :: proc(t: ^testing.T) {
	s := bounds_test_begin(t)
	defer {
		render_scene_destroy(&s.scene)
		gpu_store_destroy(&s.store)
	}

	// The cooked inverse bind carries the node's 100x unit scale, so the world
	// transform below scales the model payload to 1% even though the character
	// renders full size. Framing must not lock onto that sliver.
	model := GPU_Model {
		bounds = {min = {-1, 0, -1}, max = {1, 2, 1}},
		flags  = formats.BMODEL_FLAG_SKINNED,
	}
	model_id := gpu_model_register(&s.store, Asset_ID(9), model)
	world := bounds_test_trs({0, 0, 0}, 0.01)
	bounds_test_add(&s, Asset_ID(9), world, aabb_transform(model.bounds, world), model_id)

	renderer_update_scene_bounds(&s)

	testing.expect(t, s.scene_bounds_valid)
	testing.expect_value(t, s.scene_bounds_min, mth.Vec3{-1, 0, -1})
	testing.expect_value(t, s.scene_bounds_max, mth.Vec3{1, 2, 1})
}

@(test)
static_bounds_use_the_world_transform :: proc(t: ^testing.T) {
	s := bounds_test_begin(t)
	defer {
		render_scene_destroy(&s.scene)
		gpu_store_destroy(&s.store)
	}

	model := GPU_Model {
		bounds = {min = {-1, 0, -1}, max = {1, 2, 1}},
		flags  = formats.BMODEL_FLAG_STATIC,
	}
	model_id := gpu_model_register(&s.store, Asset_ID(11), model)
	world := bounds_test_trs({5, 0, 0}, 2)
	bounds_test_add(&s, Asset_ID(11), world, aabb_transform(model.bounds, world), model_id)

	renderer_update_scene_bounds(&s)

	testing.expect(t, s.scene_bounds_valid)
	testing.expect_value(t, s.scene_bounds_min, mth.Vec3{3, 0, -2})
	testing.expect_value(t, s.scene_bounds_max, mth.Vec3{7, 4, 2})
}
