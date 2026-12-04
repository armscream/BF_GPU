// CPU-only tests for the GPU animation blend program. The blend pass itself is
// covered by the shader stride assert and capture runs; these tests cover the
// host authoring API and the per-slot lowering.

package BF_GPU

import "core:testing"

@(test)
gpu_anim_blend_1d_sorts_samples :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	// Unsorted input: the API must pair clips with sorted thresholds.
	testing.expect(t, gpu_entity_set_blend_1d(&gpu, entity, []u32{1, 0}, []f32{0.75, 0.25}, 0.4))

	pb := gpu.skin_playbacks[u32(entity.ix)]
	testing.expect_value(t, pb.mode, ANIM_MODE_BLEND_1D)
	testing.expect_value(t, pb.sample_count, u32(2))
	testing.expect_value(t, pb.blend_x, f32(0.4))
	testing.expect_value(t, pb.thresholds[0], f32(0.25))
	testing.expect_value(t, pb.samples[0], u32(0))
	testing.expect_value(t, pb.thresholds[1], f32(0.75))
	testing.expect_value(t, pb.samples[1], u32(1))
}

@(test)
gpu_skin_update_lowers_blend_program :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	testing.expect(t, gpu_entity_set_blend_1d(&gpu, entity, []u32{0, 1}, []f32{0.0, 1.0}, 0.25))
	gpu_skin_update(&gpu, &scene)

	params := gpu.anim_params[0]
	testing.expect_value(t, params.mode, ANIM_MODE_BLEND_1D)
	testing.expect_value(t, params.sample_count, u32(2))
	testing.expect_value(t, params.blend_x, f32(0.25))
	testing.expect_value(t, params.samples[0], u32(0))
	testing.expect_value(t, params.samples[1], u32(1))
	testing.expect_value(t, params.thresholds[1], f32(1.0))
}

@(test)
gpu_anim_rejects_bad_blend_input :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	// Clip 2 is out of range for a two-clip model.
	testing.expect(t, !gpu_entity_set_blend_1d(&gpu, entity, []u32{0, 2}, []f32{0.0, 1.0}, 0.5))
	// Mismatched array lengths.
	testing.expect(t, !gpu_entity_set_blend_1d(&gpu, entity, []u32{0, 1}, []f32{0.0}, 0.5))
	// 2D blends cap at the four palette slots.
	testing.expect(t, !gpu_entity_set_blend_2d(
		&gpu, entity,
		[]u32{0, 1, 0, 1, 0},
		[]f32{0, 1, 0, 1, 0},
		[]f32{0, 0, 1, 1, 0},
		0.5, 0.5,
	))
}

@(test)
gpu_entity_clear_blend_restores_direct :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	testing.expect(t, gpu_entity_set_blend_2d(
		&gpu, entity,
		[]u32{0, 1},
		[]f32{0, 1},
		[]f32{0, 0},
		0.5, 0.0,
	))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].mode, ANIM_MODE_BLEND_2D)

	testing.expect(t, gpu_entity_clear_blend(&gpu, entity))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].mode, ANIM_MODE_DIRECT)
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].sample_count, u32(0))
}
