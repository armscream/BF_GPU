// CPU-only tests for per-entity GPU skin playback. The palette pass itself is
// covered by the struct asserts and capture runs.

package BF_GPU

import "core:testing"
import "core:time"

@(private)
test_skin_scene :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene, clip_count: int) {
	gpu.skin_models = make([dynamic]Gpu_Skin_Model, 1)
	gpu.skin_models[0] = Gpu_Skin_Model {
		joint_count = 2,
		clip_count  = u32(clip_count),
		is_skinned  = 1,
	}
	gpu.skin_model_clips = make([dynamic]Skin_Model_Clips, 1)
	gpu.skin_model_clips[0].clips = make([dynamic]Skin_Clip, clip_count)
	if clip_count > 0 {
		gpu.skin_model_clips[0].clips[0] = Skin_Clip {
			name        = "Idle",
			frame_count = 10,
			sample_rate = 30,
			table_index = 0,
		}
	}
	if clip_count > 1 {
		gpu.skin_model_clips[0].clips[1] = Skin_Clip {
			name        = "Run",
			frame_count = 20,
			sample_rate = 60,
			table_index = 1,
		}
	}
	gpu.skin_clip_table = make([dynamic]Gpu_Skin_Clip, clip_count)
	gpu.model_addresses.data = make([dynamic]Gpu_Model_Addresses, 1)
	gpu.model_addresses.data[0].skin_model_index = 0
	gpu.skin_playbacks = make(map[u32]Skin_Playback)
	gpu.anim_state_cpu = make(map[u32]Anim_State_CPU)
	gpu.skin_epoch = time.tick_now()
	gpu.skin_epoch_ready = true

	scene.instances = make([dynamic]Render_Instance, 1)
	scene.instances[0] = Render_Instance {
		entity    = Entity{ix = 5, gen = 1},
		gpu_model = GPU_Model_ID(0),
		flags     = {.Live},
	}
}

@(private)
test_skin_scene_destroy :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	for &mc in gpu.skin_model_clips do delete(mc.clips)
	delete(gpu.skin_model_clips)
	delete(gpu.skin_models)
	delete(gpu.skin_clip_table)
	delete(gpu.skin_instances)
	delete(gpu.skin_slot_list)
	delete(gpu.anim_params)
	delete(gpu.anim_state_inputs)
	delete(gpu.anim_graphs)
	delete(gpu.skin_instance_sparse)
	delete(gpu.entity_skin_model)
	delete(gpu.skin_playbacks)
	if gpu.look_at_states != nil do delete(gpu.look_at_states)
	delete(gpu.anim_state_cpu)
	delete(gpu.model_addresses.data)
	delete(scene.instances)
}

@(test)
gpu_skin_update_builds_per_instance_playback :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)

	gpu_skin_update(&gpu, &scene)

	testing.expect_value(t, gpu.skin_instance_count, u32(1))
	testing.expect_value(t, gpu.skin_instances[0].skin_model_index, u32(0))
	testing.expect_value(t, gpu.skin_instances[0].palette_base, u32(0))
	testing.expect_value(t, gpu.skin_instances[0].joint_count, u32(2))
	testing.expect_value(t, gpu.skin_instances[0].clip_count, u32(1))
	testing.expect_value(t, gpu.skin_instances[0].clip_index[0], u32(0))
	testing.expect_value(t, gpu.skin_instances[0].clip_weight[0], f32(1))
	testing.expect_value(t, gpu.skin_instance_sparse[5], u32(0))
	testing.expect_value(t, gpu.skin_palette_joints, u32(2))
	testing.expect_value(t, gpu.skin_max_joints, u32(2))
	testing.expect(t, gpu.skin_model_clips[0].clips[0].needed)
}

@(test)
gpu_entity_playback_selects_and_blends_clips :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)

	testing.expect(t, gpu_entity_play_clip(&gpu, entity, 1))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].clip_index[0], u32(1))
	testing.expect_value(t, gpu.skin_instances[0].clip_count, u32(1))

	testing.expect(t, gpu_entity_play_clip_by_name(&gpu, entity, "idle"))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].clip_index[0], u32(0))

	testing.expect(t, gpu_entity_blend_clips(&gpu, entity, []u32{0, 1}, []f32{0.25, 0.75}))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].clip_count, u32(2))
	testing.expect_value(t, gpu.skin_instances[0].clip_index[0], u32(0))
	testing.expect_value(t, gpu.skin_instances[0].clip_index[1], u32(1))
	testing.expect_value(t, gpu.skin_instances[0].clip_weight[1], f32(0.75))

	testing.expect(t, !gpu_entity_play_clip(&gpu, entity, 2))
	testing.expect(t, !gpu_entity_play_clip_by_name(&gpu, entity, "missing"))
	testing.expect(t, !gpu_entity_blend_clips(&gpu, entity, []u32{0, 1, 0, 1, 0}, []f32{1, 1, 1, 1, 1}))
}

@(test)
gpu_skin_update_accumulates_palette_blocks :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 1)
	defer test_skin_scene_destroy(&gpu, &scene)

	delete(scene.instances)
	scene.instances = make([dynamic]Render_Instance, 2)
	scene.instances[0] = Render_Instance {
		entity    = Entity{ix = 7, gen = 1},
		gpu_model = GPU_Model_ID(0),
		flags     = {.Live},
	}
	scene.instances[1] = Render_Instance {
		entity    = Entity{ix = 8, gen = 1},
		gpu_model = GPU_Model_ID(0),
		flags     = {.Live},
	}

	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instance_count, u32(2))
	testing.expect_value(t, gpu.skin_instances[0].palette_base, u32(0))
	testing.expect_value(t, gpu.skin_instances[1].palette_base, u32(2))
	testing.expect_value(t, gpu.skin_palette_joints, u32(4))
}
