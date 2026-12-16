package BF_GPU

import "core:math"
import "core:testing"
import Core "../../Core"

@(test)
animation_service_plays_named_clip_and_controls_rate :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)

	run := Core.Animation_Playback_Desc{clip = "Run", loop = true, speed = 2, start_time = 0.5}
	testing.expect(t, anim_gpu_play_clip(&gpu, entity, &run))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].clip_index[0], u32(1))
	testing.expect_value(t, gpu.skin_instances[0].clip_count, u32(1))
	testing.expect_value(t, gpu.skin_instances[0].play_rate, f32(2))

	testing.expect(t, anim_gpu_pause(&gpu, entity, true))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].play_rate, f32(0))
	testing.expect(t, anim_gpu_pause(&gpu, entity, false))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].play_rate, f32(2))

	testing.expect(t, anim_gpu_set_speed(&gpu, entity, 3))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].play_rate, f32(3))
	testing.expect(t, anim_gpu_set_time(&gpu, entity, 1))
	now := gpu_skin_now(&gpu)
	start := gpu.skin_playbacks[u32(entity.ix)].start[0]
	testing.expect(t, math.abs(start - (now - 1.0 / 3.0)) < 0.01)

	samples := [2]Core.Animation_Clip_Sample {
		{clip = "Idle", weight = 0.25},
		{clip = "Run", weight = 0.75},
	}
	testing.expect(t, anim_gpu_blend_clips(&gpu, entity, raw_data(samples[:]), 2, 1))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].clip_count, u32(2))
	testing.expect_value(t, gpu.skin_instances[0].clip_index[0], u32(0))
	testing.expect_value(t, gpu.skin_instances[0].clip_index[1], u32(1))
	testing.expect_value(t, gpu.skin_instances[0].clip_weight[1], f32(0.75))

	missing := Core.Animation_Playback_Desc{clip = "Missing"}
	testing.expect(t, !anim_gpu_play_clip(&gpu, entity, &missing))
}
