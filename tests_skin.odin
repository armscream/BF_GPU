// CPU-only tests for per-model clip selection; the GPU half is covered by the
// palette/structure asserts and capture runs.

package BF_GPU

import "core:testing"

@(test)
skin_clip_selection_updates_model :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	gpu.skin_models = make([dynamic]Gpu_Skin_Model, 1)
	gpu.skin_model_clips = make([dynamic]Skin_Model_Clips, 1)
	gpu.skin_model_clips[0].clips = make([dynamic]Skin_Clip, 2)
	gpu.skin_model_clips[0].clips[0] = Skin_Clip {
		name        = "Idle",
		clip_frames = 0x100,
		frame_count = 10,
		sample_rate = 30,
		duration    = 0.3,
	}
	gpu.skin_model_clips[0].clips[1] = Skin_Clip {
		name        = "Run",
		clip_frames = 0x200,
		frame_count = 20,
		sample_rate = 60,
		duration    = 0.6,
	}
	gpu.skin_models[0] = Gpu_Skin_Model {
		is_skinned  = 1,
		frame_count = 1,
		clip_frames = 0x50,
		frame       = 7,
	}
	defer {
		delete(gpu.skin_model_clips[0].clips)
		delete(gpu.skin_model_clips)
		delete(gpu.skin_models)
	}

	testing.expect_value(t, gpu_skin_clip_count(&gpu, 0), 2)
	testing.expect_value(t, gpu_skin_clip_name(&gpu, 0, 1), "Run")
	testing.expect_value(t, gpu_skin_active_clip(&gpu, 0), u32(0))

	testing.expect(t, gpu_skin_select_clip(&gpu, 0, 1))
	testing.expect_value(t, gpu.skin_models[0].clip_frames, u64(0x200))
	testing.expect_value(t, gpu.skin_models[0].frame_count, u32(20))
	testing.expect_value(t, gpu.skin_models[0].sample_rate, f32(60))
	testing.expect_value(t, gpu.skin_models[0].frame, u32(0))
	testing.expect_value(t, gpu_skin_active_clip(&gpu, 0), u32(1))

	// Name matching is case-insensitive and restarts the clip.
	testing.expect(t, gpu_skin_select_clip_by_name(&gpu, 0, "idle"))
	testing.expect_value(t, gpu_skin_active_clip(&gpu, 0), u32(0))

	testing.expect(t, !gpu_skin_select_clip_by_name(&gpu, 0, "missing"))
	testing.expect(t, !gpu_skin_select_clip(&gpu, 0, 2))
	testing.expect(t, !gpu_skin_select_clip(&gpu, Gpu_SKIN_MODEL_ROOT, 0))
}

@(test)
skin_clip_selection_resolves_model_id :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	gpu.model_addresses.data = make([dynamic]Gpu_Model_Addresses, 2)
	gpu.skin_models = make([dynamic]Gpu_Skin_Model, 1)
	gpu.skin_model_clips = make([dynamic]Skin_Model_Clips, 1)
	gpu.skin_model_clips[0].clips = make([dynamic]Skin_Clip, 1)
	gpu.skin_model_clips[0].clips[0] = Skin_Clip {
		name        = "Walk",
		clip_frames = 0x300,
		frame_count = 5,
		sample_rate = 10,
	}
	gpu.model_addresses.data[0].skin_model_index = Gpu_SKIN_MODEL_ROOT
	gpu.model_addresses.data[1].skin_model_index = 0
	defer {
		delete(gpu.skin_model_clips[0].clips)
		delete(gpu.skin_model_clips)
		delete(gpu.skin_models)
		delete(gpu.model_addresses.data)
	}

	testing.expect_value(t, gpu_model_skin_index(&gpu, GPU_Model_ID(0)), Gpu_SKIN_MODEL_ROOT)
	testing.expect_value(t, gpu_model_skin_index(&gpu, GPU_Model_ID(1)), u32(0))
	testing.expect_value(t, gpu_model_skin_index(&gpu, GPU_Model_ID(2)), Gpu_SKIN_MODEL_ROOT)

	testing.expect(t, gpu_model_select_clip_by_name(&gpu, GPU_Model_ID(1), "walk"))
	testing.expect_value(t, gpu.skin_models[0].clip_frames, u64(0x300))
	testing.expect(t, !gpu_model_select_clip(&gpu, GPU_Model_ID(0), 0))
}
