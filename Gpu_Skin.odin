// Engine/src/Modules/BF_GPU/Gpu_Skin.odin
//
// GPU-side skinning contract shared with Shaders/Passes/Animation/SkinPalette.comp.
//
// A skinned mesh asset owns one `Gpu_Skin_Model` entry. The batched palette
// pass dispatches one workgroup per entry and writes a 3x4 palette per joint.
// Instances of the asset share that palette; the clip keeps its own skeleton
// id so it can drive any mesh bound to the same rig.

package BF_GPU

import "core:time"

// x = parent joint index (0xFFFFFFFF for a root); yzw reserved.
Gpu_Skeleton_Joint :: struct {
	meta: [4]u32,
}

// Rest-pose local TRS; rotation is a quaternion (x, y, z, w).
Gpu_Skeleton_Rest :: struct {
	position: [4]f32,
	rotation: [4]f32,
	scale:    [4]f32,
}

// Clip sample; same layout as the rest pose so one decoder handles both.
Gpu_Clip_Frame :: struct {
	position: [4]f32,
	rotation: [4]f32,
	scale:    [4]f32,
}

// One joint's 3x4 skinning matrix (three columns of four floats).
Gpu_Skin_Palette :: struct {
	m: [12]f32,
}

Gpu_SKIN_MODEL_ROOT :: u32(0xFFFFFFFF)

// Gpu_Skin_Model mirrors Shaders/Passes/Animation/SkinPalette.comp::GpuSkinModel.
Gpu_Skin_Model :: struct {
	skeleton_joints:       u64,
	skeleton_rest:         u64,
	skeleton_inverse_bind: u64,
	clip_frames:           u64,
	skin_data:             u64,
	palette:               u64,
	joint_count:           u32,
	frame_count:           u32,
	sample_rate:           f32,
	duration:              f32,
	frame:                 u32,
	is_skinned:            u32,
	palette_base:          u32,
	pad0:                  u32,
}

#assert(size_of(Gpu_Skeleton_Joint) == 16)
#assert(size_of(Gpu_Skeleton_Rest) == 48)
#assert(size_of(Gpu_Clip_Frame) == 48)
#assert(size_of(Gpu_Skin_Palette) == 48)
#assert(size_of(Gpu_Skin_Model) == 80)

// gpu_skin_advance moves every skinned asset's sampled clip frame from wall
// time. The palette pass reads `frame` next; a model without a clip keeps its
// static rest sample (frame 0). Called from the upload pass before the skin
// table is copied.
gpu_skin_advance :: proc(gpu: ^GPU_Scene) {
	if gpu == nil || len(gpu.skin_models) == 0 do return
	if !gpu.skin_clock_started {
		gpu.skin_clock_start = time.tick_now()
		gpu.skin_clock_started = true
	}
	elapsed := f32(time.duration_seconds(time.tick_since(gpu.skin_clock_start)))
	for &model in gpu.skin_models {
		if model.frame_count <= 1 || model.sample_rate <= 0 do continue
		frame := u32(elapsed * model.sample_rate)
		model.frame = frame % model.frame_count
	}
}
