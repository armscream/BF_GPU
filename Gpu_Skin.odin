// Engine/src/Modules/BF_GPU/Gpu_Skin.odin
//
// GPU-side skinning contract shared with Shaders/Passes/Animation/SkinPalette.comp.
//
// A skinned mesh asset owns one `Gpu_Skin_Model` entry. The batched palette
// pass dispatches one workgroup per entry and writes a 3x4 palette per joint.
// Instances of the asset share that palette; the clip keeps its own skeleton
// id so it can drive any mesh bound to the same rig.

package BF_GPU

import "core:strings"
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

// Host-side clip record. One entry per cooked `.bANIM` bound to a skeleton;
// `clip_frames` is the device address of that clip's dense frame grid. Names
// are owned by the GPU scene allocator so a clip can be selected by name.
Skin_Clip :: struct {
	name:        string,
	clip_frames: u64,
	frame_count: u32,
	sample_rate: f32,
	duration:    f32,
}

// Clip table parallel to GPU_Scene.skin_models. `active` selects the clip the
// palette pass samples; the clock restarts on every selection change.
Skin_Model_Clips :: struct {
	clips:         [dynamic]Skin_Clip,
	active:        u32,
	clock_start:   time.Tick,
	clock_started: bool,
}

// gpu_model_skin_index resolves a GPU model id to its Gpu_Skin_Model entry.
// Static models return Gpu_SKIN_MODEL_ROOT.
gpu_model_skin_index :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID) -> u32 {
	if gpu == nil do return Gpu_SKIN_MODEL_ROOT
	if u32(model) >= u32(len(gpu.model_addresses.data)) do return Gpu_SKIN_MODEL_ROOT
	return gpu.model_addresses.data[u32(model)].skin_model_index
}

// gpu_skin_clip_count reports how many clips were cooked for a skinned model.
gpu_skin_clip_count :: proc(gpu: ^GPU_Scene, skin_index: u32) -> int {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return 0
	if skin_index >= u32(len(gpu.skin_model_clips)) do return 0
	return len(gpu.skin_model_clips[skin_index].clips)
}

// gpu_skin_clip_name returns the display name of one clip ("" when invalid).
gpu_skin_clip_name :: proc(gpu: ^GPU_Scene, skin_index, clip_index: u32) -> string {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return ""
	if skin_index >= u32(len(gpu.skin_model_clips)) do return ""
	clips := gpu.skin_model_clips[skin_index].clips
	if clip_index >= u32(len(clips)) do return ""
	return clips[clip_index].name
}

// gpu_skin_active_clip reports the selected clip index (0 when the model has
// no cooked clip and plays its rest pose).
gpu_skin_active_clip :: proc(gpu: ^GPU_Scene, skin_index: u32) -> u32 {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return 0
	if skin_index >= u32(len(gpu.skin_model_clips)) do return 0
	return gpu.skin_model_clips[skin_index].active
}

// gpu_skin_select_clip points the model at `clip_index`'s frame grid and
// restarts its clock. The skin table is uploaded every frame, so the change is
// visible on the next frame without touching the GPU buffers.
gpu_skin_select_clip :: proc(gpu: ^GPU_Scene, skin_index, clip_index: u32) -> bool {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return false
	if skin_index >= u32(len(gpu.skin_models)) || skin_index >= u32(len(gpu.skin_model_clips)) {
		return false
	}
	mc := &gpu.skin_model_clips[skin_index]
	if clip_index >= u32(len(mc.clips)) do return false

	clip := &mc.clips[clip_index]
	model := &gpu.skin_models[skin_index]
	model.clip_frames = clip.clip_frames
	model.frame_count = clip.frame_count
	model.sample_rate = clip.sample_rate
	model.duration = clip.duration
	model.frame = 0

	mc.active = clip_index
	mc.clock_start = time.tick_now()
	mc.clock_started = true
	return true
}

// gpu_skin_select_clip_by_name matches a clip name case-insensitively.
gpu_skin_select_clip_by_name :: proc(gpu: ^GPU_Scene, skin_index: u32, name: string) -> bool {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return false
	if skin_index >= u32(len(gpu.skin_model_clips)) do return false
	clips := gpu.skin_model_clips[skin_index].clips
	for clip, i in clips {
		if strings.equal_fold(clip.name, name) {
			return gpu_skin_select_clip(gpu, skin_index, u32(i))
		}
	}
	return false
}

// gpu_model_select_clip / gpu_model_select_clip_by_name resolve the model id
// to its skin entry first, for callers that hold a GPU_Model_ID.
gpu_model_select_clip :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID, clip_index: u32) -> bool {
	return gpu_skin_select_clip(gpu, gpu_model_skin_index(gpu, model), clip_index)
}

gpu_model_select_clip_by_name :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID, name: string) -> bool {
	return gpu_skin_select_clip_by_name(gpu, gpu_model_skin_index(gpu, model), name)
}

// gpu_skin_advance moves every skinned asset's sampled clip frame from wall
// time. The palette pass reads `frame` next; a model without a clip keeps its
// static rest sample (frame 0). Called from the upload pass before the skin
// table is copied.
gpu_skin_advance :: proc(gpu: ^GPU_Scene) {
	if gpu == nil || len(gpu.skin_models) == 0 do return
	for i in 0 ..< len(gpu.skin_models) {
		model := &gpu.skin_models[i]
		if model.frame_count <= 1 || model.sample_rate <= 0 do continue
		if i >= len(gpu.skin_model_clips) do continue

		mc := &gpu.skin_model_clips[i]
		if !mc.clock_started {
			mc.clock_start = time.tick_now()
			mc.clock_started = true
		}
		elapsed := f32(time.duration_seconds(time.tick_since(mc.clock_start)))
		model.frame = u32(elapsed * model.sample_rate) % model.frame_count
	}
}
