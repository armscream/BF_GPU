// CPU tests for the procedural look-at chain and GPU instance packing.

package BF_GPU

import "core:math"
import "core:testing"
import mth "../../Core/BF_Math"

@(private)
test_look_at_rig :: proc() -> Skin_Model_Source {
	src: Skin_Model_Source
	src.joint_parent = make([]u32, 4)
	src.rest = make([]Gpu_Clip_Frame, 4)
	src.joint_names = make([]string, 4)
	src.joint_aliases = make([]string, 4)
	src.joint_parent[0] = 0xFFFFFFFF
	src.joint_parent[1] = 0
	src.joint_parent[2] = 1
	src.joint_parent[3] = 2
	for i in 0 ..< 4 {
		src.rest[i] = Gpu_Clip_Frame {
			rotation = {0, 0, 0, 1},
			scale    = {1, 1, 1, 1},
		}
	}
	src.joint_names[0] = "mixamorig1:Hips"
	src.joint_names[1] = "mixamorig1:Spine1"
	src.joint_names[2] = "mixamorig1:Neck"
	src.joint_names[3] = "mixamorig1:Head"
	return src
}

@(private)
test_look_at_rig_destroy :: proc(src: ^Skin_Model_Source) {
	delete(src.joint_parent)
	delete(src.rest)
	delete(src.joint_names)
	delete(src.joint_aliases)
	src^ = {}
}

@(private)
test_look_at_head_forward :: proc(
	src: ^Skin_Model_Source,
	slots: []Socket_Slot,
	ovr: ^Look_At_Overrides,
) -> mth.Vec3 {
	world := mth.MAT4_IDENTITY
	for joint in 0 ..< 4 {
		local := socket_blended_local(src, nil, slots, 1, 0, joint, 4, ovr)
		world = mth.mat4_mul(world, local)
	}
	forward := mth.Vec3{-world[8], -world[9], -world[10]}
	return mth.vec3_norm(forward)
}

@(private)
test_look_at_override_angle :: proc(
	ovr: ^Look_At_Overrides,
	joint: u32,
) -> (angle: f32, found: bool) {
	for i in 0 ..< int(ovr.count) {
		if ovr.joint[i] != joint do continue
		q := ovr.rotation[i]
		w := clamp(abs(q.w), f32(0), f32(1))
		return 2 * f32(math.acos(f64(w))), true
	}
	return 0, false
}

@(test)
look_at_solver_aligns_head_and_weights_ancestors :: proc(t: ^testing.T) {
	src := test_look_at_rig()
	defer test_look_at_rig_destroy(&src)
	slots_arr := [1]Socket_Slot{{clip = 0, weight = 1, start = 0}}
	slots := slots_arr[:]

	base_forward := test_look_at_head_forward(&src, slots, nil)
	testing.expect(t, base_forward[2] < -0.999)

	ovr := look_at_compute_overrides(&src, nil, slots, 1, 0, 4, {0, 0, 1}, 1)
	testing.expect_value(t, ovr.count, u32(4))
	forward := test_look_at_head_forward(&src, slots, &ovr)
	testing.expect(t, forward[2] > 0.999)

	hips_angle, hips_found := test_look_at_override_angle(&ovr, 0)
	spine_angle, spine_found := test_look_at_override_angle(&ovr, 1)
	neck_angle, neck_found := test_look_at_override_angle(&ovr, 2)
	head_angle, head_found := test_look_at_override_angle(&ovr, 3)
	testing.expect(t, hips_found && spine_found && neck_found && head_found)
	testing.expect(t, hips_angle > 0)
	testing.expect(t, spine_angle > hips_angle)
	testing.expect(t, neck_angle > spine_angle)
	testing.expect(t, head_angle > 0)

	zero := look_at_compute_overrides(&src, nil, slots, 1, 0, 4, {0, 0, 1}, 0)
	testing.expect_value(t, zero.count, u32(0))

	missing := look_at_compute_overrides(&src, nil, slots, 1, 0, 4, {}, 1)
	testing.expect_value(t, missing.count, u32(0))
}

@(test)
look_at_symbol_alias_and_model_direction :: proc(t: ^testing.T) {
	src := test_look_at_rig()
	defer test_look_at_rig_destroy(&src)
	// Head resolves through the pre-rename alias when no joint name matches.
	src.joint_names[3] = ""
	src.joint_aliases[3] = "mixamorig1:Head"
	slots_arr := [1]Socket_Slot{{clip = 0, weight = 1, start = 0}}
	ovr := look_at_compute_overrides(&src, nil, slots_arr[:], 1, 0, 4, {0, 0, 1}, 1)
	testing.expect_value(t, ovr.count, u32(4))

	// A +90 degree yaw maps world +X to local +Z.
	yaw90 := quaternion(w = f32(math.cos(math.PI * 0.25)), x = 0, y = f32(math.sin(math.PI * 0.25)), z = 0)
	world := mth.mat4_from_trs({}, yaw90, {1, 1, 1})
	local := look_at_model_direction(world, {1, 0, 0})
	testing.expect(t, local[2] > 0.999)
	scaled := look_at_model_direction(world, {5, 0, 0})
	testing.expect(t, scaled[2] > 0.999)
	identity_dir := look_at_model_direction(mth.MAT4_IDENTITY, {0, 0, -2})
	testing.expect(t, identity_dir[2] < -0.999)
}

@(test)
look_at_packs_head_chain_into_gpu_skin_instance :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	gpu.allocator = context.allocator
	entity := Entity{ix = 5, gen = 1}

	gpu.skin_models[0].joint_count = 4
	gpu.skin_sources = make([dynamic]Skin_Model_Source, 1)
	gpu.skin_sources[0] = test_look_at_rig()
	defer {
		test_look_at_rig_destroy(&gpu.skin_sources[0])
		delete(gpu.skin_sources)
	}
	scene.transforms = make([dynamic]Render_Transform, 1)
	defer delete(scene.transforms)
	scene.transforms[0].world = mth.MAT4_IDENTITY
	scene.instances[0].transform_index = 0
	// Keep the rig on its rest pose; the override chain supplies the pose.
	gpu.skin_model_clips[0].clips[0].frame_count = 0

	gpu_skin_update(&gpu, &scene)
	testing.expect(t, anim_gpu_set_look_at(&gpu, entity, {0, 0, 1}, 1))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].look_at_count, u32(4))

	head_slot := -1
	for i in 0 ..< int(gpu.skin_instances[0].look_at_count) {
		if gpu.skin_instances[0].look_at_joint[i] == 3 {
			head_slot = i
			break
		}
	}
	testing.expect(t, head_slot >= 0)
	if head_slot >= 0 {
		w := gpu.skin_instances[0].look_at_rotation[head_slot * 4 + 3]
		testing.expect(t, abs(w) < 0.99)
	}

	testing.expect(t, anim_gpu_set_look_at(&gpu, entity, {0, 0, 0}, 0))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.skin_instances[0].look_at_count, u32(0))
}
