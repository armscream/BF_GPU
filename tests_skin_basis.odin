// CPU tests for +Z-facing rig normalization at skin load.

package BF_GPU

import "core:math"
import "core:testing"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"

@(private = "file")
Basis_Test_Rig :: struct {
	view:      formats.Bsk_View,
	strings:   [dynamic]u8,
	name_off:  [dynamic]u32,
	joints:    [dynamic]formats.BSK_Joint,
	locals:    [dynamic]formats.BSK_Transform,
	ibms:      [dynamic]formats.BSK_Mat4,
}

@(private = "file")
basis_test_quat :: proc(q: [4]f32) -> quaternion128 {
	return quaternion(w = q[3], x = q[0], y = q[1], z = q[2])
}

@(private = "file")
basis_test_add_name :: proc(rig: ^Basis_Test_Rig, name: string) -> u32 {
	off := u32(len(rig.strings))
	for ch in name do append(&rig.strings, u8(ch))
	append(&rig.strings, 0)
	return off
}

// basis_test_rig builds a 6-joint humanoid: Root -> Hips -> {Head -> HeadTop,
// LeftFoot -> LeftToeBase}. `facing` is the rest-pose toe direction (+1 = +Z).
@(private = "file")
basis_test_rig :: proc(rig: ^Basis_Test_Rig, facing: f32) {
	rig^ = {}

	specs := []struct {
		name:   string,
		parent: u32,
		pos:    [3]f32,
	}{
		{"mixamorig1:Root", formats.BSK_JOINT_ROOT, {0, 0, 0}},
		{"mixamorig1:Hips", 0, {0, 0.1, 0}},
		{"mixamorig1:Head", 1, {0, 0.5, 0}},
		{"mixamorig1:HeadTop_End", 2, {0, 0.2, 0.1}},
		{"mixamorig1:LeftFoot", 1, {0.2, -0.9, 0}},
		{"mixamorig1:LeftToeBase", 4, {0, 0, 0.15 * facing}},
	}
	for spec in specs {
		off := basis_test_add_name(rig, spec.name)
		append(&rig.name_off, off)
		append(&rig.joints, formats.BSK_Joint{parent = spec.parent})
		append(&rig.locals, formats.BSK_Transform{
			position = spec.pos,
			rotation = {0, 0, 0, 1},
			scale    = {1, 1, 1},
		})
		append(&rig.ibms, formats.BSK_Mat4{m = {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}})
	}
	rig.view.header.joint_count = u32(len(rig.joints))
	rig.view.strings = rig.strings[:]
	rig.view.joints = rig.joints[:]
	rig.view.local = rig.locals[:]
	rig.view.inverse_bind = rig.ibms[:]
	rig.view.joint_name_offsets = rig.name_off[:]
}

@(private = "file")
basis_test_destroy :: proc(rig: ^Basis_Test_Rig) {
	delete(rig.strings)
	delete(rig.name_off)
	delete(rig.joints)
	delete(rig.locals)
	delete(rig.ibms)
	rig^ = {}
}

@(private = "file")
basis_test_global :: proc(rig: ^Basis_Test_Rig, joint: int) -> (pos: mth.Vec3, rot: quaternion128) {
	rot = quaternion(w = 1, x = 0, y = 0, z = 0)
	chain: [16]int
	count := 0
	cur := joint
	for count < len(chain) {
		chain[count] = cur
		count += 1
		parent := rig.view.joints[cur].parent
		if parent == formats.BSK_JOINT_ROOT || int(parent) == cur do break
		cur = int(parent)
	}
	for i := count - 1; i >= 0; i -= 1 {
		local := rig.view.local[chain[i]]
		lpos := mth.Vec3{local.position[0], local.position[1], local.position[2]}
		lrot := basis_test_quat(local.rotation)
		m := mth.mat4_from_trs({}, rot, {1, 1, 1})
		pos += {
			m[0] * lpos[0] + m[4] * lpos[1] + m[8] * lpos[2],
			m[1] * lpos[0] + m[5] * lpos[1] + m[9] * lpos[2],
			m[2] * lpos[0] + m[6] * lpos[1] + m[10] * lpos[2],
		}
		rot = mth.quat_mul(rot, lrot)
	}
	return
}

@(private = "file")
basis_test_expect_180_y :: proc(t: ^testing.T, m: [16]f32) {
	testing.expect(t, math.abs(m[0] + 1) < 1e-5)
	testing.expect(t, math.abs(m[5] - 1) < 1e-5)
	testing.expect(t, math.abs(m[10] + 1) < 1e-5)
	testing.expect(t, math.abs(m[15] - 1) < 1e-5)
}

@(test)
skin_rig_basis_normalizes_plus_z_rig :: proc(t: ^testing.T) {
	rig: Basis_Test_Rig
	basis_test_rig(&rig, 1)
	defer basis_test_destroy(&rig)

	original: [6]formats.BSK_Transform
	for i in 0 ..< 6 do original[i] = rig.view.local[i]

	fix := skin_rig_basis_fix_plan(&rig.view)
	testing.expect(t, fix.flip, "+Z-facing rig detected")
	testing.expect_value(t, fix.root_count, 1)
	testing.expect_value(t, fix.roots[0], 0)
	testing.expect_value(t, fix.head, 2)
	testing.expect_value(t, fix.head_child_count, 1)
	testing.expect_value(t, fix.head_children[0], 3)

	skin_rig_apply_rest_fix(fix, &rig.view)

	// The whole bind pose is rotated 180 degrees about Y: toes now face -Z.
	foot, _ := basis_test_global(&rig, 4)
	toe, _ := basis_test_global(&rig, 5)
	testing.expect(t, math.abs(foot[0] + 0.2) < 1e-4)
	testing.expect(t, math.abs(toe[2] - (foot[2] - 0.15)) < 1e-4, "toes face -Z")

	// Head joint local -Z is the face direction in model space.
	_, head_rot := basis_test_global(&rig, 2)
	hm := mth.mat4_from_trs({}, head_rot, {1, 1, 1})
	face := mth.Vec3{-hm[8], -hm[9], -hm[10]}
	testing.expect(t, face[2] < -0.999, "head joint -Z faces model -Z")

	// HeadTop keeps its visual world position (rotated with the model).
	top, _ := basis_test_global(&rig, 3)
	testing.expect(t, math.abs(top[1] - 0.8) < 1e-4)
	testing.expect(t, math.abs(top[2] + 0.1) < 1e-4)

	// Head inverse bind is premultiplied by the head-frame rotation Q.
	basis_test_expect_180_y(t, rig.view.inverse_bind[2].m)

	// Clip frames receive the same local edits as the rest pose.
	frames := [6]Gpu_Clip_Frame{}
	for i in 0 ..< 6 {
		frames[i] = Gpu_Clip_Frame {
			position = {original[i].position[0], original[i].position[1], original[i].position[2], 0},
			rotation = original[i].rotation,
			scale    = {1, 1, 1, 0},
		}
	}
	skin_rig_fix_clip_frames(fix, frames[:], 6)
	testing.expect(t, math.abs(frames[0].rotation[1]) > 0.999, "clip root frame flipped")
	testing.expect(t, math.abs(frames[2].rotation[1]) > 0.999, "clip head frame flipped")
	testing.expect(t, math.abs(frames[3].position[2] + 0.1) < 1e-4, "clip head child offset flipped")
}

@(test)
skin_rig_basis_leaves_minus_z_rig_untouched :: proc(t: ^testing.T) {
	rig: Basis_Test_Rig
	basis_test_rig(&rig, -1)
	defer basis_test_destroy(&rig)

	before := rig.view.local[0]
	fix := skin_rig_basis_fix_plan(&rig.view)
	testing.expect(t, !fix.flip, "-Z-facing rig is not flipped")
	skin_rig_apply_rest_fix(fix, &rig.view)
	testing.expect_value(t, rig.view.local[0], before)

	foot, _ := basis_test_global(&rig, 4)
	toe, _ := basis_test_global(&rig, 5)
	testing.expect(t, math.abs(toe[2] - (foot[2] - 0.15)) < 1e-4)
}
