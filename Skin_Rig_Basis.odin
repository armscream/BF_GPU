// BF_GPU/Skin_Rig_Basis.odin
//
// Humanoid rigs exported from glTF/Mixamo face +Z (glTF's forward convention)
// while the engine's character, camera socket and look-at conventions assume
// models face -Z. Without normalization such a rig renders facing the
// third-person camera, turns its body away from movement and points its head
// look-at/socket backwards relative to the face.
//
// The loader normalizes +Z-facing rigs into the engine's -Z-facing frame:
//
//   - The root joint's local frame is premultiplied by a 180-degree rotation
//     about Y (R). This rotates the whole skinned result and every socket
//     position by R in model space; inverse binds stay untouched.
//   - The head joint's local frame is rotated by the same 180-degree rotation
//     (Q) in its own local space, its inverse bind is premultiplied by Q^-1,
//     and the head's children are premultiplied by Q^-1. The visible pose is
//     unchanged by this edit, but the head joint's local -Z now points out of
//     the face as the look-at solver and socket cameras expect.
//   - The same local edits are applied to every clip frame so GPU palette and
//     CPU socket evaluation stay identical.
//
// Detection uses the rest-pose foot -> toe direction: humanoid toes point
// forward, so a horizontal foot -> toe vector with +Z dominant identifies a
// +Z-facing rig. Rigs already facing -Z (or without foot/toe markers) are left
// untouched.

package BF_GPU

import "core:math"
import "core:strings"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"

SKIN_RIG_MAX_ROOTS :: 4
SKIN_RIG_MAX_HEAD_CHILDREN :: 8

Skin_Rig_Basis_Fix :: struct {
	flip:             bool,
	roots:            [SKIN_RIG_MAX_ROOTS]int,
	root_count:       int,
	head:             int,
	head_children:    [SKIN_RIG_MAX_HEAD_CHILDREN]int,
	head_child_count: int,
}

@(private = "file")
skin_rig_quat_from_xyzw :: proc(q: [4]f32) -> quaternion128 {
	return quaternion(w = q[3], x = q[0], y = q[1], z = q[2])
}

@(private = "file")
skin_rig_quat_to_xyzw :: proc(q: quaternion128) -> [4]f32 {
	return {q.x, q.y, q.z, q.w}
}

// 180 degrees about +Y; self-inverse (Q^-1 == Q).
@(private = "file")
skin_rig_flip_quat :: proc() -> quaternion128 {
	return quaternion(w = 0, x = 0, y = 1, z = 0)
}

@(private = "file")
skin_rig_rotate_vec :: proc(q: quaternion128, v: mth.Vec3) -> mth.Vec3 {
	m := mth.mat4_from_trs({}, q, {1, 1, 1})
	return {
		m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
		m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
		m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
	}
}

// skin_rig_joint_label returns the joint name without its export prefix
// ("mixamorig1:LeftFoot" -> "LeftFoot", "mixamorig1_LeftFoot" -> "LeftFoot").
@(private = "file")
skin_rig_joint_label :: proc(skel: ^formats.Bsk_View, joint: int) -> string {
	name := formats.bsk_joint_name(skel, joint)
	if len(name) == 0 do name = formats.bsk_joint_alias(skel, joint)
	if len(name) == 0 do return ""
	start := 0
	for i in 0 ..< len(name) {
		if name[i] == ':' {
			start = i + 1
			return name[start:]
		}
	}
	for i in 0 ..< len(name) {
		if name[i] == '_' {
			start = i + 1
			break
		}
	}
	return name[start:]
}

@(private = "file")
skin_rig_rest_global :: proc(
	skel: ^formats.Bsk_View,
	joint: int,
) -> (pos: mth.Vec3, rot: quaternion128) {
	rot = quaternion(w = 1, x = 0, y = 0, z = 0)
	if skel == nil do return
	n := int(skel.header.joint_count)
	n = min(n, min(len(skel.joints), len(skel.local)))
	if joint < 0 || joint >= n do return

	chain: [256]int
	count := 0
	cur := joint
	for count < len(chain) && cur >= 0 && cur < n {
		chain[count] = cur
		count += 1
		parent := skel.joints[cur].parent
		if parent == formats.BSK_JOINT_ROOT || int(parent) == cur || int(parent) >= n do break
		cur = int(parent)
	}
	for i := count - 1; i >= 0; i -= 1 {
		local := skel.local[chain[i]]
		lpos := mth.Vec3{local.position[0], local.position[1], local.position[2]}
		lrot := skin_rig_quat_from_xyzw(local.rotation)
		pos += skin_rig_rotate_vec(rot, lpos)
		rot = mth.quat_mul(rot, lrot)
	}
	return
}

@(private = "file")
skin_rig_detect_plus_z_facing :: proc(skel: ^formats.Bsk_View) -> bool {
	if skel == nil do return false
	n := int(skel.header.joint_count)
	n = min(n, min(len(skel.local), len(skel.joints)))
	if n <= 0 do return false

	foot_l, toe_l, foot_r, toe_r := -1, -1, -1, -1
	for i in 0 ..< n {
		switch skin_rig_joint_label(skel, i) {
		case "LeftFoot":
			if foot_l < 0 do foot_l = i
		case "LeftToeBase":
			if toe_l < 0 do toe_l = i
		case "RightFoot":
			if foot_r < 0 do foot_r = i
		case "RightToeBase":
			if toe_r < 0 do toe_r = i
		}
	}

	x_sum, z_sum := f32(0), f32(0)
	used := 0
	for side in 0 ..< 2 {
		foot := side == 0 ? foot_l : foot_r
		toe := side == 0 ? toe_l : toe_r
		if foot < 0 || toe < 0 do continue
		fp, _ := skin_rig_rest_global(skel, foot)
		tp, _ := skin_rig_rest_global(skel, toe)
		x_sum += tp[0] - fp[0]
		z_sum += tp[2] - fp[2]
		used += 1
	}
	if used == 0 do return false
	horizontal := f32(math.sqrt(f64(x_sum * x_sum + z_sum * z_sum)))
	if horizontal < 1e-4 do return false
	return z_sum > 0.5 * horizontal
}

skin_rig_basis_fix_plan :: proc(skel: ^formats.Bsk_View) -> (fix: Skin_Rig_Basis_Fix) {
	fix.head = -1
	if skel == nil do return
	n := int(skel.header.joint_count)
	n = min(n, len(skel.local))
	if n <= 0 do return

	joint_count := min(int(skel.header.joint_count), len(skel.joints))
	for i in 0 ..< joint_count {
		parent := skel.joints[i].parent
		if parent == formats.BSK_JOINT_ROOT || int(parent) == i || int(parent) >= joint_count {
			if fix.root_count < len(fix.roots) {
				fix.roots[fix.root_count] = i
				fix.root_count += 1
			}
		}
	}
	for i in 0 ..< n {
		if strings.equal_fold(skin_rig_joint_label(skel, i), "Head") {
			fix.head = i
			break
		}
	}
	if fix.head < 0 || fix.root_count == 0 do return
	if !skin_rig_detect_plus_z_facing(skel) do return

	for i in 0 ..< joint_count {
		if i != fix.head && int(skel.joints[i].parent) == fix.head {
			if fix.head_child_count < len(fix.head_children) {
				fix.head_children[fix.head_child_count] = i
				fix.head_child_count += 1
			}
		}
	}
	fix.flip = true
	return
}

@(private = "file")
skin_rig_fix_local :: proc(
	fix: Skin_Rig_Basis_Fix,
	joint: int,
	position: ^[3]f32,
	rotation: ^[4]f32,
) {
	if !fix.flip do return
	q := skin_rig_flip_quat()

	for k in 0 ..< fix.root_count {
		if fix.roots[k] != joint do continue
		// Root local transform premultiplied by R in model space.
		p := mth.Vec3{position[0], position[1], position[2]}
		p = skin_rig_rotate_vec(q, p)
		position^ = {p[0], p[1], p[2]}
		r := skin_rig_quat_from_xyzw(rotation^)
		rotation^ = skin_rig_quat_to_xyzw(mth.quat_mul(q, r))
		return
	}
	if joint == fix.head {
		// Head frame post-multiplied by Q in its own local space.
		r := skin_rig_quat_from_xyzw(rotation^)
		rotation^ = skin_rig_quat_to_xyzw(mth.quat_mul(r, q))
		return
	}
	for k in 0 ..< fix.head_child_count {
		if fix.head_children[k] != joint do continue
		// Head children keep their global frame: premultiply by Q^-1 (== Q).
		p := mth.Vec3{position[0], position[1], position[2]}
		p = skin_rig_rotate_vec(q, p)
		position^ = {p[0], p[1], p[2]}
		r := skin_rig_quat_from_xyzw(rotation^)
		rotation^ = skin_rig_quat_to_xyzw(mth.quat_mul(q, r))
		return
	}
}

@(private = "file")
skin_rig_fix_bsk_local :: proc(
	fix: Skin_Rig_Basis_Fix,
	joint: int,
	local: ^formats.BSK_Transform,
	n: int,
) {
	if joint < 0 || joint >= n do return
	pos := [3]f32{local.position[0], local.position[1], local.position[2]}
	rot := local.rotation
	skin_rig_fix_local(fix, joint, &pos, &rot)
	local.position = pos
	local.rotation = rot
}

@(private = "file")
skin_rig_fix_gpu_frame :: proc(
	fix: Skin_Rig_Basis_Fix,
	joint: int,
	frame: ^Gpu_Clip_Frame,
	joint_count: int,
) {
	if joint < 0 || joint >= joint_count do return
	pos := [3]f32{frame.position[0], frame.position[1], frame.position[2]}
	rot := frame.rotation
	skin_rig_fix_local(fix, joint, &pos, &rot)
	frame.position[0] = pos[0]
	frame.position[1] = pos[1]
	frame.position[2] = pos[2]
	frame.rotation = rot
}

// skin_rig_apply_rest_fix rewrites the parsed skeleton rest pose, head inverse
// bind and head-child frames in place so the rig faces model -Z with the head
// joint's local -Z out of the face. Must run before rest tables and CPU source
// rest data are built from the view.
skin_rig_apply_rest_fix :: proc(fix: Skin_Rig_Basis_Fix, skel: ^formats.Bsk_View) {
	if !fix.flip || skel == nil do return
	n := min(int(skel.header.joint_count), len(skel.local))

	for k in 0 ..< fix.root_count {
		joint := fix.roots[k]
		skin_rig_fix_bsk_local(fix, joint, &skel.local[joint], n)
	}
	if fix.head >= 0 && fix.head < n {
		skin_rig_fix_bsk_local(fix, fix.head, &skel.local[fix.head], n)
	}
	for k in 0 ..< fix.head_child_count {
		joint := fix.head_children[k]
		skin_rig_fix_bsk_local(fix, joint, &skel.local[joint], n)
	}

	if fix.head >= 0 && fix.head < len(skel.inverse_bind) {
		q := skin_rig_flip_quat()
		qm := mth.mat4_from_trs({}, q, {1, 1, 1})
		ibm := &skel.inverse_bind[fix.head]
		ibm.m = mth.mat4_mul(qm, mth.Mat4(ibm.m))
	}
}

// skin_rig_fix_socket_local adjusts a socket transform attached to `joint` for
// the skeleton basis fix. The root socket local is already carried by the
// premultiplied root transform; a socket on the head is a virtual child of the
// head frame, which was post-multiplied by Q, so its local is premultiplied by
// Q^-1 (== Q) to keep the same visible attachment.
skin_rig_fix_socket_local :: proc(
	fix: Skin_Rig_Basis_Fix,
	joint: int,
	position: ^[3]f32,
	rotation: ^[4]f32,
) {
	if !fix.flip || joint < 0 || joint != fix.head do return
	if position == nil || rotation == nil do return
	q := skin_rig_flip_quat()
	p := mth.Vec3{position[0], position[1], position[2]}
	p = skin_rig_rotate_vec(q, p)
	position^ = {p[0], p[1], p[2]}
	r := skin_rig_quat_from_xyzw(rotation^)
	rotation^ = skin_rig_quat_to_xyzw(mth.quat_mul(q, r))
}

// skin_rig_fix_clip_frames applies the same local-frame edits to every frame
// of a decoded clip.
skin_rig_fix_clip_frames :: proc(fix: Skin_Rig_Basis_Fix, frames: []Gpu_Clip_Frame, joint_count: int) {
	if !fix.flip || joint_count <= 0 do return
	frame_count := len(frames) / joint_count
	for f in 0 ..< frame_count {
		base := f * joint_count
		for k in 0 ..< fix.root_count {
			joint := fix.roots[k]
			skin_rig_fix_gpu_frame(fix, joint, &frames[base + joint], joint_count)
		}
		if fix.head >= 0 && fix.head < joint_count {
			skin_rig_fix_gpu_frame(fix, fix.head, &frames[base + fix.head], joint_count)
		}
		for k in 0 ..< fix.head_child_count {
			joint := fix.head_children[k]
			skin_rig_fix_gpu_frame(fix, joint, &frames[base + joint], joint_count)
		}
	}
}
