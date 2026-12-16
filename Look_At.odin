// BF_GPU/Look_At.odin
//
// Procedural head/neck/upper-back look-at. The control direction is a
// world-space vector (the FP/AI-controlled character looks along the active
// camera aim). The solver distributes part of the needed rotation to the
// ancestors above the head (upper back -> neck, decreasing weights) and makes
// the head take the remaining rotation, so the head always faces the control.
//
// The resulting local rotations are packed into Gpu_Skin_Instance and applied
// by SkinPalette.comp; the CPU socket evaluator applies the same overrides so
// camera sockets attached to the head see the exact rendered pose.

package BF_GPU

import "core:math"
import "core:strings"
import mth "../../Core/BF_Math"

SKIN_MAX_LOOK_AT_ANCESTORS :: 3
SKIN_LOOK_AT_ANCESTOR_WEIGHTS := [SKIN_MAX_LOOK_AT_ANCESTORS]f32{0.35, 0.20, 0.10}

Look_At_State :: struct {
	active:    bool,
	direction: [3]f32, // world-space target direction
	weight:    f32,
}

Look_At_Overrides :: struct {
	count:    u32,
	joint:    [SKIN_MAX_LOOK_AT_BONES]u32,
	rotation: [SKIN_MAX_LOOK_AT_BONES]quaternion128,
}

@(private = "file")
look_at_vec_dot :: proc(a, b: mth.Vec3) -> f32 {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

@(private = "file")
look_at_quat_norm :: proc(q: quaternion128) -> quaternion128 {
	n := f32(math.sqrt(f64(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)))
	if n < 1e-8 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	inv := 1 / n
	return quaternion(w = q.w * inv, x = q.x * inv, y = q.y * inv, z = q.z * inv)
}

@(private = "file")
look_at_quat_rotate_vec :: proc(q: quaternion128, v: mth.Vec3) -> mth.Vec3 {
	m := mth.mat4_from_trs({}, q, {1, 1, 1})
	return {
		m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
		m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
		m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
	}
}

@(private = "file")
look_at_quat_from_axis_angle :: proc(axis: mth.Vec3, angle: f32) -> quaternion128 {
	half := f64(angle) * 0.5
	s := f32(math.sin(half))
	c := f32(math.cos(half))
	a := mth.vec3_norm(axis)
	return quaternion(w = c, x = a[0] * s, y = a[1] * s, z = a[2] * s)
}

// look_at_quat_scaled returns rotation q scaled by t (t = 0 identity, 1 = q).
@(private = "file")
look_at_quat_scaled :: proc(q: quaternion128, t: f32) -> quaternion128 {
	if t <= 0 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	if t >= 1 do return look_at_quat_norm(q)
	qn := look_at_quat_norm(q)
	if qn.w < 0 {
		qn = quaternion(w = -qn.w, x = -qn.x, y = -qn.y, z = -qn.z)
	}
	vlen := f32(math.sqrt(f64(qn.x * qn.x + qn.y * qn.y + qn.z * qn.z)))
	if vlen < 1e-7 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	angle := f32(2 * math.atan2(f64(vlen), f64(qn.w)))
	axis := mth.Vec3{qn.x / vlen, qn.y / vlen, qn.z / vlen}
	return look_at_quat_from_axis_angle(axis, angle * t)
}

@(private = "file")
look_at_quat_between :: proc(from, to: mth.Vec3) -> quaternion128 {
	a := mth.vec3_norm(from)
	b := mth.vec3_norm(to)
	dot := clamp(look_at_vec_dot(a, b), f32(-1), f32(1))
	if dot > 0.999999 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	cross := mth.vec3_cross(a, b)
	sq := look_at_vec_dot(cross, cross)
	if sq < 1e-10 {
		if dot > 0 do return quaternion(w = 1, x = 0, y = 0, z = 0)
		helper := abs(a[1]) < 0.9 ? mth.Vec3{0, 1, 0} : mth.Vec3{1, 0, 0}
		axis := mth.vec3_norm(mth.vec3_cross(a, helper))
		return look_at_quat_from_axis_angle(axis, f32(math.PI))
	}
	axis := mth.Vec3{cross[0], cross[1], cross[2]}
	angle := f32(math.atan2(f64(math.sqrt(f64(sq))), f64(dot)))
	return look_at_quat_from_axis_angle(axis, angle)
}

@(private = "file")
look_at_name_is_head :: proc(name: string) -> bool {
	if len(name) == 0 do return false
	trimmed := name
	for i := len(name) - 1; i >= 0; i -= 1 {
		if name[i] == ':' {
			trimmed = name[i + 1:]
			break
		}
	}
	return strings.equal_fold(trimmed, "Head")
}

@(private = "file")
look_at_find_head_joint :: proc(src: ^Skin_Model_Source) -> int {
	if src == nil do return -1
	for name, i in src.joint_names {
		if look_at_name_is_head(name) do return i
	}
	for alias, i in src.joint_aliases {
		if look_at_name_is_head(alias) do return i
	}
	return -1
}

// look_at_model_direction converts a world direction into the entity/model
// space the skin palette composes in (inverse rotation of the instance world).
look_at_model_direction :: proc(world: mth.Mat4, world_dir: mth.Vec3) -> mth.Vec3 {
	c0 := mth.Vec3{world[0], world[1], world[2]}
	c1 := mth.Vec3{world[4], world[5], world[6]}
	c2 := mth.Vec3{world[8], world[9], world[10]}
	l0 := mth.vec3_len(c0)
	l1 := mth.vec3_len(c1)
	l2 := mth.vec3_len(c2)
	if l0 < 1e-6 || l1 < 1e-6 || l2 < 1e-6 {
		return mth.vec3_len(world_dir) > 1e-6 ? mth.vec3_norm(world_dir) : mth.Vec3{0, 0, -1}
	}
	local := mth.Vec3 {
		look_at_vec_dot(world_dir, c0) / l0,
		look_at_vec_dot(world_dir, c1) / l1,
		look_at_vec_dot(world_dir, c2) / l2,
	}
	if mth.vec3_len(local) < 1e-6 do return {0, 0, -1}
	return mth.vec3_norm(local)
}

@(private = "file")
look_at_local_rotation :: proc(
	src: ^Skin_Model_Source,
	clips: []Skin_Clip,
	slots: []Socket_Slot,
	rate, now: f32,
	joint, joint_count: int,
	overrides: ^Look_At_Overrides,
) -> quaternion128 {
	m := socket_blended_local(src, clips, slots, rate, now, joint, joint_count, overrides)
	_, q, _ := mth.mat4_decompose_trs(m)
	return look_at_quat_norm(q)
}

@(private = "file")
look_at_global_rotation :: proc(
	src: ^Skin_Model_Source,
	clips: []Skin_Clip,
	slots: []Socket_Slot,
	rate, now: f32,
	joint, joint_count: int,
	overrides: ^Look_At_Overrides,
) -> quaternion128 {
	out: quaternion128 = quaternion(w = 1, x = 0, y = 0, z = 0)
	if src == nil || joint < 0 || joint >= joint_count do return out
	chain: [256]int
	count := 0
	cur := joint
	for count < len(chain) {
		chain[count] = cur
		count += 1
		parent := src.joint_parent[cur]
		if int(parent) >= joint_count || int(parent) == cur do break
		cur = int(parent)
	}
	for i := count - 1; i >= 0; i -= 1 {
		q := look_at_local_rotation(
			src, clips, slots, rate, now, chain[i], joint_count, overrides,
		)
		out = look_at_quat_norm(mth.quat_mul(out, q))
	}
	return out
}

@(private = "file")
look_at_parent_global_rotation :: proc(
	src: ^Skin_Model_Source,
	clips: []Skin_Clip,
	slots: []Socket_Slot,
	rate, now: f32,
	joint, joint_count: int,
	overrides: ^Look_At_Overrides,
) -> quaternion128 {
	if src == nil || joint < 0 || joint >= joint_count do return quaternion(w = 1, x = 0, y = 0, z = 0)
	parent := int(src.joint_parent[joint])
	if parent < 0 || parent >= joint_count do return quaternion(w = 1, x = 0, y = 0, z = 0)
	return look_at_global_rotation(src, clips, slots, rate, now, parent, joint_count, overrides)
}

@(private = "file")
look_at_store_override :: proc(overrides: ^Look_At_Overrides, joint: int, q: quaternion128) {
	if overrides == nil || overrides.count >= u32(SKIN_MAX_LOOK_AT_BONES) do return
	idx := int(overrides.count)
	overrides.joint[idx] = u32(joint)
	overrides.rotation[idx] = look_at_quat_norm(q)
	overrides.count += 1
}

look_at_compute_overrides :: proc(
	src: ^Skin_Model_Source,
	clips: []Skin_Clip,
	slots: []Socket_Slot,
	rate, now: f32,
	joint_count: int,
	model_dir: mth.Vec3,
	weight: f32,
) -> Look_At_Overrides {
	out: Look_At_Overrides
	if src == nil || joint_count <= 0 || weight <= 0 || len(slots) == 0 do return out
	if mth.vec3_len(model_dir) < 1e-6 do return out

	head := look_at_find_head_joint(src)
	if head < 0 || head >= joint_count do return out

	target := mth.vec3_norm(model_dir)
	chain: [SKIN_MAX_LOOK_AT_BONES]int
	chain_count := 0
	chain[chain_count] = head
	chain_count += 1
	cur := head
	for chain_count < SKIN_MAX_LOOK_AT_BONES {
		parent := int(src.joint_parent[cur])
		if parent < 0 || parent >= joint_count || parent == cur do break
		chain[chain_count] = parent
		chain_count += 1
		cur = parent
	}

	clamped_weight := clamp(weight, 0, 1)

	// Total rotation needed to align the animated head with the control.
	base_head_global := look_at_global_rotation(
		src, clips, slots, rate, now, head, joint_count, nil,
	)
	base_facing := look_at_quat_rotate_vec(base_head_global, {0, 0, -1})
	total := look_at_quat_between(base_facing, target)

	// Spread part of the rotation over the ancestors, root -> leaf, so neck and
	// upper back contribute progressively less.
	for idx := chain_count - 1; idx >= 1; idx -= 1 {
		joint := chain[idx]
		ancestor_slot := idx - 1
		if ancestor_slot >= len(SKIN_LOOK_AT_ANCESTOR_WEIGHTS) do break
		w := SKIN_LOOK_AT_ANCESTOR_WEIGHTS[ancestor_slot]
		if w <= 0 do continue
		parent_global := look_at_parent_global_rotation(
			src, clips, slots, rate, now, joint, joint_count, &out,
		)
		base_local := look_at_local_rotation(
			src, clips, slots, rate, now, joint, joint_count, nil,
		)
		delta := look_at_quat_scaled(total, w * clamped_weight)
		// local' = parent^-1 * delta * parent * local
		conj := mth.quat_conjugate(parent_global)
		local_rot := look_at_quat_norm(
			mth.quat_mul(mth.quat_mul(mth.quat_mul(conj, delta), parent_global), base_local),
		)
		look_at_store_override(&out, joint, local_rot)
	}

	// The head takes whatever rotation remains, so it tracks the control even
	// when the neck/back weights are small.
	head_parent_global := look_at_parent_global_rotation(
		src, clips, slots, rate, now, head, joint_count, &out,
	)
	base_head_local := look_at_local_rotation(
		src, clips, slots, rate, now, head, joint_count, nil,
	)
	current_head_global := look_at_quat_norm(
		mth.quat_mul(head_parent_global, base_head_local),
	)
	current_facing := look_at_quat_rotate_vec(current_head_global, {0, 0, -1})
	remaining := look_at_quat_between(current_facing, target)
	remaining = look_at_quat_scaled(remaining, clamped_weight)
	conj_parent := mth.quat_conjugate(head_parent_global)
	head_local := look_at_quat_norm(
		mth.quat_mul(
			mth.quat_mul(mth.quat_mul(conj_parent, remaining), head_parent_global),
			base_head_local,
		),
	)
	look_at_store_override(&out, head, head_local)
	return out
}

@(private)
look_at_overrides_rotation :: proc(
	overrides: ^Look_At_Overrides,
	joint: int,
) -> (quaternion128, bool) {
	if overrides == nil do return {}, false
	for i in 0 ..< int(overrides.count) {
		if int(overrides.joint[i]) == joint do return overrides.rotation[i], true
	}
	return {}, false
}

