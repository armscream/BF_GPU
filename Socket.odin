// Engine/src/Modules/BF_GPU/Socket.odin
//
// Named socket resolution for skinned and static meshes.
//
// A socket is a named joint (skinned) or node (static) transform. The renderer
// resolves it to a world matrix and applies it to the attached entity's ECS
// transform, so the attachment follows the pose without touching the extraction
// path.
//
// The skinned pose is evaluated on the CPU from the same resident data the
// SkinPalette compute pass consumes (rest locals, clip frames, playback). This
// keeps the result deterministic and headless-testable; a GPU palette readback
// would match the blend-graph passes exactly but needs a per-frame copy/fence.
// Direct playback (mode 0) matches the shader; blend/state machines fall back to
// the direct per-slot data until those passes are mirrored here.

package BF_GPU

import "base:runtime"
import "core:math"
import "core:strings"

import Core "../../Core"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"
import ECS "../BF_ECS"
import ode "../BF_ECS/ode_ecs/src"

// Socket_Node is one cooked static node, stored relative to the model root.
// `name` is owned by the resource store.
Socket_Node :: struct {
	name:  string,
	local: mth.Mat4,
}

// SOCKET_SOURCE_ROOT mirrors asset_formats.ASSET_SOCKET_ROOT.
SOCKET_SOURCE_ROOT :: u32(0xFFFFFFFF)

// Socket_Source is one authored skeletal socket loaded from a `.bSK` SOCKETS
// section: a named local transform on a joint, or on the model root.
Socket_Source :: struct {
	name:  string,
	joint: u32,
	local: mth.Mat4,
}

// socket_nodes_destroy frees a node table. Safe on nil.
socket_nodes_destroy :: proc(nodes: []Socket_Node, allocator: runtime.Allocator) {
	for &node in nodes {
		if len(node.name) > 0 do delete(node.name, allocator)
	}
	if nodes != nil do delete(nodes, allocator)
}

// skin_source_sockets_from_bsk builds the CPU socket table for one parsed
// skeleton. Sockets with an empty name are skipped.
skin_source_sockets_from_bsk :: proc(
	skel: ^formats.Bsk_View,
	fix: Skin_Rig_Basis_Fix,
	allocator: runtime.Allocator,
) -> []Socket_Source {
	if skel == nil || len(skel.sockets) == 0 do return nil
	count := 0
	for socket in skel.sockets {
		name := formats.asset_socket_name(skel.strings, socket)
		if len(name) > 0 do count += 1
	}
	if count == 0 do return nil
	out := make([]Socket_Source, count, allocator)
	at := 0
	for socket in skel.sockets {
		name := formats.asset_socket_name(skel.strings, socket)
		if len(name) == 0 do continue
		pos := socket.position
		rot := socket.rotation
		skin_rig_fix_socket_local(fix, int(socket.parent), &pos, &rot)
		out[at] = Socket_Source {
			name  = strings.clone(name, allocator),
			joint = socket.parent,
			local = mth.mat4_from_trs(
				{pos[0], pos[1], pos[2]},
				quaternion(w = rot[3], x = rot[0], y = rot[1], z = rot[2]),
				{socket.scale[0], socket.scale[1], socket.scale[2]},
			),
		}
		at += 1
	}
	return out[:at]
}

skin_source_sockets_destroy :: proc(sockets: []Socket_Source, allocator: runtime.Allocator) {
	for &socket in sockets {
		if len(socket.name) > 0 do delete(socket.name, allocator)
	}
	if sockets != nil do delete(sockets, allocator)
}

@(private)
socket_dot4 :: #force_inline proc(a, b: [4]f32) -> f32 {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

@(private)
socket_len4 :: #force_inline proc(a: [4]f32) -> f32 {
	return math.sqrt(socket_dot4(a, a))
}

@(private)
socket_quat :: #force_inline proc(q: [4]f32) -> quaternion128 {
	return quaternion(w = q[3], x = q[0], y = q[1], z = q[2])
}

// socket_clip_sample samples one joint at time `t`. It mirrors SkinPalette.comp's
// frame selection: loop wrapping uses `frame_count - 1` as the true period so the
// duplicated final frame does not hitch.
@(private)
socket_clip_sample :: proc(
	clip: ^Skin_Clip,
	joint, joint_count: int,
	t: f32,
) -> (pos: [3]f32, rot: [4]f32, scl: [3]f32, ok: bool) {
	if clip == nil || clip.frame_count == 0 || clip.sample_rate <= 0 || joint_count <= 0 do return
	if joint < 0 || joint >= joint_count do return
	frame_count := int(clip.frame_count)
	if frame_count <= 0 do return

	p := max(t, 0) * clip.sample_rate
	f0, f1: int
	frac: f32
	if clip.loop != 0 {
		period := frame_count > 1 ? frame_count - 1 : 1
		pf := f32(math.floor(f64(p)))
		f0 = int(pf) % period
		if f0 < 0 do f0 += period
		f1 = (f0 + 1) % period
		frac = p - pf
	} else if p >= f32(frame_count - 1) {
		f0 = frame_count - 1
		f1 = f0
	} else {
		pf := f32(math.floor(f64(p)))
		f0 = int(pf)
		if f0 < 0 do f0 = 0
		f1 = f0 + 1
		frac = p - pf
	}
	i0 := f0 * joint_count + joint
	i1 := f1 * joint_count + joint
	if i0 < 0 || i0 >= len(clip.cpu_frames) || i1 < 0 || i1 >= len(clip.cpu_frames) do return

	a := clip.cpu_frames[i0]
	b := clip.cpu_frames[i1]
	for k in 0 ..< 3 {
		pos[k] = a.position[k] + (b.position[k] - a.position[k]) * frac
		scl[k] = a.scale[k] + (b.scale[k] - a.scale[k]) * frac
	}
	q0 := a.rotation
	q1 := b.rotation
	if socket_dot4(q0, q1) < 0 {
		for k in 0 ..< 4 do q1[k] = -q1[k]
	}
	for k in 0 ..< 4 do rot[k] = q0[k] + (q1[k] - q0[k]) * frac
	n := socket_len4(rot)
	if n < 1e-6 {
		rot = {0, 0, 0, 1}
	} else {
		for k in 0 ..< 4 do rot[k] /= n
	}
	ok = true
	return
}

// Socket_Slot is one resolved clip slot the palette would sample.
@(private="package")
Socket_Slot :: struct {
	clip:   u32,
	weight: f32,
	start:  f32,
}

// Anim_State_CPU is the CPU mirror of a state machine's persisted runtime cursor
// plus the clip slots it resolved this frame. gpu_skin_update advances it once
// per frame (keyed by entity index) so a socket samples the same pose the
// palette pass will, without a GPU readback.
@(private="package")
Anim_State_CPU :: struct {
	runtime: Gpu_Anim_Runtime_State,
	slots:   [SKIN_MAX_BLEND_CLIPS]Socket_Slot,
	rate:    f32,
}

// socket_resolve_slots turns the authored playback program into the clip slots
// SkinPalette.comp samples. Direct playback copies the slots; 1D/2D blends
// resolve weights exactly like AnimBlend.comp. A state machine (mode 3) reads
// the clips its CPU mirror resolved; until that runs it falls back to the
// authored direct slots.
@(private = "package")
socket_resolve_slots :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	pb: Skin_Playback,
) -> (slots: [SKIN_MAX_BLEND_CLIPS]Socket_Slot, rate: f32) {
	rate = pb.play_rate
	if pb.mode == ANIM_MODE_STATE {
		if gpu != nil {
			if cached, ok := gpu.anim_state_cpu[u32(entity.ix)]; ok {
				return cached.slots, cached.rate
			}
		}
	}
	if pb.mode == ANIM_MODE_DIRECT || pb.mode == ANIM_MODE_STATE || pb.mode == ANIM_MODE_OFF {
		if rate == 0 do rate = 1
		for i in 0 ..< SKIN_MAX_BLEND_CLIPS {
			slots[i] = {clip = pb.clip_index[i], weight = pb.weight[i], start = pb.start[i]}
		}
		return
	}

	if rate == 0 do rate = 1
	n := min(int(pb.sample_count), ANIM_MAX_SAMPLES)
	if n <= 0 do return

	if pb.mode == ANIM_MODE_BLEND_1D {
		x := pb.blend_x
		if n == 1 || x <= pb.thresholds[0] {
			slots[0] = {clip = pb.samples[0], weight = 1, start = 0}
		} else if x >= pb.thresholds[n - 1] {
			slots[0] = {clip = pb.samples[n - 1], weight = 1, start = 0}
		} else {
			hi := 1
			for hi < n && pb.thresholds[hi] < x do hi += 1
			lo := hi - 1
			t0 := pb.thresholds[lo]
			t1 := pb.thresholds[hi]
			t := t1 > t0 ? (x - t0) / (t1 - t0) : 0
			slots[0] = {clip = pb.samples[lo], weight = 1 - t, start = 0}
			slots[1] = {clip = pb.samples[hi], weight = t, start = 0}
		}
		return
	}

	if pb.mode == ANIM_MODE_BLEND_2D {
		capped := min(n, SKIN_MAX_BLEND_CLIPS)
		weights: [SKIN_MAX_BLEND_CLIPS]f32
		total := f32(0)
		for i in 0 ..< capped {
			dx := pb.positions[i * 2] - pb.blend_x
			dy := pb.positions[i * 2 + 1] - pb.blend_y
			w := 1.0 / (dx * dx + dy * dy + 1e-4)
			weights[i] = w
			total += w
		}
		if total <= 0 {
			slots[0] = {clip = pb.samples[0], weight = 1, start = 0}
			return
		}
		for i in 0 ..< capped {
			slots[i] = {clip = pb.samples[i], weight = weights[i] / total, start = 0}
		}
		return
	}
	return
}

// Socket_Pose is a state machine's pose collapsed to the palette's clip slots,
// mirroring AnimState.comp::Pose.
@(private)
Socket_Pose :: struct {
	clip:   [SKIN_MAX_BLEND_CLIPS]u32,
	weight: [SKIN_MAX_BLEND_CLIPS]f32,
	count:  u32,
}

@(private)
socket_pose_add :: proc(p: ^Socket_Pose, clip: u32, w: f32) {
	if w <= 0 do return
	for i in 0 ..< int(p.count) {
		if p.clip[i] == clip {
			p.weight[i] += w
			return
		}
	}
	if p.count < SKIN_MAX_BLEND_CLIPS {
		p.clip[p.count] = clip
		p.weight[p.count] = w
		p.count += 1
		return
	}
	weakest := 0
	for i in 1 ..< SKIN_MAX_BLEND_CLIPS {
		if p.weight[i] < p.weight[weakest] do weakest = i
	}
	if w > p.weight[weakest] {
		p.clip[weakest] = clip
		p.weight[weakest] = w
	}
}

@(private)
socket_pose_add_pose :: proc(dst: ^Socket_Pose, src: Socket_Pose, scale: f32) {
	for i in 0 ..< int(src.count) {
		socket_pose_add(dst, src.clip[i], src.weight[i] * scale)
	}
}

@(private)
socket_pose_blend :: proc(a, b: Socket_Pose, t: f32) -> Socket_Pose {
	r := Socket_Pose{}
	socket_pose_add_pose(&r, a, 1 - t)
	socket_pose_add_pose(&r, b, t)
	return r
}

@(private)
socket_state_channel :: #force_inline proc(param: u32, input0, input1: f32) -> f32 {
	return param == 0 ? input0 : input1
}

// socket_eval_graph_root mirrors AnimState.comp::eval_graph_root. Nodes are
// evaluated in index order; children have a lower index than their parent.
@(private)
socket_eval_graph_root :: proc(
	graph: Gpu_Anim_Graph,
	root: u32,
	input0, input1: f32,
) -> Socket_Pose {
	poses: [ANIM_MAX_NODES]Socket_Pose
	nc := min(int(graph.node_count), ANIM_MAX_NODES)
	for i in 0 ..< nc {
		n := graph.nodes[i]
		p := Socket_Pose{}
		switch n.kind {
		case ANIM_NODE_CLIP:
			socket_pose_add(&p, n.clip, 1)
		case ANIM_NODE_BLEND_1D:
			k := min(int(n.child_count), ANIM_MAX_NODE_CHILDREN)
			if k > 0 {
				x := socket_state_channel(n.param, input0, input1)
				if k == 1 || x <= n.x[0] {
					p = poses[int(n.children[0])]
				} else if x >= n.x[k - 1] {
					p = poses[int(n.children[k - 1])]
				} else {
					hi := 1
					for hi < k && n.x[hi] < x do hi += 1
					lo := hi - 1
					t0 := n.x[lo]
					t1 := n.x[hi]
					t := t1 > t0 ? (x - t0) / (t1 - t0) : 0
					p = socket_pose_blend(
						poses[int(n.children[lo])],
						poses[int(n.children[hi])],
						t,
					)
				}
			}
		case ANIM_NODE_BLEND_2D:
			k := min(int(n.child_count), ANIM_MAX_NODE_CHILDREN)
			if k == 1 {
				p = poses[int(n.children[0])]
			} else if k > 1 {
				w: [ANIM_MAX_NODE_CHILDREN]f32
				total := f32(0)
				for j in 0 ..< k {
					dx := n.x[j] - input0
					dy := n.y[j] - input1
					w[j] = 1.0 / (dx * dx + dy * dy + 1e-4)
					total += w[j]
				}
				if total <= 0 {
					p = poses[int(n.children[0])]
				} else {
					for j in 0 ..< k {
						socket_pose_add_pose(&p, poses[int(n.children[j])], w[j] / total)
					}
				}
			}
		case ANIM_NODE_LAYER:
			k := min(int(n.child_count), ANIM_MAX_NODE_CHILDREN)
			if k >= 2 {
				w := clamp(socket_state_channel(n.param, input0, input1) * n.weight, 0, 1)
				p = socket_pose_blend(
					poses[int(n.children[0])],
					poses[int(n.children[1])],
					w,
				)
			} else if k == 1 {
				p = poses[int(n.children[0])]
			}
		}
		poses[i] = p
	}
	if int(root) >= nc do return Socket_Pose{}
	return poses[int(root)]
}

// socket_state_eval mirrors AnimState.comp::main for one entity: it advances the
// persisted cursor, evaluates transitions, and collapses the crossfaded pose to
// the palette's clip slots. `runtime` is the per-entity CPU cursor.
@(private)
socket_state_eval :: proc(
	graph: Gpu_Anim_Graph,
	runtime: ^Gpu_Anim_Runtime_State,
	input0, input1, now: f32,
	out: ^[SKIN_MAX_BLEND_CLIPS]Socket_Slot,
) -> (rate: f32) {
	sc := min(graph.state_count, u32(ANIM_MAX_STATES))
	if sc == 0 do return 1

	st := runtime
	reinit :=
		st.magic != ANIM_STATE_MAGIC ||
		st.current >= sc ||
		st.previous >= sc ||
		!(st.duration >= 0) // also catches NaN
	if reinit {
		st.current = min(graph.default_state, sc - 1)
		st.previous = st.current
		st.transition_start = 0
		st.duration = 0
	}
	st.magic = ANIM_STATE_MAGIC

	alpha := f32(1)
	if st.duration > 0 do alpha = clamp((now - st.transition_start) / st.duration, 0, 1)

	// Only evaluate transitions once the current crossfade has settled.
	if alpha >= 1 {
		tc := min(graph.transition_count, u32(ANIM_MAX_TRANSITIONS))
		for i in 0 ..< int(tc) {
			tr := graph.transitions[i]
			if tr.from != st.current do continue
			if tr.to >= sc do continue
			v := socket_state_channel(tr.param, input0, input1)
			hit := tr.op == ANIM_TRANSITION_GREATER ? v > tr.threshold : v < tr.threshold
			if hit {
				st.previous = st.current
				st.current = tr.to
				st.transition_start = now
				st.duration = max(tr.duration, 0)
				alpha = st.duration > 0 ? 0 : 1
				break
			}
		}
	}
	if st.duration <= 0 do alpha = 1

	prev := socket_eval_graph_root(graph, graph.states[int(st.previous)].root_node, input0, input1)
	cur := socket_eval_graph_root(graph, graph.states[int(st.current)].root_node, input0, input1)
	blended := socket_pose_blend(prev, cur, alpha)

	for i in 0 ..< SKIN_MAX_BLEND_CLIPS do out[i] = {}
	n := min(int(blended.count), SKIN_MAX_BLEND_CLIPS)
	for i in 0 ..< n {
		out[i] = {clip = blended.clip[i], weight = blended.weight[i], start = 0}
	}

	rate = graph.states[int(st.current)].speed
	if rate == 0 do rate = 1
	return
}

// gpu_anim_state_cpu_update advances the CPU mirror for one entity's state
// machine. Called once per frame from gpu_skin_update.
@(private)
gpu_anim_state_cpu_update :: proc(
	gpu: ^GPU_Scene,
	entity_index: u32,
	pb: Skin_Playback,
	now: f32,
) {
	if gpu == nil do return
	// A made-but-empty Odin map compares == nil until its first bucket, so this
	// also (re)initialises a zero-valued scene without discarding entries.
	if gpu.anim_state_cpu == nil do gpu.anim_state_cpu = make(map[u32]Anim_State_CPU)
	if int(pb.state_graph) >= len(gpu.anim_graphs) do return
	entry, ok := gpu.anim_state_cpu[entity_index]
	if !ok do entry = Anim_State_CPU{}
	entry.rate = socket_state_eval(
		gpu.anim_graphs[int(pb.state_graph)],
		&entry.runtime,
		pb.state_input0,
		pb.state_input1,
		now,
		&entry.slots,
	)
	gpu.anim_state_cpu[entity_index] = entry
}

// socket_blended_local mirrors SkinPalette.comp::blended_local for resolved
// slots.
@(private = "package")
socket_blended_local :: proc(
	src: ^Skin_Model_Source,
	clips: []Skin_Clip,
	slots: []Socket_Slot,
	rate: f32,
	now: f32,
	joint, joint_count: int,
	overrides: ^Look_At_Overrides = nil,
) -> mth.Mat4 {
	position := [3]f32{}
	scl := [3]f32{}
	rot := [4]f32{}
	total := f32(0)

	for slot in slots {
		w := slot.weight
		if w <= 0 do continue
		if int(slot.clip) >= len(clips) do continue
		clip := &clips[int(slot.clip)]
		if clip.frame_count == 0 do continue

		t := max(now - slot.start, 0) * rate
		p, q, s, ok := socket_clip_sample(clip, joint, joint_count, t)
		if !ok do continue
		for k in 0 ..< 3 {
			position[k] += p[k] * w
			scl[k] += s[k] * w
		}
		if socket_dot4(rot, q) < 0 {
			for k in 0 ..< 4 do q[k] = -q[k]
		}
		for k in 0 ..< 4 do rot[k] += q[k] * w
		total += w
	}

	if total <= 0 {
		rest := src.rest[joint]
		position = {rest.position[0], rest.position[1], rest.position[2]}
		rot = rest.rotation
		scl = {rest.scale[0], rest.scale[1], rest.scale[2]}
	} else {
		for k in 0 ..< 3 {
			position[k] /= total
			scl[k] /= total
		}
		n := socket_len4(rot)
		if n < 1e-6 {
			rot = {0, 0, 0, 1}
		} else {
			for k in 0 ..< 4 do rot[k] /= n
		}
	}

	if q, ok := look_at_overrides_rotation(overrides, joint); ok {
		rot = {q.x, q.y, q.z, q.w}
	}
	return mth.mat4_from_trs(position, socket_quat(rot), scl)
}

// socket_joint_world composes the blended local chain for one joint, matching
// the palette pass's global bone transform.
@(private)
socket_joint_world :: proc(
	src: ^Skin_Model_Source,
	clips: []Skin_Clip,
	slots: []Socket_Slot,
	rate: f32,
	now: f32,
	joint, joint_count: int,
	override_ptr: ^Look_At_Overrides,
) -> mth.Mat4 {
	global := socket_blended_local(src, clips, slots, rate, now, joint, joint_count, override_ptr)
	parent := src.joint_parent[joint]
	for guard := 0; guard < joint_count && int(parent) < joint_count; guard += 1 {
		global = mth.mat4_mul(
			socket_blended_local(
				src, clips, slots, rate, now, int(parent), joint_count, override_ptr,
			),
			global,
		)
		parent = src.joint_parent[parent]
	}
	return global
}

// socket_eval_world resolves `socket` on the model bound to `entity` and returns
// its world matrix. `instance_world` is the entity's world transform.
@(private)
socket_eval_world :: proc(
	gpu: ^GPU_Scene,
	model_id: GPU_Model_ID,
	entity: ECS.Entity,
	instance_world: mth.Mat4,
	socket: string,
	out: ^[16]f32,
	nodes: []Socket_Node,
) -> bool {
	if gpu == nil || out == nil || len(socket) == 0 do return false

	skin_index := gpu_model_skin_index(gpu, model_id)
	if skin_index == Gpu_SKIN_MODEL_ROOT || int(skin_index) >= len(gpu.skin_sources) {
		// Static model: nodes are relative to the model root, so the socket world
		// is the instance transform times the node's local.
		for node in nodes {
			if node.name == socket {
				out^ = mth.mat4_mul(instance_world, node.local)
				return true
			}
		}
		return false
	}

	src := &gpu.skin_sources[skin_index]
	authored := -1
	for sock, i in src.sockets {
		if sock.name == socket {
			authored = i
			break
		}
	}
	joint := -1
	if authored < 0 {
		for name, i in src.joint_names {
			if name == socket {
				joint = i
				break
			}
		}
	}
	if authored < 0 && joint < 0 {
		for alias, i in src.joint_aliases {
			if alias == socket {
				joint = i
				break
			}
		}
	}
	if authored < 0 && joint < 0 do return false
	if int(skin_index) >= len(gpu.skin_model_clips) do return false

	if authored >= 0 && src.sockets[authored].joint == SOCKET_SOURCE_ROOT {
		out^ = mth.mat4_mul(instance_world, src.sockets[authored].local)
		return true
	}

	clips := gpu.skin_model_clips[skin_index].clips[:]
	joint_count := int(gpu.skin_models[skin_index].joint_count)
	if joint_count <= 0 do return false

	if authored >= 0 {
		joint = int(src.sockets[authored].joint)
		if joint < 0 || joint >= joint_count do return false
	} else if joint < 0 || joint >= joint_count {
		return false
	}

	now := gpu_skin_now(gpu)
	pb, found := gpu.skin_playbacks[u32(entity.ix)]
	if !found do pb = gpu_skin_default_playback(now)
	resolved, rate := socket_resolve_slots(gpu, entity, pb)

	overrides: Look_At_Overrides
	has_overrides := false
	if look_state, has_look := gpu.look_at_states[u32(entity.ix)];
	   has_look && look_state.active && look_state.weight > 0 {
		local_dir := look_at_model_direction(instance_world, look_state.direction)
		overrides = look_at_compute_overrides(
			src,
			clips,
			resolved[:],
			rate,
			now,
			joint_count,
			local_dir,
			look_state.weight,
		)
		has_overrides = overrides.count > 0
	}
	override_ptr := has_overrides ? &overrides : nil

	global := socket_joint_world(src, clips, resolved[:], rate, now, joint, joint_count, override_ptr)
	if authored >= 0 do global = mth.mat4_mul(global, src.sockets[authored].local)

	out^ = mth.mat4_mul(instance_world, global)
	return true
}

// renderer_service_socket_world_transform is the Renderer_Service_ABI entry.
@(private)
renderer_service_socket_world_transform :: proc(
	handle: Core.Entity_Handle,
	socket: string,
	out: ^[16]f32,
) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || out == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false

	transform := ode.table__get_component_by_entity(&s.world.builtin.transform, entity)
	model := ode.table__get_component_by_entity(&s.world.builtin.render_model, entity)
	if transform == nil || model == nil do return false

	world := transform.world
	if transform.dirty ||
	   (world[0] == 0 && world[5] == 0 && world[10] == 0 && world[15] == 0) {
		world = mat4_from_trs(transform.local.position, transform.local.rotation, transform.local.scale)
	}
	model_id := gpu_model_find(&s.store, model.model.id)
	if model_id == GPU_MODEL_INVALID do return false
	gpu_model := gpu_model_get(&s.store, model_id)
	if gpu_model == nil do return false
	return socket_eval_world(&s.gpu, model_id, entity, world, socket, out, gpu_model.socket_nodes)
}

// renderer_service_set_entity_world_transform writes an entity's transform for
// the frame. The local is decomposed too so a later transform pass keeps it.
// preserve_scale keeps the entity's own world scale and takes only the incoming
// position and rotation, so a socket does not impose the target mesh's unit
// scale on the attached entity.
@(private)
renderer_service_set_entity_world_transform :: proc(
	handle: Core.Entity_Handle,
	world: ^[16]f32,
	preserve_scale: bool,
) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || world == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false

	transform := ode.table__get_component_by_entity(&s.world.builtin.transform, entity)
	if transform == nil do return false

	next := world^
	if preserve_scale {
		current := transform.world
		if transform.dirty ||
		   (current[0] == 0 && current[5] == 0 && current[10] == 0 && current[15] == 0) {
			current = mth.mat4_from_trs(
				transform.local.position,
				transform.local.rotation,
				transform.local.scale,
			)
		}
		position, rotation, _ := mth.mat4_decompose_trs(next)
		_, _, scale := mth.mat4_decompose_trs(current)
		next = mth.mat4_from_trs(position, rotation, scale)
	}

	transform.previous_world = transform.world
	transform.world = next
	position, rotation, scale := mth.mat4_decompose_trs(next)
	transform.local = ECS.Transform_Local {
		position = position,
		rotation = rotation,
		scale    = scale,
	}
	transform.dirty = false
	return true
}
