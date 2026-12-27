// Engine/src/Modules/BF_GPU/Gpu_Rig.odin
//
// Stage 7 rig graph runtime and physics pose bridge.
//
// A Rig `.bgraph` compiles to a fixed command list (RIG_MAX_COMMANDS) plus a
// compact chain-bone table. Graphs without CPU-required nodes execute on the
// GPU pass (RigPose.comp); graphs containing collision-aware FBIK or debug
// nodes are marked cpu_required and take the CPU pose VM path. Both paths share
// the same command contract so the CPU fallback mirrors the GPU node library.
//
// Physics bodies cross the boundary only as compact world TRS values with a
// bone index. The physics pose command blends those into the animated pose;
// no full-skeleton pose is ever read back from the GPU.

package BF_GPU

import "core:math"
import "core:strings"

import Core "../../Core"
import mth "../../Core/BF_Math"
import BG "../BF_Graph"

RIG_MAX_COMMANDS :: 32
RIG_MAX_CHAIN_BONES :: 16
RIG_MAX_PHYSICS_BODIES :: 32

RIG_GRAPH_INDEX_INVALID :: u32(0xFFFFFFFF)
RIG_BONE_INVALID :: u32(0xFFFFFFFF)

// Node command kinds mirrored by Shaders/Passes/Animation/RigPose.comp.
RIG_CMD_TWO_BONE_IK :: u32(0)
RIG_CMD_LOOK_AT :: u32(1)
RIG_CMD_FABRIK :: u32(2)
RIG_CMD_CCD :: u32(3)
RIG_CMD_TWIST :: u32(4)
RIG_CMD_SPRING :: u32(5)
RIG_CMD_STRETCH :: u32(6)
RIG_CMD_PHYSICS_POSE :: u32(7)
RIG_CMD_FULL_BODY_IK :: u32(8)
RIG_CMD_FOOT_IK :: u32(9)
RIG_CMD_WIND :: u32(10)

// Command flags.
RIG_CMD_FLAG_STRETCH :: u32(1 << 0)
RIG_CMD_FLAG_USE_QUERY :: u32(1 << 1)
RIG_CMD_FLAG_PELVIS_DROP :: u32(1 << 2)
RIG_CMD_FLAG_LOOK_DIRECTION :: u32(1 << 3)

// Rig instance flags.
RIG_INSTANCE_ENABLED :: u32(1 << 0)
RIG_INSTANCE_CPU_PATH :: u32(1 << 1)

Rig_Bone_Resolve_Proc :: #type proc(user: rawptr, name: string) -> i32

Rig_Bone_Resolver :: struct {
	user:    rawptr,
	resolve: Rig_Bone_Resolve_Proc,
}

// Gpu_Rig_Command mirrors RigPose.comp::GpuRigCommand. Scalar fields keep the
// std430 stride compact; target/pole are vec4 for 16-byte alignment.
Gpu_Rig_Command :: struct {
	kind:            u32,
	bone_a:          u32,
	bone_b:          u32,
	bone_c:          u32,
	chain_offset:    u32,
	chain_count:     u32,
	iterations:      u32,
	flags:           u32,
	weight:          f32,
	max_angle:       f32,
	target_bone:     u32,
	_pad:            u32,
	target_position: [4]f32,
	pole:            [4]f32,
}

Gpu_Rig_Graph :: struct {
	command_count: u32,
	cpu_required:  u32,
	chain_count:   u32,
	_pad0:         u32,
	commands:      [RIG_MAX_COMMANDS]Gpu_Rig_Command,
}

// Gpu_Rig_Instance mirrors RigPose.comp::GpuRigInstance. The trailing vec4
// fields are declared as scalar arrays in GLSL so std430 does not round the
// struct up; keep the field order in sync with the shader.
Gpu_Rig_Instance :: struct {
	rig_graph_index:     u32,
	bone_pose_base:      u32,
	cpu_pose_base:       u32,
	joint_count:         u32,
	physics_body_base:   u32,
	physics_body_count:  u32,
	query_result_index:  u32,
	query_result_count:  u32,
	flags:               u32,
	physics_weight:      f32,
	target_weight:       f32,
	target_position:     [4]f32,
	pole:                [4]f32,
	look_direction:      [4]f32,
	wind:                [4]f32, // xyz world wind velocity for RIG_CMD_WIND
}

// Gpu_Bone_Pose stores a world transform matrix for one joint. It is written by
// RigPose.comp (GPU path) or uploaded for CPU-VM graphs, then consumed by
// SkinPalette.comp instead of re-sampling the clip pose.
Gpu_Bone_Pose :: struct {
	m: [16]f32,
}

// Compact physics body TRS uploaded by the physics/animation bridge.
Gpu_Rig_Physics_Body :: struct {
	position:   [4]f32,
	rotation:   [4]f32,
	bone_index: i32,
	flags:      u32,
}

// Precomputed CPU query results for foot/hand placement nodes.
Gpu_Rig_Query_Result :: struct {
	position:   [4]f32,
	normal:     [4]f32,
	hit:        u32,
	bone_index: u32,
	flags:      u32,
	_pad:       u32,
}

#assert(size_of(Gpu_Rig_Command) == 80)
#assert(size_of(Gpu_Rig_Graph) == 16 + RIG_MAX_COMMANDS * 80)
#assert(size_of(Gpu_Rig_Instance) == 108)
#assert(size_of(Gpu_Bone_Pose) == 64)
#assert(size_of(Gpu_Rig_Physics_Body) == 40)
#assert(size_of(Gpu_Rig_Query_Result) == 48)

Rig_Entity_State :: struct {
	graph_index:     u32,
	physics_bodies:  [dynamic]Gpu_Rig_Physics_Body,
	queries:         [dynamic]Gpu_Rig_Query_Result,
	physics_weight:  f32,
	target_weight:   f32,
	target_position: [4]f32,
	pole:            [4]f32,
}

@(private = "file")
rig_clamp01 :: proc(v: f32) -> f32 {
	return clamp(v, 0, 1)
}

@(private = "file")
rig_vec3_add :: proc(a, b: mth.Vec3) -> mth.Vec3 {
	return {a.x + b.x, a.y + b.y, a.z + b.z}
}

@(private = "file")
rig_vec3_scale :: proc(v: mth.Vec3, s: f32) -> mth.Vec3 {
	return {v.x * s, v.y * s, v.z * s}
}

@(private = "file")
rig_compile_bone_check :: proc(user: rawptr, name: string) -> bool {
	res := cast(^Rig_Bone_Resolver)user
	if res == nil || res.resolve == nil do return true
	return res.resolve(res.user, name) >= 0
}

@(private = "file")
rig_resolve_name :: proc(res: ^Rig_Bone_Resolver, name: string) -> u32 {
	if res == nil || res.resolve == nil || len(name) == 0 do return RIG_BONE_INVALID
	idx := res.resolve(res.user, name)
	if idx < 0 do return RIG_BONE_INVALID
	return u32(idx)
}

@(private = "file")
rig_cfg_string :: proc(graph: ^BG.Graph, node_id: BG.Graph_Node_ID, key: string, fallback := "") -> string {
	value, found := BG.Graph_Get_Config_Value(graph, node_id, key)
	if !found do return fallback
	text, ok := BG.Value_As_String(value)
	if !ok do return fallback
	return text
}

@(private = "file")
rig_cfg_float :: proc(graph: ^BG.Graph, node_id: BG.Graph_Node_ID, key: string, fallback: f32) -> f32 {
	value, found := BG.Graph_Get_Config_Value(graph, node_id, key)
	if !found do return fallback
	out, ok := BG.Value_As_Float(value)
	if !ok do return fallback
	return out
}

@(private = "file")
rig_cfg_int :: proc(graph: ^BG.Graph, node_id: BG.Graph_Node_ID, key: string, fallback: i32) -> i32 {
	value, found := BG.Graph_Get_Config_Value(graph, node_id, key)
	if !found do return fallback
	out, ok := BG.Value_As_Int(value)
	if !ok do return fallback
	return out
}

@(private = "file")
rig_cfg_bool :: proc(graph: ^BG.Graph, node_id: BG.Graph_Node_ID, key: string, fallback: bool) -> bool {
	value, found := BG.Graph_Get_Config_Value(graph, node_id, key)
	if !found do return fallback
	out, ok := BG.Value_As_Bool(value)
	if !ok do return fallback
	return out
}

@(private = "file")
rig_lookup_joint :: proc(src: ^Skin_Model_Source, name: string) -> i32 {
	if src == nil || len(name) == 0 do return -1
	for n, i in src.joint_names {
		if strings.equal_fold(n, name) do return i32(i)
	}
	for n, i in src.joint_aliases {
		if strings.equal_fold(n, name) do return i32(i)
	}
	return -1
}

// rig_resolver_from_source builds a bone resolver over a skeleton's named
// joints. The source must stay alive while the resolver is in use.
rig_resolver_from_source :: proc(src: ^Skin_Model_Source) -> Rig_Bone_Resolver {
	return Rig_Bone_Resolver{user = src, resolve = proc(user: rawptr, name: string) -> i32 {
		return rig_lookup_joint(cast(^Skin_Model_Source)user, name)
	}}
}

@(private = "file")
rig_split_bones :: proc(text: string, out: ^[dynamic]string) {
	start := -1
	for i := 0; i <= len(text); i += 1 {
		sep := i == len(text) || text[i] == ',' || text[i] == ' ' || text[i] == ';'
		if sep {
			if start >= 0 {
				append(out, text[start:i])
				start = -1
			}
		} else if start < 0 {
			start = i
		}
	}
}

@(private = "file")
rig_find_program_chain :: proc(program: ^BG.Compiled_Program, node_index: int) -> (^BG.Program_Chain, bool) {
	for &chain in program.chains {
		if chain.node == node_index do return &chain, true
	}
	return nil, false
}

@(private = "file")
rig_append_chain :: proc(
	command: ^Gpu_Rig_Command,
	names: []string,
	resolver: ^Rig_Bone_Resolver,
	local_chains: ^[dynamic]u32,
	global_chain_base: u32,
) -> bool {
	if len(names) == 0 || len(names) > RIG_MAX_CHAIN_BONES do return false
	start_len := len(local_chains)
	command.chain_offset = global_chain_base + u32(start_len)
	command.chain_count = 0
	for name in names {
		idx := rig_resolve_name(resolver, name)
		if idx == RIG_BONE_INVALID {
			resize(local_chains, start_len)
			command.chain_count = 0
			return false
		}
		append(local_chains, idx)
		command.chain_count += 1
	}
	return true
}

// gpu_rig_load_graph compiles a Rig `.bgraph` into the BF_GPU command list and
// appends it to the scene. It returns RIG_GRAPH_INDEX_INVALID when validation
// fails or the graph exceeds the command budget.
gpu_rig_load_graph :: proc(
	gpu: ^GPU_Scene,
	graph: ^BG.Graph,
	resolver: Rig_Bone_Resolver,
) -> (index: u32, ok: bool) {
	if gpu == nil || graph == nil do return RIG_GRAPH_INDEX_INVALID, false
	if len(gpu.rig_graphs) >= 64 do return RIG_GRAPH_INDEX_INVALID, false

	res_copy := resolver
	compile_opts := BG.Compile_Options {
		resolver = BG.Compile_Resolver {
			user         = &res_copy,
			resolve_bone = resolver.resolve != nil ? rig_compile_bone_check : nil,
		},
	}
	result := BG.Compile_Graph(graph, compile_opts)
	defer BG.Compile_Result_Free(&result)
	if !result.ok do return RIG_GRAPH_INDEX_INVALID, false
	if result.program.kind != .Rig do return RIG_GRAPH_INDEX_INVALID, false
	if len(result.program.nodes) == 0 || len(result.program.nodes) > RIG_MAX_COMMANDS {
		return RIG_GRAPH_INDEX_INVALID, false
	}

	built := Gpu_Rig_Graph {
		cpu_required = result.program.cpu_required ? 1 : 0,
	}
	local_chains := make([dynamic]u32, 0, RIG_MAX_CHAIN_BONES * 2, context.temp_allocator)
	defer delete(local_chains)
	global_chain_base := u32(len(gpu.rig_chain_bones))

	for node, node_index in result.program.nodes {
		src_node := BG.Graph_Node_Of(graph, node.source_id)
		if src_node == nil do continue
		cmd := Gpu_Rig_Command {
			kind   = RIG_CMD_TWIST,
			weight = 1,
		}
		include := false
		#partial switch node.kind {
		case .Two_Bone_IK:
			cmd.kind = RIG_CMD_TWO_BONE_IK
			cmd.bone_a = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "root_bone"))
			cmd.bone_b = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "mid_bone"))
			cmd.bone_c = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "end_bone"))
			cmd.max_angle = rig_cfg_float(graph, node.source_id, "max_stretch", 1.2)
			if rig_cfg_bool(graph, node.source_id, "stretch", false) do cmd.flags |= RIG_CMD_FLAG_STRETCH
			include = cmd.bone_a < RIG_BONE_INVALID && cmd.bone_b < RIG_BONE_INVALID && cmd.bone_c < RIG_BONE_INVALID

		case .Look_At, .Multi_Bone_Look_At:
			cmd.kind = RIG_CMD_LOOK_AT
			bone := rig_cfg_string(graph, node.source_id, "bone", "")
			if len(bone) > 0 {
				cmd.bone_a = rig_resolve_name(&res_copy, bone)
			} else if chain, found := rig_find_program_chain(&result.program, node_index); found && len(chain.bones) > 0 {
				cmd.bone_a = rig_resolve_name(&res_copy, chain.bones[0])
			}
			if rig_cfg_string(graph, node.source_id, "target_mode", "position") != "position" {
				cmd.flags |= RIG_CMD_FLAG_LOOK_DIRECTION
			}
			cmd.max_angle = rig_cfg_float(graph, node.source_id, "max_angle", 60)
			include = cmd.bone_a < RIG_BONE_INVALID

		case .Look_At_Direction:
			cmd.kind = RIG_CMD_LOOK_AT
			cmd.flags |= RIG_CMD_FLAG_LOOK_DIRECTION
			cmd.bone_a = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "bone", ""))
			cmd.max_angle = rig_cfg_float(graph, node.source_id, "max_angle", 60)
			include = cmd.bone_a < RIG_BONE_INVALID

		case .FABRIK, .CCD:
			cmd.kind = node.kind == .CCD ? RIG_CMD_CCD : RIG_CMD_FABRIK
			cmd.iterations = u32(clamp(rig_cfg_int(graph, node.source_id, "iterations", 8), 1, 32))
			if node.kind == .CCD {
				cmd.max_angle = rig_cfg_float(graph, node.source_id, "joint_limit", 45)
			}
			if chain, found := rig_find_program_chain(&result.program, node_index); found {
				include = rig_append_chain(&cmd, chain.bones[:], &res_copy, &local_chains, global_chain_base)
			}

		case .Full_Body_IK, .Full_Body_IK_Collision:
			cmd.kind = RIG_CMD_FULL_BODY_IK
			cmd.bone_a = RIG_BONE_INVALID
			cmd.iterations = u32(clamp(rig_cfg_int(graph, node.source_id, "iterations", 8), 1, 32))
			if chain, found := rig_find_program_chain(&result.program, node_index); found {
				include = rig_append_chain(&cmd, chain.bones[:], &res_copy, &local_chains, global_chain_base)
			} else {
				pins_text := rig_cfg_string(graph, node.source_id, "pins", "")
				pins: [dynamic]string
				defer delete(pins)
				rig_split_bones(pins_text, &pins)
				if len(pins) > 0 {
					include = rig_append_chain(&cmd, pins[:], &res_copy, &local_chains, global_chain_base)
				} else {
					// A collision-aware FBIK node may rely on its pins/queries at runtime;
					// keep the command so the CPU VM still sees the node.
					include = true
				}
			}

		case .Foot_IK:
			cmd.kind = RIG_CMD_FOOT_IK
			cmd.flags |= RIG_CMD_FLAG_USE_QUERY
			upper := rig_cfg_string(graph, node.source_id, "upper_bone", "")
			lower := rig_cfg_string(graph, node.source_id, "lower_bone", "")
			cmd.bone_a = rig_resolve_name(&res_copy, upper)
			cmd.bone_b = rig_resolve_name(&res_copy, lower)
			cmd.bone_c = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "foot_bone", ""))
			pelvis := rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "pelvis_bone", ""))
			if pelvis < RIG_BONE_INVALID {
				cmd.target_bone = pelvis
				if rig_cfg_bool(graph, node.source_id, "pelvis_drop", true) {
					cmd.flags |= RIG_CMD_FLAG_PELVIS_DROP
				}
			}
			cmd.weight = rig_cfg_float(graph, node.source_id, "lock_weight", 1)
			cmd.pole[0] = rig_cfg_float(graph, node.source_id, "foot_offset", 0)
			include = cmd.bone_a < RIG_BONE_INVALID && cmd.bone_b < RIG_BONE_INVALID && cmd.bone_c < RIG_BONE_INVALID

		case .Hand_IK:
			cmd.kind = RIG_CMD_TWO_BONE_IK
			cmd.bone_a = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "upper_bone"))
			cmd.bone_b = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "lower_bone"))
			cmd.bone_c = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "hand_bone"))
			include = cmd.bone_a < RIG_BONE_INVALID && cmd.bone_b < RIG_BONE_INVALID && cmd.bone_c < RIG_BONE_INVALID

		case .Twist_Distribution:
			cmd.kind = RIG_CMD_TWIST
			if chain, found := rig_find_program_chain(&result.program, node_index); found {
				include = rig_append_chain(&cmd, chain.bones[:], &res_copy, &local_chains, global_chain_base)
			}

		case .Wind:
			cmd.kind = RIG_CMD_WIND
			cmd.weight = rig_cfg_float(graph, node.source_id, "strength_scale", 1)
			cmd.max_angle = rig_cfg_float(graph, node.source_id, "max_angle", 35)
			cmd.pole[0] = rig_cfg_float(graph, node.source_id, "reference_speed", 8)
			if chain, found := rig_find_program_chain(&result.program, node_index); found {
				include = rig_append_chain(&cmd, chain.bones[:], &res_copy, &local_chains, global_chain_base)
			}

		case .Spring_Bone, .Inertia:
			cmd.kind = RIG_CMD_SPRING
			cmd.weight = rig_cfg_float(graph, node.source_id, "stiffness", 80)
			cmd.max_angle = rig_cfg_float(graph, node.source_id, "damping", 12)
			if chain, found := rig_find_program_chain(&result.program, node_index); found {
				include = rig_append_chain(&cmd, chain.bones[:], &res_copy, &local_chains, global_chain_base)
			}

		case .Physics_Pose:
			cmd.kind = RIG_CMD_PHYSICS_POSE
			cmd.target_bone = u32(max(rig_cfg_int(graph, node.source_id, "body_set", 0), 0))
			include = true

		case .Transform_Bone, .Rotate_Bone, .Translate_Bone, .Scale_Bone:
			cmd.kind = RIG_CMD_STRETCH
			cmd.bone_a = rig_resolve_name(&res_copy, rig_cfg_string(graph, node.source_id, "bone"))
			cmd.weight = rig_cfg_float(graph, node.source_id, "weight", 1)
			include = cmd.bone_a < RIG_BONE_INVALID

		case .Debug_Draw:
			include = false

		case:
			include = false
		}
		if !include do continue
		if built.command_count >= RIG_MAX_COMMANDS do return RIG_GRAPH_INDEX_INVALID, false
		built.commands[built.command_count] = cmd
		built.command_count += 1
	}
	built.chain_count = u32(len(local_chains))

	// Commit only after every command and chain resolved.
	index = u32(len(gpu.rig_graphs))
	append(&gpu.rig_graphs, built)
	append(&gpu.rig_chain_bones, ..local_chains[:])
	return index, true
}

// gpu_rig_load_graph_file parses a `.bgraph` path and compiles it.
gpu_rig_load_graph_file :: proc(
	gpu: ^GPU_Scene,
	path: string,
	resolver: Rig_Bone_Resolver,
) -> (index: u32, ok: bool) {
	graph: BG.Graph
	defer BG.Graph_Free(&graph)
	if !BG.Graph_Load_File(&graph, path) do return RIG_GRAPH_INDEX_INVALID, false
	return gpu_rig_load_graph(gpu, &graph, resolver)
}

@(private = "file")
rig_entity_state_get :: proc(gpu: ^GPU_Scene, entity: Entity, create := true) -> ^Rig_Entity_State {
	if gpu == nil do return nil
	key := u32(entity.ix)
	if _, found := gpu.rig_entity_states[key]; found {
		return &gpu.rig_entity_states[key]
	}
	if !create do return nil
	gpu.rig_entity_states[key] = Rig_Entity_State{graph_index = RIG_GRAPH_INDEX_INVALID}
	return &gpu.rig_entity_states[key]
}

gpu_entity_set_rig_graph :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	graph_index: u32,
) -> bool {
	if gpu == nil do return false
	if graph_index != RIG_GRAPH_INDEX_INVALID && int(graph_index) >= len(gpu.rig_graphs) {
		return false
	}
	state := rig_entity_state_get(gpu, entity)
	if state == nil do return false
	state.graph_index = graph_index
	return true
}

gpu_entity_set_rig_target :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	target: mth.Vec3,
	pole: mth.Vec3 = {},
	target_weight: f32 = 1,
) -> bool {
	if gpu == nil do return false
	state := rig_entity_state_get(gpu, entity)
	if state == nil do return false
	state.target_position = {target.x, target.y, target.z, 0}
	state.pole = {pole.x, pole.y, pole.z, 0}
	state.target_weight = rig_clamp01(target_weight)
	return true
}

gpu_entity_set_rig_physics :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	bodies: []Gpu_Rig_Physics_Body,
	weight: f32,
) -> bool {
	if gpu == nil do return false
	state := rig_entity_state_get(gpu, entity)
	if state == nil do return false
	clear(&state.physics_bodies)
	count := min(len(bodies), RIG_MAX_PHYSICS_BODIES)
	if count > 0 do append(&state.physics_bodies, ..bodies[:count])
	state.physics_weight = rig_clamp01(weight)
	return true
}

gpu_entity_set_rig_queries :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	results: []Gpu_Rig_Query_Result,
) -> bool {
	if gpu == nil do return false
	state := rig_entity_state_get(gpu, entity)
	if state == nil do return false
	clear(&state.queries)
	if len(results) > 0 do append(&state.queries, ..results)
	if len(results) > 0 && state.target_weight <= 0 do state.target_weight = 1
	return true
}

gpu_entity_clear_rig_graph :: proc(gpu: ^GPU_Scene, entity: Entity) -> bool {
	if gpu == nil do return false
	if state, found := gpu.rig_entity_states[u32(entity.ix)]; found {
		state.graph_index = RIG_GRAPH_INDEX_INVALID
		gpu.rig_entity_states[u32(entity.ix)] = state
		return true
	}
	return false
}

// --- CPU pose VM ------------------------------------------------------------

@(private = "file")
rig_quart_norm :: proc(q: quaternion128) -> quaternion128 {
	l2 := q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
	if l2 <= 1e-12 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	inv := f32(1.0 / math.sqrt(f64(l2)))
	return quaternion(w = q.w * inv, x = q.x * inv, y = q.y * inv, z = q.z * inv)
}

@(private = "package")
rig_quat_rotate_vec :: proc(q: quaternion128, v: mth.Vec3) -> mth.Vec3 {
	// Unit-quaternion vector rotation: v + 2 * cross(qv, cross(qv, v) + qw * v).
	qv := mth.Vec3{q.x, q.y, q.z}
	t := rig_vec3_scale(mth.vec3_cross(qv, v), 2)
	return rig_vec3_add(rig_vec3_add(v, rig_vec3_scale(t, q.w)), mth.vec3_cross(qv, t))
}

@(private = "file")
rig_quat_from_axis_angle :: proc(axis: mth.Vec3, angle: f32) -> quaternion128 {
	half := f64(angle) * 0.5
	s := f32(math.sin(half))
	c := f32(math.cos(half))
	a := mth.vec3_norm(axis)
	return quaternion(w = c, x = a.x * s, y = a.y * s, z = a.z * s)
}

@(private = "file")
rig_quat_between :: proc(from, to: mth.Vec3) -> quaternion128 {
	if mth.vec3_len(from) <= 1e-6 || mth.vec3_len(to) <= 1e-6 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	a := mth.vec3_norm(from)
	b := mth.vec3_norm(to)
	dot := clamp(a.x * b.x + a.y * b.y + a.z * b.z, f32(-1), f32(1))
	if dot > 0.999999 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	cross := mth.vec3_cross(a, b)
	sq := cross.x * cross.x + cross.y * cross.y + cross.z * cross.z
	if sq < 1e-10 {
		if dot > 0 do return quaternion(w = 1, x = 0, y = 0, z = 0)
		helper := abs(a.y) < 0.9 ? mth.Vec3{0, 1, 0} : mth.Vec3{1, 0, 0}
		axis := mth.vec3_norm(mth.vec3_cross(a, helper))
		return rig_quat_from_axis_angle(axis, f32(math.PI))
	}
	angle := f32(math.atan2(f64(math.sqrt(f64(sq))), f64(dot)))
	return rig_quat_from_axis_angle(cross, angle)
}

@(private = "file")
rig_quat_conj :: proc(q: quaternion128) -> quaternion128 {
	return quaternion(w = q.w, x = -q.x, y = -q.y, z = -q.z)
}

@(private = "file")
rig_quat_scaled :: proc(q: quaternion128, t: f32) -> quaternion128 {
	if t <= 0 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	if t >= 1 do return rig_quart_norm(q)
	qn := rig_quart_norm(q)
	if qn.w < 0 do qn = quaternion(w = -qn.w, x = -qn.x, y = -qn.y, z = -qn.z)
	vlen := f32(math.sqrt(f64(qn.x * qn.x + qn.y * qn.y + qn.z * qn.z)))
	if vlen < 1e-7 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	angle := f32(2 * math.atan2(f64(vlen), f64(qn.w)))
	axis := mth.Vec3{qn.x / vlen, qn.y / vlen, qn.z / vlen}
	return rig_quat_from_axis_angle(axis, angle * t)
}

@(private = "file")
rig_quat_nlerp :: proc(a, b: quaternion128, t: f32) -> quaternion128 {
	if t <= 0 do return rig_quart_norm(a)
	if t >= 1 do return rig_quart_norm(b)
	qa := rig_quart_norm(a)
	qb := rig_quart_norm(b)
	dot := qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z
	if dot < 0 do qb = quaternion(w = -qb.w, x = -qb.x, y = -qb.y, z = -qb.z)
	return rig_quart_norm(quaternion(
		w = qa.w + (qb.w - qa.w) * t,
		x = qa.x + (qb.x - qa.x) * t,
		y = qa.y + (qb.y - qa.y) * t,
		z = qa.z + (qb.z - qa.z) * t,
	))
}

@(private = "file")
rig_is_descendant :: proc(parents: []u32, ancestor: u32, bone: u32) -> bool {
	cur := bone
	for guard := 0; guard < len(parents); guard += 1 {
		if cur == ancestor do return true
		if int(cur) >= len(parents) do return false
		p := parents[cur]
		if p == 0xFFFFFFFF || p == cur do return false
		cur = p
	}
	return false
}

// rig_rotate_subtree rotates a bone and all of its descendants around `pivot`
// in world space. Using real subtree transforms keeps child positions valid
// after an IK or look-at rotation instead of only changing orientations.
@(private = "file")
rig_rotate_subtree :: proc(
	parents: []u32,
	bone: u32,
	pivot: mth.Vec3,
	delta: quaternion128,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	if int(bone) >= len(world_pos) do return
	for j in 0 ..< len(world_pos) {
		if !rig_is_descendant(parents, bone, u32(j)) do continue
		rel := mth.vec3_sub(world_pos[j], pivot)
		world_pos[j] = rig_vec3_add(pivot, rig_quat_rotate_vec(delta, rel))
		world_rot[j] = rig_quart_norm(mth.quat_mul(delta, world_rot[j]))
	}
}

@(private = "file")
rig_translate_subtree :: proc(
	parents: []u32,
	bone: u32,
	delta: mth.Vec3,
	world_pos: []mth.Vec3,
) {
	if int(bone) >= len(world_pos) do return
	for j in 0 ..< len(world_pos) {
		if !rig_is_descendant(parents, bone, u32(j)) do continue
		world_pos[j] = rig_vec3_add(world_pos[j], delta)
	}
}

@(private = "file")
rig_command_target :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	queries: []Gpu_Rig_Query_Result,
) -> (mth.Vec3, bool) {
	if cmd.flags & RIG_CMD_FLAG_USE_QUERY != 0 {
		q := int(inst.query_result_index)
		if q >= 0 && q < len(queries) && queries[q].hit != 0 {
			return {queries[q].position[0], queries[q].position[1], queries[q].position[2]}, true
		}
	}
	return {inst.target_position[0], inst.target_position[1], inst.target_position[2]}, true
}

@(private = "file")
rig_foot_target :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	queries: []Gpu_Rig_Query_Result,
) -> (position: mth.Vec3, normal: mth.Vec3, hit: bool, ok: bool) {
	base := int(inst.query_result_index)
	count := int(inst.query_result_count)
	if count <= 0 && base >= 0 && base < len(queries) do count = 1
	first_hit := -1
	matched := -1
	for i in 0 ..< count {
		q_index := base + i
		if q_index < 0 || q_index >= len(queries) do break
		q := queries[q_index]
		if q.hit == 0 do continue
		if first_hit < 0 do first_hit = q_index
		if q.bone_index == cmd.bone_c {
			matched = q_index
			break
		}
	}
	chosen := matched >= 0 ? matched : first_hit
	if chosen >= 0 {
		q := queries[chosen]
		normal = {q.normal[0], q.normal[1], q.normal[2]}
		if mth.vec3_len(normal) <= 1e-5 do normal = {0, 1, 0}
		return {q.position[0], q.position[1], q.position[2]}, mth.vec3_norm(normal), true, true
	}
	if inst.target_weight > 0 {
		return {inst.target_position[0], inst.target_position[1], inst.target_position[2]}, {0, 1, 0}, false, true
	}
	return {}, {0, 1, 0}, false, false
}

@(private = "file")
rig_two_bone_solve :: proc(
	parents: []u32,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
	a, b, c: int,
	target: mth.Vec3,
	weight: f32,
	stretch: bool,
	max_stretch: f32,
	pole: mth.Vec3,
) {
	if a >= len(world_pos) || b >= len(world_pos) || c >= len(world_pos) do return
	pa := world_pos[a]
	pb := world_pos[b]
	pc := world_pos[c]
	l1 := mth.vec3_len(mth.vec3_sub(pb, pa))
	l2 := mth.vec3_len(mth.vec3_sub(pc, pb))
	if l1 <= 1e-5 || l2 <= 1e-5 do return
	to_target := mth.vec3_sub(target, pa)
	dist := mth.vec3_len(to_target)
	max_len := l1 + l2
	min_len := abs(l1 - l2) + 1e-4
	if stretch do max_len = max_len * max(max_stretch, f32(1))
	if dist <= 1e-5 do return
	direction := rig_vec3_scale(to_target, 1.0 / dist)
	dist_clamped := clamp(dist, min_len, max_len - 1e-4)
	if dist_clamped <= 1e-5 do dist_clamped = 1e-5

	dot_pole := pole.x * direction.x + pole.y * direction.y + pole.z * direction.z
	pole_perp := mth.vec3_sub(pole, rig_vec3_scale(direction, dot_pole))
	if mth.vec3_len(pole_perp) <= 1e-5 {
		pole_perp = mth.vec3_cross(direction, {1, 0, 0})
		if mth.vec3_len(pole_perp) <= 1e-5 do pole_perp = mth.vec3_cross(direction, {0, 1, 0})
	}
	pole_perp = mth.vec3_norm(pole_perp)

	along := (l1 * l1 - l2 * l2 + dist_clamped * dist_clamped) / (2.0 * dist_clamped)
	along = clamp(along, 0, l1)
	h := math.sqrt(max(l1 * l1 - along * along, f32(0)))
	mid := mth.Vec3 {
		pa.x + direction.x * along + pole_perp.x * h,
		pa.y + direction.y * along + pole_perp.y * h,
		pa.z + direction.z * along + pole_perp.z * h,
	}
	end := mth.Vec3 {
		pa.x + direction.x * dist_clamped,
		pa.y + direction.y * dist_clamped,
		pa.z + direction.z * dist_clamped,
	}

	root_delta := rig_quat_scaled(
		rig_quat_between(mth.vec3_sub(pb, pa), mth.vec3_sub(mid, pa)),
		weight,
	)
	rig_rotate_subtree(parents, u32(a), pa, root_delta, world_pos, world_rot)
	pb_new := world_pos[b]
	pc_new := world_pos[c]
	mid_delta := rig_quat_scaled(
		rig_quat_between(mth.vec3_sub(pc_new, pb_new), mth.vec3_sub(end, pb_new)),
		weight,
	)
	rig_rotate_subtree(parents, u32(b), pb_new, mid_delta, world_pos, world_rot)
}

@(private = "file")
rig_cpu_two_bone_ik :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	parents: []u32,
	queries: []Gpu_Rig_Query_Result,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	weight := rig_clamp01(cmd.weight) * rig_clamp01(inst.target_weight)
	if weight <= 0 do return
	target, target_ok := rig_command_target(cmd, inst, queries)
	if !target_ok do return
	pole := mth.Vec3{inst.pole[0], inst.pole[1], inst.pole[2]}
	rig_two_bone_solve(
		parents, world_pos, world_rot,
		int(cmd.bone_a), int(cmd.bone_b), int(cmd.bone_c),
		target, weight,
		(cmd.flags & RIG_CMD_FLAG_STRETCH) != 0, cmd.max_angle, pole,
	)
}

@(private = "file")
rig_cpu_foot_ik :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	parents: []u32,
	queries: []Gpu_Rig_Query_Result,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	weight := rig_clamp01(cmd.weight) * rig_clamp01(inst.target_weight)
	if weight <= 0 do return
	a := int(cmd.bone_a)
	b := int(cmd.bone_b)
	c := int(cmd.bone_c)
	if a >= len(world_pos) || b >= len(world_pos) || c >= len(world_pos) do return
	l1 := mth.vec3_len(mth.vec3_sub(world_pos[b], world_pos[a]))
	l2 := mth.vec3_len(mth.vec3_sub(world_pos[c], world_pos[b]))
	if l1 <= 1e-5 || l2 <= 1e-5 do return
	target, normal, hit, ok := rig_foot_target(cmd, inst, queries)
	if !ok do return
	if offset := cmd.pole[0]; offset != 0 {
		up := hit ? normal : mth.Vec3{0, 1, 0}
		target = rig_vec3_add(target, rig_vec3_scale(up, offset))
	}
	if (cmd.flags & RIG_CMD_FLAG_PELVIS_DROP) != 0 && cmd.target_bone < RIG_BONE_INVALID {
		dist := mth.vec3_len(mth.vec3_sub(target, world_pos[a]))
		excess := dist - (l1 + l2)
		if excess > 1e-4 {
			rig_translate_subtree(parents, cmd.target_bone, {0, -excess, 0}, world_pos)
		}
	}
	pole := mth.Vec3{inst.pole[0], inst.pole[1], inst.pole[2]}
	rig_two_bone_solve(parents, world_pos, world_rot, a, b, c, target, weight, false, 1, pole)
}

@(private = "file")
rig_cpu_look_at :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	parents: []u32,
	queries: []Gpu_Rig_Query_Result,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	bone := int(cmd.bone_a)
	if bone >= len(world_pos) do return
	weight := rig_clamp01(cmd.weight) * rig_clamp01(inst.target_weight)
	target: mth.Vec3
	if (cmd.flags & RIG_CMD_FLAG_LOOK_DIRECTION) != 0 {
		direction := mth.Vec3{inst.look_direction[0], inst.look_direction[1], inst.look_direction[2]}
		if mth.vec3_len(direction) <= 1e-5 do return
		weight = rig_clamp01(cmd.weight) * rig_clamp01(inst.look_direction[3])
		if weight <= 0 do return
		target = rig_vec3_add(world_pos[bone], rig_vec3_scale(mth.vec3_norm(direction), 1000))
	} else {
		if weight <= 0 do return
		target_ok: bool
		target, target_ok = rig_command_target(cmd, inst, queries)
		if !target_ok do return
	}
	to_target := mth.vec3_sub(target, world_pos[bone])
	if mth.vec3_len(to_target) <= 1e-5 do return
	forward := rig_quat_rotate_vec(world_rot[bone], {0, 1, 0})
	delta := rig_quat_between(forward, to_target)
	if cmd.max_angle > 0 {
		q := rig_quart_norm(delta)
		if q.w < 0 do q = quaternion(w = -q.w, x = -q.x, y = -q.y, z = -q.z)
		vlen := f32(math.sqrt(f64(q.x * q.x + q.y * q.y + q.z * q.z)))
		if vlen > 1e-7 {
			angle := f32(2 * math.atan2(f64(vlen), f64(q.w)))
			max_a := cmd.max_angle * (math.PI / 180.0)
			if angle > max_a {
				axis := mth.Vec3{q.x / vlen, q.y / vlen, q.z / vlen}
				delta = rig_quat_from_axis_angle(axis, max_a)
			}
		}
	}
	rig_rotate_subtree(
		parents, cmd.bone_a, world_pos[bone],
		rig_quat_scaled(delta, weight), world_pos, world_rot,
	)
}

@(private = "file")
rig_quat_clamp_angle :: proc(q: quaternion128, max_radians: f32) -> quaternion128 {
	if max_radians <= 0 do return q
	qn := rig_quart_norm(q)
	if qn.w < 0 do qn = quaternion(w = -qn.w, x = -qn.x, y = -qn.y, z = -qn.z)
	vlen := f32(math.sqrt(f64(qn.x * qn.x + qn.y * qn.y + qn.z * qn.z)))
	if vlen <= 1e-7 do return quaternion(w = 1, x = 0, y = 0, z = 0)
	angle := f32(2 * math.atan2(f64(vlen), f64(qn.w)))
	if angle <= max_radians do return qn
	axis := mth.Vec3{qn.x / vlen, qn.y / vlen, qn.z / vlen}
	return rig_quat_from_axis_angle(axis, max_radians)
}

@(private = "file")
rig_cpu_ccd :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	chains: []u32,
	parents: []u32,
	queries: []Gpu_Rig_Query_Result,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	weight := rig_clamp01(cmd.weight) * rig_clamp01(inst.target_weight)
	if weight <= 0 do return
	count := int(min(cmd.chain_count, u32(RIG_MAX_CHAIN_BONES)))
	start := int(cmd.chain_offset)
	if count < 2 || start < 0 || start + count > len(chains) do return
	chain: [RIG_MAX_CHAIN_BONES]int
	for i in 0 ..< count {
		bone := int(chains[start + i])
		if bone >= len(world_pos) do return
		chain[i] = bone
	}
	target, target_ok := rig_command_target(cmd, inst, queries)
	if !target_ok do return
	tip := chain[count - 1]
	iters := int(clamp(cmd.iterations, u32(1), u32(32)))
	max_angle := cmd.max_angle > 0 ? cmd.max_angle * (math.PI / 180.0) : f32(0)
	for _ in 0 ..< iters {
		for i := count - 2; i >= 0; i -= 1 {
			joint := chain[i]
			joint_pos := world_pos[joint]
			if mth.vec3_len(mth.vec3_sub(target, joint_pos)) <= 1e-5 do continue
			delta := rig_quat_between(
				mth.vec3_sub(world_pos[tip], joint_pos),
				mth.vec3_sub(target, joint_pos),
			)
			if max_angle > 0 do delta = rig_quat_clamp_angle(delta, max_angle)
			delta = rig_quat_scaled(delta, weight)
			rig_rotate_subtree(parents, u32(joint), joint_pos, delta, world_pos, world_rot)
		}
		if mth.vec3_len(mth.vec3_sub(target, world_pos[tip])) <= 0.001 do break
	}
}

@(private = "file")
rig_cpu_wind :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	chains: []u32,
	parents: []u32,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	if cmd.weight <= 0 do return
	wind := mth.Vec3{inst.wind[0], inst.wind[1], inst.wind[2]}
	speed := mth.vec3_len(wind)
	if speed <= 1e-5 do return
	count := int(min(cmd.chain_count, u32(RIG_MAX_CHAIN_BONES)))
	start := int(cmd.chain_offset)
	if count < 2 || start < 0 || start + count > len(chains) do return
	chain: [RIG_MAX_CHAIN_BONES]int
	for i in 0 ..< count {
		bone := int(chains[start + i])
		if bone >= len(world_pos) do return
		chain[i] = bone
	}
	reference := cmd.pole[0] > 0 ? cmd.pole[0] : f32(8)
	response := clamp(speed / reference, f32(0), f32(1)) * rig_clamp01(cmd.weight)
	if response <= 0 do return
	max_angle := cmd.max_angle > 0 ? cmd.max_angle * (math.PI / 180.0) : f32(0)
	if max_angle <= 0 do return
	per_joint := max_angle * response / f32(count - 1)
	if per_joint <= 0 do return
	wdir := rig_vec3_scale(wind, 1.0 / speed)
	for i in 0 ..< count - 1 {
		bone := chain[i]
		child := chain[i + 1]
		cur := mth.vec3_sub(world_pos[child], world_pos[bone])
		if mth.vec3_len(cur) <= 1e-5 do continue
		delta := rig_quat_between(cur, wdir)
		delta = rig_quat_clamp_angle(delta, per_joint)
		rig_rotate_subtree(parents, u32(bone), world_pos[bone], delta, world_pos, world_rot)
	}
}

@(private = "file")
rig_cpu_fabrik :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	chains: []u32,
	parents: []u32,
	queries: []Gpu_Rig_Query_Result,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	weight := rig_clamp01(cmd.weight) * rig_clamp01(inst.target_weight)
	if weight <= 0 do return
	count := int(min(cmd.chain_count, u32(RIG_MAX_CHAIN_BONES)))
	start := int(cmd.chain_offset)
	if count < 2 || start < 0 || start + count > len(chains) do return
	chain: [RIG_MAX_CHAIN_BONES]int
	lengths: [RIG_MAX_CHAIN_BONES]f32
	total_len := f32(0)
	for i in 0 ..< count {
		bone := int(chains[start + i])
		if bone >= len(world_pos) do return
		chain[i] = bone
		if i > 0 {
			lengths[i - 1] = mth.vec3_len(mth.vec3_sub(world_pos[bone], world_pos[chain[i - 1]]))
			total_len += lengths[i - 1]
		}
	}
	root_pos := world_pos[chain[0]]
	target, target_ok := rig_command_target(cmd, inst, queries)
	if !target_ok do return
	root_to_target := mth.vec3_sub(target, root_pos)
	dist := mth.vec3_len(root_to_target)
	if total_len <= 1e-5 || dist <= 1e-5 do return

	positions: [RIG_MAX_CHAIN_BONES]mth.Vec3
	for i in 0 ..< count do positions[i] = world_pos[chain[i]]

	if dist >= total_len {
		dir := rig_vec3_scale(root_to_target, 1.0 / dist)
		for i in 1 ..< count {
			positions[i] = rig_vec3_add(positions[i - 1], rig_vec3_scale(dir, lengths[i - 1]))
		}
	} else {
		iters := int(clamp(cmd.iterations, u32(1), u32(32)))
		for _ in 0 ..< iters {
			positions[count - 1] = target
			for i := count - 2; i >= 0; i -= 1 {
				dir := mth.vec3_norm(mth.vec3_sub(positions[i], positions[i + 1]))
				positions[i] = rig_vec3_add(positions[i + 1], rig_vec3_scale(dir, lengths[i]))
			}
			positions[0] = root_pos
			for i in 1 ..< count {
				dir := mth.vec3_norm(mth.vec3_sub(positions[i], positions[i - 1]))
				positions[i] = rig_vec3_add(positions[i - 1], rig_vec3_scale(dir, lengths[i - 1]))
			}
		}
	}

	// Rotate each segment toward the solved direction. Sequential subtree
	// rotation carries the already-solved child into place for the next bone.
	for i in 0 ..< count - 1 {
		bone := chain[i]
		next_bone := chain[i + 1]
		cur_dir := mth.vec3_norm(mth.vec3_sub(world_pos[next_bone], world_pos[bone]))
		want_dir := mth.vec3_norm(mth.vec3_sub(positions[i + 1], positions[i]))
		delta := rig_quat_scaled(rig_quat_between(cur_dir, want_dir), weight)
		rig_rotate_subtree(parents, u32(bone), world_pos[bone], delta, world_pos, world_rot)
	}
}

@(private = "file")
rig_cpu_physics_pose :: proc(
	cmd: ^Gpu_Rig_Command,
	inst: ^Gpu_Rig_Instance,
	parents: []u32,
	physics_bodies: []Gpu_Rig_Physics_Body,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	weight := rig_clamp01(inst.physics_weight) * rig_clamp01(cmd.weight)
	if weight <= 0 do return
	base := int(inst.physics_body_base)
	count := int(inst.physics_body_count)
	if base < 0 || base + count > len(physics_bodies) do return
	for i in 0 ..< count {
		body := physics_bodies[base + i]
		bone := int(body.bone_index)
		if bone < 0 || bone >= len(world_pos) do continue
		target_pos := mth.Vec3{body.position[0], body.position[1], body.position[2]}
		target_rot := quaternion(
			w = body.rotation[3],
			x = body.rotation[0],
			y = body.rotation[1],
			z = body.rotation[2],
		)
		cur_pos := world_pos[bone]
		cur_rot := world_rot[bone]
		delta_rot := rig_quat_scaled(
			mth.quat_mul(rig_quart_norm(target_rot), rig_quat_conj(cur_rot)),
			weight,
		)
		rig_rotate_subtree(parents, u32(bone), cur_pos, delta_rot, world_pos, world_rot)
			rig_translate_subtree(    
			parents, u32(bone),
			rig_vec3_scale(mth.vec3_sub(target_pos, cur_pos), weight),
			world_pos,
		)
		_ = cur_rot
	}
}

// gpu_rig_cpu_eval executes a compiled rig graph on the CPU pose VM. It is the
// fallback for cpu_required graphs and the reference used to validate the GPU
// node contract in headless tests. world_pos/world_rot are the per-joint world
// pose; parents is the joint parent table (0xFFFFFFFF for roots).
gpu_rig_cpu_eval :: proc(
	graph: ^Gpu_Rig_Graph,
	inst: Gpu_Rig_Instance,
	chains: []u32,
	parents: []u32,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
	physics_bodies: []Gpu_Rig_Physics_Body = nil,
	queries: []Gpu_Rig_Query_Result = nil,
) {
	if graph == nil do return
	cmd_count := min(int(graph.command_count), RIG_MAX_COMMANDS)
	inst_ptr := inst
	for ci in 0 ..< cmd_count {
		cmd := &graph.commands[ci]
		switch cmd.kind {
		case RIG_CMD_TWO_BONE_IK:
			rig_cpu_two_bone_ik(cmd, &inst_ptr, parents, queries, world_pos, world_rot)
		case RIG_CMD_FOOT_IK:
			rig_cpu_foot_ik(cmd, &inst_ptr, parents, queries, world_pos, world_rot)
		case RIG_CMD_LOOK_AT:
			rig_cpu_look_at(cmd, &inst_ptr, parents, queries, world_pos, world_rot)
		case RIG_CMD_FABRIK:
			rig_cpu_fabrik(cmd, &inst_ptr, chains, parents, queries, world_pos, world_rot)
		case RIG_CMD_CCD:
			rig_cpu_ccd(cmd, &inst_ptr, chains, parents, queries, world_pos, world_rot)
		case RIG_CMD_WIND:
			rig_cpu_wind(cmd, &inst_ptr, chains, parents, world_pos, world_rot)
		case RIG_CMD_FULL_BODY_IK:
			if cmd.chain_count >= 2 {
				rig_cpu_fabrik(cmd, &inst_ptr, chains, parents, queries, world_pos, world_rot)
			} else if cmd.bone_a < RIG_BONE_INVALID {
				rig_cpu_look_at(cmd, &inst_ptr, parents, queries, world_pos, world_rot)
			}
		case RIG_CMD_PHYSICS_POSE:
			rig_cpu_physics_pose(cmd, &inst_ptr, parents, physics_bodies, world_pos, world_rot)
		case RIG_CMD_TWIST, RIG_CMD_SPRING, RIG_CMD_STRETCH:
			// Secondary/offset nodes are no-ops in the runtime contract; they are
			// validated and listed so the GPU and CPU command lists stay in lockstep.
		case:
		}
	}
}

// --- Runtime update ---------------------------------------------------------


@(private = "file")
rig_compute_world :: proc(
	j: int,
	parents: []u32,
	local_pos: []mth.Vec3,
	local_rot: []quaternion128,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
	computed: []u8,
) {
	if j < 0 || j >= len(world_pos) || computed[j] != 0 do return
	computed[j] = 1
	parent := parents[j]
	if parent == 0xFFFFFFFF || int(parent) >= len(world_pos) || int(parent) == j {
		world_pos[j] = local_pos[j]
		world_rot[j] = local_rot[j]
		return
	}
	rig_compute_world(int(parent), parents, local_pos, local_rot, world_pos, world_rot, computed)
	p := world_pos[int(parent)]
	q := world_rot[int(parent)]
	offset := rig_quat_rotate_vec(q, local_pos[j])
	world_pos[j] = rig_vec3_add(p, offset)
	world_rot[j] = rig_quart_norm(mth.quat_mul(q, local_rot[j]))
}

// gpu_rig_cpu_eval_slot builds the animated pose for one render slot and runs
// the CPU VM into out_pose. Used for cpu_required graphs.
@(private)
gpu_rig_cpu_eval_slot :: proc(
	gpu: ^GPU_Scene,
	slot: int,
	entity: Entity,
	entity_state: ^Rig_Entity_State,
	skin_index: u32,
	out_pose: []Gpu_Bone_Pose,
) {
	if gpu == nil || entity_state == nil do return
	joint_count := int(gpu.skin_instances[slot].joint_count)
	if joint_count <= 0 || joint_count > len(out_pose) do return
	if skin_index >= u32(len(gpu.skin_sources)) || skin_index >= u32(len(gpu.skin_model_clips)) do return
	if int(entity_state.graph_index) >= len(gpu.rig_graphs) do return
	src := &gpu.skin_sources[skin_index]
	clips := gpu.skin_model_clips[skin_index].clips[:]

	world_pos := make([]mth.Vec3, joint_count, context.temp_allocator)
	world_rot := make([]quaternion128, joint_count, context.temp_allocator)
	local_pos := make([]mth.Vec3, joint_count, context.temp_allocator)
	local_rot := make([]quaternion128, joint_count, context.temp_allocator)
	computed := make([]u8, joint_count, context.temp_allocator)

	pb := gpu_skin_playback_get(gpu, entity)
	slots, rate := socket_resolve_slots(gpu, entity, pb)
	now := gpu_skin_now(gpu)
	for j in 0 ..< joint_count {
		local := socket_blended_local(
			src, clips, slots[:], rate, now, j, joint_count,
		)
		p, q, _ := mth.mat4_decompose_trs(local)
		local_pos[j] = p
		local_rot[j] = rig_quart_norm(q)
	}
	parents := src.joint_parent
	for j in 0 ..< joint_count {
		rig_compute_world(j, parents, local_pos, local_rot, world_pos, world_rot, computed)
	}

	inst := gpu.rig_instances[slot]
	graph := &gpu.rig_graphs[entity_state.graph_index]
	gpu_rig_cpu_eval(
		graph,
		inst,
		gpu.rig_chain_bones[:],
		parents,
		world_pos,
		world_rot,
		gpu.rig_physics_bodies[:],
		gpu.rig_query_results[:],
	)
	for j in 0 ..< joint_count {
		out_pose[j] = Gpu_Bone_Pose { m = mth.mat4_from_trs(world_pos[j], world_rot[j], {1, 1, 1}) }
	}
}

@(private = "file")
rig_wind_nonzero :: proc(w: [3]f32) -> bool {
	return w[0] * w[0] + w[1] * w[1] + w[2] * w[2] > 1e-8
}

// rig_sample_entity_wind reads the chunk-cell wind for one render instance.
// Authored cell wind wins when present; unset cells and preview/out-of-world
// instances fall back to the seeded atmosphere wind with per-cell variation.
@(private = "file")
rig_sample_entity_wind :: proc(scene: ^Render_Scene, instance: Render_Instance) -> [4]f32 {
	sample: [3]f32
	if Core.engine_ecs_sample_wind(handle_from_entity(instance.entity), &sample) &&
	   rig_wind_nonzero(sample) {
		return {sample[0], sample[1], sample[2], 1}
	}
	if scene != nil && int(instance.transform_index) < len(scene.transforms) {
		world := scene.transforms[instance.transform_index].world
		position := [3]f32{world[12], world[13], world[14]}
		if Core.engine_ecs_sample_wind_at_position(position, &sample) &&
		   rig_wind_nonzero(sample) {
			return {sample[0], sample[1], sample[2], 1}
		}
		wind := Core.atmosphere_wind_at(BF_GPU_STATE.module.effective_atmosphere, position)
		return {wind[0], wind[1], wind[2], 1}
	}
	return {}
}

// gpu_rig_update fills the per-slot rig instance table, reserves GPU bone-pose
// blocks and evaluates cpu_required graphs into the host-uploaded CPU pose
// buffer. Called once per frame after gpu_skin_update.
gpu_rig_update :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	if gpu == nil || scene == nil do return

	allocator := gpu.allocator
	if allocator.procedure == nil do allocator = context.allocator

	slot_count := len(scene.instances)
	resize(&gpu.rig_instances, slot_count)
	for i in 0 ..< slot_count do gpu.rig_instances[i] = Gpu_Rig_Instance{}
	gpu.rig_instance_count = 0
	gpu.rig_max_joints = 0
	gpu.rig_max_commands = 0

	if gpu.rig_bone_poses == nil do gpu.rig_bone_poses = make([dynamic]Gpu_Bone_Pose, 0, 64, allocator)
	if gpu.rig_cpu_poses == nil do gpu.rig_cpu_poses = make([dynamic]Gpu_Bone_Pose, 0, 64, allocator)
	if gpu.rig_physics_bodies == nil do gpu.rig_physics_bodies = make([dynamic]Gpu_Rig_Physics_Body, 0, 64, allocator)
	if gpu.rig_query_results == nil do gpu.rig_query_results = make([dynamic]Gpu_Rig_Query_Result, 0, 64, allocator)
	gpu.rig_bone_pose_joints = 0
	gpu.rig_cpu_pose_joints = 0
	clear(&gpu.rig_cpu_poses)
	clear(&gpu.rig_physics_bodies)
	clear(&gpu.rig_query_results)

	if gpu.rig_entity_states == nil do return

	for instance, slot in scene.instances {
		if .Live not_in instance.flags do continue
		entity_index := u32(instance.entity.ix)
		entity_state, found := gpu.rig_entity_states[entity_index]
		if !found || entity_state.graph_index == RIG_GRAPH_INDEX_INVALID do continue
		if int(entity_state.graph_index) >= len(gpu.rig_graphs) do continue
		skin_index := gpu_model_skin_index(gpu, instance.gpu_model)
		if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do continue
		if gpu.skin_models[skin_index].is_skinned == 0 do continue
		joint_count := gpu.skin_models[skin_index].joint_count
		if joint_count == 0 do continue
		graph := &gpu.rig_graphs[entity_state.graph_index]

		inst := &gpu.rig_instances[slot]
		inst.rig_graph_index = entity_state.graph_index
		inst.joint_count = joint_count
		inst.flags = RIG_INSTANCE_ENABLED
		inst.physics_body_base = u32(len(gpu.rig_physics_bodies))
		inst.physics_body_count = u32(min(len(entity_state.physics_bodies), RIG_MAX_PHYSICS_BODIES))
		if inst.physics_body_count > 0 {
			append(&gpu.rig_physics_bodies, ..entity_state.physics_bodies[:inst.physics_body_count])
		}
		inst.query_result_index = u32(len(gpu.rig_query_results))
		inst.query_result_count = u32(len(entity_state.queries))
		if len(entity_state.queries) > 0 do append(&gpu.rig_query_results, ..entity_state.queries[:])
		inst.physics_weight = entity_state.physics_weight
		inst.target_weight = entity_state.target_weight
		inst.target_position = entity_state.target_position
		inst.pole = entity_state.pole
		inst.wind = rig_sample_entity_wind(scene, instance)
		if look_state, has_look := gpu.look_at_states[entity_index]; has_look && look_state.active {
			inst.look_direction = {
				look_state.direction[0], look_state.direction[1], look_state.direction[2],
				look_state.weight,
			}
		}

		if graph.command_count > gpu.rig_max_commands do gpu.rig_max_commands = graph.command_count
		if joint_count > gpu.rig_max_joints do gpu.rig_max_joints = joint_count

		if graph.cpu_required != 0 {
			inst.flags |= RIG_INSTANCE_CPU_PATH
			inst.cpu_pose_base = gpu.rig_cpu_pose_joints
			old_len := len(gpu.rig_cpu_poses)
			resize(&gpu.rig_cpu_poses, old_len + int(joint_count))
			out := gpu.rig_cpu_poses[old_len:old_len + int(joint_count)]
			gpu_rig_cpu_eval_slot(gpu, slot, instance.entity, &entity_state, skin_index, out)
			gpu.rig_cpu_pose_joints += joint_count
		} else {
			inst.bone_pose_base = gpu.rig_bone_pose_joints
			gpu.rig_bone_pose_joints += joint_count
		}
		gpu.rig_instance_count += 1
	}
	if gpu.rig_cpu_pose_joints == 0 {
		clear(&gpu.rig_cpu_poses)
	}
}

// gpu_rig_destroy_entity frees an entity's rig bridge state.
gpu_rig_destroy_entity :: proc(gpu: ^GPU_Scene, entity: Entity) {
	if gpu == nil do return
	key := u32(entity.ix)
	if state, found := gpu.rig_entity_states[key]; found {
		if state.physics_bodies != nil do delete(state.physics_bodies)
		if state.queries != nil do delete(state.queries)
		delete_key(&gpu.rig_entity_states, key)
	}
}
