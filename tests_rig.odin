// CPU-only tests for Rig graph compilation, the CPU pose VM and the physics
// pose bridge. The GPU pass is covered by the RigPose.comp contract and the
// shared command layout asserts.

package BF_GPU

import "core:math"
import "core:strings"
import "core:testing"

import BG "../BF_Graph"
import mth "../../Core/BF_Math"

@(private)
rig_test_skeleton :: proc() -> Skin_Model_Source {
	src: Skin_Model_Source
	src.joint_parent = make([]u32, 4)
	src.rest = make([]Gpu_Clip_Frame, 4)
	src.joint_names = make([]string, 4)
	src.joint_aliases = make([]string, 4)
	src.joint_parent[0] = 0xFFFFFFFF
	src.joint_parent[1] = 0
	src.joint_parent[2] = 1
	src.joint_parent[3] = 2
	positions := [?][3]f32{{0, 0, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}}
	for i in 0 ..< 4 {
		src.rest[i] = Gpu_Clip_Frame {
			position = {positions[i][0], positions[i][1], positions[i][2], 0},
			rotation = {0, 0, 0, 1},
			scale    = {1, 1, 1, 1},
		}
	}
	src.joint_names[0] = "root"
	src.joint_names[1] = "upper"
	src.joint_names[2] = "lower"
	src.joint_names[3] = "tip"
	return src
}

@(private)
rig_test_skeleton_destroy :: proc(src: ^Skin_Model_Source) {
	delete(src.joint_parent)
	delete(src.rest)
	delete(src.joint_names)
	delete(src.joint_aliases)
	src^ = {}
}

@(private)
rig_test_base_pose :: proc(
	n: int,
	world_pos: []mth.Vec3,
	world_rot: []quaternion128,
) {
	for i in 0 ..< n {
		world_pos[i] = {0, f32(i), 0}
		world_rot[i] = quaternion(w = 1, x = 0, y = 0, z = 0)
	}
}

@(private)
rig_test_wire :: proc(
	graph: ^BG.Graph,
	from_node: BG.Graph_Node_ID,
	from_name: string,
	to_node: BG.Graph_Node_ID,
	to_name: string,
) -> bool {
	from := BG.Graph_Find_Port(graph, from_node, from_name, .Output)
	to := BG.Graph_Find_Port(graph, to_node, to_name, .Input)
	if from.index == 0 || to.index == 0 do return false
	return BG.Graph_Connect(graph, from_node, from, to_node, to).index != 0
}

@(private)
rig_test_look_at_graph :: proc() -> BG.Graph {
	graph: BG.Graph
	graph.kind_name = strings.clone(BG.ANIM_KIND_RIG)
	input := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Pose Input")
	look := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Look At")
	target := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Vector3 Input")
	output := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Pose Output")
	BG.Graph_Set_Config_Value(&graph, look, "bone", BG.Graph_Value("lower"))
	_ = rig_test_wire(&graph, input, "Pose", look, "Pose")
	_ = rig_test_wire(&graph, target, "Value", look, "Target Position")
	_ = rig_test_wire(&graph, look, "Pose", output, "Pose")
	return graph
}

@(private)
rig_test_two_bone_graph :: proc() -> BG.Graph {
	graph: BG.Graph
	graph.kind_name = strings.clone(BG.ANIM_KIND_RIG)
	input := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Pose Input")
	target := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Vector3 Input")
	make := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Make Transform")
	ik := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Two Bone IK")
	output := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Pose Output")
	BG.Graph_Set_Config_Value(&graph, ik, "root_bone", BG.Graph_Value("upper"))
	BG.Graph_Set_Config_Value(&graph, ik, "mid_bone", BG.Graph_Value("lower"))
	BG.Graph_Set_Config_Value(&graph, ik, "end_bone", BG.Graph_Value("tip"))
	_ = rig_test_wire(&graph, input, "Pose", ik, "Pose")
	_ = rig_test_wire(&graph, target, "Value", make, "Position")
	_ = rig_test_wire(&graph, make, "Transform", ik, "Target")
	_ = rig_test_wire(&graph, ik, "Pose", output, "Pose")
	return graph
}

@(private)
rig_test_collision_fbik_graph :: proc() -> BG.Graph {
	graph: BG.Graph
	graph.kind_name = strings.clone(BG.ANIM_KIND_RIG)
	input := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Pose Input")
	fbik := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Full Body IK (Collision)")
	output := BG.Graph_Add_Anim_Node(&graph, BG.Animation_Catalog(), "Pose Output")
	_ = rig_test_wire(&graph, input, "Pose", fbik, "Pose")
	_ = rig_test_wire(&graph, fbik, "Pose", output, "Pose")
	return graph
}

@(private)
rig_test_scene :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	test_skin_scene(gpu, scene, 0)
	gpu.skin_models[0] = Gpu_Skin_Model {
		joint_count = 4,
		clip_count  = 0,
		is_skinned  = 1,
	}
	gpu.skin_sources = make([dynamic]Skin_Model_Source, 1)
	gpu.skin_sources[0] = rig_test_skeleton()
	gpu.rig_graphs = make([dynamic]Gpu_Rig_Graph, 0, 4)
	gpu.rig_chain_bones = make([dynamic]u32, 0, 16)
	gpu.rig_entity_states = make(map[u32]Rig_Entity_State)
	gpu.rig_instances = make([dynamic]Gpu_Rig_Instance, 0, 4)
	gpu.rig_bone_poses = make([dynamic]Gpu_Bone_Pose, 0, 16)
	gpu.rig_cpu_poses = make([dynamic]Gpu_Bone_Pose, 0, 16)
	gpu.rig_physics_bodies = make([dynamic]Gpu_Rig_Physics_Body, 0, 16)
	gpu.rig_query_results = make([dynamic]Gpu_Rig_Query_Result, 0, 16)
}

@(private)
rig_test_scene_destroy :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	for _, state in gpu.rig_entity_states {
		if state.physics_bodies != nil do delete(state.physics_bodies)
		if state.queries != nil do delete(state.queries)
	}
	delete(gpu.rig_entity_states)
	delete(gpu.rig_graphs)
	delete(gpu.rig_chain_bones)
	delete(gpu.rig_instances)
	delete(gpu.rig_bone_poses)
	delete(gpu.rig_cpu_poses)
	delete(gpu.rig_physics_bodies)
	delete(gpu.rig_query_results)
	if len(gpu.skin_sources) > 0 do rig_test_skeleton_destroy(&gpu.skin_sources[0])
	delete(gpu.skin_sources)
	test_skin_scene_destroy(gpu, scene)
}

@(test)
rig_cpu_two_bone_ik_reaches_target :: proc(t: ^testing.T) {
	graph := Gpu_Rig_Graph{command_count = 1}
	graph.commands[0] = Gpu_Rig_Command {
		kind   = RIG_CMD_TWO_BONE_IK,
		bone_a = 1,
		bone_b = 2,
		bone_c = 3,
		weight = 1,
	}
	inst := Gpu_Rig_Instance {
		target_weight = 1,
		target_position = {1, 1, 0, 0},
		pole = {0, 0, 1, 0},
	}
	parents := [?]u32{0xFFFFFFFF, 0, 1, 2}
	world_pos: [4]mth.Vec3
	world_rot: [4]quaternion128
	rig_test_base_pose(4, world_pos[:], world_rot[:])

	gpu_rig_cpu_eval(&graph, inst, nil, parents[:], world_pos[:], world_rot[:])

	end := world_pos[3]
	testing.expectf(t, math.abs(end.x - 1) < 1e-3 && math.abs(end.y - 1) < 1e-3,
		"two-bone IK tip reaches target, got %v", end)
	// Segment lengths stay rigid.
	upper := mth.vec3_len(mth.vec3_sub(world_pos[2], world_pos[1]))
	lower := mth.vec3_len(mth.vec3_sub(world_pos[3], world_pos[2]))
	testing.expect(t, math.abs(upper - 1) < 1e-3 && math.abs(lower - 1) < 1e-3)
}

@(test)
rig_cpu_two_bone_ik_uses_query_result :: proc(t: ^testing.T) {
	graph := Gpu_Rig_Graph{command_count = 1}
	graph.commands[0] = Gpu_Rig_Command {
		kind   = RIG_CMD_TWO_BONE_IK,
		bone_a = 1,
		bone_b = 2,
		bone_c = 3,
		weight = 1,
		flags  = RIG_CMD_FLAG_USE_QUERY,
	}
	queries := [?]Gpu_Rig_Query_Result{
		{position = {1, 1, 0, 0}, hit = 1},
	}
	inst := Gpu_Rig_Instance {
		target_weight     = 1,
		target_position   = {-1, 1, 0, 0},
		query_result_index = 0,
	}
	parents := [?]u32{0xFFFFFFFF, 0, 1, 2}
	world_pos: [4]mth.Vec3
	world_rot: [4]quaternion128
	rig_test_base_pose(4, world_pos[:], world_rot[:])

	gpu_rig_cpu_eval(&graph, inst, nil, parents[:], world_pos[:], world_rot[:], nil, queries[:])

	end := world_pos[3]
	testing.expectf(t, math.abs(end.x - 1) < 1e-3 && math.abs(end.y - 1) < 1e-3,
		"foot placement uses uploaded query result, got %v", end)
}

@(test)
rig_cpu_look_at_aims_bone_and_children :: proc(t: ^testing.T) {
	graph := Gpu_Rig_Graph{command_count = 1}
	graph.commands[0] = Gpu_Rig_Command {
		kind      = RIG_CMD_LOOK_AT,
		bone_a    = 2,
		max_angle = 180,
		weight    = 1,
	}
	inst := Gpu_Rig_Instance {
		target_weight = 1,
		target_position = {1, 2, 0, 0},
	}
	parents := [?]u32{0xFFFFFFFF, 0, 1, 2}
	world_pos: [4]mth.Vec3
	world_rot: [4]quaternion128
	rig_test_base_pose(4, world_pos[:], world_rot[:])

	gpu_rig_cpu_eval(&graph, inst, nil, parents[:], world_pos[:], world_rot[:])

	forward := rig_quat_rotate_vec(world_rot[2], mth.Vec3{0, 1, 0})
	testing.expectf(t, forward.x > 0.999, "look-at aligns +Y with target, got %v", forward)
	tip := world_pos[3]
	testing.expectf(t, math.abs(tip.x - 1) < 1e-3 && math.abs(tip.y - 2) < 1e-3,
		"look-at rotates descendants around the bone, got %v", tip)
}

@(test)
rig_cpu_fabrik_chain_reaches_tip :: proc(t: ^testing.T) {
	graph := Gpu_Rig_Graph{command_count = 1}
	graph.commands[0] = Gpu_Rig_Command {
		kind         = RIG_CMD_FABRIK,
		chain_offset = 0,
		chain_count  = 3,
		iterations   = 12,
		weight       = 1,
	}
	chains := [?]u32{1, 2, 3}
	inst := Gpu_Rig_Instance {
		target_weight = 1,
		target_position = {0.5, 2.5, 0, 0},
	}
	parents := [?]u32{0xFFFFFFFF, 0, 1, 2}
	world_pos: [4]mth.Vec3
	world_rot: [4]quaternion128
	rig_test_base_pose(4, world_pos[:], world_rot[:])

	gpu_rig_cpu_eval(&graph, inst, chains[:], parents[:], world_pos[:], world_rot[:])

	tip := world_pos[3]
	testing.expectf(t, math.abs(tip.x - 0.5) < 2e-2 && math.abs(tip.y - 2.5) < 2e-2,
		"FABRIK tip reaches target, got %v", tip)
	testing.expectf(t, math.abs(world_pos[1].x) < 1e-4 && math.abs(world_pos[1].y - 1) < 1e-4,
		"FABRIK root stays pinned, got %v", world_pos[1])
}

@(test)
rig_cpu_physics_pose_blends_weight :: proc(t: ^testing.T) {
	graph := Gpu_Rig_Graph{command_count = 1}
	graph.commands[0] = Gpu_Rig_Command {
		kind   = RIG_CMD_PHYSICS_POSE,
		weight = 1,
	}
	bodies := [?]Gpu_Rig_Physics_Body{
		{
			position   = {2, 2, 0, 0},
			rotation   = {0, 0, 0, 1},
			bone_index = 2,
		},
	}
	parents := [?]u32{0xFFFFFFFF, 0, 1, 2}

	// Weight 1 snaps the bone and its subtree to the body transform.
	world_pos: [4]mth.Vec3
	world_rot: [4]quaternion128
	rig_test_base_pose(4, world_pos[:], world_rot[:])
	full := Gpu_Rig_Instance {
		physics_body_base  = 0,
		physics_body_count = 1,
		physics_weight     = 1,
	}
	gpu_rig_cpu_eval(&graph, full, nil, parents[:], world_pos[:], world_rot[:], bodies[:])
	testing.expectf(t, math.abs(world_pos[2].x - 2) < 1e-3 && math.abs(world_pos[2].y - 2) < 1e-3,
		"physics pose moves bone to body position, got %v", world_pos[2])
	testing.expectf(t, math.abs(world_pos[3].x - 2) < 1e-3 && math.abs(world_pos[3].y - 3) < 1e-3,
		"physics pose carries descendants, got %v", world_pos[3])

	// Weight 0.5 blends halfway.
	rig_test_base_pose(4, world_pos[:], world_rot[:])
	half := full
	half.physics_weight = 0.5
	gpu_rig_cpu_eval(&graph, half, nil, parents[:], world_pos[:], world_rot[:], bodies[:])
	testing.expectf(t, math.abs(world_pos[2].x - 1) < 1e-3 && math.abs(world_pos[2].y - 2) < 1e-3,
		"physics pose weight blends pose, got %v", world_pos[2])
}

@(test)
gpu_rig_load_graph_lowers_rig_nodes :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	src := rig_test_skeleton()
	defer rig_test_skeleton_destroy(&src)
	resolver := rig_resolver_from_source(&src)

	look_graph := rig_test_look_at_graph()
	defer BG.Graph_Free(&look_graph)
	look_index, look_ok := gpu_rig_load_graph(&gpu, &look_graph, resolver)
	defer delete(gpu.rig_graphs)
	defer delete(gpu.rig_chain_bones)
	testing.expect(t, look_ok, "Look At rig graph loads")
	testing.expect_value(t, look_index, u32(0))
	testing.expect_value(t, gpu.rig_graphs[0].command_count, u32(1))
	cmd := gpu.rig_graphs[0].commands[0]
	testing.expect_value(t, cmd.kind, RIG_CMD_LOOK_AT)
	testing.expect_value(t, cmd.bone_a, u32(2))
	testing.expect_value(t, gpu.rig_graphs[0].cpu_required, u32(0))

	two_bone_graph := rig_test_two_bone_graph()
	defer BG.Graph_Free(&two_bone_graph)
	two_index, two_ok := gpu_rig_load_graph(&gpu, &two_bone_graph, resolver)
	testing.expect(t, two_ok, "Two Bone IK rig graph loads")
	testing.expect_value(t, two_index, u32(1))
	if two_ok {
		cmd = gpu.rig_graphs[1].commands[0]
		testing.expect_value(t, cmd.kind, RIG_CMD_TWO_BONE_IK)
		testing.expect_value(t, cmd.bone_a, u32(1))
		testing.expect_value(t, cmd.bone_b, u32(2))
		testing.expect_value(t, cmd.bone_c, u32(3))
	}

	collision_graph := rig_test_collision_fbik_graph()
	defer BG.Graph_Free(&collision_graph)
	collision_index, collision_ok := gpu_rig_load_graph(&gpu, &collision_graph, resolver)
	testing.expect(t, collision_ok, "collision-aware FBIK compiles")
	if collision_ok {
		testing.expect_value(t, collision_index, u32(2))
		testing.expect_value(t, gpu.rig_graphs[2].cpu_required, u32(1))
		testing.expect_value(t, gpu.rig_graphs[2].commands[0].kind, RIG_CMD_FULL_BODY_IK)
	}

	// Wrong graph kind is rejected.
	anim_graph := BG.Graph{}
	anim_graph.kind_name = strings.clone(BG.ANIM_KIND_ANIMATION)
	defer BG.Graph_Free(&anim_graph)
	_, wrong_ok := gpu_rig_load_graph(&gpu, &anim_graph, resolver)
	testing.expect(t, !wrong_ok, "non-Rig graphs are rejected")
}

@(test)
gpu_rig_update_selects_gpu_and_cpu_paths :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	rig_test_scene(&gpu, &scene)
	defer rig_test_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	// Graph 0 is GPU path look-at; graph 1 is cpu_required collision FBIK.
	// Build graph 1 as a two-bone IK so the CPU pose VM produces a measurable
	// reach.
	gpu_look := Gpu_Rig_Graph{command_count = 1}
	gpu_look.commands[0] = Gpu_Rig_Command {
		kind = RIG_CMD_LOOK_AT, bone_a = 2, max_angle = 180, weight = 1,
	}
	append(&gpu.rig_graphs, gpu_look)
	cpu_ik := Gpu_Rig_Graph{command_count = 1, cpu_required = 1}
	cpu_ik.commands[0] = Gpu_Rig_Command {
		kind = RIG_CMD_TWO_BONE_IK, bone_a = 1, bone_b = 2, bone_c = 3, weight = 1,
	}
	append(&gpu.rig_graphs, cpu_ik)

	testing.expect(t, gpu_entity_set_rig_graph(&gpu, entity, 0))
	testing.expect(t, gpu_entity_set_rig_target(&gpu, entity, {1, 2, 0}))
	gpu_skin_update(&gpu, &scene)
	gpu_rig_update(&gpu, &scene)
	testing.expect_value(t, gpu.rig_instance_count, u32(1))
	testing.expect_value(t, gpu.rig_instances[0].flags, RIG_INSTANCE_ENABLED)
	testing.expect_value(t, gpu.rig_bone_pose_joints, u32(4))
	testing.expect_value(t, gpu.rig_cpu_pose_joints, u32(0))
	testing.expect_value(t, gpu.rig_max_commands, u32(1))

	// Switch to the CPU-required graph: its pose is evaluated into CPU poses.
	testing.expect(t, gpu_entity_set_rig_graph(&gpu, entity, 1))
	testing.expect(t, gpu_entity_set_rig_target(&gpu, entity, {1, 1, 0}))
	gpu_skin_update(&gpu, &scene)
	gpu_rig_update(&gpu, &scene)
	testing.expect_value(t, gpu.rig_instances[0].flags, RIG_INSTANCE_ENABLED | RIG_INSTANCE_CPU_PATH)
	testing.expect_value(t, gpu.rig_bone_pose_joints, u32(0))
	testing.expect_value(t, gpu.rig_cpu_pose_joints, u32(4))
	testing.expect_value(t, len(gpu.rig_cpu_poses), 4)
	m := gpu.rig_cpu_poses[3].m
	testing.expectf(t, math.abs(m[12] - 1) < 1e-3 && math.abs(m[13] - 1) < 1e-3,
		"CPU VM pose reaches target for cpu_required graph, got (%f, %f)", m[12], m[13])

	// Physics bodies and queries flow into the compact runtime buffers.
	body := Gpu_Rig_Physics_Body{position = {2, 2, 0, 0}, rotation = {0, 0, 0, 1}, bone_index = 2}
	testing.expect(t, gpu_entity_set_rig_physics(&gpu, entity, []Gpu_Rig_Physics_Body{body}, 0.5))
	testing.expect(t, gpu_entity_set_rig_queries(&gpu, entity, []Gpu_Rig_Query_Result{
		{position = {1, 1, 0, 0}, hit = 1},
	}))
	gpu_skin_update(&gpu, &scene)
	gpu_rig_update(&gpu, &scene)
	testing.expect_value(t, gpu.rig_instances[0].physics_body_count, u32(1))
	testing.expect_value(t, gpu.rig_instances[0].physics_weight, f32(0.5))
	testing.expect_value(t, gpu.rig_instances[0].query_result_index, u32(0))
	testing.expect_value(t, len(gpu.rig_physics_bodies), 1)
	testing.expect_value(t, len(gpu.rig_query_results), 1)
}
