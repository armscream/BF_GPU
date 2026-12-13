// CPU-only tests for the GPU animation blend program. The blend pass itself is
// covered by the shader stride assert and capture runs; these tests cover the
// host authoring API and the per-slot lowering.

package BF_GPU

import "core:testing"

@(test)
gpu_anim_blend_1d_sorts_samples :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	// Unsorted input: the API must pair clips with sorted thresholds.
	testing.expect(t, gpu_entity_set_blend_1d(&gpu, entity, []u32{1, 0}, []f32{0.75, 0.25}, 0.4))

	pb := gpu.skin_playbacks[u32(entity.ix)]
	testing.expect_value(t, pb.mode, ANIM_MODE_BLEND_1D)
	testing.expect_value(t, pb.sample_count, u32(2))
	testing.expect_value(t, pb.blend_x, f32(0.4))
	testing.expect_value(t, pb.thresholds[0], f32(0.25))
	testing.expect_value(t, pb.samples[0], u32(0))
	testing.expect_value(t, pb.thresholds[1], f32(0.75))
	testing.expect_value(t, pb.samples[1], u32(1))
}

@(test)
gpu_skin_update_lowers_blend_program :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	testing.expect(t, gpu_entity_set_blend_1d(&gpu, entity, []u32{0, 1}, []f32{0.0, 1.0}, 0.25))
	gpu_skin_update(&gpu, &scene)

	params := gpu.anim_params[0]
	testing.expect_value(t, params.mode, ANIM_MODE_BLEND_1D)
	testing.expect_value(t, params.sample_count, u32(2))
	testing.expect_value(t, params.blend_x, f32(0.25))
	testing.expect_value(t, params.samples[0], u32(0))
	testing.expect_value(t, params.samples[1], u32(1))
	testing.expect_value(t, params.thresholds[1], f32(1.0))
}

@(test)
gpu_anim_rejects_bad_blend_input :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	// Clip 2 is out of range for a two-clip model.
	testing.expect(t, !gpu_entity_set_blend_1d(&gpu, entity, []u32{0, 2}, []f32{0.0, 1.0}, 0.5))
	// Mismatched array lengths.
	testing.expect(t, !gpu_entity_set_blend_1d(&gpu, entity, []u32{0, 1}, []f32{0.0}, 0.5))
	// 2D blends cap at the four palette slots.
	testing.expect(t, !gpu_entity_set_blend_2d(
		&gpu, entity,
		[]u32{0, 1, 0, 1, 0},
		[]f32{0, 1, 0, 1, 0},
		[]f32{0, 0, 1, 1, 0},
		0.5, 0.5,
	))
}

@(test)
gpu_entity_clear_blend_restores_direct :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	testing.expect(t, gpu_entity_set_blend_2d(
		&gpu, entity,
		[]u32{0, 1},
		[]f32{0, 1},
		[]f32{0, 0},
		0.5, 0.0,
	))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].mode, ANIM_MODE_BLEND_2D)

	testing.expect(t, gpu_entity_clear_blend(&gpu, entity))
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].mode, ANIM_MODE_DIRECT)
	testing.expect_value(t, gpu.skin_playbacks[u32(entity.ix)].sample_count, u32(0))
}

@(private)
test_anim_state_graph :: proc() -> Gpu_Anim_Graph {
	graph := Gpu_Anim_Graph {
		state_count      = 2,
		transition_count = 1,
		default_state    = 0,
		node_count       = 3,
	}
	graph.nodes[0] = Gpu_Anim_Node {
		kind = ANIM_NODE_CLIP,
		clip = 0,
	}
	graph.nodes[1] = Gpu_Anim_Node {
		kind = ANIM_NODE_CLIP,
		clip = 1,
	}
	// State 0 drives a 1D blend of both clips; state 1 is a single clip.
	graph.nodes[2] = Gpu_Anim_Node {
		kind        = ANIM_NODE_BLEND_1D,
		param       = 0,
		child_count = 2,
		children    = [ANIM_MAX_NODE_CHILDREN]u32{0, 1, 0, 0},
		x           = [ANIM_MAX_NODE_CHILDREN]f32{0, 1, 0, 0},
	}
	graph.states[0] = Gpu_Anim_State_Def {
		root_node = 2,
		speed     = 1,
	}
	graph.states[1] = Gpu_Anim_State_Def {
		root_node = 1,
		speed     = 1,
	}
	graph.transitions[0] = Gpu_Anim_Transition {
		from      = 0,
		to        = 1,
		param     = 0,
		op        = ANIM_TRANSITION_GREATER,
		threshold = 0.5,
		duration  = 0.2,
	}
	return graph
}

@(test)
gpu_entity_state_machine_authors_and_lowers :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	testing.expect(t, gpu_entity_set_state_machine(&gpu, entity, test_anim_state_graph()))
	pb := gpu.skin_playbacks[u32(entity.ix)]
	testing.expect_value(t, pb.mode, ANIM_MODE_STATE)
	testing.expect_value(t, pb.state_graph, u32(0))
	testing.expect_value(t, len(gpu.anim_graphs), 1)

	gpu_skin_update(&gpu, &scene)
	// A state slot keeps a direct fallback in the blend program so a missing
	// state pass still draws, while the state input marks it for the pass.
	testing.expect_value(t, gpu.anim_params[0].mode, ANIM_MODE_DIRECT)
	testing.expect_value(t, gpu.anim_state_inputs[0].enabled, u32(1))
	testing.expect_value(t, gpu.anim_state_inputs[0].graph_index, u32(0))
	// Every clip a state can sample stays resident.
	testing.expect(t, gpu.skin_model_clips[0].clips[0].needed)
	testing.expect(t, gpu.skin_model_clips[0].clips[1].needed)

	testing.expect(t, gpu_entity_set_state_input(&gpu, entity, 0.75, 0.25))
	gpu_skin_update(&gpu, &scene)
	testing.expect_value(t, gpu.anim_state_inputs[0].input0, f32(0.75))
	testing.expect_value(t, gpu.anim_state_inputs[0].input1, f32(0.25))
}

@(test)
gpu_state_machine_cpu_mirror_tracks_transitions :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)
	// Instant transition so the mirror resolves the new state in one frame.
	graph := test_anim_state_graph()
	graph.transitions[0].duration = 0
	testing.expect(t, gpu_entity_set_state_machine(&gpu, entity, graph))
	gpu_skin_update(&gpu, &scene)

	cached, ok := gpu.anim_state_cpu[u32(entity.ix)]
	testing.expect(t, ok, "CPU mirror is populated")
	testing.expect_value(t, cached.runtime.current, u32(0))
	testing.expect_value(t, cached.slots[0].clip, u32(0))
	testing.expect_value(t, cached.slots[0].weight, f32(1))

	testing.expect(t, gpu_entity_set_state_input(&gpu, entity, 1.0, 0.0))
	gpu_skin_update(&gpu, &scene)
	cached = gpu.anim_state_cpu[u32(entity.ix)]
	testing.expect_value(t, cached.runtime.current, u32(1))
	testing.expect_value(t, cached.slots[0].clip, u32(1))
	testing.expect_value(t, cached.slots[0].weight, f32(1))
}

@(test)
gpu_state_machine_accepts_layer_node :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)

	build :: proc() -> Gpu_Anim_Graph {
		g := Gpu_Anim_Graph {
			state_count      = 1,
			transition_count = 0,
			default_state    = 0,
			node_count       = 4,
		}
		g.nodes[0] = Gpu_Anim_Node{kind = ANIM_NODE_CLIP, clip = 0}
		g.nodes[1] = Gpu_Anim_Node{kind = ANIM_NODE_CLIP, clip = 1}
		g.nodes[2] = Gpu_Anim_Node{
			kind        = ANIM_NODE_BLEND_1D,
			child_count = 2,
			children    = [ANIM_MAX_NODE_CHILDREN]u32{0, 1, 0, 0},
			x           = [ANIM_MAX_NODE_CHILDREN]f32{0, 1, 0, 0},
		}
		g.nodes[3] = Gpu_Anim_Node{
			kind        = ANIM_NODE_LAYER,
			param       = 0,
			weight      = 0.75,
			child_count = 2,
			children    = [ANIM_MAX_NODE_CHILDREN]u32{2, 1, 0, 0},
		}
		g.states[0] = Gpu_Anim_State_Def{root_node = 3, speed = 1}
		return g
	}

	testing.expect(t, gpu_entity_set_state_machine(&gpu, entity, build()))

	// A layer needs a base and an override child.
	bad := build()
	bad.nodes[3].child_count = 1
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, bad))
}

@(test)
gpu_entity_state_machine_rejects_bad_graph :: proc(t: ^testing.T) {
	gpu := GPU_Scene{}
	scene := Render_Scene{}
	test_skin_scene(&gpu, &scene, 2)
	defer test_skin_scene_destroy(&gpu, &scene)
	entity := Entity{ix = 5, gen = 1}

	gpu_skin_update(&gpu, &scene)

	empty := Gpu_Anim_Graph{}
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, empty))

	bad_default := test_anim_state_graph()
	bad_default.default_state = 5
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, bad_default))

	bad_transition := test_anim_state_graph()
	bad_transition.transitions[0].to = 7
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, bad_transition))

	bad_clip := test_anim_state_graph()
	bad_clip.nodes[0].clip = 9
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, bad_clip))

	bad_child := test_anim_state_graph()
	bad_child.nodes[2].children[0] = 2 // not below the parent index
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, bad_child))

	bad_kind := test_anim_state_graph()
	bad_kind.nodes[0].kind = 99
	testing.expect(t, !gpu_entity_set_state_machine(&gpu, entity, bad_kind))

	// set_state_input is a no-op until a state machine is authored.
	testing.expect(t, !gpu_entity_set_state_input(&gpu, entity, 1, 0))
}
