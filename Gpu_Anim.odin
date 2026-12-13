// Engine/src/Modules/BF_GPU/Gpu_Anim.odin
//
// GPU animation graph evaluation contract shared with
// Shaders/Passes/Animation/AnimBlend.comp.
//
// The graph runtime authors one Gpu_Anim_Params entry per render slot each
// frame. The blend pass resolves that program into the packed clip slots the
// palette pass consumes (clip index, weight, start time, play rate), so clip
// selection and blend weighting happen on the GPU instead of the host. Direct
// playback is mode 0; a state machine will later write the same struct from a
// GPU pass, which is why the per-slot table lives on the GPU.

package BF_GPU

// ANIM_MAX_SAMPLES bounds a blend node's sample table (the 2D path caps at the
// palette's four slots).
ANIM_MAX_SAMPLES :: 8

// Blend program modes. DIRECT copies the authored clip slots through unchanged;
// BLEND_1D interpolates the two samples bracketing blend_x; BLEND_2D weights up
// to four samples by inverse distance from (blend_x, blend_y). OFF clears the
// slot so the mesh renders in its rest pose.
ANIM_MODE_DIRECT :: u32(0)
ANIM_MODE_BLEND_1D :: u32(1)
ANIM_MODE_BLEND_2D :: u32(2)
ANIM_MODE_OFF :: u32(0xFFFFFFFF)

// Gpu_Anim_Params mirrors AnimBlend.comp::GpuAnimParams. Scalar arrays keep the
// std430 stride at 208 bytes; 16-byte-aligned vector forms would pad it.
Gpu_Anim_Params :: struct {
	mode:          u32,
	sample_count:  u32,
	direct_count:  u32,
	_pad0:         u32,
	blend_x:       f32,
	blend_y:       f32,
	speed:         f32,
	_pad1:         f32,
	direct_clip:   [SKIN_MAX_BLEND_CLIPS]u32,
	direct_weight: [SKIN_MAX_BLEND_CLIPS]f32,
	direct_start:  [SKIN_MAX_BLEND_CLIPS]f32,
	samples:       [ANIM_MAX_SAMPLES]u32,
	thresholds:    [ANIM_MAX_SAMPLES]f32,
	positions:     [ANIM_MAX_SAMPLES * 2]f32,
}

#assert(size_of(Gpu_Anim_Params) == 208)

// gpu_anim_clear_program resets a playback's authored blend program back to
// direct playback so a previously blended entity does not keep stale samples.
@(private)
gpu_anim_clear_program :: proc(pb: ^Skin_Playback) {
	pb.mode = ANIM_MODE_DIRECT
	pb.sample_count = 0
	pb.blend_x = 0
	pb.blend_y = 0
	for i in 0 ..< ANIM_MAX_SAMPLES {
		pb.samples[i] = 0
		pb.thresholds[i] = 0
		pb.positions[i * 2] = 0
		pb.positions[i * 2 + 1] = 0
	}
}

// gpu_entity_set_blend_1d starts a float-driven one-dimensional blend. `clips`
// pairs with `thresholds`; the pairs are sorted by threshold here so the GPU
// pass can rely on ascending order. Returns false on a bad clip or mismatched
// array lengths.
gpu_entity_set_blend_1d :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	clips: []u32,
	thresholds: []f32,
	param: f32,
) -> bool {
	if gpu == nil do return false
	count := len(clips)
	if count == 0 || count > ANIM_MAX_SAMPLES || len(thresholds) != count do return false

	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false
	clip_limit := gpu.skin_models[skin_index].clip_count
	for clip in clips {
		if clip >= clip_limit do return false
	}

	local_clips: [ANIM_MAX_SAMPLES]u32
	local_thresholds: [ANIM_MAX_SAMPLES]f32
	for i in 0 ..< count {
		local_clips[i] = clips[i]
		local_thresholds[i] = thresholds[i]
	}
	// Insertion sort: blend spaces author thresholds in any order.
	for i in 1 ..< count {
		key_clip := local_clips[i]
		key_threshold := local_thresholds[i]
		j := i
		for j > 0 && local_thresholds[j - 1] > key_threshold {
			local_clips[j] = local_clips[j - 1]
			local_thresholds[j] = local_thresholds[j - 1]
			j -= 1
		}
		local_clips[j] = key_clip
		local_thresholds[j] = key_threshold
	}

	pb := gpu_skin_playback_get(gpu, entity)
	gpu_anim_clear_program(&pb)
	pb.mode = ANIM_MODE_BLEND_1D
	pb.sample_count = u32(count)
	pb.blend_x = param
	for i in 0 ..< count {
		pb.samples[i] = local_clips[i]
		pb.thresholds[i] = local_thresholds[i]
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_entity_set_blend_2d starts an inverse-distance two-dimensional blend. The
// sample count is capped at the four palette slots. Returns false on a bad clip
// or mismatched array lengths.
gpu_entity_set_blend_2d :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	clips: []u32,
	xs: []f32,
	ys: []f32,
	x: f32,
	y: f32,
) -> bool {
	if gpu == nil do return false
	count := len(clips)
	if count == 0 || count > SKIN_MAX_BLEND_CLIPS do return false
	if len(xs) != count || len(ys) != count do return false

	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false
	clip_limit := gpu.skin_models[skin_index].clip_count
	for clip in clips {
		if clip >= clip_limit do return false
	}

	pb := gpu_skin_playback_get(gpu, entity)
	gpu_anim_clear_program(&pb)
	pb.mode = ANIM_MODE_BLEND_2D
	pb.sample_count = u32(count)
	pb.blend_x = x
	pb.blend_y = y
	for i in 0 ..< count {
		pb.samples[i] = clips[i]
		pb.positions[i * 2] = xs[i]
		pb.positions[i * 2 + 1] = ys[i]
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_entity_clear_blend returns an entity to direct playback of its current
// clips (the most recent play/blend call keeps its slots).
gpu_entity_clear_blend :: proc(gpu: ^GPU_Scene, entity: Entity) -> bool {
	if gpu == nil do return false
	pb := gpu_skin_playback_get(gpu, entity)
	gpu_anim_clear_program(&pb)
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_anim_param_from_playback lowers the authored playback into the per-slot
// GPU program. Direct playback copies the clip slots; blend modes carry the
// sample table, and the pass computes the resolved slots.
@(private)
gpu_anim_param_from_playback :: proc(pb: Skin_Playback) -> Gpu_Anim_Params {
	params := Gpu_Anim_Params {
		mode         = pb.mode,
		sample_count = pb.sample_count,
		blend_x      = pb.blend_x,
		blend_y      = pb.blend_y,
		speed        = pb.play_rate,
	}
	count := 0
	for i in 0 ..< SKIN_MAX_BLEND_CLIPS {
		params.direct_clip[i] = pb.clip_index[i]
		params.direct_weight[i] = pb.weight[i]
		params.direct_start[i] = pb.start[i]
		if pb.weight[i] > 0 do count += 1
	}
	params.direct_count = u32(count)
	for i in 0 ..< ANIM_MAX_SAMPLES {
		params.samples[i] = pb.samples[i]
		params.thresholds[i] = pb.thresholds[i]
		params.positions[i * 2] = pb.positions[i * 2]
		params.positions[i * 2 + 1] = pb.positions[i * 2 + 1]
	}
	return params
}

//* GPU state machine and pose nodes.
//
// A state machine is one Gpu_Anim_Graph per entity: up to four states, up to
// eight parameter-driven transitions with a crossfade duration, and a flat
// node table. Each state references a root pose node. Nodes are evaluated
// bottom-up (children must have lower indices) and may be a clip player, a 1D
// blend or a 2D blend, so a state can drive a nested blend tree. Every node's
// pose is collapsed to the palette's four clip slots.

ANIM_MAX_STATES :: 4
ANIM_MAX_TRANSITIONS :: 8
ANIM_MAX_NODES :: 16
ANIM_MAX_NODE_CHILDREN :: 4

ANIM_MODE_STATE :: u32(3)

// ANIM_STATE_MAGIC mirrors AnimState.comp's runtime-init marker.
ANIM_STATE_MAGIC :: u32(0x414E534D) // "ANSM"

ANIM_TRANSITION_GREATER :: u32(0)
ANIM_TRANSITION_LESS :: u32(1)

ANIM_NODE_CLIP :: u32(0)
ANIM_NODE_BLEND_1D :: u32(1)
ANIM_NODE_BLEND_2D :: u32(2)
// ANIM_NODE_LAYER blends two poses (child 0 = base, child 1 = override) by
// `weight * input`. This is the layered/additive pose node: a procedural layer
// can override a locomotion base without disturbing the clip-space weights of
// the base tree.
ANIM_NODE_LAYER :: u32(3)

// Gpu_Anim_State_Def names the pose node a state evaluates.
Gpu_Anim_State_Def :: struct {
	root_node: u32,
	speed:     f32,
	_pad0:     u32,
	_pad1:     u32,
}

// Gpu_Anim_Node is one pose node. A CLIP outputs `clip`; 1D/2D blends combine
// their `children` using `x`/`y` (thresholds for 1D, positions for 2D). A 1D
// blend reads the input channel named by `param`; a 2D blend reads input0 as x
// and input1 as y. Children must have a lower index than their parent.
Gpu_Anim_Node :: struct {
	kind:        u32,
	param:       u32,
	child_count: u32,
	weight:      f32,
	clip:        u32,
	speed:       f32,
	children:    [ANIM_MAX_NODE_CHILDREN]u32,
	x:           [ANIM_MAX_NODE_CHILDREN]f32,
	y:           [ANIM_MAX_NODE_CHILDREN]f32,
}

// Gpu_Anim_Transition fires when `param` compares against `threshold` in the
// `op` direction, crossfading from `from` to `to` over `duration` seconds.
Gpu_Anim_Transition :: struct {
	from:      u32,
	to:        u32,
	param:     u32, // 0 = input0, 1 = input1
	op:        u32, // ANIM_TRANSITION_*
	threshold: f32,
	duration:  f32,
	_pad0:     u32,
	_pad1:     u32,
}

// Gpu_Anim_Graph mirrors AnimState.comp::GpuAnimGraph.
Gpu_Anim_Graph :: struct {
	state_count:      u32,
	transition_count: u32,
	default_state:    u32,
	node_count:       u32,
	states:           [ANIM_MAX_STATES]Gpu_Anim_State_Def,
	transitions:      [ANIM_MAX_TRANSITIONS]Gpu_Anim_Transition,
	nodes:            [ANIM_MAX_NODES]Gpu_Anim_Node,
}

// Gpu_Anim_Runtime_State is the GPU-persisted per-slot state machine cursor.
// `magic` marks an initialised entry so a slot that becomes active after the
// buffer was created (uninitialised memory) reinitialises instead of trusting
// the garbage.
Gpu_Anim_Runtime_State :: struct {
	current:          u32,
	previous:         u32,
	magic:            u32,
	_pad0:            u32,
	transition_start: f32, // absolute seconds
	duration:         f32,
	_pad1:            u32,
	_pad2:            u32,
}

// Gpu_Anim_State_Input is the per-frame per-slot state machine selection.
Gpu_Anim_State_Input :: struct {
	graph_index: u32,
	enabled:     u32,
	input0:      f32,
	input1:      f32,
}

#assert(size_of(Gpu_Anim_State_Def) == 16)
#assert(size_of(Gpu_Anim_Node) == 72)
#assert(size_of(Gpu_Anim_Transition) == 32)
#assert(size_of(Gpu_Anim_Graph) == 1488)
#assert(size_of(Gpu_Anim_Runtime_State) == 32)
#assert(size_of(Gpu_Anim_State_Input) == 16)

// gpu_entity_set_state_machine authors a state machine on an entity. Returns
// false when the graph is malformed or references a clip the model lacks.
gpu_entity_set_state_machine :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	graph: Gpu_Anim_Graph,
) -> bool {
	if gpu == nil do return false
	if graph.state_count == 0 || graph.state_count > ANIM_MAX_STATES do return false
	if graph.transition_count > ANIM_MAX_TRANSITIONS do return false
	if graph.default_state >= graph.state_count do return false

	for i in 0 ..< int(graph.transition_count) {
		tr := graph.transitions[i]
		if tr.from >= graph.state_count || tr.to >= graph.state_count do return false
		if tr.param > 1 do return false
		if tr.op != ANIM_TRANSITION_GREATER && tr.op != ANIM_TRANSITION_LESS do return false
	}

	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false

	// Pose node table: valid kinds, bounded children, topological order.
	if graph.node_count == 0 || graph.node_count > ANIM_MAX_NODES do return false
	for i in 0 ..< int(graph.node_count) {
		node := graph.nodes[i]
		switch node.kind {
		case ANIM_NODE_CLIP:
		case ANIM_NODE_BLEND_1D, ANIM_NODE_BLEND_2D:
			if node.child_count == 0 do return false
		case ANIM_NODE_LAYER:
			if node.child_count < 2 do return false
		case:
			return false
		}
		if node.child_count > ANIM_MAX_NODE_CHILDREN do return false
		for j in 0 ..< int(node.child_count) {
			if node.children[j] >= u32(i) do return false
		}
	}
	for i in 0 ..< int(graph.state_count) {
		if graph.states[i].root_node >= graph.node_count do return false
	}

	clip_limit := gpu.skin_models[skin_index].clip_count
	for i in 0 ..< int(graph.node_count) {
		node := graph.nodes[i]
		if node.kind == ANIM_NODE_CLIP && node.clip >= clip_limit do return false
	}

	index := u32(len(gpu.anim_graphs))
	append(&gpu.anim_graphs, graph)

	pb := gpu_skin_playback_get(gpu, entity)
	now := gpu_skin_now(gpu)
	// Deterministic direct fallback (clip 0) if the state pass is unavailable.
	pb.clip_index = {0, 0, 0, 0}
	pb.weight = {1, 0, 0, 0}
	pb.start = {now, now, now, now}
	pb.play_rate = 1
	pb.mode = ANIM_MODE_STATE
	pb.state_graph = index
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_entity_set_state_input updates the parameters a state machine's
// transitions and state blends read.
gpu_entity_set_state_input :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	input0, input1: f32,
) -> bool {
	if gpu == nil do return false
	pb, found := gpu.skin_playbacks[u32(entity.ix)]
	if !found || pb.mode != ANIM_MODE_STATE do return false
	pb.state_input0 = input0
	pb.state_input1 = input1
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

