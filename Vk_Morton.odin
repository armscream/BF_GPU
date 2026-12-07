// BF_GPU/Vk_Morton.odin
//
// GPU Morton clustering. The preprocessing chain rebuilds the chunk set from
// transform positions every frame:
//
//   MortonGenerator (compacted dynamic keys + values)
//        -> MortonSortShared (single-workgroup bitonic sort in shared memory)
//        -> ChunkBuilder (one workgroup per CHUNK_SIZE entries)
//        -> GeometryMortonChunkCulling / GeometryMortonModelCulling (Vk_Culling)
//
// The generator compacts dynamic instances into a dense prefix with an atomic
// counter, so the sort covers `next_pow2(dynamic_count)`. Prefixes up to the
// device-sized shared capacity sort in one workgroup with a barrier per
// compare-exchange stage; larger ones use the global-memory network (one
// dispatch per stage).
//
// BF_GPU_MORTON=0 disables it and =1 forces it; empty/auto measures both the
// Morton and direct paths and keeps Morton only when it is measurably faster.
// Static instances stay on the BF_ECS chunk path; the generator clusters only
// the dynamic subset when chunk membership exists and every transform in a
// chunkless scene.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"

// MORTON_MAX_TRANSFORMS is the largest transform set the sort covers.
MORTON_MAX_TRANSFORMS :: 4096

// MORTON_COUNTER_INDEX is the compaction counter slot in the Morton values
// buffer, which holds only this counter (the sorted payload is one packed u64
// per slot in the keys buffer).
MORTON_COUNTER_INDEX :: u32(0)

MORTON_KEYGEN_WORKGROUP      :: u32(32)
MORTON_SORT_WORKGROUP        :: u32(64)
MORTON_CHUNK_SIZE            :: u32(32) // CHUNK_SIZE in StaticChunk.glsl

// MORTON_SORT_CAPACITY_SPEC_ID matches the specialization constant in
// MortonSortShared.comp, which declares the element count as constant_id 0 so
// the host can size the shared arrays to the device.
MORTON_SORT_CAPACITY_SPEC_ID :: u32(0)

// MORTON_SHARED_SORT_FLOOR is the Vulkan-guaranteed 16 KiB shared-memory
// budget expressed in elements (2 words x 4 bytes each).
MORTON_SHARED_SORT_FLOOR :: u32(2048)

// MORTON_KEYGEN_WORKGROUP_SPEC_ID matches `local_size_x_id = 1` in
// MortonGenerator.comp; the host picks the size from the GPU profile.
MORTON_KEYGEN_WORKGROUP_SPEC_ID :: u32(1)

MORTON_KEYGEN_SHADER         :: "Passes/Morton/MortonGenerator.comp"
MORTON_SORT_SHADER           :: "Passes/Morton/MortonSort.comp"
MORTON_SORT_SHARED_SHADER    :: "Passes/Morton/MortonSortShared.comp"
MORTON_SORT_SHARED_WARP_SHADER :: "Passes/Morton/MortonSortSharedWarp.comp"
MORTON_BUILDER_SHADER        :: "Passes/Morton/ChunkBuilder.comp"

// MORTON_SORT_SHARED_WORKGROUP is the fixed local_size_x of the shared sort
// shaders; the warp path requires it to be a whole number of subgroups.
MORTON_SORT_SHARED_WORKGROUP :: u32(256)

Vulkan_Morton_State :: struct {
	initialized: bool,

	// Device-sized sort capacity (elements) and generator workgroup size.
	// Both feed specialization constants at pipeline creation and the
	// matching host-side dispatch arithmetic.
	shared_capacity: u32,
	keygen_workgroup: u32,

	keygen_pipeline:      rawptr,
	keygen_shader:        rawptr,
	sort_pipeline:        rawptr,
	sort_shader:          rawptr,
	sort_shared_pipeline: rawptr,
	sort_shared_shader:   rawptr,
	// Subgroup-shuffle sort variant, built only when the device exposes subgroup
	// shuffle; `warp_enabled` additionally requires BF_GPU_MORTON_WARP=1.
	sort_shared_warp_pipeline: rawptr,
	sort_shared_warp_shader:   rawptr,
	warp_enabled:              bool,
	builder_pipeline:     rawptr,
	builder_shader:       rawptr,

	// Per-frame choice between the Morton and direct model paths. Populated only
	// in auto mode (BF_GPU_MORTON empty/auto); forced on/off ignores it.
	autotune: Morton_Auto_State,
}

@(private)
VULKAN_MORTON_STATE: Vulkan_Morton_State

vulkan_morton_initialized :: proc() -> bool {
	return VULKAN_MORTON_STATE.initialized
}

// vulkan_morton_enabled reports whether the Morton path is configured for this
// device, independent of the transform count; vulkan_morton_active is the
// per-frame decision, sampled after the upload pass.
vulkan_morton_enabled :: proc() -> bool {
	if !VULKAN_MORTON_STATE.initialized do return false
	return MODULE_STATE_VALUE.settings.morton_clustering
}

// vulkan_morton_dynamic_only reports whether static instances are owned by the
// BF_ECS chunk path this frame (i.e. the scene carries chunk membership). A
// chunkless cooked map (or BF_GPU_NO_CHUNKS) has nothing else to render static
// instances, so Morton clusters every transform there.
vulkan_morton_dynamic_only :: proc() -> bool {
	if vulkan_culling_no_chunks() do return false
	return MODULE_STATE_VALUE.gpu.frame_static_chunk_count > 0
}

// vulkan_morton_cluster_count returns the number of transforms the Morton
// generator should cluster: the dynamic set when the BF_ECS chunk path owns
// the static instances, otherwise every live transform.
vulkan_morton_cluster_count :: proc() -> u32 {
	gpu := &MODULE_STATE_VALUE.gpu
	all := u32(gpu.frame_all_transforms)
	if all == 0 do return 0
	if !vulkan_morton_dynamic_only() do return all
	static_count := min(u32(gpu.frame_static_transforms), all)
	return all - static_count
}

// vulkan_morton_sort_count returns the power-of-two element count the sort
// covers; the generator compacts the clustered transforms into a dense prefix.
vulkan_morton_sort_count :: proc() -> u32 {
	count := vulkan_morton_cluster_count()
	if count == 0 do return 0
	return vulkan_morton_next_pow2(count)
}

// vulkan_morton_active reports whether the culling chain should take the
// GPU-built chunk path this frame. Only the clustered set must fit the fixed
// Morton buffers: a chunked scene can own far more static instances than the
// sort covers while clustering a small dynamic subset.
//
// Forced modes (BF_GPU_MORTON=1/0) ignore the measurement. In auto mode the
// answer comes from `autotune.current`, which the per-frame tuner updates from
// measured GPU culling time; it starts direct and only switches once the
// Morton window is measurably cheaper.
vulkan_morton_active :: proc() -> bool {
	if !vulkan_morton_enabled() do return false
	count := vulkan_morton_cluster_count()
	if count == 0 || count > MORTON_MAX_TRANSFORMS do return false
	if !MODULE_STATE_VALUE.settings.morton_auto do return true
	return VULKAN_MORTON_STATE.autotune.current
}

// ---------------------------------------------------------------------------
// Morton auto-selection
// ---------------------------------------------------------------------------
//
// Morton and the direct model walk produce the same visible set, but their GPU
// cost depends on the scene: the sort/chunk-build only pays when the chunk
// rejection removes more model tests than the sort costs. Transform counts do
// not predict occlusion, so instead of guessing the renderer measures both
// paths over short windows and keeps Morton only when it is measurably faster.
//
// The decision is sticky until the scene signature changes (a step change in
// clustered transforms, chunk count or the static/dynamic split). The tuner
// needs GPU culling timestamps; when they are unavailable
// (BF_GPU_GPU_TIMERS=0 or a driver without timestamps) no samples arrive and
// the conservative direct path is kept.

MORTON_AUTOTUNE_WARMUP_FRAMES :: u32(10)
MORTON_AUTOTUNE_SAMPLE_FRAMES :: u32(45)
MORTON_AUTOTUNE_GAIN_PCT      :: f32(5.0)
// Below this many clustered transforms the sort cannot beat a direct walk.
MORTON_AUTOTUNE_MIN_CLUSTERS  :: u32(512)
// A culling pass cheaper than this cannot pay for the extra bookkeeping.
MORTON_AUTOTUNE_MIN_CULL_NS   :: u64(500_000)
MORTON_AUTOTUNE_FRAME_RING    :: u32(32)

// Morton_Env_Mode is the BF_GPU_MORTON interpretation used at startup.
// enabled=false disables the path; auto=true measures both paths and keeps
// Morton only when it wins.
Morton_Env_Mode :: struct {
	enabled: bool,
	auto:    bool,
}

morton_mode_from_env :: proc(env: string) -> Morton_Env_Mode {
	switch env {
	case "0", "off", "false":
		return {enabled = false, auto = false}
	case "1", "on", "true":
		return {enabled = true, auto = false}
	}
	return {enabled = true, auto = true}
}

Morton_Auto_Phase :: enum u8 {
	Direct,
	Morton,
	Settled,
}

Morton_Auto_Frame :: struct {
	valid:      bool,
	phase:      Morton_Auto_Phase,
	generation: u32,
}

// Morton_Scene_Signature is a coarse fingerprint of the culling workload. Only
// changes large enough to invalidate the measured comparison (an order-of-
// magnitude shift in clustered transforms or chunk count) restart tuning;
// model streaming moves `frame_model_count` every frame and must not reset it.
Morton_Scene_Signature :: struct {
	cluster_bucket: u32,
	chunk_bucket:   u32,
	dynamic_only:   bool,
}

MORTON_AUTOTUNE_SIGNATURE_CLUSTER_STEP :: u32(256)
MORTON_AUTOTUNE_SIGNATURE_CHUNK_STEP   :: u32(16)

Morton_Auto_State :: struct {
	phase:            Morton_Auto_Phase,
	frames_in_phase:  u32,
	generation:       u32,
	direct_ns:        [MORTON_AUTOTUNE_SAMPLE_FRAMES]u64,
	direct_count:     u32,
	morton_ns:        [MORTON_AUTOTUNE_SAMPLE_FRAMES]u64,
	morton_count:     u32,
	use_morton:       bool,
	current:          bool,
	signature:        Morton_Scene_Signature,
	signature_valid:  bool,
	reported:         bool,
	frames:           [MORTON_AUTOTUNE_FRAME_RING]Morton_Auto_Frame,
}

vulkan_morton_autotune_active :: proc() -> bool {
	return MODULE_STATE_VALUE.settings.morton_auto && vulkan_morton_enabled()
}

vulkan_morton_autotune_use_morton :: proc() -> bool {
	return VULKAN_MORTON_STATE.autotune.use_morton
}

@(private)
morton_autotune_restart :: proc(st: ^Morton_Auto_State) {
	st.phase = .Direct
	st.frames_in_phase = 0
	st.direct_count = 0
	st.morton_count = 0
	st.use_morton = false
	st.current = false
	st.generation += 1
}

// morton_autotune_choose is the decision rule: Morton must beat the direct
// path by at least MORTON_AUTOTUNE_GAIN_PCT, and the direct pass must be
// expensive enough for either path's culling time to matter.
//
// Package-visible so tests_culling can pin the rule.
morton_autotune_choose :: proc(direct_ns, morton_ns: u64) -> bool {
	if direct_ns == 0 || morton_ns == 0 do return false
	if direct_ns < MORTON_AUTOTUNE_MIN_CULL_NS do return false
	gain := f64(MORTON_AUTOTUNE_GAIN_PCT) * 0.01
	return f64(morton_ns) < f64(direct_ns) * (1.0 - gain)
}

@(private)
morton_autotune_median :: proc(values: []u64, count: u32) -> u64 {
	n := int(min(count, u32(len(values))))
	if n == 0 do return 0
	tmp: [MORTON_AUTOTUNE_SAMPLE_FRAMES]u64
	for i in 0 ..< n do tmp[i] = values[i]
	for i in 1 ..< n {
		v := tmp[i]
		j := i
		for j > 0 && tmp[j - 1] > v {
			tmp[j] = tmp[j - 1]
			j -= 1
		}
		tmp[j] = v
	}
	return tmp[n / 2]
}

@(private)
morton_autotune_decide :: proc(st: ^Morton_Auto_State) {
	direct := morton_autotune_median(st.direct_ns[:], st.direct_count)
	morton := morton_autotune_median(st.morton_ns[:], st.morton_count)
	st.use_morton = morton_autotune_choose(direct, morton)
	fmt.printfln(
		"[BF_GPU/MORTON] autotune: direct=%.2fms morton=%.2fms samples=%d/%d -> morton=%v",
		f64(direct) / 1.0e6, f64(morton) / 1.0e6,
		st.direct_count, st.morton_count, st.use_morton,
	)
}

// vulkan_morton_autotune_begin_frame advances the tuning state and latches this
// frame's path. Called once per frame before any pass reads
// vulkan_morton_active().
vulkan_morton_autotune_begin_frame :: proc(frame_index: u64) {
	st := &VULKAN_MORTON_STATE.autotune
	gpu := &MODULE_STATE_VALUE.gpu

	if !MODULE_STATE_VALUE.settings.morton_auto {
		if !st.reported {
			st.reported = true
			fmt.printfln("[BF_GPU/MORTON] forced: enabled=%v clusters=%d",
				vulkan_morton_enabled(), vulkan_morton_cluster_count())
		}
		st.current = vulkan_morton_enabled()
		return
	}

	if !st.reported {
		st.reported = true
		fmt.printfln(
			"[BF_GPU/MORTON] autotune online: enabled=%v cpu_bridge=%v clusters=%d",
			vulkan_morton_enabled(), gpu.cpu_visibility, vulkan_morton_cluster_count(),
		)
	}

	count := vulkan_morton_cluster_count()
	if gpu.cpu_visibility || count < MORTON_AUTOTUNE_MIN_CLUSTERS || count > u32(MORTON_MAX_TRANSFORMS) {
		// No GPU culling to measure, or too little work for the sort to pay.
		st.phase = .Settled
		st.use_morton = false
		st.current = false
		st.signature_valid = false
		return
	}

	sig := Morton_Scene_Signature {
		cluster_bucket = count / MORTON_AUTOTUNE_SIGNATURE_CLUSTER_STEP,
		chunk_bucket   = (vulkan_culling_no_chunks() ? 0 : u32(gpu.frame_static_chunk_count)) / MORTON_AUTOTUNE_SIGNATURE_CHUNK_STEP,
		dynamic_only   = vulkan_morton_dynamic_only(),
	}
	if !st.signature_valid || st.signature != sig {
		st.signature = sig
		st.signature_valid = true
		morton_autotune_restart(st)
	}

	switch st.phase {
	case .Direct:
		st.current = false
		st.frames_in_phase += 1
		if st.frames_in_phase >= MORTON_AUTOTUNE_WARMUP_FRAMES + MORTON_AUTOTUNE_SAMPLE_FRAMES {
			st.phase = .Morton
			st.frames_in_phase = 0
			st.generation += 1
			fmt.printfln("[BF_GPU/MORTON] autotune: direct window done (%d samples), measuring Morton", st.direct_count)
		}
	case .Morton:
		st.current = true
		st.frames_in_phase += 1
		if st.frames_in_phase >= MORTON_AUTOTUNE_WARMUP_FRAMES + MORTON_AUTOTUNE_SAMPLE_FRAMES {
			morton_autotune_decide(st)
			st.phase = .Settled
		}
	case .Settled:
		st.current = st.use_morton
	}

	if st.phase == .Direct || st.phase == .Morton {
		slot := u32(frame_index % u64(MORTON_AUTOTUNE_FRAME_RING))
		st.frames[slot] = Morton_Auto_Frame {
			valid      = st.frames_in_phase > MORTON_AUTOTUNE_WARMUP_FRAMES,
			phase      = st.phase,
			generation = st.generation,
		}
	}
}

// vulkan_morton_autotune_sample feeds one completed frame's GPU culling time
// into the window that produced it. `frame_index` is the frame whose timestamp
// was read back, not the frame being recorded.
vulkan_morton_autotune_sample :: proc(frame_index: u64, culling_ns: u64) {
	if culling_ns == 0 do return
	if !MODULE_STATE_VALUE.settings.morton_auto do return

	st := &VULKAN_MORTON_STATE.autotune
	slot := u32(frame_index % u64(MORTON_AUTOTUNE_FRAME_RING))
	frame := st.frames[slot]
	if !frame.valid || frame.generation != st.generation do return
	st.frames[slot].valid = false

	switch frame.phase {
	case .Direct:
		if st.direct_count < MORTON_AUTOTUNE_SAMPLE_FRAMES {
			st.direct_ns[st.direct_count] = culling_ns
			st.direct_count += 1
		}
	case .Morton:
		if st.morton_count < MORTON_AUTOTUNE_SAMPLE_FRAMES {
			st.morton_ns[st.morton_count] = culling_ns
			st.morton_count += 1
		}
	case .Settled:
	}
}

// vulkan_morton_shared_capacity resolves the largest sort the single-workgroup
// shared-memory pass can hold: a power of two in [2048, MORTON_MAX_TRANSFORMS].
// The profile's big-shared-sort toggle (capability + BF_GPU_FASTPATH) gates
// whether the capacity may exceed the 16 KiB Vulkan minimum.
vulkan_morton_shared_capacity :: proc() -> u32 {
	if !VULKAN_STATE.profile.prefer_big_shared_sort do return MORTON_SHARED_SORT_FLOOR
	capacity := VULKAN_STATE.profile.max_compute_shared_memory / 8
	if capacity < MORTON_SHARED_SORT_FLOOR do return MORTON_SHARED_SORT_FLOOR
	if capacity > u32(MORTON_MAX_TRANSFORMS) do capacity = u32(MORTON_MAX_TRANSFORMS)
	return gpu_floor_pow2(capacity)
}

// vulkan_morton_keygen_workgroup returns the generator workgroup size, taken
// from the GPU profile so the dispatch aligns to the device's wavefront.
vulkan_morton_keygen_workgroup :: proc() -> u32 {
	wg := VULKAN_STATE.profile.preferred_compute_workgroup
	if wg == 0 do wg = MORTON_KEYGEN_WORKGROUP
	if wg < 1 do wg = 1
	if wg > 1024 do wg = 1024
	return wg
}

// morton_warp_sort_opt_in parses BF_GPU_MORTON_WARP. Opt-in because the warp
// sort's failure mode is a silent reorder: enable only after a real A/B run.
morton_warp_sort_opt_in :: proc(env: string) -> bool {
	switch env {
	case "", "0", "off", "false":
		return false
	}
	return true
}

// morton_warp_sort_select decides whether the warp pipeline may run for a sort
// of `sort_count` elements. `workgroup` must nest whole into subgroups and the
// power-of-two `sort_count` must be at least one subgroup so every executing
// subgroup is fully active and pairs stay inside an aligned subgroup block.
morton_warp_sort_select :: proc(
	supported: bool,
	subgroup_size: u32,
	workgroup: u32,
	sort_count: u32,
) -> bool {
	if !supported do return false
	if subgroup_size == 0 || workgroup < subgroup_size do return false
	if workgroup % subgroup_size != 0 do return false
	if sort_count == 0 || sort_count < subgroup_size do return false
	if sort_count & (sort_count - 1) != 0 do return false
	return true
}

// vulkan_morton_subgroup_sort_supported reports whether the device exposes the
// subgroup shuffle the warp sort relies on (and therefore the pipeline exists).
vulkan_morton_subgroup_sort_supported :: proc() -> bool {
	if VULKAN_STATE.device == nil do return false
	if !(vk.SubgroupFeatureFlag.SHUFFLE in VULKAN_STATE.subgroup_supported_operations) do return false
	return VULKAN_MORTON_STATE.sort_shared_warp_pipeline != nil
}

// vulkan_morton_warp_select is the per-frame gate: the opt-in + capability were
// latched into `warp_enabled` at init, so this only adds the sort-size checks.
@(private)
vulkan_morton_warp_select :: proc(sort_count: u32) -> bool {
	if !VULKAN_MORTON_STATE.warp_enabled do return false
	if sort_count == 0 || sort_count > VULKAN_MORTON_STATE.shared_capacity do return false
	return morton_warp_sort_select(
		true,
		VULKAN_STATE.profile.subgroup_size,
		MORTON_SORT_SHARED_WORKGROUP,
		sort_count,
	)
}

// vulkan_morton_warp_active reports whether this frame's Morton sort will use
// the warp pipeline. Diagnostics mirror it.
vulkan_morton_warp_active :: proc() -> bool {
	if !vulkan_morton_enabled() do return false
	return vulkan_morton_warp_select(vulkan_morton_sort_count())
}

@(private)
vulkan_morton_build_pipeline :: proc(
	name: string,
	push_size: u32,
	set_layouts: []vk.DescriptorSetLayout,
	spec_entries: []vk.SpecializationMapEntry = nil,
	spec_data: rawptr = nil,
	spec_size: int = 0,
	out_pipeline: ^rawptr,
	out_shader: ^rawptr,
) -> bool {
	cpath := strings.clone_to_cstring(name, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(cpath, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] morton: failed to compile %s", name)
		return false
	}
	desc := Compute_Pipeline_Description {
		name                   = name,
		compute_shader         = shader,
		push_constant_size     = push_size,
		descriptor_set_layouts = set_layouts,
		specialization_entries = spec_entries,
		specialization_data    = spec_data,
		specialization_size    = spec_size,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.errorf("[BF_GPU/Vulkan] morton: failed to build %s", name)
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}
	out_pipeline^ = pipeline
	out_shader^ = shader
	return true
}

vulkan_morton_init :: proc() -> bool {
	state := &VULKAN_MORTON_STATE
	if state.initialized do return true
	if VULKAN_STATE.device == nil do return false

	layouts := vulkan_descriptor_pipeline_layouts()
	set_layouts := layouts[:]

	state.shared_capacity = vulkan_morton_shared_capacity()
	state.keygen_workgroup = vulkan_morton_keygen_workgroup()

	// The generator's workgroup size is a specialization constant sized to the
	// device's wavefront. `keygen_wg` must outlive the pipeline creation call.
	keygen_wg := state.keygen_workgroup
	keygen_entry := [1]vk.SpecializationMapEntry {
		{constantID = MORTON_KEYGEN_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
	}
	if !vulkan_morton_build_pipeline(
		MORTON_KEYGEN_SHADER,
		u32(size_of(PC_Chunk_Builder)),
		set_layouts,
		keygen_entry[:],
		rawptr(&keygen_wg),
		size_of(u32),
		&state.keygen_pipeline,
		&state.keygen_shader,
	) {
		vulkan_morton_shutdown()
		return false
	}
	if !vulkan_morton_build_pipeline(
		MORTON_SORT_SHADER,
		u32(size_of(PC_Morton_Sort)),
		set_layouts,
		nil,
		nil,
		0,
		&state.sort_pipeline,
		&state.sort_shader,
	) {
		vulkan_morton_shutdown()
		return false
	}

	// The shared sort arrays are sized by a specialization constant so the
	// capacity can grow to the device's maxComputeSharedMemorySize.
	capacity := state.shared_capacity
	capacity_entry := [1]vk.SpecializationMapEntry {
		{constantID = MORTON_SORT_CAPACITY_SPEC_ID, offset = 0, size = size_of(u32)},
	}
	if !vulkan_morton_build_pipeline(
		MORTON_SORT_SHARED_SHADER,
		u32(size_of(PC_Morton_Sort)),
		set_layouts,
		capacity_entry[:],
		rawptr(&capacity),
		size_of(u32),
		&state.sort_shared_pipeline,
		&state.sort_shared_shader,
	) {
		vulkan_morton_shutdown()
		return false
	}

	// Warp (subgroup-shuffle) sort variant, built only when subgroup shuffle is
	// exposed; selection stays opt-in, so the default shared path is identical.
	if vk.SubgroupFeatureFlag.SHUFFLE in VULKAN_STATE.subgroup_supported_operations {
		if !vulkan_morton_build_pipeline(
			MORTON_SORT_SHARED_WARP_SHADER,
			u32(size_of(PC_Morton_Sort)),
			set_layouts,
			capacity_entry[:],
			rawptr(&capacity),
			size_of(u32),
			&state.sort_shared_warp_pipeline,
			&state.sort_shared_warp_shader,
		) {
			// Non-fatal: keep the shared-memory-only pipeline as the fallback.
			log.warn("[BF_GPU/Vulkan] morton: warp sort pipeline unavailable; using shared sort")
		}
	}
	warp_env := os.get_env_alloc("BF_GPU_MORTON_WARP", context.temp_allocator)
	state.warp_enabled = state.sort_shared_warp_pipeline != nil && morton_warp_sort_opt_in(string(warp_env))

	if !vulkan_morton_build_pipeline(
		MORTON_BUILDER_SHADER,
		u32(size_of(PC_Chunk_Builder)),
		set_layouts,
		nil,
		nil,
		0,
		&state.builder_pipeline,
		&state.builder_shader,
	) {
		vulkan_morton_shutdown()
		return false
	}

	state.initialized = true
	log.infof(
		"[BF_GPU/Vulkan] Morton clustering pipelines ready (keygen + shared/global bitonic sort + chunk builder; sharedCapacity=%d keygenWorkgroup=%d warpSort=%v)",
		state.shared_capacity,
		state.keygen_workgroup,
		state.sort_shared_warp_pipeline != nil,
	)
	return true
}

vulkan_morton_shutdown :: proc() {
	state := &VULKAN_MORTON_STATE
	for p in ([]rawptr{
		state.keygen_pipeline,
		state.sort_pipeline,
		state.sort_shared_pipeline,
		state.sort_shared_warp_pipeline,
		state.builder_pipeline,
	}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{
		state.keygen_shader,
		state.sort_shader,
		state.sort_shared_shader,
		state.sort_shared_warp_shader,
		state.builder_shader,
	}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
	state^ = {}
}

@(private)
vulkan_morton_next_pow2 :: proc(n: u32) -> u32 {
	if n == 0 do return 1
	result: u32 = 1
	for result < n && result < MORTON_MAX_TRANSFORMS {
		result <<= 1
	}
	return result
}

@(private)
vulkan_morton_push :: proc(cmd: vk.CommandBuffer, layout: vk.PipelineLayout, pc: ^$T) {
	bytes := transmute([^]u8)pc
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(T)), bytes)
}

@(private)
vulkan_morton_bind :: proc(
	pipeline: rawptr,
	cmd: vk.CommandBuffer,
	frame_index: int,
) -> (vk.PipelineLayout, bool) {
	if pipeline == nil do return {}, false
	p, layout := vulkan_pipeline_vk(pipeline)
	if p == {} || layout == {} do return {}, false
	vk.CmdBindPipeline(cmd, .COMPUTE, p)
	vulkan_descriptor_bind_sets(cmd, .COMPUTE, layout, 2, 1, frame_index)
	return layout, true
}

// vulkan_morton_barrier_compute_to_transfer orders the previous compute writes
// to the Morton buffers before vkCmdFillBuffer rewrites them.
@(private)
vulkan_morton_barrier_compute_to_transfer :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.TRANSFER},
		dstAccessMask = {.TRANSFER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// vulkan_morton_barrier_transfer_to_compute makes the sentinel fill visible to
// the key generator.
@(private)
vulkan_morton_barrier_transfer_to_compute :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.TRANSFER},
		srcAccessMask = {.TRANSFER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// vulkan_morton_build records the key/sort/chunk passes into the frame command
// buffer. The caller must have run the upload pass first; this leaves a
// compute->compute barrier after the chunk builder.
vulkan_morton_build :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
) -> bool {
	state := &VULKAN_MORTON_STATE
	if !state.initialized do return true
	if frame == nil do return false

	all_count := u32(frame.frame_ctx.all_transform_count)
	cluster_count := vulkan_morton_cluster_count()
	if all_count == 0 || cluster_count == 0 || cluster_count > MORTON_MAX_TRANSFORMS do return true
	dynamic_only := vulkan_morton_dynamic_only() ? u32(1) : u32(0)

	sort_count := vulkan_morton_next_pow2(cluster_count)
	ctx_addr := frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	fid := int(VULKAN_STATE.frame_index)

	// 0. Clear the sort range to the maximum packed sentinel and reset the
	//    compaction counter. The generator only writes the slots it claimed, so
	//    unwritten entries stay at the end of the sorted array. Each slot is one
	//    uvec2 (key, dense index), sorted lexicographically.
	chunk_pc := PC_Chunk_Builder {
		frame_global_context_buffer_addr = ctx_addr,
		sort_count                       = sort_count,
		cluster_count                    = cluster_count,
		dynamic_only                     = dynamic_only,
	}
	keys_buffer := vulkan_frame_buffer_vk(frame, .Morton_Keys)
	values_buffer := vulkan_frame_buffer_vk(frame, .Morton_Values)
	sort_bytes := vk.DeviceSize(sort_count) * 8
	if keys_buffer != {} && values_buffer != {} {
		vulkan_morton_barrier_compute_to_transfer(cmd_buffer)
		vk.CmdFillBuffer(cmd_buffer, keys_buffer, 0, sort_bytes, 0xFFFFFFFF)
		vk.CmdFillBuffer(cmd_buffer, values_buffer, vk.DeviceSize(MORTON_COUNTER_INDEX) * 4, 4, 0)
		vulkan_morton_barrier_transfer_to_compute(cmd_buffer)
	}

	// 1. Keys + values. The dispatch walks every live transform (the generator
	//    decides which are dynamic); writes land in a dense prefix.
	keygen_layout, keygen_ok := vulkan_morton_bind(state.keygen_pipeline, cmd_buffer, fid)
	if !keygen_ok {
		log.error("[BF_GPU/Vulkan] morton: keygen pipeline unavailable")
		return false
	}
	vulkan_morton_push(cmd_buffer, keygen_layout, &chunk_pc)
	keygen_groups := (all_count + state.keygen_workgroup - 1) / state.keygen_workgroup
	vk.CmdDispatch(cmd_buffer, keygen_groups, 1, 1)
	vulkan_culling_barrier_compute_to_compute(cmd_buffer)

	// 2. Bitonic sort over the compacted prefix.
	if sort_count >= 2 {
		sort_pc := PC_Morton_Sort {
			frame_global_context_buffer_addr = ctx_addr,
			stage_k                          = 2,
			stage_j                          = 1,
			count                            = sort_count,
		}
		if sort_count <= state.shared_capacity {
			// Warp sort is opt-in and capability-gated; otherwise the identical
			// shared-memory-only pipeline runs.
			shared_pipeline := vulkan_morton_warp_select(sort_count) ? state.sort_shared_warp_pipeline : state.sort_shared_pipeline
			sort_layout, sort_ok := vulkan_morton_bind(shared_pipeline, cmd_buffer, fid)
			if !sort_ok {
				log.error("[BF_GPU/Vulkan] morton: shared sort pipeline unavailable")
				return false
			}
			vulkan_morton_push(cmd_buffer, sort_layout, &sort_pc)
			vk.CmdDispatch(cmd_buffer, 1, 1, 1)
			vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		} else {
			sort_layout, sort_ok := vulkan_morton_bind(state.sort_pipeline, cmd_buffer, fid)
			if !sort_ok {
				log.error("[BF_GPU/Vulkan] morton: sort pipeline unavailable")
				return false
			}
			sort_groups := (sort_count + MORTON_SORT_WORKGROUP - 1) / MORTON_SORT_WORKGROUP
			for k := u32(2); k <= sort_count; k <<= 1 {
				for j := k >> 1; j > 0; j >>= 1 {
					pc := PC_Morton_Sort {
						frame_global_context_buffer_addr = ctx_addr,
						stage_k                          = k,
						stage_j                          = j,
						count                            = sort_count,
					}
					vulkan_morton_push(cmd_buffer, sort_layout, &pc)
					vk.CmdDispatch(cmd_buffer, sort_groups, 1, 1)
					vulkan_culling_barrier_compute_to_compute(cmd_buffer)
				}
			}
		}
	}

	// 3. Chunk builder: one workgroup per CHUNK_SIZE clustered transforms.
	builder_layout, builder_ok := vulkan_morton_bind(state.builder_pipeline, cmd_buffer, fid)
	if !builder_ok {
		log.error("[BF_GPU/Vulkan] morton: chunk builder pipeline unavailable")
		return false
	}
	vulkan_morton_push(cmd_buffer, builder_layout, &chunk_pc)
	builder_groups := (cluster_count + MORTON_CHUNK_SIZE - 1) / MORTON_CHUNK_SIZE
	vk.CmdDispatch(cmd_buffer, builder_groups, 1, 1)
	vulkan_culling_barrier_compute_to_compute(cmd_buffer)

	return true
}
