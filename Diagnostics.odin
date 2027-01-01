// BF_GPU/Diagnostics.odin
//
// Renderer-side validation, profiling and observability. Keeps diagnostics
// CPU-friendly (counters + ring buffers + one GPU timestamp query pool) and
// never leaks Vulkan types out of BF_GPU.
//
// The host writes vkCmdWriteTimestamp2 at every pass boundary; results land N
// frames later and fold into the rolling history, read in WAIT_BIT mode for the
// slot that completed MAX_FRAMES_IN_FLIGHT frames ago.

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

@(private)
DIAG_FRAME_HISTORY :: 64

// Timer_Slot identifies a per-frame timestamp the GPU records. Order matters:
// the snapshot assumes the slots are strictly increasing through the frame.
Timer_Slot :: enum u32 {
	Begin              = 0,
	Upload_End         = 1,
	Prepass_End        = 2,
	HiZ_End            = 3,
	Culling_End        = 4,
	Shadow_End         = 5,
	Traditional_End    = 6,
	Meshlet_End        = 7,
	Submit_End         = 8,
	Present_End        = 9,
	COUNT              = 10,
}

// Stable u32 indices for each pass boundary, for Vulkan-only call sites.
@(private)
DIAG_TIMER_BEGIN_IDX          :: u32(Timer_Slot.Begin)
@(private)
DIAG_TIMER_UPLOAD_END_IDX     :: u32(Timer_Slot.Upload_End)
@(private)
DIAG_TIMER_CULLING_END_IDX    :: u32(Timer_Slot.Culling_End)
@(private)
DIAG_TIMER_TRADITIONAL_END_IDX:: u32(Timer_Slot.Traditional_End)
@(private)
DIAG_TIMER_MESHLET_END_IDX    :: u32(Timer_Slot.Meshlet_End)
@(private)
DIAG_TIMER_SUBMIT_END_IDX     :: u32(Timer_Slot.Submit_End)
@(private)
DIAG_TIMER_PRESENT_END_IDX    :: u32(Timer_Slot.Present_End)

// Human-readable names displayed alongside each timestamp query.
@(private)
DIAG_TIMER_LABELS := [int(Timer_Slot.COUNT)]string {
	"diag.frame.begin",
	"diag.upload.end",
	"diag.prepass.end",
	"diag.hiz.end",
	"diag.culling.end",
	"diag.shadow.end",
	"diag.traditional.end",
	"diag.meshlet.end",
	"diag.submit.end",
	"diag.present.end",
}

// Stage_Timing groups one value per frame in the history ring. Wall
// measurements are nanoseconds; GPU deltas are converted via
// vulkan_timestamp_period_ns. Reporting converts ns -> ms.
Stage_Timing :: struct {
	ns:    [DIAG_FRAME_HISTORY]u64,
	index: u32, // current write head (mod DIAG_FRAME_HISTORY)
	filled:u32, // total frames written; saturates
}

// Record_Pass_Timing is one recorded pass's CPU cost for the last frame.
Record_Pass_Timing :: struct {
	name: cstring,
	ns:   u64,
}

// GPU_Timestamp_Profile owns the GPU timestamp query pool, one slice per
// MAX_FRAMES_IN_FLIGHT frame so the host can read MAX back without trampling
// in-flight queries.
GPU_Timestamp_Profile :: struct {
	pool:                rawptr,        // vk.QueryPool handle (opaque here)
	valid:               bool,
	timestamp_period_ns: f32,           // host ns = (delta * period) / 1e6
	// Per-frame pending conversion stored between the vkGet call and the
	// diagnostic roll-over, FRAME_LAG frames later.
	pending_deltas:      [DIAG_FRAME_HISTORY][int(Timer_Slot.COUNT)]u64,
	pending_frame_ids:   [DIAG_FRAME_HISTORY]u64,
	pending_filled:      u32,
}

// Debug_Labels_Capability exposes whether VK_EXT_debug_utils is bound at
// runtime. Labels are no-ops when unsupported.
Debug_Labels_Capability :: enum u8 {
	Unsupported            = 0,
	Enabled                = 1,
	Enabled_With_Validation= 2,
}

// Heap_Bucket classifies a physical device memory heap for the per-heap
// breakdown in the diagnostics dump.
Heap_Bucket :: enum u8 {
	Other           = 0, // unmapped flag combinations
	Device_Local    = 1, // .DEVICE_LOCAL only
	Host_Visible    = 2, // .HOST_VISIBLE only
	Device_Lazy     = 3, // .DEVICE_LOCAL + lazily allocated
	Host_Device     = 4, // .DEVICE_LOCAL + .HOST_VISIBLE (UMA on iGPU)
	COUNT           = 5,
}

// Heap_Stats is the per-bucket breakdown the memory sampler fills from
// VK_EXT_memory_budget. Both values are bytes.
Heap_Stats :: struct {
	used:   u64,
	budget: u64,
}

// Ring_Stats is the per-frame-window summary the dump displays for every
// Stage_Timing ring, pre-computed once per dump.
Ring_Stats :: struct {
	min:     u64,
	avg:     u64,
	p50:     u64,
	p95:     u64,
	max:     u64,
	samples: u32, // how many of the DIAG_FRAME_HISTORY slots are valid
}

// Defrag_Telemetry captures before/after state for a VMA defrag pass so the
// dump can answer "is the defrag actually helping?".
Defrag_Telemetry :: struct {
	last_run_frame:           u64,
	last_pre_unused_bytes:    u64,
	last_post_unused_bytes:   u64,
	last_allocations_moved:   u32,
	last_bytes_moved:         u64,
	last_device_blocks_freed: u32,
	last_was_skipped:         bool, // true if pre-check said "not worth it"
	runs_total:               u64,
	runs_skipped_total:       u64,
	bytes_recovered_total:    u64, // sum of (pre - post) across runs
	allocations_moved_total:  u64,
	bytes_moved_total:        u64,
	device_blocks_freed_total:u64,
}

// Renderer_Diagnostics is the single observable surface the engine reads.
// Fields are snapshots of the rolling rings; treat arrays as circular buffers
// with `latest_index` as the newest slot.
Renderer_Diagnostics :: struct {
	cpu: struct {
		scene_extract: Stage_Timing,
		// Extraction sub-stages and the GPU_Scene update cost.
		scene_chunk_walk:     Stage_Timing,
		scene_entity_extract: Stage_Timing,
		scene_sweep:          Stage_Timing,
		gpu_scene_update:     Stage_Timing,
		draw_group_build:     Stage_Timing,
		upload:       Stage_Timing,
		submit:       Stage_Timing,
		frame_present:Stage_Timing,
		total_frame:  Stage_Timing,
		gpu_wait:     Stage_Timing,
		// Render-submit CPU split (vulkan_frame): slot wait is gpu_wait above.
		acquire:      Stage_Timing,
		record:       Stage_Timing,
		end_cmd:      Stage_Timing,
		queue_submit: Stage_Timing,
		present:      Stage_Timing,
	},
	// Last submitted frame's recorded passes (name + CPU ns), from the recorder.
	record_passes: struct {
		count:  u32,
		passes: [FRAME_RECORDER_MAX_PASSES]Record_Pass_Timing,
	},
	// Scene-update cost and change shape. `static_frame` is 1 when the change
	// sets are empty (the steady state the draw-group cache targets);
	// `draw_groups_cached` is 1 when the partition rebuild was skipped.
	scene_cost: struct {
		added:             Stage_Timing,
		updated:           Stage_Timing,
		removed:           Stage_Timing,
		static_frame:      Stage_Timing,
		draw_groups_cached: Stage_Timing,
		// Subset of retained that took the extraction fast path.
		unchanged:          Stage_Timing,
		// Chunks replayed from the previous frame (ECS content version unchanged).
		chunks_skipped:     Stage_Timing,
		slot_update_ns:    Stage_Timing,
		counts_ns:         Stage_Timing,
		culling_ns:        Stage_Timing,
		bridge_ns:         Stage_Timing,
	},
	gpu: struct {
		culling_ns:       Stage_Timing,
		cull_ns:          Stage_Timing,
		prepass_ns:       Stage_Timing,
		hiz_ns:           Stage_Timing,
		shadow_ns:        Stage_Timing,
		traditional_ns:   Stage_Timing,
		meshlet_ns:       Stage_Timing,
		upload_ns:        Stage_Timing,
		submit_ns:        Stage_Timing,
		render_ns:        Stage_Timing,
		present_ns:       Stage_Timing,
		total_ns:         Stage_Timing,
		timestamps:       GPU_Timestamp_Profile,
	},
	visible: struct {
		chunks:           Stage_Timing, // value holds u32 count
		models:           Stage_Timing,
		meshes:           Stage_Timing,
		pending_assets:   Stage_Timing,
		// GPU-built Morton clustering for the dynamic path; both read zero when
		// the static chunk path is the only owner.
		morton_clusters:  Stage_Timing,
		morton_chunks:    Stage_Timing,
	},
	// Hierarchical culling counters: the four candidate / culled pairs
	// correspond to the chunk, model, mesh and meshlet levels.
	culling: struct {
		chunk_candidates:    Stage_Timing,
		chunk_culled:        Stage_Timing,
		chunk_visible:       Stage_Timing,
		chunk_hiz_culled:    Stage_Timing,
		model_candidates:    Stage_Timing,
		model_culled:        Stage_Timing,
		model_visible:       Stage_Timing,
		model_hiz_culled:    Stage_Timing,
		mesh_candidates:     Stage_Timing,
		mesh_culled:         Stage_Timing,
		mesh_visible:        Stage_Timing,
		mesh_hiz_culled:     Stage_Timing,
		meshlet_candidates:  Stage_Timing,
		meshlet_culled:      Stage_Timing,
		meshlet_hiz_culled:  Stage_Timing,
		terrain_candidates:  Stage_Timing,
		terrain_culled:      Stage_Timing,
		terrain_visible:     Stage_Timing,
		terrain_hiz_culled:  Stage_Timing,
	},
	terrain: struct {
		build_ns:  Stage_Timing,
		upload_ns: Stage_Timing,
		chunks:    Stage_Timing,
	},
	// CPU visibility bridge work; only meaningful when cpu_visibility is active.
	cpu_bridge: struct {
		chunk_visible:    Stage_Timing,
		chunk_culled:     Stage_Timing,
		instance_visible: Stage_Timing,
		instance_culled:  Stage_Timing,
		mesh_visible:     Stage_Timing,
		mesh_culled:      Stage_Timing,
		cache_hit:        Stage_Timing,
	},
	// LOD selection histogram; one rolling counter per cooked bucket.
	lod: struct {
		selected: [LOD_BUCKET_COUNT]Stage_Timing,
	},
	indirect: struct {
		// Live non-pending instances per pipeline, not draw calls.
		traditional_cmds: Stage_Timing,
		meshlet_cmds:     Stage_Timing,
		total_cmds:       Stage_Timing,
		// Submitted geometry draw calls (compacted draws, or the host fallback).
		draw_calls:       Stage_Timing,
		// Compaction shape: draw group table rows, reserved instance slots, live
		// instances mapped onto the table.
		compact_groups:   Stage_Timing,
		compact_instances: Stage_Timing,
		mapped_instances: Stage_Timing,
		// Pipeline-state batches (distinct pipeline + material class) in the
		// draw-group table; the compact pass emits one batch per class region.
		compact_batches:  Stage_Timing,
		// GPU-side compact draw count and any groups the dense buffer could not
		// hold (always zero with correctly sized buffers).
		compact_draws:    Stage_Timing,
		overflowed_groups: Stage_Timing,
	},
	// Forward+ light culling; per-frame counts summed across screen tiles.
	lights: struct {
		directional:      Stage_Timing,
		point:            Stage_Timing,
		spot:             Stage_Timing,
		tile_count:       Stage_Timing,
		point_refs:       Stage_Timing,
		spot_refs:        Stage_Timing,
		point_max_per_tile: Stage_Timing,
		spot_max_per_tile:  Stage_Timing,
		point_overflow:   Stage_Timing,
		spot_overflow:    Stage_Timing,
		tile_light_overflow: Stage_Timing,
		// Which point/spot path the frame used: 0 clusters, 1 full pool, 2 off.
		path:             Stage_Timing,
	},
	// Post-processing chain: CPU-side snapshot of the active settings.
	post: struct {
		exposure_mode: u32,
		exposure:      f32,
		tonemap:       u32,
		bloom:         bool,
		ao_mode:       u32,
		aa:            u32,
	},
	// Hardware RT / RTAO snapshot from the latest render-thread sample.
	rt: struct {
		ray_tracing:      bool,
		opacity_micromap: bool,
		rtao_available:   bool,
		rtao_active:      bool,
		models:           u32,
		blas_count:       u32,
		blas_bytes:       u64,
		tlas_instances:   u32,
		tlas_capacity:    u32,
		tlas_bytes:       u64,
		tlas_builds:      u64,
		lod_instances:    [ASSET_LOD_SLOTS]u32,
	},
	upload: struct {
		bytes_submitted:  Stage_Timing, // host->device bytes
		uploads:          Stage_Timing, // upload_buffer call count
		asset_buffers:    Stage_Timing, // create_asset_buffer call count
		images_created:   Stage_Timing,
		images_destroyed: Stage_Timing,
		// Per-attribute breakdown indexed by Upload_Kind. Lifetime numbers roll
		// forward forever; the per-frame ring is the streaming-pressure view.
		by_kind:         [int(Upload_Kind.COUNT)]Upload_Kind_Stats,
		// Per-scene-domain breakdown indexed by Scene_Domain. `by_domain` is the
		// latest frame; `domain_bytes_lifetime` rolls forward.
		by_domain:            [int(Scene_Domain.COUNT)]Scene_Domain_Stats,
		domain_bytes_lifetime:[int(Scene_Domain.COUNT)]u64,
	},
	asset: struct {
		models_created:   u64,
		meshes_created:   u64,
		materials_created:u64,
		textures_created: u64,
		pending_retries:  u64,
	},
	gpu_memory: struct {
		used_bytes:           u64, // bytes in VMA allocations, current
		budget_bytes:         u64, // device-local heap budget
		allocation_count:     u32,
		buffer_count:         u32,
		image_count:          u32, // lifetime (created - destroyed)
		sampler_count:        u32, // lifetime (created - destroyed)
		// Per-heap-bucket breakdown from VK_EXT_memory_budget; zero when a bucket
		// is not present in the live memory properties.
		heaps:              [int(Heap_Bucket.COUNT)]Heap_Stats,
		// Per-memory-type breakdown, providing HOST_VISIBLE / LAZILY_ALLOCATED
		// attribution that heap flags cannot.
		memory_types:       [int(Memory_Type_Bucket.COUNT)]Memory_Type_Stats,
		// VMA suballocator telemetry. blockBytes - allocationBytes is the wasted
		// space; unusedRangeCount drives defrag cost.
		suballocator: struct {
			block_bytes:            u64,
			allocation_bytes:       u64,
			unused_bytes:           u64,
			unused_range_count:     u32,
			unused_range_bytes_max: u64,
			allocation_bytes_min:   u64,
			allocation_bytes_max:   u64,
		},
		defrag:              Defrag_Telemetry,
	},
	frames: struct {
		in_flight:        u32,           // MAX_FRAMES_IN_FLIGHT
		slots_submitted:  Stage_Timing,  // per-frame count of pending slots
		slots_signaled:   Stage_Timing,  // per-frame count newly signaled
		slots_completed:  Stage_Timing,  // per-frame total completed on poll
		graphics_submitted_value: u64,   // latest host-submitted graphics value
		completion_value: u64,           // latest completed graphics value
		oldest_uncompleted_value: u64,   // oldest slot value still in flight
		pending_slots:    u32,           // submitted frame slots not signalled
		transfer_submitted_value: u64,   // latest host-submitted transfer value
		transfer_completion_value: u64,  // latest completed transfer value
		// Async compute culling gate and the compute queue's timeline.
		async_compute:            bool,
		compute_submitted_value:  u64,
		compute_completion_value: u64,
	},
	scene_memory: struct {
		// Per-frame resident byte counts for the CPU scene and its GPU mirror.
		render_bytes: Stage_Timing,
		gpu_bytes:    Stage_Timing,
		// Latest per-pool breakdown of the GPU mirror.
		gpu_pools:    GPU_Pool_Bytes,
	},
	debug: struct {
		validation_enabled:  bool,
		label_capability:    Debug_Labels_Capability,
		timestamp_pool_ready:bool,
		// Hi-Z productionization: pyramid mip count, lifetime camera-cut
		// invalidations, and whether the most recent upload disabled occlusion.
		hiz_mip_count:      u32,
		hiz_camera_cuts:    u64,
		hiz_camera_cut_last:bool,
		// Whether this frame's depth-prepass cull engaged the temporal
		// (previous-frame pyramid) overlap cull.
		temporal_cull:      bool,
		// Active descriptor backend: 0 = sets, 1 = VK_EXT_descriptor_buffer.
		descriptor_backend: u32,
		// acquire_skips counts frames skipped for a swapchain with no free
		// image; swapchain_recreates counts successful rebuilds.
		acquire_skips:      u64,
		swapchain_recreates:u64,
	},
	// Pipeline / state audit. `active` counts every live VkPipeline; the cached
	// identity is the (domain, pipeline, material_class, cull_mode) tuple.
	pipelines: struct {
		active:              u32,
		active_graphics:     u32,
		active_compute:      u32,
		graphics_built:      u64,
		compute_built:       u64,
		cache_hits:          u64,
		cache_misses:        u64,
		destroyed:           u64,
		raster_combinations: u32,
		shader_variants:     u32,
		state_keys:          u32,
		materials:           u32,
		materials_per_graphics_pipeline: f32,
	},
	// Scene ownership audit: one Render_Scene slot list, one GPU_Scene mirror,
	// one resource store, so accidental second copies become visible.
	ownership: struct {
		render_slots:      u32,
		live_instances:    u32,
		static_instances:  u32,
		pending_instances: u32,
		gpu_models:        u32,
		gpu_meshes:        u32,
		gpu_materials:     u32,
		gpu_textures:      u32,
	},
	// Tuning snapshot: compile-time constants the shaders mirror plus the
	// runtime-selectable knobs.
	tuning: struct {
		tile_size:               u32,
		cluster_slices:          u32,
		point_list_factor:       u32,
		spot_list_factor:        u32,
		hiz_mips:                u32,
		frames_in_flight:        u32,
		upload_ring_slot_bytes:  u64,
		upload_ring_total_bytes: u64,
		upload_ring_peak_bytes:  u64,
		gpu_culling:             bool,
		morton:                  bool,
		morton_warp:             bool,
		async_compute:           bool,
		descriptor_backend:      u32,
		vsync_mode:              u32,
		frame_rate_limit:        u32,
		// Frame budget the scheduler derives from the cap / vsync, so a
		// diagnostics file states the target the over-budget warning used.
		target_frame_ms:         f32,
		shadow_pcf_taps:         u32,
		shadow_cascades:         u32,
		shadow_texel_world:      f32,
		shadow_pcss_taps:         u32,
		// Last shadow record's caster-map update counters (static vs dynamic
		// cascade layers, plus cascades skipped that frame).
		shadow_static_updates:   u32,
		shadow_dynamic_updates:  u32,
		shadow_skipped_cascades: u32,
		specular_aa:             bool,
		// Resolved architecture profile; pairs with `descriptor_backend` so a
		// diagnostics file states the classified hardware and backend in use.
		profile:                 Gpu_Profile,
	},
	// Baseline / regression thresholds: read from bf_gpu_baseline.txt
	// (BF_GPU_BASELINE) or written by a reference run (BF_GPU_BASELINE_WRITE=1).
	baseline: struct {
		configured:    bool,
		write_mode:    bool,
		valid:         bool,
		regressed:     bool,
		threshold_pct: f32,
		frame_ms:      f32,
		frame_ms_pct:  f32,
		draw_calls:    f32,
		draw_calls_pct:f32,
		gpu_mb:        f32,
		gpu_mb_pct:    f32,
		upload_mb:     f32,
		upload_mb_pct: f32,
		record_ms:     f32,
		record_ms_pct: f32,
		gpu_wait_ms:   f32,
		gpu_wait_ms_pct:f32,
	},
	// Per-arena snapshot, one entry per GPU_Resource_Class; `arena_count` is the
	// number of currently-initialised arenas.
	arenas:      [int(GPU_Resource_Class.COUNT)]GPU_Arena_Stats,
	arena_count: u32,
	// Set by renderer_diagnostics_init / cleared by shutdown.
	initialized: bool,
	// Diagnostic wall-clock anchors for the per-frame ring closure.
	wall_clock_anchor_ns: i64,
	frames_completion_anchor_ns: i64,
	// The frame index the closure is for; the extraction and present steps both
	// use it so frame_context_advance cannot shift the destination.
	frames_completion_frame_id: u64,
}

// diag_lock / diag_unlock are the canonical entry/exit points.
@(private)
diag_lock :: proc() { sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex) }
@(private)
diag_unlock :: proc() { sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex) }


// Vulkan_Diagnostics_State is the backend-private side of the diagnostics. Lives
// in BF_GPU, never escapes the package. Tests that touch it simulate a no-Vulkan
// device.
Vulkan_Diagnostics_State :: struct {
	query_pool:          rawptr, // opaque vk.QueryPool
	query_pool_valid:    bool,
	timestamp_period_ns: f32,
	debug_utils_supported:bool,
	validation_enabled:  bool,
	debug_messenger:     rawptr, // opaque vk.DebugUtilsMessengerEXT
	initialized:         bool,
}

// renderer_diagnostics_init records the wall clock anchor and arms the
// accumulators, then writes an initial empty snapshot so the file exists even
// if a crash prevents the periodic dump.
renderer_diagnostics_init :: proc() {
	if BF_GPU_STATE.diagnostics.initialized do return
	BF_GPU_STATE.diagnostics.initialized = true
	BF_GPU_STATE.diagnostics.wall_clock_anchor_ns = time.time_to_unix_nano(time.now())
	BF_GPU_STATE.diagnostics.frames.in_flight = u32(MAX_FRAMES_IN_FLIGHT)
	BF_GPU_STATE.diagnostics.frames.completion_value = 0
	BF_GPU_STATE.diagnostics.frames.oldest_uncompleted_value = 0
	log.info("[BF_GPU] Renderer diagnostics initialised")
	diag_dump_to_file()
}

// renderer_diagnostics_shutdown zeros the aggregate counters. The Vulkan-side
// state is released by vulkan_diag_shutdown before this runs.
renderer_diagnostics_shutdown :: proc() {
	if !BF_GPU_STATE.diagnostics.initialized do return
	BF_GPU_STATE.diagnostics = {}
	BF_GPU_STATE.diagnostics.frames.in_flight = u32(MAX_FRAMES_IN_FLIGHT)
	log.info("[BF_GPU] Renderer diagnostics shut down")
}

// renderer_diagnostics returns a read-only pointer to the rolling snapshot.
// Production callers should copy the struct out before reading fields.
renderer_diagnostics :: proc() -> ^Renderer_Diagnostics {
	return &BF_GPU_STATE.diagnostics
}

// diag_begin_frame marks the wall-clock start of a logical frame.
diag_begin_frame :: proc() -> i64 {
	return time.time_to_unix_nano(time.now())
}

// diag_finish_stage records the end time of a named CPU stage and rolls the
// delta into the matching Stage_Timing ring slot.
diag_finish_stage :: proc(stage: ^Stage_Timing, frame_index: u64, begin_ns: i64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if stage == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	end_ns := time.time_to_unix_nano(time.now())
	delta := u64(end_ns - begin_ns)
	if delta < 0 do delta = 0

	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	stage.ns[ring_index] = delta
	stage.index  = ring_index
	if u64(stage.filled) < frame_index + 1 {
		stage.filled = min(u32(frame_index + 1), u32(DIAG_FRAME_HISTORY))
	}
}

// diag_record_post_state snapshots the active post-chain settings. The
// exposure value is the CPU-resolved multiplier (0 for auto mode).
diag_record_post_state :: proc(settings: Post_Settings, exposure: f32) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	diag_lock()
	defer diag_unlock()
	BF_GPU_STATE.diagnostics.post = {
		exposure_mode = u32(settings.exposure_mode),
		exposure      = exposure,
		tonemap       = u32(settings.tonemap),
		bloom         = settings.bloom,
		ao_mode       = u32(settings.ao_mode),
		aa            = u32(settings.aa),
	}
	rtao := rtao_state()
	rtao_models: u32 = 0
	if rtao.models != nil do rtao_models = u32(len(rtao.models))
	BF_GPU_STATE.diagnostics.rt = {
		ray_tracing      = BF_GPU_STATE.vulkan.ray_tracing_available,
		opacity_micromap = BF_GPU_STATE.vulkan.opacity_micromap_available,
		rtao_available   = rtao.available,
		rtao_active      = rtao.available && rtao.last_frame_active,
		models           = rtao_models,
		blas_count       = rtao.blas_count,
		blas_bytes       = rtao.blas_bytes,
		tlas_instances   = rtao.tlas_instances,
		tlas_capacity    = rtao.tlas_capacity,
		tlas_bytes       = u64(rtao.tlas_bytes),
		tlas_builds      = rtao.tlas_builds,
		lod_instances    = rtao.tlas_lod_instances,
	}
}
// diag_record_scalar writes a scalar (visible count, indirect count, upload
// bytes, ...) into the Stage_Timing ring as its payload.
diag_record_scalar :: proc(stage: ^Stage_Timing, frame_index: u64, value: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if stage == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	stage.ns[ring_index] = value
	stage.index = ring_index
	if u64(stage.filled) < frame_index + 1 {
		stage.filled = min(u32(frame_index + 1), u32(DIAG_FRAME_HISTORY))
	}
}

// diag_record_terrain stores the latest terrain build/upload cost and chunk count.
diag_record_terrain :: proc(frame_index: u64, build_ns, upload_ns: u64, chunk_count: u32) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	diag_record_scalar(&d.terrain.build_ns, frame_index, build_ns)
	diag_record_scalar(&d.terrain.upload_ns, frame_index, upload_ns)
	diag_record_scalar(&d.terrain.chunks, frame_index, u64(chunk_count))
}

// diag_take_gpu_wait_ns records how long the host blocked on the graphics
// timeline before reusing a frame slot (GPU-bound vs CPU-bound framing).
diag_take_gpu_wait_ns :: proc(frame_index: u64, wait_ns: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	BF_GPU_STATE.diagnostics.cpu.gpu_wait.ns[ring_index] = wait_ns
	BF_GPU_STATE.diagnostics.cpu.gpu_wait.index = ring_index
	if u64(BF_GPU_STATE.diagnostics.cpu.gpu_wait.filled) < frame_index + 1 {
		BF_GPU_STATE.diagnostics.cpu.gpu_wait.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
}

// diag_record_frame_split folds the render-submit CPU split into the cpu
// rings: acquire, pass recording, command-buffer end, queue submit, present.
// Slot wait is recorded separately by diag_take_gpu_wait_ns.
diag_record_frame_split :: proc(
	frame_index: u64,
	acquire_ns, record_ns, end_cmd_ns, queue_submit_ns, present_ns: u64,
) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	diag_record_scalar(&d.cpu.acquire,      frame_index, acquire_ns)
	diag_record_scalar(&d.cpu.record,       frame_index, record_ns)
	diag_record_scalar(&d.cpu.end_cmd,      frame_index, end_cmd_ns)
	diag_record_scalar(&d.cpu.queue_submit, frame_index, queue_submit_ns)
	diag_record_scalar(&d.cpu.present,      frame_index, present_ns)
}

// diag_record_record_passes snapshots the recorder's pass count and per-pass
// CPU record times. Called on the record thread after the frame is recorded.
diag_record_record_passes :: proc(recorder: ^Frame_Recorder) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if recorder == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	n := min(recorder.pass_count, FRAME_RECORDER_MAX_PASSES)
	d.record_passes.count = u32(n)
	for i in 0 ..< n {
		pass := &recorder.passes[i]
		d.record_passes.passes[i] = Record_Pass_Timing{name = pass.name, ns = pass.record_ns}
	}
}

// LAST_PRESENTED_FRAME_NS caches the most recent real (submitted/presented)
// frame duration so skipped frames can carry it forward.
@(private)
LAST_PRESENTED_FRAME_NS: u64

// diag_record_frame_finish writes the end-of-frame wall time into
// cpu.total_frame.
diag_record_frame_finish :: proc(frame_index: u64, begin_ns: i64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.total_frame, frame_index, begin_ns)
	idx := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	LAST_PRESENTED_FRAME_NS = BF_GPU_STATE.diagnostics.cpu.total_frame.ns[idx]
}

// diag_record_frame_skipped records a skipped frame without poisoning the
// throughput ring. A skipped frame did no GPU work, so timing it yields a
// near-zero total and an fps spike; carrying the last real frame keeps the
// latest value and the p50 window representative.
diag_record_frame_skipped :: proc(frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	stage := &BF_GPU_STATE.diagnostics.cpu.total_frame
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	stage.ns[ring_index] = LAST_PRESENTED_FRAME_NS
	stage.index = ring_index
	if u64(stage.filled) < frame_index + 1 {
		stage.filled = min(u32(frame_index + 1), u32(DIAG_FRAME_HISTORY))
	}
}

// diag_record_extraction folds the Extraction_Stats into the visible-count and
// scene-cost rings.
diag_record_extraction :: proc(frame_index: u64, stats: ^Extraction_Stats) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if stats == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	diag_record_scalar(&d.visible.chunks,           frame_index, u64(stats.chunks_visited))
	diag_record_scalar(&d.visible.models,           frame_index, u64(stats.entities_visited))
	diag_record_scalar(&d.visible.pending_assets,   frame_index, u64(stats.pending_assets))

	// Change-set shape and sub-stage cost. A frame with all three sets empty is
	// the steady state; the draw-group cache only skips work on those.
	is_static := stats.instances_added == 0 && stats.instances_updated == 0 &&
		stats.instances_removed == 0
	diag_record_scalar(&d.scene_cost.added,        frame_index, u64(stats.instances_added))
	diag_record_scalar(&d.scene_cost.updated,      frame_index, u64(stats.instances_updated))
	diag_record_scalar(&d.scene_cost.removed,      frame_index, u64(stats.instances_removed))
	diag_record_scalar(&d.scene_cost.unchanged,    frame_index, u64(stats.instances_unchanged))
	diag_record_scalar(&d.scene_cost.chunks_skipped, frame_index, u64(stats.chunks_skipped))
	diag_record_scalar(&d.scene_cost.static_frame, frame_index, u64(is_static ? 1 : 0))
	diag_record_scalar(&d.cpu.scene_chunk_walk,     frame_index, stats.chunk_walk_ns)
	diag_record_scalar(&d.cpu.scene_entity_extract, frame_index, stats.entity_extract_ns)
	diag_record_scalar(&d.cpu.scene_sweep,          frame_index, stats.sweep_ns)
}

// diag_record_gpu_scene mirrors the per-frame counts published on GPU_Scene.
diag_record_gpu_scene :: proc(frame_index: u64, gpu: ^GPU_Scene) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if gpu == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	diag_record_scalar(&d.visible.meshes,         frame_index, u64(gpu.frame_all_transforms))
	morton_clusters: u32 = 0
	if vulkan_morton_active() do morton_clusters = vulkan_morton_cluster_count()
	diag_record_scalar(&d.visible.morton_clusters, frame_index, u64(morton_clusters))
	diag_record_scalar(&d.visible.morton_chunks,   frame_index,
		u64((morton_clusters + MORTON_CHUNK_SIZE - 1) / MORTON_CHUNK_SIZE))
	diag_record_scalar(&d.indirect.traditional_cmds,frame_index, u64(gpu.frame_traditional_cmd_count))
	diag_record_scalar(&d.indirect.meshlet_cmds,    frame_index, u64(gpu.frame_meshlet_cmd_count))
	diag_record_scalar(&d.indirect.total_cmds,      frame_index, u64(gpu.frame_indirect_cmd_count))
	diag_record_scalar(&d.indirect.draw_calls,      frame_index, u64(gpu_scene_draw_call_count(gpu)))
	diag_record_scalar(&d.indirect.compact_groups,  frame_index, u64(gpu.frame_draw_group_count))
	diag_record_scalar(&d.indirect.compact_instances, frame_index, u64(gpu.frame_draw_group_instance_slots))
	diag_record_scalar(&d.indirect.mapped_instances, frame_index, u64(gpu.frame_instance_group_count))
	diag_record_scalar(&d.indirect.compact_batches, frame_index, u64(gpu.frame_draw_batch_count))
	compact_draws, compact_valid := vulkan_compact_count_latest()
	if !compact_valid do compact_draws = 0
	diag_record_scalar(&d.indirect.compact_draws, frame_index, u64(compact_draws))
	diag_record_scalar(&d.indirect.overflowed_groups, frame_index, 0)

	// Forward+ lights. The scene counts are host-side; the tile totals come from
	// the GPU light culling counters sampled above.
	diag_record_scalar(&d.lights.directional, frame_index, u64(gpu.frame_direction_light_count))
	diag_record_scalar(&d.lights.point,       frame_index, u64(gpu.frame_point_light_count))
	diag_record_scalar(&d.lights.spot,        frame_index, u64(gpu.frame_spot_light_count))
	light_stats := &gpu.frame_light_culling
	diag_record_scalar(&d.lights.tile_count,         frame_index, u64(light_stats.tile_count))
	diag_record_scalar(&d.lights.point_refs,         frame_index, u64(light_stats.point_admitted))
	diag_record_scalar(&d.lights.spot_refs,          frame_index, u64(light_stats.spot_admitted))
	diag_record_scalar(&d.lights.point_max_per_tile, frame_index, u64(light_stats.max_point_per_tile))
	diag_record_scalar(&d.lights.spot_max_per_tile,  frame_index, u64(light_stats.max_spot_per_tile))
	diag_record_scalar(&d.lights.point_overflow,     frame_index, u64(light_stats.point_overflow))
	diag_record_scalar(&d.lights.spot_overflow,      frame_index, u64(light_stats.spot_overflow))
	diag_record_scalar(&d.lights.tile_light_overflow, frame_index, u64(light_stats.tile_light_overflow))
	diag_record_scalar(&d.lights.path, frame_index, u64(light_stats.path))
	// Hierarchical culling counters: one candidate / culled pair per level.
	stats := &gpu.frame_culling
	diag_record_scalar(&d.culling.chunk_candidates,    frame_index, u64(stats.chunk_candidates))
	diag_record_scalar(&d.culling.chunk_culled,        frame_index, u64(stats.chunk_culled))
	diag_record_scalar(&d.culling.chunk_visible,       frame_index, u64(stats.chunk_visible))
	diag_record_scalar(&d.culling.chunk_hiz_culled,    frame_index, u64(stats.chunk_hiz_culled))
	diag_record_scalar(&d.culling.model_candidates,    frame_index, u64(stats.model_candidates))
	diag_record_scalar(&d.culling.model_culled,        frame_index, u64(stats.model_culled))
	diag_record_scalar(&d.culling.model_visible,       frame_index, u64(stats.model_visible))
	diag_record_scalar(&d.culling.model_hiz_culled,    frame_index, u64(stats.model_hiz_culled))
	diag_record_scalar(&d.culling.mesh_candidates,     frame_index, u64(stats.mesh_candidates))
	diag_record_scalar(&d.culling.mesh_culled,         frame_index, u64(stats.mesh_culled))
	diag_record_scalar(&d.culling.mesh_visible,        frame_index, u64(stats.mesh_visible))
	diag_record_scalar(&d.culling.mesh_hiz_culled,     frame_index, u64(stats.mesh_hiz_culled))
	diag_record_scalar(&d.culling.meshlet_candidates,  frame_index, u64(stats.meshlet_candidates))
	diag_record_scalar(&d.culling.meshlet_culled,      frame_index, u64(stats.meshlet_culled))
	diag_record_scalar(&d.culling.meshlet_hiz_culled,  frame_index, u64(stats.meshlet_hiz_culled))
	diag_record_scalar(&d.culling.terrain_candidates,  frame_index, u64(stats.terrain_candidates))
	diag_record_scalar(&d.culling.terrain_culled,      frame_index, u64(stats.terrain_culled))
	diag_record_scalar(&d.culling.terrain_visible,     frame_index, u64(stats.terrain_visible))
	diag_record_scalar(&d.culling.terrain_hiz_culled,  frame_index, u64(stats.terrain_hiz_culled))
	bridge := &gpu.cpu_bridge_stats
	diag_record_scalar(&d.cpu_bridge.chunk_visible,    frame_index, u64(bridge.chunks_visible))
	diag_record_scalar(&d.cpu_bridge.chunk_culled,     frame_index, u64(bridge.chunks_culled))
	diag_record_scalar(&d.cpu_bridge.instance_visible, frame_index, u64(bridge.instances_visible))
	diag_record_scalar(&d.cpu_bridge.instance_culled,  frame_index, u64(bridge.instances_culled))
	diag_record_scalar(&d.cpu_bridge.mesh_visible,     frame_index, u64(bridge.meshes_visible))
	diag_record_scalar(&d.cpu_bridge.mesh_culled,      frame_index, u64(bridge.meshes_culled))
	diag_record_scalar(&d.cpu_bridge.cache_hit,        frame_index, u64(bridge.cached ? 1 : 0))
	for bucket in 0 ..< LOD_BUCKET_COUNT {
		diag_record_scalar(&d.lod.selected[bucket], frame_index, u64(stats.lod_selected[bucket]))
	}

	d.debug.hiz_mip_count = vulkan_hiz_mip_count()
	d.debug.hiz_camera_cuts = vulkan_hiz_camera_cut_count()
	d.debug.hiz_camera_cut_last = vulkan_hiz_last_camera_cut()
	d.debug.temporal_cull = renderer_temporal_cull_valid()
	d.debug.descriptor_backend = u32(vulkan_descriptor_backend())
	d.debug.acquire_skips = vulkan_acquire_skip_count()
	d.debug.swapchain_recreates = vulkan_swapchain_recreate_count()

	// Scene-update cost split (nanoseconds).
	diag_record_scalar(&d.cpu.draw_group_build,        frame_index, gpu.frame_draw_group_build_ns)
	diag_record_scalar(&d.scene_cost.slot_update_ns,   frame_index, gpu.frame_slot_update_ns)
	diag_record_scalar(&d.scene_cost.counts_ns,        frame_index, gpu.frame_counts_ns)
	diag_record_scalar(&d.scene_cost.culling_ns,       frame_index, gpu.frame_culling_stats_ns)
	diag_record_scalar(&d.scene_cost.bridge_ns,        frame_index, gpu.frame_bridge_ns)
	diag_record_scalar(&d.scene_cost.draw_groups_cached, frame_index,
		u64(gpu.frame_draw_groups_cached ? 1 : 0))
}

// diag_record_pipeline_audit snapshots the pipeline / state audit and the
// tuning configuration. `store` may be nil (tests / pre-init).
diag_record_pipeline_audit :: proc(scene: ^Render_Scene, gpu: ^GPU_Scene, store: ^GPU_Resource_Store) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics

	stats := vulkan_pipeline_audit_stats()
	p := &d.pipelines
	p.active          = stats.active
	p.active_graphics = stats.active_graphics
	p.active_compute  = stats.active_compute
	p.graphics_built  = stats.graphics_built
	p.compute_built   = stats.compute_built
	p.cache_hits      = stats.cache_hits
	p.cache_misses    = stats.cache_misses
	p.destroyed       = stats.destroyed
	p.raster_combinations = stats.raster_combinations
	p.shader_variants     = stats.shader_variants

	p.state_keys = 0
	if gpu != nil {
		for count in gpu.bucket_counts {
			if count > 0 do p.state_keys += 1
		}
	}

	p.materials = 0
	if store != nil && len(store.materials) > 1 {
		p.materials = u32(len(store.materials) - 1)
	}
	p.materials_per_graphics_pipeline = 0
	if p.active_graphics > 0 {
		p.materials_per_graphics_pipeline = f32(p.materials) / f32(p.active_graphics)
	}

	o := &d.ownership
	o^ = {}
	if scene != nil {
		o.render_slots      = u32(len(scene.instances))
		o.live_instances    = scene.live_count
		o.static_instances  = scene.static_count
		o.pending_instances = scene.pending_asset_count
	}
	if store != nil {
		if len(store.models) > 1    do o.gpu_models    = u32(len(store.models) - 1)
		if len(store.meshes) > 1    do o.gpu_meshes    = u32(len(store.meshes) - 1)
		if len(store.materials) > 1 do o.gpu_materials = u32(len(store.materials) - 1)
		if len(store.textures) > 1  do o.gpu_textures  = u32(len(store.textures) - 1)
	}

	ring := vulkan_upload_ring_stats()
	t := &d.tuning
	t.tile_size               = FORWARD_PLUS_TILE_SIZE
	t.cluster_slices          = FORWARD_PLUS_CLUSTER_SLICES
	t.point_list_factor       = FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR
	t.spot_list_factor        = FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR
	t.hiz_mips                = vulkan_hiz_mip_count()
	t.frames_in_flight        = u32(MAX_FRAMES_IN_FLIGHT)
	t.upload_ring_slot_bytes  = ring.slot_size
	t.upload_ring_total_bytes = ring.total_size
	t.upload_ring_peak_bytes  = ring.max_slot_used
	t.gpu_culling             = gpu != nil && !gpu.cpu_visibility
	t.morton                  = vulkan_morton_active()
	t.morton_warp             = vulkan_morton_warp_active()
	t.async_compute           = vulkan_async_compute_active()
	t.descriptor_backend      = u32(vulkan_descriptor_backend())
	t.profile                 = vulkan_gpu_profile()
	t.target_frame_ms         = 1000.0 / 60.0
	if gpu != nil {
		if gpu.settings.frame_rate_limit > 0 {
			t.target_frame_ms = 1000.0 / f32(gpu.settings.frame_rate_limit)
		}
		t.vsync_mode        = u32(gpu.settings.vsync)
		t.frame_rate_limit  = gpu.settings.frame_rate_limit
		t.shadow_pcf_taps   = shadow_shader_pcf_taps()
		t.shadow_pcss_taps  = shadow_pcss_taps_for_quality(t.shadow_pcf_taps, gpu_low_tier())
		if VULKAN_SHADOW_STATE.initialized {
			t.shadow_cascades         = VULKAN_SHADOW_STATE.cascade_count
			t.shadow_texel_world      = VULKAN_SHADOW_STATE.texel_worlds[0]
			t.shadow_static_updates   = VULKAN_SHADOW_STATE.diag_static_updates
			t.shadow_dynamic_updates  = VULKAN_SHADOW_STATE.diag_dynamic_updates
			t.shadow_skipped_cascades = VULKAN_SHADOW_STATE.diag_skipped_cascades
		}
		t.specular_aa       = gpu.settings.specular_antialiasing
	}
}

// diag_record_scene_memory snapshots the resident byte count of the CPU
// Render_Scene + GPU_Scene mirror and stashes the latest GPU pool breakdown.
diag_record_scene_memory :: proc(frame_index: u64, scene: ^Render_Scene, gpu: ^GPU_Scene) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if scene == nil || gpu == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics

	rbytes := total_render_pool_bytes(render_scene_byte_count(scene))
	gbytes := Total(gpu_scene_byte_count(gpu))

	diag_record_scalar(&d.scene_memory.render_bytes, frame_index, u64(rbytes))
	diag_record_scalar(&d.scene_memory.gpu_bytes,    frame_index, u64(gbytes))
	d.scene_memory.gpu_pools = gpu_scene_byte_count(gpu)
}

// diag_record_upload_bandwidth_with_kind is the attributed entry point: it
// accumulates into the per-frame ring, the lifetime by_kind bytes counter and
// the per-kind ring. No-op when bytes == 0.
diag_record_upload_bandwidth_with_kind :: proc(kind: Upload_Kind, frame_index: u64, bytes: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if bytes == 0 do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	d.upload.bytes_submitted.ns[ring_index] += bytes
	d.upload.bytes_submitted.index = ring_index
	if u64(d.upload.bytes_submitted.filled) < frame_index + 1 {
		d.upload.bytes_submitted.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
	// Per-kind lifetime.
	ks := &d.upload.by_kind[int(kind)]
	ks.bytes_lifetime += bytes
	ks.bytes_per_frame.ns[ring_index] += bytes
	ks.bytes_per_frame.index = ring_index
	if u64(ks.bytes_per_frame.filled) < frame_index + 1 {
		ks.bytes_per_frame.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
}

// diag_record_upload_count_with_kind tracks per-kind upload call counts
// (lifetime + per-frame).
diag_record_upload_count_with_kind :: proc(kind: Upload_Kind, frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	d.upload.uploads.ns[ring_index] += 1
	d.upload.uploads.index = ring_index
	if u64(d.upload.uploads.filled) < frame_index + 1 {
		d.upload.uploads.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
	ks := &d.upload.by_kind[int(kind)]
	ks.count_lifetime += 1
	ks.count_per_frame.ns[ring_index] += 1
	ks.count_per_frame.index = ring_index
	if u64(ks.count_per_frame.filled) < frame_index + 1 {
		ks.count_per_frame.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
}

// diag_record_asset_buffer_created_with_kind bumps the per-frame asset-buffer
// ring and the per-kind lifetime count.
diag_record_asset_buffer_created_with_kind :: proc(kind: Upload_Kind, frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	d.upload.asset_buffers.ns[ring_index] += 1
	d.upload.asset_buffers.index = ring_index
	if u64(d.upload.asset_buffers.filled) < frame_index + 1 {
		d.upload.asset_buffers.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
	// The asset-buffer creation count goes to the per-kind lifetime; the bytes
	// go via diag_record_upload_bandwidth_with_kind on the actual upload.
	ks := &d.upload.by_kind[int(kind)]
	ks.count_lifetime += 1
}

// diag_record_image_created / destroyed accumulate per-frame image churn and
// keep the lifetime image counter in gpu_memory.
diag_record_image_created :: proc(frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	d.upload.images_created.ns[ring_index] += 1
	d.upload.images_created.index = ring_index
	if u64(d.upload.images_created.filled) < frame_index + 1 {
		d.upload.images_created.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
	d.gpu_memory.image_count += 1
}
diag_record_image_destroyed :: proc(frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))
	d.upload.images_destroyed.ns[ring_index] += 1
	d.upload.images_destroyed.index = ring_index
	if u64(d.upload.images_destroyed.filled) < frame_index + 1 {
		d.upload.images_destroyed.filled = min(
			u32(frame_index + 1),
			u32(DIAG_FRAME_HISTORY),
		)
	}
	if d.gpu_memory.image_count > 0 {
		d.gpu_memory.image_count -= 1
	}
}

// diag_record_sampler_created / destroyed mirror the image hooks for VkSampler.
diag_record_sampler_created :: proc() {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	BF_GPU_STATE.diagnostics.gpu_memory.sampler_count += 1
}
diag_record_sampler_destroyed :: proc() {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	if d.gpu_memory.sampler_count > 0 {
		d.gpu_memory.sampler_count -= 1
	}
}

// diag_inc_asset_created bumps a lifetime asset-creation counter.
diag_inc_asset_created :: proc(kind: Asset_Creation_Kind) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	switch kind {
	case .Model:     d.asset.models_created += 1
	case .Mesh:      d.asset.meshes_created += 1
	case .Material:  d.asset.materials_created += 1
	case .Texture:   d.asset.textures_created += 1
	case .Pending:   d.asset.pending_retries += 1
	}
}

// GPU memory telemetry (VMA + VK_EXT_memory_budget).

DIAG_MEMORY_SAMPLE_PERIOD :: u64(30) // frames between heap-budget queries (VMA stats walk every allocation)
DIAG_DEFRAG_PERIOD          :: u64(600) // frames between VMA defragmentation passes

// diag_classify_heap picks the Heap_Bucket for a heap flag set. Only
// DEVICE_LOCAL is exposed at the heap level.
@(private)
diag_classify_heap :: proc(flags: vk.MemoryHeapFlags) -> Heap_Bucket {
	if .DEVICE_LOCAL in flags do return .Device_Local
	return .Other
}

// diag_classify_memory_type picks the Memory_Type_Bucket for a
// memory-property flag set. The LAZILY_ALLOCATED + DEVICE_LOCAL and UMA
// combos are checked before the bare buckets.
@(private)
diag_classify_memory_type :: proc(props: vk.MemoryPropertyFlags) -> Memory_Type_Bucket {
	has_dev := .DEVICE_LOCAL in props
	has_vis := .HOST_VISIBLE in props
	has_ca  := .HOST_COHERENT in props
	has_laz := .LAZILY_ALLOCATED in props
	switch {
	case has_dev && has_vis && has_ca: return .UMA
	case has_dev && has_laz:           return .Lazy_Allocated
	case has_vis:                      return .Host_Visible
	case has_dev:                      return .Device_Local
	case:                              return .Other
	}
}

// diag_kind_from_usage derives an Upload_Kind from the Gpu_Buffer_Usage
// flags passed to create_asset_buffer.
diag_kind_from_usage :: proc(usage: Gpu_Buffer_Usage) -> Upload_Kind {
	if .Vertex_Buffer in usage do return .Asset_Vertex
	if .Index_Buffer   in usage do return .Asset_Index
	return .Asset_Other
}

// diag_update_memory_snapshot queries VMA for heap budgets and fills the
// per-heap-bucket and suballocator stats. Cheap but does a Vulkan call, so the
// caller throttles it via DIAG_MEMORY_SAMPLE_PERIOD.
diag_update_memory_snapshot :: proc() {
	if !BF_GPU_STATE.diagnostics.initialized do return
	allocator := diag_vma_allocator()
	if allocator == nil do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)

	mem_props: vk.PhysicalDeviceMemoryProperties2
	mem_props.sType = .PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
	mem_props.pNext = nil
	heap_budget_props: vk.PhysicalDeviceMemoryBudgetPropertiesEXT
	heap_budget_props.sType = .PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
	heap_budget_props.pNext = nil
	mem_props.pNext = &heap_budget_props
	physical_device := diag_vma_physical_device()
	if physical_device == nil do return
	vk.GetPhysicalDeviceMemoryProperties2(physical_device, &mem_props)

	// VMA also exposes a stats query; combine the two so the log shows
	// device-level budget + VMA-allocator-level ownership.
	stats: vma.TotalStatistics
	vma.CalculateStatistics(allocator, &stats)

	d := &BF_GPU_STATE.diagnostics
	// Zero the per-bucket counters before re-aggregation so a bucket that went
	// empty keeps no stale used/budget.
	for i in 0..<int(Heap_Bucket.COUNT)         do d.gpu_memory.heaps[i] = {}
	for i in 0..<int(Memory_Type_Bucket.COUNT)  do d.gpu_memory.memory_types[i] = {}

	// Per-heap aggregation: each heap's budget + usage goes to its bucket.
	#no_bounds_check for i in 0 ..< int(mem_props.memoryProperties.memoryHeapCount) {
		heap := &mem_props.memoryProperties.memoryHeaps[i]
		bucket := diag_classify_heap(heap.flags)
		hs := &d.gpu_memory.heaps[int(bucket)]
		hs.used   += u64(heap_budget_props.heapUsage[i])
		hs.budget += u64(heap_budget_props.heapBudget[i])
	}

	// Per-memory-type aggregation. Allocation bytes come from VMA's per-type
	// stats; budget is the owning heap's full budget, deliberately
	// over-approximated across types so a pressured heap shows >= 100%.
	#no_bounds_check for i in 0 ..< int(mem_props.memoryProperties.memoryTypeCount) {
		mt   := &mem_props.memoryProperties.memoryTypes[i]
		bucket := diag_classify_memory_type(mt.propertyFlags)
		ms   := &d.gpu_memory.memory_types[int(bucket)]
		ts   := &stats.memoryType[i]
		ms.bytes            += u64(ts.statistics.allocationBytes)
		ms.allocation_count += ts.statistics.allocationCount
		ms.unused_bytes     += u64(ts.statistics.blockBytes - ts.statistics.allocationBytes)
		ms.unused_range_count += ts.unusedRangeCount
		ms.budget_bytes     += u64(heap_budget_props.heapBudget[mt.heapIndex])
	}

	// Backwards-compatible aggregate across every heap. `used` is the
	// driver-reported number, so it includes implicit objects VMA doesn't track.
	total_used, total_budget: u64
	for i in 0..<int(Heap_Bucket.COUNT) {
		total_used   += d.gpu_memory.heaps[i].used
		total_budget += d.gpu_memory.heaps[i].budget
	}
	d.gpu_memory.used_bytes   = total_used
	d.gpu_memory.budget_bytes = total_budget

	// VMA suballocator stats: the fragmentation signal (blockBytes -
	// allocationBytes) and the range counts that drive defrag cost.
	d.gpu_memory.allocation_count = u32(stats.total.statistics.allocationCount)
	d.gpu_memory.buffer_count     = u32(stats.total.statistics.blockCount)
	sub := &d.gpu_memory.suballocator
	sub.block_bytes            = u64(stats.total.statistics.blockBytes)
	sub.allocation_bytes       = u64(stats.total.statistics.allocationBytes)
	sub.unused_bytes           = sub.block_bytes - sub.allocation_bytes
	sub.unused_range_count     = stats.total.unusedRangeCount
	sub.unused_range_bytes_max = u64(stats.total.unusedRangeSizeMax)
	sub.allocation_bytes_min   = u64(stats.total.allocationSizeMin)
	sub.allocation_bytes_max   = u64(stats.total.allocationSizeMax)
}

// diag_vma_allocator / diag_vma_physical_device reach BF_GPU_STATE.vulkan through
// shims defined in Vulkan.odin (avoids a circular VMA import).
@(private)
diag_vma_allocator: proc() -> vma.Allocator = allocator_accessor
@(private)
diag_vma_physical_device: proc() -> vk.PhysicalDevice = physical_device_accessor

// diag_maybe_tick triggers the slow-path telemetry + defragmentation passes on
// their own periods. Called once per frame from vulkan_frame.
diag_maybe_tick :: proc(frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if (frame_index % DIAG_MEMORY_SAMPLE_PERIOD) == 0 {
		diag_update_memory_snapshot()
	}
	if (frame_index % DIAG_DEFRAG_PERIOD) == 0 && frame_index > 0 {
		pre_unused, post_unused, stats, skipped := vulkan_run_vma_defragmentation()
		diag_defrag_telemetry(frame_index, pre_unused, post_unused, stats, skipped)
	}
	// Dump the log on the first renderer frame and on every
	// DIAG_LOG_DUMP_PERIOD boundary, so a quick smoke test sees real numbers.
	if frame_index == 1 ||
	   (frame_index > 0 && (frame_index % DIAG_LOG_DUMP_PERIOD) == 0) {
		diag_baseline_update()
		diag_dump_to_file()
	}
}

// diag_defrag_telemetry folds a defrag-pass result into the rolling counters.
// `pre_unused`/`post_unused` are allocated-but-unbound bytes; their delta is
// the fragmentation recovered.
@(private)
diag_defrag_telemetry :: proc(
	frame_index: u64,
	pre_unused, post_unused: u64,
	stats: vma.DefragmentationStats,
	skipped: bool,
) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	dt := &d.gpu_memory.defrag
	dt.last_run_frame         = frame_index
	dt.last_pre_unused_bytes  = pre_unused
	dt.last_post_unused_bytes = post_unused
	dt.last_allocations_moved = stats.allocationsMoved
	dt.last_bytes_moved       = u64(stats.bytesMoved)
	dt.last_device_blocks_freed = stats.deviceMemoryBlocksFreed
	dt.last_was_skipped       = skipped
	if skipped {
		dt.runs_skipped_total += 1
		return
	}
	dt.runs_total                += 1
	dt.bytes_recovered_total     += pre_unused - post_unused
	dt.allocations_moved_total   += u64(stats.allocationsMoved)
	dt.bytes_moved_total         += u64(stats.bytesMoved)
	dt.device_blocks_freed_total += u64(stats.deviceMemoryBlocksFreed)
}

// diag_record_timeline_values records the host-submitted and GPU-completed
// counters for every queue. `async_compute` reports whether the compute
// timeline carries the culling submission this session.
diag_record_timeline_values :: proc(
	graphics_submitted, graphics_completed, transfer_submitted, transfer_completed: u64,
	compute_submitted: u64 = 0,
	compute_completed: u64 = 0,
	async_compute: bool = false,
) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	d.frames.graphics_submitted_value = graphics_submitted
	d.frames.completion_value = graphics_completed
	d.frames.transfer_submitted_value = transfer_submitted
	d.frames.transfer_completion_value = transfer_completed
	d.frames.compute_submitted_value = compute_submitted
	d.frames.compute_completion_value = compute_completed
	d.frames.async_compute = async_compute
}

// On-disk telemetry log. diag_dump_to_file overwrites
// <exe_dir>/bf_gpu_diagnostics.txt on the DIAG_LOG_DUMP_PERIOD cadence; the
// file always carries the freshest snapshot, so no rotation is needed.

DIAG_LOG_DUMP_PERIOD    :: u64(60) // frames between log dumps (~1s @60Hz)
BF_GPU_DIAGNOSTICS_FILE :: "bf_gpu_diagnostics.txt"
BF_GPU_DIAGNOSTICS_JSON_FILE :: "bf_gpu_diagnostics.json"

// diag_env_flag probes a boolean env var once and caches it in `cached`
// (-1 = unprobed). Toggling requires a restart.
@(private)
diag_env_flag :: proc(name: string, cached: ^int) -> bool {
	if cached^ != -1 do return cached^ == 1
	v, ok := os.lookup_env_alloc(name, context.allocator)
	if !ok {
		cached^ = 0
		return false
	}
	defer delete(v, context.allocator)
	cached^ = (v == "1" || v == "true" || v == "TRUE" || v == "yes") ? 1 : 0
	return cached^ == 1
}

// diag_json_dump_enabled returns true when BF_GPU_DIAGNOSTICS_JSON is set.
diag_json_dump_enabled_cached: int = -1
@(private)
diag_json_dump_enabled :: proc() -> bool {
	return diag_env_flag("BF_GPU_DIAGNOSTICS_JSON", &diag_json_dump_enabled_cached)
}

// diag_brief_dump_enabled returns true when BF_GPU_DIAGNOSTICS_BRIEF is set:
// a terse dump for editor overlays (headline counters plus warning rows).
diag_brief_dump_enabled_cached: int = -1
@(private)
diag_brief_dump_enabled :: proc() -> bool {
	return diag_env_flag("BF_GPU_DIAGNOSTICS_BRIEF", &diag_brief_dump_enabled_cached)
}

// diag_write_jsonf writes a fmt format string with literal JSON punctuation.
// fmt.tprintf treats `{` / `}` as directives, so they are escaped to `{{` / `}}`.
// The escape buffer is heap-allocated because the []u8 -> string view may
// outlive the loop and the tracking allocator forbids freeing behind it.
@(private)
diag_write_jsonf :: proc(sb: ^strings.Builder, format: string, args: ..any) {
	buf := make([]u8, len(format) * 2 + 4, context.allocator)
	defer delete(buf)
	n := 0
	for r in format {
		if r == '{' || r == '}' {
			buf[n] = cast(u8)r
			n += 1
		}
		buf[n] = cast(u8)r
		n += 1
	}
	escaped := strings.clone(string(buf[:n]))
	defer delete(escaped)
	strings.write_string(sb, fmt.tprintf(escaped, ..args))
}

// renderer_diagnostics_json_string is the flat, machine-readable counterpart
// of renderer_diagnostics_string (BF_GPU_DIAGNOSTICS_JSON=1). Keys mirror the
// .txt section headings.
renderer_diagnostics_json_string :: proc(allocator := context.allocator) -> string {
	if !BF_GPU_STATE.diagnostics.initialized {
		// Fresh "{}" because callers `delete` the returned string.
		return strings.clone("{}", allocator)
	}
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	sb := strings.builder_make(allocator)
	defer strings.builder_destroy(&sb)
	wf :: diag_write_jsonf
	latest := latest_frame_index(d)
	wf(&sb, "{\"frame\":%d,", latest)
	wf(&sb, "\"debug\":{\"validation\":%d,\"label\":%d,\"timestamp_pool\":%d,\"hiz_mips\":%d,\"hiz_camera_cuts\":%d,\"hiz_cut_last\":%d,\"temporal_cull\":%d,\"descriptor_backend\":%d,\"acquire_skips\":%d,\"swapchain_recreates\":%d},",
		int(d.debug.validation_enabled), int(d.debug.label_capability), int(d.debug.timestamp_pool_ready),
		d.debug.hiz_mip_count, d.debug.hiz_camera_cuts, int(d.debug.hiz_camera_cut_last), int(d.debug.temporal_cull), d.debug.descriptor_backend,
		d.debug.acquire_skips, d.debug.swapchain_recreates)
	strings.write_string(&sb, "\"cpu\":")
	wf(&sb, "{\"extract_ns\":%d,\"walk_ns\":%d,\"entities_ns\":%d,\"sweep_ns\":%d,\"gpu_update_ns\":%d,\"draw_groups_ns\":%d,\"upload_ns\":%d,\"submit_ns\":%d,\"present_ns\":%d,\"total_ns\":%d,\"gpu_wait_ns\":%d,\"acquire_ns\":%d,\"record_ns\":%d,\"end_cmd_ns\":%d,\"queue_submit_ns\":%d,\"present_call_ns\":%d,\"record_passes\":%d},",
		val_at(d.cpu.scene_extract), val_at(d.cpu.scene_chunk_walk),
		val_at(d.cpu.scene_entity_extract), val_at(d.cpu.scene_sweep),
		val_at(d.cpu.gpu_scene_update), val_at(d.cpu.draw_group_build),
		val_at(d.cpu.upload), val_at(d.cpu.submit),
		val_at(d.cpu.frame_present), val_at(d.cpu.total_frame), val_at(d.cpu.gpu_wait),
		val_at(d.cpu.acquire), val_at(d.cpu.record), val_at(d.cpu.end_cmd),
		val_at(d.cpu.queue_submit), val_at(d.cpu.present), d.record_passes.count)
	strings.write_string(&sb, "\"scene_cost\":")
	sc := d.scene_cost
	wf(&sb, "{\"added\":%d,\"updated\":%d,\"removed\":%d,\"static\":%d,\"draw_groups_cached\":%d," +
		"\"unchanged\":%d,\"chunks_skipped\":%d,\"slot_update_ns\":%d,\"counts_ns\":%d,\"culling_ns\":%d,\"bridge_ns\":%d},",
		val_at(sc.added), val_at(sc.updated), val_at(sc.removed), val_at(sc.static_frame),
		val_at(sc.draw_groups_cached), val_at(sc.unchanged), val_at(sc.chunks_skipped),
		val_at(sc.slot_update_ns), val_at(sc.counts_ns), val_at(sc.culling_ns),
		val_at(sc.bridge_ns))
	strings.write_string(&sb, "\"gpu\":")
	wf(&sb, "{\"culling_ns\":%d,\"cull_ns\":%d,\"upload_ns\":%d,\"prepass_ns\":%d,\"hiz_ns\":%d,\"shadow_ns\":%d,\"traditional_ns\":%d,\"meshlet_ns\":%d,\"submit_ns\":%d,\"render_ns\":%d,\"present_ns\":%d,\"total_ns\":%d},",
		val_at(d.gpu.culling_ns), val_at(d.gpu.cull_ns), val_at(d.gpu.upload_ns), val_at(d.gpu.prepass_ns),
		val_at(d.gpu.hiz_ns), val_at(d.gpu.shadow_ns), val_at(d.gpu.traditional_ns),
		val_at(d.gpu.meshlet_ns), val_at(d.gpu.submit_ns), val_at(d.gpu.render_ns),
		val_at(d.gpu.present_ns), val_at(d.gpu.total_ns))
	strings.write_string(&sb, "\"visible\":")
	wf(&sb, "{\"chunks\":%d,\"models\":%d,\"meshes\":%d,\"pending_assets\":%d,\"morton_clusters\":%d,\"morton_chunks\":%d},",
		val_at(d.visible.chunks), val_at(d.visible.models), val_at(d.visible.meshes),
		val_at(d.visible.pending_assets), val_at(d.visible.morton_clusters), val_at(d.visible.morton_chunks))
	// Hierarchy candidate / culled counters plus the Hi-Z subset; terrain is the
	// GPU-culled heightfield level.
	strings.write_string(&sb, "\"culling\":")
	wf(&sb, "{\"chunk_candidates\":%d,\"chunk_culled\":%d,\"chunk_visible\":%d,\"chunk_hiz_culled\":%d," +
		"\"model_candidates\":%d,\"model_culled\":%d,\"model_visible\":%d,\"model_hiz_culled\":%d," +
		"\"mesh_candidates\":%d,\"mesh_culled\":%d,\"mesh_visible\":%d,\"mesh_hiz_culled\":%d," +
		"\"meshlet_candidates\":%d,\"meshlet_culled\":%d,\"meshlet_hiz_culled\":%d," +
		"\"terrain_candidates\":%d,\"terrain_culled\":%d,\"terrain_visible\":%d,\"terrain_hiz_culled\":%d},",
		val_at(d.culling.chunk_candidates), val_at(d.culling.chunk_culled),
		val_at(d.culling.chunk_visible), val_at(d.culling.chunk_hiz_culled),
		val_at(d.culling.model_candidates), val_at(d.culling.model_culled),
		val_at(d.culling.model_visible), val_at(d.culling.model_hiz_culled),
		val_at(d.culling.mesh_candidates), val_at(d.culling.mesh_culled),
		val_at(d.culling.mesh_visible), val_at(d.culling.mesh_hiz_culled),
		val_at(d.culling.meshlet_candidates), val_at(d.culling.meshlet_culled),
		val_at(d.culling.meshlet_hiz_culled),
		val_at(d.culling.terrain_candidates), val_at(d.culling.terrain_culled),
		val_at(d.culling.terrain_visible), val_at(d.culling.terrain_hiz_culled))
strings.write_string(&sb, "\"terrain\":")
wf(&sb, "{\"build_ns\":%d,\"upload_ns\":%d,\"chunks\":%d},",
	val_at(d.terrain.build_ns), val_at(d.terrain.upload_ns), val_at(d.terrain.chunks))
strings.write_string(&sb, "\"cpu_bridge\":")
	wf(&sb, "{\"chunk_visible\":%d,\"chunk_culled\":%d," +
		"\"instance_visible\":%d,\"instance_culled\":%d," +
		"\"mesh_visible\":%d,\"mesh_culled\":%d,\"cached\":%d},",
		val_at(d.cpu_bridge.chunk_visible), val_at(d.cpu_bridge.chunk_culled),
		val_at(d.cpu_bridge.instance_visible), val_at(d.cpu_bridge.instance_culled),
		val_at(d.cpu_bridge.mesh_visible), val_at(d.cpu_bridge.mesh_culled),
		val_at(d.cpu_bridge.cache_hit))
	strings.write_string(&sb, "\"lod\":")
	wf(&sb, "{\"selected\":[%d,%d,%d,%d]},",
		val_at(d.lod.selected[0]), val_at(d.lod.selected[1]),
		val_at(d.lod.selected[2]), val_at(d.lod.selected[3]))
	strings.write_string(&sb, "\"indirect\":")
	wf(&sb, "{\"traditional\":%d,\"meshlet\":%d,\"total\":%d,\"draw_calls\":%d," +
		"\"compact_groups\":%d,\"compact_instances\":%d,\"mapped_instances\":%d," +
		"\"compact_batches\":%d,\"compact_draws\":%d,\"overflowed_groups\":%d},",
		val_at(d.indirect.traditional_cmds), val_at(d.indirect.meshlet_cmds),
		val_at(d.indirect.total_cmds), val_at(d.indirect.draw_calls),
		val_at(d.indirect.compact_groups), val_at(d.indirect.compact_instances),
		val_at(d.indirect.mapped_instances), val_at(d.indirect.compact_batches),
		val_at(d.indirect.compact_draws), val_at(d.indirect.overflowed_groups))
	strings.write_string(&sb, "\"lights\":")
	wf(&sb, "{\"directional\":%d,\"point\":%d,\"spot\":%d,\"tiles\":%d," +
		"\"point_refs\":%d,\"spot_refs\":%d,\"point_max_per_tile\":%d,\"spot_max_per_tile\":%d," +
		"\"point_overflow\":%d,\"spot_overflow\":%d,\"tile_light_overflow\":%d,\"path\":%d},",
		val_at(d.lights.directional), val_at(d.lights.point), val_at(d.lights.spot),
		val_at(d.lights.tile_count), val_at(d.lights.point_refs), val_at(d.lights.spot_refs),
		val_at(d.lights.point_max_per_tile), val_at(d.lights.spot_max_per_tile),
		val_at(d.lights.point_overflow), val_at(d.lights.spot_overflow),
		val_at(d.lights.tile_light_overflow), val_at(d.lights.path))
	strings.write_string(&sb, "\"post\":")
	wf(&sb, "{\"exposure_mode\":%d,\"exposure\":%.4f,\"tonemap\":%d,\"bloom\":%d,\"ao_mode\":%d,\"aa\":%d},",
		d.post.exposure_mode, f64(d.post.exposure), d.post.tonemap,
		int(d.post.bloom), d.post.ao_mode, d.post.aa)
	strings.write_string(&sb, "\"rt\":")
	rt := d.rt
	wf(&sb, "{\"ray_tracing\":%d,\"opacity_micromap\":%d,\"rtao_available\":%d,\"rtao_active\":%d," +
		"\"models\":%d,\"blas_count\":%d,\"blas_bytes\":%d," +
		"\"tlas_instances\":%d,\"tlas_capacity\":%d,\"tlas_bytes\":%d,\"tlas_builds\":%d," +
		"\"lod_instances\":[%d,%d,%d,%d]},",
		int(rt.ray_tracing), int(rt.opacity_micromap), int(rt.rtao_available), int(rt.rtao_active),
		rt.models, rt.blas_count, rt.blas_bytes,
		rt.tlas_instances, rt.tlas_capacity, rt.tlas_bytes, rt.tlas_builds,
		rt.lod_instances[0], rt.lod_instances[1], rt.lod_instances[2], rt.lod_instances[3])
	strings.write_string(&sb, "\"pipelines\":")
	p := d.pipelines
	wf(&sb, "{\"active\":%d,\"graphics\":%d,\"compute\":%d,\"graphics_built\":%d,\"compute_built\":%d," +
		"\"cache_hits\":%d,\"cache_misses\":%d,\"destroyed\":%d,\"raster\":%d,\"variants\":%d," +
		"\"state_keys\":%d,\"materials\":%d,\"materials_per_graphics\":%.2f},",
		p.active, p.active_graphics, p.active_compute, p.graphics_built, p.compute_built,
		p.cache_hits, p.cache_misses, p.destroyed, p.raster_combinations, p.shader_variants,
		p.state_keys, p.materials, f64(p.materials_per_graphics_pipeline))
	strings.write_string(&sb, "\"ownership\":")
	o := d.ownership
	wf(&sb, "{\"render_slots\":%d,\"live\":%d,\"static\":%d,\"pending\":%d," +
		"\"gpu_models\":%d,\"gpu_meshes\":%d,\"gpu_materials\":%d,\"gpu_textures\":%d},",
		o.render_slots, o.live_instances, o.static_instances, o.pending_instances,
		o.gpu_models, o.gpu_meshes, o.gpu_materials, o.gpu_textures)
	strings.write_string(&sb, "\"tuning\":")
	t := d.tuning
	wf(&sb, "{\"tile\":%d,\"slices\":%d,\"point_factor\":%d,\"spot_factor\":%d,\"hiz_mips\":%d," +
		"\"frames\":%d,\"upload_ring_slot\":%d,\"upload_ring_total\":%d,\"upload_ring_peak\":%d," +
		"\"gpu_culling\":%v,\"morton\":%v,\"morton_warp\":%v,\"async_compute\":%v,\"descriptor_backend\":%d," +
		"\"vsync\":%d,\"frame_limit\":%d,\"target_ms\":%.3f,\"shadow_taps\":%d,\"shadow_cascades\":%d,\"shadow_texel\":%.3f,\"shadow_pcss_taps\":%d,\"shadow_static_updates\":%d,\"shadow_dynamic_updates\":%d,\"shadow_skipped_cascades\":%d,\"specular_aa\":%v},",
		t.tile_size, t.cluster_slices, t.point_list_factor, t.spot_list_factor, t.hiz_mips,
		t.frames_in_flight, t.upload_ring_slot_bytes, t.upload_ring_total_bytes, t.upload_ring_peak_bytes,
		t.gpu_culling, t.morton, t.morton_warp, t.async_compute, t.descriptor_backend,
		t.vsync_mode, t.frame_rate_limit, t.target_frame_ms, t.shadow_pcf_taps, t.shadow_cascades,
		t.shadow_texel_world, t.shadow_pcss_taps, t.shadow_static_updates, t.shadow_dynamic_updates,
		t.shadow_skipped_cascades, t.specular_aa)
	strings.write_string(&sb, "\"profile\":")
	pf := t.profile
	wf(&sb, "{\"vendor\":\"%s\",\"family\":\"%s\",\"discrete\":%d," +
		"\"descriptor_capable\":%d,\"descriptor_preferred\":%d,\"descriptor_active\":%d," +
		"\"big_shared_sort\":%d,\"async_preferred\":%d,\"workgroup\":%d,\"subgroup\":%d,\"shared_kib\":%d},",
		gpu_vendor_name(pf.vendor), gpu_family_name(pf.family), int(pf.discrete),
		int(pf.descriptor_buffer_capable), int(pf.prefer_descriptor_buffer),
		t.descriptor_backend, int(pf.prefer_big_shared_sort), int(pf.prefer_async_compute),
		pf.preferred_compute_workgroup, pf.subgroup_size,
		pf.max_compute_shared_memory / 1024)
	strings.write_string(&sb, "\"baseline\":")
	b := d.baseline
	wf(&sb, "{\"configured\":%v,\"write_mode\":%v,\"valid\":%v,\"regressed\":%v,\"threshold_pct\":%.2f," +
		"\"frame_ms\":%.4f,\"frame_ms_pct\":%.2f,\"draw_calls\":%.2f,\"draw_calls_pct\":%.2f," +
		"\"gpu_mb\":%.4f,\"gpu_mb_pct\":%.2f,\"upload_mb\":%.4f,\"upload_mb_pct\":%.2f," +
		"\"record_ms\":%.4f,\"record_ms_pct\":%.2f,\"gpu_wait_ms\":%.4f,\"gpu_wait_ms_pct\":%.2f},",
		b.configured, b.write_mode, b.valid, b.regressed, f64(b.threshold_pct),
		f64(b.frame_ms), f64(b.frame_ms_pct), f64(b.draw_calls), f64(b.draw_calls_pct),
		f64(b.gpu_mb), f64(b.gpu_mb_pct), f64(b.upload_mb), f64(b.upload_mb_pct),
		f64(b.record_ms), f64(b.record_ms_pct), f64(b.gpu_wait_ms), f64(b.gpu_wait_ms_pct))
	strings.write_string(&sb, "\"upload\":")
	wf(&sb, "{\"bytes\":%d,\"uploads\":%d,\"asset_buffers\":%d,\"by_domain\":{",
		val_at(d.upload.bytes_submitted), val_at(d.upload.uploads), val_at(d.upload.asset_buffers))
	domain_names := DIAG_SCENE_DOMAIN_NAMES
	for i in 0..<int(Scene_Domain.COUNT) {
		ds := d.upload.by_domain[i]
		if i > 0 do strings.write_string(&sb, ",")
		wf(&sb, "\"%s\":{\"bytes\":%d,\"copies\":%d,\"lifetime\":%d}",
			domain_names[i], ds.bytes, ds.copies, d.upload.domain_bytes_lifetime[i])
	}
	strings.write_string(&sb, "},\"by_kind\":{")
	upload_kind_names := DIAG_UPLOAD_KIND_NAMES
	for k in 0..<int(Upload_Kind.COUNT) {
		ks := d.upload.by_kind[k]
		if k > 0 do strings.write_string(&sb, ",")
		wf(&sb, "\"%s\":{\"bytes_lifetime\":%d,\"count_lifetime\":%d}",
			upload_kind_names[k], ks.bytes_lifetime, ks.count_lifetime)
	}
	strings.write_string(&sb, "}},")
	strings.write_string(&sb, "\"assets\":")
	wf(&sb, "{\"models\":%d,\"meshes\":%d,\"materials\":%d,\"textures\":%d,\"pending_retries\":%d},",
		d.asset.models_created, d.asset.meshes_created, d.asset.materials_created,
		d.asset.textures_created, d.asset.pending_retries)
	strings.write_string(&sb, "\"memory\":")
	pct := pressure_pct(d.gpu_memory.used_bytes, d.gpu_memory.budget_bytes)
	wf(&sb, "{\"used\":%d,\"budget\":%d,\"pressure_pct\":%.4f,\"pressure_label\":\"%s\",",
		d.gpu_memory.used_bytes, d.gpu_memory.budget_bytes, pct, pressure_label(pct))
	wf(&sb, "\"allocations\":%d,\"blocks\":%d,\"images_alive\":%d,\"samplers_alive\":%d,",
		d.gpu_memory.allocation_count, d.gpu_memory.buffer_count,
		d.gpu_memory.image_count, d.gpu_memory.sampler_count)
	strings.write_string(&sb, "\"heaps\":")
	strings.write_string(&sb, "{")
	bucket_names := DIAG_HEAP_NAMES
	for i in 0..<int(Heap_Bucket.COUNT) {
		h := d.gpu_memory.heaps[i]
		if i > 0 do strings.write_string(&sb, ",")
		bpct := pressure_pct(h.used, h.budget)
		wf(&sb, "\"%s\":{\"used\":%d,\"budget\":%d,\"pct\":%.4f,\"label\":\"%s\"}",
			bucket_names[i], h.used, h.budget, bpct, pressure_label(bpct))
	}
	strings.write_string(&sb, "},\"memory_types\":")
	strings.write_string(&sb, "{")
	type_names := DIAG_MEMORY_TYPE_NAMES
	for i in 0..<int(Memory_Type_Bucket.COUNT) {
		mt := d.gpu_memory.memory_types[i]
		if i > 0 do strings.write_string(&sb, ",")
		mpct := pressure_pct(mt.bytes, mt.budget_bytes)
		wf(&sb, "\"%s\":{\"bytes\":%d,\"budget\":%d,\"pct\":%.4f,\"label\":\"%s\",\"allocs\":%d,\"unused\":%d}",
			type_names[i], mt.bytes, mt.budget_bytes, mpct, pressure_label(mpct),
			mt.allocation_count, mt.unused_bytes)
	}
	strings.write_string(&sb, "},\"suballocator\":")
	sub := d.gpu_memory.suballocator
	wf(&sb, "{\"block\":%d,\"allocation\":%d,\"unused\":%d,\"ranges\":%d,\"max_range\":%d,\"alloc_min\":%d,\"alloc_max\":%d},",
		sub.block_bytes, sub.allocation_bytes, sub.unused_bytes,
		sub.unused_range_count, sub.unused_range_bytes_max,
		sub.allocation_bytes_min, sub.allocation_bytes_max)
	strings.write_string(&sb, "\"defrag\":")
	dt := d.gpu_memory.defrag
	wf(&sb, "{\"runs\":%d,\"skipped\":%d,\"bytes_recovered\":%d,\"allocs_moved\":%d,\"bytes_moved\":%d,\"blocks_freed\":%d,",
		dt.runs_total, dt.runs_skipped_total, dt.bytes_recovered_total,
		dt.allocations_moved_total, dt.bytes_moved_total, dt.device_blocks_freed_total)
	wf(&sb, "\"last_run_frame\":%d,\"last_pre_unused\":%d,\"last_post_unused\":%d,\"last_was_skipped\":%d}",
		dt.last_run_frame, dt.last_pre_unused_bytes, dt.last_post_unused_bytes,
		int(dt.last_was_skipped))
	strings.write_string(&sb, "},\"frames\":")
	wf(&sb, "{\"in_flight\":%d,\"graphics_submitted\":%d,\"completion\":%d,\"oldest_uncompleted\":%d,\"pending\":%d,\"lag\":%d,\"transfer_submitted\":%d,\"transfer_completion\":%d,\"transfer_lag\":%d,\"compute_submitted\":%d,\"compute_completion\":%d,\"compute_lag\":%d,\"async_compute\":%v},",
		d.frames.in_flight, d.frames.graphics_submitted_value,
		d.frames.completion_value, d.frames.oldest_uncompleted_value,
		d.frames.pending_slots, timeline_lag(d),
		d.frames.transfer_submitted_value, d.frames.transfer_completion_value, transfer_lag(d),
		d.frames.compute_submitted_value, d.frames.compute_completion_value, compute_lag(d),
		d.frames.async_compute)
	strings.write_string(&sb, "\"throughput\":")
	wf(&sb, "{\"fps\":%.4f,\"bandwidth_mbps\":%.4f}",
		latest_cpu_fps(d.cpu.total_frame),
		latest_bandwidth_mbps(d.upload.bytes_submitted, d.cpu.total_frame))
	strings.write_string(&sb, "}")
	return strings.clone(strings.to_string(sb), allocator)
}

// renderer_diagnostics_dispatch routes to the brief or full dump.
renderer_diagnostics_dispatch :: proc(allocator := context.allocator) -> string {
	if diag_brief_dump_enabled() {
		return renderer_diagnostics_brief_string(allocator)
	}
	return renderer_diagnostics_string(allocator)
}

// renderer_diagnostics_brief_string is the editor-overlay variant: frame,
// fps, aggregate memory pressure, warning rows, timeline lag and recent defrag.
renderer_diagnostics_brief_string :: proc(allocator := context.allocator) -> string {
	if !BF_GPU_STATE.diagnostics.initialized {
		return strings.clone("[BF_GPU] diagnostics uninit", allocator)
	}
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	sb := strings.builder_make(allocator)
	defer strings.builder_destroy(&sb)
	wf :: diag_write_jsonf
	latest := latest_frame_index(d)
	fps := latest_cpu_fps(d.cpu.total_frame)
	agg_pct := pressure_pct(d.gpu_memory.used_bytes, d.gpu_memory.budget_bytes)
	wf(&sb, "[%d] fps=%.1f mem=%.1f%% (%s) ",
		latest, fps, agg_pct, pressure_label(agg_pct))

	// Per-bucket pressure flags: only warning / critical rows.
	written_buckets := false
	bucket_names := DIAG_HEAP_NAMES
	for i in 0..<int(Heap_Bucket.COUNT) {
		h := d.gpu_memory.heaps[i]
		if h.budget == 0 do continue
		pct := pressure_pct(h.used, h.budget)
		label := pressure_label(pct)
		if label == "warning" || label == "critical" {
			if !written_buckets {
				strings.write_string(&sb, " heaps=[")
				written_buckets = true
			} else {
				strings.write_string(&sb, ",")
			}
			wf(&sb, "%s:%.0f%%(%s)", bucket_names[i], pct, label)
		}
	}
	if written_buckets do strings.write_string(&sb, "] ")

	// Same filter for memory types; host-visible staging pressure is the
	// common warning case.
	written_types := false
	type_names := DIAG_MEMORY_TYPE_NAMES
	for i in 0..<int(Memory_Type_Bucket.COUNT) {
		mt := d.gpu_memory.memory_types[i]
		if mt.budget_bytes == 0 do continue
		pct := pressure_pct(mt.bytes, mt.budget_bytes)
		label := pressure_label(pct)
		if label == "warning" || label == "critical" {
			if !written_types {
				strings.write_string(&sb, " types=[")
				written_types = true
			} else {
				strings.write_string(&sb, ",")
			}
			wf(&sb, "%s:%.0f%%(%s)", type_names[i], pct, label)
		}
	}
	if written_types do strings.write_string(&sb, "] ")

	// Timeline backlog (only when notable).
	lag := timeline_lag(d)
	if lag > u64(d.frames.in_flight) {
		wf(&sb, " lag=%d ", lag)
	}
	if tlag := transfer_lag(d); tlag > 0 {
		wf(&sb, " transfer_lag=%d ", tlag)
	}
	// Defrag summary (only when there's something recent to report).
	if d.gpu_memory.defrag.runs_total > 0 || d.gpu_memory.defrag.runs_skipped_total > 0 {
		dt := d.gpu_memory.defrag
		wf(&sb, "defrag=runs=%d skipped=%d recovered=%d ",
			dt.runs_total, dt.runs_skipped_total, dt.bytes_recovered_total)
	}
	return strings.clone(strings.to_string(sb), allocator)
}

// diag_executable_file joins `file` onto the directory of the running .exe,
// falling back to the bare name. The caller owns the result.
@(private)
diag_executable_file :: proc(file: string, allocator := context.allocator) -> string {
	dir, err := os.get_executable_directory(allocator)
	if err != nil || len(dir) == 0 do return strings.clone(file, allocator)
	defer delete(dir, allocator)
	joined, join_err := filepath.join({dir, file}, allocator)
	if join_err != nil do return strings.clone(file, allocator)
	return joined
}

// diag_log_file_path resolves the diagnostics log path next to the running .exe.
diag_log_file_path :: proc(allocator := context.allocator) -> string {
	return diag_executable_file(BF_GPU_DIAGNOSTICS_FILE, allocator)
}

// diag_log_file_path_json is the JSON counterpart path.
diag_log_file_path_json :: proc(allocator := context.allocator) -> string {
	return diag_executable_file(BF_GPU_DIAGNOSTICS_JSON_FILE, allocator)
}

// diag_dump_to_file builds the current snapshot and writes it atomically via a
// sibling .tmp + rename, so a reader never observes a half-written snapshot.
// Errors are swallowed; a diagnostic path must never break the render loop.
@(private)
diag_dump_to_file :: proc() {
	if !BF_GPU_STATE.diagnostics.initialized do return
	body := renderer_diagnostics_dispatch()
	defer delete(body)
	path := diag_log_file_path()
	defer delete(path)
	// Sanity-check the snapshot before touching disk: a non-printable prefix
	// means something upstream polluted the builder. Skip the write so a good
	// prior snapshot survives.
	if !diag_body_looks_clean(body) {
		if DIAG_LOG_DUMP_FIRST_ERROR == 0 {
			// Hex-encode the first 32 bytes for a terminal preview.
			hex_sb := strings.builder_make(context.allocator)
			defer strings.builder_destroy(&hex_sb)
			preview_len := min(len(body), 32)
			for i in 0..<preview_len {
				fmt.sbprintf(&hex_sb, "%02x ", body[i])
			}
			log.warnf(
				"[BF_GPU] diagnostics snapshot rejected (non-clean prefix, len=%d, head=[%s]), keeping prior file",
				len(body),
				strings.to_string(hex_sb),
			)
			DIAG_LOG_DUMP_FIRST_ERROR = 1
		}
		return
	}
	// Write-then-rename gives atomic-ish semantics. strings.clone around
	// fmt.tprintf so the buffer is unambiguously owned.
	tmp_path := strings.clone(fmt.tprintf("%s.tmp", path))
	defer delete(tmp_path)
	if err := os.write_entire_file_from_string(tmp_path, body); err != nil {
		// First-write failure on a fresh run is common in CI / sandboxes;
		// warn once per process.
		if DIAG_LOG_DUMP_FIRST_ERROR == 0 {
			log.warnf("[BF_GPU] diagnostics log write failed: %v", err)
			DIAG_LOG_DUMP_FIRST_ERROR = 1
		}
		os.remove(tmp_path)
		return
	}
	if err := os.rename(tmp_path, path); err != nil {
		// Windows os.rename does not replace an existing destination. Remove
		// it and retry once, then fall back to a direct write.
		_ = os.remove(path)
		if err2 := os.rename(tmp_path, path); err2 != nil {
			if werr := os.write_entire_file_from_string(path, body); werr != nil {
				if DIAG_LOG_DUMP_FIRST_ERROR == 0 {
					log.warnf("[BF_GPU] diagnostics log write failed: %v", werr)
					DIAG_LOG_DUMP_FIRST_ERROR = 1
				}
			}
			os.remove(tmp_path)
		}
	}

	// Optional JSON dump with the same write-then-rename semantics. Errors
	// never block the render loop.
	if diag_json_dump_enabled() {
		diag_dump_json_to_file()
	}
}

// diag_dump_json_to_file is the JSON counterpart of diag_dump_to_file.
@(private)
diag_dump_json_to_file :: proc() {
	if !BF_GPU_STATE.diagnostics.initialized do return
	body := renderer_diagnostics_json_string()
	defer delete(body)
	path := diag_log_file_path_json()
	defer delete(path)
	tmp_path := strings.clone(fmt.tprintf("%s.tmp", path))
	defer delete(tmp_path)
	if err := os.write_entire_file_from_string(tmp_path, body); err != nil {
		os.remove(tmp_path)
		return
	}
	if err := os.rename(tmp_path, path); err != nil {
		_ = os.remove(path)
		if err2 := os.rename(tmp_path, path); err2 != nil {
			_ = os.write_entire_file_from_string(path, body)
			os.remove(tmp_path)
		}
	}
}

// diag_body_looks_clean rejects obvious binary corruption (null bytes or a
// non-printable prefix) in the first 32 bytes.
@(private)
diag_body_looks_clean :: proc(body: string) -> bool {
	if len(body) < 4 do return false
	// Hard reject: a null byte in the prefix is never valid output.
	for i in 0..<min(len(body), 32) {
		if body[i] == 0 do return false
	}
	// Soft check: first 4 bytes should be printable ASCII.
	for i in 0..<4 {
		c := body[i]
		if c < 0x20 || c > 0x7E do return false
	}
	return true
}

@(private)
DIAG_LOG_DUMP_FIRST_ERROR: int

// diag_record_frames_completed folds the per-poll completion counters into the
// diagnostics. Vulkan.odin calls this when the GPU completion signal fires.
diag_record_frames_completed :: proc(
	frame_index: u64,
	submitted_slots, signaled_slots, completed_slots: u32,
	oldest_uncompleted_value: u64,
) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	diag_record_scalar(&d.frames.slots_submitted, frame_index, u64(submitted_slots))
	diag_record_scalar(&d.frames.slots_signaled,  frame_index, u64(signaled_slots))
	diag_record_scalar(&d.frames.slots_completed, frame_index, u64(completed_slots))
	d.frames.oldest_uncompleted_value = oldest_uncompleted_value
	d.frames.pending_slots = submitted_slots > signaled_slots ? submitted_slots - signaled_slots : 0
}

// renderer_diagnostics_string returns a multi-line, human-readable dump. Shows
// the latest-frame value plus min/avg/p50/p95/max over the rolling
// DIAG_FRAME_HISTORY window. The returned string is heap-allocated via the
// caller's allocator and must be `delete`d.
renderer_diagnostics_string :: proc(allocator := context.allocator) -> string {
	if !BF_GPU_STATE.diagnostics.initialized {
		return strings.clone("[BF_GPU] Renderer diagnostics not initialised.", allocator)
	}
	// Lock for the entire walk so a concurrent recorder can't tear the
	// snapshot. Once a second, so the hold time is irrelevant.
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics

	sb := strings.builder_make(allocator)
	defer strings.builder_destroy(&sb)

	latest := latest_frame_index(d)

	appendf :: proc(sb: ^strings.Builder, format: string, args: ..any) {
		strings.write_string(sb, fmt.tprintf(format, ..args))
	}

	append_stats :: proc(sb: ^strings.Builder, label: string, ms: f64, s: Ring_Stats) {
		strings.write_string(sb, fmt.tprintf("%s=%.2fms [avg=%.2f p50=%.2f p95=%.2f max=%.2f n=%d]",
			label, ms,
			f64(s.avg) / 1_000_000.0,
			f64(s.p50) / 1_000_000.0,
			f64(s.p95) / 1_000_000.0,
			f64(s.max) / 1_000_000.0,
			s.samples,
		))
	}

	appendf(&sb, "== BF_GPU Renderer Diagnostics (frame %d) ==\n", latest)
	appendf(&sb,
		"Debug: validation=%v labels=%v timestamp_pool=%v descriptor_backend=%v acquire_skips=%d swapchain_recreates=%d\n",
		d.debug.validation_enabled,
		d.debug.label_capability,
		d.debug.timestamp_pool_ready,
		d.debug.descriptor_backend,
		d.debug.acquire_skips,
		d.debug.swapchain_recreates,
	)

	// CPU timings: latest in ms followed by rolling-window stats.
	strings.write_string(&sb, "CPU timings (ms) [latest, then rolling min/avg/p50/p95/max over ")
	strings.write_string(&sb, fmt.tprintf("%d-frame window]\n", DIAG_FRAME_HISTORY))
	strings.write_string(&sb, "  ")
	append_stats(&sb, "extract", ms_at(d.cpu.scene_extract), ring_stats(d.cpu.scene_extract))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "upload",  ms_at(d.cpu.upload),         ring_stats(d.cpu.upload))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "submit",  ms_at(d.cpu.submit),         ring_stats(d.cpu.submit))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "present", ms_at(d.cpu.frame_present),  ring_stats(d.cpu.frame_present))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "total",   ms_at(d.cpu.total_frame),    ring_stats(d.cpu.total_frame))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "gpu_wait",ms_at(d.cpu.gpu_wait),       ring_stats(d.cpu.gpu_wait))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "acquire", ms_at(d.cpu.acquire),        ring_stats(d.cpu.acquire))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "record",  ms_at(d.cpu.record),         ring_stats(d.cpu.record))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "end_cmd", ms_at(d.cpu.end_cmd),        ring_stats(d.cpu.end_cmd))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "qsubmit", ms_at(d.cpu.queue_submit),   ring_stats(d.cpu.queue_submit))
	strings.write_string(&sb, "\n  ")
	append_stats(&sb, "vk_present", ms_at(d.cpu.present),        ring_stats(d.cpu.present))
	strings.write_string(&sb, "\n")

	if d.record_passes.count > 0 {
		strings.write_string(&sb, "Record passes (ms, CPU, last frame)\n")
		for i in 0 ..< int(d.record_passes.count) {
			p := d.record_passes.passes[i]
			name := p.name != nil ? string(p.name) : "<unnamed>"
			appendf(&sb, "  %-28s %.3f\n", name, f64(p.ns) / 1_000_000.0)
		}
	}

	fps := latest_cpu_fps(d.cpu.total_frame)
	// The latest frame alone is meaningless when frames are skipped; the
	// window median is the throughput a user actually sees.
	p50_ms := f64(ring_stats(d.cpu.total_frame).p50) / 1_000_000.0
	fps_p50 := p50_ms > 0 ? 1000.0 / p50_ms : 0
	if fps > 0 {
		appendf(&sb, "Throughput - fps=%.1f fps_p50=%.1f bandwidth=%.2f MB/s\n",
			fps,
			fps_p50,
			latest_bandwidth_mbps(d.upload.bytes_submitted, d.cpu.total_frame),
		)
	} else {
		appendf(&sb, "Throughput - fps=0.0 fps_p50=0.0 bandwidth=0.00 MB/s\n")
	}

	// GPU timings come from the timestamp query pool; the ring stats still
	// show frame-to-frame variance.
	strings.write_string(&sb, "GPU timings (ms) [latest, then rolling min/avg/p50/p95/max]\n")
	gpu_stages := []struct{ name: string, t: Stage_Timing }{
		{"culling",     d.gpu.culling_ns},
		{"prepass",     d.gpu.prepass_ns},
		{"hiz",         d.gpu.hiz_ns},
		{"cull",        d.gpu.cull_ns},
		{"shadow",      d.gpu.shadow_ns},
		{"upload",      d.gpu.upload_ns},
		{"traditional", d.gpu.traditional_ns},
		{"meshlet",     d.gpu.meshlet_ns},
		{"submit",      d.gpu.submit_ns},
		{"render",      d.gpu.render_ns},
		{"present",     d.gpu.present_ns},
		{"total",       d.gpu.total_ns},
	}
	for gs in gpu_stages {
		strings.write_string(&sb, "  ")
		append_stats(&sb, gs.name, ms_at(gs.t), ring_stats(gs.t))
		strings.write_string(&sb, "\n")
	}

	appendf(&sb,
		"Visible - chunks=%d models=%d meshes=%d pending_assets=%d morton_clusters=%d morton_chunks=%d\n",
		val_at(d.visible.chunks),
		val_at(d.visible.models),
		val_at(d.visible.meshes),
		val_at(d.visible.pending_assets),
		val_at(d.visible.morton_clusters),
		val_at(d.visible.morton_chunks),
	)
	{
		gpu := &BF_GPU_STATE.module.gpu
		active_sparse := sparse_map_dense(&gpu.sparse.cameras, gpu.frame_active_camera_entity)
		main_sparse := sparse_map_dense(&gpu.sparse.cameras, gpu.frame_main_camera_entity)
		appendf(&sb,
			"Cameras - count=%d main=%d/%d(%d) active=%d/%d(%d)",
			len(gpu.cameras.data),
			gpu.frame_main_camera, gpu.frame_main_camera_entity, main_sparse,
			gpu.frame_active_camera, gpu.frame_active_camera_entity, active_sparse,
		)
		if gpu.frame_main_camera != INVALID_INDEX && int(gpu.frame_main_camera) < len(gpu.cameras.data) {
			cam := gpu.cameras.data[gpu.frame_main_camera]
			appendf(&sb, " eye=%.3f,%.3f,%.3f vp0=%.3f,%.3f,%.3f,%.3f",
				cam.eye.x, cam.eye.y, cam.eye.z,
				cam.view_proj_vulkan[0], cam.view_proj_vulkan[1], cam.view_proj_vulkan[2], cam.view_proj_vulkan[3])
		}
		appendf(&sb, "\n")
		// TEMP drawdump
		appendf(&sb, "Cmds(%d) draw_count=%d:", len(gpu.indirect_commands), gpu.frame_traditional_draw_count)
		for c, ci in gpu.indirect_commands {
			if c.instance_count > 0 {
				appendf(&sb, " [%d]=%d(i%d,f%d)", ci, c.instance_count, c.index_count, c.first_index)
			}
		}
		appendf(&sb, "\n")
		appendf(&sb, "Models(%d) allocs=%d meshes=%d descs=%d\n", len(gpu.models.data), len(gpu.model_allocations.data), len(gpu.mesh_allocations.data), len(gpu.draw_descriptors.data))
		for i in 0 ..< min(6, len(gpu.transforms.data)) {
			if i >= len(gpu.culling) do break
			t := gpu.transforms.data[i].transform
			c := gpu.culling[i].bounds.centre
			r := gpu.culling[i].bounds.radius
			appendf(&sb, "Slot%d s=(%.4f,%.4f,%.4f) t=(%.3f,%.3f,%.3f) bounds=(%.3f,%.3f,%.3f) r=%.3f\n", i, t[0], t[5], t[10], t[12], t[13], t[14], c.x, c.y, c.z, r)
		}
		for d0, di in gpu.draw_descriptors.data {
			if di >= 8 do break
			appendf(&sb, "Desc%d model=%d mesh=%d lod=%d instOff=%d maxInst=%d\n", di, d0.model_index, d0.mesh_index, d0.lod_index, d0.instance_offset, d0.max_instances)
		}
	}
	appendf(&sb,
		"Culling - chunk=%d/%d model=%d/%d mesh=%d/%d meshlet=%d/%d (culled/candidates)" +
			" visible=chunk:%d model:%d mesh:%d hiz=chunk:%d model:%d mesh:%d meshlet:%d\n",
		val_at(d.culling.chunk_culled), val_at(d.culling.chunk_candidates),
		val_at(d.culling.model_culled), val_at(d.culling.model_candidates),
		val_at(d.culling.mesh_culled),  val_at(d.culling.mesh_candidates),
		val_at(d.culling.meshlet_culled), val_at(d.culling.meshlet_candidates),
		val_at(d.culling.chunk_visible), val_at(d.culling.model_visible),
		val_at(d.culling.mesh_visible),
		val_at(d.culling.chunk_hiz_culled), val_at(d.culling.model_hiz_culled),
		val_at(d.culling.mesh_hiz_culled),  val_at(d.culling.meshlet_hiz_culled),
	)
	appendf(&sb,
		"Culling terrain - %d/%d (culled/candidates) visible=%d hiz=%d\n",
		val_at(d.culling.terrain_culled), val_at(d.culling.terrain_candidates),
		val_at(d.culling.terrain_visible), val_at(d.culling.terrain_hiz_culled),
	)
	appendf(&sb,
		"Terrain profile - build=%.2fms upload=%.3fms chunks=%d\n",
		f64(val_at(d.terrain.build_ns)) / 1_000_000.0,
		f64(val_at(d.terrain.upload_ns)) / 1_000_000.0,
		val_at(d.terrain.chunks),
	)
	appendf(&sb,
		"CPU bridge - chunk=%d/%d instance=%d/%d mesh=%d/%d cached=%d (visible/candidates)\n",
		val_at(d.cpu_bridge.chunk_visible), val_at(d.cpu_bridge.chunk_culled) + val_at(d.cpu_bridge.chunk_visible),
		val_at(d.cpu_bridge.instance_visible), val_at(d.cpu_bridge.instance_culled) + val_at(d.cpu_bridge.instance_visible),
		val_at(d.cpu_bridge.mesh_visible), val_at(d.cpu_bridge.mesh_culled) + val_at(d.cpu_bridge.mesh_visible),
		val_at(d.cpu_bridge.cache_hit),
	)
	appendf(&sb,
		"LOD - selected=[%d,%d,%d,%d] (bucket0..3; GPU-selected visible meshes)\n",
		val_at(d.lod.selected[0]), val_at(d.lod.selected[1]),
		val_at(d.lod.selected[2]), val_at(d.lod.selected[3]),
	)
	appendf(&sb,
		"Lights - dir=%d point=%d spot=%d tiles=%d tile_refs=point:%d spot:%d" +
			" max/tile=point:%d spot:%d overflow=point:%d spot:%d tile_overflow=%d path=%s\n",
		val_at(d.lights.directional),
		val_at(d.lights.point),
		val_at(d.lights.spot),
		val_at(d.lights.tile_count),
		val_at(d.lights.point_refs),
		val_at(d.lights.spot_refs),
		val_at(d.lights.point_max_per_tile),
		val_at(d.lights.spot_max_per_tile),
		val_at(d.lights.point_overflow),
		val_at(d.lights.spot_overflow),
		val_at(d.lights.tile_light_overflow),
		light_culling_path_name(cast(Light_Culling_Path)val_at(d.lights.path)),
	)
	appendf(&sb,
		"Post - exposure_mode=%d exposure=%.4f tonemap=%d bloom=%v ao=%d aa=%d\n",
		d.post.exposure_mode,
		d.post.exposure,
		d.post.tonemap,
		d.post.bloom,
		d.post.ao_mode,
		d.post.aa,
	)
	rt := d.rt
	appendf(&sb,
		"RT - ray_tracing=%v opacity_micromap=%v rtao_available=%v rtao_active=%v models=%d " +
			"blas=%d blas_mb=%.2f tlas=%d/%d tlas_mb=%.2f builds=%d lod=[%d,%d,%d,%d]\n",
		rt.ray_tracing, rt.opacity_micromap, rt.rtao_available, rt.rtao_active, rt.models,
		rt.blas_count, f64(rt.blas_bytes) / (1024.0 * 1024.0),
		rt.tlas_instances, rt.tlas_capacity, f64(rt.tlas_bytes) / (1024.0 * 1024.0),
		rt.tlas_builds,
		rt.lod_instances[0], rt.lod_instances[1], rt.lod_instances[2], rt.lod_instances[3],
	)
	appendf(&sb,
		"Hi-Z - mips=%d camera_cuts=%d invalidated_last=%d temporal_prepass=%d (previous-frame pyramid; cleared on first frame / resize)\n",
		d.debug.hiz_mip_count, d.debug.hiz_camera_cuts, int(d.debug.hiz_camera_cut_last), int(d.debug.temporal_cull),
	)
	// Visibility ratio: how much of each hierarchy level survived culling.
	chunk_candidates := val_at(d.culling.chunk_candidates)
	chunk_visible := val_at(d.culling.chunk_visible)
	model_candidates := val_at(d.culling.model_candidates)
	model_visible := val_at(d.culling.model_visible)
	appendf(&sb,
		"Scene ratio - chunk=%d/%d (%.1f%%) model=%d/%d (%.1f%%) (visible/candidates)\n",
		chunk_visible, chunk_candidates,
		chunk_candidates > 0 ? f64(chunk_visible) / f64(chunk_candidates) * 100.0 : 0.0,
		model_visible, model_candidates,
		model_candidates > 0 ? f64(model_visible) / f64(model_candidates) * 100.0 : 0.0,
	)
	sc := d.scene_cost
	appendf(&sb,
		"Scene cost - added=%d updated=%d removed=%d static=%d draw_groups_cached=%d unchanged=%d chunks_skipped=%d | " +
			"walk=%.3fms entities=%.3fms sweep=%.3fms update=%.3fms bridge=%.3fms draw_groups=%.3fms counts=%.3fms culling=%.3fms\n",
		val_at(sc.added), val_at(sc.updated), val_at(sc.removed),
		val_at(sc.static_frame), val_at(sc.draw_groups_cached), val_at(sc.unchanged),
		val_at(sc.chunks_skipped),
		ms_at(d.cpu.scene_chunk_walk), ms_at(d.cpu.scene_entity_extract),
		ms_at(d.cpu.scene_sweep), ms_at(d.cpu.gpu_scene_update), ms_at(sc.bridge_ns),
		ms_at(d.cpu.draw_group_build), ms_at(sc.counts_ns), ms_at(sc.culling_ns),
	)
	p := d.pipelines
	appendf(&sb,
		"Pipelines - active=%d (graphics=%d compute=%d) built=g:%d/c:%d hits=%d misses=%d destroyed=%d" +
			" raster=%d variants=%d state_keys=%d materials=%d materials/graphics=%.1f\n",
		p.active, p.active_graphics, p.active_compute, p.graphics_built, p.compute_built,
		p.cache_hits, p.cache_misses, p.destroyed, p.raster_combinations, p.shader_variants,
		p.state_keys, p.materials, f64(p.materials_per_graphics_pipeline),
	)
	o := d.ownership
	appendf(&sb,
		"Ownership - render_slots=%d live=%d static=%d pending=%d gpu=models:%d meshes:%d materials:%d textures:%d" +
			" (one Render_Scene + one GPU_Scene mirror)\n",
		o.render_slots, o.live_instances, o.static_instances, o.pending_instances,
		o.gpu_models, o.gpu_meshes, o.gpu_materials, o.gpu_textures,
	)
	t := d.tuning
	appendf(&sb,
		"Tuning - tile=%d slices=%d point_factor=%d spot_factor=%d hiz_mips=%d frames=%d" +
			" upload_ring=%dMiB total=%dMiB peak=%dMiB gpu_culling=%v morton=%v morton_warp=%v async_compute=%v descriptor_backend=%d vsync=%d frame_limit=%d target_ms=%.3f shadow_taps=%d cascades=%d texel=%.3f pcss_taps=%d shadow_updates=static:%d/dynamic:%d/skipped:%d specular_aa=%v\n",
		t.tile_size, t.cluster_slices, t.point_list_factor, t.spot_list_factor, t.hiz_mips,
		t.frames_in_flight,
		t.upload_ring_slot_bytes / (1024 * 1024),
		t.upload_ring_total_bytes / (1024 * 1024),
		t.upload_ring_peak_bytes / (1024 * 1024),
		t.gpu_culling, t.morton, t.morton_warp, t.async_compute, t.descriptor_backend,
		t.vsync_mode, t.frame_rate_limit, t.target_frame_ms, t.shadow_pcf_taps, t.shadow_cascades,
		t.shadow_texel_world, t.shadow_pcss_taps, t.shadow_static_updates, t.shadow_dynamic_updates,
		t.shadow_skipped_cascades, t.specular_aa,
	)
	pf := t.profile
	appendf(&sb,
		"Profile - vendor=%s family=%s discrete=%v descriptor_buffer=%v (capable=%v backend=%d) " +
			"big_shared_sort=%v async_compute=%v (preferred=%v) workgroup=%d subgroup=%d shared=%dKiB\n",
		gpu_vendor_name(pf.vendor), gpu_family_name(pf.family), pf.discrete,
		pf.prefer_descriptor_buffer, pf.descriptor_buffer_capable, t.descriptor_backend,
		pf.prefer_big_shared_sort, t.async_compute, pf.prefer_async_compute,
		pf.preferred_compute_workgroup, pf.subgroup_size,
		pf.max_compute_shared_memory / 1024,
	)
	if d.baseline.configured {
		b := d.baseline
		if b.write_mode {
			appendf(&sb, "Baseline - mode=write path=%s\n", BASELINE_PATH)
		} else if b.valid {
			appendf(&sb,
				"Baseline - threshold=%.1f%% frame=%.2fms (%+.1f%%) record=%.2fms (%+.1f%%) gpu_wait=%.2fms (%+.1f%%) draws=%.0f (%+.1f%%) gpu=%.1fMB (%+.1f%%) upload=%.1fMB (%+.1f%%) status=%s\n",
				f64(b.threshold_pct), f64(b.frame_ms), f64(b.frame_ms_pct),
				f64(b.record_ms), f64(b.record_ms_pct),
				f64(b.gpu_wait_ms), f64(b.gpu_wait_ms_pct),
				f64(b.draw_calls), f64(b.draw_calls_pct),
				f64(b.gpu_mb), f64(b.gpu_mb_pct),
				f64(b.upload_mb), f64(b.upload_mb_pct),
				b.regressed ? "REGRESSED" : "ok",
			)
		}
	}
	appendf(&sb,
		"Indirect - traditional=%d meshlet=%d total=%d draw_calls=%d compact_groups=%d compact_instances=%d mapped_instances=%d compact_batches=%d compact_draws=%d overflowed_groups=%d\n",
		val_at(d.indirect.traditional_cmds),
		val_at(d.indirect.meshlet_cmds),
		val_at(d.indirect.total_cmds),
		val_at(d.indirect.draw_calls),
		val_at(d.indirect.compact_groups),
		val_at(d.indirect.compact_instances),
		val_at(d.indirect.mapped_instances),
		val_at(d.indirect.compact_batches),
		val_at(d.indirect.compact_draws),
		val_at(d.indirect.overflowed_groups),
	)
	appendf(&sb,
		"Upload - bytes=%d (%s) uploads=%d asset_buffers=%d images_alive=%d samplers_alive=%d\n",
		val_at(d.upload.bytes_submitted),
		human_bytes(val_at(d.upload.bytes_submitted)),
		val_at(d.upload.uploads),
		val_at(d.upload.asset_buffers),
		d.gpu_memory.image_count,
		d.gpu_memory.sampler_count,
	)
	// Per-upload-kind breakdown, sorted by lifetime bytes descending.
	{
		kind_names := DIAG_UPLOAD_KIND_NAMES
		// Build a tiny ranking of (index, value) pairs, sorted descending.
		indices: [int(Upload_Kind.COUNT)]int
		values:  [int(Upload_Kind.COUNT)]u64
		for k in 0..<int(Upload_Kind.COUNT) {
			indices[k] = k
			values[k]  = d.upload.by_kind[k].bytes_lifetime
		}
		// Insertion sort, descending by value.
		for i in 1..<len(indices) {
			j := i
			for j > 0 && values[j] > values[j - 1] {
				values[j],  values[j - 1]  = values[j - 1], values[j]
				indices[j], indices[j - 1] = indices[j - 1], indices[j]
				j -= 1
			}
		}
		strings.write_string(&sb, "  Upload by kind (lifetime bytes, allocated):\n")
		for k in 0..<len(indices) {
			v := values[k]
			if v == 0 do continue
			appendf(&sb, "    %s: bytes=%d (%s) count=%d\n",
				kind_names[indices[k]], v, human_bytes(v),
				d.upload.by_kind[indices[k]].count_lifetime)
		}
	}
	// Per-scene-domain breakdown; a settled scene shows zero bytes for the
	// static and streaming domains.
	{
		domain_names := DIAG_SCENE_DOMAIN_NAMES
		strings.write_string(&sb, "  Upload by domain (last frame bytes / copies / lifetime):\n")
		for i in 0..<int(Scene_Domain.COUNT) {
			s := d.upload.by_domain[i]
			total := d.upload.domain_bytes_lifetime[i]
			if s.bytes == 0 && s.copies == 0 && total == 0 do continue
			appendf(&sb,
				"    %s: bytes=%d (%s) copies=%d pools=%d lifetime=%d (%s)\n",
				domain_names[i], s.bytes, human_bytes(s.bytes),
				s.copies, s.pools, total, human_bytes(total),
			)
		}
	}
	appendf(&sb,
		"Assets (lifetime) - models=%d meshes=%d materials=%d textures=%d pending_retries=%d\n",
		d.asset.models_created,
		d.asset.meshes_created,
		d.asset.materials_created,
		d.asset.textures_created,
		d.asset.pending_retries,
	)

	// GPU memory: aggregate pressure first, then per-heap breakdown.
	total_pct := pressure_pct(d.gpu_memory.used_bytes, d.gpu_memory.budget_bytes)
	appendf(&sb,
		"GPU memory - used=%d (%s, %.1f%%, %s) budget=%d (%s) allocs=%d buffers=%d images_alive=%d samplers_alive=%d\n",
		d.gpu_memory.used_bytes,
		human_bytes(d.gpu_memory.used_bytes),
		total_pct,
		pressure_label(total_pct),
		d.gpu_memory.budget_bytes,
		human_bytes(d.gpu_memory.budget_bytes),
		d.gpu_memory.allocation_count,
		d.gpu_memory.buffer_count,
		d.gpu_memory.image_count,
		d.gpu_memory.sampler_count,
	)
	// Per-heap breakdown; skipped until the first memory snapshot.
	any_heap_budget := false
	for i in 0..<int(Heap_Bucket.COUNT) {
		if d.gpu_memory.heaps[i].budget > 0 {
			any_heap_budget = true
			break
		}
	}
	if any_heap_budget {
		strings.write_string(&sb, "  Heap breakdown (used / budget / %% / status):\n")
		bucket_names := DIAG_HEAP_NAMES
		for i in 0..<int(Heap_Bucket.COUNT) {
			h := d.gpu_memory.heaps[i]
			if h.budget == 0 && h.used == 0 do continue
			pct := pressure_pct(h.used, h.budget)
			appendf(&sb,
				"    %s: used=%d (%s) budget=%d (%s) pct=%.1f%% (%s)\n",
				bucket_names[i],
				h.used, human_bytes(h.used),
				h.budget, human_bytes(h.budget),
				pct, pressure_label(pct),
			)
		}
	}
	// Per-memory-type breakdown; only when VMA has created a device.
	any_type_data := false
	for i in 0..<int(Memory_Type_Bucket.COUNT) {
		if d.gpu_memory.memory_types[i].bytes > 0 || d.gpu_memory.memory_types[i].allocation_count > 0 {
			any_type_data = true
			break
		}
	}
	if any_type_data {
		strings.write_string(&sb, "  Memory type breakdown (bytes / budget / %% / status):\n")
		type_names := DIAG_MEMORY_TYPE_NAMES
		for i in 0..<int(Memory_Type_Bucket.COUNT) {
			mt := d.gpu_memory.memory_types[i]
			if mt.bytes == 0 && mt.allocation_count == 0 do continue
			pct := pressure_pct(mt.bytes, mt.budget_bytes)
			appendf(&sb,
				"    %s: bytes=%d (%s) budget=%d (%s) pct=%.1f%% (%s) allocs=%d unused=%d (%s) ranges=%d\n",
				type_names[i],
				mt.bytes, human_bytes(mt.bytes),
				mt.budget_bytes, human_bytes(mt.budget_bytes),
				pct, pressure_label(pct),
				mt.allocation_count,
				mt.unused_bytes, human_bytes(mt.unused_bytes),
				mt.unused_range_count,
			)
		}
	}

	// Arena breakdown: one line per GPU_Resource_Class.
	if d.arena_count > 0 {
		strings.write_string(&sb, "  Arena breakdown (domain / capacity / used / free / allocs / frag):\n")
		class_names := [int(GPU_Resource_Class.COUNT)]string{
			"vertex", "index", "meshlet_vertex", "meshlet_triangle",
			"mesh_descriptor", "mesh_collider", "lod_descriptor",
			"meshlet_descriptor", "meshlet_draw_desc", "meshlet_collider",
			"node_transform", "static_scratch", "dynamic_scratch",
			"visibility_scratch", "command_scratch", "descriptor_scratch",
			"other",
		}
			domain_names := DIAG_SCENE_DOMAIN_NAMES
		for i in 0..<int(GPU_Resource_Class.COUNT) {
			a := d.arenas[i]
			if a.capacity == 0 && a.used == 0 do continue
			appendf(&sb,
				"    %s (%s): capacity=%d (%s) used=%d (%s) free=%d (%.1f%%) allocs=%d live=%d largest_free=%d frag=%.2f grows=%d\n",
				class_names[i], domain_names[int(gpu_resource_class_domain(GPU_Resource_Class(i)))],
				a.capacity, human_bytes(a.capacity),
				a.used, human_bytes(a.used),
				a.free, pressure_pct(a.used, a.capacity),
				a.alloc_count, a.live_suballocs,
				a.largest_free, a.fragmentation,
				a.grow_count,
			)
		}
	}

	// VMA suballocator stats drive the "is the allocator fragmented?" question.
	sub := d.gpu_memory.suballocator
	if sub.block_bytes > 0 {
		appendf(&sb,
			"VMA suballocator - block=%d (%s) alloc=%d (%s) unused=%d (%s, %.1f%%) ranges=%d max_range=%d (%s) alloc_min=%d alloc_max=%d\n",
			sub.block_bytes, human_bytes(sub.block_bytes),
			sub.allocation_bytes, human_bytes(sub.allocation_bytes),
			sub.unused_bytes, human_bytes(sub.unused_bytes),
			pressure_pct(sub.unused_bytes, sub.block_bytes),
			sub.unused_range_count,
			sub.unused_range_bytes_max, human_bytes(sub.unused_range_bytes_max),
			sub.allocation_bytes_min,
			sub.allocation_bytes_max,
		)
	}

	// VMA defrag telemetry.
	dt := d.gpu_memory.defrag
	if dt.runs_total > 0 || dt.runs_skipped_total > 0 || dt.last_run_frame > 0 {
		appendf(&sb,
			"VMA defrag - runs=%d skipped=%d bytes_recovered=%d (%s) allocs_moved=%d bytes_moved=%d blocks_freed=%d\n",
			dt.runs_total, dt.runs_skipped_total,
			dt.bytes_recovered_total, human_bytes(dt.bytes_recovered_total),
			dt.allocations_moved_total, dt.bytes_moved_total,
			dt.device_blocks_freed_total,
		)
		if dt.last_run_frame > 0 {
			delta: i64 = i64(dt.last_pre_unused_bytes) - i64(dt.last_post_unused_bytes)
			appendf(&sb,
				"  last run @ frame=%d pre_unused=%d (%s) post_unused=%d (%s) delta=%d (%s) skipped=%v allocs_moved=%d bytes_moved=%d blocks_freed=%d\n",
				dt.last_run_frame,
				dt.last_pre_unused_bytes, human_bytes(dt.last_pre_unused_bytes),
				dt.last_post_unused_bytes, human_bytes(dt.last_post_unused_bytes),
				delta,
				human_bytes(u64(delta)),
				dt.last_was_skipped,
				dt.last_allocations_moved, dt.last_bytes_moved,
				dt.last_device_blocks_freed,
			)
		}
	}

	lag := timeline_lag(d)
	appendf(&sb,
		"Frames - in_flight=%d graphics_submitted=%d completion=%d oldest_uncompleted=%d pending=%d lag=%d (%s)\n",
		d.frames.in_flight,
		d.frames.graphics_submitted_value,
		d.frames.completion_value,
		d.frames.oldest_uncompleted_value,
		d.frames.pending_slots,
		lag,
		lag == 0      ? "ok"      :
		lag <= 1      ? "ok"      :
		lag <= u64(d.frames.in_flight) ? "elevated" :
		"warning",
	)
	appendf(&sb,
		"Transfer - submitted=%d completion=%d lag=%d\n",
		d.frames.transfer_submitted_value,
		d.frames.transfer_completion_value,
		transfer_lag(d),
	)
	// Queue utilization: lag is submitted - completed per timeline.
	appendf(&sb,
		"Queues - graphics lag=%d transfer lag=%d compute lag=%d async_compute=%v\n",
		timeline_lag(d),
		transfer_lag(d),
		compute_lag(d),
		d.frames.async_compute,
	)
	// Clone out of the builder so the returned string owns its memory.
	return strings.clone(strings.to_string(sb), allocator)
}

// latest_frame_index returns the most recently written ring index (0 when
// uninitialised).
@(private)
latest_frame_index :: proc(d: ^Renderer_Diagnostics) -> u64 {
	if d == nil do return 0
	any := &d.cpu.total_frame
	if any.filled == 0 do return 0
	return u64(any.filled - 1)
}

// ms_at returns the latest-frame ring value as float milliseconds.
@(private)
ms_at :: proc(t: Stage_Timing) -> f64 {
	if t.filled == 0 do return 0
	return f64(t.ns[t.index]) / 1_000_000.0
}

// val_at is the scalar counterpart of ms_at (non-time ring values).
@(private)
val_at :: proc(t: Stage_Timing) -> u64 {
	if t.filled == 0 do return 0
	return t.ns[t.index]
}

@(private)
light_culling_path_name :: proc(p: Light_Culling_Path) -> string {
	switch p {
	case .Clusters:  return "clusters"
	case .Full_Pool: return "full_pool"
	case .Off:       return "off"
	}
	return "clusters"
}

// ring_stats computes min/avg/p50/p95/max over the filled portion of the
// Stage_Timing ring (a 64-sample sort is negligible).
@(private)
ring_stats :: proc(t: Stage_Timing) -> Ring_Stats {
	if t.filled == 0 do return {}
	n := int(t.filled)
	samples := make([dynamic]u64, n, context.temp_allocator)
	defer delete(samples)
	sum: u64
	min_v: u64 = max(u64)
	max_v: u64
	for i in 0..<n {
		v := t.ns[i]
		samples[i] = v
		sum += v
		if v < min_v do min_v = v
		if v > max_v do max_v = v
	}
	slice.sort(samples[:])
	// p95 index: clamp to last sample so a tiny window doesn't go OOB.
	p95_idx := clamp(int(f64(n) * 0.95), 0, n - 1)
	p50_idx := clamp(int(f64(n) * 0.50), 0, n - 1)
	return Ring_Stats {
		min     = min_v,
		avg     = sum / u64(n),
		p50     = samples[p50_idx],
		p95     = samples[p95_idx],
		max     = max_v,
		samples = u32(n),
	}
}

// pressure_pct returns used / budget * 100, or 0 when budget is zero.
@(private)
pressure_pct :: proc(used, budget: u64) -> f64 {
	if budget == 0 do return 0
	return f64(used) / f64(budget) * 100.0
}

// pressure_label maps a percentage to ok / elevated / warning / critical.
@(private)
pressure_label :: proc(pct: f64) -> string {
	switch {
	case pct >= 95.0: return "critical"
	case pct >= 85.0: return "warning"
	case pct >= 70.0: return "elevated"
	case:            return "ok"
	}
}

// timeline_lag returns the submitted frame slots not yet completed.
@(private)
timeline_lag :: proc(d: ^Renderer_Diagnostics) -> u64 {
	if d == nil do return 0
	return u64(d.frames.pending_slots)
}

@(private)
transfer_lag :: proc(d: ^Renderer_Diagnostics) -> u64 {
	if d == nil do return 0
	if d.frames.transfer_submitted_value <= d.frames.transfer_completion_value do return 0
	return d.frames.transfer_submitted_value - d.frames.transfer_completion_value
}

// compute_lag reports the compute queue's un-completed submissions. 0 when
// async compute is off (both values stay at zero).
@(private)
compute_lag :: proc(d: ^Renderer_Diagnostics) -> u64 {
	if d == nil do return 0
	if d.frames.compute_submitted_value <= d.frames.compute_completion_value do return 0
	return d.frames.compute_submitted_value - d.frames.compute_completion_value
}

// latest_cpu_fps derives framerate from the cpu.total_frame ring's latest
// value (0 when empty).
@(private)
latest_cpu_fps :: proc(t: Stage_Timing) -> f64 {
	if t.filled == 0 do return 0
	ns := f64(t.ns[t.index])
	if ns <= 0 do return 0
	return 1e9 / ns
}

// latest_bandwidth_mbps derives sustained host->device bandwidth from the
// bytes_submitted and total-frame rings.
@(private)
latest_bandwidth_mbps :: proc(bytes: Stage_Timing, frame: Stage_Timing) -> f64 {
	fps := latest_cpu_fps(frame)
	if fps == 0 do return 0
	b := f64(bytes.ns[bytes.index])
	return b * fps / (1024.0 * 1024.0)
}

// human_bytes formats a byte count with KB/MB/GB suffixes.
@(private)
human_bytes :: proc(b: u64) -> string {
	KB :: 1024
	MB :: 1024 * 1024
	GB :: 1024 * 1024 * 1024
	switch {
	case b >= GB:
		return fmt.tprintf("%.2f GB", f64(b) / f64(GB))
	case b >= MB:
		return fmt.tprintf("%.2f MB", f64(b) / f64(MB))
	case b >= KB:
		return fmt.tprintf("%.2f KB", f64(b) / f64(KB))
	case:
		return fmt.tprintf("%d B", b)
	}
}

// Asset_Creation_Kind identifies what kind of asset was just created.
Asset_Creation_Kind :: enum u8 {
	Model,
	Mesh,
	Material,
	Texture,
	Pending,
}

// Upload_Kind attributes a buffer allocation or upload to a renderer
// subsystem. Kinds are coarse on purpose; Unknown is the default for legacy
// code paths that have not been migrated.
Upload_Kind :: enum u8 {
	Frame_Transient,
	Asset_Vertex,
	Asset_Index,
	Asset_Texture,
	Asset_Other,
	Internal,
	Unknown,
	COUNT,
}

// Upload_Kind_Stats is the per-kind lifetime + per-frame ring the dump renders.
Upload_Kind_Stats :: struct {
	bytes_lifetime:      u64, // total bytes ever allocated for this kind
	count_lifetime:      u64, // total allocation calls for this kind
	bytes_per_frame:     Stage_Timing, // ring of per-frame bytes (latest)
	count_per_frame:     Stage_Timing, // ring of per-frame count (latest)
}

// Memory_Type_Bucket classifies a vk.MemoryPropertyFlag set. HOST_VISIBLE /
// LAZILY_ALLOCATED live here, not on the heap flags.
Memory_Type_Bucket :: enum u8 {
	Device_Local    = 0, // DEVICE_LOCAL only
	Host_Visible    = 1, // HOST_VISIBLE + HOST_COHERENT (typical CPU write target)
	Lazy_Allocated  = 2, // DEVICE_LOCAL + LAZILY_ALLOCATED (tiler-friendly)
	UMA             = 3, // DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT (integrated GPU)
	Other           = 4, // unmapped combinations
	COUNT           = 5,
}

// Memory_Type_Stats is the per-bucket VMA-derived view. `budget_bytes` is
// the owning heap's full budget, deliberately over-approximated across types.
Memory_Type_Stats :: struct {
	bytes:           u64,
	budget_bytes:    u64,
	allocation_count:u32,
	unused_bytes:    u64,
	unused_range_count: u32,
}

// Names for the enum-keyed dump rows, shared by the text / JSON / brief dumps.
@(private)
DIAG_HEAP_NAMES := [int(Heap_Bucket.COUNT)]string{
	"other", "device_local", "host_visible", "device_lazy", "host_device",
}
@(private)
DIAG_MEMORY_TYPE_NAMES := [int(Memory_Type_Bucket.COUNT)]string{
	"device_local", "host_visible", "lazy", "uma", "other",
}
@(private)
DIAG_SCENE_DOMAIN_NAMES := [int(Scene_Domain.COUNT)]string{
	"static", "streaming", "dynamic", "visibility", "commands", "frame",
}
@(private)
DIAG_UPLOAD_KIND_NAMES := [int(Upload_Kind.COUNT)]string{
	"frame_transient", "asset_vertex", "asset_index",
	"asset_texture", "asset_other", "internal", "unknown",
}

// GPU arena diagnostics. The arena allocator (Gpu_Arena.odin) has its own
// accounting; this layer mirrors capacity / used into the existing rings.

// diag_record_arena_created bumps the arena counter + capacity for a class.
diag_record_arena_created_impl :: proc(class: GPU_Resource_Class, capacity: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	idx := int(class)
	if idx < 0 || idx >= int(GPU_Resource_Class.COUNT) do return
	d.arenas[idx].class    = class
	d.arenas[idx].capacity = capacity
	d.arena_count += 1
}

// diag_record_arena_destroyed is the matching teardown hook.
diag_record_arena_destroyed_impl :: proc(class: GPU_Resource_Class) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	idx := int(class)
	if idx < 0 || idx >= int(GPU_Resource_Class.COUNT) do return
	d.arenas[idx] = {}
	if d.arena_count > 0 do d.arena_count -= 1
}

// diag_record_arena_stats_impl replaces the per-arena snapshot with a fresh
// GPU_Arena_Stats.
diag_record_arena_stats_impl :: proc(stats_in: GPU_Arena_Stats) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	idx := int(stats_in.class)
	if idx < 0 || idx >= int(GPU_Resource_Class.COUNT) do return
	stats := stats_in
	stats.peak_used = max(stats.peak_used, d.arenas[idx].peak_used)
	d.arenas[idx] = stats
}

// diag_record_domain_uploads folds the upload pass's per-domain telemetry into
// the snapshot. `stats` is indexed by Scene_Domain.
diag_record_domain_uploads :: proc(stats: []Scene_Domain_Stats) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	sync.recursive_mutex_lock(&BF_GPU_STATE.diagnostics_mutex)
	defer sync.recursive_mutex_unlock(&BF_GPU_STATE.diagnostics_mutex)
	d := &BF_GPU_STATE.diagnostics
	for stat, i in stats {
		if i < 0 || i >= int(Scene_Domain.COUNT) do break
		d.upload.by_domain[i] = stat
		d.upload.domain_bytes_lifetime[i] += stat.bytes
	}
}

// Vulkan-side diagnostics: validation layers, debug labels and the GPU
// timestamp pool. Everything below is backend-private.

@(private)
BF_GPU_DIAG_ENABLE_VALIDATION :: #config(BF_GPU_ENABLE_VALIDATION, false)

// Labels and object names stay available in Release/perf builds when
// BF_GPU_DEBUG_LABELS is set; validation alone is not required.
@(private)
DIAG_DEBUG_LABELS_ENABLED: bool
@(private)
DIAG_DEBUG_LABELS_INIT: bool

@(private)
diag_debug_labels_enabled :: proc() -> bool {
	if BF_GPU_DIAG_ENABLE_VALIDATION do return true
	if !DIAG_DEBUG_LABELS_INIT {
		DIAG_DEBUG_LABELS_INIT = true
		value := os.get_env_alloc("BF_GPU_DEBUG_LABELS", context.temp_allocator)
		DIAG_DEBUG_LABELS_ENABLED = !(value == "" || value == "0" || value == "off" || value == "false")
	}
	return DIAG_DEBUG_LABELS_ENABLED
}

// vulkan_validation_layer_names returns the requested validation layers (nil
// when validation is compiled out or the layer is missing).
@(private)
BF_GPU_VALIDATION_LAYER_NAMES := []cstring{"VK_LAYER_KHRONOS_validation"}

@(private)
VALIDATION_LAYER_PROBED: bool
@(private)
VALIDATION_LAYER_AVAILABLE: bool

@(private)
probe_validation_layer :: proc() {
	if VALIDATION_LAYER_PROBED do return
	VALIDATION_LAYER_PROBED = true
	count: u32
	if vk.EnumerateInstanceLayerProperties(&count, nil) != .SUCCESS || count == 0 {
		log.warn("[BF_GPU/Vulkan] instance layer enumeration failed; validation layer disabled")
		return
	}
	props := make([]vk.LayerProperties, count)
	defer delete(props)
	if vk.EnumerateInstanceLayerProperties(&count, raw_data(props)) != .SUCCESS do return
	for &prop in props {
		name := cstring(&prop.layerName[0])
		if name == BF_GPU_VALIDATION_LAYER_NAMES[0] {
			VALIDATION_LAYER_AVAILABLE = true
			return
		}
	}
	log.warn("[BF_GPU/Vulkan] VK_LAYER_KHRONOS_validation not installed; validation disabled")
}

@(private)
vulkan_validation_layer_names :: proc() -> []cstring {
	if !BF_GPU_DIAG_ENABLE_VALIDATION do return nil
	probe_validation_layer()
	if !VALIDATION_LAYER_AVAILABLE do return nil
	return BF_GPU_VALIDATION_LAYER_NAMES
}

// vulkan_debug_utils_extension_names returns the instance extensions to enable
// when VK_EXT_debug_utils is available (nil otherwise).
@(private)
BF_GPU_DEBUG_UTILS_EXTENSION_NAMES := []cstring{"VK_EXT_debug_utils"}

@(private)
DEBUG_UTILS_EXTENSION_PROBED: bool
@(private)
DEBUG_UTILS_EXTENSION_AVAILABLE: bool

@(private)
probe_debug_utils_instance_extension :: proc() {
	if DEBUG_UTILS_EXTENSION_PROBED do return
	DEBUG_UTILS_EXTENSION_PROBED = true
	count: u32
	if vk.EnumerateInstanceExtensionProperties(nil, &count, nil) != .SUCCESS || count == 0 {
		log.warn("[BF_GPU/Vulkan] instance extension enumeration failed; VK_EXT_debug_utils disabled")
		return
	}
	props := make([]vk.ExtensionProperties, count)
	defer delete(props)
	if vk.EnumerateInstanceExtensionProperties(nil, &count, raw_data(props)) != .SUCCESS do return
	for &prop in props {
		name := cstring(&prop.extensionName[0])
		if name == BF_GPU_DEBUG_UTILS_EXTENSION_NAMES[0] {
			DEBUG_UTILS_EXTENSION_AVAILABLE = true
			return
		}
	}
	log.warn("[BF_GPU/Vulkan] VK_EXT_debug_utils not available; debug labels disabled")
}

@(private)
vulkan_debug_utils_extension_names :: proc() -> []cstring {
	if !diag_debug_labels_enabled() do return nil
	probe_debug_utils_instance_extension()
	if !DEBUG_UTILS_EXTENSION_AVAILABLE do return nil
	return BF_GPU_DEBUG_UTILS_EXTENSION_NAMES
}

// vulkan_diag_init creates the debug messenger (when validation is on) and the
// GPU timestamp query pool. Safe with validation off; the pool is created
// unconditionally so the timer profiles work in either build mode.
vulkan_diag_init :: proc() -> bool {
	if BF_GPU_STATE.vulkan.diagnostics_gpu.initialized do return true

	// Host ns = (delta * period) / 1e6.
	if BF_GPU_STATE.vulkan.physical_device != nil && BF_GPU_STATE.vulkan.device != nil {
		props := vulkan_get_physical_device_properties(BF_GPU_STATE.vulkan.physical_device)
		BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns = props.limits.timestampPeriod
	}

	// One slice per frame in flight, Timer_Slot.COUNT timestamps each.
	if BF_GPU_STATE.vulkan.device != nil {
		pool_info := vk.QueryPoolCreateInfo {
			sType              = .QUERY_POOL_CREATE_INFO,
			queryType          = .TIMESTAMP,
			queryCount         = u32(MAX_FRAMES_IN_FLIGHT) * u32(Timer_Slot.COUNT),
		}
		pool: vk.QueryPool
		result := vk.CreateQueryPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &pool)
		if result == .SUCCESS {
			BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool = rawptr(uintptr(pool))
			BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool_valid = true
			// Reset every slot so a stale GPU write cannot poison the first
			// read. vkResetQueryPool needs hostQueryReset; otherwise use a
			// transient vkCmdResetQueryPool, which is always valid.
			query_count := u32(MAX_FRAMES_IN_FLIGHT) * u32(Timer_Slot.COUNT)
			if BF_GPU_STATE.vulkan.host_query_reset_available {
				vk.ResetQueryPool(BF_GPU_STATE.vulkan.device, pool, 0, query_count)
			} else if vulkan_diag_reset_pool_via_cmd_buffer(pool, query_count) {
				log.debug("[BF_GPU/Vulkan] Timestamp pool reset via vkCmdResetQueryPool (hostQueryReset unavailable)")
			} else {
				log.warn("[BF_GPU/Vulkan] Could not reset timestamp pool; first frame timestamps may be garbage")
			}
		} else {
			log.warnf("[BF_GPU/Vulkan] vkCreateQueryPool failed: %v", result)
		}
	}

	BF_GPU_STATE.vulkan.diagnostics_gpu.initialized = true
	BF_GPU_STATE.diagnostics.debug.timestamp_pool_ready = BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool_valid
	BF_GPU_STATE.diagnostics.debug.validation_enabled  = BF_GPU_DIAG_ENABLE_VALIDATION && VALIDATION_LAYER_AVAILABLE
	BF_GPU_STATE.diagnostics.debug.label_capability    = BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported \
		? (BF_GPU_STATE.diagnostics.debug.validation_enabled ? .Enabled_With_Validation : .Enabled) \
		: .Unsupported
	log.infof(
		"[BF_GPU/Vulkan] Diagnostics ready: validation=%v label=%v timestamp_pool=%v",
		BF_GPU_STATE.diagnostics.debug.validation_enabled,
		BF_GPU_STATE.diagnostics.debug.label_capability,
		BF_GPU_STATE.diagnostics.debug.timestamp_pool_ready,
	)
	if !diag_gpu_timers_enabled() {
		log.info("[BF_GPU] GPU pass timers disabled (BF_GPU_GPU_TIMERS=0); gpu_ms[] reads 0")
	}
	return true
}

// vulkan_diag_shutdown releases the debug messenger / query pool.
// Invoked from vulkan_shutdown before the device goes away.
vulkan_diag_shutdown :: proc() {
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.initialized do return
	if BF_GPU_STATE.vulkan.device != nil && BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool != nil {
		pool := vk.QueryPool(uintptr(BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool))
		vk.DestroyQueryPool(BF_GPU_STATE.vulkan.device, pool, nil)
	}
	if BF_GPU_STATE.vulkan.instance != nil && BF_GPU_STATE.vulkan.diagnostics_gpu.debug_messenger != nil {
		messenger := vk.DebugUtilsMessengerEXT(uintptr(BF_GPU_STATE.vulkan.diagnostics_gpu.debug_messenger))
		vk.DestroyDebugUtilsMessengerEXT(BF_GPU_STATE.vulkan.instance, messenger, nil)
	}
	BF_GPU_STATE.vulkan.diagnostics_gpu = {}
}

@(private)
DIAG_DEBUG_LOGGER: log.Logger

// vulkan_diag_init_logger captures the active logger for the system-callback
// debug messenger, which cannot reach the runtime context.
vulkan_diag_init_logger :: proc() {
	DIAG_DEBUG_LOGGER = context.logger
}

// vulkan_diag_reset_pool_via_cmd_buffer records a vkCmdResetQueryPool on a
// transient one-shot command buffer, for when hostQueryReset is unavailable.
// Failures are non-fatal; a stale pool only affects the first read of a slot.
vulkan_diag_reset_pool_via_cmd_buffer :: proc(pool: vk.QueryPool, query_count: u32) -> bool {
	if BF_GPU_STATE.vulkan.device == nil || pool == cast(vk.QueryPool)0 || query_count == 0 {
		return false
	}
	// Reuse the first frame's graphics command pool / buffer.
	if len(BF_GPU_STATE.vulkan.frames) > 0 {
		frame := &BF_GPU_STATE.vulkan.frames[0]
		if frame.command_pool != cast(vk.CommandPool)0 && frame.command_buffer != cast(vk.CommandBuffer)uintptr(0) {
			if vk.ResetCommandPool(BF_GPU_STATE.vulkan.device, frame.command_pool, {}) != .SUCCESS {
				return false
			}
			begin_info := vk.CommandBufferBeginInfo {
				sType = .COMMAND_BUFFER_BEGIN_INFO,
				flags = {.ONE_TIME_SUBMIT},
			}
			if vk.BeginCommandBuffer(frame.command_buffer, &begin_info) != .SUCCESS {
				return false
			}
			vk.CmdResetQueryPool(frame.command_buffer, pool, 0, query_count)
			if vk.EndCommandBuffer(frame.command_buffer) != .SUCCESS {
				return false
			}
			return vulkan_submit_graphics_and_wait(frame.command_buffer)
		}
	}
	return false
}

// vulkan_diag_debug_callback bridges driver-side validation messages to the
// logger. Vulkan uses the system calling convention, so it restores the runtime
// context first.
@(private)
vulkan_diag_debug_callback :: proc "system" (
	messageSeverity: vk.DebugUtilsMessageSeverityFlagsEXT,
	messageTypes:   vk.DebugUtilsMessageTypeFlagsEXT,
	pCallbackData:  ^vk.DebugUtilsMessengerCallbackDataEXT,
	pUserData:      rawptr,
) -> b32 {
	context = runtime.default_context()
	_ = pUserData
	_ = messageTypes
	if pCallbackData == nil do return false
	msg := string(pCallbackData.pMessage)
	level: log.Level = .Debug
	switch {
	case .ERROR in messageSeverity:   level = .Error
	case .WARNING in messageSeverity: level = .Warning
	case .INFO in messageSeverity:    level = .Info
	case:                            level = .Debug
	}
	log.logf(level, "%s", msg)
	return false
}

// vulkan_diag_create_debug_messenger attaches the debug-utils callback to the
// live instance. Failure is logged and ignored.
@(private)
vulkan_diag_create_debug_messenger :: proc() -> bool {
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported do return false
	if BF_GPU_STATE.vulkan.instance == nil do return false

	create_info := vk.DebugUtilsMessengerCreateInfoEXT {
		sType = .DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
		messageSeverity     = {(.WARNING), (.ERROR)},
		messageType         = {(.GENERAL), (.VALIDATION), (.PERFORMANCE)},
		pfnUserCallback     = vulkan_diag_debug_callback,
		pUserData           = nil,
	}
	messenger: vk.DebugUtilsMessengerEXT
	result := vk.CreateDebugUtilsMessengerEXT(
		BF_GPU_STATE.vulkan.instance,
		&create_info,
		nil,
		&messenger,
	)
	if result != .SUCCESS {
		log.warnf("[BF_GPU/Vulkan] CreateDebugUtilsMessengerEXT failed: %v", result)
		return false
	}
	BF_GPU_STATE.vulkan.diagnostics_gpu.debug_messenger = rawptr(uintptr(messenger))
	return true
}

// vulkan_diag_probe_debug_utils probes VK_EXT_debug_utils and sets the gate for
// every debug label helper and messenger creation.
vulkan_diag_probe_debug_utils :: proc() {
	if !diag_debug_labels_enabled() {
		BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported = false
		return
	}
	if BF_GPU_STATE.vulkan.instance == nil do return
	raw_data_count: u32 = 0
	result := vk.EnumerateInstanceExtensionProperties(nil, &raw_data_count, nil)
	if result != .SUCCESS || raw_data_count == 0 {
		BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported = false
		return
	}
	props := make([]vk.ExtensionProperties, raw_data_count)
	defer delete(props)
	result = vk.EnumerateInstanceExtensionProperties(nil, &raw_data_count, raw_data(props))
	if result != .SUCCESS {
		BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported = false
		return
	}
	for &p in props {
		name := cstring(&p.extensionName[0])
		if name == "VK_EXT_debug_utils" {
			BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported = true
			// The proc-addr loader pulled CreateDebugUtilsMessengerEXT
			// during load_proc_addresses_instance; we just need to
			// wire the messenger.
			if BF_GPU_DIAG_ENABLE_VALIDATION {
				vulkan_diag_create_debug_messenger()
			}
			return
		}
	}
	BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported = false
}

// vulkan_diag_begin_frame_label wraps vk.CmdBeginDebugUtilsLabelEXT so RenderDoc
// renders nested scopes on the GPU timeline.
vulkan_diag_begin_frame_label :: proc(command_buffer: vk.CommandBuffer, name: cstring, color: [4]f32 = {0.05, 0.55, 0.85, 1.0}) {
	if name != nil do vulkan_aftermath_checkpoint(command_buffer, name)
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported do return
	if cast(rawptr)vk.CmdBeginDebugUtilsLabelEXT == nil do return
	label := vk.DebugUtilsLabelEXT {
		sType      = .DEBUG_UTILS_LABEL_EXT,
		pLabelName = name,
		color      = color,
	}
	vk.CmdBeginDebugUtilsLabelEXT(command_buffer, &label)
}

// vulkan_diag_end_frame_label pairs vulkan_diag_begin_frame_label.
vulkan_diag_end_frame_label :: proc(command_buffer: vk.CommandBuffer) {
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported do return
	if cast(rawptr)vk.CmdEndDebugUtilsLabelEXT == nil do return
	vk.CmdEndDebugUtilsLabelEXT(command_buffer)
}

// vulkan_diag_set_object_name gives resources, shaders and pipelines readable
// names in Nsight Graphics and RenderDoc. No-op unless debug utils is active.
vulkan_diag_set_object_name :: proc(handle: u64, object_type: vk.ObjectType, name: string) {
	if handle == 0 || len(name) == 0 do return
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.debug_utils_supported do return
	if BF_GPU_STATE.vulkan.device == nil do return
	if cast(rawptr)vk.SetDebugUtilsObjectNameEXT == nil do return
	alloc := context.allocator
	cname := strings.clone_to_cstring(name, alloc)
	defer delete(cname, alloc)
	info := vk.DebugUtilsObjectNameInfoEXT {
		sType        = .DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
		objectType   = object_type,
		objectHandle = handle,
		pObjectName  = cname,
	}
	vk.SetDebugUtilsObjectNameEXT(BF_GPU_STATE.vulkan.device, &info)
}

// diag_gpu_timers_enabled reports whether per-pass GPU timestamp writes are
// recorded. On by default; BF_GPU_GPU_TIMERS=0 removes them.
@(private)
DIAG_GPU_TIMERS_ENABLED: bool
@(private)
DIAG_GPU_TIMERS_INIT: bool

@(private)
diag_gpu_timers_enabled :: proc() -> bool {
	if !DIAG_GPU_TIMERS_INIT {
		DIAG_GPU_TIMERS_INIT = true
		env := os.get_env_alloc("BF_GPU_GPU_TIMERS", context.temp_allocator)
		DIAG_GPU_TIMERS_ENABLED = !(env == "0" || env == "off" || env == "false")
	}
	return DIAG_GPU_TIMERS_ENABLED
}

// Consecutive frames whose timestamp reads came back unavailable; after a full
// second the pool is provably unusable and we say so once.
@(private)
DIAG_TIMER_UNAVAILABLE_FRAMES: u32
@(private)
SLOW_FRAME_LOG: int = -1
@(private)
DIAG_TIMER_UNAVAILABLE_REPORTED: bool

// vulkan_diag_write_timestamp records one GPU timestamp into the query pool at
// the matching Timer_Slot for the current frame; the host reads it back in
// vulkan_diag_collect_timestamps.
vulkan_diag_write_timestamp :: proc(command_buffer: vk.CommandBuffer, slot: Timer_Slot) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool_valid do return
	if BF_GPU_STATE.vulkan.device == nil do return
	if command_buffer == nil do return
	if !diag_gpu_timers_enabled() do return
	pool := vk.QueryPool(uintptr(BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool))
	frame_slot := BF_GPU_STATE.vulkan.frame_index * u32(Timer_Slot.COUNT) + u32(slot)
	// A query must be unavailable before vkCmdWriteTimestamp2; reset this slot
	// on the recording command buffer immediately before use.
	vk.CmdResetQueryPool(command_buffer, pool, frame_slot, 1)
	stage: vk.PipelineStageFlags2 = {.BOTTOM_OF_PIPE}
	vk.CmdWriteTimestamp2(command_buffer, stage, pool, frame_slot)
}

// vulkan_diag_reset_timestamp clears the slot's query without writing it, so a
// compute-queue pass cannot leave a stale value that reads as a fresh one.
vulkan_diag_reset_timestamp :: proc(command_buffer: vk.CommandBuffer, slot: Timer_Slot) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool_valid do return
	if BF_GPU_STATE.vulkan.device == nil do return
	if command_buffer == nil do return
	if !diag_gpu_timers_enabled() do return
	pool := vk.QueryPool(uintptr(BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool))
	frame_slot := BF_GPU_STATE.vulkan.frame_index * u32(Timer_Slot.COUNT) + u32(slot)
	vk.CmdResetQueryPool(command_buffer, pool, frame_slot, 1)
}

@(private)
VKPROF_DIAG: bool
@(private)
VKPROF_DIAG_INIT: bool

@(private)
vkprof_diag_on :: proc() -> bool {
	if !VKPROF_DIAG_INIT {
		VKPROF_DIAG_INIT = true
		VKPROF_DIAG = len(os.get_env_alloc("BF_GPU_VKPROF", context.temp_allocator)) > 0
	}
	return VKPROF_DIAG
}

// vulkan_diag_collect_timestamps reads back the oldest completed slot's
// timestamps, converts them via timestampPeriod, and rolls the deltas into the
// GPU Stage_Timing rings.
vulkan_diag_collect_timestamps :: proc(frame_index: u64) {
	if !BF_GPU_STATE.diagnostics.initialized do return
	if !BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool_valid do return
	if BF_GPU_STATE.vulkan.device == nil do return
	if BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns == 0 do return

	// Probe mode: force every in-flight submission to finish so the query
	// results are guaranteed available. This serializes the GPU (destroying
	// perf) but is exactly what we want when measuring per-pass cost.
	if render_probe_enabled() {
		vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}

	pool := vk.QueryPool(uintptr(BF_GPU_STATE.vulkan.diagnostics_gpu.query_pool))
	if render_probe_enabled() || vkprof_diag_on() {
		vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
		pslot := BF_GPU_STATE.vulkan.frame_index * u32(Timer_Slot.COUNT)
		kinds := [int(Timer_Slot.COUNT)][2]u64{}
		// DeviceWaitIdle above already completed every submission, so nothing here
		// needs WAIT; asking for it would block forever on a reset-only slot.
		for i in 0 ..< int(Timer_Slot.COUNT) {
			d: [2]u64 = {}
			vk.GetQueryPoolResults(
				BF_GPU_STATE.vulkan.device, pool, pslot + u32(i), 1, size_of(d), &d[0],
				2 * size_of(u64), {._64, .WITH_AVAILABILITY},
			)
			kinds[i][0] = d[0]
			kinds[i][1] = d[1]
		}
		begin_t := kinds[0][0]
		fmt.eprintfln("[QPROF] f=%d up=%.2f(av%d) cull=%.2f(av%d) trad=%.2f(av%d) sub=%.2f(av%d) total=%.2f",
			frame_index,
			f64(kinds[1][0]-begin_t)*f64(BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns)/1e6, kinds[1][1],
			f64(kinds[2][0]-begin_t)*f64(BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns)/1e6, kinds[2][1],
			f64(kinds[3][0]-begin_t)*f64(BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns)/1e6, kinds[3][1],
			f64(kinds[5][0]-begin_t)*f64(BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns)/1e6, kinds[5][1],
			f64(kinds[5][0]-begin_t)*f64(BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns)/1e6)
	}

	// Called at the top of vulkan_frame, immediately after the wait on this
	// slot's previous timeline value, so its query results are available and
	// this is the only window in which they can be read.
	slot := BF_GPU_STATE.vulkan.frame_index
	frame_slot := slot * u32(Timer_Slot.COUNT)
	// Read value + availability one query at a time. Skipped passes leave no
	// click; a range read then returns NOT_READY forever on some drivers, and a
	// WAIT read stalls seconds.
	values: [int(Timer_Slot.COUNT)]u64
	has:    [int(Timer_Slot.COUNT)]bool
	first_result: vk.Result = .SUCCESS
	for i in 0 ..< int(Timer_Slot.COUNT) {
		// The 64-bit flag is required: without it the layout is a 32-bit value
		// followed by the 32-bit availability word, and reading availability at
		// offset 8 reports every timestamp as unavailable (seen on Intel UHD).
		d: [2]u64 = {}
		r := vk.GetQueryPoolResults(
			BF_GPU_STATE.vulkan.device,
			pool,
			frame_slot + u32(i),
			1,
			size_of(d),
			&d[0],
			2 * size_of(u64),
			{._64, .WITH_AVAILABILITY},
		)
		if i == 0 do first_result = r
		if r == .SUCCESS && d[1] != 0 {
			values[i] = d[0]
			has[i] = true
		}
		if render_probe_enabled() && frame_index % 5 == 0 && i == 0 {
			fmt.eprintfln("[GPUPROF] raw begin r=%v avail=%d val=%d", r, d[1], d[0])
		}
	}

	// A pool that never yields an available result is a driver limitation, not
	// a quiet frame. Report it once per process.
	if diag_gpu_timers_enabled() {
		any_available := false
		for h in has {
			if h {
				any_available = true
				break
			}
		}
		if any_available {
			DIAG_TIMER_UNAVAILABLE_FRAMES = 0
		} else {
			DIAG_TIMER_UNAVAILABLE_FRAMES += 1
			if !DIAG_TIMER_UNAVAILABLE_REPORTED && DIAG_TIMER_UNAVAILABLE_FRAMES >= 60 {
				DIAG_TIMER_UNAVAILABLE_REPORTED = true
				fmt.printfln(
					"[BF_GPU] GPU pass timers recorded but never readable (first result=%v, period=%.3f ns); gpu_ms will read 0",
					first_result,
					BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns,
				)
			}
		}
	}

	period := BF_GPU_STATE.vulkan.diagnostics_gpu.timestamp_period_ns
	if period == 0 do period = 1.0

	if render_probe_enabled() && frame_index % 5 == 0 {
		has_count := 0
		for h in has {
			if h do has_count += 1
		}
		fmt.eprintfln("[GPUPROF] read f=%d period=%.4f has=%d begin=%v submit=%v",
			frame_index, period, has_count,
			has[int(DIAG_TIMER_BEGIN_IDX)], has[int(DIAG_TIMER_SUBMIT_END_IDX)])
	}

	tick_ns :: #force_inline proc(start, end: u64, period: f32) -> u64 {
		if end < start do return 0
		return u64(f32(end - start) * period)
	}
	// BF_GPU_SLOW_FRAME_LOG=1: dump per-boundary GPU timestamps whenever the read
	// back frame took longer than 50 ms, to find the pass that stalled.
	if diag_env_flag("BF_GPU_SLOW_FRAME_LOG", &SLOW_FRAME_LOG) && has[int(Timer_Slot.Begin)] {
		span := u64(0)
		if has[int(Timer_Slot.Submit_End)] {
			span = tick_ns(values[int(Timer_Slot.Begin)], values[int(Timer_Slot.Submit_End)], period)
		}
		if span > 50_000_000 {
			sb := strings.builder_make(context.temp_allocator)
			for i in 1 ..< int(Timer_Slot.COUNT) {
				if !has[i] do continue
				fmt.sbprintf(
					&sb, " %s=%.1f",
					DIAG_TIMER_LABELS[i],
					f64(tick_ns(values[int(Timer_Slot.Begin)], values[i], period)) / 1.0e6,
				)
			}
			fmt.eprintfln("[SLOWFRAME] slotf=%d span=%.1f%s", frame_index, f64(span) / 1.0e6, strings.to_string(sb))
		}
	}
	// Duration since the previous recorded boundary. A skipped pass leaves no
	// click, so the interval simply spans from the last boundary that ran.
	delta :: #force_inline proc(values: ^[int(Timer_Slot.COUNT)]u64, has: ^[int(Timer_Slot.COUNT)]bool, end: int, period: f32) -> u64 {
		if !has[end] do return 0
		for j := end - 1; j >= 0; j -= 1 {
			if has[j] do return tick_ns(values[j], values[end], period)
		}
		return 0
	}

	upload_ns  := delta(&values, &has, int(DIAG_TIMER_UPLOAD_END_IDX),      period)
	mesh_ns    := delta(&values, &has, int(DIAG_TIMER_MESHLET_END_IDX),     period)
	submit_ns  := delta(&values, &has, int(DIAG_TIMER_SUBMIT_END_IDX),      period)

	// Culling and traditional keep their cumulative definitions (Begin -> end of
	// shade culling, and shade culling -> end of traditional) so added phase
	// timers never shift the headline numbers.
	culling_ns: u64
	trad_ns: u64
	if has[int(DIAG_TIMER_BEGIN_IDX)] && has[int(DIAG_TIMER_CULLING_END_IDX)] {
		culling_ns = tick_ns(values[int(DIAG_TIMER_BEGIN_IDX)], values[int(DIAG_TIMER_CULLING_END_IDX)], period)
	}
	if has[int(DIAG_TIMER_TRADITIONAL_END_IDX)] {
		if has[int(DIAG_TIMER_CULLING_END_IDX)] {
			trad_ns = tick_ns(values[int(DIAG_TIMER_CULLING_END_IDX)], values[int(DIAG_TIMER_TRADITIONAL_END_IDX)], period)
		} else if has[int(DIAG_TIMER_BEGIN_IDX)] {
			trad_ns = tick_ns(values[int(DIAG_TIMER_BEGIN_IDX)], values[int(DIAG_TIMER_TRADITIONAL_END_IDX)], period)
		}
	}

	// Phase timers inside the culling and traditional intervals. These read
	// absolute ticks from the frame anchors so adding phases never changes the
	// cumulative culling/traditional numbers. In the no-prepass fallback the
	// prepass/HiZ timestamps reset, so their phases report 0.
	//   prepass = frame begin -> prepass end (DepthPrepass.HZB geometry pass)
	//   hiz     = prepass end  -> Hi-Z end
	//   cull    = Hi-Z end     -> shade culling end (the culling compute chain)
	//   shadow  = shade cull end -> shadow end
	prepass_ns: u64
	hiz_ns: u64
	cull_ns: u64
	shadow_ns: u64
	if has[int(DIAG_TIMER_BEGIN_IDX)] && has[int(Timer_Slot.Prepass_End)] {
		prepass_ns = tick_ns(values[int(DIAG_TIMER_BEGIN_IDX)], values[int(Timer_Slot.Prepass_End)], period)
	}
	if has[int(Timer_Slot.Prepass_End)] && has[int(Timer_Slot.HiZ_End)] {
		hiz_ns = tick_ns(values[int(Timer_Slot.Prepass_End)], values[int(Timer_Slot.HiZ_End)], period)
	}
	if has[int(Timer_Slot.HiZ_End)] && has[int(DIAG_TIMER_CULLING_END_IDX)] {
		cull_ns = tick_ns(values[int(Timer_Slot.HiZ_End)], values[int(DIAG_TIMER_CULLING_END_IDX)], period)
	}
	if has[int(DIAG_TIMER_CULLING_END_IDX)] && has[int(Timer_Slot.Shadow_End)] {
		shadow_ns = tick_ns(values[int(DIAG_TIMER_CULLING_END_IDX)], values[int(Timer_Slot.Shadow_End)], period)
	}

	// This slot's previous submission is MAX_FRAMES_IN_FLIGHT frames old; pair
	// the culling time with the Morton decision that produced it.
	if has[int(DIAG_TIMER_CULLING_END_IDX)] && frame_index >= u64(MAX_FRAMES_IN_FLIGHT) {
		vulkan_morton_autotune_sample(frame_index - u64(MAX_FRAMES_IN_FLIGHT), culling_ns)
	}
	present_ns := u64(0)
	total_ns: u64
	if has[int(DIAG_TIMER_BEGIN_IDX)] && has[int(DIAG_TIMER_SUBMIT_END_IDX)] {
		total_ns = tick_ns(values[int(DIAG_TIMER_BEGIN_IDX)], values[int(DIAG_TIMER_SUBMIT_END_IDX)], period)
	}
	render_ns  := culling_ns + trad_ns + mesh_ns

	d := &BF_GPU_STATE.diagnostics
	ring_index := u32(frame_index % u64(DIAG_FRAME_HISTORY))

	d.gpu.culling_ns.ns[ring_index]     = culling_ns
	d.gpu.cull_ns.ns[ring_index]        = cull_ns
	d.gpu.prepass_ns.ns[ring_index]     = prepass_ns
	d.gpu.hiz_ns.ns[ring_index]         = hiz_ns
	d.gpu.shadow_ns.ns[ring_index]      = shadow_ns
	d.gpu.upload_ns.ns[ring_index]      = upload_ns
	d.gpu.traditional_ns.ns[ring_index] = trad_ns
	d.gpu.meshlet_ns.ns[ring_index]     = mesh_ns
	d.gpu.submit_ns.ns[ring_index]      = submit_ns
	d.gpu.present_ns.ns[ring_index]     = present_ns
	d.gpu.total_ns.ns[ring_index]       = total_ns
	d.gpu.render_ns.ns[ring_index]      = render_ns

	set_index :: #force_inline proc(stage: ^Stage_Timing, ring_index: u32, frame_index: u64) {
		stage.index = ring_index
		if u64(stage.filled) < frame_index + 1 {
			stage.filled = min(u32(frame_index + 1), u32(DIAG_FRAME_HISTORY))
		}
	}
	set_index(&d.gpu.culling_ns,     ring_index, frame_index)
	set_index(&d.gpu.cull_ns,        ring_index, frame_index)
	set_index(&d.gpu.prepass_ns,     ring_index, frame_index)
	set_index(&d.gpu.hiz_ns,         ring_index, frame_index)
	set_index(&d.gpu.shadow_ns,      ring_index, frame_index)
	set_index(&d.gpu.upload_ns,      ring_index, frame_index)
	set_index(&d.gpu.traditional_ns, ring_index, frame_index)
	set_index(&d.gpu.meshlet_ns,     ring_index, frame_index)
	set_index(&d.gpu.submit_ns,      ring_index, frame_index)
	set_index(&d.gpu.present_ns,     ring_index, frame_index)
	set_index(&d.gpu.total_ns,       ring_index, frame_index)
	set_index(&d.gpu.render_ns,      ring_index, frame_index)

	if render_probe_enabled() && (total_ns > 0 || trad_ns > 0) {
		fmt.eprintfln(
			"[GPUPROF] f=%d upload=%.2f culling=%.2f traditional=%.2f meshlet=%.2f submit=%.2f total=%.2f",
			frame_index, f64(upload_ns) / 1.0e6, f64(culling_ns) / 1.0e6,
			f64(trad_ns) / 1.0e6, f64(mesh_ns) / 1.0e6,
			f64(submit_ns) / 1.0e6, f64(total_ns) / 1.0e6,
		)
	}
}

// Baseline capture and regression thresholds. A reference run writes the
// metrics with BF_GPU_BASELINE_WRITE=1; later runs compare against that file
// with BF_GPU_BASELINE=<path> (or =1 for <exe_dir>/bf_gpu_baseline.txt). A
// metric growing by more than BF_GPU_REGRESSION_PCT (default 20%) marks the
// run regressed. The file is plain key=value, written and read by this code.

BASELINE_DEFAULT_FILE :: "bf_gpu_baseline.txt"
BASELINE_DEFAULT_THRESHOLD_PCT :: f32(20.0)

Baseline_Metrics :: struct {
	frame_ms:         f32,
	draw_calls:       f32,
	gpu_mb:           f32,
	upload_mb:        f32,
	model_candidates: f32,
	model_visible:    f32,
	record_ms:        f32,
	gpu_wait_ms:      f32,
}

@(private)
BASELINE_ENV_READ: bool
@(private)
BASELINE_WRITE_MODE: bool
@(private)
BASELINE_COMPARE_MODE: bool
@(private)
BASELINE_PATH: string
@(private)
BASELINE_THRESHOLD: f32 = BASELINE_DEFAULT_THRESHOLD_PCT
@(private)
BASELINE_VALUES: Baseline_Metrics
@(private)
BASELINE_READ_DONE: bool
@(private)
BASELINE_HAVE_VALUES: bool
@(private)
BASELINE_LOGGED_REGRESSION: bool

diag_baseline_default_path :: proc(allocator := context.allocator) -> string {
	return diag_executable_file(BASELINE_DEFAULT_FILE, allocator)
}

diag_baseline_env :: proc(value: string) -> bool {
	return len(value) > 0 && value != "0" && value != "off" && value != "false" && value != "FALSE"
}

@(private)
diag_baseline_read_env :: proc() {
	if BASELINE_ENV_READ do return
	BASELINE_ENV_READ = true

	if v, ok := os.lookup_env_alloc("BF_GPU_BASELINE_WRITE", context.allocator); ok {
		defer delete(v, context.allocator)
		if diag_baseline_env(v) {
			BASELINE_WRITE_MODE = true
			BASELINE_PATH = (v == "1" || v == "true" || v == "TRUE" || v == "yes") ? diag_baseline_default_path() : strings.clone(v)
		}
	}

	if v, ok := os.lookup_env_alloc("BF_GPU_BASELINE", context.allocator); ok {
		defer delete(v, context.allocator)
		if diag_baseline_env(v) {
			BASELINE_COMPARE_MODE = true
			if BASELINE_PATH == "" {
				BASELINE_PATH = (v == "1" || v == "true" || v == "TRUE" || v == "yes") ? diag_baseline_default_path() : strings.clone(v)
			}
		}
	}

	if v, ok := os.lookup_env_alloc("BF_GPU_REGRESSION_PCT", context.allocator); ok {
		defer delete(v, context.allocator)
		if pct, parsed := strconv.parse_f32(v); parsed && pct > 0 {
			BASELINE_THRESHOLD = pct
		}
	}
}

@(private)
diag_baseline_metrics :: proc(d: ^Renderer_Diagnostics) -> Baseline_Metrics {
	m: Baseline_Metrics
	m.frame_ms = f32(ms_at(d.cpu.total_frame))
	m.draw_calls = f32(val_at(d.indirect.compact_draws))
	if m.draw_calls == 0 do m.draw_calls = f32(val_at(d.indirect.total_cmds))
	m.gpu_mb = f32(f64(d.gpu_memory.used_bytes) / (1024.0 * 1024.0))
	m.upload_mb = f32(f64(val_at(d.upload.bytes_submitted)) / (1024.0 * 1024.0))
	m.model_candidates = f32(val_at(d.culling.model_candidates))
	m.model_visible = f32(val_at(d.culling.model_visible))
	m.record_ms = f32(ms_at(d.cpu.record))
	m.gpu_wait_ms = f32(ms_at(d.cpu.gpu_wait))
	return m
}

@(private)
diag_baseline_parse :: proc(data: []u8) -> (Baseline_Metrics, bool) {
	m: Baseline_Metrics
	text := string(data)
	for line in strings.split_lines_iterator(&text) {
		trimmed := strings.trim_space(line)
		if len(trimmed) == 0 || trimmed[0] == '#' do continue
		sep := strings.index_byte(trimmed, '=')
		if sep <= 0 do continue
		key := strings.trim_space(trimmed[:sep])
		value := strings.trim_space(trimmed[sep + 1:])
		f, ok := strconv.parse_f32(value)
		if !ok do continue
		switch key {
		case "frame_ms":         m.frame_ms = f
		case "draw_calls":       m.draw_calls = f
		case "gpu_mb":           m.gpu_mb = f
		case "upload_mb":        m.upload_mb = f
		case "model_candidates": m.model_candidates = f
		case "model_visible":    m.model_visible = f
		case "record_ms":        m.record_ms = f
		case "gpu_wait_ms":      m.gpu_wait_ms = f
		}
	}
	return m, m.frame_ms > 0 || m.draw_calls > 0 || m.gpu_mb > 0
}

@(private)
diag_baseline_write :: proc(path: string, m: Baseline_Metrics) {
	text := fmt.aprintf(
		"# BF_GPU baseline (generated by BF_GPU_BASELINE_WRITE=1)\n" +
		"frame_ms=%.4f\ndraw_calls=%.2f\ngpu_mb=%.4f\nupload_mb=%.4f\nmodel_candidates=%.2f\nmodel_visible=%.2f\nrecord_ms=%.4f\ngpu_wait_ms=%.4f\n",
		f64(m.frame_ms), f64(m.draw_calls), f64(m.gpu_mb), f64(m.upload_mb),
		f64(m.model_candidates), f64(m.model_visible), f64(m.record_ms), f64(m.gpu_wait_ms),
	)
	defer delete(text)
	if err := os.write_entire_file(path, transmute([]u8)text); err != nil {
		fmt.printfln("[BF_GPU] baseline: write %s failed: %v", path, err)
	}
}

@(private)
diag_baseline_delta_pct :: proc(current, baseline: f32) -> f32 {
	if baseline <= 0 do return 0
	return (current - baseline) / baseline * 100.0
}

// diag_baseline_update writes or compares the baseline. Called from
// diag_maybe_tick on the log-dump cadence so it never runs per frame.
diag_baseline_update :: proc() {
	diag_baseline_read_env()
	if !BASELINE_WRITE_MODE && !BASELINE_COMPARE_MODE do return

	diag_lock()
	defer diag_unlock()
	d := &BF_GPU_STATE.diagnostics

	d.baseline.configured = true
	d.baseline.write_mode = BASELINE_WRITE_MODE
	d.baseline.threshold_pct = BASELINE_THRESHOLD

	current := diag_baseline_metrics(d)

	if BASELINE_WRITE_MODE {
		diag_baseline_write(BASELINE_PATH, current)
		d.baseline.valid = false
	}

	if !BASELINE_COMPARE_MODE do return

	if !BASELINE_READ_DONE {
		BASELINE_READ_DONE = true
		if data, err := os.read_entire_file(BASELINE_PATH, context.allocator); err == nil {
			values, valid := diag_baseline_parse(data)
			delete(data)
			if valid {
				BASELINE_VALUES = values
				BASELINE_HAVE_VALUES = true
			}
		} else {
			fmt.printfln("[BF_GPU] baseline: cannot read %s; comparison disabled", BASELINE_PATH)
		}
	}
	if !BASELINE_HAVE_VALUES do return

	b := BASELINE_VALUES
	d.baseline.valid = true
	d.baseline.frame_ms = b.frame_ms
	d.baseline.draw_calls = b.draw_calls
	d.baseline.gpu_mb = b.gpu_mb
	d.baseline.upload_mb = b.upload_mb
	d.baseline.record_ms = b.record_ms
	d.baseline.gpu_wait_ms = b.gpu_wait_ms
	d.baseline.frame_ms_pct = diag_baseline_delta_pct(current.frame_ms, b.frame_ms)
	d.baseline.draw_calls_pct = diag_baseline_delta_pct(current.draw_calls, b.draw_calls)
	d.baseline.gpu_mb_pct = diag_baseline_delta_pct(current.gpu_mb, b.gpu_mb)
	d.baseline.upload_mb_pct = diag_baseline_delta_pct(current.upload_mb, b.upload_mb)
	d.baseline.record_ms_pct = diag_baseline_delta_pct(current.record_ms, b.record_ms)
	d.baseline.gpu_wait_ms_pct = diag_baseline_delta_pct(current.gpu_wait_ms, b.gpu_wait_ms)

	regressed :=
		d.baseline.frame_ms_pct > BASELINE_THRESHOLD ||
		d.baseline.draw_calls_pct > BASELINE_THRESHOLD ||
		d.baseline.gpu_mb_pct > BASELINE_THRESHOLD ||
		d.baseline.upload_mb_pct > BASELINE_THRESHOLD ||
		d.baseline.record_ms_pct > BASELINE_THRESHOLD ||
		d.baseline.gpu_wait_ms_pct > BASELINE_THRESHOLD
	d.baseline.regressed = regressed

	if regressed && !BASELINE_LOGGED_REGRESSION {
		BASELINE_LOGGED_REGRESSION = true
		fmt.printfln(
			"[BF_GPU] baseline regression (>%.1f%%): frame=%.2f%% record=%.2f%% gpu_wait=%.2f%% draws=%.2f%% gpu=%.2f%% upload=%.2f%%",
			f64(BASELINE_THRESHOLD),
			f64(d.baseline.frame_ms_pct), f64(d.baseline.record_ms_pct),
			f64(d.baseline.gpu_wait_ms_pct), f64(d.baseline.draw_calls_pct),
			f64(d.baseline.gpu_mb_pct), f64(d.baseline.upload_mb_pct),
		)
	}
}
