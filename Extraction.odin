// BF_GPU/Extraction.odin
//
// The ECS -> Render_Scene extraction contract: the ONLY place BF_GPU reads
// BF_ECS. Required components: Transform + Render_Model (with .Visible and not
// .Hidden). Optional: Render_Material_Override, Chunk_Membership, Spatial_Bounds,
// Spatial_State. Asset ids resolve through GPU_Resource_Store; an unresolved
// asset is flagged .Pending_Asset and re-resolved next frame.
//
// Extraction walks only the BF_ECS chunk index's visible / active chunks (or an
// explicit entity list), never the whole world. Each contributing entity keeps a
// stable renderer slot; every frame produces added / updated / removed sets that
// GPU_Scene consumes (see Scene.odin).
//
// Runs in three phases: Plan (sequential chunk walk, reserves staging ranges),
// Stage (parallel per-chunk entity reads, no Render_Scene mutation) and Merge
// (sequential slot assignment in canonical chunk order).

package BF_GPU

import "base:runtime"
import "core:log"
import "core:math"
import "core:os"
import "core:time"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"

// Component access: the concrete ODE table plus the type-erased accessors the
// BF_ECS registry publishes. Resolving through the registry keeps the component
// -> storage mapping owned by BF_ECS.
Component_Access :: struct {
	table: rawptr,
	get:   ECS.Component_Get_Proc,
	has:   ECS.Component_Has_Proc,
}

component_access_valid :: #force_inline proc(access: Component_Access) -> bool {
	return access.table != nil && access.get != nil
}

component_access_get :: #force_inline proc(
	$T: typeid,
	access: Component_Access,
	entity: ECS.Entity,
) -> ^T {
	if access.table == nil do return nil
	// Static typed access: the table is the concrete ODE Table(T) bound by
	// component_access_bind, so no type-erased indirect call is needed.
	return ECS.component_get_typed(T, access.table, entity)
}

// Databases searched, in order, when resolving a component binding. The first
// database that holds a binding for the type wins.
EXTRACTION_DATABASE_ORDER :: []ECS.Database_Kind{.Gameplay, .Spatial, .Editor, .Custom}

component_access_bind :: proc(
	$T: typeid,
	world: ^ECS.World,
	order: []ECS.Database_Kind = EXTRACTION_DATABASE_ORDER,
) -> Component_Access {
	if world == nil do return {}
	descriptor := ECS.component_find_by_type(T, &world.registry)
	if descriptor == nil do return {}
	for kind in order {
		binding := ECS.component_binding_find(descriptor, kind)
		if binding != nil && binding.table != nil {
			return Component_Access{table = binding.table, get = binding.get, has = binding.has}
		}
	}
	return {}
}

//* BINDINGS
Extraction_Bindings :: struct {
	transform:         Component_Access,
	render_model:      Component_Access,
	material_override: Component_Access,
	chunk_membership:  Component_Access,
	spatial_bounds:    Component_Access,
	spatial_state:     Component_Access,
	camera:            Component_Access,
	camera_active:     Component_Access,
	light:             Component_Access,
	particle_emitter:  Component_Access,
	bound:             bool,
}

// Resolves every component the contract mentions. Fails only when one of the two
// required components is missing.
extraction_bindings_resolve :: proc(bindings: ^Extraction_Bindings, world: ^ECS.World) -> bool {
	if bindings == nil || world == nil do return false

	bindings.transform = component_access_bind(ECS.Transform, world)
	bindings.render_model = component_access_bind(ECS.Render_Model, world)
	bindings.material_override = component_access_bind(ECS.Render_Material_Override, world)
	bindings.chunk_membership = component_access_bind(ECS.Chunk_Membership, world)
	bindings.spatial_bounds = component_access_bind(ECS.Spatial_Bounds, world)
	bindings.spatial_state = component_access_bind(ECS.Spatial_State, world)
	bindings.camera = component_access_bind(ECS.Camera, world)
	bindings.camera_active = component_access_bind(ECS.Camera_Active, world)
	bindings.light = component_access_bind(ECS.Light, world)
	bindings.particle_emitter = component_access_bind(ECS.Particle_Emitter, world)

	bindings.bound =
		component_access_valid(bindings.transform) && component_access_valid(bindings.render_model)
	return bindings.bound
}

//* SOURCE
Extraction_Scope :: enum u8 {
	// Chunks flagged .Visible in the BF_ECS chunk index (default).
	Visible_Chunks,
	// Chunks flagged .Active; a superset used by editor / debug views.
	Active_Chunks,
	// Caller-provided entity list; no chunk walk.
	Explicit_Entities,
}

Extraction_Source :: struct {
	world:         ^ECS.World,
	store:         ^GPU_Resource_Store,
	bindings:      Extraction_Bindings,
	scope:         Extraction_Scope,
	// Used by Extraction_Scope.Explicit_Entities.
	entities:      []ECS.Entity,
	// Cameras are never chunk-derived: the renderer owns the camera set and
	// the active-camera choice. See Renderer.odin.
	cameras:       []ECS.Entity,
	// Lights are likewise renderer-owned (registration list), so a fixture
	// with no Render_Model still reaches extraction. See Renderer.odin.
	lights:        []ECS.Entity,
	// Particle emitters are renderer-owned for the same reason.
	particles:     []ECS.Entity,
	main_camera:   ECS.Entity,
	active_camera: ECS.Entity,
	viewport_w:    f32,
	viewport_h:    f32,
}

// A zero-valued Entity is a *valid* entity (index 0, generation 0), so the
// camera designations must be explicitly cleared. Always build a source through
// this.
extraction_source_init :: proc(src: ^Extraction_Source, world: ^ECS.World, store: ^GPU_Resource_Store) {
	if src == nil do return
	src.world = world
	src.store = store
	src.scope = .Visible_Chunks
	src.main_camera = ECS.ENTITY_INVALID
	src.active_camera = ECS.ENTITY_INVALID
}

//* STATS
Extraction_Stats :: struct {
	chunks_visited:     u32,
	entities_visited:   u32,
	instances_added:    u32,
	instances_updated:  u32,
	instances_retained: u32,
	// Subset of instances_retained that took the read-only fast path.
	instances_unchanged: u32,
	instances_removed:  u32,
	// Chunks whose content version matched, so merge replayed their previous list.
	chunks_skipped:     u32,
	cameras:            u32,
	lights:             u32,
	particles:          u32,
	skipped_not_renderable: u32,
	skipped_hidden:     u32,
	pending_assets:     u32,
	// Per-stage wall clock (ns). chunk_walk is the Plan phase; entity_extract is
	// the longest stripe (parallel cost, not summed CPU work); sweep covers slot
	// retirement. Diagnostics only.
	chunk_walk_ns:     u64,
	entity_extract_ns: u64,
	sweep_ns:          u64,
}

// Contributes one Render_Scene slot for as long as the entity qualifies; a
// stable slot keeps per-slot GPU state valid across frames.
//* LIFECYCLE
RENDER_SCENE_DEFAULT_CAPACITY :: 1024

render_scene_init :: proc(
	scene: ^Render_Scene,
	allocator := context.allocator,
	capacity: int = RENDER_SCENE_DEFAULT_CAPACITY,
) {
	if scene == nil do return
	scene.allocator = allocator
	scene.instances = make([dynamic]Render_Instance, 0, capacity, allocator)
	scene.origins = make([dynamic]Render_Instance_Origin, 0, capacity, allocator)
	scene.transforms = make([dynamic]Render_Transform, 0, capacity, allocator)
	scene.spatial = make([dynamic]Render_Spatial_Metadata, 0, capacity, allocator)
	scene.lights = make([dynamic]Render_Light, 0, 64, allocator)
	scene.cameras = make([dynamic]Render_Camera, 0, 8, allocator)
	scene.particles = make([dynamic]Render_Particle, 0, 16, allocator)
	scene.chunks = make([dynamic]Render_Chunk, 0, 64, allocator)
	scene.chunk_instances = make([dynamic]u32, 0, capacity, allocator)
	scene.prev_chunks = make([dynamic]Render_Chunk, 0, 64, allocator)
	scene.prev_chunk_instances = make([dynamic]u32, 0, capacity, allocator)
	scene.entity_to_instance = make([]Render_Instance_ID, max(capacity, 1024), allocator)
	scene.free_slots = make([dynamic]u32, 0, 64, allocator)
	scene.added = make([dynamic]Render_Instance_ID, 0, 64, allocator)
	scene.updated = make([dynamic]Render_Instance_ID, 0, capacity, allocator)
	scene.removed = make([dynamic]Render_Removal, 0, 64, allocator)
	scene.main_camera = INVALID_INDEX
	scene.active_camera = INVALID_INDEX
	scene.main_camera_entity = ECS.ENTITY_INVALID
	scene.active_camera_entity = ECS.ENTITY_INVALID
}

render_scene_destroy :: proc(scene: ^Render_Scene) {
	if scene == nil do return
	delete(scene.instances)
	delete(scene.origins)
	delete(scene.transforms)
	delete(scene.spatial)
	delete(scene.lights)
	delete(scene.cameras)
	delete(scene.particles)
	delete(scene.chunks)
	delete(scene.chunk_instances)
	delete(scene.prev_chunks)
	delete(scene.prev_chunk_instances)
	delete(scene.entity_to_instance, scene.allocator)
	delete(scene.free_slots)
	delete(scene.added)
	delete(scene.updated)
	delete(scene.removed)
	scene^ = {}
}

render_scene_is_valid :: #force_inline proc(scene: ^Render_Scene) -> bool {
	return scene != nil && scene.allocator.procedure != nil
}

// Retires every slot without producing removal records. Used when the world
// goes away entirely; the GPU representation is expected to be reset too.
render_scene_reset :: proc(scene: ^Render_Scene) {
	if !render_scene_is_valid(scene) do return
	clear(&scene.instances)
	clear(&scene.origins)
	clear(&scene.transforms)
	clear(&scene.spatial)
	clear(&scene.lights)
	clear(&scene.cameras)
	clear(&scene.particles)
	clear(&scene.chunks)
	clear(&scene.chunk_instances)
	clear(&scene.prev_chunks)
	clear(&scene.prev_chunk_instances)
	for &slot in scene.entity_to_instance do slot = RENDER_INSTANCE_INVALID
	clear(&scene.free_slots)
	clear(&scene.added)
	clear(&scene.updated)
	clear(&scene.removed)
	scene.live_count = 0
	scene.static_count = 0
	scene.pending_asset_count = 0
	scene.main_camera = INVALID_INDEX
	scene.active_camera = INVALID_INDEX
	scene.main_camera_entity = ECS.ENTITY_INVALID
	scene.active_camera_entity = ECS.ENTITY_INVALID
}

render_scene_instance :: #force_inline proc(
	scene: ^Render_Scene,
	id: Render_Instance_ID,
) -> ^Render_Instance {
	if !render_scene_is_valid(scene) || id == RENDER_INSTANCE_INVALID do return nil
	index := render_instance_index(id)
	if int(index) >= len(scene.instances) do return nil
	return &scene.instances[index]
}

render_scene_find :: #force_inline proc(
	scene: ^Render_Scene,
	entity: ECS.Entity,
) -> Render_Instance_ID {
	if !render_scene_is_valid(scene) do return RENDER_INSTANCE_INVALID
	return render_scene_entity_slot(scene, entity)
}

// Dense entity -> slot lookup. Out-of-range ids (an entity created after the
// scene's initial capacity) simply read as invalid. The stored slot's entity is
// validated so a recycled ix with a new generation does not alias the old slot.
render_scene_entity_slot :: #force_inline proc(
	scene: ^Render_Scene,
	entity: ECS.Entity,
) -> Render_Instance_ID {
	if entity == ECS.ENTITY_INVALID do return RENDER_INSTANCE_INVALID
	if entity.ix < 0 || entity.ix >= len(scene.entity_to_instance) {
		return RENDER_INSTANCE_INVALID
	}
	id := scene.entity_to_instance[entity.ix]
	if id == RENDER_INSTANCE_INVALID do return RENDER_INSTANCE_INVALID
	slot := render_instance_index(id)
	if int(slot) >= len(scene.instances) do return RENDER_INSTANCE_INVALID
	if scene.instances[slot].entity != entity do return RENDER_INSTANCE_INVALID
	return id
}

@(private = "file")
render_scene_ensure_entity_capacity :: proc(scene: ^Render_Scene, eid_ix: int) -> bool {
	if eid_ix < 0 do return false
	if eid_ix < len(scene.entity_to_instance) do return true

	new_cap := max(len(scene.entity_to_instance), 64)
	for new_cap <= eid_ix do new_cap *= 2

	old := scene.entity_to_instance
	scene.entity_to_instance = make([]Render_Instance_ID, new_cap, scene.allocator)
	copy(scene.entity_to_instance, old)
	delete(old, scene.allocator)
	return true
}

@(private = "file")
render_scene_set_entity_slot :: proc(
	scene: ^Render_Scene,
	entity: ECS.Entity,
	id: Render_Instance_ID,
) {
	if !render_scene_ensure_entity_capacity(scene, entity.ix) do return
	scene.entity_to_instance[entity.ix] = id
}

//* EXTRACTION
//
// Plan reserves a staging range per chunk. Chunks are filled in parallel by a
// dynamic work-stealing pass over plan.chunks without touching Render_Scene.
// Merge assigns slots in canonical chunk order, writes the Render_Scene arrays
// plus change sets, then sweeps and extracts cameras / lights.

// Chunks per work-stealing grain. Chunks are coarse, so a small grain balances
// the pool without turning the atomic cursor into a bottleneck.
EXTRACTION_PARALLEL_GRAIN :: 4

Staged_Class :: enum u8 {
	New,
	Updated,
	Retained,
	// Unchanged: nothing that could have changed did; merge only refreshes
	// last_seen_frame and the chunk instance list.
	Unchanged,
}

Staged_Reason :: enum u8 {
	Accepted,
	Not_Renderable,
	Hidden,
}

// Staged_Entity is the parallel phase's output: exactly the state merge writes
// into a slot, plus the classification the merge sums into stats.
Staged_Entity :: struct {
	entity:                  ECS.Entity,
	model:                   Asset_Ref,
	material_override:       Asset_Ref,
	gpu_model:               GPU_Model_ID,
	gpu_material_override:   GPU_Material_ID,
	chunk:                   ECS.Chunk_ID,
	material_override_slot:  u16,
	material_override_index: u32,
	flags:                   Render_Instance_Flags,
	world:                   [16]f32,
	bounds:                  mth.AABB,
	class:                   Staged_Class,
	pending:                 bool,
}

Chunk_Plan :: struct {
	id:       ECS.Chunk_ID,
	bounds:   mth.AABB,
	flags:    ECS.Chunk_Flags,
	// Staging range reserved for this chunk: [first, first + capacity).
	first:    u32,
	capacity: u32,
	// How many accepted Staged_Entity records the parallel pass wrote, packed at
	// `first`.
	accepted: u32,
	// False for the explicit-entity pseudo chunk, which must not emit a
	// Render_Chunk.
	emit:     bool,
	// True when the chunk's content version matched the cached one: the pass
	// skips it and merge replays [reuse_first, reuse_first + reuse_count).
	skip:         bool,
	reuse_first:  u32,
	reuse_count:  u32,
	// Content version observed by the plan; merge commits it to the cache.
	version:      u64,
	// How many entries of the previous frame's list were cross-cell spills. Merge
	// copies the base entries verbatim and re-resolves only this tail.
	prev_spill_count: u32,

	// Emitted chunk bounds: the exact grid cell, expanded only for instances that
	// span too many cells to be listed in each one.
	render_bounds: mth.AABB,
	// Fresh cross-cell spill entries, resolved to render slots during merge and
	// laid out at [spill_first, spill_first + spill_count).
	spill_first: u32,
	spill_count: u32,
	spill_fill:  u32,

	not_renderable: u32,
	hidden:         u32,
	pending:        u32,
	added:          u32,
	updated:        u32,
	retained:       u32,
	unchanged:      u32,
}

Extraction_Plan :: struct {
	allocator:     runtime.Allocator,
	chunks:        [dynamic]Chunk_Plan,
	staging:       [dynamic]Staged_Entity,
	staging_count: u32,
	// Render slot each staging entry resolved to, parallel to `staging`.
	slot_of:       [dynamic]u32,
	// Fresh spill slots grouped by target chunk (see Chunk_Plan.spill_first).
	spill_slots:   [dynamic]u32,
	// Persistent across frames: last content version consumed per chunk, and
	// the previous frame's chunk id -> index into scene.prev_chunks. Both keep
	// their capacity across `clear(&plan.chunks)`.
	chunk_versions: map[ECS.Chunk_ID]u64,
	prev_index:     map[ECS.Chunk_ID]int,
	// Chunk id -> plan index for this frame's emitted chunks.
	chunk_by_id:    map[ECS.Chunk_ID]int,
	// False when the caller disabled the chunk cache (A/B or a project that
	// mutates components without touching the chunk).
	skip_chunks:    bool,
}

extraction_plan_init :: proc(plan: ^Extraction_Plan, allocator := context.allocator) {
	if plan == nil do return
	plan.allocator = allocator
	plan.chunks = make([dynamic]Chunk_Plan, 0, 64, allocator)
	plan.staging = make([dynamic]Staged_Entity, 0, 1024, allocator)
	plan.slot_of = make([dynamic]u32, 0, 1024, allocator)
	plan.spill_slots = make([dynamic]u32, 0, 64, allocator)
	plan.chunk_versions = make(map[ECS.Chunk_ID]u64, 64, allocator)
	plan.prev_index = make(map[ECS.Chunk_ID]int, 64, allocator)
	plan.chunk_by_id = make(map[ECS.Chunk_ID]int, 64, allocator)
	plan.skip_chunks = extraction_chunk_cache_enabled()
}

extraction_plan_destroy :: proc(plan: ^Extraction_Plan) {
	if plan == nil || plan.allocator.procedure == nil do return
	delete(plan.chunks)
	delete(plan.staging)
	delete(plan.slot_of)
	delete(plan.spill_slots)
	delete(plan.chunk_versions)
	delete(plan.prev_index)
	delete(plan.chunk_by_id)
	plan^ = {}
}

// extraction_chunk_cache_enabled: default on; BF_GPU_EXTRACT_CHUNK_CACHE=0
// (or off/false) forces the full walk for A/B testing.
extraction_chunk_cache_enabled :: proc() -> bool {
	value := os.get_env_alloc("BF_GPU_EXTRACT_CHUNK_CACHE", context.allocator)
	defer delete(value)
	if len(value) == 0 do return true
	return !(value == "0" || value == "off" || value == "false")
}

// extraction_begin resolves the bindings and resets the per-frame change sets.
// Plan owns it; stripes and merge assume it ran.
extraction_begin :: proc(scene: ^Render_Scene, src: ^Extraction_Source) -> bool {
	if !render_scene_is_valid(scene) do return false
	if src == nil || src.world == nil do return false
	if !src.bindings.bound {
		if !extraction_bindings_resolve(&src.bindings, src.world) {
			return false
		}
	}

	scene.frame_index += 1
	clear(&scene.added)
	clear(&scene.updated)
	clear(&scene.removed)
	// Rotate this frame's output buffers into `prev_*`. The plan replays chunks
	// whose ECS content is unchanged; GPU_Scene / diagnostics read the new lists.
	scene.prev_chunks, scene.chunks = scene.chunks, scene.prev_chunks
	scene.prev_chunk_instances, scene.chunk_instances =
		scene.chunk_instances, scene.prev_chunk_instances
	clear(&scene.chunks)
	clear(&scene.chunk_instances)
	clear(&scene.lights)
	scene.pending_asset_count = 0
	return true
}

// render_scene_extract runs the three phases synchronously (tools and tests).
render_scene_extract :: proc(
	scene: ^Render_Scene,
	src: ^Extraction_Source,
) -> (
	stats: Extraction_Stats,
	ok: bool,
) {
	if !extraction_begin(scene, src) do return stats, false

	plan: Extraction_Plan
	extraction_plan_init(&plan, context.temp_allocator)
	defer extraction_plan_destroy(&plan)

	plan_begin := time.tick_now()
	_ = extraction_plan(scene, src, &plan)
	stats.chunk_walk_ns = u64(time.duration_nanoseconds(time.tick_since(plan_begin)))

	entity_begin := time.tick_now()
	extraction_stage(scene, src, &plan)
	stats.entity_extract_ns = u64(time.duration_nanoseconds(time.tick_since(entity_begin)))

	merged := extraction_merge(scene, src, &plan)
	merged.chunk_walk_ns = stats.chunk_walk_ns
	merged.entity_extract_ns = stats.entity_extract_ns
	return merged, true
}

//* PLAN
@(private = "file")
Plan_Walk :: struct {
	plan:   ^Extraction_Plan,
	scene:  ^Render_Scene,
	index:  ^ECS.Chunk_Index,
	total:  u32,
}

// chunk_skip_allowed vetoes replay for a chunk with instances still waiting on
// an asset upload: asset resolution is store state, not ECS state, so the
// content version would not change when the upload lands.
@(private = "package")
chunk_skip_allowed :: proc(scene: ^Render_Scene, first: u32, count: u32) -> bool {
	if count == 0 do return false
	if u64(first) + u64(count) > u64(len(scene.prev_chunk_instances)) do return false
	for k in 0 ..< count {
		slot := scene.prev_chunk_instances[first + k]
		if int(slot) >= len(scene.instances) do return false
		if .Pending_Asset in scene.instances[slot].flags do return false
		if scene.instances[slot].gpu_model == GPU_MODEL_INVALID do return false
	}
	return true
}

@(private = "file")
plan_walk_visit :: proc(id: ECS.Chunk_ID, chunk: ^ECS.Chunk_Runtime, user_data: rawptr) -> bool {
	walk := cast(^Plan_Walk)user_data
	if walk == nil do return false

	entities := ECS.chunk_index_chunk_entities(walk.index, id)
	count := u32(len(entities))

	// Content cache: replay when the content version is the one this extractor
	// last consumed and the previous instance list is reusable. Any change falls
	// through to the entity walk.
	skip: bool
	reuse_first: u32
	reuse_count: u32
	prev_spill: u32
	// Reused chunks keep the render bounds computed when they were last built.
	reuse_bounds: mth.AABB = chunk.bounds
	version := chunk.content_version
	if walk.plan.skip_chunks {
		if prev, ok := walk.plan.prev_index[id]; ok && prev < len(walk.scene.prev_chunks) {
			prev_chunk := walk.scene.prev_chunks[prev]
			// Recorded even when the chunk itself has no members: an empty cell can
			// still receive spills from neighbours and must carry them forward.
			prev_spill = prev_chunk.spill_count
			if count > 0 {
				if cached, seen := walk.plan.chunk_versions[id]; seen && cached == version {
					reuse_first = prev_chunk.first_instance
					reuse_count = prev_chunk.instance_count
					reuse_bounds = prev_chunk.bounds
					skip = chunk_skip_allowed(walk.scene, reuse_first, reuse_count)
				}
			}
		}
	}

	if skip {
		append(&walk.plan.chunks, Chunk_Plan {
			id               = id,
			bounds           = reuse_bounds,
			render_bounds    = reuse_bounds,
			flags            = chunk.flags,
			first            = walk.total,
			capacity         = 0,
			emit             = true,
			skip             = true,
			reuse_first      = reuse_first,
			reuse_count      = reuse_count,
			prev_spill_count = prev_spill,
			version          = version,
		})
		return true
	}

	// Greedy balance is gone: the parallel pass is dynamically work-stolen, so
	// chunk order only affects staging layout, not scheduling.
	append(&walk.plan.chunks, Chunk_Plan {
		id               = id,
		bounds           = chunk.bounds,
		render_bounds    = chunk.bounds,
		flags            = chunk.flags,
		first            = walk.total,
		capacity         = count,
		emit             = true,
		prev_spill_count = prev_spill,
		version          = version,
	})
	walk.total += count
	return true
}

// extraction_plan walks the chunk set (or explicit entity list) and reserves
// the staging ranges the stripes fill. Sequential: owns the canonical order
// merge depends on.
extraction_plan :: proc(
	scene: ^Render_Scene,
	src: ^Extraction_Source,
	plan: ^Extraction_Plan,
) -> bool {
	_ = scene
	if plan == nil || src == nil do return false
	clear(&plan.chunks)
	plan.staging_count = 0

	total: u32 = 0
	// Rebuild the previous-frame chunk index for the content cache; keep the map
	// capacity across frames.
	clear(&plan.prev_index)
	for prev, i in scene.prev_chunks {
		plan.prev_index[prev.id] = i
	}
	switch src.scope {
	case .Visible_Chunks, .Active_Chunks:
		index := ECS.world_chunk_index(src.world)
		if index != nil {
			walk := Plan_Walk{plan = plan, scene = scene, index = index}
			state := src.scope == .Visible_Chunks ? ECS.Chunk_State.Visible : ECS.Chunk_State.Active
			ECS.chunk_index_for_each_state(index, state, plan_walk_visit, cast(rawptr)&walk)
			total = walk.total
		}
	case .Explicit_Entities:
		append(&plan.chunks, Chunk_Plan {
			id            = ECS.CHUNK_INVALID,
			render_bounds = mth.AABB{},
			first         = 0,
			capacity      = u32(len(src.entities)),
			emit          = false,
		})
		total = u32(len(src.entities))
	}
	plan.staging_count = total

	if int(total) > len(plan.staging) {
		resize(&plan.staging, int(total))
	}
	return true
}

// extraction_process_chunk reads one chunk's entities into its pre-reserved
// staging range. Chunks are disjoint, so this is safe to run concurrently and
// is the unit scheduled by the parallel pass.
extraction_process_chunk :: proc(
	scene: ^Render_Scene,
	src: ^Extraction_Source,
	plan: ^Extraction_Plan,
	index: ^ECS.Chunk_Index,
	chunk_index: int,
) {
	chunk := &plan.chunks[chunk_index]
	if chunk.skip do return

	entities: []ECS.Entity
	if chunk.emit {
		if index == nil do return
		entities = ECS.chunk_index_chunk_entities(index, chunk.id)
	} else {
		entities = src.entities
	}

	accepted: u32 = 0
	for entity in entities {
		staged, reason := extract_entity_stage(scene, src, entity, chunk.id)
		switch reason {
		case .Not_Renderable:
			chunk.not_renderable += 1
		case .Hidden:
			chunk.hidden += 1
		case .Accepted:
			if accepted >= chunk.capacity do continue
			plan.staging[chunk.first + accepted] = staged
			accepted += 1
			switch staged.class {
			case .New:     chunk.added += 1
			case .Updated: chunk.updated += 1
			case .Retained:
				chunk.retained += 1
			case .Unchanged:
				chunk.retained += 1
				chunk.unchanged += 1
			}
			if staged.pending do chunk.pending += 1
		}
	}
	chunk.accepted = accepted
}

// extraction_stage runs every chunk serially. Used by the non-DAG entry point
// and by tests; the engine uses extraction_parallel_chunk inside one DAG node.
extraction_stage :: proc(
	scene: ^Render_Scene,
	src: ^Extraction_Source,
	plan: ^Extraction_Plan,
) {
	if plan == nil do return
	index := ECS.world_chunk_index(src.world)
	for i in 0 ..< len(plan.chunks) {
		extraction_process_chunk(scene, src, plan, index, i)
	}
}

// Extraction_Parallel_Ctx is the shared user state for the parallel pass.
Extraction_Parallel_Ctx :: struct {
	scene: ^Render_Scene,
	src:   ^Extraction_Source,
	plan:  ^Extraction_Plan,
	index: ^ECS.Chunk_Index,
}

// extraction_parallel_chunk is the Scheduler_Parallel_For_Proc: it processes a
// contiguous slice of plan.chunks. The scheduler work-steals the range, so dense
// chunks do not skew the split the way fixed stripes did.
extraction_parallel_chunk :: proc(user: rawptr, begin, end, worker_id: int) {
	_ = worker_id
	ctx := cast(^Extraction_Parallel_Ctx) user
	if ctx == nil do return
	lo := max(begin, 0)
	hi := min(end, len(ctx.plan.chunks))
	for i in lo ..< hi {
		extraction_process_chunk(ctx.scene, ctx.src, ctx.plan, ctx.index, i)
	}
}


// MULTI_CELL_MAX_CELLS bounds the fast per-cell scan. An instance whose AABB
// spans more cells is listed by testing each emitted chunk's exact cell bounds
// instead, so its home chunk's bounds never have to widen. Only a non-finite
// instance still falls back to content-expanded home bounds.
MULTI_CELL_MAX_CELLS :: 256

@(private = "file")
vec3_finite :: #force_inline proc(v: mth.Vec3) -> bool {
	return abs(v.x) < 1e30 && abs(v.y) < 1e30 && abs(v.z) < 1e30
}

// spill_cell_range is the fast-path query: the inclusive cell coordinate range
// an AABB covers, valid only when the AABB is finite and spans at most
// MULTI_CELL_MAX_CELLS cells. When ok is false the caller falls back to
// spill_cell_range_finite plus a visible-chunk overlap scan, so a large finite
// instance is still listed in every visible cell without iterating an
// unbounded range.
@(private = "package")
spill_cell_range :: proc(
	bounds: mth.AABB,
	chunk_size: f32,
) -> (
	lo, hi: [3]i64,
	ok: bool,
) {
	lo, hi, ok = spill_cell_range_finite(bounds, chunk_size)
	if !ok do return
	if !spill_cell_range_within_cap(lo, hi) do return [3]i64{}, [3]i64{}, false
	return
}

// spill_cell_range_finite returns the inclusive cell range for any finite AABB,
// however many cells it spans. ok is false only for a non-positive chunk size or
// a non-finite AABB (an unbounded instance cannot be listed per cell at all).
@(private = "package")
spill_cell_range_finite :: proc(
	bounds: mth.AABB,
	chunk_size: f32,
) -> (
	lo, hi: [3]i64,
	ok: bool,
) {
	if chunk_size <= 0 do return
	if !vec3_finite(bounds.min) || !vec3_finite(bounds.max) do return

	// Clamp before the float -> integer cell conversion: an AABB outside the
	// packed coordinate range would otherwise overflow the cast (undefined
	// before the encoder's own clamp runs).
	xz := f32(ECS.CHUNK_XZ_MAX) * chunk_size
	y := f32(ECS.CHUNK_Y_MAX) * chunk_size
	min := mth.Vec3 {
		math.clamp(bounds.min.x, -xz, xz),
		math.clamp(bounds.min.y, -y, y),
		math.clamp(bounds.min.z, -xz, xz),
	}
	max := mth.Vec3 {
		math.clamp(bounds.max.x, -xz, xz),
		math.clamp(bounds.max.y, -y, y),
		math.clamp(bounds.max.z, -xz, xz),
	}

	lo_id := ECS.chunk_calculate_from_position(min, chunk_size)
	hi_id := ECS.chunk_calculate_from_position(max, chunk_size)
	lo[0], lo[1], lo[2] = ECS.chunk_calculate_coords(lo_id)
	hi[0], hi[1], hi[2] = ECS.chunk_calculate_coords(hi_id)
	for axis in 0 ..< 3 {
		if hi[axis] < lo[axis] do return
	}
	ok = true
	return
}

@(private = "package")
spill_cell_range_within_cap :: #force_inline proc(lo, hi: [3]i64) -> bool {
	sx := u64(hi[0] - lo[0] + 1)
	sy := u64(hi[1] - lo[1] + 1)
	sz := u64(hi[2] - lo[2] + 1)
	limit := u64(MULTI_CELL_MAX_CELLS)
	return sx <= limit && sy <= limit && sz <= limit && sx * sy * sz <= limit
}

@(private = "file")
slot_origin_chunk :: #force_inline proc(scene: ^Render_Scene, slot: u32) -> ECS.Chunk_ID {
	if int(slot) >= len(scene.origins) do return ECS.CHUNK_INVALID
	return scene.origins[slot].chunk
}

// plan_chunk_skipped reports whether `id` is an emitted chunk this frame that
// replayed its previous list. A spill from such a chunk is still valid because
// its ECS content did not change.
@(private = "file")
plan_chunk_skipped :: #force_inline proc(plan: ^Extraction_Plan, id: ECS.Chunk_ID) -> bool {
	index, ok := plan.chunk_by_id[id]
	if !ok do return false
	return plan.chunks[index].skip
}

// merge_pull_skipped_spills publishes the base instances of skipped source
// chunks into a newly visible target chunk. A skipped source replays its
// previous list, which never contained spills into this frame's new target (it
// was not visible when that list was built), so the target pulls them directly
// instead of the planner forcing a full walk of every visible chunk.
@(private = "file")
merge_pull_skipped_spills :: proc(
	scene: ^Render_Scene,
	plan: ^Extraction_Plan,
	chunk_size: f32,
	target_id: ECS.Chunk_ID,
) {
	if chunk_size <= 0 do return
	cell := ECS.chunk_calculate_bounds(target_id, chunk_size)
	for prev in scene.prev_chunks {
		if !plan_chunk_skipped(plan, prev.id) do continue
		// Base entries are the source's own instances; its trailing spill tail is
		// owned by other chunks and would double-publish here.
		tail := min(prev.spill_count, prev.instance_count)
		base_count := prev.instance_count - tail
		if u64(prev.first_instance) + u64(base_count) > u64(len(scene.prev_chunk_instances)) do continue
		for k in 0 ..< base_count {
			slot := scene.prev_chunk_instances[prev.first_instance + k]
			if int(slot) >= len(scene.spatial) do continue
			if !aabb_overlaps_inclusive(cell, scene.spatial[slot].bounds) do continue
			append(&scene.chunk_instances, slot)
			if int(slot) < len(scene.instances) {
				scene.instances[slot].last_seen_frame = scene.frame_index
			}
		}
	}
}

// extraction_merge applies staged records in canonical chunk order, making slot
// assignment deterministic regardless of how the parallel pass was scheduled.
//
// Multi-cell membership: an instance is listed in every cell its world AABB
// overlaps, so a chunk's own bounds stay the exact grid cell. Duplicates across
// cells are collapsed at draw time by the GPU claim buffer. Oversized finite
// instances are listed by each emitted cell's exact bounds; only non-finite
// instances keep content-expanded home bounds.
extraction_merge :: proc(
	scene: ^Render_Scene,
	src: ^Extraction_Source,
	plan: ^Extraction_Plan,
) -> (stats: Extraction_Stats) {
	if !render_scene_is_valid(scene) || plan == nil do return stats

	chunk_size: f32 = 0
	if index := ECS.world_chunk_index(src.world); index != nil {
		chunk_size = index.settings.chunk_size
	}

	// Chunk id -> plan index for every emitted chunk. Spill targets and the
	// skipped-source tests resolve through this map.
	clear(&plan.chunk_by_id)
	for &chunk, i in plan.chunks {
		if chunk.emit do plan.chunk_by_id[chunk.id] = i
	}

	// Phase 1: apply each walked chunk's entities once. Slots and change sets are
	// per entity, not per cell, so a straddling instance is written a single time.
	if len(plan.slot_of) < int(plan.staging_count) {
		resize(&plan.slot_of, int(plan.staging_count))
	}
	for &chunk in plan.chunks {
		chunk.spill_first = 0
		chunk.spill_count = 0
		chunk.spill_fill  = 0
		if chunk.skip do continue
		for k in 0 ..< chunk.accepted {
			staged := plan.staging[chunk.first + k]
			id := extract_entity_apply(scene, staged)
			if chunk.emit {
				plan.slot_of[chunk.first + k] = render_instance_index(id)
			}
			switch staged.class {
			case .New:     append(&scene.added, id)
			case .Updated: append(&scene.updated, id)
			case .Retained, .Unchanged:
				// No change set entry; the slot stays live.
			}
		}
	}

	// Phase 2: count fresh cross-cell spills. Normal instances iterate their cell
	// range directly; a finite instance spanning more cells than the cap is
	// listed by testing every emitted chunk's exact cell bounds, so the home
	// chunk's bounds never have to widen. Only a non-finite instance still
	// expands the home chunk (bounded merge work).
	if chunk_size > 0 {
		for &chunk in plan.chunks {
			if chunk.skip || !chunk.emit do continue
			for k in 0 ..< chunk.accepted {
				staged := plan.staging[chunk.first + k]
				lo, hi, ok := spill_cell_range(staged.bounds, chunk_size)
				if ok {
					for cz in lo[2] ..= hi[2] {
						for cy in lo[1] ..= hi[1] {
							for cx in lo[0] ..= hi[0] {
								target_id := ECS.chunk_calculate_from_coords(cx, cy, cz)
								if target_id == chunk.id do continue
								target, found := plan.chunk_by_id[target_id]
								if !found do continue
								plan.chunks[target].spill_count += 1
							}
						}
					}
					continue
				}
				_, _, finite := spill_cell_range_finite(staged.bounds, chunk_size)
				if !finite {
					chunk.render_bounds = aabb_union(chunk.render_bounds, staged.bounds)
					continue
				}
				for target_idx in 0 ..< len(plan.chunks) {
					target := &plan.chunks[target_idx]
					if !target.emit || target.id == chunk.id do continue
					cell := ECS.chunk_calculate_bounds(target.id, chunk_size)
					if aabb_overlaps_inclusive(cell, staged.bounds) {
						target.spill_count += 1
					}
				}
			}
		}
	}

	// Phase 3: prefix the spill ranges and fill them with the resolved slots.
	spill_total: u32 = 0
	for &chunk in plan.chunks {
		chunk.spill_first = spill_total
		spill_total += chunk.spill_count
		chunk.spill_fill = chunk.spill_first
	}
	if int(spill_total) > len(plan.spill_slots) {
		resize(&plan.spill_slots, int(spill_total))
	}
	if chunk_size > 0 {
		for &chunk in plan.chunks {
			if chunk.skip || !chunk.emit do continue
			for k in 0 ..< chunk.accepted {
				staged := plan.staging[chunk.first + k]
				lo, hi, ok := spill_cell_range(staged.bounds, chunk_size)
				if ok {
					slot := plan.slot_of[chunk.first + k]
					for cz in lo[2] ..= hi[2] {
						for cy in lo[1] ..= hi[1] {
							for cx in lo[0] ..= hi[0] {
								target_id := ECS.chunk_calculate_from_coords(cx, cy, cz)
								if target_id == chunk.id do continue
								target, found := plan.chunk_by_id[target_id]
								if !found do continue
								plan.spill_slots[plan.chunks[target].spill_fill] = slot
								plan.chunks[target].spill_fill += 1
							}
						}
					}
					continue
				}
				_, _, finite := spill_cell_range_finite(staged.bounds, chunk_size)
				if !finite do continue
				slot := plan.slot_of[chunk.first + k]
				for target_idx in 0 ..< len(plan.chunks) {
					target := &plan.chunks[target_idx]
					if !target.emit || target.id == chunk.id do continue
					cell := ECS.chunk_calculate_bounds(target.id, chunk_size)
					if aabb_overlaps_inclusive(cell, staged.bounds) {
						plan.spill_slots[target.spill_fill] = slot
						target.spill_fill += 1
					}
				}
			}
		}
	}

	// Phase 4: emit chunks. A skipped chunk replays its previous list minus the
	// entries owned by walked chunks (those re-add themselves through fresh
	// spills). A walked chunk rebuilds its own list and carries forward the
	// spills from skipped sources, whose content is unchanged.
	for &chunk in plan.chunks {
		if chunk.skip {
			// Unchanged: replay the previous instance list so every slot stays live
			// without re-reading the ECS. The own (base) entries are copied verbatim;
			// only the spill tail can reference a source that changed this frame.
			first := u32(len(scene.chunk_instances))
			prev_spill := min(chunk.prev_spill_count, chunk.reuse_count)
			base_count := chunk.reuse_count - prev_spill
			for k in 0 ..< base_count {
				slot := scene.prev_chunk_instances[chunk.reuse_first + k]
				append(&scene.chunk_instances, slot)
				if int(slot) < len(scene.instances) {
					scene.instances[slot].last_seen_frame = scene.frame_index
				}
			}
			spill_start := u32(len(scene.chunk_instances))
			for k in base_count ..< chunk.reuse_count {
				slot := scene.prev_chunk_instances[chunk.reuse_first + k]
				if !plan_chunk_skipped(plan, slot_origin_chunk(scene, slot)) do continue
				append(&scene.chunk_instances, slot)
				if int(slot) < len(scene.instances) {
					scene.instances[slot].last_seen_frame = scene.frame_index
				}
			}
			for k in 0 ..< chunk.spill_count {
				slot := plan.spill_slots[chunk.spill_first + k]
				append(&scene.chunk_instances, slot)
				if int(slot) < len(scene.instances) {
					scene.instances[slot].last_seen_frame = scene.frame_index
				}
			}
			count := u32(len(scene.chunk_instances)) - first
			append(&scene.chunks, Render_Chunk {
				id             = chunk.id,
				bounds         = chunk.render_bounds,
				first_instance = first,
				instance_count = count,
				spill_count    = u32(len(scene.chunk_instances)) - spill_start,
				flags          = chunk.flags,
			})
			stats.chunks_visited      += 1
			stats.chunks_skipped      += 1
			stats.entities_visited    += chunk.reuse_count
			stats.instances_retained  += chunk.reuse_count
			stats.instances_unchanged += chunk.reuse_count
			plan.chunk_versions[chunk.id] = chunk.version
			continue
		}

		if chunk.emit do stats.chunks_visited += 1
		stats.entities_visited       += chunk.capacity
		stats.skipped_not_renderable += chunk.not_renderable
		stats.skipped_hidden         += chunk.hidden
		stats.instances_added        += chunk.added
		stats.instances_updated      += chunk.updated
		stats.instances_retained     += chunk.retained
		stats.instances_unchanged    += chunk.unchanged
		stats.pending_assets         += chunk.pending
		scene.pending_asset_count    += chunk.pending

		if !chunk.emit do continue

		first := u32(len(scene.chunk_instances))
		for k in 0 ..< chunk.accepted {
			// Store the raw GPU slot index (not the +1 Render_Instance_ID) so the
			// GPU-side upload is a flat memcpy of u32s.
			append(&scene.chunk_instances, plan.slot_of[chunk.first + k])
		}
		spill_start := u32(len(scene.chunk_instances))
		has_prev := false
		if prev, ok := plan.prev_index[chunk.id]; ok && prev < len(scene.prev_chunks) {
			has_prev = true
			prev_chunk := scene.prev_chunks[prev]
			tail := min(chunk.prev_spill_count, prev_chunk.instance_count)
			begin := prev_chunk.first_instance + prev_chunk.instance_count - tail
			end := prev_chunk.first_instance + prev_chunk.instance_count
			for k in begin ..< end {
				slot := scene.prev_chunk_instances[k]
				source := slot_origin_chunk(scene, slot)
				if source == chunk.id do continue
				if !plan_chunk_skipped(plan, source) do continue
				append(&scene.chunk_instances, slot)
				if int(slot) < len(scene.instances) {
					scene.instances[slot].last_seen_frame = scene.frame_index
				}
			}
		}
		for k in 0 ..< chunk.spill_count {
			slot := plan.spill_slots[chunk.spill_first + k]
			append(&scene.chunk_instances, slot)
			if int(slot) < len(scene.instances) {
				scene.instances[slot].last_seen_frame = scene.frame_index
			}
		}
		// A newly visible target had no previous list, so skipped neighbours'
		// spills into it were never recorded; pull them directly this frame.
		if !has_prev {
			merge_pull_skipped_spills(scene, plan, chunk_size, chunk.id)
		}

		count := u32(len(scene.chunk_instances)) - first
		append(&scene.chunks, Render_Chunk {
			id             = chunk.id,
			bounds         = chunk.render_bounds,
			first_instance = first,
			instance_count = count,
			spill_count    = u32(len(scene.chunk_instances)) - spill_start,
			flags          = chunk.flags,
		})
		// Commit the version this walk consumed. A chunk that produced no
		// instances still caches its version, so the next frame replays
		// the (empty) list instead of re-reading it.
		plan.chunk_versions[chunk.id] = chunk.version
	}

	sweep_begin := time.tick_now()
	stats.instances_removed = render_scene_sweep(scene)
	stats.sweep_ns = u64(time.duration_nanoseconds(time.tick_since(sweep_begin)))

	extract_cameras(scene, src, &stats)
	extract_lights(scene, src, &stats)
	extract_particles(scene, src, &stats)
	return stats
}

//* LIGHT EXTRACTION
//
// Lights are collected on the transform path, before the Render_Model gate. Zero
// ranges fall back to a room-scale default; cone angles are authored in radians
// (glTF) and the GPU struct stores their cosines.

LIGHT_DEFAULT_RANGE      :: f32(10.0)
LIGHT_DEFAULT_OUTER_CONE :: f32(0.7853981634) // 45 degrees
LIGHT_MIN_CONE_GAP       :: f32(0.001)

@(private = "file")
vec3_normalized :: proc(v: mth.Vec3) -> mth.Vec3 {
	len := math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
	if len <= 1e-8 do return mth.Vec3{0, 0, -1}
	return mth.Vec3{v[0] / len, v[1] / len, v[2] / len}
}

@(private = "file")
extract_render_light :: proc(
	scene: ^Render_Scene,
	bindings: ^Extraction_Bindings,
	entity: ECS.Entity,
	world: mth.Mat4,
	stats: ^Extraction_Stats,
) {
	if !component_access_valid(bindings.light) do return
	light := component_access_get(ECS.Light, bindings.light, entity)
	if light == nil do return
	// Area lights have no Forward+ representation; point/spot/directional do.
	if light.type == .Area do return

	range := light.range
	if light.type != .Directional && range <= 0 do range = LIGHT_DEFAULT_RANGE

	outer := light.outer_cone
	if outer <= 0 do outer = LIGHT_DEFAULT_OUTER_CONE
	inner := light.inner_cone
	if inner >= outer do inner = max(outer - LIGHT_MIN_CONE_GAP, 0)

	// The entity forward axis is -Z. `world_direction` points where the light
	// shines; the shaders turn it into the surface-to-light vector themselves.
	forward := vec3_normalized(mth.Vec3{-world[8], -world[9], -world[10]})

	shadow_map_index := INVALID_INDEX
	if light.casts_shadow && light.type == .Directional do shadow_map_index = 0

	append(
		&scene.lights,
		Render_Light {
			entity = entity,
			transform_index = INVALID_INDEX,
			type = light.type,
			colour = light.color,
			intensity = max(light.intensity, 0),
			range = range,
			inner_cone = inner,
			outer_cone = outer,
			shadow_map_index = shadow_map_index,
			world_position = mth.Vec3{world[12], world[13], world[14]},
			world_direction = forward,
			casts_shadow = light.casts_shadow,
		},
	)
	stats.lights += 1
}

// extract_entity_stage reads one entity into the staged record merge applies. It
// runs on parallel stripes, so it only reads the ECS and Render_Scene: never
// acquires a slot or appends to a change set.
@(private = "file")
extract_entity_stage :: proc(
	scene: ^Render_Scene,
	src: ^Extraction_Source,
	entity: ECS.Entity,
	walk_chunk: ECS.Chunk_ID,
) -> (out: Staged_Entity, reason: Staged_Reason) {
	out.entity = entity
	out.chunk = walk_chunk
	reason = .Not_Renderable
	if entity == ECS.ENTITY_INVALID do return
	bindings := &src.bindings

	transform := component_access_get(ECS.Transform, bindings.transform, entity)
	if transform == nil do return

	model := component_access_get(ECS.Render_Model, bindings.render_model, entity)
	if model == nil do return
	if .Hidden in model.flags || .Visible not_in model.flags {
		reason = .Hidden
		return
	}
	// Spatial_State, when present, is authoritative over renderer visibility.
	if state := component_access_get(ECS.Spatial_State, bindings.spatial_state, entity);
	   state != nil {
		if .Visible not_in state.flags {
			reason = .Hidden
			return
		}
	}
	reason = .Accepted

	// Previous slot state. Read-only: merge is the only writer and runs after all
	// stripes finish.
	previous: ^Render_Instance
	previous_origin: ^Render_Instance_Origin
	is_new := true
	slot: u32
	if id := render_scene_entity_slot(scene, entity); id != RENDER_INSTANCE_INVALID {
		slot = render_instance_index(id)
		previous = &scene.instances[slot]
		previous_origin = &scene.origins[slot]
		is_new = false
	}

	// The Chunk_Membership component is authoritative; the walked chunk is only a
	// fallback for explicitly supplied entities.
	chunk := walk_chunk
	if membership := component_access_get(ECS.Chunk_Membership, bindings.chunk_membership, entity);
	   membership != nil {
		chunk = membership.chunk
	}
	out.chunk = chunk

	//* FAST PATH
	// A clean transform and unchanged model / override / chunk / bounds means
	// nothing a draw key reads moved; merge only refreshes last_seen_frame.
	if !is_new && !transform.dirty {
		world_clean := transform.world
		if !mat4_is_zero(world_clean) &&
		   extract_entity_unchanged(scene, bindings, entity, model, world_clean, chunk, slot, previous, previous_origin, src.store) {
			out.flags = previous.flags
			out.model = previous_origin.model
			out.gpu_model = previous.gpu_model
			out.class = .Unchanged
			return
		}
	}

	//* FULL PATH
	// Compose the world matrix once; streamed entities arrive with a local
	// transform only.
	world := transform.world
	transform_was_dirty := transform.dirty
	if transform_was_dirty || mat4_is_zero(world) {
		world = mat4_from_trs(transform.local.position, transform.local.rotation, transform.local.scale)
		transform.world = world
		transform.dirty = false
	}

	previous_flags: Render_Instance_Flags
	previous_model: Asset_Ref
	previous_chunk := ECS.CHUNK_INVALID
	if previous != nil {
		previous_flags = previous.flags
		previous_model = previous_origin.model
		previous_chunk = previous_origin.chunk
	}

	flags := render_instance_flags_from_model(model)

	//* ASSET RESOLUTION
	// Re-resolve when the slot is new, the Asset_Ref changed, or the asset is still
	// unresolved (the upload may have landed since).
	gpu_model := GPU_MODEL_INVALID
	if previous != nil do gpu_model = previous.gpu_model
	asset_changed := !is_new && previous_model.id != model.model.id
	if is_new || asset_changed || gpu_model == GPU_MODEL_INVALID {
		gpu_model = gpu_model_find(src.store, model.model.id)
	}
	if asset_changed do flags |= {.Asset_Dirty}
	out.pending = gpu_model == GPU_MODEL_INVALID
	if out.pending do flags |= {.Pending_Asset}
	out.model = model.model
	out.gpu_model = gpu_model

	//* MATERIAL OVERRIDE
	gpu_override := GPU_MATERIAL_INVALID
	override_ref: Asset_Ref
	override_slot: u16
	if previous != nil {
		gpu_override = previous.gpu_material_override
		override_ref = previous_origin.material_override
		override_slot = previous_origin.material_override_slot
	}
	override_index: u32 = INVALID_INDEX
	if override := component_access_get(
		ECS.Render_Material_Override,
		bindings.material_override,
		entity,
	); override != nil {
		if is_new ||
		   override_ref.id != override.material.id ||
		   gpu_override == GPU_MATERIAL_INVALID {
			if !is_new && override_ref.id != override.material.id {
				flags |= {.Asset_Dirty}
			}
			gpu_override = gpu_material_find(src.store, override.material.id)
		}
		override_ref = override.material
		override_slot = override.slot
		override_index = gpu_override == GPU_MATERIAL_INVALID ? INVALID_INDEX : u32(gpu_override)
	} else {
		if !is_new && override_ref.id != ECS.Asset_ID(0) do flags |= {.Asset_Dirty}
		gpu_override = GPU_MATERIAL_INVALID
		override_ref = {}
		override_index = INVALID_INDEX
	}
	out.material_override = override_ref
	out.gpu_material_override = gpu_override
	out.material_override_slot = override_slot
	out.material_override_index = override_index

	//* TRANSFORM
	if is_new ||
	   (previous != nil && scene.transforms[slot].world != world) ||
	   transform_was_dirty {
		flags |= {.Transform_Dirty}
	}
	out.world = world

	//* SPATIAL METADATA
	// A degenerate point bound makes the GPU culling chain (zero-pixel / frustum /
	// Hi-Z) drop an instance unpredictably as it moves, so a model part can blink
	// out. Fall back to the model's local AABB transformed by the instance world.
	bounds: mth.AABB
	if spatial_bounds := component_access_get(
		ECS.Spatial_Bounds,
		bindings.spatial_bounds,
		entity,
	); spatial_bounds != nil {
		bounds = spatial_bounds.world
	} else if id := u32(gpu_model);
	   src.store != nil && id != 0 && int(id) < len(src.store.models) {
		bounds = extract_aabb_transform(src.store.models[id].bounds, world)
	} else {
		origin := mth.Vec3{world[12], world[13], world[14]}
		bounds = mth.AABB {
			min = origin,
			max = origin,
		}
	}
	out.bounds = bounds
	out.flags = flags

	if is_new {
		out.class = .New
	} else if (flags & RENDER_INSTANCE_PERSISTENT_FLAGS) !=
		   (previous_flags & RENDER_INSTANCE_PERSISTENT_FLAGS) ||
	   chunk != previous_chunk ||
	   .Transform_Dirty in flags ||
	   .Asset_Dirty in flags {
		out.class = .Updated
	} else {
		out.class = .Retained
	}
	return
}

// extract_aabb_transform returns the world-space AABB of a local box under `m`.
// The eight corners are the exact bounds for any rotation.
@(private = "file")
extract_aabb_transform :: proc(local: mth.AABB, m: mth.Mat4) -> mth.AABB {
	corners := [8]mth.Vec3 {
		mth.mat4_transform_point(m, {local.min.x, local.min.y, local.min.z}),
		mth.mat4_transform_point(m, {local.max.x, local.min.y, local.min.z}),
		mth.mat4_transform_point(m, {local.min.x, local.max.y, local.min.z}),
		mth.mat4_transform_point(m, {local.max.x, local.max.y, local.min.z}),
		mth.mat4_transform_point(m, {local.min.x, local.min.y, local.max.z}),
		mth.mat4_transform_point(m, {local.max.x, local.min.y, local.max.z}),
		mth.mat4_transform_point(m, {local.min.x, local.max.y, local.max.z}),
		mth.mat4_transform_point(m, {local.max.x, local.max.y, local.max.z}),
	}
	out := mth.AABB{min = corners[0], max = corners[0]}
	for c in corners[1:] {
		out.min.x = min(out.min.x, c.x)
		out.min.y = min(out.min.y, c.y)
		out.min.z = min(out.min.z, c.z)
		out.max.x = max(out.max.x, c.x)
		out.max.y = max(out.max.y, c.y)
		out.max.z = max(out.max.z, c.z)
	}
	return out
}

// extract_entity_unchanged is the read-only fast path. It re-reads the optional
// components that can change without a dirty transform and returns false the
// moment any of them differs from the stored slot.
@(private = "file")
extract_entity_unchanged :: proc(
	scene: ^Render_Scene,
	bindings: ^Extraction_Bindings,
	entity: ECS.Entity,
	model: ^ECS.Render_Model,
	world: [16]f32,
	chunk: ECS.Chunk_ID,
	slot: u32,
	previous: ^Render_Instance,
	origin: ^Render_Instance_Origin,
	store: ^GPU_Resource_Store,
) -> bool {
	if previous == nil || .Live not_in previous.flags do return false
	if previous.gpu_model == GPU_MODEL_INVALID do return false
	if origin.model.id != model.model.id do return false
	if chunk != origin.chunk do return false
	if scene.transforms[slot].world != world do return false

	flags := render_instance_flags_from_model(model)
	if (flags & RENDER_INSTANCE_PERSISTENT_FLAGS) !=
	   (previous.flags & RENDER_INSTANCE_PERSISTENT_FLAGS) {
		return false
	}

	if override := component_access_get(
		ECS.Render_Material_Override,
		bindings.material_override,
		entity,
	); override != nil {
		if origin.material_override.id != override.material.id do return false
		if previous.gpu_material_override == GPU_MATERIAL_INVALID do return false
		if origin.material_override_slot != override.slot do return false
	} else if origin.material_override.id != ECS.Asset_ID(0) {
		return false
	}

	if spatial_bounds := component_access_get(
		ECS.Spatial_Bounds,
		bindings.spatial_bounds,
		entity,
	); spatial_bounds != nil {
		if scene.spatial[slot].bounds != spatial_bounds.world do return false
	} else {
		// Bounds are derived from the model's local AABB and the (unchanged) world,
		// so compare against the same derivation the full path stores.
		derived: mth.AABB
		if id := u32(previous.gpu_model);
		   store != nil && id != 0 && int(id) < len(store.models) {
			derived = extract_aabb_transform(store.models[id].bounds, world)
		} else {
			o := mth.Vec3{world[12], world[13], world[14]}
			derived = mth.AABB{min = o, max = o}
		}
		if scene.spatial[slot].bounds != derived do return false
	}
	return true
}

// extract_entity_apply writes a staged record into the scene. Merge calls it in
// canonical order, so slot acquisition stays deterministic.
@(private = "file")
extract_entity_apply :: proc(scene: ^Render_Scene, staged: Staged_Entity) -> Render_Instance_ID {
	id, is_new := render_scene_acquire(scene, staged.entity)
	_ = is_new
	slot := render_instance_index(id)
	instance := &scene.instances[slot]
	origin := &scene.origins[slot]
	instance.last_seen_frame = scene.frame_index
	if staged.class == .Unchanged do return id

	previous_flags := instance.flags
	instance.entity = staged.entity
	origin.model = staged.model
	origin.material_override = staged.material_override
	instance.gpu_model = staged.gpu_model
	instance.gpu_material_override = staged.gpu_material_override
	instance.transform_index = slot
	origin.material_override_index = staged.material_override_index
	origin.material_override_slot = staged.material_override_slot
	instance.spatial_index = slot
	origin.chunk = staged.chunk
	instance.flags = staged.flags

	// Any world change must invalidate the CPU bridge's per-mesh world collider
	// cache. Counting change-set entries is not enough: a steady drag keeps the
	// same instances in `updated`, so the count stays constant while transforms
	// keep moving.
	if scene.transforms[slot].world != staged.world {
		scene.transform_epoch += 1
	}
	scene.transforms[slot].world = staged.world
	scene.spatial[slot].bounds = staged.bounds
	scene.spatial[slot].lod = 0

	// Keep the static-instance count incremental instead of rescanning every
	// live slot whenever the frame produced change sets.
	was_static := .Static in previous_flags
	is_static := .Static in staged.flags
	if was_static != is_static {
		if is_static {
			scene.static_count += 1
		} else if scene.static_count > 0 {
			scene.static_count -= 1
		}
	}
	return id
}

@(private = "file")
mat4_is_zero :: #force_inline proc(world: [16]f32) -> bool {
	return world[0] == 0 && world[5] == 0 && world[10] == 0 && world[15] == 0
}

// aabb_union grows `a` to cover `b`. Used only for the non-finite-instance
// fallback that keeps a home chunk's bounds content-expanded; finite instances
// (including oversized ones) are listed in every cell they overlap instead.
@(private = "file")
aabb_union :: #force_inline proc(a, b: mth.AABB) -> mth.AABB {
	out := a
	out.min.x = min(out.min.x, b.min.x)
	out.min.y = min(out.min.y, b.min.y)
	out.min.z = min(out.min.z, b.min.z)
	out.max.x = max(out.max.x, b.max.x)
	out.max.y = max(out.max.y, b.max.y)
	out.max.z = max(out.max.z, b.max.z)
	return out
}

// aabb_overlaps_inclusive reports whether two AABBs share any point, treating a
// shared face or edge as overlap. The cell-range path includes a cell touched
// only at its boundary (chunk_calculate_from_position floors the max), so the
// visible-chunk fallback must match that inclusive test.
@(private = "file")
aabb_overlaps_inclusive :: #force_inline proc(a, b: mth.AABB) -> bool {
	return a.min.x <= b.max.x && b.min.x <= a.max.x &&
	       a.min.y <= b.max.y && b.min.y <= a.max.y &&
	       a.min.z <= b.max.z && b.min.z <= a.max.z
}

@(private = "file")
render_instance_flags_from_model :: #force_inline proc(model: ^ECS.Render_Model) -> Render_Instance_Flags {
	flags: Render_Instance_Flags = {.Live}
	if .Cast_Shadow in model.flags do flags |= {.Cast_Shadow}
	if .Receive_Shadow in model.flags do flags |= {.Receive_Shadow}
	if .Static in model.flags do flags |= {.Static}
	if .Dynamic in model.flags do flags |= {.Dynamic}
	return flags
}

// The flags that describe lasting instance state. Transform_Dirty and
// Asset_Dirty are per-frame signals, so they are excluded from the
// "did anything change?" comparison - otherwise every instance would report a
// change on the frame after it was added.
@(private = "file")
RENDER_INSTANCE_PERSISTENT_FLAGS :: Render_Instance_Flags {
	.Live,
	.Cast_Shadow,
	.Receive_Shadow,
	.Static,
	.Dynamic,
	.Pending_Asset,
}

//* SLOT ALLOCATION
@(private = "file")
render_scene_acquire :: proc(
	scene: ^Render_Scene,
	entity: ECS.Entity,
) -> (
	id: Render_Instance_ID,
	is_new: bool,
) {
	if existing := render_scene_entity_slot(scene, entity); existing != RENDER_INSTANCE_INVALID {
		return existing, false
	}

	slot: u32
	if count := len(scene.free_slots); count > 0 {
		slot = scene.free_slots[count - 1]
		pop(&scene.free_slots)
	} else {
		slot = u32(len(scene.instances))
		append(&scene.instances, Render_Instance{})
		append(&scene.origins, Render_Instance_Origin{})
		append(&scene.transforms, Render_Transform{})
		append(&scene.spatial, Render_Spatial_Metadata{})
	}

	id = render_instance_id(slot)
	render_scene_set_entity_slot(scene, entity, id)
	scene.live_count += 1
	return id, true
}

// Any live slot this frame's walk did not touch stops contributing (entity
// destroyed, component removed, gate failed, chunk left the visible set). It is
// recorded in `removed`, then returned to the free list.
@(private = "package")
render_scene_sweep :: proc(scene: ^Render_Scene) -> u32 {
	removed: u32 = 0
	for &instance, index in scene.instances {
		if .Live not_in instance.flags do continue
		if instance.last_seen_frame == scene.frame_index do continue

		id := render_instance_id(u32(index))
		append(&scene.removed, Render_Removal{instance = id, entity = instance.entity})
		if .Static in instance.flags && scene.static_count > 0 {
			scene.static_count -= 1
		}
		if instance.entity.ix >= 0 && instance.entity.ix < len(scene.entity_to_instance) {
			scene.entity_to_instance[instance.entity.ix] = RENDER_INSTANCE_INVALID
		}
		append(&scene.free_slots, u32(index))

		instance = {}
		scene.origins[index] = {}
		scene.transforms[index] = {}
		scene.spatial[index] = {}
		if scene.live_count > 0 do scene.live_count -= 1
		removed += 1
	}
	return removed
}

// extract_lights walks every ECS light component. Map-streamed lights are
// ordinary entities with a Transform + Light and neither a Render_Model nor a
// chunk, so the table is the source of truth; engine_light_create entities live
// in the same table and are covered by the same walk.
@(private = "file")
extract_lights :: proc(scene: ^Render_Scene, src: ^Extraction_Source, stats: ^Extraction_Stats) {
	if !component_access_valid(src.bindings.light) do return

	light_entities := ECS.component_table_entities_typed(ECS.Light, src.bindings.light.table)
	for entity in light_entities {
		if entity == ECS.ENTITY_INVALID do continue
		if !ECS.world_entity_is_alive(src.world, entity) do continue

		transform := component_access_get(ECS.Transform, src.bindings.transform, entity)
		if transform == nil do continue

		world := transform.world
		if transform.dirty || mat4_is_zero(world) {
			world = mat4_from_trs(transform.local.position, transform.local.rotation, transform.local.scale)
			transform.world = world
			transform.dirty = false
		}

		extract_render_light(scene, &src.bindings, entity, world, stats)
	}
}

// extract_particles walks the renderer-owned emitter registry. Emitters need a
// Transform but no Render_Model, so they bypass the instance path entirely.
@(private = "file")
extract_particles :: proc(scene: ^Render_Scene, src: ^Extraction_Source, stats: ^Extraction_Stats) {
	if !component_access_valid(src.bindings.particle_emitter) do return

	for entity in src.particles {
		if entity == ECS.ENTITY_INVALID do continue
		if !ECS.world_entity_is_alive(src.world, entity) do continue

		emitter := component_access_get(
			ECS.Particle_Emitter,
			src.bindings.particle_emitter,
			entity,
		)
		if emitter == nil || !emitter.enabled do continue

		transform := component_access_get(ECS.Transform, src.bindings.transform, entity)
		if transform == nil do continue

		world := transform.world
		if transform.dirty || mat4_is_zero(world) {
			world = mat4_from_trs(transform.local.position, transform.local.rotation, transform.local.scale)
			transform.world = world
			transform.dirty = false
		}

		index := u32(len(scene.particles))
		append(
			&scene.particles,
			Render_Particle {
				entity = entity,
				system = emitter.system,
				transform_index = INVALID_INDEX,
				emitter_index = index,
				position = mth.Vec3{world[12], world[13], world[14]},
				seed = emitter.seed,
				rate = max(emitter.rate, 0),
				lifetime = max(emitter.lifetime, 0.05),
				max_particles = emitter.max_particles,
				speed = max(emitter.speed, 0),
				spread = clamp(emitter.spread, 0, math.PI),
				size = max(emitter.size, 0),
				colour = emitter.color,
				gravity = emitter.gravity,
				drag = max(emitter.drag, 0),
				atlas_index = emitter.atlas_index,
				blend = emitter.blend,
			},
		)
		stats.particles += 1
	}
}

//* CAMERAS
// Explicit active-camera semantics: (1) the renderer's designated active camera
// when it is registered and carries a Camera component; (2) the single entity
// with Camera_Active{value = true}, if exactly one; (3) unresolved. More than one
// flagged camera is a project error and leaves the active camera unresolved. The
// main camera uses its own designation and falls back to the active camera.
@(private = "file")
extract_cameras :: proc(scene: ^Render_Scene, src: ^Extraction_Source, stats: ^Extraction_Stats) {
	clear(&scene.cameras)
	scene.main_camera = INVALID_INDEX
	scene.active_camera = INVALID_INDEX
	scene.main_camera_entity = ECS.ENTITY_INVALID
	scene.active_camera_entity = ECS.ENTITY_INVALID

	bindings := &src.bindings
	if !component_access_valid(bindings.camera) do return

	flagged_index := INVALID_INDEX
	flagged_entity := ECS.ENTITY_INVALID
	flagged_count := 0

	for entity in src.cameras {
		if entity == ECS.ENTITY_INVALID do continue
		if !ECS.world_entity_is_alive(src.world, entity) do continue
		camera := component_access_get(ECS.Camera, bindings.camera, entity)
		if camera == nil do continue

		dense := u32(len(scene.cameras))
		append(&scene.cameras, build_render_camera(src, entity, camera))
		stats.cameras += 1

		if active := component_access_get(ECS.Camera_Active, bindings.camera_active, entity);
		   active != nil && active.value {
			flagged_count += 1
			if flagged_index == INVALID_INDEX {
				flagged_index = dense
				flagged_entity = entity
			}
		}
		if entity == src.active_camera && src.active_camera != ECS.ENTITY_INVALID {
			scene.active_camera = dense
			scene.active_camera_entity = entity
		}
		if entity == src.main_camera && src.main_camera != ECS.ENTITY_INVALID {
			scene.main_camera = dense
			scene.main_camera_entity = entity
		}
	}

	if scene.active_camera == INVALID_INDEX {
		if flagged_count > 1 {
			log.warnf(
				"[BF_GPU] %d entities carry Camera_Active; active camera left unresolved",
				flagged_count,
			)
		} else if flagged_count == 1 {
			scene.active_camera = flagged_index
			scene.active_camera_entity = flagged_entity
		}
	}
	if scene.main_camera == INVALID_INDEX {
		scene.main_camera = scene.active_camera
		scene.main_camera_entity = scene.active_camera_entity
	}
}

@(private = "file")
build_render_camera :: proc(
	src: ^Extraction_Source,
	entity: ECS.Entity,
	camera: ^ECS.Camera,
) -> Render_Camera {
	view := MAT4_IDENTITY
	if transform := component_access_get(ECS.Transform, src.bindings.transform, entity);
	   transform != nil {
		if inverse, ok := mat4_affine_inverse(transform.world); ok {
			view = inverse
		}
	}

	aspect := camera.aspect
	if aspect <= 0 {
		aspect = src.viewport_h > 0 ? src.viewport_w / src.viewport_h : 1.0
	}
	near := camera.near_plane > 0 ? camera.near_plane : 0.1
	far := camera.far_plane > near ? camera.far_plane : near + 1000.0

	projection: mth.Mat4
	switch camera.projection {
	case .Perspective:
		projection = mat4_perspective(camera.fov_y, aspect, near, far)
	case .Orthographic:
		projection = mat4_orthographic(camera.ortho_height, aspect, near, far)
	}

	return Render_Camera {
		entity = entity,
		// Cameras do not own a Render_Scene slot; their matrices are carried
		// here directly.
		transform_index = INVALID_INDEX,
		projection = camera.projection,
		view = view,
		projection_matrix = projection,
		view_projection_matrix = mat4_mul(projection, view),
		near_plane = near,
		far_plane = far,
		width = u32(max(src.viewport_w, 1)),
		height = u32(max(src.viewport_h, 1)),
	}
}
