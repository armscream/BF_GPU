// BF_GPU/Asset_LOD.odin
//
// Per-model LOD/cull profiles. The editor edits a profile for a model asset;
// the renderer folds it into the model-allocation table the GPU and CPU LOD
// selectors read, so every instance of that asset follows the same settings.
//
// Updates arrive on the editor thread and are staged here under a lock. The
// render stage applies them to the allocation table when the revision (or the
// model set) changes.

package BF_GPU

import "core:sync"
import "core:fmt"
import Core "../../Core"

ASSET_LOD_MAX :: 256

@(private)
Asset_LOD_Entry :: struct {
	asset:    Core.Asset_ID,
	settings: Core.Asset_LOD_Settings,
	// Billboard/imposter proxy textures bound through set_asset_lod_texture.
	// ASSET_INVALID when unset; resolved to a bindless index at apply time.
	billboard_texture: Core.Asset_ID,
	imposter_texture:  Core.Asset_ID,
	// missing_logged suppresses a repeated "profile has no loaded model" warning
	// while the asset waits to stream in.
	missing_logged:    bool,
}

@(private)
Asset_LOD_State :: struct {
	lock:             sync.Mutex,
	revision:         u64,
	applied_revision: u64,
	applied_models:   int,
	// store_revision catches a model that was evicted and its slot reused
	// without changing the table length.
	applied_store_revision: u64,
	count:            int,
	entries:          [ASSET_LOD_MAX]Asset_LOD_Entry,
}

@(private)
ASSET_LOD_STATE: Asset_LOD_State

// ASSET_LOD_LEVELS records how many LOD levels each model actually baked, keyed
// by asset id. The loader publishes on the render thread; the editor reads it
// (under the lock) to size the Inspector's View LOD menu to the real levels.
@(private)
ASSET_LOD_LEVELS: map[Core.Asset_ID]u32
@(private)
ASSET_LOD_LEVELS_LOCK: sync.Mutex

asset_lod_set_levels :: proc(asset: Core.Asset_ID, levels: u32) {
	if asset == Core.ASSET_INVALID do return
	sync.mutex_lock(&ASSET_LOD_LEVELS_LOCK)
	defer sync.mutex_unlock(&ASSET_LOD_LEVELS_LOCK)
	if ASSET_LOD_LEVELS == nil do ASSET_LOD_LEVELS = make(map[Core.Asset_ID]u32)
	ASSET_LOD_LEVELS[asset] = levels
}

asset_lod_get_levels :: proc(asset: Core.Asset_ID) -> u32 {
	if asset == Core.ASSET_INVALID do return 0
	sync.mutex_lock(&ASSET_LOD_LEVELS_LOCK)
	defer sync.mutex_unlock(&ASSET_LOD_LEVELS_LOCK)
	if ASSET_LOD_LEVELS == nil do return 0
	return ASSET_LOD_LEVELS[asset] or_else 0
}

// asset_lod_proxy_mode mirrors Culling.glsl::BfProxyMode: 0 = draw the mesh,
// 1 = billboard proxy, 2 = imposter proxy. A pinned proxy_mode wins; otherwise
// the per-asset distance thresholds pick the proxy. The CPU proxy fill and the
// GPU culling use the same inputs, so the mesh suppress and the draw agree.
asset_lod_proxy_mode :: proc(alloc: Gpu_Model_Allocation, distance: f32) -> u32 {
	if alloc.proxy_mode != 0 do return alloc.proxy_mode
	if alloc.imposter_distance > 0 && distance >= alloc.imposter_distance do return 2
	if alloc.billboard_distance > 0 && distance >= alloc.billboard_distance do return 1
	return 0
}

// set_asset_lod_texture_settings binds (or clears, when texture is
// ASSET_INVALID) a billboard or imposter proxy texture for one model asset.
set_asset_lod_texture_settings :: proc(
	asset: Core.Asset_ID,
	kind: Core.Asset_LOD_Texture_Kind,
	texture: Core.Asset_ID,
) {
	if asset == Core.ASSET_INVALID do return
	sync.mutex_lock(&ASSET_LOD_STATE.lock)
	defer sync.mutex_unlock(&ASSET_LOD_STATE.lock)

	entry := &ASSET_LOD_STATE.entries[0]
	found := false
	for i in 0 ..< ASSET_LOD_STATE.count {
		if ASSET_LOD_STATE.entries[i].asset == asset {
			entry = &ASSET_LOD_STATE.entries[i]
			found = true
			break
		}
	}
	if !found {
		if ASSET_LOD_STATE.count >= ASSET_LOD_MAX do return
		entry = &ASSET_LOD_STATE.entries[ASSET_LOD_STATE.count]
		entry.asset = asset
		entry.settings = Core.Asset_LOD_Settings{lod_override = Core.ASSET_LOD_AUTO}
		ASSET_LOD_STATE.count += 1
	}
	switch kind {
	case .Billboard: entry.billboard_texture = texture
	case .Imposter:  entry.imposter_texture = texture
	}
	ASSET_LOD_STATE.revision += 1
}

// set_asset_lod_settings stores (or replaces) the profile for one asset.
set_asset_lod_settings :: proc(asset: Core.Asset_ID, settings: Core.Asset_LOD_Settings) {
	if asset == Core.ASSET_INVALID do return
	sync.mutex_lock(&ASSET_LOD_STATE.lock)
	defer sync.mutex_unlock(&ASSET_LOD_STATE.lock)

	for i in 0 ..< ASSET_LOD_STATE.count {
		if ASSET_LOD_STATE.entries[i].asset == asset {
			ASSET_LOD_STATE.entries[i].settings = settings
			ASSET_LOD_STATE.revision += 1
			return
		}
	}
	if ASSET_LOD_STATE.count >= ASSET_LOD_MAX do return
	ASSET_LOD_STATE.entries[ASSET_LOD_STATE.count] = {
		asset = asset, settings = settings,
	}
	ASSET_LOD_STATE.count += 1
	ASSET_LOD_STATE.revision += 1
}

// asset_lod_apply writes the staged profiles into the model allocations. It
// runs on the render stage, after the loader has built this frame's models, so
// the table and the store's asset -> model map are stable.
asset_lod_apply :: proc(gpu: ^GPU_Scene, store: ^GPU_Resource_Store) {
	if !gpu_scene_is_valid(gpu) || store == nil do return

	sync.mutex_lock(&ASSET_LOD_STATE.lock)
	defer sync.mutex_unlock(&ASSET_LOD_STATE.lock)

	model_count := len(gpu.model_allocations.data)
	if ASSET_LOD_STATE.applied_revision == ASSET_LOD_STATE.revision &&
	   ASSET_LOD_STATE.applied_models == model_count &&
	   ASSET_LOD_STATE.applied_store_revision == store.revision {
		return
	}

	changed := false
	for i in 0 ..< ASSET_LOD_STATE.count {
		entry := &ASSET_LOD_STATE.entries[i]
		model_id, ok := store.model_by_asset[entry.asset]
		if !ok {
			// A pinned profile on an asset with no loaded model is a wiring error the
			// editor user should see once (the inspector silently "does nothing"
			// otherwise). Reset the flag when the model appears.
			if !entry.missing_logged {
				entry.missing_logged = true
				if entry.settings.lod_override != Core.ASSET_LOD_AUTO ||
				   entry.settings.cull_distance > 0 {
					fmt.printfln(
						"[BF_GPU] LOD profile: no loaded model for asset %d; the profile is idle until it streams in",
						entry.asset,
					)
				}
			}
			continue
		}
		entry.missing_logged = false
		index := int(model_id) - 1
		if index < 0 || index >= model_count do continue

		alloc := &gpu.model_allocations.data[index]
		alloc.lod_bias = entry.settings.lod_bias
		alloc.cull_distance = entry.settings.cull_distance
		alloc.lod_override = entry.settings.lod_override
		alloc.lod_distance = entry.settings.lod_distance
		alloc.billboard_distance = entry.settings.billboard_distance
		alloc.imposter_distance = entry.settings.imposter_distance
		alloc.billboard_texture = 0
		alloc.imposter_texture = 0
		if entry.billboard_texture != Core.ASSET_INVALID {
			if tex := gpu_texture_get(store, gpu_texture_find(store, entry.billboard_texture)); tex != nil {
				alloc.billboard_texture = tex.bindless_index
			}
		}
		if entry.imposter_texture != Core.ASSET_INVALID {
			if tex := gpu_texture_get(store, gpu_texture_find(store, entry.imposter_texture)); tex != nil {
				alloc.imposter_texture = tex.bindless_index
			}
		}
		// A pinned override resolves to a proxy render mode. The mesh draws are
		// skipped by the culling shaders and a proxy pass draws the quad; the
		// proxy falls back to a solid colour when no texture is bound yet.
		alloc.proxy_mode = 0
		if entry.settings.lod_override == Core.ASSET_LOD_BILLBOARD {
			alloc.proxy_mode = 1
		} else if entry.settings.lod_override == Core.ASSET_LOD_IMPOSTER {
			alloc.proxy_mode = 2
		}
		changed = true
	}

	// Re-apply when the model set grows: a model loaded after its profile was
	// set starts from the defaults until this pass reaches it.
	ASSET_LOD_STATE.applied_revision = ASSET_LOD_STATE.revision
	ASSET_LOD_STATE.applied_models = model_count
	ASSET_LOD_STATE.applied_store_revision = store.revision
	if changed do gpu_scene_mark_asset_dirty(gpu, .Global_Model_Allocation)
}
