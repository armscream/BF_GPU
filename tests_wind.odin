// CPU-only tests for the wind-field calm probe that gates the cached dynamic
// shadow layers and mirrors FoliageWind.glsl's early-out threshold.

package BF_GPU

import "core:testing"
import formats "../../Shared/Asset_Formats"

@(test)
wind_field_active_tracks_grid_and_macro_fallback :: proc(t: ^testing.T) {
	fc := &BF_GPU_STATE.module.frame_ctx.frame_ctx
	saved_fc := fc^
	saved_state := WIND_FIELD_STATE
	defer {
		fc^ = saved_fc
		WIND_FIELD_STATE = saved_state
	}
	WIND_FIELD_STATE = {}
	fc^ = {}
	testing.expect(t, !wind_field_active(), "zero macro wind is calm")

	fc.sky_wind_x = 0.03
	testing.expect(t, wind_field_active(), "macro fallback at or above the threshold is active")

	WIND_FIELD_STATE.initialized = true
	WIND_FIELD_STATE.addr[0] = 1
	WIND_FIELD_STATE.max_speed = 0.01
	fc.wind_field_valid = 1
	fc.wind_field_size = WIND_FIELD_SIZE
	testing.expect(t, !wind_field_active(), "baked grid below the threshold is calm")

	WIND_FIELD_STATE.max_speed = WIND_FIELD_ACTIVE_MIN_SPEED
	testing.expect(t, wind_field_active(), "baked grid at the threshold is active")
}

@(test)
leaf_cluster_shadow_proxy_suppresses_per_leaf_casters :: proc(t: ^testing.T) {
	wind := formats.BMODEL_WIND_FLAG_ENABLED | formats.BMODEL_WIND_FLAG_MATERIAL
	bark := loader_shadow_class_for_slot("bark", wind, false)
	branches := loader_shadow_class_for_slot("branches", wind, false)
	leaves := loader_shadow_class_for_slot("leaves", wind, false)
	proxy := loader_shadow_class_for_slot("leaves_shadow", wind, false)
	testing.expect_value(t, bark, SHADOW_CASTER_CLASS_BRANCH)
	testing.expect_value(t, branches, SHADOW_CASTER_CLASS_BRANCH)
	testing.expect_value(t, leaves, SHADOW_CASTER_CLASS_LEAF)
	testing.expect_value(t, proxy, SHADOW_CASTER_CLASS_LEAF | SHADOW_CASTER_CLASS_CLUSTER_PROXY)

	classes := [?]u32{bark, branches, leaves, proxy}
	loader_apply_leaf_cluster_proxy_classes(classes[:], true)
	// Wood keeps casting every frame; the leaf slot hands its shadow to the proxy.
	testing.expect_value(t, classes[0], SHADOW_CASTER_CLASS_BRANCH)
	testing.expect_value(t, classes[1], SHADOW_CASTER_CLASS_BRANCH)
	testing.expect_value(t, classes[2], SHADOW_CASTER_CLASS_NO_CAST)
	testing.expect_value(t, classes[3], SHADOW_CASTER_CLASS_LEAF | SHADOW_CASTER_CLASS_CLUSTER_PROXY)

	// A/B off replays the per-leaf caster path and suppresses the proxy.
	classes_off := [?]u32{bark, branches, leaves, proxy}
	loader_apply_leaf_cluster_proxy_classes(classes_off[:], false)
	testing.expect_value(t, classes_off[0], SHADOW_CASTER_CLASS_BRANCH)
	testing.expect_value(t, classes_off[2], SHADOW_CASTER_CLASS_LEAF)
	testing.expect_value(t, classes_off[3], SHADOW_CASTER_CLASS_CLUSTER_PROXY | SHADOW_CASTER_CLASS_NO_CAST)

	// Models without a proxy slot keep their per-leaf casters.
	plain := [?]u32{bark, leaves}
	loader_apply_leaf_cluster_proxy_classes(plain[:], true)
	testing.expect_value(t, plain[0], SHADOW_CASTER_CLASS_BRANCH)
	testing.expect_value(t, plain[1], SHADOW_CASTER_CLASS_LEAF)
}

@(test)
wind_casters_never_use_the_cached_static_shadow_layers :: proc(t: ^testing.T) {
	// FoliageWind.glsl displaces a wind-flagged slot only with the MATERIAL flag,
	// and it sways trunk/bark too. Any such caster in the solid class would put
	// its shadow in the cached static layer, where it stays behind the swaying
	// mesh until the next static refresh.
	wind := formats.BMODEL_WIND_FLAG_ENABLED | formats.BMODEL_WIND_FLAG_MATERIAL
	testing.expect_value(
		t,
		loader_shadow_class_for_slot("bark", wind, false),
		SHADOW_CASTER_CLASS_BRANCH,
	)
	testing.expect_value(
		t,
		loader_shadow_class_for_slot("trunk", formats.BMODEL_WIND_FLAG_MATERIAL, false),
		SHADOW_CASTER_CLASS_BRANCH,
	)
	testing.expect_value(
		t,
		loader_shadow_class_for_slot("leaves", wind, false),
		SHADOW_CASTER_CLASS_LEAF,
	)
	testing.expect_value(
		t,
		loader_shadow_class_for_slot("frond", wind, false),
		SHADOW_CASTER_CLASS_FROND,
	)
	// Without the material flag the vertex path never displaces the slot, so it
	// can keep the cached static layers.
	testing.expect_value(
		t,
		loader_shadow_class_for_slot("bark", formats.BMODEL_WIND_FLAG_ENABLED, false),
		SHADOW_CASTER_CLASS_SOLID,
	)
	testing.expect_value(
		t,
		loader_shadow_class_for_slot("leaves", 0, false),
		SHADOW_CASTER_CLASS_SOLID,
	)
}
