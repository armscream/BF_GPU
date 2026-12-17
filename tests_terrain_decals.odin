// Engine/src/Modules/BF_GPU/tests_terrain_decals.odin
//
// The micro-decal normal-depth layer: configure/stamp/sample and the promise
// that it is a separate layer (no height/topology interaction).
package BF_GPU

import "core:sync"
import "core:testing"

@(test)
test_terrain_decals_stamp_and_sample :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 256), "configure")
	centre, centre_ok := terrain_decals_sample(32, 32)
	testing.expect(t, centre_ok, "sample inside the layer")
	testing.expect_value(t, centre.coverage, f32(0))

	testing.expect(t, terrain_decal_stamp(32, 32, 4, 1, 0, 0.5, 1), "stamp")
	stamped, stamped_ok := terrain_decals_sample(32, 32)
	testing.expect(t, stamped_ok, "sample after stamp")
	testing.expect(t, stamped.coverage > 0.9, "centre coverage is full")
	testing.expect(t, stamped.normal.x > 0.9, "normal perturbation is preserved")
	testing.expect(t, abs(stamped.normal.y) < 0.1, "orthogonal normal component stays near zero")
	testing.expect(t, abs(stamped.depth - 0.5) < 0.02, "depth weight is stored")

	// Outside the ellipse there is no coverage.
	outside, outside_ok := terrain_decals_sample(32 + 4.5, 32)
	testing.expect(t, outside_ok, "sample outside radius is still inside the layer")
	testing.expect(t, outside.coverage < 0.01, "no coverage outside the radius")

	// A second stamp with a different normal blends the normal, not the height.
	testing.expect(t, terrain_decal_stamp(32, 32, 4, 0, 1, 0.9, 0.5), "second stamp")
	blended, _ := terrain_decals_sample(32, 32)
	testing.expect(t, blended.normal.y > blended.normal.x, "normal tilts toward the second stamp")
	testing.expect(t, blended.depth > 0.8, "depth keeps the strongest value")
}

@(test)
test_terrain_decals_configure_is_stable :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 128), "configure")
	revision := TERRAIN_DECALS.layers[0].revision
	testing.expect(t, terrain_decal_stamp(16, 16, 2, 0, 1, 0.2, 1), "stamp")

	// Same bounds/resolution: a sculpt revision must not wipe painted decals.
	testing.expect(t, terrain_decals_configure(0, 0, 64, 128), "reconfigure same")
	testing.expect_value(t, TERRAIN_DECALS.layers[0].revision, revision + 1)
	if sample, ok := terrain_decals_sample(16, 16); ok {
		testing.expect(t, sample.coverage > 0.9, "decals survive an unchanged configure")
	} else {
		testing.fail_now(t, "sample after unchanged configure")
	}

	// Moving the bounds starts a new texel frame and clears the layer.
	testing.expect(t, terrain_decals_configure(1, 0, 64, 128), "reconfigure moved")
	if sample, ok := terrain_decals_sample(16, 16); ok {
		testing.expect_value(t, sample.coverage, f32(0))
	} else {
		testing.fail_now(t, "sample after moved configure")
	}
}

@(test)
test_terrain_decal_shoulder_flattens_the_core :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 256), "configure")
	// A sample well inside the radius but not at the centre falls off under the
	// default smooth profile and stays stronger with a hard shoulder.
	testing.expect(t, terrain_decal_stamp_shaped(32, 32, 8, 1, 0, 0.5, 1, 0), "soft stamp")
	soft, soft_ok := terrain_decals_sample(32 + 5, 32)
	terrain_decals_clear()
	testing.expect(t, terrain_decals_configure(0, 0, 64, 256), "reconfigure")
	testing.expect(t, terrain_decal_stamp_shaped(32, 32, 8, 1, 0, 0.5, 1, 1), "shoulder stamp")
	hard, hard_ok := terrain_decals_sample(32 + 5, 32)
	testing.expect(t, soft_ok && hard_ok, "samples inside the layer")
	testing.expect(t, hard.coverage > soft.coverage, "the shoulder keeps the core stronger")
}

@(test)
test_terrain_decals_resolution_is_capped :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 1_000_000), "configure huge")
	testing.expect_value(t, TERRAIN_DECALS.layers[0].resolution, TERRAIN_DECAL_MAX_RES)
	testing.expect_value(t, len(TERRAIN_DECALS.layers[0].texels), int(TERRAIN_DECAL_MAX_TEXELS))

	testing.expect(t, terrain_decals_configure(0, 0, 64, 1), "configure tiny")
	testing.expect_value(t, TERRAIN_DECALS.layers[0].resolution, TERRAIN_DECAL_MIN_RES)
}

@(test)
test_terrain_decals_are_per_instance_and_track_textured_marks :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear_at(0)
	defer terrain_decals_clear_at(1)

	testing.expect(t, terrain_decals_configure_at(0, 0, 0, 32, 64), "configure region 0")
	testing.expect(t, terrain_decals_configure_at(1, 100, 0, 32, 64), "configure region 1")
	testing.expect(t, terrain_decal_stamp_shaped_at(0, 8, 8, 2, 1, 0, 0.4, 1, 0.5), "stamp region 0")
	testing.expect(t, terrain_decal_stamp_shaped_at(1, 108, 8, 2, 0, 1, 0.8, 1, 0), "stamp region 1")

	first, first_ok := terrain_decals_sample_at(0, 8, 8)
	second, second_ok := terrain_decals_sample_at(1, 108, 8)
	testing.expect(t, first_ok && second_ok, "both region layers sample")
	testing.expect(t, first.coverage > 0.9 && second.coverage > 0.9, "region stamps land in their own layer")
	empty, empty_ok := terrain_decals_sample_at(0, 24, 24)
	testing.expect(t, empty_ok && empty.coverage < 0.01, "region 0 still has an empty spot")

	texture_index := u32(0x01000007)
	testing.expect(
		t, terrain_decal_stamp_textured_at(1, 108, 8, 3, 0.5, 0, 1, 0.3, 0.9, 0.25, texture_index),
		"textured stamp",
	)
	testing.expect_value(t, TERRAIN_DECALS.layers[1].entry_count, 1)
	entry := TERRAIN_DECALS.layers[1].entries[0]
	testing.expect_value(t, entry.center_rot[0], f32(108))
	testing.expect_value(t, entry.center_rot[1], f32(8))
	testing.expect_value(t, entry.center_rot[2], f32(3))
	testing.expect_value(t, entry.center_rot[3], f32(0.5))
	testing.expect_value(t, transmute(u32)entry.params[1], texture_index)
	testing.expect_value(t, TERRAIN_DECALS.layers[0].entry_count, 0)
}
