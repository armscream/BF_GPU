// CPU-only debug-view selection tests. The env override and service mirror both
// resolve names through the same parser, which is all that is pinned here.

package BF_GPU

import "core:testing"

@(test)
debug_view_from_string_accepts_names_and_indices :: proc(t: ^testing.T) {
	view, ok := debug_view_from_string("ChunkBounds")
	testing.expect(t, ok)
	testing.expect_value(t, view, .ChunkBounds)

	view, ok = debug_view_from_string("chunk-bounds")
	testing.expect(t, ok)
	testing.expect_value(t, view, .ChunkBounds)

	view, ok = debug_view_from_string("  ambient_occlusion  ")
	testing.expect(t, ok)
	testing.expect_value(t, view, .AmbientOcclusion)

	view, ok = debug_view_from_string("10")
	testing.expect(t, ok)
	testing.expect_value(t, view, .LightComplexity)
}

@(test)
debug_view_from_string_rejects_unknown :: proc(t: ^testing.T) {
	_, ok := debug_view_from_string("not-a-view")
	testing.expect(t, !ok)

	_, ok = debug_view_from_string("999")
	testing.expect(t, !ok)

	_, ok = debug_view_from_string("")
	testing.expect(t, !ok)
}

@(test)
debug_view_name_is_total :: proc(t: ^testing.T) {
	view := Debug_View(200)
	testing.expect_value(t, debug_view_name(view), "Off")
}

// The frozen CullingBounds overlay draws the pinned snapshot, whose occluded flag
// was baked at freeze time; Hi-Z-rejected terrain must still read red while pinned.
@(test)
culling_debug_terrain_occluded_is_red_when_frozen :: proc(t: ^testing.T) {
	prev := CULLING_DEBUG_FROZEN
	defer CULLING_DEBUG_FROZEN = prev
	CULLING_DEBUG_FROZEN = true

	red := culling_debug_terrain_color(Culling_Debug_Box{kind = 1, occluded = true})
	testing.expect_value(t, red, [4]f32{1.8, 0.2, 0.2, 1.0})

	blue := culling_debug_terrain_color(Culling_Debug_Box{kind = 1})
	testing.expect_value(t, blue, [4]f32{0.6, 2.4, 3.6, 1.0})

	grey := culling_debug_terrain_color(Culling_Debug_Box{kind = 1, culled = true})
	testing.expect_value(t, grey, [4]f32{0.5, 0.5, 0.5, 1.0})
}
