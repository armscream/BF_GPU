// Engine/src/Modules/BF_GPU/tests_view_panes.odin
package BF_GPU

import "core:testing"
import "../../Core"

@(test)
test_view_panes_target_extent_uses_largest_pane :: proc(t: ^testing.T) {
	panes := [2]Core.Renderer_View_Pane {
		{rect = {0, 0, 0.25, 1.0}},
		{rect = {0.25, 0, 0.75, 1.0}},
	}
	set_view_panes(&panes[0], 2)
	defer set_view_panes(nil, 0)

	testing.expect(t, view_panes_active())
	extent, active := view_panes_target_extent({1000, 800})
	testing.expect(t, active)
	testing.expect_value(t, extent.width, u32(750))
	testing.expect_value(t, extent.height, u32(800))

	set_view_panes(nil, 0)
	testing.expect(t, !view_panes_active())
	_, active = view_panes_target_extent({1000, 800})
	testing.expect(t, !active)
}

@(test)
test_view_panes_sanitize_invalid_rects :: proc(t: ^testing.T) {
	panes := [1]Core.Renderer_View_Pane {
		{rect = {0, 0, 0, 0}},
	}
	set_view_panes(&panes[0], 1)
	defer set_view_panes(nil, 0)

	extent, active := view_panes_target_extent({1000, 800})
	testing.expect(t, active)
	testing.expect_value(t, extent.width, u32(1000))
	testing.expect_value(t, extent.height, u32(800))
}
