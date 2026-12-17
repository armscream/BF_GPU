package BF_GPU

import "base:runtime"
import "core:testing"

import Core "../../Core"
import CoreEditor "../../Core/Editor"

@(test)
preview_viewport_service_lifecycle :: proc(t: ^testing.T) {
	// The provider state outlives a single test; never let it hold a per-test
	// tracking allocator.
	preview_state_ensure_init(runtime.heap_allocator())
	desc := CoreEditor.Preview_Viewport_Desc {
		width   = 0,
		height  = 0,
		visible = false,
		camera  = CoreEditor.Preview_Viewport_Camera {
			position    = {0, 2, 5},
			fov_degrees = 0,
		},
	}

	handles: [CoreEditor.PREVIEW_VIEWPORT_MAX + 1]CoreEditor.Preview_Viewport_Handle
	count := 0
	defer {
		for i in 0 ..< count {
			if handles[i] != CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID {
				preview_viewport_service_destroy(nil, handles[i])
			}
		}
	}

	for count <= CoreEditor.PREVIEW_VIEWPORT_MAX {
		handles[count] = preview_viewport_service_create(nil, &desc)
		if handles[count] == CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID do break
		count += 1
	}
	testing.expect_value(t, count, CoreEditor.PREVIEW_VIEWPORT_MAX)
	if count == 0 do return
	handle := handles[0]

	texture := preview_viewport_service_texture_handle(nil, handle)
	testing.expect(t, texture != 0, "viewport exposes a stable texture id")

	camera: CoreEditor.Preview_Viewport_Camera
	testing.expect(t, preview_viewport_service_camera(nil, handle, &camera))
	testing.expect_value(t, camera.fov_degrees, f32(45))
	testing.expect_value(t, camera.near_plane, f32(0.1))
	testing.expect(t, camera.far_plane > 999, "camera gets a default far plane")
	testing.expect_value(t, camera.up[1], f32(1))

	updated := camera
	updated.position = {3, 4, 5}
	testing.expect(t, preview_viewport_service_set_camera(nil, handle, &updated))
	testing.expect(t, preview_viewport_service_camera(nil, handle, &camera))
	testing.expect_value(t, camera.position[0], f32(3))

	testing.expect(t, preview_viewport_service_resize(nil, handle, 640, 480))
	testing.expect(t, !preview_viewport_service_resize(nil, handle, 0, 480))
	testing.expect_value(t, preview_viewport_service_texture_handle(nil, handle), texture)

	// Zero dimensions on update retain the current extent.
	update_desc := CoreEditor.Preview_Viewport_Desc{visible = true}
	testing.expect(t, preview_viewport_service_update(nil, handle, &update_desc))
	testing.expect(t, preview_viewport_service_set_visible(nil, handle, false))
	testing.expect(t, preview_viewport_service_set_visible(nil, handle, true))

	preview_viewport_service_destroy(nil, handle)
	handles[0] = CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID
	testing.expect_value(t, preview_viewport_service_texture_handle(nil, handle), u32(0))
	testing.expect(t, !preview_viewport_service_update(nil, handle, &update_desc))
	testing.expect(t, !preview_viewport_service_set_visible(nil, handle, true))
	testing.expect(t, !preview_viewport_service_camera(nil, handle, &camera))
	// Releasing an already-released handle is a safe no-op.
	preview_viewport_service_destroy(nil, handle)
}

@(test)
preview_actor_service_rejects_invalid_requests :: proc(t: ^testing.T) {
	preview_state_ensure_init(runtime.heap_allocator())
	testing.expect_value(t,
		preview_actor_service_create(nil, nil),
		CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID)
	empty := CoreEditor.Preview_Actor_Desc{}
	testing.expect_value(t,
		preview_actor_service_create(nil, &empty),
		CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID)

	invalid := CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID
	testing.expect(t, !preview_actor_service_update(nil, invalid, &empty))
	testing.expect_value(t, preview_actor_service_entity(nil, invalid), Core.ENTITY_HANDLE_INVALID)
	lo, hi: [3]f32
	testing.expect(t, !preview_actor_service_bounds(nil, invalid, &lo, &hi))
	preview_actor_service_destroy(nil, invalid)

	testing.expect(t, !preview_actor_has_skeleton(invalid))
	testing.expect_value(t, preview_actor_clip_count(invalid), 0)
}

@(test)
ui_draw_service_external_texture_mapping :: proc(t: ^testing.T) {
	block: GPU_UI_Service_Block
	block.state.allocator = context.allocator
	block.state.external_textures = make(map[u32]GPU_UI_External_Texture, context.allocator)
	defer delete(block.state.external_textures)

	testing.expect(t, gpu_ui_texture_bind_external(&block, 42, 320, 200))
	entry, found := block.state.external_textures[42]
	testing.expect(t, found, "external texture id is recorded")
	testing.expect_value(t, entry.width, i32(320))
	testing.expect_value(t, entry.height, i32(200))

	testing.expect(t, !gpu_ui_texture_bind_external(&block, 0, 320, 200))
	testing.expect(t, !gpu_ui_texture_bind_external(&block, 43, 0, 200))

	gpu_ui_texture_unbind_external(&block, 42)
	_, found = block.state.external_textures[42]
	testing.expect(t, !found, "external texture id is removed on unbind")
	// Unbinding or destroying an unknown id is a no-op.
	gpu_ui_texture_unbind_external(&block, 42)
	gpu_ui_texture_destroy(&block, 42)
}
