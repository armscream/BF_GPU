// CPU-only tests for the descriptor backend abstraction. Device behaviour is
// covered by the capture gate; the capability gate, region arithmetic and
// bindless index tables are pinned here so the buffer backend cannot renumber
// slots relative to the descriptor-set backend.

package BF_GPU

import "core:testing"
import "core:sync"
import vk "vendor:vulkan"

// The test runner executes tests in parallel, so serialise the ones that touch
// the package-global VULKAN_DESCRIPTOR_STATE.
@(private)
DESCRIPTOR_STATE_TEST_MUTEX: sync.Mutex

@(private)
descriptor_test_state_begin :: proc() -> Vulkan_Descriptor_State {
	previous := VULKAN_DESCRIPTOR_STATE
	VULKAN_DESCRIPTOR_STATE = Vulkan_Descriptor_State {
		initialized        = true,
		texture_to_index   = make(map[Gpu_Image_Handle]u32),
		index_to_texture   = make([dynamic]Gpu_Image_Handle),
		free_texture_slots = make([dynamic]u32),
	}
	return previous
}

@(private)
descriptor_test_state_end :: proc(previous: Vulkan_Descriptor_State) {
	delete(VULKAN_DESCRIPTOR_STATE.texture_to_index)
	delete(VULKAN_DESCRIPTOR_STATE.index_to_texture)
	delete(VULKAN_DESCRIPTOR_STATE.free_texture_slots)
	VULKAN_DESCRIPTOR_STATE = previous
}

@(test)
descriptor_backend_requires_capability_and_opt_in :: proc(t: ^testing.T) {
	// Not capable: sets always win, whatever the environment says.
	testing.expect_value(t, descriptor_backend_select(false, true, "1"), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(false, true, "on"), Descriptor_Backend.Set)

	// Capable but not recommended: sets stay the baseline unless forced.
	testing.expect_value(t, descriptor_backend_select(true, false, ""), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(true, false, "0"), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(true, false, "off"), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(true, false, "false"), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(true, false, "1"), Descriptor_Backend.Buffer)

	// Capable and recommended: buffer is the default, but the environment can
	// still force descriptor sets back on.
	testing.expect_value(t, descriptor_backend_select(true, true, ""), Descriptor_Backend.Buffer)
	testing.expect_value(t, descriptor_backend_select(true, true, "0"), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(true, true, "off"), Descriptor_Backend.Set)
	testing.expect_value(t, descriptor_backend_select(true, true, "1"), Descriptor_Backend.Buffer)
	testing.expect_value(t, descriptor_backend_select(true, true, "on"), Descriptor_Backend.Buffer)
}

@(test)
descriptor_buffer_frame_offset_is_linear :: proc(t: ^testing.T) {
	frame_size := vk.DeviceSize(4096)
	testing.expect_value(t, descriptor_buffer_frame_offset(0, frame_size), vk.DeviceSize(0))
	testing.expect_value(t, descriptor_buffer_frame_offset(1, frame_size), vk.DeviceSize(4096))
	testing.expect_value(t, descriptor_buffer_frame_offset(2, frame_size), vk.DeviceSize(8192))
	// Negative frames clamp to 0; the arithmetic must never wrap.
	testing.expect_value(t, descriptor_buffer_frame_offset(-1, frame_size), vk.DeviceSize(0))
}

@(test)
descriptor_texture_slots_are_stable_and_recycled :: proc(t: ^testing.T) {
	sync.mutex_lock(&DESCRIPTOR_STATE_TEST_MUTEX)
	defer sync.mutex_unlock(&DESCRIPTOR_STATE_TEST_MUTEX)

	previous := descriptor_test_state_begin()
	defer descriptor_test_state_end(previous)

	first := vulkan_descriptor_acquire_texture_slot(Gpu_Image_Handle(1))
	second := vulkan_descriptor_acquire_texture_slot(Gpu_Image_Handle(2))
	testing.expect_value(t, first, u32(0))
	testing.expect_value(t, second, u32(1))

	// Freeing the first slot and acquiring again recycles it, keeping a
	// texture's index stable across resource replacement.
	append(&VULKAN_DESCRIPTOR_STATE.free_texture_slots, first)
	recycled := vulkan_descriptor_acquire_texture_slot(Gpu_Image_Handle(3))
	testing.expect_value(t, recycled, first)
}

@(test)
descriptor_rebind_preserves_bindless_index :: proc(t: ^testing.T) {
	sync.mutex_lock(&DESCRIPTOR_STATE_TEST_MUTEX)
	defer sync.mutex_unlock(&DESCRIPTOR_STATE_TEST_MUTEX)

	previous := descriptor_test_state_begin()
	defer descriptor_test_state_end(previous)

	old_handle := Gpu_Image_Handle(10)
	new_handle := Gpu_Image_Handle(11)
	slot: u32 = 3
	VULKAN_DESCRIPTOR_STATE.texture_to_index[old_handle] = slot
	append(&VULKAN_DESCRIPTOR_STATE.index_to_texture, old_handle)
	// Pad the reverse table so `slot` is addressable.
	for len(VULKAN_DESCRIPTOR_STATE.index_to_texture) <= int(slot) {
		append(&VULKAN_DESCRIPTOR_STATE.index_to_texture, Gpu_Image_Handle(0))
	}

	// A non-null placeholder view; the write path early-outs without a device,
	// so the index bookkeeping is what is under test.
	fake_view := vk.ImageView(rawptr(uintptr(1)))
	index := vulkan_descriptor_rebind_texture(old_handle, new_handle, fake_view, .SHADER_READ_ONLY_OPTIMAL)
	testing.expect_value(t, index, slot)

	testing.expect_value(t, VULKAN_DESCRIPTOR_STATE.texture_to_index[new_handle], slot)
	_, old_present := VULKAN_DESCRIPTOR_STATE.texture_to_index[old_handle]
	testing.expect(t, !old_present)
	testing.expect_value(t, VULKAN_DESCRIPTOR_STATE.index_to_texture[slot], new_handle)
}
