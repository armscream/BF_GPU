// BF_GPU/Vt_Probe.odin
//
// Debug probe for the hardware sparse path. Given a cooked .btex, it creates a
// sparse image, binds its mips above 0, and tears it down. Run with
// BF_GPU_VT_PROBE=<path>.btex to validate the create/bind primitives against the
// driver (and the validation layer) before the loader switches textures onto
// this path.

package BF_GPU

import "core:log"
import "core:os"
import formats "../../Shared/Asset_Formats"

vulkan_sparse_probe :: proc(path: string) -> bool {
	data, read_err := os.read_entire_file(path, context.temp_allocator)
	if read_err != nil {
		log.errorf("[BF_GPU/VT] probe: read %q failed", path)
		return false
	}
	view, parsed := formats.btex_view_parse(data, context.temp_allocator)
	if !parsed {
		log.errorf("[BF_GPU/VT] probe: %q is not a valid .btex", path)
		return false
	}
	defer formats.btex_view_destroy(&view)

	format := btex_image_format(view.header.format, view.flags)
	if format == nil {
		log.errorf("[BF_GPU/VT] probe: unsupported .btex format %d", view.header.format)
		return false
	}

	desc := Image_Description {
		format       = format.?,
		extent       = {view.header.width, view.header.height},
		mip_count    = view.header.mip_count,
		usage        = {.Sampled, .Transfer_Dst},
		array_layers = 1,
		samples      = 1,
	}
	img, created := vulkan_sparse_image_create(desc)
	if !created {
		log.error("[BF_GPU/VT] probe: sparse image creation failed")
		return false
	}
	defer vulkan_sparse_image_destroy(&img)

	log.infof(
		"[BF_GPU/VT] probe: %dx%d mips=%d gran=%dx%d tail_lod=%d tail_off=%d tail_size=%d mem=%d virtual=%v",
		img.width, img.height, img.mip_count,
		img.granularity.width, img.granularity.height,
		img.tail_first_lod, img.tail_offset, img.tail_size, img.memory_size,
		formats.btex_is_virtual(view.flags),
	)

	if !vulkan_sparse_bind_mips_above_zero(&img) {
		log.error("[BF_GPU/VT] probe: binding mips above 0 failed")
		return false
	}
	log.info("[BF_GPU/VT] probe: bound mips above 0 successfully")
	return true
}
