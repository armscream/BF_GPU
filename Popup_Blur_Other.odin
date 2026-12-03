#+build !windows
package BF_GPU

// Owning and DWM blur are Win32-only. Other platforms still get a real window
// per float, composited opaquely.
import sdl "vendor:sdl3"

win_popup_enable_blur :: proc(window: ^sdl.Window) {
	_ = window
}
