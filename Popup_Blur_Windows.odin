#+build windows
package BF_GPU

// DWM composition for float windows: Windows 11 system backdrop, else acrylic via
// the undocumented SetWindowCompositionAttribute, else opaque. The swapchain must
// be non-opaque (see UI_Targets.odin).

import "core:log"
import "core:sys/windows"
import sdl "vendor:sdl3"

@(private)
POPUP_BLUR_LOGGED: bool

@(private)
Acrylic_State :: enum i32 {
	Disabled             = 0,
	Gradient             = 1,
	Transparent_Gradient = 2,
	Blur_Behind          = 3,
	Acrylic_Blur_Behind  = 4,
}

@(private)
Accent_Policy :: struct {
	state:          Acrylic_State,
	flags:          u32,
	gradient_color: u32, // AABBGGRR
	animation_id:   u32,
}

@(private)
Window_Composition_Attribute_Data :: struct {
	attribute: u32,
	data:      rawptr,
	size:      uint,
}

@(private)
WCA_ACCENT_POLICY :: u32(19)

@(private)
Set_Window_Composition_Attribute :: proc "system" (
	window: windows.HWND,
	data: ^Window_Composition_Attribute_Data,
) -> windows.BOOL

@(private)
win_popup_hwnd :: proc(window: ^sdl.Window) -> (windows.HWND, bool) {
	if window == nil do return {}, false
	properties := sdl.GetWindowProperties(window)
	raw := sdl.GetPointerProperty(properties, sdl.PROP_WINDOW_WIN32_HWND_POINTER, nil)
	if raw == nil do return {}, false
	return cast(windows.HWND)raw, true
}

@(private)
win_popup_acrylic :: proc(hwnd: windows.HWND) -> bool {
	user32 := windows.GetModuleHandleW(windows.L("user32.dll"))
	if user32 == nil do return false
	address := windows.GetProcAddress(user32, "SetWindowCompositionAttribute")
	if address == nil do return false

	set_attribute := cast(Set_Window_Composition_Attribute)address
	policy := Accent_Policy {
		state          = .Acrylic_Blur_Behind,
		flags          = 2, // draw the gradient over the whole client area
		gradient_color = 0x01000000, // near-zero black tint (alpha 1)
	}
	data := Window_Composition_Attribute_Data {
		attribute = WCA_ACCENT_POLICY,
		data      = &policy,
		size      = size_of(policy),
	}
	return set_attribute(hwnd, &data) != false
}

// Safe to call more than once; failure leaves the window opaque.
win_popup_enable_blur :: proc(window: ^sdl.Window) {
	hwnd, ok := win_popup_hwnd(window)
	if !ok do return

	margins := windows.MARGINS{-1, -1, -1, -1}
	_ = windows.DwmExtendFrameIntoClientArea(hwnd, &margins)

	backdrop_type := i32(3) // DWMSBT_TRANSIENTWINDOW (acrylic)
	hr := windows.DwmSetWindowAttribute(
		hwnd,
		u32(windows.DWMWINDOWATTRIBUTE.DWMWA_SYSTEMBACKDROP_TYPE),
		&backdrop_type,
		u32(size_of(backdrop_type)),
	)
	if hr >= 0 do return
	if win_popup_acrylic(hwnd) do return

	if !POPUP_BLUR_LOGGED {
		POPUP_BLUR_LOGGED = true
		log.info("[BF_GPU] popup: OS blur unavailable; float windows render opaque")
	}
}
