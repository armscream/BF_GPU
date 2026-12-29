// BF_GPU/Vk_Bind_Cache.odin
//
// Tracks the last graphics pipeline bound per command buffer so consecutive
// identical binds are elided. Vulkan binding persistence applies across render
// scopes within a command buffer; the table is cleared whenever a command
// buffer is reset.

package BF_GPU

import vk "vendor:vulkan"

@(private)
Cmd_Bind_Cache_Entry :: struct {
	cmd:      vk.CommandBuffer,
	pipeline: vk.Pipeline,
}

@(private)
CMD_BIND_CACHE_SIZE :: 16

@(private)
CMD_BIND_CACHE: [CMD_BIND_CACHE_SIZE]Cmd_Bind_Cache_Entry

@(private)
CMD_BIND_CACHE_NEXT: int

// Called from vulkan_begin_command_buffer after reset.
vulkan_cmd_bind_cache_reset :: proc(cmd: vk.CommandBuffer) {
	if cmd == {} do return
	for &entry in CMD_BIND_CACHE {
		if entry.cmd == cmd {
			entry.pipeline = {}
		}
	}
}

vulkan_cmd_bind_graphics :: proc(cmd: vk.CommandBuffer, pipeline: vk.Pipeline) {
	if cmd == {} || pipeline == {} do return
	for &entry in CMD_BIND_CACHE {
		if entry.cmd == cmd {
			if entry.pipeline == pipeline do return
			entry.pipeline = pipeline
			vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
			return
		}
	}
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	entry := &CMD_BIND_CACHE[CMD_BIND_CACHE_NEXT % CMD_BIND_CACHE_SIZE]
	CMD_BIND_CACHE_NEXT += 1
	entry^ = Cmd_Bind_Cache_Entry{cmd = cmd, pipeline = pipeline}
}
