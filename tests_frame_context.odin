// BF_GPU/tests_frame_context.odin
//
// Guards the FrameGlobalContext GLSL mirror against the host struct. Gpu_Types
// pins offsets and size with #asserts; this test parses the GLSL declaration so
// a field added, reordered or renamed on one side fails even before a shader is
// compiled.

package BF_GPU

import "core:fmt"
import "core:reflect"
import "core:strings"
import "core:testing"

FRAME_GLOBAL_CONTEXT_GLSL :: #load("Shaders/Includes/Common/FrameGlobalContext.glsl", string)
DRAW_COMPACTION_SHADER     :: #load("Shaders/Passes/Compaction/DrawCompaction.comp", string)
SHADOW_COMPACTION_SHADER   :: #load("Shaders/Passes/Compaction/ShadowCompaction.comp", string)
GEOMETRY_RESET_SHADER      :: #load("Shaders/Passes/Culling/Geometry/GeometryCullingCommandReset.comp", string)
MODEL_GLSL                 :: #load("Shaders/Includes/Common/Model.glsl", string)
SHADOW_CASCADE_GLSL        :: #load("Shaders/Includes/Common/ShadowCascade.glsl", string)
LIGHT_CULLING_PC_GLSL      :: #load("Shaders/Includes/PushConstants/LightCullingPC.glsl", string)
HIZ_LINEARIZE_PC_GLSL      :: #load("Shaders/Includes/PushConstants/HizLinearizeDepthPC.glsl", string)

@(private = "file")
Mirror_GLSL_Field :: struct {
	type:  string,
	name:  string,
	count: int,
}

@(private = "file")
Mirror_Alias :: struct {
	host: string,
	glsl: string,
}

@(private = "file")
mirror_name_equal :: proc(a, b: string) -> bool {
	i, j := 0, 0
	for {
		for i < len(a) && a[i] == '_' do i += 1
		for j < len(b) && b[j] == '_' do j += 1
		if i >= len(a) || j >= len(b) do return i >= len(a) && j >= len(b)
		ca, cb := a[i], b[j]
		if ca >= 'A' && ca <= 'Z' do ca += 'a' - 'A'
		if cb >= 'A' && cb <= 'Z' do cb += 'a' - 'A'
		if ca != cb do return false
		i += 1
		j += 1
	}
}

@(private = "file")
mirror_split_decl :: proc(decl: string) -> (type_tok, name_tok: string, ok: bool) {
	is_space :: proc(c: u8) -> bool { return c == ' ' || c == '\t' || c == '\r' }
	i := 0
	n := len(decl)
	for i < n && is_space(decl[i]) do i += 1
	t0 := i
	for i < n && !is_space(decl[i]) do i += 1
	if i <= t0 do return "", "", false
	type_tok = decl[t0:i]
	for i < n && is_space(decl[i]) do i += 1
	t1 := i
	for i < n && !is_space(decl[i]) do i += 1
	if i <= t1 do return "", "", false
	name_tok = decl[t1:i]
	return type_tok, name_tok, true
}

@(private = "file")
mirror_parse_glsl_fields :: proc(src: string, header: string) -> (fields: [dynamic]Mirror_GLSL_Field, ok: bool) {
	start := strings.index(src, header)
	if start < 0 do return nil, false
	start += len(header)
	end := strings.index(src[start:], "};")
	if end < 0 do return nil, false
	rest := src[start : start + end]
	for line_in in strings.split_lines_iterator(&rest) {
		line := line_in
		if comment := strings.index(line, "//"); comment >= 0 do line = line[:comment]
		line = strings.trim_space(line)
		if len(line) == 0 do continue
		line_rest := line
		for decl_in in strings.split_iterator(&line_rest, ";") {
			decl := strings.trim_space(decl_in)
			if len(decl) == 0 do continue
			type_tok, name_tok, good := mirror_split_decl(decl)
			if !good do return nil, false
			count := 1
			if lb := strings.index(name_tok, "["); lb >= 0 {
				rb := strings.index(name_tok[lb:], "]")
				if rb < 0 do return nil, false
				num := name_tok[lb + 1 : lb + rb]
				if len(num) == 0 do return nil, false
				v := 0
				for ch in num {
					if ch < '0' || ch > '9' do return nil, false
					v = v * 10 + int(ch - '0')
				}
				if v <= 0 do return nil, false
				count = v
				name_tok = name_tok[:lb]
			}
			append(&fields, Mirror_GLSL_Field{type = type_tok, name = name_tok, count = count})
		}
	}
	return fields, true
}

@(private = "file")
mirror_align_up :: proc(value, align: int) -> int {
	return (value + align - 1) / align * align
}

@(private = "file")
mirror_glsl_size_align :: proc(type_tok: string) -> (size, align: int) {
	switch type_tok {
	case "float", "uint", "int":
		return 4, 4
	case "vec2", "uvec2", "ivec2":
		return 8, 8
	case "vec3", "uvec3", "ivec3":
		return 12, 16
	case "vec4", "uvec4", "ivec4":
		return 16, 16
	case "mat2":
		return 16, 8
	case "mat3":
		return 36, 16
	case "mat4":
		return 64, 16
	}
	// Buffer references and other handle types are 64-bit device addresses.
	return 8, 8
}

@(private = "file")
mirror_check_host_struct :: proc(
	t: ^testing.T,
	$T: typeid,
	src: string,
	struct_name: string,
	aliases: []Mirror_Alias = nil,
) {
	header := fmt.tprintf("struct %s {{", struct_name)
	if strings.index(src, header) < 0 {
		header = fmt.tprintf("buffer %s {{", struct_name)
	}
	fields, ok := mirror_parse_glsl_fields(src, header)
	testing.expectf(t, ok, "parsed %s GLSL struct", struct_name)
	if !ok do return
	defer delete(fields)

	expected_names: [dynamic]string
	expected_offsets: [dynamic]int
	defer delete(expected_names)
	defer delete(expected_offsets)
	for field in reflect.struct_fields_zipped(T) {
		name := field.name
		for alias in aliases {
			if name == alias.host {
				name = alias.glsl
				break
			}
		}
		append(&expected_names, name)
		append(&expected_offsets, int(field.offset))
	}

	testing.expectf(t, len(fields) == len(expected_names),
		"%s: glsl field count %d vs host %d", struct_name, len(fields), len(expected_names))
	if len(fields) != len(expected_names) do return

	offset := 0
	max_align := 4
	for i in 0 ..< len(fields) {
		f := fields[i]
		size, align := mirror_glsl_size_align(f.type)
		stride := mirror_align_up(size, align)
		offset = mirror_align_up(offset, align)
		max_align = max(max_align, align)
		testing.expectf(t, mirror_name_equal(expected_names[i], f.name),
			"%s field %d: host %s vs glsl %s", struct_name, i, expected_names[i], f.name)
		testing.expectf(t, offset == expected_offsets[i],
			"%s field %d (%s): glsl offset %d vs host offset %d",
			struct_name, i, expected_names[i], offset, expected_offsets[i])
		offset += stride * f.count
	}
	testing.expectf(t, mirror_align_up(offset, max_align) == size_of(T),
		"%s: glsl size %d vs host size %d", struct_name,
		mirror_align_up(offset, max_align), size_of(T))
}

@(test)
frame_global_context_glsl_mirror_matches_host_struct :: proc(t: ^testing.T) {
	fields, ok := mirror_parse_glsl_fields(FRAME_GLOBAL_CONTEXT_GLSL, "struct FrameGlobalContext {")
	testing.expect(t, ok, "parsed the FrameGlobalContext GLSL struct")
	if !ok do return
	defer delete(fields)

	// Host names that predate the current naming convention differ from the
	// GLSL mirror only by an explicit alias.
	aliases := []Mirror_Alias{
		{"global_indirect_command_desc_buffer_addr", "global_indirect_command_descriptor_buffer_addr"},
		{"morton_chunk_indirect_dispatch_addr", "morton_chunk_indirect_dispatch_buffer_addr"},
		{"morton_chunk_indirect_draw_addr", "morton_chunk_indirect_draw_buffer_addr"},
		{"morton_chunk_visible_indirect_dispatch_addr", "morton_chunk_visible_indirect_dispatch_buffer_addr"},
	}

	expected_names: [dynamic]string
	expected_offsets: [dynamic]int
	defer delete(expected_names)
	defer delete(expected_offsets)

	for field in reflect.struct_fields_zipped(Gpu_Frame_Global_Context) {
		name := field.name
		if name == "sky_ambient" {
			// The host keeps one [3]f32; the mirror splits it into R/G/B floats.
			base := int(field.offset)
			append(&expected_names, "sky_ambient_r")
			append(&expected_names, "sky_ambient_g")
			append(&expected_names, "sky_ambient_b")
			append(&expected_offsets, base)
			append(&expected_offsets, base + 4)
			append(&expected_offsets, base + 8)
			continue
		}
		for alias in aliases {
			if name == alias.host {
				name = alias.glsl
				break
			}
		}
		append(&expected_names, name)
		append(&expected_offsets, int(field.offset))
	}

	testing.expect_value(t, len(fields), len(expected_names))
	if len(fields) != len(expected_names) {
		n := min(len(fields), len(expected_names))
		for i in 0 ..< n {
			if !mirror_name_equal(expected_names[i], fields[i].name) {
				testing.expectf(
					t, false, "field %d: host %s vs glsl %s",
					i, expected_names[i], fields[i].name)
				break
			}
		}
		return
	}

	offset := 0
	max_align := 4
	for i in 0 ..< len(fields) {
		f := fields[i]
		size, align := mirror_glsl_size_align(f.type)
		stride := mirror_align_up(size, align)
		offset = mirror_align_up(offset, align)
		max_align = max(max_align, align)
		testing.expectf(
			t, mirror_name_equal(expected_names[i], f.name),
			"field %d: host %s vs glsl %s", i, expected_names[i], f.name)
		testing.expectf(
			t, offset == expected_offsets[i],
			"field %d (%s): glsl offset %d vs host offset %d",
			i, expected_names[i], offset, expected_offsets[i])
		offset += stride * f.count
	}
	testing.expect_value(t, mirror_align_up(offset, max_align), size_of(Gpu_Frame_Global_Context))
}

@(test)
shadow_and_compaction_glsl_mirrors_match_host_layouts :: proc(t: ^testing.T) {
	mirror_check_host_struct(t, Gpu_Draw_Group, DRAW_COMPACTION_SHADER, "DrawGroup")
	mirror_check_host_struct(t, Gpu_Draw_Group, SHADOW_COMPACTION_SHADER, "ShadowDrawGroup")
	mirror_check_host_struct(t, Gpu_Instance_Meta, MODEL_GLSL, "GpuInstanceMeta")
	mirror_check_host_struct(t, Gpu_Shadow_Cascade_Data, SHADOW_CASCADE_GLSL, "ShadowCascadeData")
	pc_aliases := []Mirror_Alias{
		{"frame_global_context_addr", "frameContextAddr"},
		{"far_error", "farError"},
		{"dynamic_cull", "dynamicCull"},
	}
	mirror_check_host_struct(t, PC_Shadow_Compaction, SHADOW_COMPACTION_SHADER, "ShadowCompactionPC", pc_aliases)
}

@(private = "file")
mirror_parse_u32_after :: proc(src, marker: string) -> (value: int, ok: bool) {
	start := strings.index(src, marker)
	if start < 0 do return 0, false
	rest := src[start + len(marker):]
	digits := 0
	for digits < len(rest) && rest[digits] >= '0' && rest[digits] <= '9' do digits += 1
	if digits == 0 do return 0, false
	v := 0
	for i in 0 ..< digits do v = v * 10 + int(rest[i] - '0')
	return v, true
}

@(test)
light_cull_and_hiz_push_constants_match_host_layouts :: proc(t: ^testing.T) {
	light_aliases := []Mirror_Alias{
		{"tile_point_indices_addr", "tilePointIndices"},
		{"tile_spot_indices_addr", "tileSpotIndices"},
		{"tile_counts_addr", "tileCounts"},
		{"tile_depth_addr", "tileDepth"},
		{"cluster_queue_addr", "clusterQueue"},
		{"cluster_state_addr", "clusterState"},
		{"tile_light_cap", "tileLightCap"},
		{"depth_bounds", "depthBounds"},
	}
	mirror_check_host_struct(t, PC_Light_Culling, LIGHT_CULLING_PC_GLSL, "LightCullingPC", light_aliases)
	hiz_aliases := []Mirror_Alias{
		{"frame_global_context_buffer_addr", "frameGlobalContextBufferAddr"},
		{"out_image_size", "outImageSize"},
		{"tile_depth_addr", "tileDepthAddr"},
	}
	mirror_check_host_struct(t, PC_Hiz_Linearize_Depth, HIZ_LINEARIZE_PC_GLSL, "HizLinearizeDepthPC", hiz_aliases)
}

@(test)
geometry_culling_reset_row_stride_matches_draw_group :: proc(t: ^testing.T) {
	// GeometryCullingCommandReset.comp raw-indexes the draw-group table as u32
	// rows; the host struct can grow a field without the shader noticing.
	row_u32 := size_of(Gpu_Draw_Group) / size_of(u32)
	stride, stride_ok := mirror_parse_u32_after(GEOMETRY_RESET_SHADER, "uint base = id * ")
	testing.expect(t, stride_ok, "parsed reset shader row stride")
	testing.expectf(t, stride == row_u32, "reset row stride %d vs host rows of %d u32", stride, row_u32)

	pipe, pipe_ok := mirror_parse_u32_after(GEOMETRY_RESET_SHADER, "uint pipe = pc.activeCommandBufferAddr.data[base + ")
	testing.expect(t, pipe_ok, "parsed reset shader pipeline word")
	testing.expect_value(t, pipe, int(offset_of(Gpu_Draw_Group, pipeline) / size_of(u32)))

	cmd, cmd_ok := mirror_parse_u32_after(GEOMETRY_RESET_SHADER, "uint cmd  = pc.activeCommandBufferAddr.data[base + ")
	testing.expect(t, cmd_ok, "parsed reset shader command word")
	testing.expect_value(t, cmd, int(offset_of(Gpu_Draw_Group, command_index) / size_of(u32)))
}
