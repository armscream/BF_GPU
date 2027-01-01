// Pass descriptors and recording bodies. Builders declare a pass's frame
// position, queue, debug label / timer and resources; record bodies adapt Vk_*.
// Barrier ownership stays with the recorder at frame boundaries and the pass
// body inside it. Leading compute passes may run on the compute queue; the
// recorder falls back to graphics when no compute target exists.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:os"
import "core:strconv"
import "core:strings"

import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"


@(private)
render_record_upload :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.gpu == nil || rec.ctx == nil do return true
	// Upload copies use the recorder's queue; on compute, destination barriers
	// must not name graphics-only stages.
	cmd := frame_recorder_command_buffer(rec)
	vulkan_upload_scene(
		cmd,
		rec.ctx,
		rec.gpu,
		rec.recording_compute,
	)
	// Split-view frames patch the shared frame context buffer per pane. When
	// the last pane is closed the cached upload may skip the base copy, so push
	// the host base context explicitly on the transition.
	if view_panes_consume_base_restore() {
		entry := VULKAN_BUFFER_MAP[rec.ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].handle]
		if entry != nil && entry.buffer != {} {
			ctx := &rec.ctx.frame_ctx
			vk.CmdUpdateBuffer(
				cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
				rawptr(ctx),
			)
			frame_recorder_buffer_barrier(
				cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
				{.TRANSFER}, {.TRANSFER_WRITE},
				{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
				{.SHADER_READ, .INDIRECT_COMMAND_READ},
			)
		}
	}
	return true
}

@(private)
render_record_morton :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	if rec.gpu.cpu_visibility do return true // CPU bridge owns culling
	if !vulkan_culling_initialized() do return true
	if !vulkan_morton_active() do return true
	return vulkan_morton_build(frame_recorder_command_buffer(rec), rec.ctx)
}

@(private)
render_record_culling_prepass :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	if !vulkan_culling_initialized() do return true
	return vulkan_record_culling_passes(
		frame_recorder_command_buffer(rec),
		rec.ctx,
		rec.gpu,
		true,
	)
}

@(private)
render_record_culling_shade :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	if !vulkan_culling_initialized() do return true
	return vulkan_record_culling_passes(
		frame_recorder_command_buffer(rec),
		rec.ctx,
		rec.gpu,
		false,
	)
}

@(private)
render_record_depth_prepass :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil do return true
	return vulkan_traditional_record_hzb_prepass(frame_recorder_command_buffer(rec), rec.ctx)
}

@(private)
render_record_shadow :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil do return true
	// A missing light / pipeline skips the shadow map; never abort the frame.
	_ = vulkan_shadow_record(frame_recorder_command_buffer(rec), rec.ctx)
	return true
}

@(private)
render_record_light_culling :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_record_light_culling(frame_recorder_command_buffer(rec), rec.ctx, rec.gpu)
}

@(private)
render_record_compaction :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_record_compaction(
		frame_recorder_command_buffer(rec),
		rec.ctx,
		rec.gpu,
		rec.recording_compute,
	)
}

@(private)
render_record_skin :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_skin_record(frame_recorder_command_buffer(rec), rec.ctx, rec.gpu)
}

@(private)
render_record_foliage_wind :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_foliage_wind_record(frame_recorder_command_buffer(rec), rec.ctx, rec.gpu)
}

@(private)
render_record_particles :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil do return true
	return vulkan_particles_record_sim(frame_recorder_command_buffer(rec), rec.ctx)
}

@(private)
render_record_anim_blend :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_anim_record(frame_recorder_command_buffer(rec), rec.ctx, rec.gpu)
}

@(private)
render_record_anim_state :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_anim_sm_record(frame_recorder_command_buffer(rec), rec.ctx, rec.gpu)
}

@(private)
render_record_rig_pose :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil || rec.gpu == nil do return true
	return vulkan_rig_record(frame_recorder_command_buffer(rec), rec.ctx, rec.gpu)
}

@(private)
render_record_traditional :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.frame == nil do return false
	//* A hidden viewport needs no scene pass: clear the swapchain and let the
	//* retained UI overlay paint over it.
	if SCENE_HIDDEN {
		vulkan_record_clear_pass(rec.frame, rec.image_index)
		return true
	}
	if vulkan_traditional_initialized() {
		return vulkan_record_traditional_passes(
			frame_recorder_command_buffer(rec),
			rec.frame,
			rec.image_index,
			rec.ctx,
		)
	}
	vulkan_record_clear_pass(rec.frame, rec.image_index)
	return true
}

@(private)
render_record_hiz :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil do return true
	return vulkan_hiz_record(frame_recorder_command_buffer(rec), rec.ctx)
}

@(private)
render_record_meshlet :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.frame == nil || rec.ctx == nil do return true
	return vulkan_record_meshlet_passes(
		frame_recorder_command_buffer(rec),
		rec.frame,
		rec.image_index,
		rec.ctx,
	)
}

@(private)
render_record_capture :: proc(rec: ^Frame_Recorder) -> bool {
	return capture_record(frame_recorder_command_buffer(rec), rec.image_index)
}


@(private)
render_declare_buffer :: proc(
	pass: ^Frame_Pass_Desc,
	ctx: ^Frame_Context_State,
	kind: Gpu_Buffer_Kind,
	write: bool,
	stage: vk.PipelineStageFlags2,
	access: vk.AccessFlags2,
) {
	if ctx == nil do return
	buffer := vulkan_frame_buffer_vk(ctx, kind)
	if buffer == {} do return
	ref := frame_buffer_ref(buffer, stage, access)
	if write {
		frame_pass_write(pass, ref)
	} else {
		frame_pass_read(pass, ref)
	}
}

@(private)
render_declare_image :: proc(
	pass: ^Frame_Pass_Desc,
	image: vk.Image,
	aspect: vk.ImageAspectFlags,
	layout: vk.ImageLayout,
	stage: vk.PipelineStageFlags2,
	access: vk.AccessFlags2,
	write: bool,
) {
	if image == {} do return
	ref := frame_image_ref(image, aspect, layout, stage, access)
	if write {
		frame_pass_write(pass, ref)
	} else {
		frame_pass_read(pass, ref)
	}
}


// Per-frame Render_Scene -> GPU buffer upload; the first pass, so it may run on
// the compute queue with the culling chain.
render_pass_upload :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.Upload",
		phase       = .Frame,
		queue       = .Compute,
		record      = render_record_upload,
		timer       = .Upload_End,
		timer_valid = true,
	}

	write_stage: vk.PipelineStageFlags2 = {.COPY}
	write_access: vk.AccessFlags2 = {.TRANSFER_WRITE}
	kinds := []Gpu_Buffer_Kind {
		.Transform_Pool,
		.Transform_Sparse_Map,
		.Transform_Model_Link,
		.Model_Pool,
		.Model_Address,
		.Global_Mesh_Allocation,
		.Material_Pool,
		.Pipeline_Lookup,
		.Global_Draw_Group,
		.Frame_Global_Context,
		// Host-uploaded every frame; declared so DAG writer tracking stays in step
		// with the upload helper's self-barriers.
		.Direction_Light_Pool,
		.Point_Light_Pool,
		.Spot_Light_Pool,
		.Light_Sparse_Map,
		.Particle_Emitter_Pool,
		.Forward_Plus_Cluster_Range,
		.Forward_Plus_Cluster_Point_Indices,
		.Forward_Plus_Cluster_Spot_Indices,
		.Forward_Plus_Cluster_Total_Count,
		.Forward_Plus_Overflow_Count,
		// Rebuilt and uploaded per frame; read by the palette pass and vertex shader.
		.Skin_Clip,
		.Skin_Model,
		.Skin_Instance,
		.Skin_Instance_Sparse_Map,
		.Skin_Slot_List,
		.Anim_Params,
		.Anim_Graph,
		.Anim_State_Input,
	}
	for kind in kinds {
		render_declare_buffer(&pass, ctx, kind, true, write_stage, write_access)
	}
	return pass
}

render_pass_morton :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name  = "BF_GPU.Morton",
		phase = .Frame,
		queue = .Compute,
		record = render_record_morton,
	}

	read_stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	reads := []Gpu_Buffer_Kind {
		.Transform_Pool,
		.Transform_Model_Link,
		.Model_Pool,
		.Model_Address,
	}
	for kind in reads {
		render_declare_buffer(&pass, ctx, kind, false, read_stage, {.SHADER_READ})
	}
	writes := []Gpu_Buffer_Kind {
		.Morton_Keys,
		.Morton_Values,
		.Morton_Chunk_Data,
		.Morton_Chunk_Indirect_Dispatch,
		.Morton_Chunk_Indirect_Draw,
		.Morton_Chunk_Transforms_Index,
	}
	for kind in writes {
		render_declare_buffer(&pass, ctx, kind, true, read_stage, {.SHADER_WRITE})
	}
	return pass
}

// Runs the reset + chunk / model / mesh culling chain; the recorder owns the
// compute -> indirect-draw edge that follows it.
render_pass_culling :: proc(ctx: ^Frame_Context_State, disable_occlusion: bool = false) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.Culling",
		phase       = .Frame,
		queue       = .Compute,
		sync_after  = .Compute_To_Graphics,
		record      = render_record_culling_shade,
		timer       = .Culling_End,
		timer_valid = true,
	}
	if disable_occlusion {
		pass.name   = "BF_GPU.Culling.Prepass"
		pass.record = render_record_culling_prepass
		// The prepass cull feeds the graphics depth prepass; with async compute the
		// cross-queue semaphore carries the edge instead.
		pass.timer_valid = false
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	reads := []Gpu_Buffer_Kind {
		.Transform_Pool,
		.Transform_Model_Link,
		.Model_Pool,
		.Model_Address,
		.Static_Chunk_Data,
		.Static_Chunk_Candidate_Index,
	}
	for kind in reads {
		render_declare_buffer(&pass, ctx, kind, false, stage, {.SHADER_READ})
	}
	writes := []Gpu_Buffer_Kind {
		.Global_Instance_Index,
		.Global_Indirect_Command,
		.Global_Draw_Count,
		.Camera_Visible_Index,
		.Model_Visible_Index,
		.Static_Chunk_Visible_Index,
		.Static_Chunk_Count,
		.Static_Chunk_Claim,
		.Model_Count,
		.Morton_Chunk_Visible_Indirect_Dispatch,
		.Morton_Chunk_Visible_Index,
	}
	for kind in writes {
		render_declare_buffer(&pass, ctx, kind, true, stage, {.SHADER_WRITE})
	}
	return pass
}

// Renders the opaque bucket into depth before Hi-Z is rebuilt, so culling can
// run against current-frame depth. Consumes the prepass cull's compact list;
// the traditional pass re-clears and re-renders depth.
render_pass_depth_prepass :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name       = "BF_GPU.DepthPrepass.HZB",
		phase      = .Frame,
		// Depth writes must be visible to the Hi-Z compute linearize pass.
		sync_after = .Graphics_To_Compute,
		record     = render_record_depth_prepass,
		timer      = .Prepass_End,
		timer_valid = true,
	}

	stage: vk.PipelineStageFlags2 = {.DRAW_INDIRECT, .VERTEX_SHADER}
	reads := []Gpu_Buffer_Kind {
		.Global_Compact_Indirect_Command,
		.Global_Compact_Indirect_Command_Descriptor,
		.Global_Compact_Draw_Count,
		.Global_Instance_Index,
		.Skin_Model,
		.Skin_Instance,
		.Skin_Instance_Sparse_Map,
		.Skin_Palette,
	}
	for kind in reads {
		render_declare_buffer(
			&pass,
			ctx,
			kind,
			false,
			stage,
			{.INDIRECT_COMMAND_READ, .SHADER_READ},
		)
	}
	render_declare_image(
		&pass,
		VULKAN_TRADITIONAL_STATE.depth_image,
		{.DEPTH, .STENCIL},
		.DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
		{.DEPTH_STENCIL_ATTACHMENT_WRITE},
		true,
	)
	return pass
}

// Builds the dense draw list from the non-empty candidate commands. Runs after
// culling, before shadow / traditional.
render_pass_compaction :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.Compaction",
		phase       = .Frame,
		queue       = .Compute,
		sync_after  = .Compute_To_Graphics,
		record      = render_record_compaction,
		timer_valid = false,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	reads := []Gpu_Buffer_Kind {
		.Global_Indirect_Command,
		.Global_Indirect_Command_Descriptor,
		.Global_Draw_Group,
		.Frame_Global_Context,
		.Global_Model_Allocation,
		.Global_Mesh_Allocation,
		.Model_Address,
		.Transform_Pool,
		.Global_Instance_Meta,
	}
	for kind in reads {
		render_declare_buffer(&pass, ctx, kind, false, stage, {.SHADER_READ})
	}
	writes := []Gpu_Buffer_Kind {
		.Global_Compact_Indirect_Command,
		.Global_Compact_Indirect_Command_Descriptor,
		.Global_Compact_Draw_Count,
		.Global_Shadow_Compact_Indirect_Command,
		.Global_Shadow_Compact_Draw_Count,
	}
	for kind in writes {
		render_declare_buffer(&pass, ctx, kind, true, stage, {.SHADER_WRITE})
	}
	return pass
}

// Resolves each slot's authored blend program into packed clip slots.
render_pass_anim_blend :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.AnimBlend",
		phase  = .Frame,
		queue  = .Compute,
		record = render_record_anim_blend,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	render_declare_buffer(&pass, ctx, .Anim_Params, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Instance, true, stage, {.SHADER_WRITE})
	return pass
}

// Advances the persisted state machine and resolves crossfaded clip slots;
// runs after the blend pass so a direct fallback is overwritten.
render_pass_anim_state :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.AnimState",
		phase  = .Frame,
		queue  = .Compute,
		record = render_record_anim_state,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	render_declare_buffer(&pass, ctx, .Anim_Graph, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Anim_State_Input, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Anim_Runtime_State, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Anim_Runtime_State, true, stage, {.SHADER_WRITE})
	render_declare_buffer(&pass, ctx, .Skin_Instance, true, stage, {.SHADER_WRITE})
	return pass
}

// Evaluates Rig graphs over the animated pose and physics body TRS; runs after
// the animation passes and before the skin palette pass.
render_pass_rig_pose :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.RigPose",
		phase  = .Frame,
		queue  = .Compute,
		record = render_record_rig_pose,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	render_declare_buffer(&pass, ctx, .Rig_Graph, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Rig_Chain_Bones, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Rig_Instance, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Rig_Bone_Pose, true, stage, {.SHADER_WRITE})
	render_declare_buffer(&pass, ctx, .Rig_Physics_Body, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Rig_Query_Result, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Model, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Clip, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Instance, false, stage, {.SHADER_READ})
	return pass
}

// Builds the skinning palettes in the leading compute segment.
render_pass_skin :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name       = "BF_GPU.SkinPalette",
		phase      = .Frame,
		queue      = .Compute,
		sync_after = .Compute_To_Graphics,
		record     = render_record_skin,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	render_declare_buffer(&pass, ctx, .Skin_Model, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Clip, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Instance, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Slot_List, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Skin_Palette, true, stage, {.SHADER_WRITE})
	render_declare_buffer(&pass, ctx, .Rig_Instance, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Rig_Bone_Pose, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Rig_CPU_Pose, false, stage, {.SHADER_READ})
	return pass
}

// Per-plant foliage wind inputs, computed once per frame before any pass that
// runs the foliage vertex wind (prepass, shadow and main geometry).
render_pass_foliage_wind :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name       = "BF_GPU.FoliageWind",
		phase      = .Frame,
		queue      = .Compute,
		sync_after = .Compute_To_Graphics,
		record     = render_record_foliage_wind,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	render_declare_buffer(&pass, ctx, .Frame_Global_Context, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Transform_Pool, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Model_Pool, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Model_Address, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Foliage_Wind_Plant, true, stage, {.SHADER_WRITE})
	return pass
}

// Resets the two buckets and runs the emitter simulation.
render_pass_particles :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name       = "BF_GPU.Particles",
		phase      = .Frame,
		queue      = .Compute,
		sync_after = .Compute_To_Graphics,
		record     = render_record_particles,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	render_declare_buffer(&pass, ctx, .Frame_Global_Context, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Particle_Emitter_Pool, false, stage, {.SHADER_READ})
	render_declare_buffer(&pass, ctx, .Particle_Instance, true, stage, {.SHADER_WRITE})
	render_declare_buffer(&pass, ctx, .Particle_Indirect, true, stage, {.SHADER_WRITE})
	return pass
}

render_pass_shadow :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.Shadow",
		phase       = .Frame,
		record      = render_record_shadow,
		timer       = .Shadow_End,
		timer_valid = true,
	}

	stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	render_declare_image(
		&pass,
		VULKAN_SHADOW_STATE.image,
		{.DEPTH},
		.DEPTH_ATTACHMENT_OPTIMAL,
		stage,
		{.DEPTH_STENCIL_ATTACHMENT_WRITE},
		true,
	)
	render_declare_image(
		&pass,
		VULKAN_SHADOW_STATE.dynamic_image,
		{.DEPTH},
		.DEPTH_ATTACHMENT_OPTIMAL,
		stage,
		{.DEPTH_STENCIL_ATTACHMENT_WRITE},
		true,
	)
	reads := []Gpu_Buffer_Kind {
		// Shadow reuses Traditional.vert, which resolves the draw descriptor then the
		// per-instance entity id; declaring both orders culling before shadow.
		.Global_Instance_Index,
		.Global_Instance_Meta,
		.Global_Indirect_Command,
		.Global_Indirect_Command_Descriptor,
		.Global_Compact_Indirect_Command,
		.Global_Compact_Indirect_Command_Descriptor,
		.Global_Compact_Draw_Count,
		.Global_Shadow_Compact_Indirect_Command,
		.Global_Shadow_Compact_Draw_Count,
		// Traditional.vert samples the skin tables, so they must be visible first.
		.Skin_Model,
		.Skin_Instance,
		.Skin_Instance_Sparse_Map,
		.Skin_Palette,
	}
	for kind in reads {
		render_declare_buffer(
			&pass,
			ctx,
			kind,
			false,
			{.DRAW_INDIRECT, .VERTEX_SHADER},
			{.INDIRECT_COMMAND_READ, .SHADER_READ},
		)
	}
	return pass
}

// Runs the Forward+ tile culling compute pass after the shadow map and before
// traditional shading.
render_pass_light_culling :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name       = "BF_GPU.LightCulling",
		phase      = .Frame,
		sync_after = .Compute_To_Graphics,
		record     = render_record_light_culling,
	}

	stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER}
	reads := []Gpu_Buffer_Kind {
		.Frame_Global_Context,
		.Camera_Pool,
		.Camera_Sparse_Map,
		.Point_Light_Pool,
		.Spot_Light_Pool,
	}
	for kind in reads {
		render_declare_buffer(&pass, ctx, kind, false, stage, {.SHADER_READ})
	}
	writes := []Gpu_Buffer_Kind {
		.Forward_Plus_Cluster_Range,
		.Forward_Plus_Cluster_Point_Indices,
		.Forward_Plus_Cluster_Spot_Indices,
		.Forward_Plus_Overflow_Count,
		.Forward_Plus_Cluster_Total_Count,
	}
	for kind in writes {
		render_declare_buffer(&pass, ctx, kind, true, stage, {.SHADER_WRITE})
	}
	return pass
}

// Opaque + transparent geometry pass. The post chain records in the next pass.
render_pass_traditional :: proc(ctx: ^Frame_Context_State, image_index: u32) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.Traditional",
		phase       = .Frame,
		record      = render_record_traditional,
		timer       = .Traditional_End,
		timer_valid = true,
	}

	reads := []Gpu_Buffer_Kind {
		.Global_Instance_Index,
		.Global_Indirect_Command,
		.Global_Indirect_Command_Descriptor,
		.Global_Compact_Indirect_Command,
		.Global_Compact_Indirect_Command_Descriptor,
		.Global_Compact_Draw_Count,
		.Global_Draw_Count,
		.Forward_Plus_Cluster_Range,
		.Forward_Plus_Cluster_Point_Indices,
		.Forward_Plus_Cluster_Spot_Indices,
		// Particle output: instance buffer via the frame context, indirect commands
		// via CmdDrawIndirect.
		.Particle_Instance,
		.Particle_Indirect,
		// Traditional.vert resolves per-entity skin instance, model and palette.
		.Skin_Model,
		.Skin_Instance,
		.Skin_Instance_Sparse_Map,
		.Skin_Palette,
	}
	for kind in reads {
		render_declare_buffer(
			&pass,
			ctx,
			kind,
			false,
			{.DRAW_INDIRECT, .VERTEX_SHADER, .FRAGMENT_SHADER},
			{.INDIRECT_COMMAND_READ, .SHADER_READ},
		)
	}
	render_declare_image(
		&pass,
		VULKAN_SHADOW_STATE.image,
		{.DEPTH},
		.SHADER_READ_ONLY_OPTIMAL,
		{.FRAGMENT_SHADER, .COMPUTE_SHADER},
		{.SHADER_READ},
		false,
	)
	render_declare_image(
		&pass,
		VULKAN_SHADOW_STATE.dynamic_image,
		{.DEPTH},
		.SHADER_READ_ONLY_OPTIMAL,
		{.FRAGMENT_SHADER, .COMPUTE_SHADER},
		{.SHADER_READ},
		false,
	)
	render_declare_image(
		&pass,
		VULKAN_TRADITIONAL_STATE.depth_image,
		{.DEPTH, .STENCIL},
		.DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
		{.DEPTH_STENCIL_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_READ},
		true,
	)
	render_declare_image(
		&pass,
		BF_GPU_STATE.vulkan.post_chain.hdr.image,
		{.COLOR},
		.COLOR_ATTACHMENT_OPTIMAL,
		{.COLOR_ATTACHMENT_OUTPUT},
		{.COLOR_ATTACHMENT_WRITE},
		true,
	)
	_ = image_index
	return pass
}

render_pass_hiz :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.HiZ",
		phase       = .Frame,
		record      = render_record_hiz,
		timer       = .HiZ_End,
		timer_valid = true,
	}

	render_declare_image(
		&pass,
		VULKAN_TRADITIONAL_STATE.depth_image,
		{.DEPTH, .STENCIL},
		.DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		{.COMPUTE_SHADER},
		{.SHADER_READ},
		false,
	)
	if vulkan_hiz_frozen_build_pending() {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			if slot := vulkan_hiz_slot_at(i); slot != nil {
				render_declare_image(
					&pass,
					slot.image,
					{.COLOR},
					.GENERAL,
					{.COMPUTE_SHADER},
					{.SHADER_WRITE},
					true,
				)
			}
		}
	} else {
		render_declare_image(
			&pass,
			vulkan_hiz_active_image(),
			{.COLOR},
			.GENERAL,
			{.COMPUTE_SHADER},
			{.SHADER_WRITE},
			true,
		)
	}
	return pass
}

render_pass_meshlet :: proc(ctx: ^Frame_Context_State, image_index: u32) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name        = "BF_GPU.Meshlet",
		phase       = .Frame,
		record      = render_record_meshlet,
		timer       = .Meshlet_End,
		timer_valid = true,
	}

	reads := []Gpu_Buffer_Kind {.Global_Indirect_Command, .Global_Draw_Count}
	for kind in reads {
		render_declare_buffer(&pass, ctx, kind, false, {.DRAW_INDIRECT}, {.INDIRECT_COMMAND_READ})
	}
	if int(image_index) < len(BF_GPU_STATE.vulkan.swapchain.images) {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.swapchain.images[image_index],
			{.COLOR},
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT},
			{.COLOR_ATTACHMENT_WRITE},
			true,
		)
	}
	return pass
}

// Draws the retained CalcUI frame over the composited swapchain image; the UI
// loads existing pixels and blends its own quads on top.
render_pass_ui :: proc(ctx: ^Frame_Context_State, image_index: u32) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.UI",
		phase  = .Frame,
		record = render_record_ui,
	}
	_ = ctx
	if int(image_index) < len(BF_GPU_STATE.vulkan.swapchain.images) {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.swapchain.images[image_index],
			{.COLOR},
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT},
			{.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
			true,
		)
	}
	return pass
}

@(private)
render_record_ui :: proc(rec: ^Frame_Recorder) -> bool {
	if rec == nil || rec.frame == nil do return true
	return vulkan_ui_record(frame_recorder_command_buffer(rec), rec.image_index)
}

@(private)
render_record_readback :: proc(rec: ^Frame_Recorder) -> bool {
	return readback_record(frame_recorder_command_buffer(rec))
}

@(private)
render_record_preview :: proc(rec: ^Frame_Recorder) -> bool {
	return preview_render_record(frame_recorder_command_buffer(rec))
}

// Preview viewports render into their own offscreen targets, independent of
// the scene targets and swapchain. The pass runs before the UI overlay so the
// overlay can sample the freshly rendered target in the same frame.
render_pass_preview :: proc() -> Frame_Pass_Desc {
	return Frame_Pass_Desc {
		name   = "BF_GPU.Preview",
		phase  = .Frame,
		record = render_record_preview,
	}
}

// Copies the parity-investigation resources into host memory. Runs after
// Submit_End so frame timing is unaffected.
render_pass_readback :: proc() -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.Readback",
		phase  = .Post,
		record = render_record_readback,
	}

	if VULKAN_SHADOW_STATE.image != {} {
		render_declare_image(
			&pass,
			VULKAN_SHADOW_STATE.image,
			{.DEPTH},
			.SHADER_READ_ONLY_OPTIMAL,
			{.COPY},
			{.TRANSFER_READ},
			false,
		)
	}
	if READBACK_STATE.slot.buffer != {} {
		frame_pass_write(&pass, frame_buffer_ref(READBACK_STATE.slot.buffer, {.COPY}, {.TRANSFER_WRITE}))
	}
	return pass
}

// One-shot diagnostic readback (after Submit_End).
render_pass_capture :: proc(image_index: u32) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.Capture",
		phase  = .Post,
		record = render_record_capture,
	}

	if int(image_index) < len(BF_GPU_STATE.vulkan.swapchain.images) {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.swapchain.images[image_index],
			{.COLOR},
			.TRANSFER_SRC_OPTIMAL,
			{.COPY},
			{.TRANSFER_READ},
			false,
		)
	}
	if CAPTURE_BUFFER != {} {
		frame_pass_write(&pass, frame_buffer_ref(CAPTURE_BUFFER, {.COPY}, {.TRANSFER_WRITE}))
	}
	return pass
}


READBACK_ENV       :: "BF_GPU_READBACK"
READBACK_FRAME_ENV :: "BF_GPU_READBACK_FRAME"
READBACK_DEFAULT_FRAME :: u64(120)

Readback_Category :: enum u8 {
	Shadow,
	Instances,
	Commands,
}

Readback_Copy :: struct {
	category:      Readback_Category,
	name:          string,
	// Shadow copies read an image; every other category reads a buffer.
	image:         vk.Image,
	// Array layer a shadow copy reads (one per cascade).
	layer:         u32,
	buffer:        vk.Buffer,
	source_offset: vk.DeviceSize,
	offset:        vk.DeviceSize,
	size:          vk.DeviceSize,
}

Readback_State :: struct {
	parsed:     bool,
	enabled:    bool,
	armed:      bool,
	done:       bool,
	frame:      u64,
	categories: bit_set[Readback_Category],
	slot:       Vulkan_Buffer,
	mapped:     rawptr,
	size:       vk.DeviceSize,
	copies:     [8]Readback_Copy,
	copy_count: int,
	backend:    string,
}

@(private)
READBACK_STATE: Readback_State

@(private)
readback_parse :: proc() {
	st := &READBACK_STATE
	if st.parsed do return
	st.parsed = true

	value := os.get_env_alloc(READBACK_ENV, context.temp_allocator)
	if len(value) == 0 do return

	st.enabled = true
	st.frame = READBACK_DEFAULT_FRAME
	if frame_value, ok := os.lookup_env_alloc(READBACK_FRAME_ENV, context.temp_allocator); ok {
		if n, parsed := strconv.parse_int(frame_value); parsed && n > 0 do st.frame = u64(n)
	}

	normalized := strings.to_lower(strings.trim_space(value), context.temp_allocator)
	matched := false
	for token in strings.split(normalized, ",", context.temp_allocator) {
		switch strings.trim_space(token) {
		case "", "0", "off", "false":
		case "all", "1", "on", "true", "yes":
			st.categories = {.Shadow, .Instances, .Commands}
			matched = true
		case "shadow":
			st.categories += {.Shadow}
			matched = true
		case "instances", "instance":
			st.categories += {.Instances}
			matched = true
		case "commands", "command", "indirect":
			st.categories += {.Commands}
			matched = true
		case:
			log.warnf("[BF_GPU] readback: unknown category %q", token)
		}
	}
	if !matched {
		st.categories = {.Shadow, .Instances, .Commands}
	}
	if st.categories == {} do st.enabled = false
}

// Resolves the Vulkan buffer and byte region a frame-context entry occupies.
// Arena-backed entries carry an offset; dedicated entries start at zero.
@(private)
readback_region :: proc(entry: Gpu_Buffer_Entry) -> (buffer: vk.Buffer, offset, size: vk.DeviceSize, ok: bool) {
	if entry.handle == 0 || entry.size == 0 do return {}, 0, 0, false
	item, found := VULKAN_BUFFER_MAP[entry.handle]
	if !found || item == nil || item.buffer == {} do return {}, 0, 0, false

	size = vk.DeviceSize(entry.size)
	if item.arena_size > 0 {
		offset = item.arena_offset
		if size > item.arena_size do size = item.arena_size
	}
	if item.size > 0 && size > item.size do size = item.size
	return item.buffer, offset, size, size > 0
}

readback_enabled :: proc() -> bool {
	readback_parse()
	return READBACK_STATE.enabled
}

readback_armed :: proc() -> bool {
	return READBACK_STATE.armed
}

// Allocates the staging buffer and lays out the copies before recording, so
// sizes match what the upload pass settled.
readback_prepare :: proc(gpu: ^GPU_Scene, ctx: ^Frame_Context_State) {
	st := &READBACK_STATE
	readback_parse()
	if !st.enabled || st.armed || st.done do return
	if gpu == nil || ctx == nil do return
	if BF_GPU_STATE.module.frame_ctx.frame_idx < st.frame do return

	st.copy_count = 0
	st.backend = gpu.cpu_visibility ? "cpu" : "gpu"
	offset: vk.DeviceSize = 0

	if .Shadow in st.categories && VULKAN_SHADOW_STATE.image != {} {
		map_size := VULKAN_SHADOW_STATE.map_size
		size := vk.DeviceSize(map_size) * vk.DeviceSize(map_size) * 4
		for layer in 0 ..< SHADOW_CASCADE_MAX {
			st.copies[st.copy_count] = Readback_Copy {
				category = .Shadow,
				name     = fmt.tprintf("shadow_cascade_%d", layer),
				layer    = u32(layer),
				image    = VULKAN_SHADOW_STATE.image,
				offset   = offset,
				size     = size,
			}
			st.copy_count += 1
			offset += size
		}
	}

	if .Instances in st.categories {
		if buffer, source_offset, size, ok := readback_region(ctx.buffers[Gpu_Buffer_Kind.Global_Instance_Index]); ok {
			st.copies[st.copy_count] = Readback_Copy {
				category      = .Instances,
				name          = "instances",
				buffer        = buffer,
				source_offset = source_offset,
				offset        = offset,
				size          = size,
			}
			st.copy_count += 1
			offset += size
		}
	}

	if .Commands in st.categories {
		kinds := []struct {
			kind: Gpu_Buffer_Kind,
			name: string,
		} {
			{.Global_Indirect_Command, "indirect_command"},
			{.Global_Compact_Indirect_Command, "compact_indirect_command"},
			{.Global_Compact_Draw_Count, "compact_draw_count"},
		}
		for item in kinds {
			if buffer, source_offset, size, ok := readback_region(ctx.buffers[item.kind]); ok {
				st.copies[st.copy_count] = Readback_Copy {
					category      = .Commands,
					name          = item.name,
					buffer        = buffer,
					source_offset = source_offset,
					offset        = offset,
					size          = size,
				}
				st.copy_count += 1
				offset += size
			}
		}
	}

	if offset == 0 {
		log.warn("[BF_GPU] readback: nothing to copy for the requested categories")
		st.enabled = false
		st.done = true
		return
	}

	buffer, ok := vulkan_create_buffer(offset, {.TRANSFER_DST}, .CPU_ONLY)
	if !ok {
		log.errorf("[BF_GPU] readback: staging buffer creation failed (%d bytes)", offset)
		st.enabled = false
		st.done = true
		return
	}

	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buffer.allocation, &mapped) != .SUCCESS || mapped == nil {
		log.error("[BF_GPU] readback: staging buffer map failed")
		vulkan_destroy_buffer_now(&buffer)
		st.enabled = false
		st.done = true
		return
	}
	// A skipped shadow copy must be deterministic rather than uninitialised memory.
	bytes := cast([^]u8)mapped
	for i in 0 ..< int(offset) do bytes[i] = 0

	st.slot = buffer
	st.mapped = mapped
	st.size = offset
	st.armed = true
	fmt.printfln(
		"[BF_GPU] readback armed: frame=%d backend=%s bytes=%d copies=%d",
		BF_GPU_STATE.module.frame_ctx.frame_idx,
		st.backend,
		offset,
		st.copy_count,
	)
}

@(private)
readback_release :: proc() {
	st := &READBACK_STATE
	if st.mapped != nil && st.slot.allocation != nil && BF_GPU_STATE.vulkan.allocator != nil {
		vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.slot.allocation)
	}
	st.mapped = nil
	if st.slot.buffer != {} do vulkan_destroy_buffer_now(&st.slot)
	st.slot = {}
	st.size = 0
	st.copy_count = 0
	st.armed = false
	st.done = true
}

// Copies the selected resources into the staging buffer as a POST pass.
readback_record :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &READBACK_STATE
	if !st.armed || cmd == {} || st.mapped == nil do return true

	// One broad barrier makes culling/compaction writes visible to the copy.
	mem := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER, .COPY},
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstStageMask  = {.COPY},
		dstAccessMask = {.TRANSFER_READ},
	}
	mem_dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &mem,
	}
	vk.CmdPipelineBarrier2(cmd, &mem_dep)

	shadow_valid := VULKAN_SHADOW_STATE.valid_this_frame
	for copy in st.copies[:st.copy_count] {
		if copy.category == .Shadow {
			if !shadow_valid do continue

			vulkan_image_barrier(
				cmd,
				copy.image,
				{.FRAGMENT_SHADER},
				{.SHADER_READ},
				{.COPY},
				{.TRANSFER_READ},
				.SHADER_READ_ONLY_OPTIMAL,
				.TRANSFER_SRC_OPTIMAL,
				{.DEPTH},
			)

			region := vk.BufferImageCopy {
				imageSubresource = {
					aspectMask     = {.DEPTH},
					mipLevel       = 0,
					baseArrayLayer = copy.layer,
					layerCount     = 1,
				},
				bufferOffset = copy.offset,
				imageExtent  = {VULKAN_SHADOW_STATE.map_size, VULKAN_SHADOW_STATE.map_size, 1},
			}
			vk.CmdCopyImageToBuffer(cmd, copy.image, .TRANSFER_SRC_OPTIMAL, st.slot.buffer, 1, &region)

			// Leave the map in the state the next frame's shading pass expects.
			vulkan_image_barrier(
				cmd,
				copy.image,
				{.COPY},
				{.TRANSFER_READ},
				{.FRAGMENT_SHADER},
				{.SHADER_READ},
				.TRANSFER_SRC_OPTIMAL,
				.SHADER_READ_ONLY_OPTIMAL,
				{.DEPTH},
			)
			continue
		}

		if copy.buffer == {} do continue
		region := vk.BufferCopy {
			srcOffset = copy.source_offset,
			dstOffset = copy.offset,
			size      = copy.size,
		}
		vk.CmdCopyBuffer(cmd, copy.buffer, st.slot.buffer, 1, &region)
	}
	return true
}

@(private)
readback_hash :: proc(data: []u8) -> u64 {
	hash: u64 = 14695981039346656037
	for b in data {
		hash ~= u64(b)
		hash *= 1099511628211
	}
	return hash
}

// Waits for the submission, writes one binary file per copy plus metadata, then
// releases the staging buffer. One-shot debug path.
readback_finish :: proc(completion_value: u64) {
	st := &READBACK_STATE
	if !st.armed do return
	st.armed = false

	if completion_value > 0 && !vulkan_wait_graphics_timeline(completion_value) {
		log.error("[BF_GPU] readback: GPU wait failed; no files written")
		readback_release()
		return
	}
	if st.mapped == nil {
		readback_release()
		return
	}

	base := cast([^]u8)st.mapped
	sb := strings.builder_make(context.temp_allocator)
	scene := &BF_GPU_STATE.module.scene
	fmt.sbprintf(
		&sb,
		"frame=%d\nbackend=%s\ncpu_visibility=%d\nscene_instances=%d\nscene_chunks=%d\n",
		BF_GPU_STATE.module.frame_ctx.frame_idx,
		st.backend,
		int(BF_GPU_STATE.module.gpu.cpu_visibility),
		len(scene.instances),
		len(scene.chunks),
	)

	stats := BF_GPU_STATE.module.gpu.frame_culling
	fmt.sbprintf(
		&sb,
		"culling.chunk=%d/%d\nculling.model=%d/%d\nculling.mesh=%d/%d\nculling.meshlet=%d/%d\n",
		stats.chunk_visible, stats.chunk_candidates,
		stats.model_visible, stats.model_candidates,
		stats.mesh_visible, stats.mesh_candidates,
		stats.meshlet_visible, stats.meshlet_candidates,
	)
	if draws, ok := vulkan_compact_count_latest(); ok {
		fmt.sbprintf(&sb, "compact_draws=%d\n", draws)
	}
	fmt.sbprintf(
		&sb,
		"shadow.valid=%d\nshadow.cascades=%d\nshadow.light_view_proj=%v\n",
		int(VULKAN_SHADOW_STATE.valid_this_frame),
		VULKAN_SHADOW_STATE.cascade_count,
		VULKAN_SHADOW_STATE.light_view_projs[0],
	)

	for copy in st.copies[:st.copy_count] {
		data := ([^]u8)(st.mapped)[int(copy.offset):int(copy.offset + copy.size)]
		name := fmt.tprintf("bf_gpu_readback_%s_%s.bin", st.backend, copy.name)
		if err := os.write_entire_file(name, data); err != nil {
			log.errorf("[BF_GPU] readback: %s write failed: %v", name, err)
			continue
		}
		fmt.sbprintf(&sb, "file=%s\nsize=%d\nhash=%016x\n", name, copy.size, readback_hash(data))
		fmt.printfln("[BF_GPU] readback: wrote %s (%d bytes, %016x)", name, copy.size, readback_hash(data))
	}

	meta_name := fmt.tprintf("bf_gpu_readback_%s_meta.txt", st.backend)
	if err := os.write_entire_file(meta_name, strings.to_string(sb)); err != nil {
		log.errorf("[BF_GPU] readback: %s write failed: %v", meta_name, err)
	} else {
		fmt.printfln("[BF_GPU] readback: wrote %s", meta_name)
	}

	readback_release()
}

// Releases a buffer armed but never finished (frame failure / shutdown).
readback_shutdown :: proc() {
	if READBACK_STATE.armed || READBACK_STATE.mapped != nil do readback_release()
}
