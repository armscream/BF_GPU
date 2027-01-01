<p align="center">
  <img src="../../assets/Bifrost_Engine_Emblem.png" alt="Bifrost Engine emblem" width="180">
</p>

# BF_GPU

[![CI](https://github.com/armscream/Ymir-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/armscream/Ymir-Engine/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/BF__GPU-v0.0.1-informational)](BF_GPU.toml)
[![Language](https://img.shields.io/badge/language-Odin-blue)](https://odin-lang.org/)
[![Graphics](https://img.shields.io/badge/graphics-Vulkan%201.3%20%2B%20MoltenVK-red)](https://www.vulkan.org/)
[![License](https://img.shields.io/badge/license-CEL%20%7C%20OCGL-orange)](../../../../LICENSE)
[![Status](https://img.shields.io/badge/status-work%20in%20progress-yellow)](../../../../README.md)

`BF_GPU` is Bifrost Engine’s GPU-driven clustered Forward+ renderer module.

It derives a renderer-facing scene from `BF_ECS`, uploads it into persistent GPU scene domains, performs GPU visibility/LOD/command generation, records a synchronized frame of passes, and renders through Vulkan 1.3 (with MoltenVK as the macOS path). Traditional indexed rendering is the default; optional geometry/extensions activate only when their payloads and device features are available.

> `BF_GPU` is under active development. Renderer internals, feature gates, and ABI details may change between releases.

## Design principles

- **BF_ECS owns the world.** `BF_GPU` derives compact `Render_Scene` data and a persistent `GPU_Scene`; it does not own a second ECS or authoritative chunk system.
- **The GPU decides visibility.** CPU work is residency, extraction, and changed data; chunk/model/mesh culling, Hi-Z, LOD, clustering, compaction, and indirect command generation run on the GPU.
- **Stable spatial rendering by default.** No TAA/TSR, temporal upscaling, pixel-history accumulation, ghosting, or frame-varying noise in the default image. Temporal methods are gated experiments only.
- **One renderer, capability-tiered.** Vulkan 1.3 plus MoltenVK. Hardware ray tracing is an optional tier with complete raster fallbacks; RTAO is the shipped first RT consumer and no software BVH is built now.
- **No mandatory mesh shaders.** The traditional path must render correctly without `BF_GPU_Mesh` or meshlet payloads.
- **Timeline-only GPU synchronization.** Synchronization2, timeline semaphores, slot reuse via timeline waits, and deferred destruction; no fences or binary semaphores outside WSI and no steady-state `vkDeviceWaitIdle`.
- **Bindless resources are the baseline.** Stable texture/sampler/material indices; descriptor buffer is an opt-in backend rather than a separate resource model.
- **Materials never create pipelines.** Pipeline identity is `(domain, pipeline, material_class, cull_mode)`.
- **One source of truth for GPU layouts is the direction.** GLSL is the current shader language; Slang or schema codegen is accepted for shared structs, push constants, and reflection-driven layouts, verified by layout tests.

## Architecture

### Frame data flow

```text
BF_MapDB.StreamChunks            chunk residency -> BF_ECS
BF_ECS animation update           deterministic pose staging
BF_GPU.SceneExtract               BF_ECS -> Render_Scene
BF_GPU.Render_Upload              Render_Scene -> GPU_Scene domains
BF_GPU.Render_Submit              Frame_Recorder -> Vulkan GPU work
GPU completion poll -> BF_DAG external node
BF_GPU.FramePresent               present swapchain
```

`BF_DAG` schedules CPU systems independently and treats GPU completion as an external node. `BF_GPU` owns GPU synchronization; `BF_DAG` never contains Vulkan-specific logic.

### GPU scene domains

| Domain | Contents | Upload policy |
| --- | --- | --- |
| `Static_Scene` | Model addresses/allocations, draw descriptors, materials, pipeline lookups | Static-once or asset revision |
| `Streaming_Scene` | Geometry payloads, textures, material containers, skeleton/clip data, residency | Residency change |
| `Dynamic_Scene` | Transforms, culling bounds, links, group mapping, emitters | Per-frame dirty ranges where implemented |
| `Animation` | Palettes, node transforms, clip state, crossfade weights | Per-frame staged ranges |
| `Visibility` | Chunk/model/mesh lists and counters | GPU-written / per-frame reset |
| `Commands` | Candidate/compact indirect commands and cascade lists | GPU-written / per-frame reset |
| `Particles` | Pools, alive counts, indirect draws | GPU-simulated / per-frame |
| `Frame_State` | Cameras, scene AABB, frame context, lights, fog, shadow parameters | Per-frame |

`vulkan_upload_scene` loops domains; each `Gpu_Buffer_Kind` declares an upload policy and diagnostics report bytes per domain. Whole-pool mirrors still exist for several domains; precise dirty ranges are an active improvement area.

### Current pass order

Conditional passes are elided when their counts are zero:

1. Upload scene domains, frame context, animation/particle state.
2. Morton build for dynamic instances, if active.
3. Culling reset → chunk/model/mesh culling using previous-frame Hi-Z; optional current-frame HZB prepass → Hi-Z re-cull.
4. Draw compaction.
5. Animation blend/state and skin palette, if skinned entities exist.
6. Particle simulation (compute; leading segment where available).
7. Shadow cascades: fit, static cache lookup, caster draws.
8. Forward+ light culling: tile prefilter pass → cluster refine pass (skipped for tiny point+spot counts, which shade from the pools directly).
9. Opaque/alpha-test geometry: traditional indexed path, optional depth prepass, meshlets only with cooked payloads/extension support.
10. Transparent geometry: sorted per class/instance region.
11. End-of-frame Hi-Z rebuild when no HZB prepass is used.
12. Post chain: AO → froxel fog/atmosphere → bloom → fog/aerial perspective → exposure → tonemap → AA → debug → UI/present.

Ordering constraints:

- AO runs before bloom/fog composite.
- Volumetric/height fog and aerial perspective run in scene-referred space before exposure and tonemap.
- Forward+ light culling runs before shading.
- Shadow preparation stays off the record path.
- Hi-Z used for culling is two frames old at cull time; the current-frame HZB prepass is optional and measured.
- Camera-dependent features (froxel, future SSR/GI) define per-view behavior for multi-view panes.

### Subsystem map

| Area | Primary files |
| --- | --- |
| Module, DAG hooks, SDK | `Mod.odin`, `Renderer.odin`, `Renderer_Service.odin` |
| Extraction and scene | `Extraction.odin`, `Scene.odin`, `Gpu_Types.odin`, `Draw_Group.odin` |
| Frame orchestration | `Frame_Context.odin`, `Frame_Recorder.odin`, `Render_Passes.odin` |
| Vulkan core | `Vulkan.odin`, `Vk_Frame.odin`, `Vk_Buffer.odin`, `Vk_Image.odin`, `Vk_Resource.odin`, `Vk_Shader.odin`, `Vk_Pipeline.odin` |
| Descriptors | `Vk_Descriptor.odin`, `Vk_Descriptor_Buffer.odin` |
| Visibility and commands | `Vk_Culling.odin`, `Vk_Hiz.odin`, `Vk_Morton.odin`, `Chunk_Hierarchy.odin`, `Vk_Indirect_Count.odin`, `Asset_LOD.odin` |
| Traditional shading / Forward+ | `Vk_Traditional.odin`, `Shaders/Passes/Shading/Traditional/*`, `Shaders/Includes/Common/{Material,ShadowCascade,Light,Culling}.glsl`, `Shaders/Passes/Culling/Lights/ForwardPlusLightCulling.comp`, `LightCullingPC.glsl` |
| Shadows | `Vk_Shadow.odin`, `ShadowCascade.glsl`, `Cloud_Shadow.odin` |
| Atmosphere / environment / weather | `Atmosphere.odin`, `Environment.odin`, `Weather_Roof_Field.odin`, `Wind_Field.odin` |
| Post / AO / volumetrics | `Post_Chain.odin`, `Cortao.odin`, `Rtao.odin`, `Fog.odin`, `Shaders/Passes/Post/*` |
| Terrain | `Terrain.odin`, `Terrain_Height_Field.odin`, `Terrain_Splat.odin`, `Terrain_Decals.odin`, `Shaders/Passes/Terrain/*` |
| Animation / skinning | `Gpu_Anim.odin`, `Gpu_Skin.odin`, `Skin_Loader.odin`, `Vk_Anim.odin`, `Vk_Skin.odin` |
| Particles | `Particles.odin`, `Vk_Particles.odin`, `Shaders/Passes/Particle/*` |
| Asset loading / streaming | `Asset_Loader.odin`, `Asset_Sync.odin`, `Asset_Gather.odin`, `Asset_Pack_Simd.odin`, `Gpu_Arena.odin` |
| Virtual textures / sparse | `Vt_Core.odin`, `Vt_Probe.odin`, `Vt_Streamer.odin`, `Vk_Vt_*.odin`, `Vk_Sparse.odin`, `Vk_Texture_Atlas.odin` |
| UI / editor integration | `UI_Draw.odin`, `UI_Render.odin`, `UI_Targets.odin`, `View_Panes.odin`, `Preview_Viewport.odin`, `Preview_Actor.odin` |
| Diagnostics and validation | `Diagnostics.odin`, `Diagnostics_Baseline.odin`, `Readback.odin`, `Capture.odin`, `Debug_View.odin`, `Gpu_Profile.odin` |
| Optional extensions | `Engine/src/Extensions/BF_GPU_Mesh`, `BF_GPU_Optics`, `BF_Foliage` |

## Capabilities

### Visibility and draw generation

- Chunk → model → mesh GPU culling with frustum, distance, coarse occlusion, and Hi-Z rejection.
- Previous-frame Hi-Z depth pyramid as the production culling pattern; optional current-frame HZB prepass.
- Morton dynamic clustering with measured `auto` selection between Morton and direct paths.
- Screen-space-error GPU LOD; CPU visibility bridge mirrors LOD/frustum decisions as a fallback without Hi-Z or readback.
- GPU compaction and `vkCmdDrawIndexedIndirectCount`; no no-op draws in the primary opaque/alpha-test path.
- Instancing and draw-key grouping by mesh/material/pipeline/LOD/raster state.
- Impostor/billboard proxy support via `Asset_LOD.odin`; optional meshlet data path and `BF_GPU_Mesh` extension scaffold exist, with cooked meshlet activation still planned.

### Lighting and materials

- Clustered Forward+ using 16×16 tiles × 16 exponential view slices.
- Shipped two-level light cull: tile-column prefilter mode → per-cluster refine mode, tile cap 64 with overflow sentinel/full-pool fallback, deterministic per-cluster budget, gated by `BF_GPU_STATE.module.light_tiles`.
- Depth-bounded clusters (same-frame Hi-Z prepass only): `HizLinearizeDepth.comp` reduces each 16×16 tile's farthest opaque view depth into a per-frame tile buffer; the tile pass shrinks its column AABB and the cluster pass skips or clamps slices past that depth (`BF_GPU_LIGHT_DEPTH_BOUNDS=0` disables for A/B). Truncated clusters are flagged so `Froxel.comp` scans the full point/spot pools for its beyond-opaque cells, keeping volumetric lighting identical to the unbounded range.
- Compact active-cluster queue: the tile pass writes final ranges for inactive/depth-culled clusters and appends active `(tile, slice)` cluster indices to a GPU queue; a one-invocation finalize dispatch builds a `VkDispatchIndirectCommand` and resets the queue, and the cluster pass runs via `vkCmdDispatchIndirect` (`BF_GPU_LIGHT_CLUSTER_COMPACT=0` restores the full-grid dispatch for A/B; the full-pool fallback keeps its full-grid path).
- Tiny-light threshold: with at most 4 point+spot lights (`LIGHT_CULLING_TINY_LIGHT_THRESHOLD`, `BF_GPU_LIGHT_MIN_LIGHTS` overrides, 0 disables for A/B) the light-culling pass is skipped, `forward_plus_full_pool` is set, and geometry, terrain and froxel shading scan the small pools directly. `Lights - ... path=clusters|full_pool|off` reports the chosen path; Bistro (4 lights, 800x600) measured 0.42–0.44 → 0.32–0.35 ms `BF_GPU.Traditional` with the pass removed and parity within run-to-run noise.
- Directional light plus clustered point/spot lights; GGX/Smith/Schlick PBR.
- Image-based lighting, sky SH irradiance probe, normal mapping, emissive, specular AA, alpha-test, per-material alpha-to-coverage, transparency.
- Bindless material system with stable material/texture/sampler indices; materials select data and classes, not unique pipelines.

### Shadows

- Up to 4 camera cascades plus a cached far layer (`SHADOW_LAYER_COUNT=5`), practical split selection, world-anchored texel snapping, dithered cascade blend.
- PCSS blocker/penumbra/PCF filtering with compile-time `4/2`, `8/8`, `24/16` and `32/16` kernels; world-position-anchored PCSS/cascade noise; the dynamic map fetch is skipped when no dynamic caster classes are present.
- Static shadow cache and separate cloud shadows.
- Solid opaque casters use the depth-only `TraditionalShadowSolidStatic.vert`/`ShadowSolid.frag` path; alpha/foliage casters use `TraditionalShadowAlphaStatic.vert` which skips lit-only outputs while keeping wind, UV and material alpha test (`BF_GPU_SHADOW_ALPHA_FAST=0` falls back). Terrain shadows use `TerrainShadow.vert` (position/morph/weld only, no normals/UV/LOD; `BF_GPU_TERRAIN_SHADOW_FAST=0` falls back).
- Per-layer shadow compaction (`ShadowCompaction.comp`) culls solid casters against each cascade and substitutes a coarser baked LOD using `BF_GPU_SHADOW_LOD_FAR_ERROR` for far layers (2.0 near, 3.0 far default). Foliage/frond/animated classes are culled per cascade with a conservative 4 m wind/skin margin (`BF_GPU_SHADOW_DYNAMIC_CULL=0` disables for A/B; `BF_GPU_SHADOW_COMPACT=0` falls back to shared regions). Point/spot shadow atlases remain planned.
- Screen-space sun contact shadows (opt-in `sun_contact_shadows`): projects the sun into screen space and marches the depth prepass toward it for fine contact detail CSM/PCSS miss, using edge-aware bilinear depth sampling and a depth-aware 3x3 spatial filter, with no dithering or history. Enabling it forces the depth prepass; it is disabled on the low tier and under MSAA. Off by default: no pass, transitions, or shading fetch is recorded.

### Ambient occlusion

- **GTAO default:** half-resolution horizon search with edge-aware denoise and fixed IGN sampling.
- **CORTAO:** three compute passes, half-resolution, fixed non-animated seed, spatial filtering only.
- **RTAO (optional RT tier):** full-res packed depth/normal prepass, 8 cosine-weighted hemisphere ray-query samples at half resolution, full-res 5×5 joint-bilateral filter/upsample; per-model/per-baked-LOD BLAS cache and scene TLAS following active LOD selection; automatic GTAO fallback when hardware ray query is unavailable or on low-tier profiles. Traces model LOD geometry only (terrain, skinned and wind-deformed geometry are not traced).
- **SSAO** available as an A/B comparison mode.
- No temporal history in any AO path.

### Atmosphere and environment

- Hillaire transmittance, multiple-scattering, sky-view, and aerial-perspective LUTs.
- Procedural sky, sky irradiance SH probe, weather/overcast/aerosol integration, and cloud shadows.
- Async environment IBL bake/cache: sky cube, GGX prefilter chain, irradiance cube, and BRDF LUT.

### Volumetrics

- Camera froxel grid at 128×72×64 RGBA16F.
- Height fog, local AABB `FogVolume` entities (up to 64, soft edges, wind noise), aerosol shafts.
- Weather drift/squall/rain-spray, 4-tap sun shadow, Forward+ point/spot in-scatter, lightning.
- Spatial froxel filter and integration, half-resolution `GodRays.frag`, and low-tier `AnalyticFog.frag`.
- Other volumetric shapes, volume culling/binning, and dedicated froxel light culling are planned.

### Post-processing

- HDR scene target with MSAA resolve.
- GTAO/CORTAO/SSAO/RTAO.
- Bloom.
- Analytic height fog and aerial perspective.
- Manual or histogram exposure.
- ACES, Reinhard, and neutral tonemap options.
- FXAA, SMAA, and CMAA2.
- Debug composite and editor/debug UI overlay.

### Geometry, terrain, and vegetation

- `.bmesh`/`.bmodel` asset cooking with meshoptimizer quantization/LOD and compact skin/animation data.
- CDLOD terrain with height/splat/decals and generated material graph/POM.
- `BF_Foliage` generator output with species profiles, curves, leaf layers/cards, leaf atlas, wind payload, and LODs.
- `FoliageWind.glsl` and GPU-driven culling/instancing for foliage.
- `Asset_LOD.odin` impostor/billboard proxies.

### Animation, particles, and UI

- GPU skinning and animation: `.bSK`/`.bANIM`/`.bSKM`, 1D/2D blend trees, GPU state machine, crossfade, palette pass.
- GPU particles with analytic simulation, deterministic frame-indexed time, and atomic additive/alpha indirect buckets.
- Multi-view panes and preview viewports.
- Retained UI overlay integration with `BF_UI`/CalcUI, including offscreen retained layers and backdrop-glass support.

### Synchronization and diagnostics

- Graphics/transfer/compute timelines, timeline-based slot reuse via `vkWaitSemaphores`, deferred destruction on completed values.
- `Frame_Recorder`: ordered pass list with narrow synchronization2 barriers, debug labels, timestamps, and leading async-compute segment.
- `Diagnostics.odin`: per-pass timers, culling/visibility counters, draw/command counters, memory/upload reporting, baselines, capture, and readback parity tooling. Ring readers (`val_at`, `ms_at`) return the most recently written slot (`Stage_Timing.index`), not the saturating `filled` count, so values stay current past the 64-frame history.

## Configuration and build

`BF_GPU` is built and loaded through the Rune build system from `Project`:

```sh
cd Project
odin build ./rbs -out:rune.exe
./rune run EDITOR    # editor + renderer
./rune run DEBUG     # debug runtime
./rune run RELEASE   # optimized runtime
./rune run HEADLESS  # headless; BF_GPU is omitted
```

Run renderer tests directly:

```sh
odin test Engine/src/Modules/BF_GPU -define:ODIN_TEST_THREADS=1
odin check Engine/src/Modules/BF_GPU -no-entry-point
```

Renderer settings live in `Project/config/project.toml` under `renderer_settings` and `[asset_pipeline]`. The module descriptor is in `BF_GPU.toml`; `BF_GPU` depends on `BF_DAG`, `BF_ECS`, `BF_Graph`, and optionally `BF_Input`.

Capability checks happen at startup. Required foundation: Vulkan 1.3, swapchain, dynamic rendering, synchronization2, timeline semaphores, buffer device address, and descriptor indexing. Performance features such as indirect-count drawing, subgroups, descriptor buffer, pipeline libraries, memory budget, and memory priority are selected when available. Mesh shaders and fragment shading rate are optional. Hardware RT (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query` + `VK_KHR_deferred_host_operations`) is an optional tier shipped for RTAO and capability-gated per device/backend, including MoltenVK; unsupported or low-tier devices fall back to GTAO.

## Planned features

**Now**

- Forward+ hardening remaining: a light-centric tile pass only if a light-dense scene shows the O(tiles × lights) tile scan dominating (no current map has more than 4 point/spot lights); depth prepass/overdraw measurement; per-pass diagnostics for the tile vs cluster dispatches.
- Single-source GPU layouts and reflection via Slang or schema codegen, with layout tests.
- Shared hardware RT foundation follow-through (RTAO shipped): extract reusable BLAS/TLAS/ray-query helpers, add world-stable sampling, opacity-micromap feature check, terrain/skinned/deformed trace coverage, and RT diagnostics. No software BVH.
- Capability reporting, stable timing names, size-tagged SDK structs, and deterministic frame snapshot direction.

**Next**

- Local reflection probes/cubemap arrays with influence volumes, priority, blending, and optional parallax; then Hi-Z SSR with probe fallback and no temporal SSR.
- Runtime leaf translucency/transmission, AgX tonemap option, optional DoF/actor sharpness.
- Cooked meshlet payloads and activation, plus improved foliage LOD/impostor selection.
- Fog-volume culling/binning, more volume shapes, and evaluation of dedicated froxel light culling.

**Then**

- Spatial-first diffuse GI: chunk-streamed probes plus local traced bounce; GI independent of Forward+ camera clusters. Optional cache variants only after ghosting/popping validation; SHaRC/GI-1.0/PRT deferred.
- Persistent sparse smoke/gas density separate from the camera froxel grid, with particle/procedural advection, wind/buoyancy/turbulence/dissipation, deterministic replicated parameters, and source culling.
- Content validation and large-scene re-baseline.

**Later / research**

- RT sun shadows, RT reflections, ray-traced volumetric shadows, and advanced clouds on the RT tier.
- Far-field per-tile vegetation aggregates/voxel foliage, benchmarked against cards/impostors first; no per-species voxel occupancy bakes and no parallel vegetation visibility system.
- Path tracing, neural caches, and more advanced radiance caching.
- Temporal techniques only as explicitly gated experiments after motion vectors and stability tests; never default and never required for a correct frame.

## Related documents

| Document | Description |
| --- | --- |
| [`Engine/src/Modules/BF_UI/README.md`](../BF_UI/README.md) | CalcUI/UI integration |

## License

`BF_GPU` inherits Bifrost Engine’s license selection agreement. See the root [`LICENSE`](../../../../LICENSE) for the **Commercial Engine License (CEL)** and **Open Community Game License (OCGL)** options, with full texts under [`LICENSES/`](../../../../LICENSES).
