// BF_GPU/Chunk_Hierarchy.odin
//
// Host-side octree over the static chunk AABBs. It is rebuilt only when the
// chunk layout changes; each frame the renderer compacts the chunks whose
// octree subtrees can intersect the frustum into a candidate id list, so the
// GPU static-chunk pass dispatches workgroups only for candidate chunks
// instead of one per resident chunk. The per-chunk frustum and Hi-Z tests still
// run on the GPU; this only skips chunks those tests would reject anyway.
//
// Rejection is conservative: a node is dropped only when the sphere that
// circumscribes its bounds is outside the frustum, which is the same margin the
// CPU visibility bridge uses and can never drop a chunk the GPU would keep.

package BF_GPU

import "base:runtime"
import "core:math"
import "core:os"
import mth "../../Core/BF_Math"

// Below this chunk count the per-chunk dispatch is already cheap; the octree
// only pays off on large levels.
CHUNK_HIERARCHY_MIN_CHUNKS  :: 512
CHUNK_HIERARCHY_LEAF_MAX    :: 8
CHUNK_HIERARCHY_MAX_DEPTH   :: 10
CHUNK_HIERARCHY_FANOUT      :: 8
// Depth-first traversal touches at most depth * fanout nodes at once.
CHUNK_HIERARCHY_STACK       :: 128

Chunk_Hierarchy_Node :: struct {
	min_bounds:  mth.Vec3,
	max_bounds:  mth.Vec3,
	// Leaf (child_count == 0): order[first .. first + count) holds chunk ids.
	first:       u32,
	count:       u32,
	child_count: u32,
	children:    [CHUNK_HIERARCHY_FANOUT]u32,
}

Chunk_Hierarchy :: struct {
	nodes:       [dynamic]Chunk_Hierarchy_Node,
	order:       [dynamic]u32,
	// Scratch index arrays sized to the chunk count during a rebuild.
	work:        [dynamic]u32,
	scratch:     [dynamic]u32,
	valid:       bool,
	chunk_count: int,
}

@(private)
CHUNK_HIERARCHY_ENV_READ: bool
@(private)
CHUNK_HIERARCHY_ENV: bool

// chunk_hierarchy_env_enabled defaults to on; BF_GPU_CHUNK_HIERARCHY=0 turns
// the octree candidate path off for A/B measurement.
@(private)
chunk_hierarchy_env_enabled :: proc() -> bool {
	if !CHUNK_HIERARCHY_ENV_READ {
		CHUNK_HIERARCHY_ENV_READ = true
		CHUNK_HIERARCHY_ENV =
			os.get_env_alloc("BF_GPU_CHUNK_HIERARCHY", context.temp_allocator) != "0"
	}
	return CHUNK_HIERARCHY_ENV
}

chunk_hierarchy_init :: proc(h: ^Chunk_Hierarchy, allocator: runtime.Allocator) {
	if h == nil do return
	h.nodes = make([dynamic]Chunk_Hierarchy_Node, 0, 64, allocator)
	h.order = make([dynamic]u32, 0, 64, allocator)
	h.work = make([dynamic]u32, 0, 64, allocator)
	h.scratch = make([dynamic]u32, 0, 64, allocator)
}

chunk_hierarchy_destroy :: proc(h: ^Chunk_Hierarchy) {
	if h == nil do return
	delete(h.nodes)
	delete(h.order)
	delete(h.work)
	delete(h.scratch)
	h^ = {}
}

// chunk_hierarchy_build rebuilds the tree from the current chunk AABBs. Cheap
// enough to run whenever the layout changes (new / removed chunks).
chunk_hierarchy_build :: proc(h: ^Chunk_Hierarchy, chunks: []Gpu_Static_Chunk) {
	if h == nil do return
	clear(&h.nodes)
	clear(&h.order)
	h.valid = false
	h.chunk_count = 0

	n := len(chunks)
	if n == 0 do return

	resize(&h.work, n)
	resize(&h.scratch, n)
	for i in 0 ..< n do h.work[i] = u32(i)

	_ = chunk_hierarchy_build_node(h, h.work[:], 0, n, 0, chunks)
	h.valid = true
	h.chunk_count = n
}

// chunk_hierarchy_compact appends the chunk ids under frustum-intersecting
// leaves to `out` and returns the total count. `out` may be nil to count only.
chunk_hierarchy_compact :: proc(
	h: ^Chunk_Hierarchy,
	frustum: Cpu_Frustum,
	out: ^[dynamic]u32,
) -> u32 {
	if out != nil do clear(out)
	if h == nil || !h.valid || len(h.nodes) == 0 do return 0

	stack: [CHUNK_HIERARCHY_STACK]u32
	stack[0] = 0
	sp := 1
	count: u32 = 0
	for sp > 0 {
		sp -= 1
		node := &h.nodes[int(stack[sp])]

		centre := mth.Vec3 {
			(node.min_bounds.x + node.max_bounds.x) * 0.5,
			(node.min_bounds.y + node.max_bounds.y) * 0.5,
			(node.min_bounds.z + node.max_bounds.z) * 0.5,
		}
		hx := (node.max_bounds.x - node.min_bounds.x) * 0.5
		hy := (node.max_bounds.y - node.min_bounds.y) * 0.5
		hz := (node.max_bounds.z - node.min_bounds.z) * 0.5
		radius := math.sqrt(hx * hx + hy * hy + hz * hz)
		if sphere_outside_frustum_cpu(centre, radius, frustum) do continue

		if node.child_count == 0 {
			if out != nil {
				for j in 0 ..< int(node.count) {
					append(out, h.order[int(node.first) + j])
				}
			}
			count += node.count
			continue
		}
		for k in 0 ..< int(node.child_count) {
			if sp < len(stack) {
				stack[sp] = node.children[k]
				sp += 1
			}
		}
	}
	return count
}

@(private = "file")
chunk_hierarchy_octant :: #force_inline proc(chunk: Gpu_Static_Chunk, cx, cy, cz: f32) -> int {
	ox := (chunk.min_bounds.x + chunk.max_bounds.x) * 0.5 >= cx ? 1 : 0
	oy := (chunk.min_bounds.y + chunk.max_bounds.y) * 0.5 >= cy ? 1 : 0
	oz := (chunk.min_bounds.z + chunk.max_bounds.z) * 0.5 >= cz ? 1 : 0
	return ox | (oy << 1) | (oz << 2)
}

@(private = "file")
chunk_hierarchy_build_node :: proc(
	h: ^Chunk_Hierarchy,
	work: []u32,
	lo, hi, depth: int,
	chunks: []Gpu_Static_Chunk,
) -> u32 {
	node_index := u32(len(h.nodes))
	append(&h.nodes, Chunk_Hierarchy_Node{})

	min_b := mth.Vec3{1e30, 1e30, 1e30}
	max_b := mth.Vec3{-1e30, -1e30, -1e30}
	for i in lo ..< hi {
		chunk := chunks[int(work[i])]
		min_b.x = min(min_b.x, chunk.min_bounds.x)
		min_b.y = min(min_b.y, chunk.min_bounds.y)
		min_b.z = min(min_b.z, chunk.min_bounds.z)
		max_b.x = max(max_b.x, chunk.max_bounds.x)
		max_b.y = max(max_b.y, chunk.max_bounds.y)
		max_b.z = max(max_b.z, chunk.max_bounds.z)
	}
	node := Chunk_Hierarchy_Node{min_bounds = min_b, max_bounds = max_b}

	if hi - lo <= CHUNK_HIERARCHY_LEAF_MAX || depth >= CHUNK_HIERARCHY_MAX_DEPTH {
		node.first = u32(len(h.order))
		node.count = u32(hi - lo)
		for i in lo ..< hi do append(&h.order, work[i])
		h.nodes[int(node_index)] = node
		return node_index
	}

	cx := (min_b.x + max_b.x) * 0.5
	cy := (min_b.y + max_b.y) * 0.5
	cz := (min_b.z + max_b.z) * 0.5

	counts: [CHUNK_HIERARCHY_FANOUT]int
	for i in lo ..< hi {
		chunk := chunks[int(work[i])]
		counts[chunk_hierarchy_octant(chunk, cx, cy, cz)] += 1
	}
	starts: [CHUNK_HIERARCHY_FANOUT]int
	running := lo
	for k in 0 ..< CHUNK_HIERARCHY_FANOUT {
		starts[k] = running
		running += counts[k]
	}

	write := starts
	for i in lo ..< hi {
		ci := work[i]
		chunk := chunks[int(ci)]
		k := chunk_hierarchy_octant(chunk, cx, cy, cz)
		h.scratch[write[k]] = ci
		write[k] += 1
	}
	for i in lo ..< hi do work[i] = h.scratch[i]

	child_count := 0
	for k in 0 ..< CHUNK_HIERARCHY_FANOUT {
		if counts[k] == 0 do continue
		child := chunk_hierarchy_build_node(
			h, work, starts[k], starts[k] + counts[k], depth + 1, chunks,
		)
		node.children[child_count] = child
		child_count += 1
	}
	node.child_count = u32(child_count)
	h.nodes[int(node_index)] = node
	return node_index
}
