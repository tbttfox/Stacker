# Stacker

A Maya deformer *stack*: one `stacker` deformer node evaluates an ordered list of deformer
functions, instead of a chain of deformer nodes, the same way `falloffBlend` combines falloff
functions.

```
stackerSmooth.outFunction  ──► stacker.stack[0].layerFunction
stackerInflate.outFunction ──► stacker.stack[1].layerFunction
falloffEval.perFunctionWeights[0].perFunctionVertexWeights
                           ──► stacker.stack[1].layerWeightList[0].layerWeights
```

## Pieces

| Piece | File | Role |
|---|---|---|
| `stackerFunctionData` | [src/stackerFunction.h](src/stackerFunction.h) | Plug data type carrying a `StackerFunction` (shared, immutable) |
| `StackerFunction` | [src/stackerFunction.h](src/stackerFunction.h) | Interface: `void deform(StackerContext&) const` |
| `StackerContext` | [src/stackerContext.h](src/stackerContext.h) | What a function sees: points, rest points, active indices, cached normals/neighbours |
| `stackerDeformer` | [src/stackerDeformerNode.h](src/stackerDeformerNode.h) | Base node with `outFunction`; subclasses `inheritAttributesFrom` it |
| `stacker` | [src/stackerNode.cpp](src/stackerNode.cpp) | The `MPxDeformerNode` that runs the stack |
| layer reading | [src/stackerStack.h](src/stackerStack.h) | Reads/culls stack layers; shared by the CPU and GPU paths |
| `StackerGPUContext` | [src/stackerGPUContext.h](src/stackerGPUContext.h) | OpenCL counterpart of `StackerContext` for `deformGPU()` |
| GPU override | [src/stackerGPUDeformer.cpp](src/stackerGPUDeformer.cpp) | `MPxGPUStandardDeformer` for `stacker` (Maya 2023+) |
| test deformers | [src/deformers/](src/deformers/) | `stackerOffset`, `stackerInflate`, `stackerSmooth` |

### Stack layer attributes

`stack[i]` is evaluated in logical index order:

- `layerFunction`: connect a stacker deformer's `outFunction`
- `layerEnabled`, `layerEnvelope`
- `layerComponentTags`: a component tag expression (empty means every point)
- `layerWeightList[geo].layerWeights[vtx]`: per-point weights (missing means 1)

The stacker's own envelope, painted weights and membership mask the whole stack.

## Design decisions

**A context object, not the stacker node.** A function gets a `StackerContext`, not a pointer
to the stacker. The context carries the stacker's conveniences (cached normals, neighbours, rest
points, topology version) without coupling deformers to node internals or the data block, and it
gives one place to add helpers later.

**The stacker applies weights; functions don't.** A function writes new positions for
`ctx.indices()` only. The stacker then blends them with the pre-layer positions using
envelope × weight. Points with zero weight are removed from `indices()` before the call.

**Topology is cached once for the whole stack.** Face connectivity and the neighbour lists are
built once per topology change (detected from vertex/face counts, plus `prepareDeform` on
2025+), and every layer and evaluation shares them. Normals are recomputed from the current
points at most once per layer, without writing back to an `MFnMesh`. Functions can key their
own caches on `ctx.topologyVersion()`.

**Functions are snapshots.** A deformer node bakes its parameters into a new function object
in `compute`. Changing a parameter only dirties `outFunction`, which dirties the stacker. Deformer
nodes never see geometry.

**Falloffs go through `falloffEval`.** Maya only evaluates `MFalloffFunction`s internally
(`MFalloffContext` cannot be constructed from the API), so a layer can't call a falloff itself.
Instead `scripts/stacker.py:set_falloff` builds a `falloffEval` on the geometry *entering* the
stacker and connects its per-vertex weights to the layer.
**Limitation:** a falloff can't depend on the mid-stack (partially deformed) shape.

**GPU override is all or nothing.** The stacker registers an `MPxGPUStandardDeformer`
override with the deformer evaluator. It accepts a stacker only when every function connected
to its stack returns `supportsGPU()`; one CPU-only function keeps the whole node on the CPU.
That is a single check because topology can't change along the stack. On the GPU, the stacker
does the same work as on the CPU: component tags (resolved once and cached), per-layer weight
culling and blending, and the stacker's own envelope / weights / membership as a final mask.
Functions get a `StackerGPUContext` with the points, indices, cached neighbour lists and
per-layer normals as OpenCL buffers. Topology and tags are read from the stored input geometry
without pulling it, so the upstream chain stays on the GPU.

## Writing a deformer

```cpp
class MyFunction : public stacker::StackerFunction {
    double amount_;
  public:
    explicit MyFunction(double a) : amount_(a) {}
    void deform(stacker::StackerContext &ctx) const override {
        MPointArray &pts = ctx.points();
        for (unsigned i : ctx.indices()) pts[i].y += amount_;
    }
};
// node: derive StackerDeformerNode, inheritAttributesFrom(StackerDeformerNode::typeName),
// attributeAffects(param, outFunction), return make_shared<MyFunction>(...) from createFunction.
```

Register it in [src/plugin.cpp](src/plugin.cpp) after `stackerDeformer`, and add it to `meson.build`.

To let stacks that use it run on the GPU, also implement the OpenCL version
(see [src/deformers/offsetDeformer.cpp](src/deformers/offsetDeformer.cpp)):

```cpp
static const char *kSource = R"CL(
__kernel void my_raise(__global float *points, __global const uint *indices,
                       const uint count, const float amount) {
    const uint k = get_global_id(0);
    if (k >= count) return;
    const uint i = indices[k];
    vstore3(vload3(i, points) + (float3)(0.0f, amount, 0.0f), i, points);
}
)CL";

bool supportsGPU() const override { return true; }
bool deformGPU(stacker::StackerGPUContext &ctx) const override {
    cl_kernel k = ctx.kernel(kSource, "my_raise"); // compiled once, cached
    const cl_mem pts = ctx.points(), idx = ctx.indices();
    const cl_uint count = ctx.numIndices();
    const cl_float amount = static_cast<float>(amount_);
    return k && ctx.setArgs(k, pts, idx, count, amount) && ctx.run(k, count);
}
```

Positions are packed float3. Enqueue only through `ctx.run()` / `ctx.copy()`, which order your
kernels after the previous layer's. Use `ctx.scratch(slot, bytes)` for temporary device memory.

## Build and test

```
quick_compile.bat
mayapy tests/test_stacker.py mayabuild_debugoptimized_2026_ninja/stacker.mll
```

Type IDs `0x0007F70F` to `0x0007F714` are in Maya's local-development range. Get a registered
block from Autodesk before shipping.

## Not done yet

- GPU tests. `mayapy` has no deformer evaluator, so the GPU path is only checked by hand in
  interactive Maya (Evaluation Toolkit > GPU Override).
- Multithreading inside functions (the loops are serial).
- Per-layer persistent caches (e.g. bind data). Functions are recreated whenever their
  parameters change, so persistent state would need to live in the stacker, keyed by layer.
