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

## Build and test

```
quick_compile.bat
mayapy tests/test_stacker.py mayabuild_debugoptimized_2026_ninja/stacker.mll
```

Type IDs `0x0007F70F` to `0x0007F714` are in Maya's local-development range. Get a registered
block from Autodesk before shipping.

## Not done yet

- GPU override (`MPxGPUDeformer`). The intended rule: the stacker runs on the GPU only when every
  enabled layer's function provides a GPU kernel. That would be a single `supportsGPU()` check,
  because topology can't change along the stack.
- Multithreading inside functions (the loops are serial).
- Per-layer persistent caches (e.g. bind data). Functions are recreated whenever their
  parameters change, so persistent state would need to live in the stacker, keyed by layer.
