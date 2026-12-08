#include "stackerStack.h"
#include "stackerNode.h"

#include <maya/MArrayDataHandle.h>
#include <maya/MFnGeometryData.h>
#include <maya/MItGeometry.h>
#include <maya/MPlug.h>

#include <algorithm>
#include <utility>

namespace stacker {

bool resolveIndices(
    MDataHandle &geomHandle, const MString &expr, const std::vector<unsigned> &all,
    std::vector<unsigned> &out
)
{
    if (expr.length() == 0) {
        out = all;
        return true;
    }
    MObject geom = geomHandle.data();
    MFnGeometryData fnGeom(geom);
    switch (fnGeom.componentTagExpressionSubsetState(expr)) {
    case MFnGeometryData::kCompleteGroup:
        out = all;
        return true;
    case MFnGeometryData::kPartialGroup: {
        MObject comp = fnGeom.resolveComponentTagExpression(expr);
        out.clear();
        for (MItGeometry it(geomHandle, comp, true); !it.isDone(); it.next())
            out.push_back(static_cast<unsigned>(it.index()));
        return !out.empty();
    }
    default:
        return false;
    }
}

std::vector<Layer>
readStack(MDataBlock &block, const MObject &node, unsigned multiIndex, unsigned numPoints)
{
    std::vector<Layer> layers;
    MArrayDataHandle stack = block.inputArrayValue(StackerNode::aStack);
    for (unsigned k = 0, n = stack.elementCount(); k < n; ++k) {
        stack.jumpToArrayElement(k);
        MDataHandle h = stack.inputValue();
        if (!h.child(StackerNode::aLayerEnabled).asBool())
            continue;
        float env = h.child(StackerNode::aLayerEnvelope).asFloat();
        if (env <= 0.f)
            continue;
        auto *data = dynamic_cast<StackerFunctionData *>(
            h.child(StackerNode::aLayerFunction).asPluginData()
        );
        if (!data || !data->function)
            continue;

        Layer layer{
            stack.elementIndex(),
            data->function,
            env,
            h.child(StackerNode::aLayerComponentTags).asString(),
            {}
        };

        // Pull the nested weights through an explicit plug. Reading them via the parent
        // `stack` handle misses array->array connections (e.g. from falloffEval) after file
        // load, because the nested data block elements don't exist yet. evaluateNumElements()
        // forces them to be built and evaluated.
        MPlug weightsPlug = MPlug(node, StackerNode::aStack)
                                .elementByLogicalIndex(layer.logicalIndex)
                                .child(StackerNode::aLayerWeightList)
                                .elementByLogicalIndex(multiIndex)
                                .child(StackerNode::aLayerWeights);
        MStatus status;
        if (weightsPlug.evaluateNumElements() > 0) {
            MArrayDataHandle weights = block.inputArrayValue(weightsPlug, &status);
            if (status && weights.elementCount() > 0) {
                layer.weights.assign(numPoints, 1.f);
                for (unsigned w = 0, wn = weights.elementCount(); w < wn; ++w) {
                    weights.jumpToArrayElement(w);
                    unsigned v = weights.elementIndex();
                    if (v < numPoints)
                        layer.weights[v] = weights.inputValue().asFloat();
                }
            }
        }
        layers.push_back(std::move(layer));
    }
    std::sort(layers.begin(), layers.end(), [](const Layer &a, const Layer &b) {
        return a.logicalIndex < b.logicalIndex;
    });
    return layers;
}

bool cullLayerPoints(
    const Layer &layer, const std::vector<unsigned> &candidates, std::vector<unsigned> &indices,
    std::vector<float> &blend
)
{
    indices.clear();
    blend.clear();
    bool needsBlend = false;
    for (unsigned idx : candidates) {
        float w = layer.envelope * (layer.weights.empty() ? 1.f : layer.weights[idx]);
        if (w > 0.f) {
            indices.push_back(idx);
            blend.push_back(w);
            needsBlend |= w < 1.f;
        }
    }
    return needsBlend;
}

} // namespace stacker
