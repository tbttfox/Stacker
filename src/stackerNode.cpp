#include "stackerNode.h"
#include "stackerFunction.h"
#include "stackerStack.h"

#include <maya/MArrayDataHandle.h>
#include <maya/MFnCompoundAttribute.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MItGeometry.h>

#include <numeric>
#include <vector>

namespace stacker {

const MTypeId StackerNode::id(0x0007F710);
const char *StackerNode::typeName = "stacker";

MObject StackerNode::aStack;
MObject StackerNode::aLayerFunction;
MObject StackerNode::aLayerEnabled;
MObject StackerNode::aLayerEnvelope;
MObject StackerNode::aLayerComponentTags;
MObject StackerNode::aLayerWeightList;
MObject StackerNode::aLayerWeights;

MStatus StackerNode::initialize()
{
    MFnTypedAttribute tAttr;
    MFnNumericAttribute nAttr;
    MFnCompoundAttribute cAttr;

    aLayerFunction = tAttr.create("layerFunction", "lfn", StackerFunctionData::id);
    tAttr.setStorable(false);

    aLayerEnabled = nAttr.create("layerEnabled", "len", MFnNumericData::kBoolean, 1);
    nAttr.setKeyable(true);

    aLayerEnvelope = nAttr.create("layerEnvelope", "lev", MFnNumericData::kFloat, 1.0);
    nAttr.setMin(0.0);
    nAttr.setMax(1.0);
    nAttr.setKeyable(true);

    aLayerComponentTags = tAttr.create("layerComponentTags", "lct", MFnData::kString);

    aLayerWeights = nAttr.create("layerWeights", "lw", MFnNumericData::kFloat, 1.0);
    nAttr.setArray(true);
    nAttr.setUsesArrayDataBuilder(true);

    aLayerWeightList = cAttr.create("layerWeightList", "lwl");
    cAttr.addChild(aLayerWeights);
    cAttr.setArray(true);
    cAttr.setUsesArrayDataBuilder(true);

    aStack = cAttr.create("stack", "stk");
    cAttr.addChild(aLayerFunction);
    cAttr.addChild(aLayerEnabled);
    cAttr.addChild(aLayerEnvelope);
    cAttr.addChild(aLayerComponentTags);
    cAttr.addChild(aLayerWeightList);
    cAttr.setArray(true);
    cAttr.setUsesArrayDataBuilder(true);

    MStatus status = addAttribute(aStack);
    CHECK_MSTATUS_AND_RETURN_IT(status);

    for (MObject *a :
         {&aStack, &aLayerFunction, &aLayerEnabled, &aLayerEnvelope, &aLayerComponentTags,
          &aLayerWeightList, &aLayerWeights}) {
        status = attributeAffects(*a, outputGeom);
        CHECK_MSTATUS_AND_RETURN_IT(status);
    }
    return MS::kSuccess;
}

#if MAYA_API_VERSION >= 20250000
MStatus StackerNode::prepareDeform(MDataBlock &block, unsigned multiIndex, unsigned changeFlags)
{
    if (changeFlags & kTopologyChange) {
        std::lock_guard<std::mutex> lock(mutex_);
        topologies_.erase(multiIndex);
    }
    return MPxDeformerNode::prepareDeform(block, multiIndex, changeFlags);
}
#endif

Topology &StackerNode::topologyFor(unsigned multiIndex, MObject &geometry, unsigned numPoints)
{
    Topology *topo;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        topo = &topologies_[multiIndex]; // std::map references are stable
    }
    // Counts are a cheap check; prepareDeform (2025+) catches same-count topology edits.
    if (!topo->matches(geometry, numPoints))
        topo->rebuild(geometry, numPoints);
    return *topo;
}

MStatus StackerNode::deform(
    MDataBlock &block, MItGeometry &iter, const MMatrix &worldMatrix, unsigned multiIndex
)
{
    MStatus status;
    const float env = block.inputValue(envelope).asFloat();
    if (env <= 0.f)
        return MS::kSuccess;

    // The base class already copied input -> output; deform the output geometry in place.
    MArrayDataHandle outArray = block.outputArrayValue(outputGeom);
    status = outArray.jumpToElement(multiIndex);
    CHECK_MSTATUS_AND_RETURN_IT(status);
    MDataHandle hOut = outArray.outputValue();
    MObject geometry = hOut.data();

    MItGeometry allIt(hOut, false);
    MPointArray points;
    allIt.allPositions(points);
    const unsigned numPoints = points.length();
    if (numPoints == 0)
        return MS::kSuccess;
    const MPointArray rest(points);

    std::vector<Layer> layers = readStack(block, thisMObject(), multiIndex, numPoints);
    if (layers.empty())
        return MS::kSuccess;

    Topology &topo = topologyFor(multiIndex, geometry, numPoints);
    StackerContext ctx(points, rest, topo, worldMatrix, multiIndex);

    std::vector<unsigned> all(numPoints);
    std::iota(all.begin(), all.end(), 0u);

    std::vector<unsigned> candidates, indices;
    std::vector<float> blend;
    std::vector<MPoint> before;
    for (Layer &layer : layers) {
        if (!resolveIndices(hOut, layer.tags, all, candidates))
            continue;
        // Final per-point blend = envelope * weight. Drop points that would not move.
        const bool needsBlend = cullLayerPoints(layer, candidates, indices, blend);
        if (indices.empty())
            continue;

        if (needsBlend) {
            before.resize(indices.size());
            for (size_t k = 0; k < indices.size(); ++k)
                before[k] = points[indices[k]];
        }

        ctx.beginLayer(indices);
        layer.function->deform(ctx);

        if (needsBlend) {
            for (size_t k = 0; k < indices.size(); ++k) {
                MPoint &p = points[indices[k]];
                p = before[k] + (p - before[k]) * blend[k];
            }
        }
    }

    // The stacker's own membership, envelope and painted weights mask the whole stack.
    MPointArray result(rest);
    for (iter.reset(); !iter.isDone(); iter.next()) {
        unsigned i = static_cast<unsigned>(iter.index());
        float w = env * weightValue(block, multiIndex, i);
        result[i] = rest[i] + (points[i] - rest[i]) * w;
    }
    return allIt.setAllPositions(result);
}

} // namespace stacker
