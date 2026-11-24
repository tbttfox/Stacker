#include "stackerNode.h"
#include "stackerFunction.h"

#include <maya/MArrayDataHandle.h>
#include <maya/MFnCompoundAttribute.h>
#include <maya/MFnGeometryData.h>
#include <maya/MFnMesh.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MIntArray.h>
#include <maya/MItGeometry.h>
#include <maya/MPlug.h>

#include <algorithm>
#include <numeric>
#include <utility>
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

    const bool isMesh = geometry.hasFn(MFn::kMeshData);
    unsigned numFaces = 0, numFaceVerts = 0;
    MFnMesh fnMesh;
    if (isMesh) {
        fnMesh.setObject(geometry);
        numFaces = fnMesh.numPolygons();
        numFaceVerts = fnMesh.numFaceVertices();
    }

    // Counts are a cheap check; prepareDeform (2025+) catches same-count topology edits.
    if (topo->version != 0 && topo->isMesh == isMesh && topo->numPoints == numPoints &&
        topo->numFaces == numFaces && topo->numFaceVerts == numFaceVerts)
        return *topo;

    const uint64_t nextVersion = topo->version + 1;
    *topo = Topology();
    topo->version = nextVersion;
    topo->isMesh = isMesh;
    topo->numPoints = numPoints;
    topo->numFaces = numFaces;
    topo->numFaceVerts = numFaceVerts;
    if (isMesh) {
        MIntArray counts, connects;
        fnMesh.getVertices(counts, connects);
        topo->faceCounts.assign(&counts[0], &counts[0] + counts.length());
        topo->faceConnects.assign(&connects[0], &connects[0] + connects.length());
    }
    return *topo;
}

namespace {

struct Layer {
    unsigned logicalIndex;
    StackerFunctionPtr function;
    float envelope;
    MString tags;
    std::vector<float> weights; // dense, empty = all 1
};

// Point indices a component tag expression resolves to. Returns false if nothing to do.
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

} // namespace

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

    std::vector<unsigned> indices;
    std::vector<float> blend;
    std::vector<MPoint> before;
    for (Layer &layer : layers) {
        if (!resolveIndices(hOut, layer.tags, all, indices))
            continue;

        // Final per-point blend = envelope * weight. Drop points that would not move.
        blend.clear();
        size_t kept = 0;
        for (unsigned idx : indices) {
            float w = layer.envelope * (layer.weights.empty() ? 1.f : layer.weights[idx]);
            if (w > 0.f) {
                indices[kept++] = idx;
                blend.push_back(w);
            }
        }
        indices.resize(kept);
        if (indices.empty())
            continue;

        const bool needsBlend =
            std::any_of(blend.begin(), blend.end(), [](float w) { return w < 1.f; });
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
