#pragma once

#include "stackerContext.h"

#include <maya/MPxDeformerNode.h>

#include <map>
#include <mutex>

namespace stacker {

// The stacker: one deformer node that runs an ordered stack of deformer functions.
//
// stack[i]                      (multi compound, evaluated in logical index order)
//   .layerFunction              stackerFunctionData, from a stackerDeformer's outFunction
//   .layerEnabled               bool
//   .layerEnvelope              float
//   .layerComponentTags         component tag expression, empty = every point
//   .layerWeightList[geo]       per input geometry
//     .layerWeights[vtx]        float, missing = 1 (connect falloffEval output here)
//
// The node's own envelope / painted weights / weightFunction mask the whole stack.
class StackerNode : public MPxDeformerNode {
  public:
    static const MTypeId id;
    static const char *typeName;

    static MObject aStack;
    static MObject aLayerFunction;
    static MObject aLayerEnabled;
    static MObject aLayerEnvelope;
    static MObject aLayerComponentTags;
    static MObject aLayerWeightList;
    static MObject aLayerWeights;

    static void *creator() { return new StackerNode; }
    static MStatus initialize();

    MStatus deform(
        MDataBlock &block, MItGeometry &iter, const MMatrix &worldMatrix, unsigned multiIndex
    ) override;

#if MAYA_API_VERSION >= 20250000
    MStatus prepareDeform(MDataBlock &block, unsigned multiIndex, unsigned changeFlags) override;
#endif

  private:
    Topology &topologyFor(unsigned multiIndex, MObject &geometry, unsigned numPoints);

    std::mutex mutex_;
    std::map<unsigned, Topology> topologies_;
};

} // namespace stacker
