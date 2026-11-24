#pragma once

#include "stackerFunction.h"

#include <maya/MPxNode.h>

namespace stacker {

// Base node for every stacker deformer. It owns the `outFunction` plug and its compute.
// Subclasses:
//   1. call inheritAttributesFrom(StackerDeformerNode::typeName) in initialize()
//   2. add their parameter attributes and make them affect outFunction
//   3. implement createFunction(), reading their parameters from the data block
// They never touch geometry: geometry only exists inside the stacker.
class StackerDeformerNode : public MPxNode {
  public:
    static const MTypeId id;
    static const char *typeName;
    static MObject outFunction;

    static void *creator() { return new StackerDeformerNode; }
    static MStatus initialize();

    MStatus compute(const MPlug &plug, MDataBlock &block) override;

  protected:
    virtual StackerFunctionPtr createFunction(MDataBlock &) { return nullptr; }
};

} // namespace stacker
