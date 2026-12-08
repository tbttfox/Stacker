#pragma once

#include "stackerFunction.h"

#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MObject.h>
#include <maya/MString.h>

#include <vector>

namespace stacker {

// One enabled stack entry, as read from the stacker's data block. Shared by the CPU deform
// and the GPU override so both paths run exactly the same layers.
struct Layer {
    unsigned logicalIndex;
    StackerFunctionPtr function;
    float envelope;
    MString tags;
    std::vector<float> weights; // dense, empty = all 1
};

// Enabled layers with a function and a non-zero envelope, in logical index order.
std::vector<Layer>
readStack(MDataBlock &block, const MObject &node, unsigned multiIndex, unsigned numPoints);

// Point indices a component tag expression resolves to. Returns false if nothing to do.
bool resolveIndices(
    MDataHandle &geomHandle, const MString &expr, const std::vector<unsigned> &all,
    std::vector<unsigned> &out
);

// From the points a layer's tags allow, keep those with envelope * weight > 0, and their blend
// value. Returns whether any blend is below 1 (i.e. the result must be blended).
bool cullLayerPoints(
    const Layer &layer, const std::vector<unsigned> &candidates, std::vector<unsigned> &indices,
    std::vector<float> &blend
);

} // namespace stacker
