#include "stackerDeformerNode.h"

#include <maya/MFnPluginData.h>
#include <maya/MFnTypedAttribute.h>

namespace stacker {

const MTypeId StackerDeformerNode::id(0x0007F711);
const char *StackerDeformerNode::typeName = "stackerDeformer";
MObject StackerDeformerNode::outFunction;

MStatus StackerDeformerNode::initialize()
{
    MFnTypedAttribute tAttr;
    outFunction = tAttr.create("outFunction", "ofn", StackerFunctionData::id);
    tAttr.setWritable(false);
    tAttr.setStorable(false);
    return addAttribute(outFunction);
}

MStatus StackerDeformerNode::compute(const MPlug &plug, MDataBlock &block)
{
    if (plug != outFunction)
        return MS::kUnknownParameter;

    MStatus status;
    MFnPluginData fnData;
    fnData.create(StackerFunctionData::id, &status);
    CHECK_MSTATUS_AND_RETURN_IT(status);
    auto *data = static_cast<StackerFunctionData *>(fnData.data(&status));
    CHECK_MSTATUS_AND_RETURN_IT(status);
    data->function = createFunction(block);

    MDataHandle out = block.outputValue(outFunction);
    out.set(data);
    out.setClean();
    return MS::kSuccess;
}

} // namespace stacker
