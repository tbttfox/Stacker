#include "deformers/deformers.h"
#include "stackerDeformerNode.h"
#include "stackerFunction.h"
#include "stackerGPUDeformer.h"
#include "stackerNode.h"

#include <maya/MFnPlugin.h>

using namespace stacker;

// NOTE: 0x0007F7xx is in Maya's reserved local-development range.
// Get a registered ID block from Autodesk before shipping.
const MTypeId StackerFunctionData::id(0x0007F70F);
const MString StackerFunctionData::typeName("stackerFunctionData");

MStatus initializePlugin(MObject obj)
{
    MFnPlugin plugin(obj, "Stacker", "0.1", "Any");
    MStatus s;

    s = plugin.registerData(
        StackerFunctionData::typeName, StackerFunctionData::id, StackerFunctionData::creator
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);

    s = plugin.registerNode(
        StackerNode::typeName, StackerNode::id, StackerNode::creator, StackerNode::initialize,
        MPxNode::kDeformerNode
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);

#if MAYA_API_VERSION >= 20230000
    // GPU override. Not fatal if it fails: the stacker still works on the CPU.
    CHECK_MSTATUS(MGPUDeformerRegistry::registerGPUDeformerCreator(
        StackerNode::typeName, StackerGPUDeformer::registrantId,
        StackerGPUDeformer::registrationInfo()
    ));
#endif

    // The base must be registered before any subclass calls inheritAttributesFrom.
    s = plugin.registerNode(
        StackerDeformerNode::typeName, StackerDeformerNode::id, StackerDeformerNode::creator,
        StackerDeformerNode::initialize
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);

    s = plugin.registerNode(
        OffsetDeformer::typeName, OffsetDeformer::id, OffsetDeformer::creator,
        OffsetDeformer::initialize
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);
    s = plugin.registerNode(
        InflateDeformer::typeName, InflateDeformer::id, InflateDeformer::creator,
        InflateDeformer::initialize
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);
    s = plugin.registerNode(
        SmoothDeformer::typeName, SmoothDeformer::id, SmoothDeformer::creator,
        SmoothDeformer::initialize
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);
    s = plugin.registerNode(
        SkinDeformer::typeName, SkinDeformer::id, SkinDeformer::creator, SkinDeformer::initialize
    );
    CHECK_MSTATUS_AND_RETURN_IT(s);
    return MS::kSuccess;
}

MStatus uninitializePlugin(MObject obj)
{
    MFnPlugin plugin(obj);
    plugin.deregisterNode(SkinDeformer::id);
    plugin.deregisterNode(SmoothDeformer::id);
    plugin.deregisterNode(InflateDeformer::id);
    plugin.deregisterNode(OffsetDeformer::id);
    plugin.deregisterNode(StackerDeformerNode::id);
#if MAYA_API_VERSION >= 20230000
    MGPUDeformerRegistry::deregisterGPUDeformerCreator(
        StackerNode::typeName, StackerGPUDeformer::registrantId
    );
#endif
    plugin.deregisterNode(StackerNode::id);
    plugin.deregisterData(StackerFunctionData::id);
    return MS::kSuccess;
}
