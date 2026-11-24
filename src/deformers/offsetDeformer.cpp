#include "deformers.h"

#include <maya/MFnNumericAttribute.h>

namespace stacker {

namespace {
class OffsetFunction : public StackerFunction {
  public:
    explicit OffsetFunction(const MVector &offset) : offset_(offset) {}
    void deform(StackerContext &ctx) const override
    {
        MPointArray &pts = ctx.points();
        for (unsigned i : ctx.indices())
            pts[i] += offset_;
    }

  private:
    MVector offset_;
};
} // namespace

const MTypeId OffsetDeformer::id(0x0007F712);
const char *OffsetDeformer::typeName = "stackerOffset";
MObject OffsetDeformer::aOffset;

MStatus OffsetDeformer::initialize()
{
    MStatus status = inheritAttributesFrom(StackerDeformerNode::typeName);
    CHECK_MSTATUS_AND_RETURN_IT(status);

    MFnNumericAttribute nAttr;
    aOffset = nAttr.createPoint("offset", "off");
    nAttr.setKeyable(true);
    addAttribute(aOffset);
    return attributeAffects(aOffset, outFunction);
}

StackerFunctionPtr OffsetDeformer::createFunction(MDataBlock &block)
{
    const float3 &v = block.inputValue(aOffset).asFloat3(); // createPoint makes a float3
    return std::make_shared<OffsetFunction>(MVector(v[0], v[1], v[2]));
}

} // namespace stacker
