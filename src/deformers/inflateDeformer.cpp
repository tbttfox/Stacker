#include "deformers.h"

#include <maya/MFnNumericAttribute.h>

namespace stacker {

namespace {
class InflateFunction : public StackerFunction {
  public:
    explicit InflateFunction(double amount) : amount_(amount) {}
    void deform(StackerContext &ctx) const override
    {
        const std::vector<MVector> &normals = ctx.normals();
        if (normals.empty())
            return;
        MPointArray &pts = ctx.points();
        for (unsigned i : ctx.indices())
            pts[i] += normals[i] * amount_;
    }

  private:
    double amount_;
};
} // namespace

const MTypeId InflateDeformer::id(0x0007F713);
const char *InflateDeformer::typeName = "stackerInflate";
MObject InflateDeformer::aAmount;

MStatus InflateDeformer::initialize()
{
    MStatus status = inheritAttributesFrom(StackerDeformerNode::typeName);
    CHECK_MSTATUS_AND_RETURN_IT(status);

    MFnNumericAttribute nAttr;
    aAmount = nAttr.create("amount", "amt", MFnNumericData::kDouble, 0.1);
    nAttr.setKeyable(true);
    nAttr.setSoftMin(-1.0);
    nAttr.setSoftMax(1.0);
    addAttribute(aAmount);
    return attributeAffects(aAmount, outFunction);
}

StackerFunctionPtr InflateDeformer::createFunction(MDataBlock &block)
{
    return std::make_shared<InflateFunction>(block.inputValue(aAmount).asDouble());
}

} // namespace stacker
