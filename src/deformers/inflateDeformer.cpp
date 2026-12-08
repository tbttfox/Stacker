#include "deformers.h"
#include "../stackerGPUContext.h"

#include <maya/MFnNumericAttribute.h>

namespace stacker {

namespace {

const char *kInflateSource = R"CL(
__kernel void stacker_inflate(
    __global float *points, __global const float *normals, __global const uint *indices,
    const uint count, const float amount)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    const uint i = indices[k];
    vstore3(vload3(i, points) + vload3(i, normals) * amount, i, points);
}
)CL";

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

    bool supportsGPU() const override { return true; }
    bool deformGPU(StackerGPUContext &ctx) const override
    {
        if (!ctx.isMesh())
            return true; // no normals: nothing to do, like the CPU version
        cl_kernel k = ctx.kernel(kInflateSource, "stacker_inflate");
        const cl_mem normals = ctx.normals();
        const cl_mem points = ctx.points(), indices = ctx.indices();
        const cl_uint count = ctx.numIndices();
        const cl_float amount = static_cast<float>(amount_);
        return k && normals && ctx.setArgs(k, points, normals, indices, count, amount) &&
               ctx.run(k, count);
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
