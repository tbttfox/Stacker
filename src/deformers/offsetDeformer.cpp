#include "deformers.h"
#include "../stackerGPUContext.h"

#include <maya/MFnNumericAttribute.h>

namespace stacker {

namespace {

const char *kOffsetSource = R"CL(
__kernel void stacker_offset(
    __global float *points, __global const uint *indices, const uint count, const float x,
    const float y, const float z)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    const uint i = indices[k];
    vstore3(vload3(i, points) + (float3)(x, y, z), i, points);
}
)CL";

class OffsetFunction : public StackerFunction {
  public:
    explicit OffsetFunction(const MVector &offset) : offset_(offset) {}
    void deform(StackerContext &ctx) const override
    {
        MPointArray &pts = ctx.points();
        for (unsigned i : ctx.indices())
            pts[i] += offset_;
    }

    bool supportsGPU() const override { return true; }
    bool deformGPU(StackerGPUContext &ctx) const override
    {
        cl_kernel k = ctx.kernel(kOffsetSource, "stacker_offset");
        const cl_mem points = ctx.points(), indices = ctx.indices();
        const cl_uint count = ctx.numIndices();
        const cl_float x = static_cast<float>(offset_.x), y = static_cast<float>(offset_.y),
                       z = static_cast<float>(offset_.z);
        return k && ctx.setArgs(k, points, indices, count, x, y, z) && ctx.run(k, count);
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
