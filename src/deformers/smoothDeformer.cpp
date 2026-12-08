#include "deformers.h"
#include "../stackerGPUContext.h"

#include <maya/MFnNumericAttribute.h>

#include <vector>

namespace stacker {

namespace {

const char *kSmoothSource = R"CL(
// next[k] = one smoothing step of points[indices[k]], reading only the current positions.
__kernel void stacker_smoothStep(
    __global const float *points, __global const uint *indices,
    __global const uint *neighborOffsets, __global const uint *neighborIds,
    __global float *next, const uint count, const float strength)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    const uint i = indices[k];
    const float3 p = vload3(i, points);
    const uint start = neighborOffsets[i], end = neighborOffsets[i + 1];
    if (start == end) {
        vstore3(p, k, next);
        return;
    }
    float3 sum = (float3)(0.0f);
    for (uint n = start; n < end; ++n)
        sum += vload3(neighborIds[n], points);
    const float3 avg = sum / (float)(end - start);
    vstore3(p + (avg - p) * strength, k, next);
}

__kernel void stacker_smoothScatter(
    __global float *points, __global const uint *indices, __global const float *next,
    const uint count)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    vstore3(vload3(k, next), indices[k], points);
}
)CL";

class SmoothFunction : public StackerFunction {
  public:
    SmoothFunction(int iterations, double strength) : iterations_(iterations), strength_(strength)
    {
    }
    void deform(StackerContext &ctx) const override
    {
        if (!ctx.isMesh() || iterations_ <= 0 || strength_ == 0.0)
            return;
        MPointArray &pts = ctx.points();
        const std::vector<unsigned> &idx = ctx.indices();
        std::vector<MPoint> next(idx.size());
        for (int it = 0; it < iterations_; ++it) {
            for (size_t k = 0; k < idx.size(); ++k) {
                const MPoint &p = pts[idx[k]];
                IndexRange nbrs = ctx.neighbors(idx[k]);
                if (nbrs.size() == 0) {
                    next[k] = p;
                    continue;
                }
                MVector sum(0.0, 0.0, 0.0);
                for (unsigned n : nbrs)
                    sum += MVector(pts[n]);
                MPoint avg = sum / static_cast<double>(nbrs.size());
                next[k] = p + (avg - p) * strength_;
            }
            for (size_t k = 0; k < idx.size(); ++k)
                pts[idx[k]] = next[k];
        }
    }

    bool supportsGPU() const override { return true; }
    bool deformGPU(StackerGPUContext &ctx) const override
    {
        if (!ctx.isMesh() || iterations_ <= 0 || strength_ == 0.0)
            return true;
        cl_kernel stepK = ctx.kernel(kSmoothSource, "stacker_smoothStep");
        cl_kernel scatterK = ctx.kernel(kSmoothSource, "stacker_smoothScatter");
        const cl_uint count = ctx.numIndices();
        const cl_mem points = ctx.points(), indices = ctx.indices();
        const cl_mem offsets = ctx.neighborOffsets(), ids = ctx.neighborIds();
        const cl_mem next = ctx.scratch(0, size_t(count) * 3 * sizeof(float));
        const cl_float strength = static_cast<float>(strength_);
        if (!stepK || !scatterK || !offsets || !ids || !next ||
            !ctx.setArgs(stepK, points, indices, offsets, ids, next, count, strength) ||
            !ctx.setArgs(scatterK, points, indices, next, count))
            return false;
        for (int it = 0; it < iterations_; ++it)
            if (!ctx.run(stepK, count) || !ctx.run(scatterK, count))
                return false;
        return true;
    }

  private:
    int iterations_;
    double strength_;
};
} // namespace

const MTypeId SmoothDeformer::id(0x0007F714);
const char *SmoothDeformer::typeName = "stackerSmooth";
MObject SmoothDeformer::aIterations;
MObject SmoothDeformer::aStrength;

MStatus SmoothDeformer::initialize()
{
    MStatus status = inheritAttributesFrom(StackerDeformerNode::typeName);
    CHECK_MSTATUS_AND_RETURN_IT(status);

    MFnNumericAttribute nAttr;
    aIterations = nAttr.create("iterations", "itr", MFnNumericData::kInt, 5);
    nAttr.setKeyable(true);
    nAttr.setMin(0);
    nAttr.setSoftMax(50);
    aStrength = nAttr.create("strength", "str", MFnNumericData::kDouble, 0.5);
    nAttr.setKeyable(true);
    nAttr.setMin(0.0);
    nAttr.setMax(1.0);
    addAttribute(aIterations);
    addAttribute(aStrength);
    attributeAffects(aIterations, outFunction);
    return attributeAffects(aStrength, outFunction);
}

StackerFunctionPtr SmoothDeformer::createFunction(MDataBlock &block)
{
    return std::make_shared<SmoothFunction>(
        block.inputValue(aIterations).asInt(), block.inputValue(aStrength).asDouble()
    );
}

} // namespace stacker
