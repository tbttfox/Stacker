#include "deformers.h"

#include <maya/MFnNumericAttribute.h>

#include <vector>

namespace stacker {

namespace {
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
