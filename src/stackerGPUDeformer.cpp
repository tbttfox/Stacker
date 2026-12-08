#include "stackerGPUDeformer.h"

#if MAYA_API_VERSION >= 20230000

#include "stackerNode.h"
#include "stackerStack.h"

#include <maya/MArrayDataHandle.h>
#include <maya/MEvaluationNode.h>
#include <maya/MItGeometry.h>
#include <maya/MStringArray.h>

#include <numeric>
#include <set>

namespace stacker {

namespace {

const char *kStackSource = R"CL(
// before[k] = points[indices[k]]
__kernel void stacker_gather(
    __global const float *points, __global const uint *indices, __global float *before,
    const uint count)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    vstore3(vload3(indices[k], points), k, before);
}

// Blend a layer's result against the positions it started from.
__kernel void stacker_blend(
    __global float *points, __global const uint *indices, __global const float *before,
    __global const float *blend, const uint count)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    const uint i = indices[k];
    const float3 b = vload3(k, before);
    vstore3(b + (vload3(i, points) - b) * blend[k], i, points);
}

// The stacker's own envelope, painted weights and membership mask the whole stack.
// weights[] is indexed like affectMap[] (by position in the deformed subset).
__kernel void stacker_mask(
    __global float *output, __global const float *rest, __global const float *points,
    __global const uint *affectMap, __global const float *weights, const uint useMap,
    const uint useWeights, const float envelope, const uint count)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    const uint v = useMap ? affectMap[k] : k;
    const float w = envelope * (useWeights ? weights[k] : 1.0f);
    const float3 r = vload3(v, rest);
    vstore3(r + (vload3(v, points) - r) * w, v, output);
}
)CL";

class RegistrationInfo : public MGPUDeformerRegistrationInfo {
  public:
    MPxGPUDeformer *createGPUDeformer() override { return new StackerGPUDeformer; }

    bool validateNodeInGraph(MDataBlock &, const MEvaluationNode &, const MPlug &, MStringArray *)
        override
    {
        return true;
    }

    bool validateNodeValues(
        MDataBlock &block, const MEvaluationNode &, const MPlug &, MStringArray *messages
    ) override
    {
        return StackerGPUDeformer::stackSupportsGPU(block, messages);
    }

    bool isGeometryFilter() const override { return true; }
};

} // namespace

const MString StackerGPUDeformer::registrantId("Stacker");

MGPUDeformerRegistrationInfo *StackerGPUDeformer::registrationInfo()
{
    static RegistrationInfo info;
    return &info;
}

bool StackerGPUDeformer::stackSupportsGPU(MDataBlock &block, MStringArray *messages)
{
    MArrayDataHandle stack = block.inputArrayValue(StackerNode::aStack);
    for (unsigned k = 0, n = stack.elementCount(); k < n; ++k) {
        stack.jumpToArrayElement(k);
        auto *data = dynamic_cast<StackerFunctionData *>(
            stack.inputValue().child(StackerNode::aLayerFunction).asPluginData()
        );
        if (data && data->function && !data->function->supportsGPU()) {
            MOpenCLInfo::appendMessage(
                messages, "stacker: stack[%u] has a function without GPU support.",
                stack.elementIndex()
            );
            return false;
        }
    }
    return true;
}

StackerGPUDeformer::~StackerGPUDeformer() { releaseAll(); }

void StackerGPUDeformer::releaseAll()
{
    ctx_.release();
    layers_.clear();
    points_.reset();
    before_.reset();
    topology_ = Topology();
}

void StackerGPUDeformer::terminate()
{
    releaseAll();
    MPxGPUStandardDeformer::terminate();
}

MPxGPUDeformer::DeformerStatus StackerGPUDeformer::evaluate(
    MDataBlock &block, const MEvaluationNode &evaluationNode, const MPlug &outputPlug,
    const MPlugArray &inputPlugs, const MGPUDeformerData &inputData,
    MGPUDeformerData &outputData
)
{
    MAutoCLEvent sync;
    DeformerStatus ds = prepareEvaluation(
        block, evaluationNode, outputPlug, inputPlugs, inputData, outputData, sync
    );
    if (ds != kDeformerSuccess)
        return ds;
    if (!prepareAffectMapBuffer() || !prepareWeightsBuffer(evaluationNode))
        return kDeformerFailure;
    // output = input; the mask kernel below then writes the deformed subset.
    if (initializeOutputPositions(sync) != CL_SUCCESS)
        return kDeformerFailure;

    const unsigned numPoints = fullCount();
    const unsigned multiIndex = outputPlug.logicalIndex();
    const unsigned affected = affectCount();
    if (numPoints == 0 || affected == 0)
        return finishEvaluation(sync, outputData);

    std::vector<Layer> layers = readStack(block, outputPlug.node(), multiIndex, numPoints);
    if (layers.empty())
        return finishEvaluation(sync, outputData);

    // Topology, component tags and the world matrix come from the CPU input geometry. Read it
    // with outputValue() so it isn't pulled (that would evaluate the upstream chain on the CPU);
    // the deformer evaluator doesn't allow topology changes, so the stored value is good enough.
    MArrayDataHandle inArray = block.outputArrayValue(StackerNode::input);
    if (!inArray.jumpToElement(multiIndex))
        return kDeformerFailure;
    MDataHandle hIn = inArray.outputValue().child(StackerNode::inputGeom);
    MObject geometry = hIn.data();
    if (geometry.isNull() || MItGeometry(hIn, true).count() != static_cast<int>(numPoints))
        return kDeformerFailure;
    if (!topology_.matches(geometry, numPoints)) {
        topology_.rebuild(geometry, numPoints);
        layers_.clear(); // resolved tags depend on topology
    }

    // Work on a copy of the input so the mask can blend against the untouched rest positions.
    // Maya's GPU positions are packed float3.
    const size_t posBytes = size_t(numPoints) * 3 * sizeof(float);
    cl_mem rest = inputPositions().buffer().get();
    ctx_.beginEvaluation(
        topology_, nullptr, rest, numPoints, hIn.geometryTransformMatrix(), multiIndex, sync
    );
    if (!ctx_.reserve(points_, posBytes) || !ctx_.copy(rest, points_.mem(), posBytes))
        return kDeformerFailure;
    ctx_.points_ = points_.mem();

    cl_kernel gatherK = ctx_.kernel(kStackSource, "stacker_gather");
    cl_kernel blendK = ctx_.kernel(kStackSource, "stacker_blend");
    cl_kernel maskK = ctx_.kernel(kStackSource, "stacker_mask");
    if (!gatherK || !blendK || !maskK)
        return kDeformerFailure;

    std::vector<unsigned> all;
    std::vector<unsigned> indices;
    std::vector<float> blend;
    std::set<unsigned> seen;
    for (const Layer &layer : layers) {
        if (!layer.function->supportsGPU())
            return kDeformerFailure; // stack changed since validation; fall back

        seen.insert(layer.logicalIndex);
        LayerCache &lc = layers_[layer.logicalIndex];
        if (!lc.resolved || lc.tags != layer.tags) {
            if (all.empty()) {
                all.resize(numPoints);
                std::iota(all.begin(), all.end(), 0u);
            }
            lc.any = resolveIndices(hIn, layer.tags, all, lc.candidates);
            lc.tags = layer.tags;
            lc.resolved = true;
        }
        if (!lc.any)
            continue;

        const bool needsBlend = cullLayerPoints(layer, lc.candidates, indices, blend);
        if (indices.empty())
            continue;
        const cl_uint count = static_cast<cl_uint>(indices.size());

        // Weights and envelopes can animate; only upload when they actually changed.
        if (indices != lc.indices) {
            lc.indices.clear();
            if (!ctx_.upload(lc.indicesBuffer, indices.data(), indices.size() * sizeof(unsigned)))
                return kDeformerFailure;
            lc.indices.swap(indices);
        }
        if (needsBlend && blend != lc.blend) {
            lc.blend.clear();
            if (!ctx_.upload(lc.blendBuffer, blend.data(), blend.size() * sizeof(float)))
                return kDeformerFailure;
            lc.blend.swap(blend);
        }

        cl_mem pts = points_.mem(), idx = lc.indicesBuffer.mem();
        if (needsBlend) {
            if (!ctx_.reserve(before_, size_t(count) * 3 * sizeof(float)))
                return kDeformerFailure;
            cl_mem bef = before_.mem();
            if (!ctx_.setArgs(gatherK, pts, idx, bef, count) || !ctx_.run(gatherK, count))
                return kDeformerFailure;
        }

        ctx_.beginLayer(idx, count);
        if (!layer.function->deformGPU(ctx_))
            return kDeformerFailure;

        if (needsBlend) {
            cl_mem bef = before_.mem(), bl = lc.blendBuffer.mem();
            if (!ctx_.setArgs(blendK, pts, idx, bef, bl, count) || !ctx_.run(blendK, count))
                return kDeformerFailure;
        }
    }
    // Forget layers that were removed or disabled.
    for (auto it = layers_.begin(); it != layers_.end();)
        it = seen.count(it->first) ? std::next(it) : layers_.erase(it);

    cl_mem out = outputPositions().buffer().get(), pts = points_.mem();
    cl_mem affectMap = isIdentityMap() ? nullptr : affectMapBuffer().buffer().get();
    cl_mem weights = hasEnvelopeWeights() ? weightsBuffer().buffer().get() : nullptr;
    const cl_uint useMap = affectMap ? 1 : 0, useWeights = weights ? 1 : 0;
    const cl_float env = envelope();
    const cl_uint count = affected;
    if (!ctx_.setArgs(maskK, out, rest, pts, affectMap, weights, useMap, useWeights, env, count) ||
        !ctx_.run(maskK, count))
        return kDeformerFailure;

    MAutoCLEvent done = ctx_.event_;
    return finishEvaluation(done, outputData);
}

} // namespace stacker

#endif
