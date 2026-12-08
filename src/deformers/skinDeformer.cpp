#include "../stackerGPUContext.h"
#include "deformers.h"

#include <maya/MArrayDataHandle.h>
#include <maya/MFnCompoundAttribute.h>
#include <maya/MFnMatrixAttribute.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MGlobal.h>
#include <maya/MMatrix.h>

#include <algorithm>
#include <tuple>
#include <vector>

namespace stacker {

// Influence weights in CSR form: the influences of vertex v are
// joints/weights[offsets[v] .. offsets[v + 1]). Vertices past the end have none.
// Immutable once built; shared by every function made while the weights stay the same.
struct SkinWeights {
    uint64_t id = newDataId(); // keys the GPU copy
    std::vector<unsigned> offsets{0};
    std::vector<unsigned> joints;
    std::vector<float> weights;
    unsigned numJoints = 0; // max joint index + 1
    unsigned numVertices() const { return static_cast<unsigned>(offsets.size() - 1); }
};

namespace {

const char *kSkinSource = R"CL(
// Linear blend skinning, with the unweighted remainder (1 - sum of weights) left where it was.
// Matrices are 3 float4 rows per influence: x' = dot(row0, (p, 1)) and so on.
__kernel void stacker_skin(
    __global float *points, __global const uint *indices, const uint count,
    __global const uint *offsets, __global const uint *joints, __global const float *weights,
    __global const float4 *matrices, const uint numVertices)
{
    const uint k = get_global_id(0);
    if (k >= count)
        return;
    const uint i = indices[k];
    if (i >= numVertices)
        return;
    const uint start = offsets[i], end = offsets[i + 1];
    if (start == end)
        return;
    const float3 p = vload3(i, points);
    const float4 p1 = (float4)(p, 1.0f);
    float3 delta = (float3)(0.0f);
    for (uint n = start; n < end; ++n) {
        __global const float4 *m = matrices + 3 * joints[n];
        const float3 q = (float3)(dot(m[0], p1), dot(m[1], p1), dot(m[2], p1));
        delta = fma((float3)(weights[n]), q - p, delta);
    }
    vstore3(p + delta, i, points);
}
)CL";

class SkinFunction : public StackerFunction {
  public:
    SkinFunction(std::shared_ptr<const SkinWeights> weights, std::vector<MMatrix> matrices)
        : weights_(std::move(weights)), matrices_(std::move(matrices))
    {
        // Rows of the transposed matrix, so the kernel transforms a point with 3 dot products.
        rows_.reserve(matrices_.size() * 12);
        for (const MMatrix &m : matrices_)
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 4; ++r)
                    rows_.push_back(static_cast<float>(m(r, c)));
    }

    void deform(StackerContext &ctx) const override
    {
        const SkinWeights &w = *weights_;
        const unsigned numVertices = w.numVertices();
        MPointArray &pts = ctx.points();
        for (unsigned i : ctx.indices()) {
            if (i >= numVertices)
                continue;
            const unsigned start = w.offsets[i], end = w.offsets[i + 1];
            if (start == end)
                continue;
            MPoint &p = pts[i];
            double dx = 0.0, dy = 0.0, dz = 0.0;
            for (unsigned n = start; n < end; ++n) {
                const MMatrix &m = matrices_[w.joints[n]];
                const double wt = w.weights[n];
                dx += wt * (p.x * m(0, 0) + p.y * m(1, 0) + p.z * m(2, 0) + m(3, 0) - p.x);
                dy += wt * (p.x * m(0, 1) + p.y * m(1, 1) + p.z * m(2, 1) + m(3, 1) - p.y);
                dz += wt * (p.x * m(0, 2) + p.y * m(1, 2) + p.z * m(2, 2) + m(3, 2) - p.z);
            }
            p.x += dx;
            p.y += dy;
            p.z += dz;
        }
    }

    bool supportsGPU() const override { return true; }
    bool deformGPU(StackerGPUContext &ctx) const override
    {
        const SkinWeights &w = *weights_;
        const cl_uint numVertices = w.numVertices();
        if (numVertices == 0 || w.joints.empty())
            return true;
        cl_kernel k = ctx.kernel(kSkinSource, "stacker_skin");
        // Weights stay on the device until they change; matrices are uploaded every call.
        const cl_mem offsets =
            ctx.cached(w.id, 0, w.offsets.data(), w.offsets.size() * sizeof(unsigned));
        const cl_mem joints =
            ctx.cached(w.id, 1, w.joints.data(), w.joints.size() * sizeof(unsigned));
        const cl_mem weights =
            ctx.cached(w.id, 2, w.weights.data(), w.weights.size() * sizeof(float));
        const cl_mem matrices = ctx.scratch(0, rows_.size() * sizeof(float), rows_.data());
        const cl_mem points = ctx.points(), indices = ctx.indices();
        const cl_uint count = ctx.numIndices();
        return k && offsets && joints && weights && matrices &&
               ctx.setArgs(
                   k, points, indices, count, offsets, joints, weights, matrices, numVertices
               ) &&
               ctx.run(k, count);
    }

  private:
    std::shared_ptr<const SkinWeights> weights_;
    std::vector<MMatrix> matrices_; // per joint index: bind pose -> posed, in mesh local space
    std::vector<float> rows_;       // the same, packed for the GPU
};

std::shared_ptr<const SkinWeights> readWeights(MDataBlock &block)
{
    // (vertex, joint, weight), then a counting sort by vertex.
    std::vector<std::tuple<unsigned, unsigned, float>> entries;
    unsigned numVertices = 0, numJoints = 0;
    MArrayDataHandle list = block.inputArrayValue(SkinDeformer::aWeightList);
    for (unsigned k = 0, n = list.elementCount(); k < n; ++k) {
        list.jumpToArrayElement(k);
        const unsigned v = list.elementIndex();
        MArrayDataHandle ws(list.inputValue().child(SkinDeformer::aWeights));
        for (unsigned m = 0, nm = ws.elementCount(); m < nm; ++m) {
            ws.jumpToArrayElement(m);
            const float wt = ws.inputValue().asFloat();
            if (wt == 0.f)
                continue;
            const unsigned j = ws.elementIndex();
            entries.emplace_back(v, j, wt);
            numVertices = std::max(numVertices, v + 1);
            numJoints = std::max(numJoints, j + 1);
        }
    }

    auto result = std::make_shared<SkinWeights>();
    SkinWeights &w = *result;
    w.numJoints = numJoints;
    w.offsets.assign(numVertices + 1, 0);
    for (const auto &e : entries)
        ++w.offsets[std::get<0>(e) + 1];
    for (unsigned v = 0; v < numVertices; ++v)
        w.offsets[v + 1] += w.offsets[v];
    w.joints.resize(entries.size());
    w.weights.resize(entries.size());
    std::vector<unsigned> fill(w.offsets.begin(), w.offsets.end() - 1);
    for (const auto &e : entries) {
        const unsigned slot = fill[std::get<0>(e)]++;
        w.joints[slot] = std::get<1>(e);
        w.weights[slot] = std::get<2>(e);
    }
    return result;
}

} // namespace

const MTypeId SkinDeformer::id(0x0007F715);
const char *SkinDeformer::typeName = "stackerSkin";
MObject SkinDeformer::aHierarchy;
MObject SkinDeformer::aLocalMatrix;
MObject SkinDeformer::aOffsetParentMatrix;
MObject SkinDeformer::aParentIndex;
MObject SkinDeformer::aBindPreMatrix;
MObject SkinDeformer::aGeomIndex;
MObject SkinDeformer::aWeightList;
MObject SkinDeformer::aWeights;
MObject SkinDeformer::aWeightsVersion;

MStatus SkinDeformer::initialize()
{
    MStatus status = inheritAttributesFrom(StackerDeformerNode::typeName);
    CHECK_MSTATUS_AND_RETURN_IT(status);

    MFnMatrixAttribute mAttr;
    MFnNumericAttribute nAttr;
    MFnCompoundAttribute cAttr;

    aLocalMatrix = mAttr.create("localMatrix", "lm");
    aOffsetParentMatrix = mAttr.create("offsetParentMatrix", "opm");
    aParentIndex = nAttr.create("parentIndex", "pid", MFnNumericData::kInt, -1);
    nAttr.setMin(-1);
    aBindPreMatrix = mAttr.create("bindPreMatrix", "bpm");

    aHierarchy = cAttr.create("hierarchy", "hi");
    cAttr.addChild(aLocalMatrix);
    cAttr.addChild(aOffsetParentMatrix);
    cAttr.addChild(aParentIndex);
    cAttr.addChild(aBindPreMatrix);
    cAttr.setArray(true);
    cAttr.setUsesArrayDataBuilder(true);

    aGeomIndex = nAttr.create("geomIndex", "gi", MFnNumericData::kInt, -1);
    nAttr.setMin(-1);

    aWeights = nAttr.create("weights", "w", MFnNumericData::kFloat, 0.0);
    nAttr.setArray(true);
    nAttr.setUsesArrayDataBuilder(true);
    aWeightList = cAttr.create("weightList", "wl");
    cAttr.addChild(aWeights);
    cAttr.setArray(true);
    cAttr.setUsesArrayDataBuilder(true);

    aWeightsVersion = nAttr.create("weightsVersion", "wv", MFnNumericData::kInt, 0);
    nAttr.setWritable(false);
    nAttr.setStorable(false);
    nAttr.setHidden(true);

    for (MObject *a : {&aHierarchy, &aGeomIndex, &aWeightList, &aWeightsVersion}) {
        status = addAttribute(*a);
        CHECK_MSTATUS_AND_RETURN_IT(status);
    }

    // attributeAffects isn't transitive: the weights must dirty outFunction directly too.
    attributeAffects(aWeightList, aWeightsVersion);
    attributeAffects(aWeights, aWeightsVersion);
    for (MObject *a :
         {&aHierarchy, &aLocalMatrix, &aOffsetParentMatrix, &aParentIndex, &aBindPreMatrix,
          &aGeomIndex, &aWeightList, &aWeights}) {
        status = attributeAffects(*a, outFunction);
        CHECK_MSTATUS_AND_RETURN_IT(status);
    }
    return MS::kSuccess;
}

MStatus SkinDeformer::compute(const MPlug &plug, MDataBlock &block)
{
    if (plug != aWeightsVersion)
        return StackerDeformerNode::compute(plug, block);
    weights_ = readWeights(block);
    MDataHandle h = block.outputValue(aWeightsVersion);
    h.setInt(static_cast<int>(weights_->id));
    h.setClean();
    return MS::kSuccess;
}

StackerFunctionPtr SkinDeformer::createFunction(MDataBlock &block)
{
    block.inputValue(aWeightsVersion); // recomputes weights_ only if the weights changed
    if (!weights_)
        weights_ = readWeights(block);

    // Hierarchy, dense by logical index.
    std::vector<MMatrix> local, bindPre;
    std::vector<int> parent;
    MArrayDataHandle hier = block.inputArrayValue(aHierarchy);
    for (unsigned k = 0, n = hier.elementCount(); k < n; ++k) {
        hier.jumpToArrayElement(k);
        const unsigned i = hier.elementIndex();
        if (i >= local.size()) {
            local.resize(i + 1);
            bindPre.resize(i + 1);
            parent.resize(i + 1, -1);
        }
        MDataHandle h = hier.inputValue();
        local[i] = h.child(aLocalMatrix).asMatrix() * h.child(aOffsetParentMatrix).asMatrix();
        bindPre[i] = h.child(aBindPreMatrix).asMatrix();
        parent[i] = h.child(aParentIndex).asInt();
    }

    // Matrices relative to the skin space: rel[i] = local[i] * rel[parent[i]].
    const int count = static_cast<int>(local.size());
    std::vector<MMatrix> rel(local.size());
    std::vector<char> state(local.size(), 0); // 0 = todo, 1 = in progress, 2 = done
    bool cycle = false;
    std::vector<int> chain;
    for (int start = 0; start < count; ++start) {
        // Walk up to the first finished ancestor (or the skin space), then compose down.
        chain.clear();
        int i = start;
        while (i >= 0 && i < count && state[i] != 2) {
            if (state[i] == 1) {
                cycle = true; // treat the node that closes the loop as a child of the space
                break;
            }
            state[i] = 1;
            chain.push_back(i);
            i = parent[i];
        }
        MMatrix above = (i >= 0 && i < count && state[i] == 2) ? rel[i] : MMatrix();
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            rel[*it] = local[*it] * above;
            above = rel[*it];
            state[*it] = 2;
        }
    }
    if (cycle)
        MGlobal::displayWarning("stackerSkin: hierarchy.parentIndex has a cycle.");

    const int geom = block.inputValue(aGeomIndex).asInt();
    const MMatrix meshInverse = (geom >= 0 && geom < count) ? rel[geom].inverse() : MMatrix();

    // Bind pose -> posed, in mesh local space, per influence. Weighted indices without a
    // hierarchy entry get the identity (they don't move).
    std::vector<MMatrix> matrices(std::max<size_t>(local.size(), weights_->numJoints));
    for (int i = 0; i < count; ++i)
        matrices[i] = bindPre[i] * rel[i] * meshInverse;

    return std::make_shared<SkinFunction>(weights_, std::move(matrices));
}

} // namespace stacker
