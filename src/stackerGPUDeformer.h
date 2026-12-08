#pragma once

#include <maya/MTypes.h>

#if MAYA_API_VERSION >= 20230000

#include "stackerGPUContext.h"

#include <maya/MGPUDeformerRegistry.h>
#include <maya/MPxGPUStandardDeformer.h>
#include <maya/MString.h>

#include <map>
#include <vector>

namespace stacker {

// GPU override for the `stacker` node, used by Maya's deformer evaluator (GPU override).
//
// A stacker is accepted only when every function connected to its stack supports the GPU
// (StackerFunction::supportsGPU()); otherwise the node, and its chain, stay on the CPU.
// Evaluation mirrors StackerNode::deform: the same layers, tags, weights and blending, with
// each layer's deformGPU() working on a device copy of the points. MPxGPUStandardDeformer
// supplies the stacker's own envelope, painted weights and membership for the final mask.
class StackerGPUDeformer : public MPxGPUStandardDeformer {
  public:
    static const MString registrantId;
    static MGPUDeformerRegistrationInfo *registrationInfo();

    // True if every function connected to the stacker's stack can run on the GPU.
    static bool stackSupportsGPU(MDataBlock &block, MStringArray *messages);

    ~StackerGPUDeformer() override;

    DeformerStatus evaluate(
        MDataBlock &block, const MEvaluationNode &evaluationNode, const MPlug &outputPlug,
        const MPlugArray &inputPlugs, const MGPUDeformerData &inputData,
        MGPUDeformerData &outputData
    ) override;
    void terminate() override;

  private:
    // Per-layer state, kept between evaluations so unchanged data isn't re-uploaded.
    struct LayerCache {
        bool resolved = false;
        bool any = false;
        MString tags;
        std::vector<unsigned> candidates; // tags resolved against the (fixed) topology
        std::vector<unsigned> indices;    // last uploaded
        std::vector<float> blend;         // last uploaded
        GPUBuffer indicesBuffer;
        GPUBuffer blendBuffer;
    };

    void releaseAll();

    StackerGPUContext ctx_;
    Topology topology_;
    GPUBuffer points_;
    GPUBuffer before_;
    std::map<unsigned, LayerCache> layers_;
};

} // namespace stacker

#endif
