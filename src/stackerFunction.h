#pragma once

#include "stackerContext.h"

#include <maya/MPxData.h>
#include <maya/MString.h>
#include <maya/MTypeId.h>

#include <atomic>
#include <cstdint>
#include <memory>

namespace stacker {

// A process-wide unique, never-zero id. Give one to immutable data that functions share
// (e.g. skin weights) so the GPU context can keep it on the device: see
// StackerGPUContext::cached().
inline uint64_t newDataId()
{
    static std::atomic<uint64_t> next{1};
    return next++;
}

class StackerGPUContext; // stackerGPUContext.h, only needed by functions that support the GPU

// A deformation, with its parameters baked in at the time its node computed.
// It must be immutable and thread safe: one function object may be shared by several
// stackers (and evaluated concurrently) if a deformer node feeds more than one of them.
class StackerFunction {
  public:
    virtual ~StackerFunction() = default;
    virtual void deform(StackerContext &ctx) const = 0;

    // GPU (OpenCL) support. The stacker only runs on the GPU when every function connected
    // to its stack returns true from supportsGPU(), so a function that says yes must also
    // implement deformGPU() with the same result as deform(). Return false from deformGPU()
    // on an OpenCL error; the stacker then reports a failure to the deformer evaluator.
    virtual bool supportsGPU() const { return false; }
    virtual bool deformGPU(StackerGPUContext &) const { return false; }
};

using StackerFunctionPtr = std::shared_ptr<const StackerFunction>;

// The "deformerFunction" plug data type. It only carries a pointer to the function.
class StackerFunctionData : public MPxData {
  public:
    static const MTypeId id;
    static const MString typeName;
    static void *creator() { return new StackerFunctionData; }

    void copy(const MPxData &src) override
    {
        function = static_cast<const StackerFunctionData &>(src).function;
    }
    MTypeId typeId() const override { return id; }
    MString name() const override { return typeName; }

    StackerFunctionPtr function;
};

} // namespace stacker
