#pragma once

#include "stackerContext.h"

#include <maya/MOpenCLAutoPtr.h>
#include <maya/MOpenCLBuffer.h>
#include <maya/MOpenCLInfo.h>

#include <map>
#include <string>
#include <utility>

namespace stacker {

// Device memory that remembers how big it is.
struct GPUBuffer {
    // Move-only. Spelled out because MOpenCLBuffer's (private) copy constructor takes a
    // non-const reference, which would otherwise break std::map/std::pair of this type.
    GPUBuffer() = default;
    GPUBuffer(const GPUBuffer &) = delete;
    GPUBuffer &operator=(const GPUBuffer &) = delete;
    GPUBuffer(GPUBuffer &&) = default;
    GPUBuffer &operator=(GPUBuffer &&) = default;

    MOpenCLBuffer buffer;
    size_t bytes = 0;
    cl_mem mem() { return buffer.buffer().get(); }
    void reset()
    {
        buffer.reset();
        bytes = 0;
    }
};

// What a function sees while it runs on the GPU: the OpenCL counterpart of StackerContext.
// One context lives as long as the stacker's GPU override, so compiled kernels, scratch
// memory and uploaded topology are kept between evaluations.
//
// Rules for a function (same as on the CPU):
//  * Only write points() for the point ids in indices(). The stacker blends them against the
//    pre-layer positions with the layer's weights/envelope.
//  * Positions are in the geometry's local (object) space.
//  * Enqueue work with run() (or copy()) only: it orders each kernel after everything enqueued
//    before it, which is what keeps the layers of the stack in sequence.
//
// Buffers: positions and normals are packed float3 (`__global float *`, use vload3/vstore3);
// indices and topology arrays are `__global const uint *` (faceConnects is int).
// Kernel arguments passed through setArgs() must be cl_mem, cl_uint, cl_int or cl_float.
class StackerGPUContext {
  public:
    StackerGPUContext() = default;
    ~StackerGPUContext() { release(); }
    StackerGPUContext(const StackerGPUContext &) = delete;
    StackerGPUContext &operator=(const StackerGPUContext &) = delete;

    // ----- OpenCL helpers -----
    static cl_context clContext() { return MOpenCLInfo::getOpenCLContext(); }
    static cl_command_queue queue() { return MOpenCLInfo::getMayaDefaultOpenCLCommandQueue(); }

    // The kernel `kernelName` compiled from `source`. Compiled once and cached; `source` must
    // have static storage (a string literal) because its address is part of the cache key.
    // Returns nullptr if it fails to compile.
    cl_kernel kernel(const char *source, const char *kernelName);

    template <typename... Args> bool setArgs(cl_kernel kernel, const Args &...args)
    {
        cl_uint index = 0;
        cl_int err = CL_SUCCESS;
        ((err |= clSetKernelArg(kernel, index++, sizeof(Args), &args)), ...);
        return check(err);
    }

    // Enqueue `kernel` over `count` work items, after everything enqueued before it.
    bool run(cl_kernel kernel, size_t count);
    // Copy `bytes` from `src` to `dst`, after everything enqueued before it.
    bool copy(cl_mem src, cl_mem dst, size_t bytes);

    // Device memory for this call only (e.g. ping-pong buffers), at least `bytes` long. If
    // `data` is given it is uploaded first. Contents are not kept between calls.
    cl_mem scratch(unsigned slot, size_t bytes, const void *data = nullptr);

    // Device memory for immutable data that outlives a call (e.g. skin weights). `id` names
    // the data (use newDataId() when you build it) and `slot` picks one of its arrays. `data`
    // is only uploaded the first time a (id, slot) is seen; later calls return the same buffer.
    // A buffer is freed once an evaluation goes by without it being asked for.
    cl_mem cached(uint64_t id, unsigned slot, const void *data, size_t bytes);

    // ----- Data -----
    unsigned numPoints() const { return numPoints_; }
    // Current positions of every point (the output of the previous layer). Read/write.
    cl_mem points() const { return points_; }
    // Positions entering the stack, before any layer ran.
    cl_mem restPoints() const { return rest_; }
    // Point ids this layer should deform (component tags resolved, zero weights removed).
    cl_mem indices() const { return indices_; }
    unsigned numIndices() const { return numIndices_; }

    const MMatrix &worldMatrix() const { return world_; }
    unsigned multiIndex() const { return multiIndex_; }

    // ----- Topology (uploaded once and kept until it changes) -----
    bool isMesh() const { return topo_ && topo_->isMesh; }
    uint64_t topologyVersion() const { return topo_ ? topo_->version : 0; }
    const Topology &topology() const { return *topo_; }
    // Neighbour lists in CSR form: the neighbours of v are
    // neighborIds[neighborOffsets[v] .. neighborOffsets[v + 1]). nullptr for non-mesh or on error.
    cl_mem neighborOffsets();
    cl_mem neighborIds();
    // Area-weighted vertex normals of the positions at the start of this layer, for every
    // point. Computed at most once per layer. nullptr for non-mesh geometry or on error.
    cl_mem normals();

  private:
    friend class StackerGPUDeformer;

    bool check(cl_int err);
    bool reserve(GPUBuffer &buf, size_t bytes);
    bool upload(GPUBuffer &buf, const void *data, size_t bytes);
    bool uploadNeighbors();
    bool uploadVertexFaces();

    // Called by the stacker.
    void beginEvaluation(
        Topology &topology, cl_mem points, cl_mem rest, unsigned numPoints,
        const MMatrix &worldMatrix, unsigned multiIndex, const MAutoCLEvent &ready
    );
    void beginLayer(cl_mem indices, unsigned numIndices)
    {
        indices_ = indices;
        numIndices_ = numIndices;
        normalsValid_ = false;
    }
    void release();

    // The last enqueued operation. Everything new waits on it.
    MAutoCLEvent event_;

    Topology *topo_ = nullptr;
    cl_mem points_ = nullptr;
    cl_mem rest_ = nullptr;
    cl_mem indices_ = nullptr;
    unsigned numPoints_ = 0;
    unsigned numIndices_ = 0;
    MMatrix world_;
    unsigned multiIndex_ = 0;

    std::map<std::pair<const void *, std::string>, MAutoCLKernel> kernels_;
    std::map<unsigned, GPUBuffer> scratch_;

    struct CachedBuffer {
        GPUBuffer buffer;
        uint64_t lastUsed = 0;
    };
    std::map<std::pair<uint64_t, unsigned>, CachedBuffer> cached_;
    uint64_t evaluation_ = 0;

    uint64_t neighborsVersion_ = 0;
    GPUBuffer neighborOffsets_, neighborIds_;
    uint64_t vertexFacesVersion_ = 0;
    GPUBuffer faceOffsets_, faceConnects_, vertexFaceOffsets_, vertexFaceIds_;
    bool normalsValid_ = false;
    GPUBuffer faceNormals_, normals_;
};

} // namespace stacker
