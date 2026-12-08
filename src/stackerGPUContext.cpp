#include "stackerGPUContext.h"

#include <algorithm>

namespace stacker {

namespace {

const char *kNormalsSource = R"CL(
// Newell's method per face, like StackerContext::normals(): magnitude ~ 2 * area.
__kernel void stacker_faceNormals(
    __global const float *points, __global const uint *faceOffsets,
    __global const int *faceConnects, __global float *faceNormals, const uint numFaces)
{
    const uint f = get_global_id(0);
    if (f >= numFaces)
        return;
    const uint start = faceOffsets[f];
    const uint count = faceOffsets[f + 1] - start;
    float3 n = (float3)(0.0f);
    for (uint k = 0; k < count; ++k) {
        const float3 a = vload3(faceConnects[start + k], points);
        const float3 b = vload3(faceConnects[start + (k + 1) % count], points);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    vstore3(n, f, faceNormals);
}

__kernel void stacker_vertexNormals(
    __global const float *faceNormals, __global const uint *vertexFaceOffsets,
    __global const uint *vertexFaceIds, __global float *normals, const uint numPoints)
{
    const uint v = get_global_id(0);
    if (v >= numPoints)
        return;
    float3 n = (float3)(0.0f);
    for (uint k = vertexFaceOffsets[v]; k < vertexFaceOffsets[v + 1]; ++k)
        n += vload3(vertexFaceIds[k], faceNormals);
    const float len = length(n);
    vstore3(len > 1e-12f ? n / len : n, v, normals);
}
)CL";

} // namespace

bool StackerGPUContext::check(cl_int err)
{
    if (err == CL_SUCCESS)
        return true;
    MOpenCLInfo::checkCLErrorStatus(err);
    return false;
}

cl_kernel StackerGPUContext::kernel(const char *source, const char *kernelName)
{
    auto key = std::make_pair(static_cast<const void *>(source), std::string(kernelName));
    auto it = kernels_.find(key);
    if (it == kernels_.end()) {
        // Failures are cached too, so a broken kernel isn't recompiled every frame.
        MAutoCLKernel k = MOpenCLInfo::getOpenCLKernelFromString(source, kernelName, kernelName);
        it = kernels_.emplace(std::move(key), std::move(k)).first;
    }
    return it->second.get();
}

bool StackerGPUContext::run(cl_kernel kernel, size_t count)
{
    if (!kernel)
        return false;
    if (count == 0)
        return true;
    cl_event wait = event_.get();
    MAutoCLEvent done;
    cl_int err = clEnqueueNDRangeKernel(
        queue(), kernel, 1, nullptr, &count, nullptr, wait ? 1 : 0, wait ? &wait : nullptr,
        done.getReferenceForAssignment()
    );
    if (!check(err))
        return false;
    event_ = done;
    return true;
}

bool StackerGPUContext::copy(cl_mem src, cl_mem dst, size_t bytes)
{
    if (!src || !dst)
        return false;
    if (bytes == 0)
        return true;
    cl_event wait = event_.get();
    MAutoCLEvent done;
    cl_int err = clEnqueueCopyBuffer(
        queue(), src, dst, 0, 0, bytes, wait ? 1 : 0, wait ? &wait : nullptr,
        done.getReferenceForAssignment()
    );
    if (!check(err))
        return false;
    event_ = done;
    return true;
}

bool StackerGPUContext::reserve(GPUBuffer &buf, size_t bytes)
{
    bytes = std::max<size_t>(bytes, 4 * sizeof(float)); // OpenCL buffers can't be empty
    if (buf.bytes >= bytes)
        return true;
    cl_int err = CL_SUCCESS;
    buf.buffer = MOpenCLBuffer(clContext(), CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (!check(err) || buf.buffer.buffer().isNull()) {
        buf.reset();
        return false;
    }
    buf.bytes = bytes;
    return true;
}

bool StackerGPUContext::upload(GPUBuffer &buf, const void *data, size_t bytes)
{
    if (!reserve(buf, bytes))
        return false;
    if (bytes == 0)
        return true;
    // Blocking, and after everything already enqueued, so nothing in flight still reads the
    // old contents and the data is in place before anything enqueued later runs.
    cl_event wait = event_.get();
    return check(buf.buffer.uploadDataToGPU(
        queue(), CL_TRUE, 0, bytes, const_cast<void *>(data), wait ? 1 : 0,
        wait ? &wait : nullptr
    ));
}

cl_mem StackerGPUContext::scratch(unsigned slot, size_t bytes, const void *data)
{
    GPUBuffer &buf = scratch_[slot];
    const bool ok = data ? upload(buf, data, bytes) : reserve(buf, bytes);
    return ok ? buf.mem() : nullptr;
}

cl_mem StackerGPUContext::cached(uint64_t id, unsigned slot, const void *data, size_t bytes)
{
    const auto key = std::make_pair(id, slot);
    auto it = cached_.find(key);
    if (it == cached_.end()) {
        it = cached_.emplace(key, CachedBuffer()).first;
        if (!upload(it->second.buffer, data, bytes)) {
            cached_.erase(it);
            return nullptr;
        }
    }
    it->second.lastUsed = evaluation_;
    return it->second.buffer.mem();
}

bool StackerGPUContext::uploadNeighbors()
{
    if (!isMesh())
        return false;
    if (neighborsVersion_ == topo_->version)
        return true;
    if (!topo_->neighborsBuilt)
        topo_->buildNeighbors();
    const auto &offsets = topo_->neighborOffsets;
    const auto &ids = topo_->neighborIds;
    if (!upload(neighborOffsets_, offsets.data(), offsets.size() * sizeof(unsigned)) ||
        !upload(neighborIds_, ids.data(), ids.size() * sizeof(unsigned)))
        return false;
    neighborsVersion_ = topo_->version;
    return true;
}

cl_mem StackerGPUContext::neighborOffsets()
{
    return uploadNeighbors() ? neighborOffsets_.mem() : nullptr;
}

cl_mem StackerGPUContext::neighborIds() { return uploadNeighbors() ? neighborIds_.mem() : nullptr; }

bool StackerGPUContext::uploadVertexFaces()
{
    if (!isMesh())
        return false;
    if (vertexFacesVersion_ == topo_->version)
        return true;
    if (!topo_->vertexFacesBuilt)
        topo_->buildVertexFaces();
    const Topology &t = *topo_;
    if (!upload(faceOffsets_, t.faceOffsets.data(), t.faceOffsets.size() * sizeof(unsigned)) ||
        !upload(faceConnects_, t.faceConnects.data(), t.faceConnects.size() * sizeof(int)) ||
        !upload(
            vertexFaceOffsets_, t.vertexFaceOffsets.data(),
            t.vertexFaceOffsets.size() * sizeof(unsigned)
        ) ||
        !upload(vertexFaceIds_, t.vertexFaceIds.data(), t.vertexFaceIds.size() * sizeof(unsigned)))
        return false;
    vertexFacesVersion_ = t.version;
    return true;
}

cl_mem StackerGPUContext::normals()
{
    if (normalsValid_)
        return normals_.mem();
    if (!uploadVertexFaces())
        return nullptr;

    const cl_uint numFaces = topo_->numFaces;
    const cl_uint numPoints = numPoints_;
    if (!reserve(faceNormals_, numFaces * 3 * sizeof(float)) ||
        !reserve(normals_, numPoints * 3 * sizeof(float)))
        return nullptr;

    cl_kernel faceK = kernel(kNormalsSource, "stacker_faceNormals");
    cl_kernel vertK = kernel(kNormalsSource, "stacker_vertexNormals");
    cl_mem pts = points_, fOff = faceOffsets_.mem(), fCon = faceConnects_.mem(),
           fNrm = faceNormals_.mem(), vfOff = vertexFaceOffsets_.mem(),
           vfIds = vertexFaceIds_.mem(), nrm = normals_.mem();
    if (!faceK || !vertK || !setArgs(faceK, pts, fOff, fCon, fNrm, numFaces) ||
        !run(faceK, numFaces) || !setArgs(vertK, fNrm, vfOff, vfIds, nrm, numPoints) ||
        !run(vertK, numPoints))
        return nullptr;
    normalsValid_ = true;
    return nrm;
}

void StackerGPUContext::beginEvaluation(
    Topology &topology, cl_mem points, cl_mem rest, unsigned numPoints,
    const MMatrix &worldMatrix, unsigned multiIndex, const MAutoCLEvent &ready
)
{
    topo_ = &topology;
    points_ = points;
    rest_ = rest;
    numPoints_ = numPoints;
    world_ = worldMatrix;
    multiIndex_ = multiIndex;
    event_ = ready;
    beginLayer(nullptr, 0);

    // Drop cached data nothing asked for during the previous evaluation (e.g. weights that
    // were replaced, or a layer that was removed).
    ++evaluation_;
    for (auto it = cached_.begin(); it != cached_.end();)
        it = it->second.lastUsed + 1 < evaluation_ ? cached_.erase(it) : std::next(it);
}

void StackerGPUContext::release()
{
    for (auto &entry : kernels_)
        if (!entry.second.isNull())
            MOpenCLInfo::releaseOpenCLKernel(entry.second);
    kernels_.clear();
    scratch_.clear();
    cached_.clear();
    for (GPUBuffer *b : {&neighborOffsets_, &neighborIds_, &faceOffsets_, &faceConnects_,
                         &vertexFaceOffsets_, &vertexFaceIds_, &faceNormals_, &normals_})
        b->reset();
    neighborsVersion_ = vertexFacesVersion_ = 0;
    normalsValid_ = false;
    event_.reset();
    topo_ = nullptr;
    points_ = rest_ = indices_ = nullptr;
}

} // namespace stacker
