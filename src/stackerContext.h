#pragma once

#include <maya/MMatrix.h>
#include <maya/MObject.h>
#include <maya/MPointArray.h>
#include <maya/MVector.h>

#include <cstdint>
#include <vector>

namespace stacker {

// Connectivity of the geometry being deformed. The stacker builds this once and keeps it
// until the input topology changes, so every layer in the stack (and every evaluation)
// shares it for free. That is the main payoff of a stack: topology is fixed along it.
struct Topology {
    bool isMesh = false;
    unsigned numPoints = 0;
    unsigned numFaces = 0;
    unsigned numFaceVerts = 0;
    // Bumped every time the topology is rebuilt. Functions can key their own caches on it.
    uint64_t version = 0;

    std::vector<int> faceCounts;   // mesh only
    std::vector<int> faceConnects; // mesh only

    // Vertex neighbours in CSR form, built lazily on first request.
    bool neighborsBuilt = false;
    std::vector<unsigned> neighborOffsets; // size numPoints + 1
    std::vector<unsigned> neighborIds;

    // Faces around each vertex in CSR form (one entry per face-vertex), plus the start of
    // each face in faceConnects. Built lazily; the GPU path uses them for normals.
    bool vertexFacesBuilt = false;
    std::vector<unsigned> faceOffsets;       // size numFaces + 1
    std::vector<unsigned> vertexFaceOffsets; // size numPoints + 1
    std::vector<unsigned> vertexFaceIds;

    // Cheap check (counts only) that `geometry` still has this topology.
    bool matches(const MObject &geometry, unsigned numPoints) const;
    // Rebuild from `geometry`, dropping every lazy cache and bumping the version.
    void rebuild(const MObject &geometry, unsigned numPoints);
    void buildNeighbors();
    void buildVertexFaces();
};

struct IndexRange {
    const unsigned *first = nullptr;
    const unsigned *last = nullptr;
    const unsigned *begin() const { return first; }
    const unsigned *end() const { return last; }
    size_t size() const { return static_cast<size_t>(last - first); }
};

// Everything a deformer function sees while it runs. One context is created per stacker
// evaluation and reused for every layer.
//
// Rules for a function:
//  * Only write points()[i] for i in indices(). The stacker blends those against the
//    pre-layer positions using the layer's weights/envelope, so functions never deal with
//    weights themselves.
//  * Positions are in the geometry's local (object) space; worldMatrix() is available.
class StackerContext {
  public:
    StackerContext(
        MPointArray &points, const MPointArray &restPoints, Topology &topology,
        const MMatrix &worldMatrix, unsigned multiIndex
    )
        : points_(points), rest_(restPoints), topo_(topology), world_(worldMatrix),
          multiIndex_(multiIndex)
    {
    }

    // Current positions of every point of the geometry (the output of the previous layer).
    MPointArray &points() { return points_; }
    const MPointArray &points() const { return points_; }
    // Positions entering the stack, before any layer ran.
    const MPointArray &restPoints() const { return rest_; }
    // Point indices this layer should deform (component tags resolved, zero weights removed).
    const std::vector<unsigned> &indices() const { return *indices_; }

    const MMatrix &worldMatrix() const { return world_; }
    unsigned multiIndex() const { return multiIndex_; }
    unsigned numPoints() const { return points_.length(); }

    // ----- Topology helpers (cached by the stacker across layers and evaluations) -----
    bool isMesh() const { return topo_.isMesh; }
    uint64_t topologyVersion() const { return topo_.version; }
    const Topology &topology() const { return topo_; }
    // Neighbouring vertex ids of vertex v. Empty for non-mesh geometry.
    IndexRange neighbors(unsigned v);
    // Area-weighted vertex normals of the positions at the start of this layer.
    // Computed at most once per layer. Empty for non-mesh geometry.
    const std::vector<MVector> &normals();

    // Called by the stacker between layers.
    void beginLayer(const std::vector<unsigned> &indices)
    {
        indices_ = &indices;
        normalsValid_ = false;
    }

  private:
    MPointArray &points_;
    const MPointArray &rest_;
    Topology &topo_;
    const MMatrix &world_;
    unsigned multiIndex_;
    const std::vector<unsigned> *indices_ = nullptr;

    bool normalsValid_ = false;
    std::vector<MVector> normals_;
};

} // namespace stacker
