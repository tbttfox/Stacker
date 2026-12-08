#include "stackerContext.h"

#include <maya/MFnMesh.h>
#include <maya/MIntArray.h>

#include <algorithm>

namespace stacker {

namespace {
void meshCounts(const MObject &geometry, bool &isMesh, unsigned &numFaces, unsigned &numFaceVerts)
{
    isMesh = geometry.hasFn(MFn::kMeshData);
    numFaces = numFaceVerts = 0;
    if (isMesh) {
        MFnMesh fnMesh(geometry);
        numFaces = fnMesh.numPolygons();
        numFaceVerts = fnMesh.numFaceVertices();
    }
}
} // namespace

bool Topology::matches(const MObject &geometry, unsigned points) const
{
    bool mesh;
    unsigned faces, faceVerts;
    meshCounts(geometry, mesh, faces, faceVerts);
    return version != 0 && isMesh == mesh && numPoints == points && numFaces == faces &&
           numFaceVerts == faceVerts;
}

void Topology::rebuild(const MObject &geometry, unsigned points)
{
    const uint64_t nextVersion = version + 1;
    *this = Topology();
    version = nextVersion;
    numPoints = points;
    meshCounts(geometry, isMesh, numFaces, numFaceVerts);
    if (isMesh) {
        MIntArray counts, connects;
        MFnMesh(geometry).getVertices(counts, connects);
        if (counts.length())
            faceCounts.assign(&counts[0], &counts[0] + counts.length());
        if (connects.length())
            faceConnects.assign(&connects[0], &connects[0] + connects.length());
    }
}

void Topology::buildVertexFaces()
{
    vertexFacesBuilt = true;
    faceOffsets.assign(faceCounts.size() + 1, 0);
    for (size_t f = 0; f < faceCounts.size(); ++f)
        faceOffsets[f + 1] = faceOffsets[f] + static_cast<unsigned>(faceCounts[f]);

    vertexFaceOffsets.assign(numPoints + 1, 0);
    for (int v : faceConnects)
        ++vertexFaceOffsets[v + 1];
    for (unsigned v = 0; v < numPoints; ++v)
        vertexFaceOffsets[v + 1] += vertexFaceOffsets[v];

    vertexFaceIds.assign(faceConnects.size(), 0);
    std::vector<unsigned> fill(vertexFaceOffsets.begin(), vertexFaceOffsets.end() - 1);
    for (size_t f = 0; f < faceCounts.size(); ++f)
        for (unsigned k = faceOffsets[f]; k < faceOffsets[f + 1]; ++k)
            vertexFaceIds[fill[faceConnects[k]]++] = static_cast<unsigned>(f);
}

void Topology::buildNeighbors()
{
    neighborsBuilt = true;
    neighborOffsets.assign(numPoints + 1, 0);
    neighborIds.clear();
    if (!isMesh)
        return;

    // Collect both directions of every face edge, then sort/unique per vertex.
    std::vector<std::vector<unsigned>> adj(numPoints);
    size_t start = 0;
    for (int count : faceCounts) {
        for (int k = 0; k < count; ++k) {
            unsigned a = static_cast<unsigned>(faceConnects[start + k]);
            unsigned b = static_cast<unsigned>(faceConnects[start + (k + 1) % count]);
            adj[a].push_back(b);
            adj[b].push_back(a);
        }
        start += count;
    }
    for (unsigned v = 0; v < numPoints; ++v) {
        auto &n = adj[v];
        std::sort(n.begin(), n.end());
        n.erase(std::unique(n.begin(), n.end()), n.end());
        neighborOffsets[v + 1] = neighborOffsets[v] + static_cast<unsigned>(n.size());
    }
    neighborIds.reserve(neighborOffsets[numPoints]);
    for (auto &n : adj)
        neighborIds.insert(neighborIds.end(), n.begin(), n.end());
}

IndexRange StackerContext::neighbors(unsigned v)
{
    if (!topo_.neighborsBuilt)
        topo_.buildNeighbors();
    if (!topo_.isMesh || v >= topo_.numPoints)
        return {};
    const unsigned *base = topo_.neighborIds.data();
    return {base + topo_.neighborOffsets[v], base + topo_.neighborOffsets[v + 1]};
}

const std::vector<MVector> &StackerContext::normals()
{
    if (normalsValid_)
        return normals_;
    normalsValid_ = true;
    normals_.clear();
    if (!topo_.isMesh)
        return normals_;

    normals_.assign(points_.length(), MVector::zero);
    size_t start = 0;
    for (int count : topo_.faceCounts) {
        // Newell's method: robust for non-planar n-gons, magnitude ~ 2 * area.
        MVector fn(0.0, 0.0, 0.0);
        for (int k = 0; k < count; ++k) {
            const MPoint &a = points_[topo_.faceConnects[start + k]];
            const MPoint &b = points_[topo_.faceConnects[start + (k + 1) % count]];
            fn.x += (a.y - b.y) * (a.z + b.z);
            fn.y += (a.z - b.z) * (a.x + b.x);
            fn.z += (a.x - b.x) * (a.y + b.y);
        }
        for (int k = 0; k < count; ++k)
            normals_[topo_.faceConnects[start + k]] += fn;
        start += count;
    }
    for (MVector &n : normals_) {
        double len = n.length();
        if (len > 1e-12)
            n /= len;
    }
    return normals_;
}

} // namespace stacker
