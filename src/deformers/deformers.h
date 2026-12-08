#pragma once

#include "../stackerDeformerNode.h"

#include <memory>

namespace stacker {

// Moves every point by a constant vector.
class OffsetDeformer : public StackerDeformerNode {
  public:
    static const MTypeId id;
    static const char *typeName;
    static MObject aOffset;
    static void *creator() { return new OffsetDeformer; }
    static MStatus initialize();

  protected:
    StackerFunctionPtr createFunction(MDataBlock &block) override;
};

// Pushes points along their (stacker cached) vertex normals.
class InflateDeformer : public StackerDeformerNode {
  public:
    static const MTypeId id;
    static const char *typeName;
    static MObject aAmount;
    static void *creator() { return new InflateDeformer; }
    static MStatus initialize();

  protected:
    StackerFunctionPtr createFunction(MDataBlock &block) override;
};

// Laplacian smoothing using the stacker's cached neighbour lists.
class SmoothDeformer : public StackerDeformerNode {
  public:
    static const MTypeId id;
    static const char *typeName;
    static MObject aIterations;
    static MObject aStrength;
    static void *creator() { return new SmoothDeformer; }
    static MStatus initialize();

  protected:
    StackerFunctionPtr createFunction(MDataBlock &block) override;
};

struct SkinWeights; // skinDeformer.cpp

// Linear blend skinning in the mesh's local space, from local (parent-relative) matrices.
//
// hierarchy[i]               one transform between the skin space and an influence or the mesh
//   .localMatrix             connect the transform's .matrix
//   .offsetParentMatrix      connect the transform's .offsetParentMatrix (or leave identity)
//   .parentIndex             hierarchy index of its parent, -1 = child of the skin space
//   .bindPreMatrix           meshAtBind * inverse(thisAtBind), both relative to the skin space
// geomIndex                  hierarchy index of the mesh's transform, -1 = the skin space itself
// weightList[vtx].weights[i] influence weights, indexed by hierarchy index
//
// Every matrix is composed relative to the skin space (the closest common ancestor of the
// mesh and the influences). Nothing above it is connected, so moving it neither dirties nor
// changes the skin, and no world-space values ever enter the math.
class SkinDeformer : public StackerDeformerNode {
  public:
    static const MTypeId id;
    static const char *typeName;
    static MObject aHierarchy;
    static MObject aLocalMatrix;
    static MObject aOffsetParentMatrix;
    static MObject aParentIndex;
    static MObject aBindPreMatrix;
    static MObject aGeomIndex;
    static MObject aWeightList;
    static MObject aWeights;
    static MObject aWeightsVersion; // hidden: rebuilds the weight cache only when weights change
    static void *creator() { return new SkinDeformer; }
    static MStatus initialize();

    MStatus compute(const MPlug &plug, MDataBlock &block) override;

  protected:
    StackerFunctionPtr createFunction(MDataBlock &block) override;

  private:
    // Shared with every function this node made, so weights are read and copied only when they
    // change, not when the matrices animate.
    std::shared_ptr<const SkinWeights> weights_;
};

} // namespace stacker
