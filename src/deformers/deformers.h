#pragma once

#include "../stackerDeformerNode.h"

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

} // namespace stacker
