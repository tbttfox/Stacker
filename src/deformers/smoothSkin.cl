// 3x4 row-major affine matrix (48 bytes, 16-byte aligned)
// r0 = (m00, m01, m02, tx)
// r1 = (m10, m11, m12, ty)
// r2 = (m20, m21, m22, tz)
typedef struct {
    float4 r0;
    float4 r1;
    float4 r2;
} Mat3x4;

__kernel void skin_lbs_affine(
    __global const float4* restPositions, // [numVertices], w = 1.0f
    __global float4*       outPositions,  // [numVertices]
    __global const int*    offsets,       // [numVertices + 1]
    __global const int*    jointIndices,  // [totalInfluences]
    __global const float*  weights,       // [totalInfluences]
    __global const Mat3x4* skinMatrices,  // [numJoints]
    const int              numVertices
) {
    int vid = get_global_id(0);
    if (vid >= numVertices) return;

    int start = offsets[vid];
    int end   = offsets[vid + 1];

    float4 restPos = restPositions[vid];
    float3 skinned = (float3)(0.0f);

    for (int i = start; i < end; ++i) {
        Mat3x4 m = skinMatrices[jointIndices[i]];
        float  w = weights[i];

        float3 transformed = (float3)(
            dot(m.r0, restPos),
            dot(m.r1, restPos),
            dot(m.r2, restPos)
        );
        skinned = fma((float3)(w), transformed, skinned);
    }

    outPositions[vid] = (start < end) ? (float4)(skinned, 1.0f) : restPos;
}
