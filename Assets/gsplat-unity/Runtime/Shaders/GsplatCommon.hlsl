// Gaussian math shared by the per-object draw shader (Gsplat.hlsl), the composited draw shader
// (GsplatComposite.shader) and the gather compute kernel (GsplatGather.compute).
//
// Kept free of any Unity built-in globals (_ScreenParams, unity_*, ...) so it can be included from a
// compute shader without pulling in UnityCG.cginc.
//
// Copyright (c) 2011-2024 PlayCanvas Ltd
// Copyright (c) 2025 Yize Wu
// SPDX-License-Identifier: MIT

#ifndef GSPLAT_COMMON_INCLUDED
#define GSPLAT_COMMON_INCLUDED

struct SplatCovariance
{
    float3 covA;
    float3 covB;
};

// quat format: w, x, y, z  (PLY 3DGS convention — see CLAUDE.md)
float3x3 QuatToMat3(float4 R)
{
    float4 R2 = R + R;
    float X = R2.x * R.w;
    float4 Y = R2.y * R;
    float4 Z = R2.z * R;
    float W = R2.w * R.w;

    return float3x3(
        1.0 - Z.z - W,
        Y.z + X,
        Y.w - Z.x,
        Y.z - X,
        1.0 - Y.y - W,
        Z.w + Y.x,
        Y.w + Z.x,
        Z.w - Y.x,
        1.0 - Y.y - Z.z
    );
}

// Builds M = (S * R)^T so that Vrk = M * M^T is the 3D covariance in the space `quat`/`scale` live in.
float3x3 CalcCovarianceMatrix(float4 quat, float3 scale)
{
    float3x3 rot = QuatToMat3(quat);
    return transpose(float3x3(
        scale.x * rot[0],
        scale.y * rot[1],
        scale.z * rot[2]
    ));
}

// quat format: w, x, y, z
SplatCovariance CalcCovariance(float4 quat, float3 scale)
{
    float3x3 M = CalcCovarianceMatrix(quat, scale);

    SplatCovariance cov;
    cov.covA = float3(dot(M[0], M[0]), dot(M[0], M[1]), dot(M[0], M[2]));
    cov.covB = float3(dot(M[1], M[1]), dot(M[1], M[2]), dot(M[2], M[2]));
    return cov;
}

// Packs a symmetric 3x3 into the (covA, covB) upper-triangle layout InitCorner expects.
SplatCovariance PackCovariance(float3x3 vrk)
{
    SplatCovariance cov;
    cov.covA = float3(vrk[0][0], vrk[0][1], vrk[0][2]);
    cov.covB = float3(vrk[1][1], vrk[1][2], vrk[2][2]);
    return cov;
}

#define SH_C0 0.28209479177387814f
#define SH_C1 0.4886025119029199f
#define SH_C2_0 1.0925484305920792f
#define SH_C2_1 -1.0925484305920792f
#define SH_C2_2 0.31539156525252005f
#define SH_C2_3 -1.0925484305920792f
#define SH_C2_4 0.5462742152960396f
#define SH_C3_0 -0.5900435899266435f
#define SH_C3_1 2.890611442640554f
#define SH_C3_2 -0.4570457994644658f
#define SH_C3_3 0.3731763325901154f
#define SH_C3_4 -0.4570457994644658f
#define SH_C3_5 1.445305721320277f
#define SH_C3_6 -0.5900435899266435f

#endif // GSPLAT_COMMON_INCLUDED
