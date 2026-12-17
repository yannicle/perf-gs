// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.
// Small helpers for the live trainer (trainer.live.LiveTrainer): touch one field of the packed float primitive
// records on the GPU instead of reading back and rewriting the whole splat.

// dst[ids[i] * stride + offset] = value for i < count (e.g. opacity of the listed splats).
[shader("compute")]
[numthreads(256, 1, 1)]
void scatterFloatField(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> ids,
    RWStructuredBuffer<float> dst,
    uniform uint stride,
    uniform uint offset,
    uniform float value,
    uniform uint count)
{
    uint i = dtid.x;
    if (i >= count) return;
    dst[ids[i] * stride + offset] = value;
}

// dst[i * width + c] = src[i * stride + offset + c] for i < count, c < width (e.g. the means of all splats, packed).
[shader("compute")]
[numthreads(256, 1, 1)]
void gatherFloatField(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float> src,
    RWStructuredBuffer<float> dst,
    uniform uint stride,
    uniform uint offset,
    uniform uint width,
    uniform uint count)
{
    uint j = dtid.x;
    if (j >= count * width) return;
    uint i = j / width, c = j % width;
    dst[j] = src[i * stride + offset + c];
}

// dst[offset + y * grid.x + x] = image[start + step * (x, y)].a: the alpha of a render on a pixel grid (step 1: every pixel),
// packed next to other views' for one readback.
[shader("compute")]
[numthreads(16, 16, 1)]
void copyAlpha(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> image,
    RWStructuredBuffer<float> dst,
    uniform uint offset,
    uniform uint2 grid,
    uniform uint step,
    uniform uint start)
{
    if (dtid.x >= grid.x || dtid.y >= grid.y) return;
    dst[offset + dtid.y * grid.x + dtid.x] = image[start + step * dtid.xy].w;
}

// dst[offset + y * grid.x + x] = expected depth D / A at image[start + step * (x, y)] (0 where A is ~0), DEPTH_CHANNEL renders.
[shader("compute")]
[numthreads(16, 16, 1)]
void copyExpectedDepth(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> image,
    RWTexture2D<float> depth,
    RWStructuredBuffer<float> dst,
    uniform uint offset,
    uniform uint2 grid,
    uniform uint step,
    uniform uint start)
{
    if (dtid.x >= grid.x || dtid.y >= grid.y) return;
    uint2 p = start + step * dtid.xy;
    float a = image[p].w;
    dst[offset + dtid.y * grid.x + dtid.x] = a > 1e-4 ? depth[p] / a : 0.0;
}
