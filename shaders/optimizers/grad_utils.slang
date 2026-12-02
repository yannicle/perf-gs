// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Utility kernels for int64 gradient-accumulator buffers + Adam moment state.
#include "../common/types.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void clearGradBuffer(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<fixed_t> grad_buffer,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    grad_buffer[i] = fixed_t(0);
}

// `count` is the total uint length; a zero uint unpacks to two 0.0 fp16 halves.
[shader("compute")]
[numthreads(256, 1, 1)]
void clearUintBuffer(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> buffer,
    uniform uint count)
{
    uint i = dtid.x;
    if (i >= count) return;
    buffer[i] = 0u;
}

// Zero-init cast, so new AdamState fields need no edit here.
[shader("compute")]
[numthreads(256, 1, 1)]
void clearAdamState(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<AdamState> adam_state,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    adam_state[i] = (AdamState)0;
}

// ---- incremental (live) use: touch only the slots of newly appended splats ----

// Zero `count` words in each of `planes` planes starting at word `begin` (planes are `plane_stride` words apart).
[shader("compute")]
[numthreads(256, 1, 1)]
void clearUintRange(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> buffer,
    uniform uint begin,
    uniform uint count,
    uniform uint plane_stride,
    uniform uint planes)
{
    uint i = dtid.x;
    if (i >= count * planes) return;
    buffer[(i / count) * plane_stride + begin + (i % count)] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearAdamRange(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<AdamState> adam_state,
    uniform uint begin,
    uniform uint count)
{
    uint i = dtid.x;
    if (i >= count) return;
    adam_state[begin + i] = (AdamState)0;
}

// dst[dst_offset + i] = src[i] over raw floats (primitive records are packed float structs).
[shader("compute")]
[numthreads(256, 1, 1)]
void copyFloatRange(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float> src,
    RWStructuredBuffer<float> dst,
    uniform uint dst_offset,
    uniform uint count)
{
    uint i = dtid.x;
    if (i >= count) return;
    dst[dst_offset + i] = src[i];
}
