// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_BLEND_FORWARD_SLANG
#define TRAINER_BLEND_FORWARD_SLANG

#include "../../core/interfaces.slang"
#include "../../core/compositor.slang"
#include "checkpoint.slang"
#include "common/execution.slang"

static const float BLEND_T_EARLY_BREAK = 1e-4;
static const float BLEND_ALPHA_MAX = 0.99;
static const float BLEND_ALPHA_MIN = 1.0 / 255.0;

// Shared front-to-back tile blend (compositing, checkpoints, early-out) for any IPrimitiveSource, over
// N pixels of one tile that share each primitive load.
void blendForward<S : IPrimitiveSource, let N : int>(
    S src,
    uint t_start,
    uint primitive_count,
    no_diff float2 pixel_center[N],
    bool valid_pixel[N],
    uint pixel_in_tile[N],
    uint tile_bucket_base,
    StructuredBuffer<uint> sorted_primitive_ids,
    RWStructuredBuffer<uint2> raster_checkpoints,
    float extinction_hardness,
    out float3 color[N],
    out float transmittance[N],
    out uint processed[N])
{
    Compositor compositor;
    compositor.hardness = extinction_hardness;

    // Pixels still blending: in the frame and not yet saturated.
    bool active[N];
    [unroll]
    for (int j = 0; j < N; ++j)
    {
        color[j] = float3(0.0);
        transmittance[j] = 1.0;
        processed[j] = 0u;
        active[j] = valid_pixel[j];
    }

    for (uint local_index = 0u; local_index < primitive_count; ++local_index)
    {
        bool bucket_start = (local_index % RASTER_BUCKET_SIZE) == 0u;
        uint bucket = tile_bucket_base + local_index / RASTER_BUCKET_SIZE;
        let primitive = src.primitiveAt(sorted_primitive_ids[t_start + local_index]);

        bool any_active = false;
        [unroll]
        for (int j = 0; j < N; ++j)
        {
            if (!active[j])
                continue;
            if (bucket_start)
                raster_checkpoints[checkpointIndex(bucket, pixel_in_tile[j])] =
                    packCheckpoint(transmittance[j], color[j]);

            float alpha = min(primitive.coverage(pixel_center[j]), BLEND_ALPHA_MAX);
            if (alpha >= BLEND_ALPHA_MIN)
            {
                color[j] += primitive.color() * compositor.weight(alpha) * transmittance[j];
                transmittance[j] *= compositor.transmittance(alpha);
                processed[j] = local_index + 1u;
                active[j] = transmittance[j] >= BLEND_T_EARLY_BREAK;
            }
            any_active = any_active || active[j];
        }
        if (!any_active)
            break;
    }
}

#if DEPTH_CHANNEL
#include "../../primitives/gaussian/blend.slang"
// blendForward plus the expected depth D = sum(w_i T_i z_i) and its bucket checkpoints (Gaussians only).
void blendForwardDepth<let N : int>(
    GaussianSource src,
    uint t_start,
    uint primitive_count,
    no_diff float2 pixel_center[N],
    bool valid_pixel[N],
    uint pixel_in_tile[N],
    uint tile_bucket_base,
    StructuredBuffer<uint> sorted_primitive_ids,
    RWStructuredBuffer<uint2> raster_checkpoints,
    float extinction_hardness,
    RWStructuredBuffer<float> depth_checkpoints,   // D in front of each bucket, indexed as raster_checkpoints
    out float3 color[N],
    out float depth[N],
    out float transmittance[N],
    out uint processed[N])
{
    Compositor compositor;
    compositor.hardness = extinction_hardness;

    // Pixels still blending: in the frame and not yet saturated.
    bool active[N];
    [unroll]
    for (int j = 0; j < N; ++j)
    {
        color[j] = float3(0.0);
        depth[j] = 0.0;
        transmittance[j] = 1.0;
        processed[j] = 0u;
        active[j] = valid_pixel[j];
    }

    for (uint local_index = 0u; local_index < primitive_count; ++local_index)
    {
        bool bucket_start = (local_index % RASTER_BUCKET_SIZE) == 0u;
        uint bucket = tile_bucket_base + local_index / RASTER_BUCKET_SIZE;
        let primitive = src.primitiveAt(sorted_primitive_ids[t_start + local_index]);

        bool any_active = false;
        [unroll]
        for (int j = 0; j < N; ++j)
        {
            if (!active[j])
                continue;
            if (bucket_start)
            {
                uint ci = checkpointIndex(bucket, pixel_in_tile[j]);
                raster_checkpoints[ci] = packCheckpoint(transmittance[j], color[j]);
                depth_checkpoints[ci] = depth[j];
            }

            float alpha = min(primitive.coverage(pixel_center[j]), BLEND_ALPHA_MAX);
            if (alpha >= BLEND_ALPHA_MIN)
            {
                float w = compositor.weight(alpha) * transmittance[j];
                color[j] += primitive.color() * w;
                depth[j] += primitive.depth() * w;
                transmittance[j] *= compositor.transmittance(alpha);
                processed[j] = local_index + 1u;
                active[j] = transmittance[j] >= BLEND_T_EARLY_BREAK;
            }
            any_active = any_active || active[j];
        }
        if (!any_active)
            break;
    }
}

#endif // DEPTH_CHANNEL

#endif // TRAINER_BLEND_FORWARD_SLANG
