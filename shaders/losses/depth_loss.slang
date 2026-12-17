// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Expected-depth loss (DEPTH_CHANNEL), run after the photometric loss: inverse-depth L1 between the render's
// expected depth ED = D / A and a target depth map (live use: a monocular depth network's metres),
//     L = w * sum_p |1/ED - 1/max(d, near)|   where d > near + 0.05, ED > 0.01 and the pixel is not masked.
// Writes dL/dD and adds this loss's dL/dA (through ED = D / A) to dL_dC.a. Sum-over-pixels convention, as the
// photometric loss. Not with STBN sparse supervision.

[shader("compute")]
[numthreads(16, 16, 1)]
void depthLossGrad(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> output_image,     // .a = A
    RWTexture2D<float> output_depth,      // D = sum(w_i T_i z_i)
    RWTexture2D<float4> target_image,     // .a = training mask (< mask_thresh: excluded)
    RWTexture2D<float> target_depth,      // view-space depth, <= 0 where unknown
    RWTexture2D<float4> dL_dC,
    RWTexture2D<float> dL_dD,
    uniform uint2 frame_dim,
    uniform float w_depth,
    uniform float near,
    uniform float mask_thresh)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float g_D = 0.0;
    float d = target_depth[p];
    float A = output_image[p].a;
    if (w_depth > 0.0 && d > near + 0.05 && A > 1e-4 && target_image[p].a >= mask_thresh)
    {
        float D = output_depth[p];
        float ED = D / A;
        if (ED > 0.01)
        {
            // dL/dED = w * sign(1/ED - 1/d) * d(1/ED)/dED
            float g_ED = w_depth * sign(1.0 / ED - 1.0 / max(d, near)) * (-1.0 / (ED * ED));
            g_D = g_ED / A;                          // dED/dD = 1/A
            float4 g = dL_dC[p];
            g.a += -g_ED * ED / A;                   // dED/dA = -D/A^2 = -ED/A
            dL_dC[p] = g;
        }
    }
    dL_dD[p] = g_D;
}
