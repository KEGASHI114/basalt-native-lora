// basalt_lora_backprop.cu
// Complete Analytical CUDA Backward Kernels for Basalt Qwen4-35B-A3B.
// Compiles cleanly under CUDA 12.9+ / CUDA 13.0 (`sm_120`, C++20) on Linux (GCC 13.3) and Windows (MSVC).
#include "basalt_lora_backprop.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::qwen4exp::train {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float ex = expf(x);
    return ex / (1.0f + ex);
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float silu_grad_f(float x) {
    if (x > 40.0f) return 1.0f;
    if (x < -40.0f) return 0.0f;
    const float s = sigmoid_f(x);
    return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}

__device__ __forceinline__ float f16_to_f32(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

// Matches basalt::kernels::xt::ue8m0_f32 (src/kernels/cuda/expert_tile.cuh:103-105).
__device__ __forceinline__ float ue8m0_to_f32(uint32_t u) {
    return u == 0xFFu ? 0.0f : (u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23));
}

// OCP FP8 E4M3FN -> FP32 (matches __nv_cvt_fp8_to_halfraw(..., __NV_E4M3)).
__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    const float f = __half2float(__half(hr));
    return isfinite(f) ? f : 0.0f;
}

// Matches basalt::kernels::i8p + q80p (include/basalt/kernels/{i8p.cuh, q80p.cuh}).
__device__ __forceinline__ int i8p_nib_at(int b) { return 128 * (b >> 2) + 16 * (b & 3); }
__device__ __forceinline__ int i8p_top_at(int b) { return 128 * (b >> 2) + 64 + 8 * (b & 3); }
__device__ __forceinline__ int i8p_low_at(int b) { return 128 * (b >> 2) + 96 + 8 * (b & 3); }

// Decode one element k in [0, 32) of bit-plane block b of row `row_ptr`.
__device__ __forceinline__ int8_t i8p_decode_elem(const uint8_t* __restrict__ row_ptr, int b, int k) {
    const int p = k >> 3;           // quarter 0..3
    const int half_sel = (k >> 2) & 1;
    const int byte_sel = k & 3;
    const uint32_t nib = reinterpret_cast<const uint32_t*>(row_ptr + i8p_nib_at(b))[p];
    const uint32_t top = reinterpret_cast<const uint32_t*>(row_ptr + i8p_top_at(b))[p >> 1];
    const uint32_t low = reinterpret_cast<const uint32_t*>(row_ptr + i8p_low_at(b))[p >> 1];
    const int s = 4 * (p & 1);
    uint32_t word;
    if (half_sel == 0) {
        const uint32_t h0 = (nib & 0x0F0F0F0Fu) | (((top >> s) & 0x03030303u) << 4);
        word = ((h0 << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u;
    } else {
        const uint32_t h1 = ((nib >> 4) & 0x0F0F0F0Fu) | (((top >> (s + 2)) & 0x03030303u) << 4);
        word = ((h1 << 2) | ((low >> (s + 2)) & 0x03030303u)) ^ 0x80808080u;
    }
    return static_cast<int8_t>((word >> (8 * byte_sel)) & 0xFFu);
}

// Unified read of HC matrix entry W[r, c] for BF16, HC8 (int8 + fp16 per 32), or HC_FP8 (E4M3 + bf16 per row).
__device__ __forceinline__ float hc_read_weight(const HcMatrixView& m, int r, int c) {
    if (m.format == HcFormat::BF16) {
        const auto* w = static_cast<const uint16_t*>(m.codes);
        return bf16_to_f32(w[static_cast<size_t>(r) * m.cols + c]);
    } else if (m.format == HcFormat::HC8) {
        const auto* q = static_cast<const int8_t*>(m.codes);
        const auto* s = static_cast<const uint16_t*>(m.scales);
        const int g = c >> 5;
        return static_cast<float>(q[static_cast<size_t>(r) * m.cols + c]) *
               f16_to_f32(s[static_cast<size_t>(r) * m.srow + g]);
    } else {  // HcFormat::HC_FP8
        const auto* q = static_cast<const uint8_t*>(m.codes);
        const auto* s = static_cast<const uint16_t*>(m.scales);
        return e4m3fn_to_f32(q[static_cast<size_t>(r) * m.cols + c]) * bf16_to_f32(s[r]);
    }
}

// Read one Q8_0 (type 8, 34 bytes per 32 vals) element W[row, col].
__device__ __forceinline__ float q8_0_read_elem(const uint8_t* __restrict__ data, int n_in, int row, int col) {
    const size_t blocks_per_row = static_cast<size_t>(n_in) >> 5;
    const size_t blk_idx = static_cast<size_t>(row) * blocks_per_row + (col >> 5);
    const uint8_t* blk = data + blk_idx * 34u;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const int8_t q = static_cast<int8_t>(blk[2 + (col & 31)]);
    return f16_to_f32(d_bits) * static_cast<float>(q);
}

// Read one MXFP8 (type 46, 132 bytes per 128 vals) element W[row, col].
__device__ __forceinline__ float mxfp8_read_elem(const uint8_t* __restrict__ data, int n_in, int row, int col) {
    const size_t blocks_per_row = static_cast<size_t>(n_in) >> 7;
    const size_t blk_idx = static_cast<size_t>(row) * blocks_per_row + (col >> 7);
    const uint8_t* blk = data + blk_idx * 132u;
    const int in_blk = col & 127;
    const float sc = ue8m0_to_f32(blk[in_blk >> 5]);
    return e4m3fn_to_f32(blk[4 + in_blk]) * sc;
}

// ============================================================================
// 1. Cross-Entropy Loss & Softmax Gradient Kernels
// ============================================================================

__global__ void legal_ce_kernel(const float* __restrict__ logits, int n_legal, int target_idx,
                                float* __restrict__ out_grad, float* __restrict__ out_probs,
                                float* __restrict__ out_loss) {
    // Single block, 256 threads: exact log-sum-exp for arbitrary n_legal (typically 2..256).
    __shared__ float smax[8];
    __shared__ float ssum[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    float m = -1e38f;
    for (int i = tid; i < n_legal; i += blockDim.x) m = fmaxf(m, logits[i]);
    m = warp_max(m);
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    m = lane < 8 ? smax[lane] : -1e38f;
    m = warp_max(m);

    float s = 0.0f;
    for (int i = tid; i < n_legal; i += blockDim.x) s += expf(logits[i] - m);
    s = warp_sum(s);
    if (lane == 0) ssum[warp] = s;
    __syncthreads();
    s = lane < 8 ? ssum[lane] : 0.0f;
    s = warp_sum(s);

    const float log_z = m + logf(s);
    for (int i = tid; i < n_legal; i += blockDim.x) {
        const float p = expf(logits[i] - log_z);
        if (out_probs) out_probs[i] = p;
        out_grad[i] = p - (i == target_idx ? 1.0f : 0.0f);
    }
    if (tid == 0) {
        *out_loss = log_z - logits[target_idx];
    }
}

__global__ void full_vocab_ce_kernel(const float* __restrict__ logits, int n_vocab, int target_id,
                                     float* __restrict__ out_grad, float* __restrict__ out_loss) {
    // Single CTA of 1024 threads (sufficient for 248320 vocab in ~40 us, deterministic reduction).
    __shared__ float smax[32];
    __shared__ float ssum[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    float m = -1e38f;
    for (int i = tid; i < n_vocab; i += blockDim.x) m = fmaxf(m, logits[i]);
    m = warp_max(m);
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    m = smax[lane];
    m = warp_max(m);

    float s = 0.0f;
    for (int i = tid; i < n_vocab; i += blockDim.x) s += expf(logits[i] - m);
    s = warp_sum(s);
    if (lane == 0) ssum[warp] = s;
    __syncthreads();
    s = ssum[lane];
    s = warp_sum(s);

    const float log_z = m + logf(s);
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        const float p = expf(logits[i] - log_z);
        out_grad[i] = p - (i == target_id ? 1.0f : 0.0f);
    }
    if (tid == 0) *out_loss = log_z - logits[target_id];
}

__global__ void gather_legal_logits_kernel(const float* __restrict__ full_logits,
                                           const int32_t* __restrict__ legal_ids, int n_legal,
                                           float* __restrict__ out_legal) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_legal) out_legal[i] = full_logits[legal_ids[i]];
}

// ============================================================================
// 2. Frozen head_i8 Backward & i8p Packer/Reference Forward
// ============================================================================

template <bool PackedI8p>
__global__ void head_i8_backward_sparse_kernel(const uint8_t* __restrict__ codes,
                                               const float* __restrict__ scales,
                                               int n_in,
                                               const int32_t* __restrict__ legal_ids,
                                               const float* __restrict__ g_legal,
                                               int n_legal,
                                               float* __restrict__ d_h,
                                               bool accumulate) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_in) return;
    const int blk = col >> 5;
    const int k = col & 31;
    float acc = 0.0f;
    for (int m = 0; m < n_legal; ++m) {
        const int r = legal_ids[m];
        const float g_sc = g_legal[m] * scales[r];
        if (g_sc == 0.0f) continue;
        const uint8_t* row_ptr = codes + static_cast<size_t>(r) * n_in;
        int8_t q;
        if constexpr (PackedI8p) {
            q = i8p_decode_elem(row_ptr, blk, k);
        } else {
            q = static_cast<int8_t>(row_ptr[col]);
        }
        acc = fmaf(static_cast<float>(q), g_sc, acc);
    }
    if (accumulate) d_h[col] += acc;
    else d_h[col] = acc;
}

template <bool PackedI8p>
__global__ void head_i8_backward_dense_kernel(const uint8_t* __restrict__ codes,
                                              const float* __restrict__ scales,
                                              int n_in, int n_out,
                                              const float* __restrict__ g_vocab,
                                              float* __restrict__ d_h,
                                              bool accumulate) {
    // Strictly deterministic 32x8 tiled reduction: lock-free, full warp coalescing over 32-elem i8p blocks.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    if (col < n_in) {
        const int blk = col >> 5;
        const int k = col & 31;
        for (int r = ty; r < n_out; r += 8) {
            const float g = g_vocab[r];
            if (g == 0.0f) continue;
            const float g_sc = g * scales[r];
            const uint8_t* row_ptr = codes + static_cast<size_t>(r) * n_in;
            int8_t q;
            if constexpr (PackedI8p) {
                q = i8p_decode_elem(row_ptr, blk, k);
            } else {
                q = static_cast<int8_t>(row_ptr[col]);
            }
            acc = fmaf(static_cast<float>(q), g_sc, acc);
        }
    }
    __shared__ float smem[8][32];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < n_in) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tx];
        if (accumulate) d_h[col] += total;
        else d_h[col] = total;
    }
}

// Exact in-place i8p bit-plane packer (generalized to any n_in % 128 == 0, bit-identical to i8p_head.cu:392-438).
__global__ void i8p_pack_rows_kernel(uint8_t* __restrict__ codes, int n_in, int n_out) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int n_blocks = n_in / 32;
    const int n_iters = ((n_blocks + blockDim.x - 1) / blockDim.x) * blockDim.x;
    uint8_t* row = codes + static_cast<size_t>(r) * n_in;
    // Uniform loop trip count so __syncthreads() is reached by every thread even when n_in > 8192.
    for (int b = threadIdx.x; b < n_iters; b += blockDim.x) {
        uint8_t u[32];
        if (b < n_blocks) {
            const uint8_t* src = row + 32 * b;
#pragma unroll
            for (int k = 0; k < 32; ++k) u[k] = src[k] ^ 0x80u;
        }
        __syncthreads();  // all threads in tile have read raw bytes before writing planes in place
        if (b < n_blocks) {
            const int tile = b >> 2;
            const int sub = b & 3;
            uint32_t nib[4], top[2], low[2];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t x = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x |= (static_cast<uint32_t>((u[8 * p + j] >> 2) & 15u) |
                          (static_cast<uint32_t>((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
                }
                nib[p] = x;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t t = 0, l = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t v = u[16 * h + 4 * k + j];
                        t |= (v >> 6) << (8 * j + 2 * k);
                        l |= (v & 3u) << (8 * j + 2 * k);
                    }
                }
                top[h] = t;
                low[h] = l;
            }
            uint8_t* tbase = row + 128 * tile;
            *reinterpret_cast<uint4*>(tbase + 16 * sub) = make_uint4(nib[0], nib[1], nib[2], nib[3]);
            *reinterpret_cast<uint2*>(tbase + 64 + 8 * sub) = make_uint2(top[0], top[1]);
            *reinterpret_cast<uint2*>(tbase + 96 + 8 * sub) = make_uint2(low[0], low[1]);
        }
        __syncthreads();
    }
}

template <bool PackedI8p>
__global__ void head_i8_forward_ref_kernel(const uint8_t* __restrict__ codes,
                                           const float* __restrict__ scales,
                                           int n_in,
                                           const float* __restrict__ h,
                                           const int32_t* __restrict__ row_ids,
                                           int n_rows,
                                           float* __restrict__ logits) {
    const int idx = blockIdx.x;
    if (idx >= n_rows) return;
    const int r = row_ids ? row_ids[idx] : idx;
    const uint8_t* row_ptr = codes + static_cast<size_t>(r) * n_in;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < n_in; col += blockDim.x) {
        int8_t q;
        if constexpr (PackedI8p) {
            q = i8p_decode_elem(row_ptr, col >> 5, col & 31);
        } else {
            q = static_cast<int8_t>(row_ptr[col]);
        }
        sum = fmaf(static_cast<float>(q), h[col], sum);
    }
    __shared__ float sdata[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) logits[idx] = sum * scales[r];
}

// ============================================================================
// 3. Exact RMSNorm Backward Kernel (Direct + Variance Coupling)
// ============================================================================

__global__ void rmsnorm_backward_kernel(const float* __restrict__ x,
                                        const float* __restrict__ w,
                                        const float* __restrict__ dy,
                                        float* __restrict__ dx,
                                        int n_rows, int n_cols, float eps,
                                        bool w_per_row, bool accumulate) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* xr = x + static_cast<size_t>(r) * n_cols;
    const float* wr = w + (w_per_row ? static_cast<size_t>(r) * n_cols : 0u);
    const float* dyr = dy + static_cast<size_t>(r) * n_cols;
    float* dxr = dx + static_cast<size_t>(r) * n_cols;

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ float s_xx[32];
    __shared__ float s_dot[32];

    float sum_xx = 0.0f;
    float sum_gwx = 0.0f;
    for (int j = tid; j < n_cols; j += blockDim.x) {
        const float xv = xr[j];
        const float wv = wr[j];
        const float gv = dyr[j];
        sum_xx = fmaf(xv, xv, sum_xx);
        sum_gwx = fmaf(gv * wv, xv, sum_gwx);
    }
    sum_xx = warp_sum(sum_xx);
    sum_gwx = warp_sum(sum_gwx);
    if (lane == 0) {
        s_xx[warp] = sum_xx;
        s_dot[warp] = sum_gwx;
    }
    __syncthreads();
    sum_xx = lane < nwarps ? s_xx[lane] : 0.0f;
    sum_gwx = lane < nwarps ? s_dot[lane] : 0.0f;
    sum_xx = warp_sum(sum_xx);
    sum_gwx = warp_sum(sum_gwx);

    const float inv_rms = rsqrtf(sum_xx / static_cast<float>(n_cols) + eps);
    const float coeff = (inv_rms * inv_rms * inv_rms) * (sum_gwx / static_cast<float>(n_cols));
    for (int j = tid; j < n_cols; j += blockDim.x) {
        const float grad = dyr[j] * wr[j] * inv_rms - xr[j] * coeff;
        if (accumulate) dxr[j] += grad;
        else dxr[j] = grad;
    }
}

// ============================================================================
// 4. Exact Qwen4 Hyper-Connection (GR) Forward & Backward Kernels
// ============================================================================

__global__ void hc_write_backward_dr_dbo_kernel(const float* __restrict__ inj,
                                                const float* __restrict__ dR_out,
                                                float* __restrict__ dR,
                                                float* __restrict__ dbo,
                                                int n_embd, int hc, bool accum_dR) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float dbo_acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float s = sigmoid_f(inj[c] / static_cast<float>(hc));
        const float w_inj = 2.0f * s;
        const size_t idx = static_cast<size_t>(c) * n_embd + d;
        const float dr_val = dR_out[idx];
        if (accum_dR) dR[idx] += dr_val;
        else dR[idx] = dr_val;
        dbo_acc = fmaf(w_inj, dr_val, dbo_acc);
    }
    dbo[d] = dbo_acc;
}

__global__ void hc_write_backward_dinj_kernel(const float* __restrict__ bo,
                                              const float* __restrict__ inj,
                                              const float* __restrict__ dR_out,
                                              float* __restrict__ dinj,
                                              int n_embd, int hc) {
    // Strictly deterministic: one block per HC stream c, fixed ascending reduction over d.
    const int c = blockIdx.x;
    if (c >= hc) return;
    const float* dr_row = dR_out + static_cast<size_t>(c) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    float sum = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        sum = fmaf(bo[d], dr_row[d], sum);
    }
    sum = warp_sum(sum);
    __shared__ float sdata[8];
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < nwarps; ++w) total += sdata[w];
        const float s = sigmoid_f(inj[c] / static_cast<float>(hc));
        const float dw_dinj = (2.0f / static_cast<float>(hc)) * s * (1.0f - s);
        dinj[c] = total * dw_dinj;
    }
}

__global__ void hc_norm_streams_kernel(const float* __restrict__ R_in,
                                       const float* __restrict__ w_norm,
                                       float eps, int n_embd, int hc,
                                       float* __restrict__ rs,
                                       float* __restrict__ xn) {
    const int c = blockIdx.x;
    if (c >= hc) return;
    const float* rptr = R_in + static_cast<size_t>(c) * n_embd;
    const float* wptr = w_norm + static_cast<size_t>(c) * n_embd;
    float* xptr = xn + static_cast<size_t>(c) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float ss = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) ss = fmaf(rptr[d], rptr[d], ss);
    ss = warp_sum(ss);
    if (lane == 0) sdata[warp] = ss;
    __syncthreads();
    ss = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    ss = warp_sum(ss);
    const float scale = rsqrtf(ss / static_cast<float>(n_embd) + eps);
    if (tid == 0) rs[c] = scale;
    for (int d = tid; d < n_embd; d += blockDim.x) xptr[d] = rptr[d] * scale * wptr[d];
}

__global__ void hc_matvec_forward_kernel(HcMatrixView m, const float* __restrict__ x,
                                         float* __restrict__ y, float post_scale, bool apply_silu,
                                         float* __restrict__ pre_silu_out) {
    const int r = blockIdx.x;
    if (r >= m.rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float sum = 0.0f;
    for (int c = tid; c < m.cols; c += blockDim.x) {
        sum = fmaf(hc_read_weight(m, r, c), x[c], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (tid == 0) {
        const float v = sum * post_scale;
        if (pre_silu_out) pre_silu_out[r] = v;
        y[r] = apply_silu ? silu_f(v) : v;
    }
}

__global__ void hc_matvec_transpose_kernel(HcMatrixView m, const float* __restrict__ g,
                                           float* __restrict__ dx, bool accumulate) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.cols) return;
    float acc = 0.0f;
    for (int r = 0; r < m.rows; ++r) {
        const float gr = g[r];
        if (gr == 0.0f) continue;
        acc = fmaf(hc_read_weight(m, r, c), gr, acc);
    }
    if (accumulate) dx[c] += acc;
    else dx[c] = acc;
}

__global__ void hc_pre_gated_forward_kernel(const float* __restrict__ xn,
                                            const float* __restrict__ gate_raw,
                                            float* __restrict__ mixed, int n_embd, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = static_cast<size_t>(c) * n_embd + d;
        sum = fmaf(xn[idx], sigmoid_f(gate_raw[idx]), sum);
    }
    mixed[d] = sum / static_cast<float>(hc);
}

__global__ void hc_pre_gated_backward_kernel(const float* __restrict__ xn,
                                             const float* __restrict__ gate_raw,
                                             const float* __restrict__ dmixed,
                                             float* __restrict__ dxn,
                                             float* __restrict__ dgate_raw,
                                             int n_embd, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int D = hc * n_embd;
    if (idx >= D) return;
    const int d = idx % n_embd;
    const float g = sigmoid_f(gate_raw[idx]);
    const float dm = dmixed[d] / static_cast<float>(hc);
    dxn[idx] = dm * g;
    dgate_raw[idx] = dm * xn[idx] * g * (1.0f - g);
}

__global__ void hc_down_silu_backward_kernel(const float* __restrict__ u_down,
                                             const float* __restrict__ dlo,
                                             float* __restrict__ du_down,
                                             int hc_lr, int hc) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= hc_lr) return;
    du_down[k] = (dlo[k] * silu_grad_f(u_down[k])) / static_cast<float>(hc);
}

// ============================================================================
// 5. Exact LoRA Forward & Backward Kernels (dB, dA, dx_lora)
// ============================================================================

__global__ void lora_shrink_kernel(const float* __restrict__ a, const float* __restrict__ x,
                                   float* __restrict__ z, int rank, int in) {
    const int r = blockIdx.x;
    const int row = blockIdx.y;
    if (r >= rank) return;
    const float* ar = a + static_cast<size_t>(r) * in;
    const float* xr = x + static_cast<size_t>(row) * in;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float sum = 0.0f;
    for (int i = tid; i < in; i += blockDim.x) sum = fmaf(ar[i], xr[i], sum);
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (tid == 0) z[static_cast<size_t>(row) * rank + r] = sum;
}

__global__ void lora_expand_add_kernel(const float* __restrict__ b, const float* __restrict__ z,
                                       float scale, float* __restrict__ y, int rank, int out) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (o >= out) return;
    const float* br = b + static_cast<size_t>(o) * rank;
    const float* zr = z + static_cast<size_t>(row) * rank;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) sum = fmaf(br[r], zr[r], sum);
    y[static_cast<size_t>(row) * out + o] = fmaf(scale, sum, y[static_cast<size_t>(row) * out + o]);
}

// u[row, r] = sum_o B[o, r] * g[row, o]
__global__ void lora_bt_g_kernel(const float* __restrict__ b, const float* __restrict__ g,
                                 float* __restrict__ u, int rank, int out) {
    const int r = blockIdx.x;
    const int row = blockIdx.y;
    if (r >= rank) return;
    const float* gr = g + static_cast<size_t>(row) * out;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float sum = 0.0f;
    for (int o = tid; o < out; o += blockDim.x) {
        sum = fmaf(b[static_cast<size_t>(o) * rank + r], gr[o], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (tid == 0) u[static_cast<size_t>(row) * rank + r] = sum;
}

// grad_b[o, r] += sum_{row} scale * g[row, o] * z[row, r]
__global__ void lora_grad_b_kernel(const float* __restrict__ g, const float* __restrict__ z,
                                   float scale, float* __restrict__ grad_b,
                                   int rows, int out, int rank, bool accum) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(out) * rank;
    if (idx >= total) return;
    const int o = static_cast<int>(idx / rank);
    const int r = static_cast<int>(idx % rank);
    float acc = 0.0f;
    for (int row = 0; row < rows; ++row) {
        acc = fmaf(g[static_cast<size_t>(row) * out + o], z[static_cast<size_t>(row) * rank + r], acc);
    }
    acc *= scale;
    if (accum) grad_b[idx] += acc;
    else grad_b[idx] = acc;
}

// grad_a[r, i] += sum_{row} scale * u[row, r] * x[row, i]
__global__ void lora_grad_a_kernel(const float* __restrict__ u, const float* __restrict__ x,
                                   float scale, float* __restrict__ grad_a,
                                   int rows, int rank, int in, bool accum) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rank) * in;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / in);
    const int i = static_cast<int>(idx % in);
    float acc = 0.0f;
    for (int row = 0; row < rows; ++row) {
        acc = fmaf(u[static_cast<size_t>(row) * rank + r], x[static_cast<size_t>(row) * in + i], acc);
    }
    acc *= scale;
    if (accum) grad_a[idx] += acc;
    else grad_a[idx] = acc;
}

// dx[row, i] += scale * sum_r A[r, i] * u[row, r]
__global__ void lora_dx_kernel(const float* __restrict__ a, const float* __restrict__ u,
                               float scale, float* __restrict__ dx,
                               int rank, int in, bool accum_dx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= in) return;
    const float* ur = u + static_cast<size_t>(row) * rank;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) {
        sum = fmaf(a[static_cast<size_t>(r) * in + i], ur[r], sum);
    }
    const size_t out_idx = static_cast<size_t>(row) * in + i;
    if (accum_dx) dx[out_idx] = fmaf(scale, sum, dx[out_idx]);
    else dx[out_idx] = scale * sum;
}

// ============================================================================
// 6. Frozen Quantized Weight Transposes (Q8_0, BF16, MXFP8 type 46)
// ============================================================================

__global__ void q8_0_transpose_dx_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                         const float* __restrict__ g, float* __restrict__ dx,
                                         bool accumulate) {
    // Strictly deterministic 32x8 tiled reduction: each warp shares one 34-byte Q8_0 block per row.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    if (col < n_in) {
        const size_t blocks_per_row = static_cast<size_t>(n_in) >> 5;
        const int blk_in_row = col >> 5;
        const int elem_in_blk = col & 31;
        for (int r = ty; r < n_out; r += 8) {
            const float gr = g[r];
            if (gr == 0.0f) continue;
            const uint8_t* blk = data + (static_cast<size_t>(r) * blocks_per_row + blk_in_row) * 34u;
            const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float w = f16_to_f32(d_bits) * static_cast<float>(static_cast<int8_t>(blk[2 + elem_in_blk]));
            acc = fmaf(w, gr, acc);
        }
    }
    __shared__ float smem[8][32];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < n_in) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tx];
        if (accumulate) dx[col] += total;
        else dx[col] = total;
    }
}

__global__ void q8_0_forward_ref_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                        const float* __restrict__ x, float* __restrict__ y, bool accum) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float sum = 0.0f;
    for (int col = tid; col < n_in; col += blockDim.x) {
        sum = fmaf(q8_0_read_elem(data, n_in, r, col), x[col], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (tid == 0) {
        if (accum) y[r] += sum;
        else y[r] = sum;
    }
}

__global__ void bf16_transpose_dx_kernel(const uint16_t* __restrict__ data, int n_in, int n_out,
                                         const float* __restrict__ g, float* __restrict__ dx,
                                         bool accumulate) {
    // Strictly deterministic 32x8 tiled reduction: lock-free, coalesced BF16 row reads.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    if (col < n_in) {
        for (int r = ty; r < n_out; r += 8) {
            const float gr = g[r];
            if (gr == 0.0f) continue;
            acc = fmaf(bf16_to_f32(data[static_cast<size_t>(r) * n_in + col]), gr, acc);
        }
    }
    __shared__ float smem[8][32];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < n_in) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tx];
        if (accumulate) dx[col] += total;
        else dx[col] = total;
    }
}

__global__ void bf16_forward_ref_kernel(const uint16_t* __restrict__ data, int n_in, int n_out,
                                        const float* __restrict__ x, float* __restrict__ y, bool accum) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    const uint16_t* row_ptr = data + static_cast<size_t>(r) * n_in;
    float sum = 0.0f;
    for (int col = tid; col < n_in; col += blockDim.x) sum = fmaf(bf16_to_f32(row_ptr[col]), x[col], sum);
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (tid == 0) {
        if (accum) y[r] += sum;
        else y[r] = sum;
    }
}

__global__ void mxfp8_transpose_dx_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                          const float* __restrict__ g, float* __restrict__ dx,
                                          bool accumulate) {
    // Strictly deterministic 32x8 tiled reduction: each warp shares one MXFP8 UE8M0 sub-scale per row.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    if (col < n_in) {
        const size_t blocks_per_row = static_cast<size_t>(n_in) >> 7;
        const int blk_in_row = col >> 7;
        const int in_blk = col & 127;
        const int sub = in_blk >> 5;
        for (int r = ty; r < n_out; r += 8) {
            const float gr = g[r];
            if (gr == 0.0f) continue;
            const uint8_t* blk = data + (static_cast<size_t>(r) * blocks_per_row + blk_in_row) * 132u;
            const float w = e4m3fn_to_f32(blk[4 + in_blk]) * ue8m0_to_f32(blk[sub]);
            acc = fmaf(w, gr, acc);
        }
    }
    __shared__ float smem[8][32];
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < n_in) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tx];
        if (accumulate) dx[col] += total;
        else dx[col] = total;
    }
}

__global__ void mxfp8_forward_ref_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                         const float* __restrict__ x, float* __restrict__ y, bool accum) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float sum = 0.0f;
    for (int col = tid; col < n_in; col += blockDim.x) {
        sum = fmaf(mxfp8_read_elem(data, n_in, r, col), x[col], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    sum = warp_sum(sum);
    if (tid == 0) {
        if (accum) y[r] += sum;
        else y[r] = sum;
    }
}

// ============================================================================
// 7. SwiGLU, RoPE, QSA, GDN, MoE Analytical Backward Kernels
// ============================================================================

__global__ void swiglu_forward_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                      float* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu_f(g[i]) * u[i];
}

__global__ void swiglu_backward_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                       const float* __restrict__ dh, float* __restrict__ dg,
                                       float* __restrict__ du, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i], uv = u[i], dhv = dh[i];
    dg[i] = dhv * uv * silu_grad_f(gv);
    du[i] = dhv * silu_f(gv);
}

// Half-split RoPE matching rego_src/src/models/qwen4exp/kernels/native_rope.cu:64-66.
__global__ void rope_kernel(const float* __restrict__ x, float* __restrict__ out,
                            int rows, int head_dim, int n_rot, int pos, float theta_scale, bool inverse) {
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || pair >= head_dim / 2) return;
    const size_t start = static_cast<size_t>(row) * head_dim;
    if (pair >= n_rot / 2) {
        if (x != out) {
            out[start + 2 * pair] = x[start + 2 * pair];
            out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
        }
        return;
    }
    const float theta = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(pair));
    float s, c;
    sincosf(theta, &s, &c);
    if (inverse) s = -s;
    const float a = x[start + pair];
    const float b = x[start + pair + n_rot / 2];
    out[start + pair] = a * c - b * s;
    out[start + pair + n_rot / 2] = a * s + b * c;
}

__global__ void qsa_gate_backward_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                         const float* __restrict__ dattn_gated, float* __restrict__ dattn,
                                         float* __restrict__ dq_full, int n_head, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_head * head_dim;
    if (i >= total) return;
    const int h = i / head_dim;
    const int d = i % head_dim;
    const size_t gate_idx = static_cast<size_t>(h) * (2 * head_dim) + head_dim + d;
    const float s = sigmoid_f(q_full[gate_idx]);
    const float dy = dattn_gated[i];
    dattn[i] = dy * s;
    dq_full[gate_idx] = dy * attn[i] * s * (1.0f - s);
}

// Single-position GQA attention backward: one block per KV head kvh, looping over its GQA query heads
// in fixed ascending order so self-KV accumulation into dk_rot[kvh] and dv_cur[kvh] is lock-free and bit-exact.
// k_sel, v_sel layout: [n_head_kv][sel_count][head_dim] contiguous FP32.
__global__ void qsa_attn_backward_kernel(const float* __restrict__ q_rot,
                                         const float* __restrict__ k_sel,
                                         const float* __restrict__ v_sel,
                                         const float* __restrict__ dattn,
                                         int n_head, int n_head_kv, int head_dim,
                                         int sel_count, int self_kv_idx,
                                         float* __restrict__ scores_buf,
                                         float* __restrict__ dq_rot,
                                         float* __restrict__ dk_rot,
                                         float* __restrict__ dv_cur) {
    const int kvh = blockIdx.x;
    if (kvh >= n_head_kv) return;
    const int group = n_head / n_head_kv;  // matches qsa_decode_attn_body.inc:150 contiguous GQA grouping
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const float* kh_base = k_sel + static_cast<size_t>(kvh) * sel_count * head_dim;
    const float* vh_base = v_sel + static_cast<size_t>(kvh) * sel_count * head_dim;
    float* dkh = dk_rot + static_cast<size_t>(kvh) * head_dim;
    float* dvh = dv_cur + static_cast<size_t>(kvh) * head_dim;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ float sred[8];
    __shared__ float s_p_self;
    __shared__ float s_ds_self;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        dkh[d] = 0.0f;
        dvh[d] = 0.0f;
    }

    for (int g_idx = 0; g_idx < group; ++g_idx) {
        const int h = kvh * group + g_idx;
        const float* qh = q_rot + static_cast<size_t>(h) * head_dim;
        const float* dah = dattn + static_cast<size_t>(h) * head_dim;
        float* sc = scores_buf + static_cast<size_t>(h) * sel_count;

        // Step 1: recompute exact scores[m] = (q_rot[h] . K[kvh, m]) * scale, track max.
        float max_sc = -1e38f;
        for (int m = warp; m < sel_count; m += nwarps) {
            const float* km = kh_base + static_cast<size_t>(m) * head_dim;
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], km[d], dot);
            dot = warp_sum(dot) * scale;
            if (lane == 0) sc[m] = dot;
            max_sc = fmaxf(max_sc, dot);
        }
        max_sc = warp_max(max_sc);
        if (lane == 0) sred[warp] = max_sc;
        __syncthreads();
        max_sc = lane < nwarps ? sred[lane] : -1e38f;
        max_sc = warp_max(max_sc);
        __syncthreads();

        // Step 2: softmax denominator.
        float sum_exp = 0.0f;
        for (int m = tid; m < sel_count; m += blockDim.x) {
            const float e = expf(sc[m] - max_sc);
            sc[m] = e;
            sum_exp += e;
        }
        sum_exp = warp_sum(sum_exp);
        if (lane == 0) sred[warp] = sum_exp;
        __syncthreads();
        sum_exp = lane < nwarps ? sred[lane] : 0.0f;
        sum_exp = warp_sum(sum_exp);
        __syncthreads();
        const float inv_sum = 1.0f / sum_exp;

        // Step 3: normalize p[m] and compute dot_h = sum_m p[m] * (dattn[h] . V[kvh, m]).
        float dot_h = 0.0f;
        for (int m = warp; m < sel_count; m += nwarps) {
            const float* vm = vh_base + static_cast<size_t>(m) * head_dim;
            float dp = 0.0f;
            for (int d = lane; d < head_dim; d += 32) dp = fmaf(dah[d], vm[d], dp);
            dp = warp_sum(dp);
            const float pm = sc[m] * inv_sum;
            if (lane == 0) {
                sc[m] = pm;
                dot_h += pm * dp;
            }
        }
        dot_h = warp_sum(dot_h);
        if (lane == 0) sred[warp] = dot_h;
        __syncthreads();
        dot_h = lane < nwarps ? sred[lane] : 0.0f;
        dot_h = warp_sum(dot_h);

        // Step 4: compute dscore[m] = p[m] * (dp[m] - dot_h), save p_self & dscore_self, accumulate dq_rot[h, d].
        if (tid == 0) {
            s_p_self = 0.0f;
            s_ds_self = 0.0f;
        }
        __syncthreads();

        // Reuse sc[m] to hold dscore[m] after reading p[m].
        for (int m = warp; m < sel_count; m += nwarps) {
            const float* vm = vh_base + static_cast<size_t>(m) * head_dim;
            float dp = 0.0f;
            for (int d = lane; d < head_dim; d += 32) dp = fmaf(dah[d], vm[d], dp);
            dp = warp_sum(dp);
            if (lane == 0) {
                const float pm = sc[m];
                const float dsm = pm * (dp - dot_h);
                if (m == self_kv_idx) {
                    s_p_self = pm;
                    s_ds_self = dsm;
                }
                sc[m] = dsm;
            }
        }
        __syncthreads();

        // dq_rot[h, d] = scale * sum_m dscore[m] * K[kvh, m, d]
        float* dqh = dq_rot + static_cast<size_t>(h) * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (int m = 0; m < sel_count; ++m) {
                acc = fmaf(sc[m], kh_base[static_cast<size_t>(m) * head_dim + d], acc);
            }
            dqh[d] = acc * scale;
        }

        // Deterministic self-attention accumulation into current token's k_rot[kvh] and v_cur[kvh].
        if (self_kv_idx >= 0 && self_kv_idx < sel_count) {
            const float p_self = s_p_self;
            const float ds_self_sc = s_ds_self * scale;
            for (int d = tid; d < head_dim; d += blockDim.x) {
                dkh[d] = fmaf(ds_self_sc, qh[d], dkh[d]);
                dvh[d] = fmaf(p_self, dah[d], dvh[d]);
            }
        }
        __syncthreads();
    }
}

// GDN output RMSNorm + gate backward: y[h, s] = RMSNorm(o[h], gamma, eps)[s] * act(z[h, s]).
__global__ void gdn_out_norm_gate_backward_kernel(const float* __restrict__ o,
                                                  const float* __restrict__ z,
                                                  const float* __restrict__ gamma,
                                                  const float* __restrict__ dy,
                                                  float* __restrict__ do_out,
                                                  float* __restrict__ dz_out,
                                                  int h_v, int state_size, float eps, bool gate_silu) {
    const int h = blockIdx.x;
    if (h >= h_v) return;
    const size_t off = static_cast<size_t>(h) * state_size;
    const float* oh = o + off;
    const float* zh = z + off;
    const float* dyh = dy + off;
    float* doh = do_out + off;
    float* dzh = dz_out + off;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ float s_oo[8];
    __shared__ float s_dot[8];

    float ss = 0.0f;
    for (int s = tid; s < state_size; s += blockDim.x) ss = fmaf(oh[s], oh[s], ss);
    ss = warp_sum(ss);
    if (lane == 0) s_oo[warp] = ss;
    __syncthreads();
    ss = lane < nwarps ? s_oo[lane] : 0.0f;
    ss = warp_sum(ss);
    const float inv_rms = rsqrtf(ss / static_cast<float>(state_size) + eps);

    float dot = 0.0f;
    for (int s = tid; s < state_size; s += blockDim.x) {
        const float zv = zh[s];
        const float act = gate_silu ? silu_f(zv) : sigmoid_f(zv);
        const float act_d = gate_silu ? silu_grad_f(zv) : act * (1.0f - act);
        const float o_norm = oh[s] * inv_rms * gamma[s];
        dzh[s] = dyh[s] * o_norm * act_d;
        const float do_norm = dyh[s] * act;
        dot = fmaf(do_norm * gamma[s], oh[s], dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) s_dot[warp] = dot;
    __syncthreads();
    dot = lane < nwarps ? s_dot[lane] : 0.0f;
    dot = warp_sum(dot);

    const float coeff = (inv_rms * inv_rms * inv_rms) * (dot / static_cast<float>(state_size));
    for (int s = tid; s < state_size; s += blockDim.x) {
        const float zv = zh[s];
        const float act = gate_silu ? silu_f(zv) : sigmoid_f(zv);
        const float do_norm = dyh[s] * act;
        doh[s] = do_norm * gamma[s] * inv_rms - oh[s] * coeff;
    }
}

// GDN single-step delta-rule recurrence exact backward.
// Forward (native_gdn.cu / fused_gdn.cu, qh = head % h_k, state layout [r][head][col], scale = 1/sqrt(S)):
//   g = exp(gate[h])
//   kv[c] = sum_r state_prev[r, h, c] * k[qh, r]
//   delta[c] = (v[h, c] - g * kv[c]) * beta[h]
//   state_new[r, h, c] = g * state_prev[r, h, c] + k[qh, r] * delta[c]
//   o[h, c] = scale * sum_r state_new[r, h, c] * q[qh, r]
// One block per key/query head qh (loops over value heads head = qh, qh + h_k, ... in fixed ascending
// GGUF interleaved order matching head % h_k == qh, lock-free bit-exact accumulation on dq_out/dk_out).
__global__ void gdn_recurrence_backward_kernel(const float* __restrict__ state_prev,
                                               const float* __restrict__ q,
                                               const float* __restrict__ k,
                                               const float* __restrict__ v,
                                               const float* __restrict__ gate,
                                               const float* __restrict__ beta,
                                               const float* __restrict__ do_in,
                                               int h_k, int h_v, int S,
                                               float* __restrict__ dq_out,
                                               float* __restrict__ dk_out,
                                               float* __restrict__ dv_out,
                                               float* __restrict__ dgate_out,
                                               float* __restrict__ dbeta_out) {
    const int qh = blockIdx.x;
    if (qh >= h_k) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const float scale = rsqrtf(static_cast<float>(S));

    extern __shared__ float smem[];
    float* sq = smem;               // [S]
    float* sk = sq + S;             // [S]
    float* sdo = sk + S;            // [S] scaled do
    float* skv = sdo + S;           // [S]
    float* sdelta = skv + S;        // [S]
    float* sdkv = sdelta + S;       // [S]
    float* sred = sdkv + S;         // [8]

    float* dqh_out = dq_out + static_cast<size_t>(qh) * S;
    float* dkh_out = dk_out + static_cast<size_t>(qh) * S;
    for (int i = tid; i < S; i += blockDim.x) {
        sq[i] = q[static_cast<size_t>(qh) * S + i];
        sk[i] = k[static_cast<size_t>(qh) * S + i];
        dqh_out[i] = 0.0f;
        dkh_out[i] = 0.0f;
    }
    __syncthreads();

    // kq_dot = k[qh] . q[qh] (shared across all value heads mapping to qh)
    float kq = 0.0f;
    for (int r = tid; r < S; r += blockDim.x) kq = fmaf(sk[r], sq[r], kq);
    kq = warp_sum(kq);
    if (lane == 0) sred[warp] = kq;
    __syncthreads();
    kq = lane < nwarps ? sred[lane] : 0.0f;
    kq = warp_sum(kq);
    __syncthreads();

    const size_t row_stride = static_cast<size_t>(h_v) * static_cast<size_t>(S);

    for (int head = qh; head < h_v; head += h_k) {
        const float g_val = expf(gate[head]);
        const float b_val = beta[head];
        const size_t head_off = static_cast<size_t>(head) * static_cast<size_t>(S);

        for (int i = tid; i < S; i += blockDim.x) {
            sdo[i] = do_in[head_off + static_cast<size_t>(i)] * scale;
        }
        __syncthreads();

        // Per column c: compute kv[c], delta[c], ddelta[c] = kq * sdo[c], dv[c], dkv[c],
        // plus partial sums for dg, dbeta, and delta . sdo.
        float dg_part = 0.0f;
        float dbeta_part = 0.0f;
        float delta_do_part = 0.0f;
        for (int c = tid; c < S; c += blockDim.x) {
            const float* sp_p = state_prev + head_off + static_cast<size_t>(c);
            float kv_c = 0.0f;
            float sq_sp_c = 0.0f;  // sum_r state_prev[r, h, c] * q[qh, r]
#pragma unroll 1
            for (int r = 0; r < S; ++r, sp_p += row_stride) {
                const float sp = *sp_p;
                kv_c = fmaf(sp, sk[r], kv_c);
                sq_sp_c = fmaf(sp, sq[r], sq_sp_c);
            }
            const float diff = v[head_off + static_cast<size_t>(c)] - g_val * kv_c;
            const float delta_c = diff * b_val;
            const float do_c = sdo[c];
            const float ddelta_c = kq * do_c;

            skv[c] = kv_c;
            sdelta[c] = delta_c;
            dv_out[head_off + static_cast<size_t>(c)] = ddelta_c * b_val;
            sdkv[c] = -ddelta_c * b_val * g_val;

            dbeta_part = fmaf(ddelta_c, diff, dbeta_part);
            // dg receives g_val * sq_sp_c * do_c (from state_new = g*state_prev + ...)
            // and -ddelta_c * b_val * kv_c (from delta = (v - g*kv)*beta) -> multiplied by d(exp(gate))/dgate = g_val!
            dg_part = fmaf(sq_sp_c, do_c, dg_part);
            dg_part = fmaf(-ddelta_c * b_val, kv_c, dg_part);
            delta_do_part = fmaf(delta_c, do_c, delta_do_part);
        }

        // Reduce dg_part, dbeta_part, delta_do_part across block.
        dg_part = warp_sum(dg_part);
        if (lane == 0) sred[warp] = dg_part;
        __syncthreads();
        dg_part = lane < nwarps ? sred[lane] : 0.0f;
        dg_part = warp_sum(dg_part);
        __syncthreads();

        dbeta_part = warp_sum(dbeta_part);
        if (lane == 0) sred[warp] = dbeta_part;
        __syncthreads();
        dbeta_part = lane < nwarps ? sred[lane] : 0.0f;
        dbeta_part = warp_sum(dbeta_part);
        __syncthreads();

        delta_do_part = warp_sum(delta_do_part);
        if (lane == 0) sred[warp] = delta_do_part;
        __syncthreads();
        delta_do_part = lane < nwarps ? sred[lane] : 0.0f;
        delta_do_part = warp_sum(delta_do_part);
        __syncthreads();

        if (tid == 0) {
            dgate_out[head] = dg_part * g_val;
            dbeta_out[head] = dbeta_part;
        }

        // Per row r: deterministic direct accumulation into dq_out[qh, r] and dk_out[qh, r].
        for (int r = tid; r < S; r += blockDim.x) {
            const float* sp_row = state_prev + static_cast<size_t>(r) * row_stride + head_off;
            float dq_r = 0.0f;
            float dk_r = delta_do_part * sq[r];
            const float kr = sk[r];
            for (int c = 0; c < S; ++c) {
                const float sp = sp_row[c];
                const float s_new = fmaf(g_val, sp, kr * sdelta[c]);
                dq_r = fmaf(s_new, sdo[c], dq_r);
                dk_r = fmaf(sp, sdkv[c], dk_r);
            }
            dqh_out[r] += dq_r;
            dkh_out[r] += dk_r;
        }
        __syncthreads();
    }
}

// L2 norm backward: y = u / sqrt(sum(u^2) + eps) -> du = inv_n * (dy - (inv_n^2 * (dy . u)) * u).
__global__ void l2_norm_backward_kernel(const float* __restrict__ u, const float* __restrict__ dy,
                                        float* __restrict__ du, int n_rows, int n_cols, float eps) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* ur = u + static_cast<size_t>(r) * n_cols;
    const float* dyr = dy + static_cast<size_t>(r) * n_cols;
    float* dur = du + static_cast<size_t>(r) * n_cols;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ float s_uu[8], s_dyu[8];
    float uu = 0.0f, dyu = 0.0f;
    for (int j = tid; j < n_cols; j += blockDim.x) {
        uu = fmaf(ur[j], ur[j], uu);
        dyu = fmaf(dyr[j], ur[j], dyu);
    }
    uu = warp_sum(uu);
    dyu = warp_sum(dyu);
    if (lane == 0) { s_uu[warp] = uu; s_dyu[warp] = dyu; }
    __syncthreads();
    uu = lane < nwarps ? s_uu[lane] : 0.0f;
    dyu = lane < nwarps ? s_dyu[lane] : 0.0f;
    uu = warp_sum(uu);
    dyu = warp_sum(dyu);
    const float inv_n = rsqrtf(uu + eps);
    const float coeff = inv_n * inv_n * inv_n * dyu;
    for (int j = tid; j < n_cols; j += blockDim.x) {
        dur[j] = dyr[j] * inv_n - ur[j] * coeff;
    }
}

__global__ void gdn_pre_backward_kernel(const float* __restrict__ conv_out,
                                        const float* __restrict__ w_conv,
                                        const float* __restrict__ dh_silu,
                                        float* __restrict__ dqkv, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float dconv = dh_silu[c] * silu_grad_f(conv_out[c]);
    // Tap 3 multiplies the current token's qkv[c] (native_gdn_preprocess.cu:61 / fused_gdn.cu:80).
    dqkv[c] = dconv * w_conv[static_cast<size_t>(c) * 4u + 3u];
}

__global__ void gdn_ab_act_backward_kernel(const float* __restrict__ alpha_raw,
                                           const float* __restrict__ dt_bias,
                                           const float* __restrict__ ssm_a,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ dgate,
                                           const float* __restrict__ dbeta,
                                           float* __restrict__ dalpha_raw,
                                           float* __restrict__ dbeta_raw, int h_v) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= h_v) return;
    const float v = alpha_raw[h] + dt_bias[h];
    // d/dv softplus(v) = sigmoid(v) (and 1.0f for v > 20.0f matching gate_softplus clamp).
    const float d_sp = v > 20.0f ? 1.0f : sigmoid_f(v);
    dalpha_raw[h] = dgate[h] * ssm_a[h] * d_sp;
    const float b = beta[h];
    dbeta_raw[h] = dbeta[h] * b * (1.0f - b);
}

// MoE combine -> continuous router weight backward (holding discrete top-K index set router_ids fixed).
__global__ void moe_dw_router_kernel(const float* __restrict__ routed_parts,
                                     const float* __restrict__ dmoe_out,
                                     float* __restrict__ dw_out, int k_active, int n_embd) {
    const int j = blockIdx.x;
    if (j >= k_active) return;
    const float* pj = routed_parts + static_cast<size_t>(j) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) dot = fmaf(pj[d], dmoe_out[d], dot);
    dot = warp_sum(dot);
    if (lane == 0) sdata[warp] = dot;
    __syncthreads();
    dot = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    dot = warp_sum(dot);
    if (tid == 0) dw_out[j] = dot;
}

__global__ void moe_router_softmax_bwd_kernel(const float* __restrict__ router_logits,
                                              const int32_t* __restrict__ router_ids,
                                              const float* __restrict__ router_weights,
                                              const float* __restrict__ dw,
                                              float* __restrict__ dlogits,
                                              int n_expert, int k_active, bool norm_topk) {
    // Single block of 256 threads (n_expert = 256 in Qwen4-35B-A3B; loops cleanly for any n_expert).
    __shared__ float smax[8], ssum[8], s_dot_p;
    __shared__ float s_dp_k[64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    float m = -1e38f;
    for (int e = tid; e < n_expert; e += blockDim.x) m = fmaxf(m, router_logits[e]);
    m = warp_max(m);
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    m = lane < 8 ? smax[lane] : -1e38f;
    m = warp_max(m);

    float s = 0.0f;
    for (int e = tid; e < n_expert; e += blockDim.x) s += expf(router_logits[e] - m);
    s = warp_sum(s);
    if (lane == 0) ssum[warp] = s;
    __syncthreads();
    s = lane < 8 ? ssum[lane] : 0.0f;
    s = warp_sum(s);
    const float inv_s = 1.0f / s;

    if (tid == 0) {
        float sum_pk = 0.0f;
        float dot_w = 0.0f;
        for (int j = 0; j < k_active; ++j) {
            const float pk = expf(router_logits[router_ids[j]] - m) * inv_s;
            sum_pk += pk;
            dot_w += dw[j] * router_weights[j];
        }
        float dot_p = 0.0f;
        for (int j = 0; j < k_active; ++j) {
            const float pk = expf(router_logits[router_ids[j]] - m) * inv_s;
            const float dpk = norm_topk ? (dw[j] - dot_w) / fmaxf(sum_pk, 1e-30f) : dw[j];
            s_dp_k[j] = dpk;
            dot_p += dpk * pk;
        }
        s_dot_p = dot_p;
    }
    __syncthreads();

    const float dot_p = s_dot_p;
    for (int e = tid; e < n_expert; e += blockDim.x) {
        const float pe = expf(router_logits[e] - m) * inv_s;
        float dpe = 0.0f;
        for (int j = 0; j < k_active; ++j) {
            if (router_ids[j] == e) dpe += s_dp_k[j];
        }
        dlogits[e] = pe * (dpe - dot_p);
    }
}

__global__ void shared_gate_backward_kernel(const float* __restrict__ shared_raw,
                                            const float* __restrict__ shared_gate_logit,
                                            const uint16_t* __restrict__ w_gate_inp,
                                            const float* __restrict__ dmoe_out,
                                            float* __restrict__ dy_shared_raw,
                                            float* __restrict__ dmixed,
                                            int n_embd, bool accum_dmixed) {
    // Single block of 256 threads computes dot = shared_raw . dmoe_out, then updates dy_shared_raw & dmixed.
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sdata[8];
    const float g_sig = sigmoid_f(shared_gate_logit[0]);
    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        const float dy = dmoe_out[d];
        dy_shared_raw[d] = g_sig * dy;
        dot = fmaf(shared_raw[d], dy, dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) sdata[warp] = dot;
    __syncthreads();
    dot = lane < (blockDim.x >> 5) ? sdata[lane] : 0.0f;
    dot = warp_sum(dot);
    const float dg_logit = dot * g_sig * (1.0f - g_sig);
    for (int d = tid; d < n_embd; d += blockDim.x) {
        const float contrib = dg_logit * bf16_to_f32(w_gate_inp[d]);
        if (accum_dmixed) dmixed[d] += contrib;
        else dmixed[d] = contrib;
    }
}

__global__ void scale_vec_kernel(const float* __restrict__ src, float alpha, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * alpha;
}

__global__ void l2_norm_sq_kernel(const float* __restrict__ vec, size_t count, float* __restrict__ out_sum) {
    // Strictly deterministic single-block 1024-thread FP64 reduction: lock-free, fixed warp order 0..31.
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    double acc = 0.0;
    for (size_t i = static_cast<size_t>(tid); i < count; i += static_cast<size_t>(blockDim.x)) {
        const double v = static_cast<double>(vec[i]);
        acc += v * v;
    }
    acc = warp_sum_d(acc);
    __shared__ double sdata[32];
    if (lane == 0) sdata[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int w = 0; w < nwarps; ++w) total += sdata[w];
        out_sum[0] = static_cast<float>(total);
    }
}

}  // namespace

// ============================================================================
// Public Launcher Implementations
// ============================================================================

cudaError_t zero_device_floats(float* ptr, size_t count, cudaStream_t stream) {
    if (!ptr || count == 0) return cudaSuccess;
    return cudaMemsetAsync(ptr, 0, count * sizeof(float), stream);
}

cudaError_t launch_legal_ce_loss_and_grad(const float* legal_logits, int n_legal, int target_idx,
                                          float* out_grad, float* out_probs, float* out_loss,
                                          cudaStream_t stream) {
    if (!legal_logits || !out_grad || !out_loss || n_legal <= 0 || target_idx < 0 || target_idx >= n_legal)
        return cudaErrorInvalidValue;
    legal_ce_kernel<<<1, 256, 0, stream>>>(legal_logits, n_legal, target_idx, out_grad, out_probs, out_loss);
    return cudaGetLastError();
}

cudaError_t launch_full_vocab_ce_loss_and_grad(const float* logits, int n_vocab, int target_id,
                                               float* out_grad, float* out_loss, cudaStream_t stream) {
    if (!logits || !out_grad || !out_loss || n_vocab <= 0 || target_id < 0 || target_id >= n_vocab)
        return cudaErrorInvalidValue;
    full_vocab_ce_kernel<<<1, 1024, 0, stream>>>(logits, n_vocab, target_id, out_grad, out_loss);
    return cudaGetLastError();
}

cudaError_t launch_gather_legal_logits(const float* full_logits, const int32_t* legal_ids, int n_legal,
                                       float* out_legal_logits, cudaStream_t stream) {
    if (!full_logits || !legal_ids || !out_legal_logits || n_legal <= 0) return cudaErrorInvalidValue;
    gather_legal_logits_kernel<<<(n_legal + 255) / 256, 256, 0, stream>>>(
        full_logits, legal_ids, n_legal, out_legal_logits);
    return cudaGetLastError();
}

cudaError_t launch_head_i8_backward_dx_sparse(const HeadI8View& head, const int32_t* legal_ids,
                                              const float* g_legal, int n_legal,
                                              float* d_h, bool accumulate, cudaStream_t stream) {
    if (!head.codes || !head.scales || !legal_ids || !g_legal || !d_h || head.n_in <= 0 || n_legal <= 0)
        return cudaErrorInvalidValue;
    if (head.packed_i8p && (head.n_in % 128) != 0) return cudaErrorInvalidValue;
    const int blocks = (head.n_in + 255) / 256;
    if (head.packed_i8p) {
        head_i8_backward_sparse_kernel<true><<<blocks, 256, 0, stream>>>(
            head.codes, head.scales, head.n_in, legal_ids, g_legal, n_legal, d_h, accumulate);
    } else {
        head_i8_backward_sparse_kernel<false><<<blocks, 256, 0, stream>>>(
            head.codes, head.scales, head.n_in, legal_ids, g_legal, n_legal, d_h, accumulate);
    }
    return cudaGetLastError();
}

cudaError_t launch_head_i8_backward_dx_dense(const HeadI8View& head, const float* g_vocab,
                                             float* d_h, bool accumulate, cudaStream_t stream) {
    if (!head.codes || !head.scales || !g_vocab || !d_h || head.n_in <= 0 || head.n_out <= 0)
        return cudaErrorInvalidValue;
    if (head.packed_i8p && (head.n_in % 128) != 0) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const unsigned grid = static_cast<unsigned>((head.n_in + 31) / 32);
    if (head.packed_i8p) {
        head_i8_backward_dense_kernel<true><<<grid, block, 0, stream>>>(
            head.codes, head.scales, head.n_in, head.n_out, g_vocab, d_h, accumulate);
    } else {
        head_i8_backward_dense_kernel<false><<<grid, block, 0, stream>>>(
            head.codes, head.scales, head.n_in, head.n_out, g_vocab, d_h, accumulate);
    }
    return cudaGetLastError();
}

cudaError_t launch_i8p_pack_rows(uint8_t* codes, int n_in, int n_out, cudaStream_t stream) {
    if (!codes || n_in <= 0 || (n_in % 128) != 0 || n_out <= 0) return cudaErrorInvalidValue;
    const int threads = (n_in / 32) < 256 ? (n_in / 32) : 256;
    i8p_pack_rows_kernel<<<n_out, threads, 0, stream>>>(codes, n_in, n_out);
    return cudaGetLastError();
}

cudaError_t launch_head_i8_forward_ref(const HeadI8View& head, const float* h, float* logits,
                                       const int32_t* row_ids, int n_rows, cudaStream_t stream) {
    if (!head.codes || !head.scales || !h || !logits || head.n_in <= 0 || n_rows <= 0)
        return cudaErrorInvalidValue;
    if (head.packed_i8p && (head.n_in % 128) != 0) return cudaErrorInvalidValue;
    if (head.packed_i8p) {
        head_i8_forward_ref_kernel<true><<<n_rows, 256, 0, stream>>>(
            head.codes, head.scales, head.n_in, h, row_ids, n_rows, logits);
    } else {
        head_i8_forward_ref_kernel<false><<<n_rows, 256, 0, stream>>>(
            head.codes, head.scales, head.n_in, h, row_ids, n_rows, logits);
    }
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_backward(const float* x, const float* w, const float* dy,
                                    float* dx, int n_rows, int n_cols, float eps,
                                    bool w_per_row, bool accumulate, cudaStream_t stream) {
    if (!x || !w || !dy || !dx || n_rows <= 0 || n_cols <= 0) return cudaErrorInvalidValue;
    const int threads = n_cols >= 1024 ? 512 : 256;
    rmsnorm_backward_kernel<<<n_rows, threads, 0, stream>>>(
        x, w, dy, dx, n_rows, n_cols, eps, w_per_row, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_hc_write_backward(const float* bo, const float* inj, const float* dR_out,
                                     float* dR, float* dbo, float* dinj,
                                     int n_embd, int hc, bool accum_dR, cudaStream_t stream) {
    if (!bo || !inj || !dR_out || !dR || !dbo || !dinj || n_embd <= 0 || hc <= 0 || hc > 4)
        return cudaErrorInvalidValue;
    hc_write_backward_dr_dbo_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(
        inj, dR_out, dR, dbo, n_embd, hc, accum_dR);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    hc_write_backward_dinj_kernel<<<hc, 256, 0, stream>>>(
        bo, inj, dR_out, dinj, n_embd, hc);
    return cudaGetLastError();
}

cudaError_t launch_hc_read_forward_exact(const float* R_in, const HcHalfWeightsView& w, float eps,
                                         int n_embd, int hc, int hc_lr,
                                         float* rs, float* xn, float* u_down, float* lo, float* gate_raw,
                                         float* mixed_out, float* inj_out, cudaStream_t stream) {
    if (!R_in || !w.w_norm || !w.w_down.codes || !w.w_up.codes || !rs || !xn || !u_down || !lo || !gate_raw)
        return cudaErrorInvalidValue;
    const int D = hc * n_embd;
    hc_norm_streams_kernel<<<hc, 256, 0, stream>>>(R_in, w.w_norm, eps, n_embd, hc, rs, xn);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    hc_matvec_forward_kernel<<<hc_lr, 256, 0, stream>>>(w.w_down, xn, lo, 1.0f / static_cast<float>(hc), true, u_down);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    hc_matvec_forward_kernel<<<D, 256, 0, stream>>>(w.w_up, lo, gate_raw, 1.0f, false, nullptr);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    if (mixed_out) {
        hc_pre_gated_forward_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(xn, gate_raw, mixed_out, n_embd, hc);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (inj_out && w.has_inject && w.w_inject.codes) {
        hc_matvec_forward_kernel<<<hc, 256, 0, stream>>>(w.w_inject, xn, inj_out, 1.0f, false, nullptr);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t launch_hc_read_backward(const float* R_in, const HcHalfWeightsView& w, float eps,
                                    int n_embd, int hc, int hc_lr,
                                    const float* dmixed, const float* dinj,
                                    float* rs, float* xn, float* u_down, float* lo, float* gate_raw,
                                    float* dxn, float* dgate_raw, float* dlo, float* du_down,
                                    float* dR_in, bool accum_dR, cudaStream_t stream) {
    if (!R_in || !dmixed || !dR_in) return cudaErrorInvalidValue;
    const int D = hc * n_embd;
    // Step 1: recompute exact intermediates (rs, xn, u_down, lo, gate_raw) from R_in + frozen HC weights.
    cudaError_t e = launch_hc_read_forward_exact(
        R_in, w, eps, n_embd, hc, hc_lr, rs, xn, u_down, lo, gate_raw, nullptr, nullptr, stream);
    if (e != cudaSuccess) return e;

    // Step 2: backward through mixed = (1/hc) * sum_c xn[c] * sigmoid(gate_raw[c]).
    hc_pre_gated_backward_kernel<<<(D + 255) / 256, 256, 0, stream>>>(xn, gate_raw, dmixed, dxn, dgate_raw, n_embd, hc);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Step 3: dlo = W_up^T @ dgate_raw.
    hc_matvec_transpose_kernel<<<(hc_lr + 255) / 256, 256, 0, stream>>>(w.w_up, dgate_raw, dlo, false);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Step 4: du_down = (dlo * silu'(u_down)) / hc.
    hc_down_silu_backward_kernel<<<(hc_lr + 255) / 256, 256, 0, stream>>>(u_down, dlo, du_down, hc_lr, hc);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Step 5: dxn += W_down^T @ du_down.
    hc_matvec_transpose_kernel<<<(D + 255) / 256, 256, 0, stream>>>(w.w_down, du_down, dxn, true);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Step 6: dxn += W_inject^T @ dinj (present on layer halves, absent on output_hc).
    if (dinj && w.has_inject && w.w_inject.codes) {
        hc_matvec_transpose_kernel<<<(D + 255) / 256, 256, 0, stream>>>(w.w_inject, dinj, dxn, true);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    // Step 7: exact per-stream RMSNorm backward into dR_in.
    return launch_rmsnorm_backward(R_in, w.w_norm, dxn, dR_in, hc, n_embd, eps, true, accum_dR, stream);
}

cudaError_t launch_lora_forward_add(const float* a, const float* b, float scale, int rank, int in, int out,
                                    const float* x, float* y, int rows, float* scratch_z, cudaStream_t stream) {
    if (!a || !b || !x || !y || !scratch_z || rank <= 0 || in <= 0 || out <= 0 || rows <= 0)
        return cudaErrorInvalidValue;
    lora_shrink_kernel<<<dim3(rank, rows), 256, 0, stream>>>(a, x, scratch_z, rank, in);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    lora_expand_add_kernel<<<dim3((out + 255) / 256, rows), 256, 0, stream>>>(b, scratch_z, scale, y, rank, out);
    return cudaGetLastError();
}

cudaError_t launch_lora_backward(const float* a, const float* b, float scale, int rank, int in, int out,
                                 const float* x, const float* g, int rows,
                                 float* grad_a, float* grad_b, float* dx,
                                 bool accum_grad, bool accum_dx,
                                 float* scratch_z, float* scratch_u, cudaStream_t stream) {
    if (!a || !b || !x || !g || !scratch_z || !scratch_u || rank <= 0 || in <= 0 || out <= 0 || rows <= 0)
        return cudaErrorInvalidValue;
    // z = A @ x
    lora_shrink_kernel<<<dim3(rank, rows), 256, 0, stream>>>(a, x, scratch_z, rank, in);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // u = B^T @ g
    lora_bt_g_kernel<<<dim3(rank, rows), 256, 0, stream>>>(b, g, scratch_u, rank, out);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // dB = scale * g @ z^T
    if (grad_b) {
        const size_t nb = static_cast<size_t>(out) * rank;
        lora_grad_b_kernel<<<static_cast<unsigned>((nb + 255) / 256), 256, 0, stream>>>(
            g, scratch_z, scale, grad_b, rows, out, rank, accum_grad);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    // dA = scale * u @ x^T
    if (grad_a) {
        const size_t na = static_cast<size_t>(rank) * in;
        lora_grad_a_kernel<<<static_cast<unsigned>((na + 255) / 256), 256, 0, stream>>>(
            scratch_u, x, scale, grad_a, rows, rank, in, accum_grad);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    // dx_lora = scale * A^T @ u
    if (dx) {
        lora_dx_kernel<<<dim3((in + 255) / 256, rows), 256, 0, stream>>>(a, scratch_u, scale, dx, rank, in, accum_dx);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t launch_q8_0_transpose_dx(const Q8_0WeightView& w, const float* g, float* dx,
                                     bool accumulate, cudaStream_t stream) {
    if (!w.data || !g || !dx || w.n_in <= 0 || (w.n_in % 32) != 0 || w.n_out <= 0) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const unsigned grid = static_cast<unsigned>((w.n_in + 31) / 32);
    q8_0_transpose_dx_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), w.n_in, w.n_out, g, dx, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_q8_0_forward_ref(const Q8_0WeightView& w, const float* x, float* y,
                                    bool accumulate, cudaStream_t stream) {
    if (!w.data || !x || !y || w.n_in <= 0 || (w.n_in % 32) != 0 || w.n_out <= 0) return cudaErrorInvalidValue;
    q8_0_forward_ref_kernel<<<w.n_out, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), w.n_in, w.n_out, x, y, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_bf16_transpose_dx(const Bf16WeightView& w, const float* g, float* dx,
                                     bool accumulate, cudaStream_t stream) {
    if (!w.data || !g || !dx || w.n_in <= 0 || w.n_out <= 0) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const unsigned grid = static_cast<unsigned>((w.n_in + 31) / 32);
    bf16_transpose_dx_kernel<<<grid, block, 0, stream>>>(w.data, w.n_in, w.n_out, g, dx, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_bf16_forward_ref(const Bf16WeightView& w, const float* x, float* y,
                                    bool accumulate, cudaStream_t stream) {
    if (!w.data || !x || !y || w.n_in <= 0 || w.n_out <= 0) return cudaErrorInvalidValue;
    bf16_forward_ref_kernel<<<w.n_out, 256, 0, stream>>>(w.data, w.n_in, w.n_out, x, y, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_mxfp8_transpose_dx(const Mxfp8WeightView& w, const float* g, float* dx,
                                      bool accumulate, cudaStream_t stream) {
    if (!w.data || !g || !dx || w.n_in <= 0 || (w.n_in % 128) != 0 || w.n_out <= 0) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const unsigned grid = static_cast<unsigned>((w.n_in + 31) / 32);
    mxfp8_transpose_dx_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), w.n_in, w.n_out, g, dx, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_mxfp8_forward_ref(const Mxfp8WeightView& w, const float* x, float* y,
                                     bool accumulate, cudaStream_t stream) {
    if (!w.data || !x || !y || w.n_in <= 0 || (w.n_in % 128) != 0 || w.n_out <= 0) return cudaErrorInvalidValue;
    mxfp8_forward_ref_kernel<<<w.n_out, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), w.n_in, w.n_out, x, y, accumulate);
    return cudaGetLastError();
}

cudaError_t launch_swiglu_forward(const float* g, const float* u, float* h, int n, cudaStream_t stream) {
    if (!g || !u || !h || n <= 0) return cudaErrorInvalidValue;
    swiglu_forward_kernel<<<(n + 255) / 256, 256, 0, stream>>>(g, u, h, n);
    return cudaGetLastError();
}

cudaError_t launch_swiglu_backward(const float* g, const float* u, const float* dh,
                                   float* dg, float* du, int n, cudaStream_t stream) {
    if (!g || !u || !dh || !dg || !du || n <= 0) return cudaErrorInvalidValue;
    swiglu_backward_kernel<<<(n + 255) / 256, 256, 0, stream>>>(g, u, dh, dg, du, n);
    return cudaGetLastError();
}

cudaError_t launch_rope_apply_or_transpose(const float* x, float* out, int rows, int head_dim, int n_rot,
                                           int pos, float freq_base, bool inverse, cudaStream_t stream) {
    if (!x || !out || rows <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || n_rot < 0 || n_rot > head_dim || (n_rot % 2) != 0)
        return cudaErrorInvalidValue;
    const float theta_scale = n_rot > 0 ? powf(freq_base, -2.0f / static_cast<float>(n_rot)) : 1.0f;
    const dim3 grid(((head_dim / 2) + 127) / 128, rows);
    rope_kernel<<<grid, 128, 0, stream>>>(x, out, rows, head_dim, n_rot, pos, theta_scale, inverse);
    return cudaGetLastError();
}

cudaError_t launch_qsa_gate_backward(const float* attn, const float* q_full, const float* dattn_gated,
                                     float* dattn, float* dq_full, int n_head, int head_dim, cudaStream_t stream) {
    if (!attn || !q_full || !dattn_gated || !dattn || !dq_full || n_head <= 0 || head_dim <= 0)
        return cudaErrorInvalidValue;
    const int total = n_head * head_dim;
    qsa_gate_backward_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        attn, q_full, dattn_gated, dattn, dq_full, n_head, head_dim);
    return cudaGetLastError();
}

cudaError_t launch_qsa_attn_backward(const float* q_rot, const float* k_sel, const float* v_sel,
                                     const float* dattn, int n_head, int n_head_kv, int head_dim,
                                     int sel_count, int self_kv_idx,
                                     float* scores_scratch, float* dq_rot, float* dk_rot, float* dv_cur,
                                     cudaStream_t stream) {
    if (!q_rot || !k_sel || !v_sel || !dattn || !scores_scratch || !dq_rot || !dk_rot || !dv_cur ||
        n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 || head_dim <= 0 || sel_count <= 0)
        return cudaErrorInvalidValue;
    qsa_attn_backward_kernel<<<n_head_kv, 256, 0, stream>>>(
        q_rot, k_sel, v_sel, dattn, n_head, n_head_kv, head_dim, sel_count, self_kv_idx,
        scores_scratch, dq_rot, dk_rot, dv_cur);
    return cudaGetLastError();
}

cudaError_t launch_gdn_out_norm_gate_backward(const float* o, const float* z, const float* gamma,
                                              const float* dy, float* do_out, float* dz_out,
                                              int h_v, int state_size, float eps, bool gate_silu,
                                              cudaStream_t stream) {
    if (!o || !z || !gamma || !dy || !do_out || !dz_out || h_v <= 0 || state_size <= 0)
        return cudaErrorInvalidValue;
    const int threads = state_size <= 128 ? 128 : 256;
    gdn_out_norm_gate_backward_kernel<<<h_v, threads, 0, stream>>>(
        o, z, gamma, dy, do_out, dz_out, h_v, state_size, eps, gate_silu);
    return cudaGetLastError();
}

cudaError_t launch_gdn_recurrence_backward(const float* state_prev, const float* q, const float* k, const float* v,
                                           const float* gate, const float* beta, const float* do_in,
                                           int h_k, int h_v, int state_size,
                                           float* dq_out, float* dk_out, float* dv_out,
                                           float* dgate_out, float* dbeta_out, cudaStream_t stream) {
    if (!state_prev || !q || !k || !v || !gate || !beta || !do_in ||
        !dq_out || !dk_out || !dv_out || !dgate_out || !dbeta_out ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || state_size <= 0)
        return cudaErrorInvalidValue;
    const int threads = state_size <= 128 ? 128 : 256;
    const size_t smem_bytes = (6u * static_cast<size_t>(state_size) + 8u) * sizeof(float);
    gdn_recurrence_backward_kernel<<<h_k, threads, smem_bytes, stream>>>(
        state_prev, q, k, v, gate, beta, do_in, h_k, h_v, state_size,
        dq_out, dk_out, dv_out, dgate_out, dbeta_out);
    return cudaGetLastError();
}

cudaError_t launch_l2_norm_backward(const float* u, const float* dy, float* du,
                                    int n_rows, int n_cols, float eps, cudaStream_t stream) {
    if (!u || !dy || !du || n_rows <= 0 || n_cols <= 0) return cudaErrorInvalidValue;
    const int threads = n_cols <= 128 ? 128 : 256;
    l2_norm_backward_kernel<<<n_rows, threads, 0, stream>>>(u, dy, du, n_rows, n_cols, eps);
    return cudaGetLastError();
}

cudaError_t launch_gdn_pre_backward(const float* conv_out, const float* w_conv, const float* dh_silu,
                                    float* dqkv, int conv_channels, cudaStream_t stream) {
    if (!conv_out || !w_conv || !dh_silu || !dqkv || conv_channels <= 0) return cudaErrorInvalidValue;
    gdn_pre_backward_kernel<<<(conv_channels + 255) / 256, 256, 0, stream>>>(
        conv_out, w_conv, dh_silu, dqkv, conv_channels);
    return cudaGetLastError();
}

cudaError_t launch_gdn_ab_act_backward(const float* alpha_raw, const float* dt_bias, const float* ssm_a,
                                       const float* beta, const float* dgate, const float* dbeta,
                                       float* dalpha_raw, float* dbeta_raw, int h_v, cudaStream_t stream) {
    if (!alpha_raw || !dt_bias || !ssm_a || !beta || !dgate || !dbeta || !dalpha_raw || !dbeta_raw || h_v <= 0)
        return cudaErrorInvalidValue;
    gdn_ab_act_backward_kernel<<<(h_v + 255) / 256, 256, 0, stream>>>(
        alpha_raw, dt_bias, ssm_a, beta, dgate, dbeta, dalpha_raw, dbeta_raw, h_v);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_weights_backward(const float* router_logits, const int32_t* router_ids,
                                               const float* router_weights, const float* routed_parts,
                                               const float* dmoe_out, int n_expert, int k_active, int n_embd,
                                               bool norm_topk, float* dw_scratch, float* dlogits_out,
                                               cudaStream_t stream) {
    if (!router_logits || !router_ids || !router_weights || !routed_parts || !dmoe_out ||
        !dw_scratch || !dlogits_out || n_expert <= 0 || k_active <= 0 || k_active > 64 || n_embd <= 0)
        return cudaErrorInvalidValue;
    moe_dw_router_kernel<<<k_active, 256, 0, stream>>>(routed_parts, dmoe_out, dw_scratch, k_active, n_embd);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    moe_router_softmax_bwd_kernel<<<1, 256, 0, stream>>>(
        router_logits, router_ids, router_weights, dw_scratch, dlogits_out, n_expert, k_active, norm_topk);
    return cudaGetLastError();
}

cudaError_t launch_shared_gate_backward(const float* shared_raw, const float* shared_gate_logit,
                                        const Bf16WeightView& w_gate_inp, const float* dmoe_out,
                                        float* dy_shared_raw, float* dmixed, bool accum_dmixed,
                                        cudaStream_t stream) {
    if (!shared_raw || !shared_gate_logit || !w_gate_inp.data || !dmoe_out || !dy_shared_raw || !dmixed ||
        w_gate_inp.n_in <= 0)
        return cudaErrorInvalidValue;
    shared_gate_backward_kernel<<<1, 256, 0, stream>>>(
        shared_raw, shared_gate_logit, w_gate_inp.data, dmoe_out, dy_shared_raw, dmixed,
        w_gate_inp.n_in, accum_dmixed);
    return cudaGetLastError();
}

cudaError_t compute_device_l2_norm(const float* vec, size_t count, float* d_scratch, float& out_norm,
                                   cudaStream_t stream) {
    out_norm = 0.0f;
    if (!vec || count == 0 || !d_scratch) return cudaSuccess;
    l2_norm_sq_kernel<<<1, 1024, 0, stream>>>(vec, count, d_scratch);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    float sum_sq = 0.0f;
    e = cudaMemcpyAsync(&sum_sq, d_scratch, sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return e;
    out_norm = std::sqrt(sum_sq > 0.0f ? sum_sq : 0.0f);
    return cudaSuccess;
}

// Helper exposed internally for basalt_lora_train_step.cpp via linker symbol.
cudaError_t launch_scale_vec_internal(const float* src, float alpha, float* dst, int n, cudaStream_t stream) {
    if (!src || !dst || n <= 0) return cudaErrorInvalidValue;
    scale_vec_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, alpha, dst, n);
    return cudaGetLastError();
}

}  // namespace basalt::models::qwen4exp::train
