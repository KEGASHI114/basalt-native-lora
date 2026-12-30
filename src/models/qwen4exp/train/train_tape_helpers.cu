// train_tape_helpers.cu
// CUDA kernels for live Verifier::WindowRecorder ForwardTape recording,
// VRAM-only routed LoRA B transpose, directional FD helpers, and real-35B-weights smooth-STE evaluator.
// Pure ASCII, C++20 / CUDA 12.9+ & 13.0 (sm_120), zero BF16 base weights, zero cudaHostAllocMapped.
#include "basalt/models/qwen4exp/train/train_tape_helpers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::models::qwen4exp::train {
namespace {

constexpr int kBlock = 256;
constexpr int kKvQ8Group = 64;

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ double warp_max_d(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ double sigmoid_d(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    const double ex = exp(x);
    return ex / (1.0 + ex);
}

__device__ __forceinline__ double silu_d(double x) {
    return x * sigmoid_d(x);
}

__device__ __forceinline__ double softplus_d(double x) {
    if (x > 20.0) return x;
    return log1p(exp(x));
}

// ============================================================================
// 1. QSA Paged KV Gather (FP16 and INT8+FP16-scale-per-64) -> FP32 [n_head_kv][sel_count][head_dim]
// ============================================================================

__global__ void tape_gather_qsa_kv_f16_kernel(const uint16_t* __restrict__ k_pool,
                                              const uint16_t* __restrict__ v_pool,
                                              const int32_t* __restrict__ page_table,
                                              const int32_t* __restrict__ sel_ids,
                                              int sel_count, int n_head_kv, int head_dim, int page_size,
                                              float* __restrict__ out_k, float* __restrict__ out_v) {
    const int total = n_head_kv * sel_count * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int tmp = idx / head_dim;
    const int s = tmp % sel_count;
    const int h = tmp / sel_count;
    const int cell = sel_ids[s];
    const long long page = static_cast<long long>(page_table[cell / page_size]);
    if (page < 0) {
        out_k[idx] = 0.0f;
        out_v[idx] = 0.0f;
        return;
    }
    const long long row = (page * n_head_kv + h) * page_size + (cell % page_size);
    const long long off = row * head_dim + d;
    out_k[idx] = f16_to_f32(k_pool[off]);
    out_v[idx] = f16_to_f32(v_pool[off]);
}

__global__ void tape_gather_qsa_kv_i8_kernel(const int8_t* __restrict__ k_q,
                                             const int8_t* __restrict__ v_q,
                                             const uint16_t* __restrict__ k_scale,
                                             const uint16_t* __restrict__ v_scale,
                                             const int32_t* __restrict__ page_table,
                                             const int32_t* __restrict__ sel_ids,
                                             int sel_count, int n_head_kv, int head_dim, int page_size,
                                             float* __restrict__ out_k, float* __restrict__ out_v) {
    const int total = n_head_kv * sel_count * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int tmp = idx / head_dim;
    const int s = tmp % sel_count;
    const int h = tmp / sel_count;
    const int cell = sel_ids[s];
    const long long page = static_cast<long long>(page_table[cell / page_size]);
    if (page < 0) {
        out_k[idx] = 0.0f;
        out_v[idx] = 0.0f;
        return;
    }
    const long long row = (page * n_head_kv + h) * page_size + (cell % page_size);
    const int groups = head_dim / kKvQ8Group;
    const float ks_raw = f16_to_f32(k_scale[row * groups + d / kKvQ8Group]);
    const float vs_raw = f16_to_f32(v_scale[row * groups + d / kKvQ8Group]);
    const float ks = isfinite(ks_raw) ? ks_raw : 0.0f;
    const float vs = isfinite(vs_raw) ? vs_raw : 0.0f;
    out_k[idx] = static_cast<float>(k_q[row * head_dim + d]) * ks;
    out_v[idx] = static_cast<float>(v_q[row * head_dim + d]) * vs;
}

// ============================================================================
// 2. GDN Pre-Intermediates & Untouched-State Recurrence Output o_pre_norm
// ============================================================================

__global__ void tape_gdn_conv_silu_kernel(const float* __restrict__ conv_hist,
                                          const float* __restrict__ qkv,
                                          const float* __restrict__ w_conv,
                                          int C, int qk_dim,
                                          float* __restrict__ out_conv,
                                          float* __restrict__ out_h_silu_qk) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* ch = conv_hist + static_cast<size_t>(c) * 3u;
    const float* wc = w_conv + static_cast<size_t>(c) * 4u;
    const float v = ch[0] * wc[0] + ch[1] * wc[1] + ch[2] * wc[2] + qkv[c] * wc[3];
    out_conv[c] = v;
    if (c < qk_dim) {
        out_h_silu_qk[c] = silu_f(v);
    }
}

__global__ void tape_gdn_ab_raw_kernel(const float* __restrict__ mixed_attn,
                                       const uint16_t* __restrict__ w_alpha,
                                       const uint16_t* __restrict__ w_beta,
                                       int n_embd, int h_v,
                                       float* __restrict__ out_alpha_raw,
                                       float* __restrict__ out_beta_raw) {
    const int h = blockIdx.x;
    if (h >= h_v) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* wa = w_alpha + static_cast<size_t>(h) * n_embd;
    const uint16_t* wb = w_beta + static_cast<size_t>(h) * n_embd;
    float sa = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float x = mixed_attn[i];
        sa = fmaf(bf16_to_f32(wa[i]), x, sa);
        sb = fmaf(bf16_to_f32(wb[i]), x, sb);
    }
    sa = warp_sum_f(sa);
    sb = warp_sum_f(sb);
    __shared__ float s_a[8], s_b[8];
    if (lane == 0) { s_a[warp] = sa; s_b[warp] = sb; }
    __syncthreads();
    const int nw = blockDim.x >> 5;
    sa = lane < nw ? s_a[lane] : 0.0f;
    sb = lane < nw ? s_b[lane] : 0.0f;
    sa = warp_sum_f(sa);
    sb = warp_sum_f(sb);
    if (tid == 0) {
        out_alpha_raw[h] = sa;
        out_beta_raw[h] = sb;
    }
}

// Single-step GDN recurrence reading state_prev[S][HV][S] read-only, writing o_pre_norm[HV][S].
// Matches basalt_lora_backprop.cu::gdn_recurrence_backward_kernel and verify_kernels_gdn.cuh 1:1.
__global__ void tape_gdn_recurrence_o_kernel(const float* __restrict__ state_prev,
                                             const float* __restrict__ h_post_l2,
                                             const float* __restrict__ gate,
                                             const float* __restrict__ beta,
                                             int h_k, int h_v, int S,
                                             float* __restrict__ out_o) {
    const int head = blockIdx.x;
    if (head >= h_v) return;
    const int tid = threadIdx.x;
    const int qh = head % h_k;
    const int qk_heads_dim = h_k * S;
    const float* q_ptr = h_post_l2 + static_cast<size_t>(qh) * S;
    const float* k_ptr = h_post_l2 + static_cast<size_t>(qk_heads_dim) + static_cast<size_t>(qh) * S;
    const float* v_ptr = h_post_l2 + static_cast<size_t>(2 * qk_heads_dim) + static_cast<size_t>(head) * S;
    const float g_val = expf(gate[head]);
    const float b_val = beta[head];
    const float inv_sqrt_s = rsqrtf(static_cast<float>(S));

    __shared__ float sq[256], sk[256];
    for (int r = tid; r < S; r += blockDim.x) {
        sq[r] = q_ptr[r] * inv_sqrt_s;
        sk[r] = k_ptr[r];
    }
    __syncthreads();

    const size_t row_stride = static_cast<size_t>(h_v) * static_cast<size_t>(S);
    const size_t head_off = static_cast<size_t>(head) * static_cast<size_t>(S);
    for (int c = tid; c < S; c += blockDim.x) {
        const float* sp_base = state_prev + head_off + static_cast<size_t>(c);
        float kv = 0.0f;
        const float* sp_p = sp_base;
#pragma unroll 1
        for (int r = 0; r < S; ++r, sp_p += row_stride) {
            kv = fmaf((*sp_p) * g_val, sk[r], kv);
        }
        const float delta = (v_ptr[c] - kv) * b_val;
        float o = 0.0f;
        sp_p = sp_base;
#pragma unroll 1
        for (int r = 0; r < S; ++r, sp_p += row_stride) {
            const float s_new = fmaf(g_val, *sp_p, sk[r] * delta);
            o = fmaf(s_new, sq[r], o);
        }
        out_o[head_off + static_cast<size_t>(c)] = o;
    }
}

// ============================================================================
// 3. Shared Expert Unfused SwiGLU & Scalar Sigmoid Scale
// ============================================================================

__global__ void tape_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fdividef(gate[i], 1.0f + __expf(-gate[i])) * up[i];
}

__global__ void tape_sigmoid_scale_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = __fdividef(1.0f, 1.0f + __expf(-g[0]));
        out[i] *= s;
    }
}

// ============================================================================
// 4. Routed Expert Pointer Resolution & MXFP8 (type 46) Pre-SwiGLU Gate/Up
// ============================================================================

__global__ void tape_resolve_routed_ptrs_kernel(const int32_t* __restrict__ router_ids,
                                                const int32_t* __restrict__ layer_d_res,
                                                const uint8_t* __restrict__ cache_base,
                                                const unsigned long long* __restrict__ slot_off_d,
                                                int64_t blob_stride, int k_active, int n_expert,
                                                uint64_t* __restrict__ out_ptrs) {
    const int j = threadIdx.x;
    if (j >= k_active) return;
    const int e = router_ids[j];
    if (e < 0 || e >= n_expert) {
        out_ptrs[j] = 0ull;
        return;
    }
    const int32_t slot = layer_d_res[e];
    if (slot < 0) {
        out_ptrs[j] = 0ull;
        return;
    }
    const uint64_t off = slot_off_d != nullptr
                             ? static_cast<uint64_t>(slot_off_d[slot])
                             : static_cast<uint64_t>(slot) * static_cast<uint64_t>(blob_stride);
    out_ptrs[j] = reinterpret_cast<uint64_t>(cache_base + off);
}

// Exact OCP E4M3FN byte decode (matches basalt_lora_backprop.cu & moe_tile.cu 1:1).
__device__ __forceinline__ float decode_e4m3fn(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;  // NaN code
    float val;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(mant), -9);
    } else {
        val = ldexpf(static_cast<float>(8 + mant), exp - 10);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float decode_ue8m0(uint8_t e) {
    if (e == 255) return 0.0f;
    if (e == 0) return __uint_as_float(0x00400000u);
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

// Computes y[j, o] = W_mxfp8(ptr[j], row o) . x for BOTH gate (blockIdx.z == 0) and up (blockIdx.z == 1).
// Grid: (n_ff, k_active, 2), Block: 128 threads.
__global__ void tape_mxfp8_routed_gate_up_kernel(const float* __restrict__ x,
                                                 const uint64_t* __restrict__ routed_ptrs,
                                                 int k_active, int n_embd, int n_ff,
                                                 size_t gu_row_bytes, size_t up_off,
                                                 float* __restrict__ out_gate,
                                                 float* __restrict__ out_up) {
    const int o = blockIdx.x;
    const int j = blockIdx.y;
    const int is_up = blockIdx.z;
    if (o >= n_ff || j >= k_active) return;
    const uint64_t ptr_u64 = routed_ptrs[j];
    float* dst = (is_up ? out_up : out_gate) + static_cast<size_t>(j) * n_ff + o;
    if (ptr_u64 == 0ull) {
        if (threadIdx.x == 0) *dst = 0.0f;
        return;
    }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ptr_u64) + (is_up ? up_off : 0u);
    const uint8_t* row_ptr = base + static_cast<size_t>(o) * gu_row_bytes;
    const int n_blocks = n_embd / 128;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float acc = 0.0f;
    for (int blk = warp; blk < n_blocks; blk += (blockDim.x >> 5)) {
        const uint8_t* b = row_ptr + static_cast<size_t>(blk) * 132u;
        const uint8_t* codes = b + 4u;
        for (int sub = 0; sub < 4; ++sub) {
            const float sc = decode_ue8m0(b[sub]);
            const int idx = blk * 128 + sub * 32 + lane;
            const float w = sc * decode_e4m3fn(codes[sub * 32 + lane]);
            acc = fmaf(w, x[idx], acc);
        }
    }
    acc = warp_sum_f(acc);
    __shared__ float sdata[8];
    if (lane == 0) sdata[warp] = acc;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    acc = lane < nw ? sdata[lane] : 0.0f;
    acc = warp_sum_f(acc);
    if (tid == 0) *dst = acc;
}

// ============================================================================
// 5. VRAM-Only Routed LoRA B Transpose, AXPY, and FP64 Dot Product
// ============================================================================

__global__ void transpose_routed_b_kernel(const float* __restrict__ src_b,
                                          float* __restrict__ dst_b,
                                          int n_expert, int n_out, int rank) {
    const size_t total = static_cast<size_t>(n_expert) * n_out * rank;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx % rank);
    const size_t tmp = idx / rank;
    const int j = static_cast<int>(tmp % n_out);
    const int e = static_cast<int>(tmp / n_out);
    const size_t dst_idx = (static_cast<size_t>(e) * rank + r) * n_out + j;
    dst_b[dst_idx] = src_b[idx];
}

__global__ void axpy_f32_kernel(float* __restrict__ y, const float* __restrict__ x, float alpha, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(alpha, x[i], y[i]);
}

__global__ void dot_f64_stage1_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                      size_t n, double* __restrict__ partial) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    double sum = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    sum = warp_sum_d(sum);
    __shared__ double sdata[8];
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) partial[blockIdx.x] = sum;
}

__global__ void dot_f64_stage2_kernel(const double* __restrict__ partial, int n_blocks, double* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    double sum = 0.0;
    for (int i = tid; i < n_blocks; i += blockDim.x) sum += partial[i];
    sum = warp_sum_d(sum);
    __shared__ double sdata[8];
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) *out = sum;
}

__global__ void dequant_q8_0_matrix_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                           float* __restrict__ out_f32) {
    const int blocks_per_row = n_in / 32;
    const size_t total = static_cast<size_t>(n_out) * n_in;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int o = static_cast<int>(idx / n_in);
    const int i = static_cast<int>(idx % n_in);
    const int b = i >> 5;
    const int lane = i & 31;
    const uint8_t* blk = data + (static_cast<size_t>(o) * blocks_per_row + b) * 34u;
    uint16_t d_bits;
    memcpy(&d_bits, blk, sizeof(uint16_t));
    const float d = f16_to_f32(d_bits);
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    out_f32[idx] = d * static_cast<float>(q);
}

// ============================================================================
// 6. Exact FP64 Smooth-STE Forward Helper Kernels (zero FP32 FD cancellation!)
// ============================================================================

__device__ __forceinline__ int i8p_nib_at_d(int b) { return 128 * (b >> 2) + 16 * (b & 3); }
__device__ __forceinline__ int i8p_top_at_d(int b) { return 128 * (b >> 2) + 64 + 8 * (b & 3); }
__device__ __forceinline__ int i8p_low_at_d(int b) { return 128 * (b >> 2) + 96 + 8 * (b & 3); }

__device__ __forceinline__ int8_t i8p_decode_elem_d(const uint8_t* __restrict__ row_ptr, int b, int k) {
    const int p = k >> 3;
    const int half_sel = (k >> 2) & 1;
    const int byte_sel = k & 3;
    const uint32_t nib = reinterpret_cast<const uint32_t*>(row_ptr + i8p_nib_at_d(b))[p];
    const uint32_t top = reinterpret_cast<const uint32_t*>(row_ptr + i8p_top_at_d(b))[p >> 1];
    const uint32_t low = reinterpret_cast<const uint32_t*>(row_ptr + i8p_low_at_d(b))[p >> 1];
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

__device__ __forceinline__ double hc_read_weight_d(const HcMatrixView& m, int r, int c) {
    if (m.format == HcFormat::BF16) {
        const auto* w = static_cast<const uint16_t*>(m.codes);
        return static_cast<double>(bf16_to_f32(w[static_cast<size_t>(r) * m.cols + c]));
    } else if (m.format == HcFormat::HC8) {
        const auto* q = static_cast<const int8_t*>(m.codes);
        const auto* s = static_cast<const uint16_t*>(m.scales);
        const int g = c >> 5;
        return static_cast<double>(q[static_cast<size_t>(r) * m.cols + c]) *
               static_cast<double>(f16_to_f32(s[static_cast<size_t>(r) * m.srow + g]));
    } else {
        const auto* q = static_cast<const uint8_t*>(m.codes);
        const auto* s = static_cast<const uint16_t*>(m.scales);
        return static_cast<double>(decode_e4m3fn(q[static_cast<size_t>(r) * m.cols + c])) *
               static_cast<double>(bf16_to_f32(s[r]));
    }
}

__global__ void f32_to_f64_kernel(const float* __restrict__ src, double* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<double>(src[i]);
}

__global__ void f64_to_f32_kernel(const double* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<float>(src[i]);
}

__global__ void hc_norm_streams_f64_kernel(const double* __restrict__ R_in, const float* __restrict__ w_norm,
                                           double eps, int n_embd, int hc,
                                           double* __restrict__ rs, double* __restrict__ xn) {
    const int c = blockIdx.x;
    if (c >= hc) return;
    const double* rptr = R_in + static_cast<size_t>(c) * n_embd;
    const float* wptr = w_norm + static_cast<size_t>(c) * n_embd;
    double* xptr = xn + static_cast<size_t>(c) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double sdata[8];
    double ss = 0.0;
    for (int d = tid; d < n_embd; d += blockDim.x) ss += rptr[d] * rptr[d];
    ss = warp_sum_d(ss);
    if (lane == 0) sdata[warp] = ss;
    __syncthreads();
    ss = lane < nw ? sdata[lane] : 0.0;
    ss = warp_sum_d(ss);
    const double scale = rsqrt(ss / static_cast<double>(n_embd) + eps);
    if (tid == 0) rs[c] = scale;
    for (int d = tid; d < n_embd; d += blockDim.x) xptr[d] = rptr[d] * scale * static_cast<double>(wptr[d]);
}

__global__ void hc_matvec_f64_kernel(HcMatrixView m, const double* __restrict__ x, double* __restrict__ y,
                                     double post_scale, bool apply_silu, double* __restrict__ pre_silu_out) {
    const int r = blockIdx.x;
    if (r >= m.rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double sdata[8];
    double sum = 0.0;
    for (int c = tid; c < m.cols; c += blockDim.x) sum += hc_read_weight_d(m, r, c) * x[c];
    sum = warp_sum_d(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) {
        const double v = sum * post_scale;
        if (pre_silu_out) pre_silu_out[r] = v;
        y[r] = apply_silu ? silu_d(v) : v;
    }
}

__global__ void hc_pre_gated_f64_kernel(const double* __restrict__ xn, const double* __restrict__ gate_raw,
                                        double* __restrict__ mixed, int n_embd, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    double sum = 0.0;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = static_cast<size_t>(c) * n_embd + d;
        sum += xn[idx] * sigmoid_d(gate_raw[idx]);
    }
    mixed[d] = sum / static_cast<double>(hc);
}

__global__ void hc_write_f64_kernel(double* __restrict__ R, const double* __restrict__ bo,
                                    const double* __restrict__ inj, int n_embd, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = hc * n_embd;
    if (idx >= total) return;
    const int c = idx / n_embd;
    const int d = idx - c * n_embd;
    const double w = 2.0 * sigmoid_d(inj[c] / static_cast<double>(hc));
    R[idx] += w * bo[d];
}

__global__ void q8_0_fwd_f64_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                    const double* __restrict__ x, double* __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    const size_t bpr = static_cast<size_t>(n_in) >> 5;
    __shared__ double sdata[8];
    double sum = 0.0;
    for (int col = tid; col < n_in; col += blockDim.x) {
        const uint8_t* blk = data + (static_cast<size_t>(r) * bpr + (col >> 5)) * 34u;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const double w = static_cast<double>(f16_to_f32(d_bits)) * static_cast<double>(static_cast<int8_t>(blk[2 + (col & 31)]));
        sum += w * x[col];
    }
    sum = warp_sum_d(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) y[r] = sum;
}

__global__ void bf16_fwd_f64_kernel(const uint16_t* __restrict__ data, int n_in, int n_out,
                                    const double* __restrict__ x, double* __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    const uint16_t* rp = data + static_cast<size_t>(r) * n_in;
    __shared__ double sdata[8];
    double sum = 0.0;
    for (int col = tid; col < n_in; col += blockDim.x) sum += static_cast<double>(bf16_to_f32(rp[col])) * x[col];
    sum = warp_sum_d(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) y[r] = sum;
}

__global__ void mxfp8_fwd_f64_kernel(const uint8_t* __restrict__ data, int n_in, int n_out,
                                     const double* __restrict__ x, double* __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    const size_t bpr = static_cast<size_t>(n_in) >> 7;
    __shared__ double sdata[8];
    double sum = 0.0;
    for (int col = tid; col < n_in; col += blockDim.x) {
        const uint8_t* blk = data + (static_cast<size_t>(r) * bpr + (col >> 7)) * 132u;
        const int in_blk = col & 127;
        const double w = static_cast<double>(decode_e4m3fn(blk[4 + in_blk])) *
                         static_cast<double>(decode_ue8m0(blk[in_blk >> 5]));
        sum += w * x[col];
    }
    sum = warp_sum_d(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) y[r] = sum;
}

__global__ void mxfp8_routed_gate_up_f64_kernel(const double* __restrict__ x,
                                                const uint64_t* __restrict__ routed_ptrs,
                                                int k_active, int n_embd, int n_ff,
                                                size_t gu_row_bytes, size_t up_off,
                                                double* __restrict__ out_gate,
                                                double* __restrict__ out_up) {
    const int o = blockIdx.x, j = blockIdx.y, is_up = blockIdx.z;
    if (o >= n_ff || j >= k_active) return;
    const uint64_t ptr_u64 = routed_ptrs[j];
    double* dst = (is_up ? out_up : out_gate) + static_cast<size_t>(j) * n_ff + o;
    if (ptr_u64 == 0ull) {
        if (threadIdx.x == 0) *dst = 0.0;
        return;
    }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ptr_u64) + (is_up ? up_off : 0u);
    const uint8_t* row_ptr = base + static_cast<size_t>(o) * gu_row_bytes;
    const int n_blocks = n_embd / 128;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    double acc = 0.0;
    for (int blk = warp; blk < n_blocks; blk += nw) {
        const uint8_t* b = row_ptr + static_cast<size_t>(blk) * 132u;
        const uint8_t* codes = b + 4u;
        for (int sub = 0; sub < 4; ++sub) {
            const double sc = static_cast<double>(decode_ue8m0(b[sub]));
            const int idx = blk * 128 + sub * 32 + lane;
            const double w = sc * static_cast<double>(decode_e4m3fn(codes[sub * 32 + lane]));
            acc += w * x[idx];
        }
    }
    acc = warp_sum_d(acc);
    __shared__ double sdata[8];
    if (lane == 0) sdata[warp] = acc;
    __syncthreads();
    acc = lane < nw ? sdata[lane] : 0.0;
    acc = warp_sum_d(acc);
    if (tid == 0) *dst = acc;
}

template <bool PackedI8p>
__global__ void head_i8_fwd_f64_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                       int n_in, const double* __restrict__ h,
                                       const int32_t* __restrict__ row_ids, int n_rows,
                                       double* __restrict__ logits) {
    const int idx = blockIdx.x;
    if (idx >= n_rows) return;
    const int r = row_ids ? row_ids[idx] : idx;
    const uint8_t* row_ptr = codes + static_cast<size_t>(r) * n_in;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    double sum = 0.0;
    for (int col = tid; col < n_in; col += blockDim.x) {
        const int8_t q = PackedI8p ? i8p_decode_elem_d(row_ptr, col >> 5, col & 31)
                                   : static_cast<int8_t>(row_ptr[col]);
        sum += static_cast<double>(q) * h[col];
    }
    sum = warp_sum_d(sum);
    __shared__ double sdata[8];
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) logits[idx] = sum * static_cast<double>(scales[r]);
}

__global__ void lora_shrink_f64_kernel(const float* __restrict__ a, const double* __restrict__ d_ua,
                                       double delta, const double* __restrict__ x, double* __restrict__ z,
                                       int rank, int in) {
    const int r = blockIdx.x;
    if (r >= rank) return;
    const float* ar = a + static_cast<size_t>(r) * in;
    const double* uar = d_ua ? (d_ua + static_cast<size_t>(r) * in) : nullptr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double sdata[8];
    double sum = 0.0;
    for (int i = tid; i < in; i += blockDim.x) {
        const double av = static_cast<double>(ar[i]) + (uar ? (delta * uar[i]) : 0.0);
        sum += av * x[i];
    }
    sum = warp_sum_d(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    sum = lane < nw ? sdata[lane] : 0.0;
    sum = warp_sum_d(sum);
    if (tid == 0) z[r] = sum;
}

__global__ void lora_expand_add_f64_kernel(const float* __restrict__ b, const double* __restrict__ d_ub,
                                           double delta, const double* __restrict__ z, double scale,
                                           double* __restrict__ y, int rank, int out) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const float* br = b + static_cast<size_t>(o) * rank;
    const double* ubr = d_ub ? (d_ub + static_cast<size_t>(o) * rank) : nullptr;
    double sum = 0.0;
    for (int r = 0; r < rank; ++r) {
        const double bv = static_cast<double>(br[r]) + (ubr ? (delta * ubr[r]) : 0.0);
        sum += bv * z[r];
    }
    y[o] += scale * sum;
}

__global__ void swiglu_f64_kernel(const double* __restrict__ g, const double* __restrict__ u,
                                  double* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu_d(g[i]) * u[i];
}

__global__ void rmsnorm_f64_kernel(const double* __restrict__ x, const float* __restrict__ w,
                                   double* __restrict__ y, int n_rows, int n_cols, double eps, int stride_x) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const double* xr = x + static_cast<size_t>(r) * stride_x;
    double* yr = y + static_cast<size_t>(r) * n_cols;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double sdata[8];
    double ss = 0.0;
    for (int j = tid; j < n_cols; j += blockDim.x) ss += xr[j] * xr[j];
    ss = warp_sum_d(ss);
    if (lane == 0) sdata[warp] = ss;
    __syncthreads();
    ss = lane < nw ? sdata[lane] : 0.0;
    ss = warp_sum_d(ss);
    const double inv = rsqrt(ss / static_cast<double>(n_cols) + eps);
    for (int j = tid; j < n_cols; j += blockDim.x) yr[j] = xr[j] * inv * static_cast<double>(w[j]);
}

__global__ void rope_f64_kernel(const double* __restrict__ x, double* __restrict__ out,
                                int rows, int head_dim, int n_rot, int pos, float theta_scale_f32) {
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || pair >= head_dim / 2) return;
    const size_t start = static_cast<size_t>(row) * head_dim;
    if (pair >= n_rot / 2) {
        out[start + 2 * pair] = x[start + 2 * pair];
        out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
        return;
    }
    // Match exact FP32 theta angle used by basalt_lora_backprop.cu::rope_kernel!
    const float theta_f = static_cast<float>(pos) * powf(theta_scale_f32, static_cast<float>(pair));
    float sf, cf;
    sincosf(theta_f, &sf, &cf);
    const double s = static_cast<double>(sf), c = static_cast<double>(cf);
    const double a = x[start + pair];
    const double b = x[start + pair + n_rot / 2];
    out[start + pair] = a * c - b * s;
    out[start + pair + n_rot / 2] = a * s + b * c;
}

__global__ void replace_self_kv_f64_kernel(double* __restrict__ k_sel, double* __restrict__ v_sel,
                                           const double* __restrict__ k_rot, const double* __restrict__ v_cur,
                                           int n_head_kv, int sel_count, int head_dim, int self_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_head_kv * head_dim;
    if (idx >= total || self_idx < 0 || self_idx >= sel_count) return;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t dst = (static_cast<size_t>(h) * sel_count + self_idx) * head_dim + d;
    k_sel[dst] = k_rot[idx];
    v_sel[dst] = v_cur[idx];
}

__global__ void qsa_attn_f64_kernel(const double* __restrict__ q_rot, const double* __restrict__ k_sel,
                                    const double* __restrict__ v_sel, int n_head, int n_head_kv,
                                    int head_dim, int sel_count, double* __restrict__ out_attn) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int kvh = h / (n_head / n_head_kv);
    const double* qh = q_rot + static_cast<size_t>(h) * head_dim;
    const double* kh = k_sel + static_cast<size_t>(kvh) * sel_count * head_dim;
    const double* vh = v_sel + static_cast<size_t>(kvh) * sel_count * head_dim;
    double* oh = out_attn + static_cast<size_t>(h) * head_dim;
    const double scale = static_cast<double>(rsqrtf(static_cast<float>(head_dim)));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double s_red[8], s_max, s_sum, s_w;

    double local_max = -1e300;
    for (int s = 0; s < sel_count; ++s) {
        const double* ks = kh + static_cast<size_t>(s) * head_dim;
        double dot = 0.0;
        for (int d = tid; d < head_dim; d += blockDim.x) dot += qh[d] * ks[d];
        dot = warp_sum_d(dot);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        dot = lane < nw ? s_red[lane] : 0.0;
        dot = warp_sum_d(dot);
        if (tid == 0) local_max = fmax(local_max, dot * scale);
        __syncthreads();
    }
    if (tid == 0) { s_max = local_max; s_sum = 0.0; }
    __syncthreads();
    const double max_s = s_max;

    for (int d = tid; d < head_dim; d += blockDim.x) oh[d] = 0.0;
    __syncthreads();

    for (int s = 0; s < sel_count; ++s) {
        const double* ks = kh + static_cast<size_t>(s) * head_dim;
        const double* vs = vh + static_cast<size_t>(s) * head_dim;
        double dot = 0.0;
        for (int d = tid; d < head_dim; d += blockDim.x) dot += qh[d] * ks[d];
        dot = warp_sum_d(dot);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        dot = lane < nw ? s_red[lane] : 0.0;
        dot = warp_sum_d(dot);
        if (tid == 0) {
            const double w = exp(dot * scale - max_s);
            s_w = w;
            s_sum += w;
        }
        __syncthreads();
        const double w = s_w;
        for (int d = tid; d < head_dim; d += blockDim.x) oh[d] += w * vs[d];
        __syncthreads();
    }
    const double inv_sum = 1.0 / s_sum;
    for (int d = tid; d < head_dim; d += blockDim.x) oh[d] *= inv_sum;
}

__global__ void qsa_gate_f64_kernel(const double* __restrict__ attn, const double* __restrict__ q_full,
                                    double* __restrict__ out_gated, int n_head, int head_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_head * head_dim;
    if (idx >= total) return;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const double g = q_full[static_cast<size_t>(h) * (2 * head_dim) + head_dim + d];
    out_gated[idx] = attn[idx] * sigmoid_d(g);
}

__global__ void gdn_conv_silu_f64_kernel(const float* __restrict__ conv_hist, const double* __restrict__ qkv,
                                         const float* __restrict__ w_conv, int C, int qk_dim,
                                         double* __restrict__ out_conv, double* __restrict__ out_h_silu_qk) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* ch = conv_hist + static_cast<size_t>(c) * 3u;
    const float* wc = w_conv + static_cast<size_t>(c) * 4u;
    const double v = static_cast<double>(ch[0]) * static_cast<double>(wc[0]) +
                     static_cast<double>(ch[1]) * static_cast<double>(wc[1]) +
                     static_cast<double>(ch[2]) * static_cast<double>(wc[2]) +
                     qkv[c] * static_cast<double>(wc[3]);
    out_conv[c] = v;
    if (c < qk_dim) out_h_silu_qk[c] = silu_d(v);
}

__global__ void gdn_post_conv_l2_f64_kernel(const double* __restrict__ conv_out, int h_k, int h_v, int S,
                                            double eps, double* __restrict__ h_silu_qk,
                                            double* __restrict__ h_post_l2) {
    const int head = blockIdx.x;
    const int total_qk = 2 * h_k;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    if (head < total_qk) {
        const size_t base = static_cast<size_t>(head) * S;
        double ss = 0.0;
        for (int j = tid; j < S; j += blockDim.x) {
            const double u = silu_d(conv_out[base + j]);
            h_silu_qk[base + j] = u;
            ss += u * u;
        }
        ss = warp_sum_d(ss);
        __shared__ double sdata[8];
        if (lane == 0) sdata[warp] = ss;
        __syncthreads();
        ss = lane < nw ? sdata[lane] : 0.0;
        ss = warp_sum_d(ss);
        const double inv = rsqrt(ss + eps);
        for (int j = tid; j < S; j += blockDim.x) h_post_l2[base + j] = h_silu_qk[base + j] * inv;
    } else if (head < total_qk + h_v) {
        const size_t base = static_cast<size_t>(head) * S;
        for (int j = tid; j < S; j += blockDim.x) h_post_l2[base + j] = silu_d(conv_out[base + j]);
    }
}

__global__ void gdn_ab_act_f64_kernel(const double* __restrict__ alpha_raw, const double* __restrict__ beta_raw,
                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                      double* __restrict__ out_gate, double* __restrict__ out_beta, int h_v) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= h_v) return;
    out_gate[h] = softplus_d(alpha_raw[h] + static_cast<double>(dt_bias[h])) * static_cast<double>(ssm_a[h]);
    out_beta[h] = sigmoid_d(beta_raw[h]);
}

__global__ void gdn_recurrence_o_f64_kernel(const float* __restrict__ state_prev,
                                            const double* __restrict__ h_post_l2,
                                            const double* __restrict__ gate,
                                            const double* __restrict__ beta,
                                            int h_k, int h_v, int S,
                                            double* __restrict__ out_o) {
    const int head = blockIdx.x;
    if (head >= h_v) return;
    const int tid = threadIdx.x;
    const int qh = head % h_k;
    const int qk_heads_dim = h_k * S;
    const double* q_ptr = h_post_l2 + static_cast<size_t>(qh) * S;
    const double* k_ptr = h_post_l2 + static_cast<size_t>(qk_heads_dim) + static_cast<size_t>(qh) * S;
    const double* v_ptr = h_post_l2 + static_cast<size_t>(2 * qk_heads_dim) + static_cast<size_t>(head) * S;
    const double g_val = exp(gate[head]);
    const double b_val = beta[head];
    const double inv_sqrt_s = static_cast<double>(rsqrtf(static_cast<float>(S)));

    __shared__ double sq[256], sk[256];
    for (int r = tid; r < S; r += blockDim.x) {
        sq[r] = q_ptr[r] * inv_sqrt_s;
        sk[r] = k_ptr[r];
    }
    __syncthreads();

    const size_t row_stride = static_cast<size_t>(h_v) * static_cast<size_t>(S);
    const size_t head_off = static_cast<size_t>(head) * static_cast<size_t>(S);
    for (int c = tid; c < S; c += blockDim.x) {
        const float* sp_base = state_prev + head_off + static_cast<size_t>(c);
        double kv = 0.0;
        const float* sp_p = sp_base;
#pragma unroll 1
        for (int r = 0; r < S; ++r, sp_p += row_stride) {
            const double sp = static_cast<double>(*sp_p);
            kv += (sp * g_val) * sk[r];
        }
        const double delta = (v_ptr[c] - kv) * b_val;
        double o = 0.0;
        sp_p = sp_base;
#pragma unroll 1
        for (int r = 0; r < S; ++r, sp_p += row_stride) {
            const double sp = static_cast<double>(*sp_p);
            const double s_new = g_val * sp + sk[r] * delta;
            o += s_new * sq[r];
        }
        out_o[head_off + static_cast<size_t>(c)] = o;
    }
}

__global__ void gdn_out_norm_gate_f64_kernel(const double* __restrict__ o_pre, const double* __restrict__ z,
                                             const float* __restrict__ gamma, int h_v, int S, double eps,
                                             bool gate_silu, double* __restrict__ y_out) {
    const int head = blockIdx.x;
    if (head >= h_v) return;
    const size_t base = static_cast<size_t>(head) * S;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double sdata[8];
    double ss = 0.0;
    for (int j = tid; j < S; j += blockDim.x) ss += o_pre[base + j] * o_pre[base + j];
    ss = warp_sum_d(ss);
    if (lane == 0) sdata[warp] = ss;
    __syncthreads();
    ss = lane < nw ? sdata[lane] : 0.0;
    ss = warp_sum_d(ss);
    const double inv = rsqrt(ss / static_cast<double>(S) + eps);
    for (int j = tid; j < S; j += blockDim.x) {
        const double on = o_pre[base + j] * inv * static_cast<double>(gamma[j]);
        const double zv = z[base + j];
        const double gv = gate_silu ? silu_d(zv) : sigmoid_d(zv);
        y_out[base + j] = on * gv;
    }
}

__global__ void moe_router_weights_f64_kernel(const double* __restrict__ router_logits,
                                              const int32_t* __restrict__ router_ids,
                                              int n_expert, int k_active, bool norm_topk,
                                              double* __restrict__ out_weights) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    __shared__ double smax[8], ssum[8], s_total_exp;
    double m = -1e300;
    for (int e = tid; e < n_expert; e += blockDim.x) m = fmax(m, router_logits[e]);
    m = warp_max_d(m);
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    m = lane < nw ? smax[lane] : -1e300;
    m = warp_max_d(m);
    __syncthreads();
    if (tid == 0) smax[0] = m;
    __syncthreads();
    const double max_l = smax[0];

    double se = 0.0;
    for (int e = tid; e < n_expert; e += blockDim.x) se += exp(router_logits[e] - max_l);
    se = warp_sum_d(se);
    if (lane == 0) ssum[warp] = se;
    __syncthreads();
    se = lane < nw ? ssum[lane] : 0.0;
    se = warp_sum_d(se);
    __syncthreads();
    if (tid == 0) s_total_exp = se;
    __syncthreads();
    const double inv_se = 1.0 / s_total_exp;

    if (tid == 0) {
        double wsum = 0.0;
        for (int j = 0; j < k_active; ++j) {
            const double pj = exp(router_logits[router_ids[j]] - max_l) * inv_se;
            out_weights[j] = pj;
            wsum += pj;
        }
        if (norm_topk && wsum > 0.0) {
            const double inv_w = 1.0 / wsum;
            for (int j = 0; j < k_active; ++j) out_weights[j] *= inv_w;
        }
    }
}

__global__ void moe_combine_f64_kernel(const double* __restrict__ routed_parts,
                                       const double* __restrict__ router_weights,
                                       int k_active, bool has_routed,
                                       const double* __restrict__ shared_raw,
                                       const double* __restrict__ shared_g_logit,
                                       int n_embd, double* __restrict__ out_bo) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    double acc = 0.0;
    if (has_routed) {
        for (int j = 0; j < k_active; ++j) {
            acc += router_weights[j] * routed_parts[static_cast<size_t>(j) * n_embd + d];
        }
    }
    acc += sigmoid_d(shared_g_logit[0]) * shared_raw[d];
    out_bo[d] = acc;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t{255u}; }

struct ArenaCur {
    uint8_t* base = nullptr;
    size_t offset = 0;
    template <class T>
    T* take(size_t count) {
        T* p = base ? reinterpret_cast<T*>(base + offset) : nullptr;
        offset = align256(offset + count * sizeof(T));
        return p;
    }
};

int find_active_slot_idx(const std::vector<TrainLoraSlot>& slots, int layer,
                         TrainTarget target, int expert_id = -1) {
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& s = slots[i];
        if (s.active && s.rank > 0 && s.layer == layer && s.target == target && s.expert_id == expert_id) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

const SmoothStePerturbation* find_perturbation(const std::vector<SmoothStePerturbation>* perts, int slot_idx) {
    if (!perts || slot_idx < 0) return nullptr;
    for (const auto& p : *perts) {
        if (p.slot_idx == slot_idx) return &p;
    }
    return nullptr;
}

inline bool chk(cudaError_t st, const char* what, std::string& err) {
    if (st == cudaSuccess) return true;
    err = std::string("train_tape_helpers: ") + what + ": " + cudaGetErrorString(st);
    return false;
}

bool run_hc_read_f64(const double* R_in, const HcHalfWeightsView& w, double eps, int n_embd, int hc, int hc_lr,
                     double* rs, double* xn, double* u_down, double* lo, double* gate_raw,
                     double* mixed_out, double* inj_out, cudaStream_t stream, std::string& err) {
    const int D = hc * n_embd;
    hc_norm_streams_f64_kernel<<<hc, kBlock, 0, stream>>>(R_in, w.w_norm, eps, n_embd, hc, rs, xn);
    if (!chk(cudaGetLastError(), "hc_norm_streams_f64", err)) return false;
    hc_matvec_f64_kernel<<<hc_lr, kBlock, 0, stream>>>(w.w_down, xn, lo, 1.0 / static_cast<double>(hc), true, u_down);
    if (!chk(cudaGetLastError(), "hc_down_f64", err)) return false;
    hc_matvec_f64_kernel<<<D, kBlock, 0, stream>>>(w.w_up, lo, gate_raw, 1.0, false, nullptr);
    if (!chk(cudaGetLastError(), "hc_up_f64", err)) return false;
    if (mixed_out) {
        hc_pre_gated_f64_kernel<<<(n_embd + kBlock - 1) / kBlock, kBlock, 0, stream>>>(xn, gate_raw, mixed_out, n_embd, hc);
        if (!chk(cudaGetLastError(), "hc_pre_gated_f64", err)) return false;
    }
    if (inj_out && w.has_inject && w.w_inject.codes) {
        hc_matvec_f64_kernel<<<hc, kBlock, 0, stream>>>(w.w_inject, xn, inj_out, 1.0, false, nullptr);
        if (!chk(cudaGetLastError(), "hc_inject_f64", err)) return false;
    }
    return true;
}

bool run_lora_add_f64(const std::vector<TrainLoraSlot>& slots, int slot_idx,
                      const std::vector<SmoothStePerturbation>* perts,
                      const double* x, double* y, double* z_scratch,
                      cudaStream_t stream, std::string& err) {
    if (slot_idx < 0) return true;
    const TrainLoraSlot& s = slots[static_cast<size_t>(slot_idx)];
    const SmoothStePerturbation* p = find_perturbation(perts, slot_idx);
    const double* d_ua = p ? p->d_ua : nullptr;
    const double* d_ub = p ? p->d_ub : nullptr;
    const double delta = p ? p->delta : 0.0;
    lora_shrink_f64_kernel<<<s.rank, kBlock, 0, stream>>>(s.a, d_ua, delta, x, z_scratch, s.rank, s.in);
    if (!chk(cudaGetLastError(), "lora_shrink_f64", err)) return false;
    lora_expand_add_f64_kernel<<<(s.out + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        s.b, d_ub, delta, z_scratch, static_cast<double>(s.scale), y, s.rank, s.out);
    return chk(cudaGetLastError(), "lora_expand_add_f64", err);
}

bool copy_f64_to_f32(const double* src, float* dst, size_t n, cudaStream_t stream, const char* what, std::string& err) {
    if (n == 0) return true;
    f64_to_f32_kernel<<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(src, dst, n);
    return chk(cudaGetLastError(), what, err);
}

bool copy_f32_to_f64(const float* src, double* dst, size_t n, cudaStream_t stream, const char* what, std::string& err) {
    if (n == 0) return true;
    f32_to_f64_kernel<<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(src, dst, n);
    return chk(cudaGetLastError(), what, err);
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

cudaError_t launch_tape_gather_qsa_kv(bool kv_int8,
                                      const uint16_t* k_pool_f16, const uint16_t* v_pool_f16,
                                      const int8_t* k_q_i8, const int8_t* v_q_i8,
                                      const uint16_t* k_scale_f16, const uint16_t* v_scale_f16,
                                      const int32_t* page_table, const int32_t* sel_ids,
                                      int sel_count, int n_head_kv, int head_dim, int page_size,
                                      float* out_k, float* out_v, cudaStream_t stream) {
    if (sel_count <= 0 || n_head_kv <= 0 || head_dim <= 0 || page_size <= 0) return cudaErrorInvalidValue;
    const int total = n_head_kv * sel_count * head_dim;
    const int grid = (total + kBlock - 1) / kBlock;
    if (kv_int8) {
        tape_gather_qsa_kv_i8_kernel<<<grid, kBlock, 0, stream>>>(
            k_q_i8, v_q_i8, k_scale_f16, v_scale_f16, page_table, sel_ids,
            sel_count, n_head_kv, head_dim, page_size, out_k, out_v);
    } else {
        tape_gather_qsa_kv_f16_kernel<<<grid, kBlock, 0, stream>>>(
            k_pool_f16, v_pool_f16, page_table, sel_ids,
            sel_count, n_head_kv, head_dim, page_size, out_k, out_v);
    }
    return cudaGetLastError();
}

cudaError_t launch_tape_gdn_pre_intermediates(const float* conv_hist, const float* qkv,
                                              const float* w_conv, const float* mixed_attn,
                                              const uint16_t* w_alpha_bf16, const uint16_t* w_beta_bf16,
                                              int n_embd, int C, int h_k, int h_v, int state_size,
                                              float* out_conv, float* out_h_silu_qk,
                                              float* out_alpha_raw, float* out_beta_raw,
                                              cudaStream_t stream) {
    const int qk_dim = 2 * h_k * state_size;
    tape_gdn_conv_silu_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        conv_hist, qkv, w_conv, C, qk_dim, out_conv, out_h_silu_qk);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    tape_gdn_ab_raw_kernel<<<h_v, kBlock, 0, stream>>>(
        mixed_attn, w_alpha_bf16, w_beta_bf16, n_embd, h_v, out_alpha_raw, out_beta_raw);
    return cudaGetLastError();
}

cudaError_t launch_tape_gdn_recurrence_o(const float* state_prev, const float* h_post_l2,
                                         const float* gate, const float* beta,
                                         int h_k, int h_v, int state_size,
                                         float* out_o_pre_norm, cudaStream_t stream) {
    const int threads = std::min(256, std::max(32, state_size));
    tape_gdn_recurrence_o_kernel<<<h_v, threads, 0, stream>>>(
        state_prev, h_post_l2, gate, beta, h_k, h_v, state_size, out_o_pre_norm);
    return cudaGetLastError();
}

cudaError_t launch_tape_swiglu_f32(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    tape_swiglu_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(gate, up, out, n);
    return cudaGetLastError();
}

cudaError_t launch_tape_sigmoid_scale_f32(float* out, const float* gate_logit, int n, cudaStream_t stream) {
    tape_sigmoid_scale_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(out, gate_logit, n);
    return cudaGetLastError();
}

cudaError_t launch_tape_resolve_routed_ptrs(const int32_t* router_ids, const int32_t* layer_d_res,
                                            const uint8_t* cache_base, const unsigned long long* slot_off_d,
                                            int64_t blob_stride, int k_active, int n_expert,
                                            uint64_t* out_routed_ptrs, cudaStream_t stream) {
    const int threads = std::min(256, std::max(32, k_active));
    tape_resolve_routed_ptrs_kernel<<<1, threads, 0, stream>>>(
        router_ids, layer_d_res, cache_base, slot_off_d, blob_stride, k_active, n_expert, out_routed_ptrs);
    return cudaGetLastError();
}

cudaError_t launch_tape_mxfp8_routed_gate_up(const float* mixed_ffn, const uint64_t* routed_ptrs,
                                             int k_active, int n_embd, int n_ff,
                                             float* out_routed_gate, float* out_routed_up,
                                             cudaStream_t stream) {
    if (k_active <= 0 || n_ff <= 0 || (n_embd % 128) != 0) return cudaErrorInvalidValue;
    const Mxfp8ExpertLayout L = Mxfp8ExpertLayout::make(n_embd, n_ff);
    dim3 grid(static_cast<unsigned>(n_ff), static_cast<unsigned>(k_active), 2u);
    tape_mxfp8_routed_gate_up_kernel<<<grid, 128, 0, stream>>>(
        mixed_ffn, routed_ptrs, k_active, n_embd, n_ff, L.gu_row, L.up_off, out_routed_gate, out_routed_up);
    return cudaGetLastError();
}

cudaError_t launch_transpose_routed_b_gpu(const float* src_b, float* dst_b,
                                          int n_expert, int n_out, int rank, cudaStream_t stream) {
    const size_t total = static_cast<size_t>(n_expert) * n_out * rank;
    if (total == 0) return cudaSuccess;
    const unsigned blocks = static_cast<unsigned>((total + kBlock - 1) / kBlock);
    transpose_routed_b_kernel<<<blocks, kBlock, 0, stream>>>(src_b, dst_b, n_expert, n_out, rank);
    return cudaGetLastError();
}

cudaError_t launch_axpy_f32(float* y, const float* x, float alpha, size_t n, cudaStream_t stream) {
    if (n == 0) return cudaSuccess;
    const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
    axpy_f32_kernel<<<blocks, kBlock, 0, stream>>>(y, x, alpha, n);
    return cudaGetLastError();
}

cudaError_t compute_device_dot_f64(const float* a, const float* b, size_t n,
                                   double* d_scratch_256, double& out_dot, cudaStream_t stream) {
    if (n == 0) {
        out_dot = 0.0;
        return cudaSuccess;
    }
    const int n_blocks = static_cast<int>(std::min<size_t>(255u, (n + kBlock - 1) / kBlock));
    dot_f64_stage1_kernel<<<n_blocks, kBlock, 0, stream>>>(a, b, n, d_scratch_256);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    dot_f64_stage2_kernel<<<1, kBlock, 0, stream>>>(d_scratch_256, n_blocks, d_scratch_256 + 255);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(&out_dot, d_scratch_256 + 255, sizeof(double), cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(stream);
}

cudaError_t launch_dequant_q8_0_matrix_f32(const Q8_0WeightView& w, float* out_f32, cudaStream_t stream) {
    if (!w.data || !out_f32 || w.n_in <= 0 || w.n_out <= 0 || (w.n_in % 32) != 0) return cudaErrorInvalidValue;
    const size_t total = static_cast<size_t>(w.n_out) * w.n_in;
    const unsigned blocks = static_cast<unsigned>((total + kBlock - 1) / kBlock);
    dequant_q8_0_matrix_kernel<<<blocks, kBlock, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), w.n_in, w.n_out, out_f32);
    return cudaGetLastError();
}

// ============================================================================
// SmoothSteScratch & Real-35B-Weights Smooth-STE Evaluator
// ============================================================================

SmoothSteScratch::~SmoothSteScratch() { release(); }

void SmoothSteScratch::release() {
    if (arena_) {
        cudaFree(arena_);
        arena_ = nullptr;
    }
    bytes_ = 0;
}

bool SmoothSteScratch::init(const TrainGeometry& g, int max_rank_in, int max_kv_cells_in,
                            int max_legal_in, std::string& err) {
    release();
    if (g.n_embd <= 0 || g.hc <= 0 || max_rank_in <= 0 || max_kv_cells_in <= 0 || max_legal_in <= 0) {
        err = "SmoothSteScratch::init: invalid dimensions";
        return false;
    }
    max_rank = max_rank_in;
    max_kv_cells = max_kv_cells_in;
    max_legal = max_legal_in;

    auto carve = [&](uint8_t* base) -> size_t {
        ArenaCur c{base, 0};
        const size_t H = static_cast<size_t>(g.n_embd);
        const size_t D = static_cast<size_t>(g.hc_dim());
        const size_t HC = static_cast<size_t>(g.hc);
        const size_t LR = static_cast<size_t>(g.hc_lr);
        const size_t Q = static_cast<size_t>(g.qsa_q_dim());
        const size_t KV = static_cast<size_t>(g.qsa_kv_dim());
        const size_t C = static_cast<size_t>(g.gdn_conv_channels());
        const size_t ZV = static_cast<size_t>(g.gdn_value_dim());
        const size_t HK = static_cast<size_t>(g.ssm_k_heads);
        const size_t HV = static_cast<size_t>(g.ssm_v_heads);
        const size_t S = static_cast<size_t>(g.ssm_state_size);
        const size_t K = static_cast<size_t>(g.n_expert_used);
        const size_t FF = static_cast<size_t>(g.n_ff);

        R = c.take<double>(D);
        mixed = c.take<double>(H);
        inj = c.take<double>(HC);
        bo = c.take<double>(H);
        rs = c.take<double>(HC);
        xn = c.take<double>(D);
        u_down = c.take<double>(LR);
        lo = c.take<double>(LR);
        gate_raw = c.take<double>(D);
        lora_z = c.take<double>(static_cast<size_t>(max_rank));

        q_full = c.take<double>(2u * Q);
        k_raw = c.take<double>(KV);
        v_cur = c.take<double>(KV);
        q_norm = c.take<double>(Q);
        q_rot = c.take<double>(Q);
        k_norm = c.take<double>(KV);
        k_rot = c.take<double>(KV);
        k_sel = c.take<double>(static_cast<size_t>(g.n_head_kv) * max_kv_cells * g.head_dim);
        v_sel = c.take<double>(static_cast<size_t>(g.n_head_kv) * max_kv_cells * g.head_dim);
        attn_pre = c.take<double>(Q);
        attn_gated = c.take<double>(Q);

        qkv = c.take<double>(C);
        conv_out = c.take<double>(C);
        h_silu_qk = c.take<double>(2u * HK * S);
        h_post_l2 = c.take<double>(C);
        alpha_raw = c.take<double>(HV);
        beta_raw = c.take<double>(HV);
        gate = c.take<double>(HV);
        beta = c.take<double>(HV);
        z = c.take<double>(ZV);
        o_pre = c.take<double>(ZV);
        y_out = c.take<double>(ZV);

        router_logits = c.take<double>(static_cast<size_t>(g.n_expert));
        router_weights = c.take<double>(K);
        routed_gate = c.take<double>(K * FF);
        routed_up = c.take<double>(K * FF);
        routed_h = c.take<double>(K * FF);
        routed_parts = c.take<double>(K * H);
        sh_gate = c.take<double>(FF);
        sh_up = c.take<double>(FF);
        sh_h = c.take<double>(FF);
        sh_raw = c.take<double>(H);
        sh_g_logit = c.take<double>(1);

        legal_logits = c.take<double>(static_cast<size_t>(max_legal));
        return c.offset;
    };

    const size_t total = carve(nullptr);
    void* dev = nullptr;
    if (!chk(cudaMalloc(&dev, total), "SmoothSteScratch cudaMalloc", err)) return false;
    if (!chk(cudaMemset(dev, 0, total), "SmoothSteScratch cudaMemset", err)) {
        cudaFree(dev);
        return false;
    }
    arena_ = static_cast<uint8_t*>(dev);
    bytes_ = total;
    carve(arena_);
    return true;
}

bool eval_smooth_ste_from_layer_start(const TrainGeometry& g,
                                      const HeadI8View& head,
                                      const HcHalfWeightsView& output_hc,
                                      const std::vector<LayerWeightsView>& layer_weights,
                                      const ForwardTape& base_tape,
                                      const std::vector<const float*>& gdn_conv_hist_ptrs,
                                      const std::vector<TrainLoraSlot>& slots,
                                      SmoothSteScratch& sc,
                                      bool include_router_weight_recompute,
                                      bool include_routed_experts,
                                      ForwardTape* out_tape,
                                      double& out_loss_ce,
                                      std::vector<float>& out_legal_logits,
                                      cudaStream_t stream,
                                      std::string& err,
                                      const std::vector<SmoothStePerturbation>* perturbations) {
    if (!base_tape.ready() || !sc.ready()) {
        err = "eval_smooth_ste: tape or scratch not initialized";
        return false;
    }
    const int l_start = base_tape.layer_start();
    const int n_taped = g.n_layers - l_start;
    if (static_cast<int>(layer_weights.size()) != n_taped ||
        static_cast<int>(gdn_conv_hist_ptrs.size()) != n_taped) {
        err = "eval_smooth_ste: layer_weights / gdn_conv_hist_ptrs count mismatch";
        return false;
    }
    if (base_tape.n_legal <= 0 || base_tape.n_legal > sc.max_legal ||
        base_tape.target_legal_idx < 0 || base_tape.target_legal_idx >= base_tape.n_legal) {
        err = "eval_smooth_ste: invalid legal_ids in base_tape";
        return false;
    }

    const size_t D = static_cast<size_t>(g.hc_dim());
    const size_t H = static_cast<size_t>(g.n_embd);
    const size_t HC = static_cast<size_t>(g.hc);

    // Initialize FP64 R from base_tape's R_in_attn at l_start (prefix layers 0..l_start-1 are frozen).
    const LayerTape* lt0 = base_tape.layer(l_start);
    if (!copy_f32_to_f64(lt0->R_in_attn, sc.R, D, stream, "init R_in_attn f64", err)) return false;

    for (int idx = 0; idx < n_taped; ++idx) {
        const int l = l_start + idx;
        const LayerWeightsView& lw = layer_weights[static_cast<size_t>(idx)];
        const LayerTape* blt = base_tape.layer(l);
        LayerTape* olt = out_tape ? out_tape->layer(l) : nullptr;

        // ---- 1. HC Attn Read (FP64) ----
        if (!run_hc_read_f64(sc.R, lw.hc_attn, static_cast<double>(g.rms_eps), g.n_embd, g.hc, g.hc_lr,
                             sc.rs, sc.xn, sc.u_down, sc.lo, sc.gate_raw, sc.mixed, sc.inj, stream, err))
            return false;
        if (olt) {
            if (!copy_f64_to_f32(sc.R, olt->R_in_attn, D, stream, "olt R_in_attn", err) ||
                !copy_f64_to_f32(sc.mixed, olt->mixed_attn, H, stream, "olt mixed_attn", err) ||
                !copy_f64_to_f32(sc.inj, olt->inj_attn, HC, stream, "olt inj_attn", err))
                return false;
        }

        // ---- 2. Mixer (QSA or GDN) in FP64 ----
        if (lw.is_qsa) {
            const int Q = g.qsa_q_dim();
            const int KV = g.qsa_kv_dim();
            q8_0_fwd_f64_kernel<<<lw.w_q.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_q.data), lw.w_q.n_in, lw.w_q.n_out, sc.mixed, sc.q_full);
            q8_0_fwd_f64_kernel<<<lw.w_k.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_k.data), lw.w_k.n_in, lw.w_k.n_out, sc.mixed, sc.k_raw);
            q8_0_fwd_f64_kernel<<<lw.w_v.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_v.data), lw.w_v.n_in, lw.w_v.n_out, sc.mixed, sc.v_cur);
            if (!chk(cudaGetLastError(), "qsa qkv f64", err)) return false;

            if (!run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::Q), perturbations, sc.mixed, sc.q_full, sc.lora_z, stream, err) ||
                !run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::K), perturbations, sc.mixed, sc.k_raw, sc.lora_z, stream, err) ||
                !run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::V), perturbations, sc.mixed, sc.v_cur, sc.lora_z, stream, err))
                return false;

            const float theta_scale = g.n_rot > 0 ? powf(g.rope_freq_base, -2.0f / static_cast<float>(g.n_rot)) : 1.0f;
            rmsnorm_f64_kernel<<<g.n_head, kBlock, 0, stream>>>(sc.q_full, lw.w_q_norm, sc.q_norm, g.n_head, g.head_dim, static_cast<double>(g.rms_eps), 2 * g.head_dim);
            rope_f64_kernel<<<dim3(((g.head_dim / 2) + 127) / 128, g.n_head), 128, 0, stream>>>(sc.q_norm, sc.q_rot, g.n_head, g.head_dim, g.n_rot, blt->pos, theta_scale);
            rmsnorm_f64_kernel<<<g.n_head_kv, kBlock, 0, stream>>>(sc.k_raw, lw.w_k_norm, sc.k_norm, g.n_head_kv, g.head_dim, static_cast<double>(g.rms_eps), g.head_dim);
            rope_f64_kernel<<<dim3(((g.head_dim / 2) + 127) / 128, g.n_head_kv), 128, 0, stream>>>(sc.k_norm, sc.k_rot, g.n_head_kv, g.head_dim, g.n_rot, blt->pos, theta_scale);
            if (!chk(cudaGetLastError(), "qsa norm/rope f64", err)) return false;

            const int sel_count = blt->sel_count;
            if (sel_count <= 0 || sel_count > sc.max_kv_cells) {
                err = "eval_smooth_ste: invalid sel_count";
                return false;
            }
            const size_t kv_elems = static_cast<size_t>(g.n_head_kv) * sel_count * g.head_dim;
            if (!copy_f32_to_f64(blt->k_sel, sc.k_sel, kv_elems, stream, "k_sel f64", err) ||
                !copy_f32_to_f64(blt->v_sel, sc.v_sel, kv_elems, stream, "v_sel f64", err))
                return false;
            if (blt->self_kv_idx >= 0 && blt->self_kv_idx < sel_count) {
                const int tot_kv = g.n_head_kv * g.head_dim;
                replace_self_kv_f64_kernel<<<(tot_kv + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
                    sc.k_sel, sc.v_sel, sc.k_rot, sc.v_cur, g.n_head_kv, sel_count, g.head_dim, blt->self_kv_idx);
                if (!chk(cudaGetLastError(), "replace_self_kv_f64", err)) return false;
            }

            qsa_attn_f64_kernel<<<g.n_head, kBlock, 0, stream>>>(
                sc.q_rot, sc.k_sel, sc.v_sel, g.n_head, g.n_head_kv, g.head_dim, sel_count, sc.attn_pre);
            qsa_gate_f64_kernel<<<(Q + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
                sc.attn_pre, sc.q_full, sc.attn_gated, g.n_head, g.head_dim);
            q8_0_fwd_f64_kernel<<<lw.w_o.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_o.data), lw.w_o.n_in, lw.w_o.n_out, sc.attn_gated, sc.bo);
            if (!chk(cudaGetLastError(), "qsa attn/o f64", err)) return false;

            if (!run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::O), perturbations, sc.attn_gated, sc.bo, sc.lora_z, stream, err))
                return false;

            if (olt) {
                olt->pos = blt->pos;
                olt->sel_count = sel_count;
                olt->self_kv_idx = blt->self_kv_idx;
                if (!copy_f64_to_f32(sc.q_full, olt->q_full, static_cast<size_t>(2 * Q), stream, "olt q_full", err) ||
                    !copy_f64_to_f32(sc.k_raw, olt->k_raw, static_cast<size_t>(KV), stream, "olt k_raw", err) ||
                    !copy_f64_to_f32(sc.v_cur, olt->v_cur, static_cast<size_t>(KV), stream, "olt v_cur", err) ||
                    !copy_f64_to_f32(sc.q_rot, olt->q_rot, static_cast<size_t>(Q), stream, "olt q_rot", err) ||
                    !copy_f64_to_f32(sc.k_rot, olt->k_rot, static_cast<size_t>(KV), stream, "olt k_rot", err) ||
                    !copy_f64_to_f32(sc.attn_pre, olt->attn_pre_gate, static_cast<size_t>(Q), stream, "olt attn_pre", err) ||
                    !copy_f64_to_f32(sc.attn_gated, olt->attn_gated, static_cast<size_t>(Q), stream, "olt attn_gated", err) ||
                    !copy_f64_to_f32(sc.k_sel, olt->k_sel, kv_elems, stream, "olt k_sel", err) ||
                    !copy_f64_to_f32(sc.v_sel, olt->v_sel, kv_elems, stream, "olt v_sel", err))
                    return false;
            }
        } else {
            const int C = g.gdn_conv_channels();
            const int ZV = g.gdn_value_dim();
            const int HK = g.ssm_k_heads;
            const int HV = g.ssm_v_heads;
            const int S = g.ssm_state_size;
            const float* conv_hist = gdn_conv_hist_ptrs[static_cast<size_t>(idx)];
            if (!conv_hist) {
                err = "eval_smooth_ste: null gdn_conv_hist for GDN layer " + std::to_string(l);
                return false;
            }
            q8_0_fwd_f64_kernel<<<lw.w_qkv.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_qkv.data), lw.w_qkv.n_in, lw.w_qkv.n_out, sc.mixed, sc.qkv);
            if (!chk(cudaGetLastError(), "gdn1_qkv", err)) return false;
            q8_0_fwd_f64_kernel<<<lw.w_gate.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_gate.data), lw.w_gate.n_in, lw.w_gate.n_out, sc.mixed, sc.z);
            if (!chk(cudaGetLastError(), "gdn2_gate", err)) return false;
            gdn_conv_silu_f64_kernel<<<(C + kBlock - 1) / kBlock, kBlock, 0, stream>>>(conv_hist, sc.qkv, lw.w_conv, C, 2 * HK * S, sc.conv_out, sc.h_silu_qk);
            if (!chk(cudaGetLastError(), "gdn3_conv", err)) return false;
            bf16_fwd_f64_kernel<<<HV, kBlock, 0, stream>>>(lw.w_alpha.data, g.n_embd, HV, sc.mixed, sc.alpha_raw);
            if (!chk(cudaGetLastError(), "gdn4_alpha", err)) return false;
            bf16_fwd_f64_kernel<<<HV, kBlock, 0, stream>>>(lw.w_beta.data, g.n_embd, HV, sc.mixed, sc.beta_raw);
            if (!chk(cudaGetLastError(), "gdn5_beta", err)) return false;
            gdn_post_conv_l2_f64_kernel<<<2 * HK + HV, std::min(256, std::max(32, S)), 0, stream>>>(sc.conv_out, HK, HV, S, static_cast<double>(g.rms_eps), sc.h_silu_qk, sc.h_post_l2);
            if (!chk(cudaGetLastError(), "gdn6_l2", err)) return false;
            gdn_ab_act_f64_kernel<<<(HV + kBlock - 1) / kBlock, kBlock, 0, stream>>>(sc.alpha_raw, sc.beta_raw, lw.w_dt_bias, lw.w_ssm_a, sc.gate, sc.beta, HV);
            if (!chk(cudaGetLastError(), "gdn7_ab_act", err)) return false;
            gdn_recurrence_o_f64_kernel<<<HV, std::min(256, std::max(32, S)), 0, stream>>>(blt->state_prev, sc.h_post_l2, sc.gate, sc.beta, HK, HV, S, sc.o_pre);
            if (!chk(cudaGetLastError(), "gdn8_rec", err)) return false;
            gdn_out_norm_gate_f64_kernel<<<HV, std::min(256, std::max(32, S)), 0, stream>>>(sc.o_pre, sc.z, lw.w_ssm_norm, HV, S, static_cast<double>(g.rms_eps), g.gdn_gate_silu, sc.y_out);
            if (!chk(cudaGetLastError(), "gdn9_outnorm", err)) return false;
            q8_0_fwd_f64_kernel<<<lw.w_ssm_out.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_ssm_out.data), lw.w_ssm_out.n_in, lw.w_ssm_out.n_out, sc.y_out, sc.bo);
            if (!chk(cudaGetLastError(), "gdn10_ssm_out", err)) return false;

            if (!run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::GdnOut), perturbations, sc.y_out, sc.bo, sc.lora_z, stream, err))
                return false;

            if (olt) {
                const size_t state_n = static_cast<size_t>(S) * HV * S;
                if (!chk(cudaMemcpyAsync(olt->state_prev, blt->state_prev, state_n * sizeof(float), cudaMemcpyDeviceToDevice, stream), "olt state_prev", err) ||
                    !copy_f64_to_f32(sc.qkv, olt->qkv_raw, static_cast<size_t>(C), stream, "olt qkv", err) ||
                    !copy_f64_to_f32(sc.conv_out, olt->conv_out, static_cast<size_t>(C), stream, "olt conv", err) ||
                    !copy_f64_to_f32(sc.h_silu_qk, olt->h_silu_qk, static_cast<size_t>(2 * HK * S), stream, "olt h_silu", err) ||
                    !copy_f64_to_f32(sc.h_post_l2, olt->h_post_l2, static_cast<size_t>(C), stream, "olt h_post_l2", err) ||
                    !copy_f64_to_f32(sc.alpha_raw, olt->alpha_raw, static_cast<size_t>(HV), stream, "olt alpha_raw", err) ||
                    !copy_f64_to_f32(sc.beta_raw, olt->beta_raw, static_cast<size_t>(HV), stream, "olt beta_raw", err) ||
                    !copy_f64_to_f32(sc.gate, olt->gate, static_cast<size_t>(HV), stream, "olt gate", err) ||
                    !copy_f64_to_f32(sc.beta, olt->beta, static_cast<size_t>(HV), stream, "olt beta", err) ||
                    !copy_f64_to_f32(sc.z, olt->z, static_cast<size_t>(ZV), stream, "olt z", err) ||
                    !copy_f64_to_f32(sc.o_pre, olt->o_pre_norm, static_cast<size_t>(ZV), stream, "olt o_pre", err) ||
                    !copy_f64_to_f32(sc.y_out, olt->y_out, static_cast<size_t>(ZV), stream, "olt y_out", err))
                    return false;
            }
        }

        if (olt) {
            if (!copy_f64_to_f32(sc.bo, olt->bo_attn, H, stream, "olt bo_attn", err)) return false;
        }

        // ---- 3. HC Attn Write -> R_in_ffn ----
        hc_write_f64_kernel<<<static_cast<unsigned>((D + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            sc.R, sc.bo, sc.inj, g.n_embd, g.hc);
        if (!chk(cudaGetLastError(), "hc_attn write f64", err)) return false;

        // ---- 4. HC FFN Read ----
        if (!run_hc_read_f64(sc.R, lw.hc_ffn, static_cast<double>(g.rms_eps), g.n_embd, g.hc, g.hc_lr,
                             sc.rs, sc.xn, sc.u_down, sc.lo, sc.gate_raw, sc.mixed, sc.inj, stream, err))
            return false;
        if (olt) {
            if (!copy_f64_to_f32(sc.R, olt->R_in_ffn, D, stream, "olt R_in_ffn", err) ||
                !copy_f64_to_f32(sc.mixed, olt->mixed_ffn, H, stream, "olt mixed_ffn", err) ||
                !copy_f64_to_f32(sc.inj, olt->inj_ffn, HC, stream, "olt inj_ffn", err))
                return false;
        }

        // ---- 5. MoE (Shared Q8_0 + SharedDown LoRA + Top-K MXFP8 Experts + ExpertDown LoRA + Router) ----
        q8_0_fwd_f64_kernel<<<lw.w_shared_gate.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_shared_gate.data), lw.w_shared_gate.n_in, lw.w_shared_gate.n_out, sc.mixed, sc.sh_gate);
        q8_0_fwd_f64_kernel<<<lw.w_shared_up.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_shared_up.data), lw.w_shared_up.n_in, lw.w_shared_up.n_out, sc.mixed, sc.sh_up);
        swiglu_f64_kernel<<<(g.n_ff + kBlock - 1) / kBlock, kBlock, 0, stream>>>(sc.sh_gate, sc.sh_up, sc.sh_h, g.n_ff);
        q8_0_fwd_f64_kernel<<<lw.w_shared_down.n_out, kBlock, 0, stream>>>(static_cast<const uint8_t*>(lw.w_shared_down.data), lw.w_shared_down.n_in, lw.w_shared_down.n_out, sc.sh_h, sc.sh_raw);
        bf16_fwd_f64_kernel<<<1, kBlock, 0, stream>>>(lw.w_shared_gate_inp.data, g.n_embd, 1, sc.mixed, sc.sh_g_logit);
        if (!chk(cudaGetLastError(), "shared expert f64", err)) return false;

        if (!run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::SharedDown), perturbations, sc.sh_h, sc.sh_raw, sc.lora_z, stream, err))
            return false;

        const int K = blt->k_active;
        const bool do_routed = include_routed_experts && blt->has_routed_experts && K > 0;
        if (do_routed) {
            if (include_router_weight_recompute) {
                bf16_fwd_f64_kernel<<<g.n_expert, kBlock, 0, stream>>>(lw.w_router.data, g.n_embd, g.n_expert, sc.mixed, sc.router_logits);
                moe_router_weights_f64_kernel<<<1, kBlock, 0, stream>>>(sc.router_logits, blt->router_ids, g.n_expert, K, g.norm_topk, sc.router_weights);
                if (!chk(cudaGetLastError(), "router f64", err)) return false;
            } else {
                if (!copy_f32_to_f64(blt->router_logits, sc.router_logits, static_cast<size_t>(g.n_expert), stream, "r_logits f64", err) ||
                    !copy_f32_to_f64(blt->router_weights, sc.router_weights, static_cast<size_t>(K), stream, "r_weights f64", err))
                    return false;
            }

            const Mxfp8ExpertLayout L = lw.expert_layout;
            dim3 g_gu(static_cast<unsigned>(g.n_ff), static_cast<unsigned>(K), 2u);
            mxfp8_routed_gate_up_f64_kernel<<<g_gu, 128, 0, stream>>>(
                sc.mixed, blt->routed_ptrs, K, g.n_embd, g.n_ff, L.gu_row, L.up_off, sc.routed_gate, sc.routed_up);
            swiglu_f64_kernel<<<(K * g.n_ff + kBlock - 1) / kBlock, kBlock, 0, stream>>>(sc.routed_gate, sc.routed_up, sc.routed_h, K * g.n_ff);
            if (!chk(cudaGetLastError(), "routed gu f64", err)) return false;

            std::vector<int32_t> h_ids(static_cast<size_t>(K));
            std::vector<uint64_t> h_ptrs(static_cast<size_t>(K));
            if (!chk(cudaMemcpyAsync(h_ids.data(), blt->router_ids, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h router_ids", err) ||
                !chk(cudaMemcpyAsync(h_ptrs.data(), blt->routed_ptrs, static_cast<size_t>(K) * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream), "d2h routed_ptrs", err) ||
                !chk(cudaStreamSynchronize(stream), "sync routed meta", err))
                return false;

            for (int j = 0; j < K; ++j) {
                double* hj = sc.routed_h + static_cast<size_t>(j) * g.n_ff;
                double* pj = sc.routed_parts + static_cast<size_t>(j) * g.n_embd;
                if (h_ptrs[static_cast<size_t>(j)] == 0ull) {
                    if (!chk(cudaMemsetAsync(pj, 0, H * sizeof(double), stream), "zero missing expert part f64", err)) return false;
                    continue;
                }
                const uint8_t* wdown = reinterpret_cast<const uint8_t*>(h_ptrs[static_cast<size_t>(j)]) + L.down_off;
                mxfp8_fwd_f64_kernel<<<g.n_embd, kBlock, 0, stream>>>(wdown, g.n_ff, g.n_embd, hj, pj);
                if (!chk(cudaGetLastError(), "mxfp8 down f64", err)) return false;
                if (!run_lora_add_f64(slots, find_active_slot_idx(slots, l, TrainTarget::ExpertDown, h_ids[static_cast<size_t>(j)]),
                                      perturbations, hj, pj, sc.lora_z, stream, err))
                    return false;
            }
        }

        moe_combine_f64_kernel<<<static_cast<unsigned>((H + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            sc.routed_parts, sc.router_weights, K, do_routed, sc.sh_raw, sc.sh_g_logit, g.n_embd, sc.bo);
        if (!chk(cudaGetLastError(), "moe_combine f64", err)) return false;

        if (olt) {
            olt->k_active = K;
            olt->has_routed_experts = do_routed;
            if (!copy_f64_to_f32(sc.bo, olt->bo_ffn, H, stream, "olt bo_ffn", err) ||
                !copy_f64_to_f32(sc.sh_gate, olt->shared_gate, static_cast<size_t>(g.n_ff), stream, "olt sh_gate", err) ||
                !copy_f64_to_f32(sc.sh_up, olt->shared_up, static_cast<size_t>(g.n_ff), stream, "olt sh_up", err) ||
                !copy_f64_to_f32(sc.sh_raw, olt->shared_raw, H, stream, "olt sh_raw", err) ||
                !copy_f64_to_f32(sc.sh_g_logit, olt->shared_gate_logit, 1, stream, "olt sh_g_logit", err))
                return false;
            if (do_routed) {
                if (!copy_f64_to_f32(sc.router_logits, olt->router_logits, static_cast<size_t>(g.n_expert), stream, "olt r_logits", err) ||
                    !chk(cudaMemcpyAsync(olt->router_ids, blt->router_ids, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream), "olt r_ids", err) ||
                    !copy_f64_to_f32(sc.router_weights, olt->router_weights, static_cast<size_t>(K), stream, "olt r_weights", err) ||
                    !chk(cudaMemcpyAsync(olt->routed_ptrs, blt->routed_ptrs, static_cast<size_t>(K) * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream), "olt r_ptrs", err) ||
                    !copy_f64_to_f32(sc.routed_parts, olt->routed_parts, static_cast<size_t>(K) * H, stream, "olt r_parts", err) ||
                    !copy_f64_to_f32(sc.routed_gate, olt->routed_gate, static_cast<size_t>(K) * g.n_ff, stream, "olt r_gate", err) ||
                    !copy_f64_to_f32(sc.routed_up, olt->routed_up, static_cast<size_t>(K) * g.n_ff, stream, "olt r_up", err))
                    return false;
            }
        }

        // ---- 6. HC FFN Write -> R_{l+1} ----
        hc_write_f64_kernel<<<static_cast<unsigned>((D + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            sc.R, sc.bo, sc.inj, g.n_embd, g.hc);
        if (!chk(cudaGetLastError(), "hc_ffn write f64", err)) return false;
    }

    // ---- 7. Output HC Read + Exact Frozen head_i8 Legal-Action Logits (FP64) ----
    if (!run_hc_read_f64(sc.R, output_hc, static_cast<double>(g.rms_eps), g.n_embd, g.hc, g.hc_lr,
                         sc.rs, sc.xn, sc.u_down, sc.lo, sc.gate_raw, sc.mixed, nullptr, stream, err))
        return false;

    if (head.packed_i8p) {
        head_i8_fwd_f64_kernel<true><<<base_tape.n_legal, kBlock, 0, stream>>>(
            head.codes, head.scales, head.n_in, sc.mixed, base_tape.legal_ids(), base_tape.n_legal, sc.legal_logits);
    } else {
        head_i8_fwd_f64_kernel<false><<<base_tape.n_legal, kBlock, 0, stream>>>(
            head.codes, head.scales, head.n_in, sc.mixed, base_tape.legal_ids(), base_tape.n_legal, sc.legal_logits);
    }
    if (!chk(cudaGetLastError(), "head_i8_fwd_f64", err)) return false;

    if (out_tape) {
        out_tape->n_legal = base_tape.n_legal;
        out_tape->target_legal_idx = base_tape.target_legal_idx;
        out_tape->use_full_vocab_loss = false;
        if (!copy_f64_to_f32(sc.R, out_tape->R_final(), D, stream, "olt R_final", err) ||
            !copy_f64_to_f32(sc.mixed, out_tape->head_mixed(), H, stream, "olt head_mixed", err) ||
            !chk(cudaMemcpyAsync(out_tape->legal_ids(), base_tape.legal_ids(), static_cast<size_t>(base_tape.n_legal) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream), "olt legal_ids", err) ||
            !copy_f64_to_f32(sc.legal_logits, out_tape->legal_logits(), static_cast<size_t>(base_tape.n_legal), stream, "olt legal_logits", err))
            return false;
    }

    // Download exact FP64 legal logits and compute FP64 CE loss (full 53-bit precision at eps = 1e-6!)
    std::vector<double> h_logits_f64(static_cast<size_t>(base_tape.n_legal), 0.0);
    if (!chk(cudaMemcpyAsync(h_logits_f64.data(), sc.legal_logits,
                             static_cast<size_t>(base_tape.n_legal) * sizeof(double),
                             cudaMemcpyDeviceToHost, stream),
             "d2h legal_logits f64", err) ||
        !chk(cudaStreamSynchronize(stream), "sync smooth_ste f64", err))
        return false;

    out_legal_logits.resize(static_cast<size_t>(base_tape.n_legal));
    double max_l = h_logits_f64[0];
    for (int i = 0; i < base_tape.n_legal; ++i) {
        out_legal_logits[static_cast<size_t>(i)] = static_cast<float>(h_logits_f64[static_cast<size_t>(i)]);
        max_l = std::max(max_l, h_logits_f64[static_cast<size_t>(i)]);
    }
    double sum_exp = 0.0;
    for (int i = 0; i < base_tape.n_legal; ++i) {
        sum_exp += std::exp(h_logits_f64[static_cast<size_t>(i)] - max_l);
    }
    const double target_l = h_logits_f64[static_cast<size_t>(base_tape.target_legal_idx)];
    out_loss_ce = (max_l + std::log(sum_exp)) - target_l;
    return true;
}

}  // namespace basalt::models::qwen4exp::train
