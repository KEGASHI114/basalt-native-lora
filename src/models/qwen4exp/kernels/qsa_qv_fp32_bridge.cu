// qsa_qv_fp32_bridge.cu
//
// CUDA implementation of the PR #3919-adapted FP32 Q/V low-rank side-branch
// with isolated Q vs V stream scratch buffers, graph-stable indirect descriptors,
// bit-exact zero-scale pass-through, and single-delta runtime guard enforcement.
//
// License & Provenance:
//   MIT License
//   Derived from Basalt (Copyright (c) 2026 Jesus Gulfo),
//   ReGo2552/basalt-qwen4-lora @ 96a0e4a3591e121f5bcdd8a5f885ed25341b18b7,
//   and adapted from PR #3919 (jesdga95/basalt @ 5f0e2bfb599a9c4fffaa6a98c1b2430111448781).
//
// Target toolchain: nvcc 13.0 + g++ 13.3 on Blackwell sm_120 (C++20).

#include "basalt/models/qwen4exp/kernels/qsa_qv_fp32_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace basalt::models::qwen4exp::lora::r1 {
namespace {

constexpr int kQvThreads = 256;          // PR #3919 thread geometry (8 warps / CTA)
constexpr int kWarpsPerBlock = kQvThreads / 32;

bool check_cuda(cudaError_t status, const char* op, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("Qwen4 R1 Q/V LoRA bridge: ") + op + ": " + cudaGetErrorString(status);
    return false;
}

__device__ __forceinline__ float warp_sum_f32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <class X>
__device__ __forceinline__ float load_x_f32(X v) {
    if constexpr (std::is_same_v<X, float>) {
        return v;
    } else {
        // FP16 raw bits from prefill/qsa.cpp (m.mixed_h); avoids strict-aliasing casts.
        return __half2float(__ushort_as_half(v));
    }
}

// Phase 1: z[t, r] = sum_i A[r, i] * float(x[t, i])
// Reduction order is strictly fixed per (t, r) with 256-stride accumulation + warp/block tree,
// guaranteeing bit-for-bit identity across rows=1 (decode), rows=T (verify), and chunked prefill.
// Unscaled z is stored in the projection's dedicated scratch buffer (Q and V are disjoint).
template <class X>
__global__ void qv_shrink_kernel(const UnifiedDeviceSlot* __restrict__ slot_ptr,
                                 const X* __restrict__ x,
                                 float* __restrict__ scratch,
                                 int n_rows) {
    const UnifiedDeviceSlot slot = *slot_ptr;
    const int t = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (t >= n_rows || slot.rank <= 0 || r >= slot.rank || slot.effective_scale() == 0.0f) return;

    const int in_dim = slot.in_dim;
    const float* __restrict__ a_row = slot.a + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
    const X* __restrict__ x_row = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);

    float sum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < in_dim; i += kQvThreads) {
        sum = fmaf(a_row[i], load_x_f32(x_row[i]), sum);
    }
    sum = warp_sum_f32(sum);

    __shared__ float partial[kWarpsPerBlock];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        const float dot = warp_sum_f32(lane < kWarpsPerBlock ? partial[lane] : 0.0f);
        if (lane == 0) {
            scratch[static_cast<size_t>(t) * static_cast<size_t>(kMaxRank) + static_cast<size_t>(r)] = dot;
        }
    }
}

// Phase 2: y[t, o] = fmaf(effective_scale, sum_r B[o, r] * z[t, r], y[t, o])
// Adapted from PR #3919 (1 thread per output element, 256 outputs per CTA) with ReGo's
// epilogue scale application and strict zero-write bypass when rank == 0 or eff_scale == 0.0f
// (preserving base bit patterns verbatim, including -0.0f).
template <class Y>
__global__ void qv_expand_kernel(const UnifiedDeviceSlot* __restrict__ slot_ptr,
                                 const float* __restrict__ scratch,
                                 Y* __restrict__ y,
                                 int n_rows) {
    const UnifiedDeviceSlot slot = *slot_ptr;
    const float eff_scale = slot.effective_scale();
    const int t = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * kQvThreads + static_cast<int>(threadIdx.x);
    if (t >= n_rows || slot.rank <= 0 || eff_scale == 0.0f || o >= slot.out_dim) return;

    const float* __restrict__ b_row = slot.b + static_cast<size_t>(o) * static_cast<size_t>(slot.rank);
    const float* __restrict__ z_row = scratch + static_cast<size_t>(t) * static_cast<size_t>(kMaxRank);

    float sum = 0.0f;
    for (int r = 0; r < slot.rank; ++r) {
        sum = fmaf(b_row[r], z_row[r], sum);
    }

    Y& dst = y[static_cast<size_t>(t) * static_cast<size_t>(slot.out_dim) + static_cast<size_t>(o)];
    if constexpr (std::is_same_v<Y, float>) {
        dst = fmaf(eff_scale, sum, dst);
    } else {
        // BF16 raw bits from prefill/qsa.cpp (m.Qfb / m.Vb).
        const float base = __bfloat162float(__ushort_as_bfloat16(dst));
        dst = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(eff_scale, sum, base)));
    }
}

}  // namespace

QvBridgeDevice::~QvBridgeDevice() {
    release();
}

void QvBridgeDevice::release() noexcept {
    if (d_slots_) {
        (void) cudaFree(d_slots_);
        d_slots_ = nullptr;
    }
    scratch_ = QvScratchArena{};
    h_slots_.fill(UnifiedDeviceSlot{});
    ready_ = false;
    generation_ = 0;
    runtime_scale_ = 1.0f;
    device_ = -1;
}

bool QvBridgeDevice::init(int device_id, std::string& err) {
    if (d_slots_) {
        err = "Qwen4 R1 Q/V LoRA bridge: already initialized";
        return false;
    }
    int current = -1;
    if (!check_cuda(cudaGetDevice(&current), "cudaGetDevice", err)) return false;
    if (device_id >= 0 && current != device_id) {
        err = "Qwen4 R1 Q/V LoRA bridge: current CUDA device does not match requested device_id";
        return false;
    }

    // Single contiguous allocation: [UnifiedDeviceSlot[20] | q_scratch[512*128] | v_scratch[512*128]].
    // Slot table size is 20 * 48 = 960 B (multiple of 16 B, aligned for FP32 scratch arrays).
    static_assert((sizeof(UnifiedDeviceSlot) * kQvSlotCount) % alignof(float) == 0);
    void* raw = nullptr;
    const size_t total_bytes = fixed_vram_bytes();
    if (!check_cuda(cudaMalloc(&raw, total_bytes), "cudaMalloc", err)) return false;
    if (!check_cuda(cudaMemset(raw, 0, total_bytes), "cudaMemset", err)) {
        (void) cudaFree(raw);
        return false;
    }

    d_slots_ = static_cast<UnifiedDeviceSlot*>(raw);
    auto* scratch_base = reinterpret_cast<float*>(
        static_cast<char*>(raw) + sizeof(UnifiedDeviceSlot) * static_cast<size_t>(kQvSlotCount));
    scratch_.q_scratch = scratch_base;
    scratch_.v_scratch = scratch_base + kQvScratchElemsPerProj;
    scratch_.elems_per_proj = kQvScratchElemsPerProj;

    if (!scratch_.is_disjoint_and_valid()) {
        release();
        err = "Qwen4 R1 Q/V LoRA bridge: Q and V scratch buffers failed disjointness invariant";
        return false;
    }

    h_slots_.fill(UnifiedDeviceSlot{});
    device_ = current;
    generation_ = 0;
    runtime_scale_ = 1.0f;
    ready_ = true;
    return true;
}

bool QvBridgeDevice::bind_table(const QvProjectionBinding* bindings, size_t count, uint64_t generation,
                                float runtime_scale, std::string& err) {
    if (!d_slots_) {
        err = "Qwen4 R1 Q/V LoRA bridge: bind_table called before init";
        return false;
    }
    if (!std::isfinite(runtime_scale)) {
        err = "Qwen4 R1 Q/V LoRA bridge: runtime_scale must be finite";
        return false;
    }
    int current = -1;
    if (!check_cuda(cudaGetDevice(&current), "cudaGetDevice", err)) return false;
    if (current != device_) {
        err = "Qwen4 R1 Q/V LoRA bridge: bind_table on wrong CUDA device";
        return false;
    }

    std::array<UnifiedDeviceSlot, kQvSlotCount> next{};
    for (size_t i = 0; i < count; ++i) {
        if (!bindings) {
            err = "Qwen4 R1 Q/V LoRA bridge: null bindings array with nonzero count";
            return false;
        }
        const QvProjectionBinding& b = bindings[i];
        if (!b.desc.validate(err)) return false;
        if (!is_qv_kind(b.desc.kind)) {
            err = "Qwen4 R1 Q/V LoRA bridge: non-Q/V projection passed to Q/V bridge: " +
                  std::string(projection_name(b.desc.kind));
            return false;
        }
        if (!b.d_a || !b.d_b) {
            err = "Qwen4 R1 Q/V LoRA bridge: null device factor pointer on layer " +
                  std::to_string(b.desc.layer);
            return false;
        }
        const int32_t idx = qv_slot_index(b.desc.layer, b.desc.kind);
        if (idx < 0 || idx >= kQvSlotCount) {
            err = "Qwen4 R1 Q/V LoRA bridge: out-of-range Q/V slot index";
            return false;
        }
        if (next[static_cast<size_t>(idx)].rank != 0) {
            err = "Qwen4 R1 Q/V LoRA bridge: duplicate binding for layer=" +
                  std::to_string(b.desc.layer) + " proj=" + std::string(projection_name(b.desc.kind));
            return false;
        }

        UnifiedDeviceSlot slot{};
        slot.a = b.d_a;
        slot.b = b.d_b;
        slot.entry_scale = b.desc.scale.entry_scale();
        slot.runtime_scale = b.desc.scale.runtime_multiplier * runtime_scale;
        slot.rank = b.desc.scale.rank;
        slot.in_dim = b.desc.in_dim;
        slot.out_dim = b.desc.out_dim;
        slot.generation = static_cast<uint32_t>(generation);
        slot.layer = static_cast<int16_t>(b.desc.layer);
        slot.kind = static_cast<uint8_t>(b.desc.kind);
        slot.flags = 1u;
        next[static_cast<size_t>(idx)] = slot;
    }

    // Wait for all active streams before publishing new descriptors into graph-stable memory.
    ready_ = false;
    if (!check_cuda(cudaDeviceSynchronize(), "join before bind_table", err)) return false;
    if (!check_cuda(cudaMemcpy(d_slots_, next.data(), sizeof(UnifiedDeviceSlot) * kQvSlotCount,
                               cudaMemcpyHostToDevice),
                    "publish Q/V slot table", err) ||
        !check_cuda(cudaDeviceSynchronize(), "join after bind_table", err)) {
        return false;
    }

    h_slots_ = next;
    generation_ = generation;
    runtime_scale_ = runtime_scale;
    ready_ = true;
    return true;
}

bool QvBridgeDevice::set_runtime_scale(float runtime_scale, std::string& err) {
    if (!ready_ || !d_slots_) {
        err = "Qwen4 R1 Q/V LoRA bridge: set_runtime_scale called before init/bind";
        return false;
    }
    if (!std::isfinite(runtime_scale)) {
        err = "Qwen4 R1 Q/V LoRA bridge: runtime_scale must be finite";
        return false;
    }
    auto next = h_slots_;
    for (auto& slot : next) {
        if (slot.rank > 0) slot.runtime_scale = runtime_scale;
    }
    if (!check_cuda(cudaDeviceSynchronize(), "join before set_runtime_scale", err) ||
        !check_cuda(cudaMemcpy(d_slots_, next.data(), sizeof(UnifiedDeviceSlot) * kQvSlotCount,
                               cudaMemcpyHostToDevice),
                    "update Q/V runtime_scale", err) ||
        !check_cuda(cudaDeviceSynchronize(), "join after set_runtime_scale", err)) {
        return false;
    }
    h_slots_ = next;
    runtime_scale_ = runtime_scale;
    return true;
}

bool QvBridgeDevice::may_add(int32_t layer, ProjectionKind kind, void* stream) const {
    const int32_t idx = qv_slot_index(layer, kind);
    if (!ready_ || idx < 0) return false;
    if (h_slots_[static_cast<size_t>(idx)].is_active()) return true;
    cudaStreamCaptureStatus capture{};
    return cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
           capture != cudaStreamCaptureStatusNone;
}

template <class X, class Y>
bool QvBridgeDevice::dispatch_add(int32_t layer, ProjectionKind kind, const X* x, Y* y, int64_t rows,
                                  void* stream, ProjectionDeltaGuard* guard, std::string& err) const {
    const int32_t idx = qv_slot_index(layer, kind);
    if (!ready_ || idx < 0 || !x || !y || rows <= 0) {
        err = "Qwen4 R1 Q/V LoRA bridge: invalid arguments or uninitialized bridge";
        return false;
    }
    if (!scratch_.is_disjoint_and_valid()) {
        err = "Qwen4 R1 Q/V LoRA bridge: Q/V scratch isolation invariant violated";
        return false;
    }
    // Always enforce single-delta guard BEFORE any eager zero-scale skip so double-wiring bugs
    // are caught even when testing scale == 0.0f or base generation.
    if (guard && !guard->try_claim(layer, kind, DeltaOrigin::QsaQvFp32Bridge, err)) {
        return false;
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture{};
    if (!check_cuda(cudaStreamIsCapturing(cs, &capture), "cudaStreamIsCapturing", err)) return false;

    const UnifiedDeviceSlot& hslot = h_slots_[static_cast<size_t>(idx)];
    const bool capturing = (capture != cudaStreamCaptureStatusNone);
    if (!capturing && !hslot.is_active()) {
        // Eager zero-scale or unbound fast path: zero kernel launches, zero writes to y.
        return true;
    }

    const int launch_rank = capturing ? kMaxRank : hslot.rank;
    const ProjectionSpec spec = expected_spec(kind);
    const int in_dim = spec.in_dim;
    const int out_dim = spec.out_dim;
    float* const z_buf = scratch_.buffer_for(kind);
    const UnifiedDeviceSlot* const d_slot = d_slots_ + idx;

    for (int64_t start = 0; start < rows; start += kQvChunkRows) {
        const int n = static_cast<int>(std::min<int64_t>(rows - start, kQvChunkRows));
        const dim3 shrink_grid(static_cast<unsigned>(n), static_cast<unsigned>(launch_rank));
        qv_shrink_kernel<X><<<shrink_grid, kQvThreads, 0, cs>>>(
            d_slot, x + start * static_cast<int64_t>(in_dim), z_buf, n);
        if (!check_cuda(cudaGetLastError(), "qv_shrink_kernel", err)) return false;

        const dim3 expand_grid(static_cast<unsigned>((out_dim + kQvThreads - 1) / kQvThreads),
                               static_cast<unsigned>(n));
        qv_expand_kernel<Y><<<expand_grid, kQvThreads, 0, cs>>>(
            d_slot, z_buf, y + start * static_cast<int64_t>(out_dim), n);
        if (!check_cuda(cudaGetLastError(), "qv_expand_kernel", err)) return false;
    }
    return true;
}

bool QvBridgeDevice::add_f32_f32(int32_t layer, ProjectionKind kind, const float* x, float* y,
                                 int64_t rows, void* stream, ProjectionDeltaGuard* guard,
                                 std::string& err) const {
    return dispatch_add<float, float>(layer, kind, x, y, rows, stream, guard, err);
}

bool QvBridgeDevice::add_f16_f32(int32_t layer, ProjectionKind kind, const uint16_t* x_f16, float* y,
                                 int64_t rows, void* stream, ProjectionDeltaGuard* guard,
                                 std::string& err) const {
    return dispatch_add<uint16_t, float>(layer, kind, x_f16, y, rows, stream, guard, err);
}

bool QvBridgeDevice::add_f16_bf16(int32_t layer, ProjectionKind kind, const uint16_t* x_f16,
                                  uint16_t* y_bf16, int64_t rows, void* stream,
                                  ProjectionDeltaGuard* guard, std::string& err) const {
    return dispatch_add<uint16_t, uint16_t>(layer, kind, x_f16, y_bf16, rows, stream, guard, err);
}

}  // namespace basalt::models::qwen4exp::lora::r1
