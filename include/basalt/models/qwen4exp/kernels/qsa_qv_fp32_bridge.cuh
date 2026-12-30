// qsa_qv_fp32_bridge.cuh
//
// Adapted PR #3919 FP32 Q/V low-rank side-branch with isolated Q vs V stream
// scratch buffers and graph-stable UnifiedDeviceSlot descriptors for ReGo's
// qwen4exp decode, verify-window, and prefill call sites.
//
// License & Provenance:
//   MIT License
//   Derived from Basalt (Copyright (c) 2026 Jesus Gulfo),
//   ReGo2552/basalt-qwen4-lora @ 96a0e4a3591e121f5bcdd8a5f885ed25341b18b7,
//   and adapted from PR #3919 (jesdga95/basalt @ 5f0e2bfb599a9c4fffaa6a98c1b2430111448781).
//
// Host-includable header: intentionally avoids <cuda_runtime.h> so .cpp files
// (layer_run.cpp, record_qsa.cpp, prefill/qsa.cpp) include it with g++ 13.3 cleanly.

#pragma once

#include "basalt/models/qwen4exp/lora/unified_lora_desc.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::lora::r1 {

// Total Q/V slots across all 10 full-attention layers of Qwen4-35B-A3B:
// index = qsa_ordinal_of(layer) * 2 + (kind == QSA_V ? 1 : 0).
inline constexpr int32_t kQvSlotCount = kA3bQsaCount * 2;  // 20 slots (10 Q + 10 V)

// Elements per isolated stream scratch buffer: chunk_rows (512) * max_rank (128) = 65,536 FP32 elems (256 KiB).
inline constexpr size_t kQvScratchElemsPerProj =
    static_cast<size_t>(kQvChunkRows) * static_cast<size_t>(kMaxRank);
inline constexpr size_t kQvScratchBytesPerProj = kQvScratchElemsPerProj * sizeof(float);

// Explicit disjoint scratch layout so concurrent Q (main stream `cs`) and V (side stream `v_.qs_[1]`)
// in Verifier::WindowRecorder::qsa (`qsaf_wide`) can NEVER alias.
struct QvScratchArena {
    float* q_scratch = nullptr;  // dedicated to QSA_Q (stream cs)
    float* v_scratch = nullptr;  // dedicated to QSA_V (stream v_.qs_[1] or cs)
    size_t elems_per_proj = 0;

    bool is_disjoint_and_valid() const noexcept {
        if (!q_scratch || !v_scratch || elems_per_proj < kQvScratchElemsPerProj) return false;
        const uintptr_t q_lo = reinterpret_cast<uintptr_t>(q_scratch);
        const uintptr_t q_hi = q_lo + elems_per_proj * sizeof(float);
        const uintptr_t v_lo = reinterpret_cast<uintptr_t>(v_scratch);
        const uintptr_t v_hi = v_lo + elems_per_proj * sizeof(float);
        return (q_hi <= v_lo) || (v_hi <= q_lo);
    }

    float* buffer_for(ProjectionKind kind) const noexcept {
        if (kind == ProjectionKind::QSA_Q) return q_scratch;
        if (kind == ProjectionKind::QSA_V) return v_scratch;
        return nullptr;
    }
};

// Host-side binding request for one Q or V projection (pointers already resident on GPU,
// e.g. inside ReGo's Device::slots_ weight arena, avoiding any duplicate VRAM weight copy).
struct QvProjectionBinding {
    UnifiedLoraDescriptor desc{};
    const float* d_a = nullptr;  // device FP32 A[rank, in_dim]
    const float* d_b = nullptr;  // device FP32 B[out_dim, rank]
};

// Graph-stable FP32 Q/V bridge bound to a single CUDA device.
// Lifecycle:
//   1. init(device_id, err) allocates the fixed 20-entry UnifiedDeviceSlot table + disjoint Q/V scratch
//      (total ~513 KiB VRAM) BEFORE any CUDA Graph capture.
//   2. bind_table(bindings, count, generation, runtime_scale, err) updates descriptors in place after
//      cudaDeviceSynchronize() — captured graphs automatically observe the new factors & scales on replay.
//   3. set_runtime_scale(runtime_scale, err) toggles 0x / 1x / 2x / -1x scaling live without touching A/B.
//   4. add_f32_f32 / add_f16_f32 / add_f16_bf16 execute the PR #3919-style FP32 low-rank delta and
//      enforce ProjectionDeltaGuard so (layer, QSA_Q) and (layer, QSA_V) can never be double-applied.
class QvBridgeDevice {
public:
    QvBridgeDevice() = default;
    ~QvBridgeDevice();
    QvBridgeDevice(const QvBridgeDevice&) = delete;
    QvBridgeDevice& operator=(const QvBridgeDevice&) = delete;

    static constexpr int32_t qv_slot_index(int32_t layer, ProjectionKind kind) noexcept {
        const int32_t ord = qsa_ordinal_of(layer);
        if (ord < 0 || !is_qv_kind(kind)) return -1;
        return ord * 2 + (kind == ProjectionKind::QSA_V ? 1 : 0);
    }

    static constexpr size_t fixed_vram_bytes() noexcept {
        return sizeof(UnifiedDeviceSlot) * static_cast<size_t>(kQvSlotCount) +
               2u * kQvScratchBytesPerProj;
    }

    // PR #3919 pattern: add bridge fixed VRAM into cuda0_fixed_bytes (weights.cpp) and memory_plan.cpp
    // alongside ReGo ordinary reserve + overhead so expert-cache sizing never oversubscribes VRAM.
    static constexpr uint64_t cuda0_fixed_bytes_delta(bool bridge_enabled) noexcept {
        return bridge_enabled ? static_cast<uint64_t>(fixed_vram_bytes()) : 0ull;
    }

    // PR #3919 pattern: per-layer/per-target qhalf guard. Disables qsa_qproj_half ONLY when QSA_Q
    // may apply on `layer` (including during CUDA Graph capture so replays never skip Q LoRA).
    // Note: on Qwen4-35B-A3B (N == 2048), qhalf is already false (Flash-Next N == 2560 only),
    // but keeping this predicate ensures per-target correctness across all shapes.
    static bool qhalf_blocked_for_layer(const QvBridgeDevice* bridge, int32_t layer, void* stream) {
        return bridge != nullptr && bridge->may_add(layer, ProjectionKind::QSA_Q, stream);
    }

    bool init(int device_id, std::string& err);
    void release() noexcept;

    // Bind zero or more Q/V projections atomically (count == 0 unbinds to base).
    // Synchronizes device before publishing descriptors so in-flight graphs never read torn slots.
    bool bind_table(const QvProjectionBinding* bindings, size_t count, uint64_t generation,
                    float runtime_scale, std::string& err);

    // Update runtime scale multiplier across all bound Q/V slots (supports 0.0f, 1.0f, 2.0f, negative finite).
    bool set_runtime_scale(float runtime_scale, std::string& err);

    // Graph-aware check: returns true if slot is active OR stream is currently capturing a CUDA Graph.
    bool may_add(int32_t layer, ProjectionKind kind, void* stream) const;

    // Decode & Verify-Window entry: FP32 x [rows, in] -> FP32 y [rows, out].
    bool add_f32_f32(int32_t layer, ProjectionKind kind, const float* x, float* y, int64_t rows,
                     void* stream, ProjectionDeltaGuard* guard, std::string& err) const;

    // Prefill FP32 entry (!m.qsa_bf16): FP16 bits x [rows, in] -> FP32 y [rows, out].
    bool add_f16_f32(int32_t layer, ProjectionKind kind, const uint16_t* x_f16, float* y, int64_t rows,
                     void* stream, ProjectionDeltaGuard* guard, std::string& err) const;

    // Prefill BF16 entry (m.qsa_bf16): FP16 bits x [rows, in] -> BF16 bits y [rows, out].
    bool add_f16_bf16(int32_t layer, ProjectionKind kind, const uint16_t* x_f16, uint16_t* y_bf16,
                      int64_t rows, void* stream, ProjectionDeltaGuard* guard, std::string& err) const;

    bool initialized() const noexcept { return ready_ && d_slots_ != nullptr; }
    int device_id() const noexcept { return device_; }
    uint64_t bound_generation() const noexcept { return generation_; }
    float runtime_scale() const noexcept { return runtime_scale_; }
    const QvScratchArena& scratch() const noexcept { return scratch_; }
    const UnifiedDeviceSlot* device_slots() const noexcept { return d_slots_; }
    const UnifiedDeviceSlot& host_slot(int32_t idx) const noexcept { return h_slots_[static_cast<size_t>(idx)]; }

private:
    template <class X, class Y>
    bool dispatch_add(int32_t layer, ProjectionKind kind, const X* x, Y* y, int64_t rows,
                      void* stream, ProjectionDeltaGuard* guard, std::string& err) const;

    int device_ = -1;
    bool ready_ = false;
    uint64_t generation_ = 0;
    float runtime_scale_ = 1.0f;
    UnifiedDeviceSlot* d_slots_ = nullptr;
    QvScratchArena scratch_{};
    std::array<UnifiedDeviceSlot, kQvSlotCount> h_slots_{};
};

}  // namespace basalt::models::qwen4exp::lora::r1
