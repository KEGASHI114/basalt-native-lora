// Qwen4 LoRA: Unified L1 Q/V FP32 bridge + L2 VRAM live training + L3 true same-physical-batch
// 2D immutable VRAM snapshot bank + 0005 GPU-confirmed execution telemetry counters.
// Device memory is strictly separate from packed base weights; active snapshots live directly in VRAM.
#pragma once

#include "basalt/models/qwen4exp/lora/l3_contract.hpp"
#include "basalt/models/qwen4exp/lora/peft.hpp"
#include "basalt/models/qwen4exp/lora/routed.hpp"
#include "basalt/models/qwen4exp/lora/unified_lora_desc.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core { struct ModelGeometry; }

namespace basalt::models::qwen4exp::lora {

struct Slot;

// VRAM-only live training factor binding (L2 C2/C3: ZERO host copy, ZERO cudaHostAllocMapped).
struct LiveDeviceSlot {
    int layer = -1;
    Target target = Target::O;
    int rank = 0;
    float scale = 0.0f;
    float* a = nullptr;
    float* b = nullptr;
};

namespace r1 { class QvBridgeDevice; }

// Graph-stable POD table entry per logical batch slot (copied async inside graph replay).
struct DeviceSlotTable {
    const Slot* ordinary = nullptr;
    const RoutedSlot* routed = nullptr;
    uint64_t generation = 0;      // bank_generation_id written directly by GPU kernels into BatchGpuExecStats
    float runtime_scale = 1.0f;
    int32_t revoked = 0;          // defensive GPU trap if a revoked snapshot ever reaches dispatch
};

// Device-updated GPU execution counters (0005): zeroed via cudaMemsetAsync in record_stage_copies,
// updated directly inside batched_shrink_kernel / routed_lora::tile_rows, read back strictly AFTER decode sync.
struct BatchGpuExecStats {
    uint32_t ordinary_kernel_launches = 0;
    uint32_t ordinary_nonzero_row_ops = 0;
    uint32_t routed_kernel_launches = 0;
    uint32_t routed_nonzero_entry_ops = 0;
    uint32_t gpu_revoked_traps = 0;
    uint32_t reserved_pad = 0;
    uint32_t per_slot_ordinary_ops[kL3MaxBatchSlots] = {};
    uint32_t per_slot_routed_ops[kL3MaxBatchSlots] = {};
    uint64_t per_slot_executed_gen[kL3MaxBatchSlots] = {};
    // (C8): GPU-confirmed effective row scale (IEEE-754 float bits) and phase id (0=in,1=think,2=act,255=none).
    uint32_t per_slot_executed_scale_bits[kL3MaxBatchSlots] = {};
    uint32_t per_slot_executed_phase[kL3MaxBatchSlots] = {};
};

// Graph-stable view passed from Device into H03 routed_lora tile_rows kernel.
struct BatchedRoutedView {
    const int32_t* row_slot_id = nullptr;
    const float* row_scale = nullptr;
    const uint8_t* row_phase = nullptr;
    const DeviceSlotTable* slot_tables = nullptr;
    const int32_t* batch_mode = nullptr;
    BatchGpuExecStats* exec_stats = nullptr;
    int layer = 0;
    int max_slots = 0;
    int max_rows = 0;
};

class Device {
public:
    static constexpr int kMaxBatchSlots = kL3MaxBatchSlots;
    static constexpr int kMaxBatchRows = 512;

    Device() = default;
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    static size_t bytes(const Adapter& adapter);   // ordinary factors, copied to the device
    static size_t routed_bytes(const Adapter& adapter);
    static constexpr size_t kRoutedBytes = 160u << 20;   // legacy mapped host window (fallback without factory)
    static size_t max_bytes();
    static size_t overhead();

    // On the model's CUDA device, before copying g or capturing any graphs. A zero reserve takes max_bytes().
    bool init(core::ModelGeometry& g, std::string& err, size_t reserve_bytes = 0);

    // Legacy single-slot bind API (preserved for qsa_lora_parity, routed_lora_parity, lora_bank_test, C1).
    // Increments legacy_global_bind_seq_ on every call (non-hardcoded swap detector for 0005).
    bool bind(const Adapter* adapter, std::string& err);
    bool bind_live_device_slots(const std::vector<LiveDeviceSlot>& live, std::string& err);

    // L1 exact runtime scale multiplier across ordinary, Q/V bridge, routed, and batched slot tables
    // (0.0f = bit-exact base pass-through, 1.0f = nominal, 2.0f / -1.0f = scaling parity checks).
    bool set_runtime_scale(float scale, std::string& err);
    float runtime_scale() const noexcept { return runtime_scale_; }
    uint64_t bound_generation() const noexcept { return generation_; }
    void set_bound_generation(uint64_t generation) noexcept { generation_ = generation; }
    r1::ProjectionDeltaGuard& guard() const noexcept { return guard_; }

    // Concurrent C4 serving mode switch: when enabled (by load/model.cpp for --serve --lora-root),
    // Q/V route exclusively through the 2D batched kernel (NEVER qv_bridge_) -> zero double-delta!
    // Default false preserves 100% verbatim L1+L2 QvBridgeDevice path for C1/C2/C3 and unit tests.
    void set_concurrent_mode(bool on) noexcept { concurrent_mode_enabled_ = on; }
    bool concurrent_mode_enabled() const noexcept { return concurrent_mode_enabled_; }

    // C45-R2 (0006): Gate BatchGpuExecStats device forensics (cudaMemsetAsync, kernel atomicAdd,
    // D2H readback, and extra cudaStreamSynchronize) strictly on runtime LoRA tracing enablement.
    // Default false guarantees zero forensic instrumentation overhead in untraced serving.
    void set_exec_stats_enabled(bool on) noexcept { exec_stats_enabled_ = on; }
    bool exec_stats_enabled() const noexcept { return exec_stats_enabled_; }

    // Monotonic counter incremented whenever legacy global mutable binding (bind / bind_live_device_slots) executes.
    uint64_t legacy_global_bind_seq() const noexcept {
        return legacy_global_bind_seq_.load(std::memory_order_acquire);
    }

    // H02: Materialize an immutable PEFT adapter directly into VRAM (both ordinary & transposed routed factors).
    // Zero cudaDeviceSynchronize(), zero 160 MiB host-mapped bottleneck, safe under concurrent decoding.
    bool materialize_snapshot(const Adapter& adapter, DeviceSnapshotHandle& out, std::string& err) const;

    // H06 + (C8): Stage per-row slot IDs, per-row phase scales (effective = runtime_scale * phase_scale(pos)),
    // per-row phase IDs, and per-slot immutable VRAM snapshot tables into pinned host memory before CUDA Graph launch.
    // Fails closed with "ERR adapter_unloaded" if any active slot pin was revoked.
    // `row_positions` may be nullptr for legacy callers (falls back to uniform phase_scale = 1.0f when disabled).
    bool stage_batch_rows(const int32_t* row_slot_ids, const int64_t* row_positions, int rows,
                          const SlotAdapterPin* slot_pins, int num_slots, std::string& err);
    bool stage_batch_rows(const int32_t* row_slot_ids, int rows, const SlotAdapterPin* slot_pins, int num_slots,
                          std::string& err) {
        return stage_batch_rows(row_slot_ids, nullptr, rows, slot_pins, num_slots, err);
    }

    // H07 + 0005/0006: Record async H2D memcpy nodes (plus cudaMemsetAsync(d_exec_stats_, 0) ONLY when
    // exec_stats_enabled_ is true) inside a captured CUDA Graph so replays refresh d_row_slot_id_ and
    // d_slot_tables_ with ZERO recapture and zero forensic overhead when tracing is OFF.
    bool record_stage_copies(int rows, void* stream, std::string& err) const;

    // 0005: Explicitly zero GPU execution stats on `stream` (for eager / non-graph unit tests).
    bool reset_exec_stats(void* stream, std::string& err) const;

    // 0005: Read back device-recorded BatchGpuExecStats strictly AFTER decode completes & stream synchronizes.
    bool readback_exec_stats(BatchGpuExecStats& out, void* stream, bool sync_stream, std::string& err) const;

    // H03/H04: Graph-stable batched routed descriptor view for tile_rows.
    BatchedRoutedView batched_routed_view(int64_t layer) const;

    // Graphs keep a stable device descriptor even when no adapter is selected. Only eager
    // execution can skip a layer on the host's current rank.
    const RoutedSlot* routed_slot(int64_t layer) const;
    bool routed_active(int64_t layer) const {
        return ready_ && layer >= 0 && layer < RoutedTable::layers &&
               routed_host_.slots[layer].rank > 0 && routed_host_.slots[layer].scale != 0.0f &&
               runtime_scale_ != 0.0f;
    }
    const RoutedTable& routed_host() const { return routed_host_; }

    // H09 + (C8): Prefill snapshot-pinned helpers using isolated prefill rank scratch + optional phase_scale.
    bool may_add_snapshot(const ImmutableAdapterSnapshot* snap, int64_t layer, Target target, void* stream,
                          float phase_scale = 1.0f) const;
    const RoutedSlot* routed_slot_for_snapshot(const ImmutableAdapterSnapshot* snap, int64_t layer,
                                               float phase_scale = 1.0f) const;
    template <class X, class Y>
    bool add_snapshot(const ImmutableAdapterSnapshot* snap, int64_t layer, Target target, const X* x, Y* y,
                      int64_t rows, void* stream, std::string& err, float phase_scale = 1.0f) const;

    // Eager execution can skip producing the projection input for a missing slot. Graphs must always keep it.
    bool may_add(int64_t layer, Target target, void* stream) const;

    // y += scale * B * (A * x), contiguous rows. X is FP32 or FP16 bits; Y is FP32 or BF16 bits.
    // The Q, K and V streams may overlap; repeated calls for the same target must be ordered.
    template <class X, class Y>
    bool add(int64_t layer, Target target, const X* x, Y* y, int64_t rows, void* stream, std::string& err,
             int row_offset = 0) const;

private:
    friend class Bank;
    bool reserve_routed(std::string& err);
    bool release_routed(std::string& err);
    float* mapped_host_ = nullptr;
    float* mapped_device_ = nullptr;
    RoutedTable routed_host_;
    Slot* slots_ = nullptr;
    r1::QvBridgeDevice* qv_bridge_ = nullptr;
    mutable r1::ProjectionDeltaGuard guard_{true};
    // H02/H07/0005: Graph-stable 2D batch dispatch tables, isolated prefill rank scratch, and GPU exec telemetry.
    DeviceSlotTable* h_slot_tables_ = nullptr;
    DeviceSlotTable* d_slot_tables_ = nullptr;
    int32_t* h_row_slot_id_ = nullptr;
    int32_t* d_row_slot_id_ = nullptr;
    float* h_row_scale_ = nullptr;
    float* d_row_scale_ = nullptr;
    uint8_t* h_row_phase_ = nullptr;
    uint8_t* d_row_phase_ = nullptr;
    int32_t* h_batch_mode_ = nullptr;
    int32_t* d_batch_mode_ = nullptr;
    float* d_z_prefill_ = nullptr;
    BatchGpuExecStats* h_exec_stats_ = nullptr;
    BatchGpuExecStats* d_exec_stats_ = nullptr;
    size_t capacity_ = 0;
    int device_ = -1;
    bool ready_ = false;
    bool concurrent_mode_enabled_ = false;
    bool exec_stats_enabled_ = false;
    bool batch_mode_active_ = false;
    float runtime_scale_ = 1.0f;
    uint64_t generation_ = 0;
    std::atomic<uint64_t> legacy_global_bind_seq_{0};
    int ranks_[110] = {};            // ten QSA layers x four, thirty GDN outputs, forty shared experts
    int active_max_rank_[110] = {};  // host max rank across currently staged batch slots
    float entry_scales_[110] = {};
    float* ord_a_[110] = {};
    float* ord_b_[110] = {};
    float routed_entry_scales_[40] = {};
    const float* rtd_dev_a_[40] = {};
    const float* rtd_dev_b_[40] = {};
};

}  // namespace basalt::models::qwen4exp::lora
