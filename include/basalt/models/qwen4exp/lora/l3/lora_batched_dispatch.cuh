#pragma once

#include "lora_snapshot_bank.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora::l3 {

// Device-copyable per-logical-slot binding pointing into an immutable AdapterSnapshot's VRAM tables.
// Stored in BatchedLoraDispatcher's fixed 2D device table d_slot_bindings_[max_slots_] so a single
// captured CUDA Graph can replay arbitrary heterogeneous mixed-adapter batches with ZERO re-capture.
enum BindingFlags : uint32_t {
    kBindingInactive = 0u,
    kBindingActive = 1u << 0,
    kBindingRevoked = 1u << 1,  // Triggers device-side trap instead of silent fallback to BASE!
};

struct alignas(32) AdapterSlotBinding {
    const DeviceSlotDesc* ordinary_table = nullptr;      // [kOrdinarySlots] in VRAM, or nullptr for BASE
    const DeviceRoutedSlotDesc* routed_table = nullptr;  // [kLayers] in VRAM, or nullptr for BASE
    uint64_t generation_id = 0;                          // 0 = BASE
    uint32_t adapter_id = 0;                             // 0 = BASE
    uint32_t flags = kBindingInactive;
};

// Sanitized per-slot execution record inside a single physical compute batch.
// Contains NO prompt text, NO token IDs, NO thinking traces, and NO secrets.
struct ActiveSlotTelemetry {
    int32_t slot_id = -1;
    std::string req_id;
    std::string npc_session_id;
    std::string adapter_name;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;
    int32_t row_offset = 0;  // First row index in the physical batch belonging to this slot
    int32_t row_count = 0;   // Number of rows in the physical batch belonging to this slot
};

// Sanitized structured proof that multiple distinct adapter versions ran inside the EXACT SAME
// physical compute batch / single scheduling step.
struct BatchExecutionTelemetry {
    uint64_t batch_id = 0;
    uint64_t step_seq = 0;
    int32_t total_rows = 0;
    int32_t active_rows = 0;
    int32_t distinct_adapters_in_batch = 0;           // Unique (adapter_id, generation_id) incl. BASE
    int32_t distinct_non_base_adapters_in_batch = 0;  // Unique non-BASE generations (> 0)
    double kernel_dispatch_us = 0.0;
    std::vector<ActiveSlotTelemetry> active_slots;

    std::string to_json() const;
};

// CPU routed MoE job partitioning fix for rego_src/src/models/qwen4exp/decode/expert_dispatch.cpp:333-350.
// Groups token-expert entries by (expert_id, generation_id) so two concurrent slots routing to the
// same CPU expert with different adapters (e.g., Alpha vs Beta vs BASE) NEVER share an ExpertDelta.
struct CpuRoutedEntry {
    int32_t entry_idx = 0;
    int32_t row_idx = 0;
    int32_t expert_id = 0;
};

struct CpuRoutedJobGroup {
    int32_t expert_id = 0;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;
    HostRoutedExpertView expert_delta;  // Empty (rank == 0) for BASE or inactive expert
    std::vector<int32_t> entry_indices;
};

std::vector<CpuRoutedJobGroup> partition_cpu_routed_jobs(
    int layer,
    const std::vector<CpuRoutedEntry>& entries,
    const std::vector<int32_t>& row_slot_ids,
    const std::vector<SlotPin>& slot_pins);

// True same-physical-batch multi-LoRA CUDA dispatcher.
// Each Verifier chain or prefill path owns its own BatchedLoraDispatcher instance with strictly
// disjoint per-(target, row) FP32 scratch buffers so concurrent streams (Q/K/V on cs/qs_[0]/qs_[1],
// SharedDown on sh_stream, prefill beside decode) have ZERO scratch aliasing.
class BatchedLoraDispatcher {
public:
    BatchedLoraDispatcher(int32_t max_rows, int32_t max_slots = kMaxBatchSlots);
    BatchedLoraDispatcher(const BatchedLoraDispatcher&) = delete;
    BatchedLoraDispatcher& operator=(const BatchedLoraDispatcher&) = delete;
    ~BatchedLoraDispatcher();

    bool init(std::string& out_error);
    bool is_initialized() const noexcept { return initialized_; }
    int32_t max_rows() const noexcept { return max_rows_; }
    int32_t max_slots() const noexcept { return max_slots_; }
    std::size_t workspace_vram_bytes() const noexcept { return workspace_vram_bytes_; }

    // Stages per-row slot mapping and slot->snapshot bindings into pinned host memory, verifies
    // every active SlotPin against revocation, and emits sanitized BatchExecutionTelemetry.
    // Fails closed with "ERR adapter_unloaded" if any active slot's pin was revoked under AbortPinned.
    bool stage_batch(
        const ImmutableAdapterBank& bank,
        uint64_t batch_id,
        uint64_t step_seq,
        const std::vector<int32_t>& row_slot_ids,
        const std::vector<SlotPin>& slot_pins,
        BatchExecutionTelemetry& out_telemetry,
        std::string& out_error);

    // Records async H2D updates of d_row_slot_id_ and d_slot_bindings_ on `stream`.
    // 100% CUDA Graph capturable (mirrors rego_src decode/verify/record_inputs.cpp:80-85).
    bool record_stage_copies(int32_t rows, cudaStream_t stream, std::string& out_error);

    // Fused per-row indexed ordinary projection (CUDA Graph compatible -- ZERO re-capture across
    // arbitrary mixed adapters per row; ZERO BF16; FP32 LoRA factors).
    // If max_rank_hint <= 0, launches full kMaxRank (required inside captured CUDA Graphs).
    bool add_ordinary_fp32(
        int layer,
        OrdinaryTarget target,
        const float* d_x,
        float* d_y,
        int32_t rows,
        int32_t in_dim,
        int32_t out_dim,
        int32_t max_rank_hint,
        cudaStream_t stream,
        std::string& out_error);

    // FP16 activation input -> FP32 output accumulation (zero BF16).
    bool add_ordinary_fp16_to_fp32(
        int layer,
        OrdinaryTarget target,
        const __half* d_x,
        float* d_y,
        int32_t rows,
        int32_t in_dim,
        int32_t out_dim,
        int32_t max_rank_hint,
        cudaStream_t stream,
        std::string& out_error);

    // Alternative eager grouped-by-generation dispatch: compacts non-base rows by generation_id
    // and launches one gather/scatter pass per active adapter version over disjoint row indices.
    // Bit-for-bit identical to add_ordinary_fp32() and single-request T=1 reference.
    bool add_ordinary_grouped_fp32(
        int layer,
        OrdinaryTarget target,
        const float* d_x,
        float* d_y,
        int32_t rows,
        int32_t in_dim,
        int32_t out_dim,
        cudaStream_t stream,
        std::string& out_error);

    // True mixed-adapter MoE routed ExpertDown kernel (CUDA Graph compatible).
    // Uses block-private __shared__ float z[kMaxRank] (ZERO global scratch aliasing!) and resolves
    // each (token, expert) entry's adapter via entry_row_idx[e] -> d_row_slot_id_[row] -> d_slot_bindings_.
    bool add_routed_tiles_fp32(
        int layer,
        const float* d_x_entries,
        float* d_y_entries,
        const int32_t* d_entry_row_idx,
        const int32_t* d_entry_expert_id,
        int32_t num_entries,
        int32_t in_dim,
        int32_t out_dim,
        cudaStream_t stream,
        std::string& out_error);

    // Reads & resets the device-side revoked-adapter fail-closed trap flag (should always be 0).
    bool read_and_clear_revoked_trap(uint32_t& out_trap_bits, cudaStream_t stream, std::string& out_error);

    // Direct pointers for inspection / advanced graph integration.
    const int32_t* device_row_slot_ids() const noexcept { return d_row_slot_id_; }
    const AdapterSlotBinding* device_slot_bindings() const noexcept { return d_slot_bindings_; }

private:
    int32_t max_rows_ = 0;
    int32_t max_slots_ = 0;
    bool initialized_ = false;
    std::size_t workspace_vram_bytes_ = 0;

    // Strictly disjoint per-(target, row, rank) FP32 scratch arena:
    // Layout: [kNumOrdinaryTargets][max_rows_][kMaxRank]
    float* d_z_ = nullptr;

    // Pinned host staging + stable device indirection tables for zero-recapture CUDA Graph replay.
    int32_t* h_row_slot_id_ = nullptr;
    int32_t* d_row_slot_id_ = nullptr;
    AdapterSlotBinding* h_slot_bindings_ = nullptr;
    AdapterSlotBinding* d_slot_bindings_ = nullptr;

    // Staging buffers for grouped-by-generation dispatch.
    int32_t* h_grouped_rows_ = nullptr;
    int32_t* d_grouped_rows_ = nullptr;

    // Device-side fail-closed trap flag (set if a revoked binding ever reaches a kernel).
    uint32_t* d_revoked_trap_ = nullptr;

    // Last staged host metadata (used by grouped-by-generation eager path).
    int32_t last_staged_rows_ = 0;
};

}  // namespace basalt::models::qwen4exp::lora::l3
