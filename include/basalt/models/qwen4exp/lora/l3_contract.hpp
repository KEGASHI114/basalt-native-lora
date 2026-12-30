// include/basalt/models/qwen4exp/lora/l3_contract.hpp - Clean interface contract between
// L3 independent concurrency modules (H01 Bank, H05 CPU Routed Dispatch, H11-H14 Serve/Isolation)
// and single-point GPU kernel/graph integration (H02/H03/H04/H06/H07/H08/H09/0005).
#pragma once

#include "basalt/core/lora_cache_scope.hpp"
#include "basalt/core/lora_phase_schedule.hpp"
#include "basalt/models/qwen4exp/lora/peft.hpp"
#include "basalt/models/qwen4exp/lora/routed.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora {

inline constexpr int kL3MaxBatchSlots = 64;
inline constexpr std::size_t kL3MaxResidentSnapshots = 64;

// Opaque handle attached by H02 (VRAM-resident 2D immutable GPU snapshot bank on a 96 GiB GPU).
// Released automatically in ~ImmutableAdapterSnapshot() ONLY after the last pinned SlotAdapterPin drops.
struct DeviceSnapshotHandle {
    void* ptr = nullptr;
    std::size_t vram_bytes = 0;
    std::function<void(void*)> deleter;

    DeviceSnapshotHandle() = default;
    DeviceSnapshotHandle(const DeviceSnapshotHandle&) = delete;
    DeviceSnapshotHandle& operator=(const DeviceSnapshotHandle&) = delete;
    DeviceSnapshotHandle(DeviceSnapshotHandle&& o) noexcept
        : ptr(o.ptr), vram_bytes(o.vram_bytes), deleter(std::move(o.deleter)) {
        o.ptr = nullptr;
        o.vram_bytes = 0;
    }
    DeviceSnapshotHandle& operator=(DeviceSnapshotHandle&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            vram_bytes = o.vram_bytes;
            deleter = std::move(o.deleter);
            o.ptr = nullptr;
            o.vram_bytes = 0;
        }
        return *this;
    }
    ~DeviceSnapshotHandle() { reset(); }

    void reset() {
        if (ptr && deleter) {
            deleter(ptr);
        }
        ptr = nullptr;
        vram_bytes = 0;
        deleter = nullptr;
    }
};

// Immutable published adapter snapshot owned via std::shared_ptr<const ImmutableAdapterSnapshot>.
// Training working copies MUST NEVER mutate a published snapshot; same-name reload publishes a brand-new
// ImmutableAdapterSnapshot with a strictly higher monotonic generation_id (bank_generation_id).
// `published_generation_id` preserves the snapshot's R2 provenance generation separately from `generation_id`.
struct ImmutableAdapterSnapshot {
    uint32_t adapter_id = 0;                  // 0 = BASE
    std::string adapter_name = "BASE";
    uint64_t generation_id = 0;               // 0 = BASE; strictly monotonic Bank runtime handle
    uint64_t published_generation_id = 0;     // 0 = BASE or legacy unannotated; R2 provenance generation_id
    std::string content_sha256;               // actual on-disk SHA-256 of adapter_model.safetensors
    std::string training_origin;              // e.g. "basalt_native_quantized_scratch"
    std::string effective_gdn_channel_order;  // "gguf_interleaved_native" or "hf_sequential"
    bool is_base = true;
    Adapter adapter;                          // Immutable host FP32 PEFT factors
    std::size_t host_bytes = 0;
    bool has_ordinary = false;
    bool has_routed = false;
    std::vector<std::vector<float>> host_routed_b_t; // Transposed [experts, rank, embd] backing host_routed
    std::shared_ptr<const RoutedTable> host_routed;  // Immutable CPU routed lookup for H05 expert_dispatch
    DeviceSnapshotHandle device_handle;              // Attached by H02 VRAM-direct bank when wired
    mutable std::atomic<bool> revoked{false};        // Set ONLY by LoraUnloadPolicy::AbortPinned

    bool is_revoked() const noexcept { return revoked.load(std::memory_order_acquire); }
    void mark_revoked() const noexcept { revoked.store(true, std::memory_order_release); }
};

// Ref-counted pin bound to one logical batch slot for the duration of an in-flight request.
struct SlotAdapterPin {
    int32_t slot_id = -1;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;               // bank_generation_id
    uint64_t published_generation_id = 0;     // R2 provenance generation_id
    std::string adapter_name = "BASE";
    std::string content_sha256;
    std::string effective_gdn_channel_order;
    std::string npc_private_scope_id;
    std::shared_ptr<const ImmutableAdapterSnapshot> snapshot;
    basalt::core::LoraPhaseConfig phase_cfg{};  // (C8): per-slot phased mount schedule

    bool valid() const noexcept { return snapshot != nullptr; }
    bool revoked() const noexcept { return !snapshot || snapshot->is_revoked(); }
};

// Per-batch-step view consumed by H06 (Verifier::stage_batch) and H05 (ExpertDispatch).
struct BatchRowLoraMap {
    const int32_t* row_slot_id = nullptr;       // [rows], -1 = padding row
    int32_t rows = 0;
    const SlotAdapterPin* slot_pins = nullptr;  // [num_slots]
    int32_t num_slots = 0;
};

// Factory callback installed by H02 to materialize direct-VRAM GPU descriptors/factors per snapshot
// (replacing ReGo's 160 MiB cudaHostAllocMapped window on a 96 GiB GPU).
using DeviceSnapshotFactory = std::function<bool(const Adapter& adapter, DeviceSnapshotHandle& out, std::string& err)>;

}  // namespace basalt::models::qwen4exp::lora
