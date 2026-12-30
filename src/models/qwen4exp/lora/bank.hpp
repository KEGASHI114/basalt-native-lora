#pragma once

#include "basalt/core/lora_cache_scope.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/lora/l3_contract.hpp"
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace basalt::models::qwen4exp::lora {

// L3 Concurrent Immutable Versioned Adapter Bank (H01 / 0005):
// - Decouples immutable published snapshots (std::shared_ptr<const ImmutableAdapterSnapshot>) from
//   mutable training/import buffers.
// - Assigns strictly monotonic bank_generation_id across every load AND same-name hot-reload (Alpha -> Alpha_v2),
//   while tracking R2 provenance `published_generation_id`, `content_sha256`, and `effective_gdn_channel_order` separately.
// - Supports ref-counted per-slot pinning for concurrent batch slots plus DrainPinned / AbortPinned unload
//   (never silently falling back to BASE or mutating weights mid-generation).
// - Preserves legacy single-slot select()/load()/unload()/set_scale() entrypoints for C1/C2/C3 and unit tests.
class Bank {
public:
    static std::size_t ordinary_bytes(int mib) {
        return mib ? (std::size_t) mib << 20 : Device::max_bytes();
    }
    bool init(core::ModelGeometry& g, std::string& err, bool allow_routed = true, int ordinary_mib = 0);

    // Legacy single-slot API (preserved for existing unit tests & solo compatibility).
    bool load(std::uint64_t generation, const std::string& dir, std::string& err);
    bool unload(std::uint64_t generation, std::string& err);
    bool select(std::uint64_t generation, std::string& err);
    bool set_scale(float scale, std::string& err);
    float scale() const { return device_.runtime_scale(); }

    // L3 Concurrent Immutable Snapshot API (H01):
    // Loads or hot-reloads `name` into a brand-new immutable snapshot with strictly monotonic bank_generation_id.
    // Same-name reload reuses `adapter_id`, advances `generation_id`, and leaves already-pinned old snapshots intact.
    bool load_named(std::uint64_t requested_generation, const std::string& name, const std::string& dir,
                    std::uint64_t& out_generation, std::uint32_t& out_adapter_id, std::string& err);

    // Unloads a live generation under DrainPinned (new pins fail ERR adapter_unloaded; existing pins drain cleanly)
    // or AbortPinned (existing pins ALSO immediately fail verify_slot_pin() with ERR adapter_unloaded).
    bool unload_with_policy(std::uint64_t generation, core::LoraUnloadPolicy policy, std::string& err);

    // Per-slot ref-counted pinning (slot_id in [0, kL3MaxBatchSlots); generation == 0 pins immutable BASE).
    // Fails closed with "ERR adapter_unloaded" or "ERR adapter_not_loaded" -- NEVER silently falls back to BASE!
    bool pin_slot(int slot_id, std::uint64_t generation, const std::string& npc_private_scope_id, std::string& err);
    void unpin_slot(int slot_id);
    // (C8): per-slot phased LoRA schedule control (strictly isolated per slot, reset on pin/unpin).
    bool set_slot_phase(int slot_id, const core::LoraPhaseConfig& cfg, std::string& err);
    void note_slot_close_think(int slot_id, int64_t close_pos);
    bool verify_slot_pin(int slot_id, std::string& err) const;
    SlotAdapterPin slot_pin(int slot_id) const;
    std::shared_ptr<const ImmutableAdapterSnapshot> snapshot_for_slot(int slot_id) const;

    // Audited provenance & runtime identity summary for a loaded or pinned generation.
    bool describe_generation(std::uint64_t generation, core::LoraGenerationInfo& out) const;

    // Immutable CPU routed expert table lookup for H05 (expert_dispatch.cpp per-(expert, gen) splitting).
    std::shared_ptr<const RoutedTable> routed_table_for_generation(std::uint64_t generation) const;
    std::shared_ptr<const ImmutableAdapterSnapshot> snapshot_by_generation(std::uint64_t generation) const;

    // Installs H02's direct-VRAM GPU snapshot factory (replaces 160 MiB host-mapped routed window on a 96 GiB GPU).
    void set_device_snapshot_factory(DeviceSnapshotFactory factory);
    Device* device_ptr() noexcept { return &device_; }
    const Device* device_ptr() const noexcept { return &device_; }
    void set_exec_stats_enabled(bool on) noexcept { device_.set_exec_stats_enabled(on); }
    bool exec_stats_enabled() const noexcept { return device_.exec_stats_enabled(); }
    void set_expected_base_sha256(std::string sha256) {
        std::lock_guard<std::mutex> lk(mu_);
        expected_base_sha256_ = std::move(sha256);
    }

    // Keep room for the incoming generation alongside live ones. Only the mapped window is pinned.
    static uint64_t host_headroom() {
        return kHostBytes + kImportSlack + Device::kRoutedBytes + core::pin_tracking_bytes(Device::kRoutedBytes);
    }
    // The CUDA arena is committed before the cache is sized. The later mapping may still need page tables.
    static uint64_t late_vram() {
        constexpr uint64_t page = 2ull << 20;
        return (core::pin_mapping_bytes(Device::kRoutedBytes) + page - 1) / page * page;
    }

private:
    static constexpr std::size_t kHostBytes = 2048u << 20;    // L3: support multiple concurrent resident snapshots
    static constexpr std::size_t kImportSlack = 64u << 20;    // bounded JSON trees, conversion tile and container overhead
    static constexpr std::size_t kAdapters = kL3MaxResidentSnapshots;

    mutable std::mutex mu_;
    Device device_;
    DeviceSnapshotFactory device_factory_;
    std::shared_ptr<const ImmutableAdapterSnapshot> base_snapshot_;
    std::map<std::uint64_t, std::shared_ptr<const ImmutableAdapterSnapshot>> live_snapshots_;
    std::unordered_map<std::string, std::uint32_t> name_to_adapter_id_;
    std::unordered_map<std::string, std::uint64_t> live_name_to_gen_;
    std::unordered_set<std::uint64_t> unloaded_gens_;
    std::array<SlotAdapterPin, kL3MaxBatchSlots> slot_pins_{};
    std::uint64_t next_generation_id_ = 1;
    std::uint32_t next_adapter_id_ = 1;
    std::size_t host_bytes_ = 0;
    std::size_t routed_count_ = 0;
    bool allow_routed_ = false;
    std::optional<std::uint64_t> selected_{0};
    std::string expected_base_sha256_;
};

}  // namespace basalt::models::qwen4exp::lora
