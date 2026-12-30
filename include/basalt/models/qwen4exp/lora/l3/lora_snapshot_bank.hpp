#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::models::qwen4exp::lora::l3 {

// Qwen4-35B-A3B geometry invariants matching rego_src/include/basalt/models/qwen4exp/shape.hpp
// and kernels/lora.hpp (zero BF16 base/adapter assumptions; FP32 LoRA factors).
inline constexpr int kLayers = 40;
inline constexpr int kQsaInterval = 4;          // QSA on layers 3, 7, ..., 39 (10 layers)
inline constexpr int kQsaLayers = 10;
inline constexpr int kGdnLayers = 30;
inline constexpr int kExperts = 256;
inline constexpr int kMaxRank = 128;
inline constexpr int kNumOrdinaryTargets = 6;   // Q, K, V, O, GdnOut, SharedDown
inline constexpr int kOrdinarySlots = 110;      // 10*4 QSA + 30 GDN + 40 SharedDown
inline constexpr int kMaxBatchSlots = 64;
inline constexpr std::size_t kDefaultMaxResidentSnapshots = 64;

enum class OrdinaryTarget : int {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    GdnOut = 4,
    SharedDown = 5,
};

// Maps (layer, target) -> dense slot index in [0, kOrdinarySlots), or -1 if invalid for layer.
// Matches rego_src/src/models/qwen4exp/kernels/lora.cu ordinary_slot().
constexpr int ordinary_slot_index(int layer, OrdinaryTarget target) noexcept {
    if (layer < 0 || layer >= kLayers) {
        return -1;
    }
    const bool is_qsa = ((layer % kQsaInterval) == (kQsaInterval - 1));
    switch (target) {
        case OrdinaryTarget::Q:
        case OrdinaryTarget::K:
        case OrdinaryTarget::V:
        case OrdinaryTarget::O:
            if (!is_qsa) return -1;
            return (layer / kQsaInterval) * 4 + static_cast<int>(target);
        case OrdinaryTarget::GdnOut:
            if (is_qsa) return -1;
            return kQsaLayers * 4 + (layer - (layer / kQsaInterval));
        case OrdinaryTarget::SharedDown:
            return kQsaLayers * 4 + kGdnLayers + layer;
        default:
            return -1;
    }
}

// GPU-resident immutable descriptor for one ordinary LoRA projection (FP32 factors).
// Delta = scale * ((x @ A^T) @ B^T), where A is [rank, in_dim] and B is [out_dim, rank] row-major.
struct alignas(16) DeviceSlotDesc {
    const float* a = nullptr;  // [rank * in_dim]
    const float* b = nullptr;  // [out_dim * rank]
    int32_t rank = 0;
    float scale = 0.0f;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
};

// GPU-resident immutable descriptor for one routed MoE ExpertDown layer (FP32 factors).
// If expert_to_dense == nullptr, dense_idx = expert_id (must be < expert_count).
// Otherwise dense_idx = expert_to_dense[expert_id] (< 0 means no LoRA on that expert).
struct alignas(16) DeviceRoutedSlotDesc {
    const float* a = nullptr;              // [dense_experts, rank, in_dim]
    const float* b = nullptr;              // [dense_experts, out_dim, rank]
    const int32_t* expert_to_dense = nullptr;  // [kExperts] or nullptr
    int32_t rank = 0;
    float scale = 0.0f;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    int32_t dense_experts = 0;
};

// Host-side immutable slice for CPU routed expert dispatch (fixes expert_dispatch.cpp:333-350).
struct HostRoutedExpertView {
    const float* a = nullptr;
    const float* b = nullptr;
    int32_t rank = 0;
    float scale = 0.0f;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
};

// Mutable host-side working copy owned strictly by training / optimizer / loader paths.
// NEVER read directly by GPU inference kernels; must be published into an immutable AdapterSnapshot.
struct OrdinaryFactorPayload {
    int32_t layer = 0;
    OrdinaryTarget target = OrdinaryTarget::Q;
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    float scale = 1.0f;
    std::vector<float> a;  // [rank * in_dim]
    std::vector<float> b;  // [out_dim * rank]
};

struct RoutedFactorPayload {
    int32_t layer = 0;
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    float scale = 1.0f;
    std::vector<int32_t> expert_ids;  // subset of [0, kExperts) in dense order
    std::vector<float> a;             // [expert_ids.size() * rank * in_dim]
    std::vector<float> b;             // [expert_ids.size() * out_dim * rank]
};

struct TrainingWorkingCopy {
    std::vector<OrdinaryFactorPayload> ordinary;
    std::vector<RoutedFactorPayload> routed;

    void clear() {
        ordinary.clear();
        routed.clear();
    }
};

// Computes canonical deterministic SHA-256 hex digest over FP32 working copy weights & metadata.
std::string compute_working_copy_sha256(const TrainingWorkingCopy& wc);

// Immutable GPU-resident published adapter version.
// All GPU buffers and weight tables are read-only for the entire object lifetime and freed
// strictly in ~AdapterSnapshot() after the last pinned std::shared_ptr<const AdapterSnapshot> drops.
class AdapterSnapshot {
public:
    AdapterSnapshot(const AdapterSnapshot&) = delete;
    AdapterSnapshot& operator=(const AdapterSnapshot&) = delete;
    ~AdapterSnapshot();

    uint32_t adapter_id() const noexcept { return adapter_id_; }
    const std::string& adapter_name() const noexcept { return adapter_name_; }
    uint64_t generation_id() const noexcept { return generation_id_; }
    const std::string& weights_sha256() const noexcept { return weights_sha256_; }
    int32_t max_ordinary_rank() const noexcept { return max_ordinary_rank_; }
    int32_t max_routed_rank() const noexcept { return max_routed_rank_; }
    std::size_t vram_bytes() const noexcept { return vram_bytes_; }
    bool is_base() const noexcept { return is_base_; }

    const DeviceSlotDesc* device_ordinary_table() const noexcept { return d_ordinary_; }
    const DeviceRoutedSlotDesc* device_routed_table() const noexcept { return d_routed_; }

    // Host-side lookup for CPU routed MoE expert dispatch (keyed by (layer, expert_id)).
    HostRoutedExpertView host_routed_expert(int layer, int expert_id) const noexcept;

    // Revocation bit used ONLY under UnloadPolicy::AbortPinned.
    // Never mutates weights or falls back to BASE; causes verify_slot_pin() to return ERR adapter_unloaded.
    bool is_revoked() const noexcept { return revoked_.load(std::memory_order_acquire); }
    void mark_revoked() const noexcept { revoked_.store(true, std::memory_order_release); }

    // Global live non-base snapshot instance counter (for deterministic leak & drain testing).
    static int64_t live_non_base_instances() noexcept {
        return live_non_base_instances_.load(std::memory_order_acquire);
    }

private:
    friend class ImmutableAdapterBank;

    AdapterSnapshot() = default;

    static std::shared_ptr<const AdapterSnapshot> create_base();
    static std::shared_ptr<const AdapterSnapshot> create_from_working_copy(
        uint32_t adapter_id,
        const std::string& adapter_name,
        uint64_t generation_id,
        const TrainingWorkingCopy& wc,
        std::string& err);

    uint32_t adapter_id_ = 0;
    std::string adapter_name_ = "BASE";
    uint64_t generation_id_ = 0;
    std::string weights_sha256_;
    int32_t max_ordinary_rank_ = 0;
    int32_t max_routed_rank_ = 0;
    std::size_t vram_bytes_ = 0;
    bool is_base_ = true;

    // Immutable GPU allocations owned exclusively by this snapshot.
    float* d_weight_arena_ = nullptr;
    DeviceSlotDesc* d_ordinary_ = nullptr;
    DeviceRoutedSlotDesc* d_routed_ = nullptr;
    int32_t* d_routed_maps_ = nullptr;

    // Immutable host copy of routed factors for CPU expert dispatch.
    struct HostRoutedLayer {
        int32_t rank = 0;
        int32_t in_dim = 0;
        int32_t out_dim = 0;
        float scale = 0.0f;
        std::vector<int32_t> expert_to_dense;
        std::vector<float> a;
        std::vector<float> b;
    };
    std::vector<HostRoutedLayer> host_routed_layers_;

    mutable std::atomic<bool> revoked_{false};
    static std::atomic<int64_t> live_non_base_instances_;
};

// Ref-counted pin held by an in-flight request slot for its entire generation lifetime.
struct SlotPin {
    int32_t slot_id = -1;
    std::string req_id;
    std::string npc_session_id;
    std::string adapter_name;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;
    std::shared_ptr<const AdapterSnapshot> snapshot;

    bool valid() const noexcept { return snapshot != nullptr; }
};

enum class UnloadPolicy {
    // New requests immediately fail with ERR adapter_unloaded.
    // Already-pinned in-flight slots finish cleanly on their pinned immutable AdapterSnapshot;
    // GPU VRAM is reclaimed automatically when the last SlotPin releases.
    DrainPinned = 0,
    // New requests immediately fail with ERR adapter_unloaded AND already-pinned slots are marked
    // revoked so their next decode step fails explicitly with ERR adapter_unloaded
    // (NEVER silently falls back to BASE or swaps weights mid-generation).
    AbortPinned = 1,
};

struct BankStats {
    std::size_t live_directory_entries = 0;
    std::size_t total_resident_vram_bytes = 0;
    uint64_t next_generation_id = 1;
    int64_t live_non_base_snapshots = 0;
    std::size_t total_active_pins = 0;
};

// Thread-safe immutable versioned snapshot registry.
// Decouples mutable TrainingWorkingCopy updates from live inference snapshots with zero
// cudaDeviceSynchronize() stalls and zero in-place GPU arena overwrites.
class ImmutableAdapterBank {
public:
    explicit ImmutableAdapterBank(std::size_t max_resident_snapshots = kDefaultMaxResidentSnapshots);

    // Publishes an immutable AdapterSnapshot from a mutable TrainingWorkingCopy.
    // Same-name reload (Alpha_v1 -> Alpha_v2) ALWAYS assigns a strictly higher monotonic generation_id
    // while keeping any pinned Alpha_v1 snapshot intact on GPU until its pins release.
    bool publish_snapshot(
        const std::string& adapter_name,
        const TrainingWorkingCopy& working_copy,
        uint64_t& out_generation_id,
        std::string& out_error);

    // Unloads an adapter name from the live directory under DrainPinned or AbortPinned.
    bool unload_adapter(
        const std::string& adapter_name,
        UnloadPolicy policy,
        uint64_t& out_unloaded_generation,
        std::string& out_error);

    // Pins a slot to the current live snapshot of adapter_name (empty or "BASE" pins BASE(gen=0)).
    // Fails explicitly with "ERR adapter_unloaded" or "ERR adapter_not_loaded" -- NEVER falls back to BASE.
    bool pin_slot(
        int32_t slot_id,
        const std::string& req_id,
        const std::string& npc_session_id,
        const std::string& adapter_name,
        SlotPin& out_pin,
        std::string& out_error);

    // Pins a slot explicitly by exact generation_id (0 = BASE).
    bool pin_slot_by_generation(
        int32_t slot_id,
        const std::string& req_id,
        const std::string& npc_session_id,
        uint64_t generation_id,
        SlotPin& out_pin,
        std::string& out_error);

    // Releases a slot pin (drops std::shared_ptr<const AdapterSnapshot>; frees VRAM if unreferenced).
    void unpin_slot(SlotPin& pin);

    // Verifies an in-flight pin is still authorized before executing the next batch step.
    // Returns false with "ERR adapter_unloaded" if revoked under AbortPinned.
    bool verify_slot_pin(const SlotPin& pin, std::string& out_error) const;

    // Resolves current live generation_id for adapter_name (0 if "BASE", false if unloaded/missing).
    bool resolve_live_generation(
        const std::string& adapter_name,
        uint64_t& out_generation_id,
        std::string& out_error) const;

    std::shared_ptr<const AdapterSnapshot> base_snapshot() const noexcept { return base_snapshot_; }

    BankStats stats() const;

private:
    std::size_t max_resident_snapshots_;
    mutable std::mutex mu_;
    std::shared_ptr<const AdapterSnapshot> base_snapshot_;
    uint64_t next_generation_id_ = 1;
    uint32_t next_adapter_id_ = 1;
    std::unordered_map<std::string, uint32_t> name_to_adapter_id_;
    std::unordered_map<std::string, uint64_t> live_name_to_gen_;
    std::unordered_map<uint64_t, std::shared_ptr<const AdapterSnapshot>> live_snapshots_by_gen_;
    std::unordered_set<std::string> unloaded_names_;
    std::unordered_set<uint64_t> unloaded_gens_;
    std::size_t active_pin_count_ = 0;
};

}  // namespace basalt::models::qwen4exp::lora::l3
