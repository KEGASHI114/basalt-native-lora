#pragma once

// Native Basalt LoRA FP32 Decoupled AdamW Optimizer & Deterministic PRNG
// Strictly FP32 (ZERO BF16). Designed for CUDA 12/13 (sm_120) and C++20 host compilers.
// Interoperable with ReGo2552/basalt-qwen4-lora Target enum and projection geometry.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora::train {

// Matches basalt::models::qwen4exp::lora::Target ordinals 1:1.
enum class ProjKind : uint32_t {
    Q          = 0,  // self_attn.q_proj              (in=2048, out=8192, QSA layers: layer % 4 == 3)
    K          = 1,  // self_attn.k_proj              (in=2048, out=512,  QSA layers: layer % 4 == 3)
    V          = 2,  // self_attn.v_proj              (in=2048, out=512,  QSA layers: layer % 4 == 3)
    O          = 3,  // self_attn.o_proj              (in=4096, out=2048, QSA layers: layer % 4 == 3)
    GdnOut     = 4,  // linear_attn.out_proj          (in=4096, out=2048, GDN layers: layer % 4 != 3)
    SharedDown = 5,  // mlp.shared_expert.down_proj   (in=512,  out=2048, all layers [0..39])
    ExpertDown = 6,  // mlp.experts.down_proj         (in=512,  out=2048, 256 experts, all layers [0..39])
};

constexpr int32_t kQwen4A3bLayers   = 40;
constexpr int32_t kQwen4A3bInterval = 4;
constexpr int32_t kQwen4A3bEmbd     = 2048;
constexpr int32_t kQwen4A3bHeads    = 16;
constexpr int32_t kQwen4A3bValue    = 4096;  // 16 * 256 == 32 * 128
constexpr int32_t kQwen4A3bKv       = 512;   // 2 * 256
constexpr int32_t kQwen4A3bFf       = 512;
constexpr int32_t kQwen4A3bExperts  = 256;
constexpr int32_t kMaxLoraRank      = 128;

// Returns canonical HuggingFace / ReGo module suffix (e.g. "self_attn.q_proj").
const char* proj_kind_module_name(ProjKind kind);

// Validates (layer_idx, proj_kind) against Qwen4-35B-A3B geometry and outputs expected (in_dim, out_dim, num_experts).
bool qwen4_a3b_expected_dims(int32_t layer_idx,
                             ProjKind kind,
                             int32_t& out_in_dim,
                             int32_t& out_out_dim,
                             int32_t& out_num_experts,
                             std::string& err);

// Exact deterministic PRNG: SplitMix64 seeding -> xoshiro256** generator with 32-byte serializable state.
class DeterministicRng {
public:
    static constexpr size_t kStateBytes = 32;

    DeterministicRng();
    static DeterministicRng from_seed(uint64_t seed);

    uint64_t next_u64();
    double   next_uniform01();                      // [0.0, 1.0) exact 53-bit IEEE-754 double
    float    next_uniform_f32(float lo, float hi);  // [lo, hi) deterministic via double
    uint64_t next_bounded(uint64_t bound);          // unbiased integer in [0, bound)

    // Deterministic Fisher-Yates shuffle using next_bounded().
    void shuffle_indices(std::vector<uint64_t>& indices);

    // Explicit little-endian 32-byte serialization.
    std::array<uint8_t, kStateBytes> serialize_bytes() const;
    static bool deserialize_bytes(const uint8_t bytes[kStateBytes], DeterministicRng& out, std::string& err);

    const std::array<uint64_t, 4>& raw_state() const { return state_; }
    bool operator==(const DeterministicRng& other) const { return state_ == other.state_; }
    bool operator!=(const DeterministicRng& other) const { return state_ != other.state_; }

    static uint64_t splitmix64(uint64_t& x);

private:
    explicit DeterministicRng(const std::array<uint64_t, 4>& st) : state_(st) {}
    std::array<uint64_t, 4> state_{};
};

// Descriptor for one LoRA projection target in the multi-layer bank.
struct LayerTargetDesc {
    int32_t  layer_idx   = 0;
    ProjKind proj_kind   = ProjKind::Q;
    int32_t  in_dim      = 0;
    int32_t  out_dim     = 0;
    int32_t  rank        = 0;
    float    alpha       = 0.0f;
    uint64_t init_seed   = 0;
    int32_t  num_experts = 1;  // 1 for ordinary targets, 256 for ExpertDown

    size_t a_numel() const {
        return static_cast<size_t>(num_experts) * static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
    }
    size_t b_numel() const {
        return static_cast<size_t>(num_experts) * static_cast<size_t>(out_dim) * static_cast<size_t>(rank);
    }
    float scale() const {
        return rank > 0 ? (alpha / static_cast<float>(rank)) : 0.0f;
    }

    // Geometry identity comparison (ignores init_seed so reloaded checkpoints match structural shape).
    bool same_geometry(const LayerTargetDesc& other) const {
        return layer_idx == other.layer_idx &&
               proj_kind == other.proj_kind &&
               in_dim == other.in_dim &&
               out_dim == other.out_dim &&
               rank == other.rank &&
               alpha == other.alpha &&
               num_experts == other.num_experts;
    }

    bool operator==(const LayerTargetDesc& other) const {
        return same_geometry(other) && init_seed == other.init_seed;
    }
};

// Validates a descriptor list (non-empty, valid dimensions/ranks/alpha, unique (layer_idx, proj_kind)).
// If check_qwen4_a3b is true, enforces exact Qwen4-35B-A3B layer/module/dimension compatibility.
bool validate_layer_descs(const std::vector<LayerTargetDesc>& descs,
                          bool check_qwen4_a3b,
                          std::string& err);

// Decoupled FP32 AdamW hyperparameters.
struct AdamWConfig {
    float lr            = 1e-4f;
    float beta1         = 0.9f;
    float beta2         = 0.999f;
    float eps           = 1e-8f;
    float weight_decay  = 0.01f;
    float max_grad_norm = 1.0f;  // <= 0 disables global L2 gradient clipping
};

bool validate_adamw_config(const AdamWConfig& cfg, std::string& err);

// Per-step optimizer telemetry returned by step().
struct AdamWStepStats {
    uint64_t step                 = 0;
    double   raw_grad_norm        = 0.0;
    double   grad_norm_a          = 0.0;
    double   grad_norm_b          = 0.0;
    float    clip_scale           = 1.0f;
    uint32_t nonfinite_grad_count = 0;
};

// Host-side representation of one layer's LoRA FP32 weights and AdamW moment tensors.
// Layout matches ReGo PEFT loader:
//   Ordinary: A[rank, in_dim], B[out_dim, rank] (row-major FP32)
//   Routed:   A[256, rank, in_dim], B[256, out_dim, rank] (row-major FP32)
struct LoraLayerHostState {
    LayerTargetDesc    desc;
    std::vector<float> a;
    std::vector<float> b;
    std::vector<float> m_a;
    std::vector<float> v_a;
    std::vector<float> m_b;
    std::vector<float> v_b;
};

// Complete host snapshot of multi-layer LoRA weights + AdamW optimizer state.
struct LoraBankHostSnapshot {
    uint64_t                        step        = 0;
    bool                            has_moments = true;
    std::vector<LoraLayerHostState> layers;

    size_t total_a_numel() const;
    size_t total_b_numel() const;
    size_t total_param_numel() const { return total_a_numel() + total_b_numel(); }
};

// Validates that every tensor in a host snapshot has exact size, finite FP32 values, and non-negative v moments.
bool validate_host_snapshot(const LoraBankHostSnapshot& snap, bool check_qwen4_a3b, std::string& err);

// Fills one layer's A via deterministic Kaiming-uniform U(-1/sqrt(in_dim), +1/sqrt(in_dim)),
// sets B = 0.0f exact, and sets m_A, v_A, m_B, v_B = 0.0f exact.
bool init_layer_kaiming_zero_b(const LayerTargetDesc& desc, LoraLayerHostState& out, std::string& err);

// Non-owning device pointer view into one layer slice inside LoraParamBank's flat GPU arenas.
struct LoraLayerDeviceView {
    LayerTargetDesc desc;
    float*          d_a      = nullptr;
    float*          d_b      = nullptr;
    float*          d_grad_a = nullptr;
    float*          d_grad_b = nullptr;
    float*          d_m_a    = nullptr;
    float*          d_v_a    = nullptr;
    float*          d_m_b    = nullptr;
    float*          d_v_b    = nullptr;
    size_t          a_offset = 0;
    size_t          b_offset = 0;
};

// GPU-resident multi-layer LoRA parameter & persistent AdamW moment bank.
// Uses flat contiguous FP32 GPU arenas + deterministic two-stage tree reduction for global grad norm
// (ZERO atomicAdd -> bit-for-bit deterministic across restarts).
class LoraParamBank {
public:
    LoraParamBank() = default;
    ~LoraParamBank();

    LoraParamBank(const LoraParamBank&) = delete;
    LoraParamBank& operator=(const LoraParamBank&) = delete;
    LoraParamBank(LoraParamBank&& other) noexcept;
    LoraParamBank& operator=(LoraParamBank&& other) noexcept;

    void swap(LoraParamBank& other) noexcept;
    void release();

    // Allocates GPU arenas and initializes fresh Kaiming-uniform A, exact B=0, zero moments, step=0.
    // Descriptors are canonically sorted by (layer_idx, proj_kind).
    // If desc.init_seed == 0, derives a deterministic per-layer seed from (master_seed, layer_idx, proj_kind).
    bool init_fresh(std::vector<LayerTargetDesc> descs,
                    uint64_t master_seed,
                    bool check_qwen4_a3b,
                    void* stream,
                    std::string& err);

    // Atomically replaces this bank from a validated host snapshot.
    // Stages into a brand-new LoraParamBank FIRST; on ANY validation or CUDA failure, *this is 100% untouched!
    // If require_matching_geometry is true and this bank is already initialized, rejects any layer/rank/dim/alpha mismatch.
    bool atomic_load_from_host(const LoraBankHostSnapshot& snapshot,
                               bool check_qwen4_a3b,
                               bool require_matching_geometry,
                               void* stream,
                               std::string& err);

    // Synchronizes stream and downloads all weights + moments + step to a host snapshot.
    bool export_to_host(LoraBankHostSnapshot& out, void* stream, std::string& err) const;

    // Zeroes d_grad_a and d_grad_b on the given CUDA stream.
    bool zero_grad(void* stream, std::string& err);

    // Copies host gradients into GPU grad arenas (primarily for unit tests / hybrid paths).
    bool upload_grads_from_host(const std::vector<std::vector<float>>& grad_a,
                                const std::vector<std::vector<float>>& grad_b,
                                void* stream,
                                std::string& err);

    // Copies GPU gradients to host (for diagnostics / gradient invariant verification).
    bool download_grads_to_host(std::vector<std::vector<float>>& grad_a,
                                std::vector<std::vector<float>>& grad_b,
                                void* stream,
                                std::string& err) const;

    // Executes one exact FP32 decoupled AdamW step with deterministic global L2 gradient clipping
    // and bias correction (1 - beta1^t, 1 - beta2^t).
    // If non-finite gradients are detected, returns false WITHOUT mutating weights, moments, or step!
    bool step_adamw(const AdamWConfig& cfg,
                    AdamWStepStats& stats,
                    void* stream,
                    std::string& err);

    bool initialized() const { return initialized_; }
    int  device_id() const { return device_id_; }
    uint64_t step() const { return step_; }
    size_t num_layers() const { return views_.size(); }
    size_t total_a_numel() const { return total_a_numel_; }
    size_t total_b_numel() const { return total_b_numel_; }

    const std::vector<LoraLayerDeviceView>& views() const { return views_; }
    const LoraLayerDeviceView* find_layer(int32_t layer_idx, ProjKind kind) const;
    std::vector<LayerTargetDesc> descriptors() const;

    // Flat contiguous device arena pointers for fused/batched kernels.
    float* flat_a() const { return d_a_; }
    float* flat_b() const { return d_b_; }
    float* flat_grad_a() const { return d_grad_a_; }
    float* flat_grad_b() const { return d_grad_b_; }
    float* flat_m_a() const { return d_m_a_; }
    float* flat_v_a() const { return d_v_a_; }
    float* flat_m_b() const { return d_m_b_; }
    float* flat_v_b() const { return d_v_b_; }

private:
    bool allocate_arenas(const std::vector<LayerTargetDesc>& sorted_descs, std::string& err);

    bool     initialized_   = false;
    int      device_id_     = -1;
    uint64_t step_          = 0;
    size_t   total_a_numel_ = 0;
    size_t   total_b_numel_ = 0;

    std::vector<LoraLayerDeviceView> views_;

    // Flat GPU buffers (all FP32).
    float* d_a_      = nullptr;
    float* d_b_      = nullptr;
    float* d_grad_a_ = nullptr;
    float* d_grad_b_ = nullptr;
    float* d_m_a_    = nullptr;
    float* d_v_a_    = nullptr;
    float* d_m_b_    = nullptr;
    float* d_v_b_    = nullptr;

    // Scratch buffers for deterministic two-stage grad-norm reduction (ZERO atomics).
    size_t    reduce_capacity_blocks_ = 0;
    double*   d_partial_sq_a_         = nullptr;
    double*   d_partial_sq_b_         = nullptr;
    uint32_t* d_partial_nonfinite_    = nullptr;
    double*   d_reduced_stats_        = nullptr;  // [0]=sum_sq_a, [1]=sum_sq_b, [2]=clip_scale
    uint32_t* d_reduced_nonfinite_    = nullptr;  // [0]=total nonfinite count
};

// Pure CPU FP32 reference implementation of decoupled AdamW on LoraBankHostSnapshot
// (for independent numerical cross-checking against CUDA kernels).
bool adamw_step_cpu_reference(LoraBankHostSnapshot& snap,
                              const std::vector<std::vector<float>>& grad_a,
                              const std::vector<std::vector<float>>& grad_b,
                              const AdamWConfig& cfg,
                              AdamWStepStats& stats,
                              std::string& err);

}  // namespace basalt::models::qwen4exp::lora::train
