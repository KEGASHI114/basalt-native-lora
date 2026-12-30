// unified_lora_desc.hpp
//
// Canonical Qwen4-35B-A3B MXFP8 LoRA descriptor, scaling contract, and hard
// runtime single-delta guard preventing ReGo + PR #3919 double-application.
//
// License & Provenance:
//   MIT License
//   Derived from Basalt (Copyright (c) 2026 Jesus Gulfo),
//   ReGo2552/basalt-qwen4-lora @ 96a0e4a3591e121f5bcdd8a5f885ed25341b18b7,
//   and adapted numerical/scratch invariants from upstream PR #3919
//   (jesdga95/basalt @ 5f0e2bfb599a9c4fffaa6a98c1b2430111448781).
//
// Host C++20 / NVCC 13.0 (sm_120) clean header: no CUDA runtime headers required
// for host translation units.

#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

#if defined(__CUDACC__)
#define BASALT_R1_HD __host__ __device__
#else
#define BASALT_R1_HD
#endif

namespace basalt::models::qwen4exp::lora::r1 {

// ---------------------------------------------------------------------------
// 1. Canonical Qwen4-35B-A3B MXFP8 geometry & limits
// ---------------------------------------------------------------------------
inline constexpr int32_t kA3bLayers = 40;
inline constexpr int32_t kA3bQsaInterval = 4;        // QSA layers: 3,7,11,15,19,23,27,31,35,39
inline constexpr int32_t kA3bQsaCount = kA3bLayers / kA3bQsaInterval;  // 10
inline constexpr int32_t kA3bGdnCount = kA3bLayers - kA3bQsaCount;     // 30
inline constexpr int32_t kA3bHidden = 2048;          // kA3b.embd
inline constexpr int32_t kA3bAttnHeads = 16;         // kA3b.heads
inline constexpr int32_t kA3bKvHeads = 2;            // n_head_kv
inline constexpr int32_t kA3bHeadDim = 256;          // head_dim
inline constexpr int32_t kA3bGdnKHeads = 16;         // ssm_k_heads
inline constexpr int32_t kA3bGdnVHeads = 32;         // kA3b.gdn_v (ssm_v_heads)
inline constexpr int32_t kA3bGdnHeadDim = 128;       // ssm_state_size
inline constexpr int32_t kA3bAttnValue = 4096;       // kA3b.value() = 16 * 256 = 32 * 128
inline constexpr int32_t kA3bQOut = 2 * kA3bAttnValue;  // 8192 (query + gate halves)
inline constexpr int32_t kA3bKvOut = kA3bKvHeads * kA3bHeadDim;  // 512
inline constexpr int32_t kA3bFf = 512;               // kA3b.ff (shared & routed experts)
inline constexpr int32_t kA3bExperts = 256;          // n_expert
inline constexpr int32_t kA3bExpertsUsed = 8;        // n_expert_used
inline constexpr int32_t kA3bVocab = 248320;         // head_i8 rows
inline constexpr int32_t kHeadLayerSentinel = kA3bLayers;  // layer 40 sentinel for HEAD_I8
inline constexpr int32_t kMaxGuardedLayers = kA3bLayers + 1;  // 0..39 + head sentinel 40

inline constexpr int32_t kMaxRank = 128;             // matches ReGo kRank = 128 (superset of #3919 cap 64)
inline constexpr int32_t kQvChunkRows = 512;         // adapted from PR #3919 QsaLoraProjection::chunk

// ---------------------------------------------------------------------------
// 2. Canonical projection target enum & base weight storage format
// ---------------------------------------------------------------------------
// Ordinals 0..6 deliberately match ReGo's basalt::models::qwen4exp::lora::Target
// (Q=0, K=1, V=2, O=3, GdnOut=4, SharedDown=5, ExpertDown=6); ordinal 7 reserves
// HEAD_I8 for L2 readout/diagnostic taps without breaking ReGo enum layout.
enum class ProjectionKind : uint8_t {
    QSA_Q = 0,
    QSA_K = 1,
    QSA_V = 2,
    QSA_O = 3,
    GDN_OUT = 4,
    SHEXP_DOWN = 5,
    ROUTED_DOWN = 6,
    HEAD_I8 = 7,
    COUNT = 8,
};

enum class BaseWeightFormat : uint8_t {
    Q8_0_DENSE_GGUF = 0,   // gguf section: Q8_0 (34 B / 32 elems) for QSA/GDN/shexp dense projections
    MXFP8_EXPERTS_T46 = 1, // experts section: GGML type 46 (132 B / 128 elems, tail=0)
    INT8_HEAD_PLANES = 2,  // head_i8 section: row-symmetric int8 [248320, 2048] + per-row FP32 scales
};

enum class TensorLayout : uint8_t {
    // Ordinary dense projections: A[rank, in] row-major FP32, B[out, rank] row-major FP32.
    RowMajor_A_RankIn_B_OutRank = 0,
    // Routed MoE down_proj (ReGo coalesced layout): A[256, rank, ff], B[256, rank, embd].
    Routed_A_ExpRankIn_B_ExpRankOut = 1,
};

// GDN value-head channel ordering contract.
// Basalt stores GDN tensors in GGUF interleaved value-head order:
//   gdn_block_source(32, 16) = [0, 2, 4, ..., 30, 1, 3, 5, ..., 31]
// (tools/convert/model_sections.py:716-726, checkpoint_tensors.py:35-38).
// ReGo2552/basalt-qwen4-lora@96a0e4a3 peft.cpp omits this permutation on linear_attn.out_proj.lora_A,
// misaligning 30/32 value heads (3,840/4,096 channels). Native Basalt-trained adapters MUST use
// GgufInterleavedNative; any HF-ordered import MUST pass through permute_gdn_lora_a_hf_to_gguf().
enum class GdnChannelOrder : uint8_t {
    NotApplicable = 0,
    GgufInterleavedNative = 1,       // Basalt runtime native order (REQUIRED for GDN_OUT execution)
    HfSequentialUnpermuted = 2,      // External HF order: REJECTED at runtime until permuted
};

BASALT_R1_HD inline constexpr int32_t gdn_block_source(int32_t gguf_head,
                                                       int32_t v_heads = kA3bGdnVHeads,
                                                       int32_t k_heads = kA3bGdnKHeads) noexcept {
    const int32_t ratio = v_heads / k_heads;
    return (gguf_head % k_heads) * ratio + (gguf_head / k_heads);
}

BASALT_R1_HD inline constexpr int32_t gdn_block_dest(int32_t hf_head,
                                                     int32_t v_heads = kA3bGdnVHeads,
                                                     int32_t k_heads = kA3bGdnKHeads) noexcept {
    const int32_t ratio = v_heads / k_heads;
    return (hf_head % ratio) * k_heads + (hf_head / ratio);
}

// Returns the HF checkpoint index that maps to GGUF position `gguf_pos` (identity below `first`).
// Matches Basalt tools/convert/model_sections.py:gdn_index and PR #3620 gdn_permute_index().
BASALT_R1_HD inline constexpr int32_t gdn_permute_index(int32_t gguf_pos,
                                                        int32_t first = 0,
                                                        int32_t v_heads = kA3bGdnVHeads,
                                                        int32_t k_heads = kA3bGdnKHeads,
                                                        int32_t head_dim = kA3bGdnHeadDim) noexcept {
    if (gguf_pos < first) return gguf_pos;
    const int32_t rel = gguf_pos - first;
    const int32_t head = rel / head_dim;
    const int32_t offset = rel % head_dim;
    return first + gdn_block_source(head, v_heads, k_heads) * head_dim + offset;
}

// Reorders HF-sequential GDN out_proj lora_A [rank, v_heads * head_dim] into Basalt native GGUF
// interleaved column order so A_gguf @ y_gguf == A_hf @ y_hf identically.
inline bool permute_gdn_lora_a_hf_to_gguf(const float* a_hf, float* a_gguf, int32_t rank,
                                          int32_t v_heads = kA3bGdnVHeads,
                                          int32_t k_heads = kA3bGdnKHeads,
                                          int32_t head_dim = kA3bGdnHeadDim) noexcept {
    if (!a_hf || !a_gguf || a_hf == a_gguf || rank <= 0 || v_heads <= 0 || k_heads <= 0 ||
        (v_heads % k_heads) != 0 || head_dim <= 0) {
        return false;
    }
    const int32_t cols = v_heads * head_dim;
    for (int32_t r = 0; r < rank; ++r) {
        const float* src_row = a_hf + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float* dst_row = a_gguf + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int32_t gguf_col = 0; gguf_col < cols; ++gguf_col) {
            const int32_t hf_col = gdn_permute_index(gguf_col, 0, v_heads, k_heads, head_dim);
            dst_row[gguf_col] = src_row[hf_col];
        }
    }
    return true;
}

enum class ScaleMode : uint8_t {
    StandardAlphaOverR = 0,  // canonical R1 scaling: s = alpha / rank
    RsLoraAlphaOverSqrtR = 1 // rejected by default unless explicitly opted in
};

enum class ForwardPhase : uint8_t {
    DecodeSingle = 0,  // src/models/qwen4exp/decode/layer_run.cpp
    VerifyWindow = 1,  // src/models/qwen4exp/decode/verify/record_qsa.cpp / record_layer.cpp / record_moe.cpp
    PrefillChunk = 2,  // src/models/qwen4exp/prefill/qsa.cpp / gdn.cpp / shared_expert.cpp / expert_mx8.cpp
};

enum class DeltaOrigin : uint8_t {
    Unspecified = 0,
    QsaQvFp32Bridge = 1,   // Unified PR #3919-adapted FP32 Q/V bridge (sole owner of QSA_Q and QSA_V)
    RegoOrdinaryKernel = 2,// ReGo Device::add (owns QSA_K, QSA_O, GDN_OUT, SHEXP_DOWN)
    RegoRoutedKernel = 3,  // ReGo add_routed_tiles / add_routed_prompt / CPU ExpertDelta (owns ROUTED_DOWN)
    HeadReadoutBridge = 4, // Reserved for L2 HEAD_I8 side-branch
};

struct ProjectionSpec {
    ProjectionKind kind;
    int32_t in_dim;
    int32_t out_dim;
    BaseWeightFormat base_format;
    TensorLayout layout;
    bool qsa_only;
    bool gdn_only;
    bool head_only;
    bool is_routed;
    const char* canonical_name;
    const char* peft_suffix;
};

BASALT_R1_HD inline constexpr bool is_a3b_qsa_layer(int32_t layer) noexcept {
    return layer >= 0 && layer < kA3bLayers && (layer % kA3bQsaInterval) == (kA3bQsaInterval - 1);
}

BASALT_R1_HD inline constexpr bool is_a3b_gdn_layer(int32_t layer) noexcept {
    return layer >= 0 && layer < kA3bLayers && (layer % kA3bQsaInterval) != (kA3bQsaInterval - 1);
}

BASALT_R1_HD inline constexpr int32_t qsa_ordinal_of(int32_t layer) noexcept {
    return is_a3b_qsa_layer(layer) ? (layer / kA3bQsaInterval) : -1;
}

BASALT_R1_HD inline constexpr bool is_qv_kind(ProjectionKind kind) noexcept {
    return kind == ProjectionKind::QSA_Q || kind == ProjectionKind::QSA_V;
}

inline constexpr ProjectionSpec expected_spec(ProjectionKind kind) noexcept {
    switch (kind) {
        case ProjectionKind::QSA_Q:
            return {kind, kA3bHidden, kA3bQOut, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, true, false, false, false,
                    "QSA_Q", "self_attn.q_proj"};
        case ProjectionKind::QSA_K:
            return {kind, kA3bHidden, kA3bKvOut, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, true, false, false, false,
                    "QSA_K", "self_attn.k_proj"};
        case ProjectionKind::QSA_V:
            return {kind, kA3bHidden, kA3bKvOut, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, true, false, false, false,
                    "QSA_V", "self_attn.v_proj"};
        case ProjectionKind::QSA_O:
            return {kind, kA3bAttnValue, kA3bHidden, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, true, false, false, false,
                    "QSA_O", "self_attn.o_proj"};
        case ProjectionKind::GDN_OUT:
            return {kind, kA3bAttnValue, kA3bHidden, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, false, true, false, false,
                    "GDN_OUT", "linear_attn.out_proj"};
        case ProjectionKind::SHEXP_DOWN:
            return {kind, kA3bFf, kA3bHidden, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, false, false, false, false,
                    "SHEXP_DOWN", "mlp.shared_expert.down_proj"};
        case ProjectionKind::ROUTED_DOWN:
            return {kind, kA3bFf, kA3bHidden, BaseWeightFormat::MXFP8_EXPERTS_T46,
                    TensorLayout::Routed_A_ExpRankIn_B_ExpRankOut, false, false, false, true,
                    "ROUTED_DOWN", "mlp.experts.down_proj"};
        case ProjectionKind::HEAD_I8:
            return {kind, kA3bHidden, kA3bVocab, BaseWeightFormat::INT8_HEAD_PLANES,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, false, false, true, false,
                    "HEAD_I8", "lm_head"};
        default:
            return {ProjectionKind::COUNT, 0, 0, BaseWeightFormat::Q8_0_DENSE_GGUF,
                    TensorLayout::RowMajor_A_RankIn_B_OutRank, false, false, false, false,
                    "UNKNOWN", ""};
    }
}

inline constexpr const char* projection_name(ProjectionKind kind) noexcept {
    return expected_spec(kind).canonical_name;
}

inline constexpr const char* origin_name(DeltaOrigin origin) noexcept {
    switch (origin) {
        case DeltaOrigin::QsaQvFp32Bridge: return "QsaQvFp32Bridge";
        case DeltaOrigin::RegoOrdinaryKernel: return "RegoOrdinaryKernel";
        case DeltaOrigin::RegoRoutedKernel: return "RegoRoutedKernel";
        case DeltaOrigin::HeadReadoutBridge: return "HeadReadoutBridge";
        default: return "Unspecified";
    }
}

inline constexpr bool layer_accepts_projection(int32_t layer, ProjectionKind kind) noexcept {
    const ProjectionSpec spec = expected_spec(kind);
    if (spec.kind == ProjectionKind::COUNT) return false;
    if (spec.head_only) return layer == kHeadLayerSentinel;
    if (layer < 0 || layer >= kA3bLayers) return false;
    if (spec.qsa_only) return is_a3b_qsa_layer(layer);
    if (spec.gdn_only) return is_a3b_gdn_layer(layer);
    return true;
}

// Canonical owner dispatch policy: prevents dual ownership between ReGo and PR #3919 bridge.
inline constexpr DeltaOrigin canonical_owner_of(ProjectionKind kind) noexcept {
    switch (kind) {
        case ProjectionKind::QSA_Q:
        case ProjectionKind::QSA_V:
            return DeltaOrigin::QsaQvFp32Bridge;
        case ProjectionKind::QSA_K:
        case ProjectionKind::QSA_O:
        case ProjectionKind::GDN_OUT:
        case ProjectionKind::SHEXP_DOWN:
            return DeltaOrigin::RegoOrdinaryKernel;
        case ProjectionKind::ROUTED_DOWN:
            return DeltaOrigin::RegoRoutedKernel;
        case ProjectionKind::HEAD_I8:
            return DeltaOrigin::HeadReadoutBridge;
        default:
            return DeltaOrigin::Unspecified;
    }
}

// ---------------------------------------------------------------------------
// 3. Scaling contract & unified host/device descriptors
// ---------------------------------------------------------------------------
struct ScaleSpec {
    float alpha = 0.0f;
    int32_t rank = 0;
    float runtime_multiplier = 1.0f;  // 0.0f => exact zero-delta check; 1.0f => nominal; 2.0f => 2x parity
    ScaleMode mode = ScaleMode::StandardAlphaOverR;

    BASALT_R1_HD bool valid() const noexcept {
        if (rank <= 0 || rank > kMaxRank) return false;
        if (mode != ScaleMode::StandardAlphaOverR) return false;
#if defined(__CUDA_ARCH__)
        if (!isfinite(alpha) || !isfinite(runtime_multiplier)) return false;
#else
        if (!std::isfinite(alpha) || !std::isfinite(runtime_multiplier)) return false;
#endif
        return alpha > 0.0f;
    }

    BASALT_R1_HD float entry_scale() const noexcept {
        return rank > 0 ? (alpha / static_cast<float>(rank)) : 0.0f;
    }

    BASALT_R1_HD float effective_scale() const noexcept {
        return entry_scale() * runtime_multiplier;
    }
};

struct UnifiedLoraDescriptor {
    uint64_t adapter_generation = 0;   // 0 = base model; monotonic process-local generation ID
    int32_t layer = -1;
    ProjectionKind kind = ProjectionKind::COUNT;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    ScaleSpec scale{};
    TensorLayout layout = TensorLayout::RowMajor_A_RankIn_B_OutRank;
    GdnChannelOrder gdn_order = GdnChannelOrder::NotApplicable;

    bool validate(std::string& err) const {
        if (!layer_accepts_projection(layer, kind)) {
            err = "UnifiedLoraDescriptor: projection " + std::string(projection_name(kind)) +
                  " is invalid for layer " + std::to_string(layer);
            return false;
        }
        const ProjectionSpec spec = expected_spec(kind);
        if (in_dim != spec.in_dim || out_dim != spec.out_dim) {
            err = "UnifiedLoraDescriptor: shape mismatch for " + std::string(spec.canonical_name) +
                  " got [" + std::to_string(in_dim) + "->" + std::to_string(out_dim) +
                  "], expected [" + std::to_string(spec.in_dim) + "->" + std::to_string(spec.out_dim) + "]";
            return false;
        }
        if (layout != spec.layout) {
            err = "UnifiedLoraDescriptor: layout mismatch for " + std::string(spec.canonical_name);
            return false;
        }
        if (kind == ProjectionKind::GDN_OUT && gdn_order != GdnChannelOrder::GgufInterleavedNative) {
            err = "UnifiedLoraDescriptor: GDN_OUT requires GdnChannelOrder::GgufInterleavedNative "
                  "(fixes ReGo2552 unpermuted 30/32 head mismatch via gdn_permute_index)";
            return false;
        }
        if (!scale.valid()) {
            err = "UnifiedLoraDescriptor: invalid rank/alpha/multiplier (requires 1<=r<=128, alpha>0, finite multiplier, standard alpha/r)";
            return false;
        }
        return true;
    }

    size_t factor_elements_a() const noexcept {
        const size_t experts = (kind == ProjectionKind::ROUTED_DOWN) ? static_cast<size_t>(kA3bExperts) : 1u;
        return experts * static_cast<size_t>(scale.rank) * static_cast<size_t>(in_dim);
    }

    size_t factor_elements_b() const noexcept {
        const size_t experts = (kind == ProjectionKind::ROUTED_DOWN) ? static_cast<size_t>(kA3bExperts) : 1u;
        return experts * static_cast<size_t>(out_dim) * static_cast<size_t>(scale.rank);
    }
};

// Graph-stable POD device descriptor. CUDA Graphs capture only the address of
// this struct; rank, pointers, and runtime_scale are loaded dynamically on replay.
struct alignas(16) UnifiedDeviceSlot {
    const float* a = nullptr;       // device FP32 A[rank, in_dim]
    const float* b = nullptr;       // device FP32 B[out_dim, rank]
    float entry_scale = 0.0f;       // alpha / rank
    float runtime_scale = 1.0f;     // dynamic scaling multiplier (0.0, 1.0, 2.0, -1.0, ...)
    int32_t rank = 0;               // 0 => inactive / base pass-through
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    uint32_t generation = 0;        // bound adapter generation (0 = base)
    int16_t layer = -1;
    uint8_t kind = static_cast<uint8_t>(ProjectionKind::COUNT);
    uint8_t flags = 0;              // bit 0: enforce_single_delta_owner

    BASALT_R1_HD float effective_scale() const noexcept {
        return (rank > 0 && a != nullptr && b != nullptr) ? (entry_scale * runtime_scale) : 0.0f;
    }

    BASALT_R1_HD bool is_active() const noexcept {
        return rank > 0 && a != nullptr && b != nullptr && effective_scale() != 0.0f;
    }
};
static_assert(std::is_trivially_copyable_v<UnifiedDeviceSlot>,
              "UnifiedDeviceSlot must be trivially copyable for cudaMemcpy into graph-stable device tables");

// ---------------------------------------------------------------------------
// 4. Hard Runtime Single-Delta Guard (prevents ReGo + #3919 double-application)
// ---------------------------------------------------------------------------
// Enforces two hard invariants per forward pass:
//   (a) Layer/projection compatibility (blocks wrong-layer bugs, e.g. QSA on layer 0).
//   (b) Each (layer, ProjectionKind) can be claimed AT MOST ONCE per forward pass,
//       and ONLY by its canonical_owner_of(kind) when strict_owner is enabled.
// Thread-safe across host threads via atomic bitmask fetch_or per layer.
class ProjectionDeltaGuard {
public:
    struct Violation {
        bool occurred = false;
        uint64_t pass_id = 0;
        int32_t layer = -1;
        ProjectionKind kind = ProjectionKind::COUNT;
        DeltaOrigin previous_origin = DeltaOrigin::Unspecified;
        DeltaOrigin attempted_origin = DeltaOrigin::Unspecified;
        std::string message;
    };

    explicit ProjectionDeltaGuard(bool strict_owner = true) noexcept : strict_owner_(strict_owner) {
        reset_masks();
    }

    void begin_pass(uint64_t pass_id, uint64_t adapter_generation, ForwardPhase phase) noexcept {
        pass_id_ = pass_id;
        adapter_generation_ = adapter_generation;
        phase_ = phase;
        pass_active_ = true;
        applied_count_.store(0, std::memory_order_relaxed);
        last_violation_ = Violation{};
        reset_masks();
    }

    void end_pass() noexcept {
        pass_active_ = false;
    }

    bool try_claim(int32_t layer, ProjectionKind kind, DeltaOrigin origin, std::string& err) {
        if (!pass_active_) {
            record_violation(layer, kind, DeltaOrigin::Unspecified, origin,
                             "SINGLE-DELTA GUARD VIOLATION: try_claim called outside an active forward pass");
            err = last_violation_.message;
            return false;
        }
        if (!layer_accepts_projection(layer, kind)) {
            record_violation(layer, kind, DeltaOrigin::Unspecified, origin,
                             "SINGLE-DELTA GUARD VIOLATION: wrong layer " + std::to_string(layer) +
                             " for projection " + std::string(projection_name(kind)));
            err = last_violation_.message;
            return false;
        }
        if (strict_owner_) {
            const DeltaOrigin expected = canonical_owner_of(kind);
            if (origin != expected) {
                record_violation(layer, kind, expected, origin,
                                 "SINGLE-DELTA GUARD VIOLATION: non-canonical owner " +
                                 std::string(origin_name(origin)) + " attempted " +
                                 std::string(projection_name(kind)) + " on layer " + std::to_string(layer) +
                                 " (sole canonical owner is " + std::string(origin_name(expected)) + ")");
                err = last_violation_.message;
                return false;
            }
        }
        const uint8_t bit = static_cast<uint8_t>(1u << static_cast<uint8_t>(kind));
        const uint8_t prev = applied_mask_[static_cast<size_t>(layer)].fetch_or(bit, std::memory_order_acq_rel);
        if ((prev & bit) != 0u) {
            const DeltaOrigin prev_origin =
                static_cast<DeltaOrigin>(origin_table_[static_cast<size_t>(layer)][static_cast<size_t>(kind)]
                                             .load(std::memory_order_acquire));
            record_violation(layer, kind, prev_origin, origin,
                             "DOUBLE-DELTA GUARD VIOLATION: layer=" + std::to_string(layer) +
                             " proj=" + std::string(projection_name(kind)) +
                             " already received a LoRA delta from " + std::string(origin_name(prev_origin)) +
                             " in pass=" + std::to_string(pass_id_) +
                             "; refused duplicate delta from " + std::string(origin_name(origin)));
            err = last_violation_.message;
            return false;
        }
        origin_table_[static_cast<size_t>(layer)][static_cast<size_t>(kind)].store(
            static_cast<uint8_t>(origin), std::memory_order_release);
        applied_count_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool was_applied(int32_t layer, ProjectionKind kind) const noexcept {
        if (layer < 0 || layer >= kMaxGuardedLayers || kind >= ProjectionKind::COUNT) return false;
        const uint8_t bit = static_cast<uint8_t>(1u << static_cast<uint8_t>(kind));
        return (applied_mask_[static_cast<size_t>(layer)].load(std::memory_order_acquire) & bit) != 0u;
    }

    bool is_pass_active() const noexcept { return pass_active_; }
    uint64_t pass_id() const noexcept { return pass_id_; }
    uint64_t adapter_generation() const noexcept { return adapter_generation_; }
    ForwardPhase phase() const noexcept { return phase_; }
    uint32_t applied_count() const noexcept { return applied_count_.load(std::memory_order_relaxed); }
    uint64_t total_violations() const noexcept { return total_violations_.load(std::memory_order_relaxed); }
    const Violation& last_violation() const noexcept { return last_violation_; }

private:
    void reset_masks() noexcept {
        for (auto& m : applied_mask_) m.store(0u, std::memory_order_relaxed);
        for (auto& row : origin_table_) {
            for (auto& cell : row) cell.store(0u, std::memory_order_relaxed);
        }
    }

    void record_violation(int32_t layer, ProjectionKind kind, DeltaOrigin prev, DeltaOrigin curr,
                          std::string msg) {
        total_violations_.fetch_add(1, std::memory_order_relaxed);
        last_violation_.occurred = true;
        last_violation_.pass_id = pass_id_;
        last_violation_.layer = layer;
        last_violation_.kind = kind;
        last_violation_.previous_origin = prev;
        last_violation_.attempted_origin = curr;
        last_violation_.message = std::move(msg);
    }

    bool strict_owner_ = true;
    bool pass_active_ = false;
    uint64_t pass_id_ = 0;
    uint64_t adapter_generation_ = 0;
    ForwardPhase phase_ = ForwardPhase::DecodeSingle;
    std::array<std::atomic<uint8_t>, kMaxGuardedLayers> applied_mask_{};
    std::array<std::array<std::atomic<uint8_t>, static_cast<size_t>(ProjectionKind::COUNT)>,
               kMaxGuardedLayers> origin_table_{};
    std::atomic<uint32_t> applied_count_{0};
    std::atomic<uint64_t> total_violations_{0};
    Violation last_violation_{};
};

// RAII scope ensuring begin_pass / end_pass are balanced on every forward exit path.
class ForwardPassGuardScope {
public:
    ForwardPassGuardScope(ProjectionDeltaGuard* guard, uint64_t pass_id, uint64_t generation,
                          ForwardPhase phase) noexcept
        : guard_(guard) {
        if (guard_) guard_->begin_pass(pass_id, generation, phase);
    }
    ~ForwardPassGuardScope() {
        if (guard_) guard_->end_pass();
    }
    ForwardPassGuardScope(const ForwardPassGuardScope&) = delete;
    ForwardPassGuardScope& operator=(const ForwardPassGuardScope&) = delete;

private:
    ProjectionDeltaGuard* guard_;
};

}  // namespace basalt::models::qwen4exp::lora::r1
