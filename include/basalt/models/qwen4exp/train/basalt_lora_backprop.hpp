// basalt_lora_backprop.hpp
// Native Analytical Backpropagation Engine for Basalt Qwen4-35B-A3B (MXFP8/Q8_0/HC8/head_i8).
//
// Reads Basalt's frozen on-device quantized weights directly (ZERO BF16 base weights, ZERO historical adapters,
// ZERO external training/repackaging, ZERO head-only / logit_bias / MeZO / probe substitutes).
//
// Architectural contract verified against rego_src (commit 96a0e4a3591e121f5bcdd8a5f885ed25341b18b7):
//   - Qwen4-35B-A3B (kA3b): 40 layers (30 GDN + 10 QSA at l % 4 == 3), n_embd=2048, hc=4, hc_lr=256,
//     QSA: n_head=16, n_head_kv=2, head_dim=256, n_rot=64 (half-split RoPE), GQA kvh = h / (n_head / n_head_kv),
//     GDN: S=128, ssm_k_heads=16, ssm_v_heads=32, conv=4, C=8192, ZV=4096, interleaved qh = h % ssm_k_heads,
//     MoE: 256 MXFP8 (type 46, 132B/128-val) routed experts (top-8), n_ff=512, shared expert Q8_0 + BF16 scalar gate,
//     HC: 4-stream gated residual (per-stream RMSNorm -> W_down -> /hc -> SiLU -> W_up -> sigmoid -> stream mean;
//         W_inject -> 2*sigmoid(inj/hc)*bo + R), formats: BF16 / HC8 (int8+fp16 per 32) / HC_FP8 (E4M3+bf16 per row),
//     Head: head_i8 [248320][2048] row-major int8 OR in-place i8p bit-plane packed + fp32 [248320] row scales.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::train {

// ============================================================================
// 1. Model Geometry & Projection Targets (1:1 aligned with rego_src kA3b)
// ============================================================================

struct TrainGeometry {
    int n_layers = 40;
    int qsa_interval = 4;        // QSA layers: l % qsa_interval == qsa_interval - 1 (3,7,...,39)
    int n_embd = 2048;           // hidden size H
    int hc = 4;                  // hyper-connection streams
    int hc_lr = 256;             // hyper-connection low-rank bottleneck
    // QSA
    int n_head = 16;
    int n_head_kv = 2;
    int head_dim = 256;
    int n_rot = 64;              // half-split RoPE dimension count
    float rope_freq_base = 10000000.0f;  // default Qwen4 RoPE theta; override from pack metadata
    // GDN
    int ssm_state_size = 128;    // S
    int ssm_k_heads = 16;        // HK
    int ssm_v_heads = 32;        // HV
    int ssm_d_conv = 4;          // depthwise conv taps
    bool gdn_gate_silu = false;  // false -> sigmoid(z), true -> silu(z)
    // MoE
    int n_expert = 256;
    int n_expert_used = 8;       // K (top-K)
    int n_ff = 512;              // routed & shared expert FFN width
    bool norm_topk = true;       // renormalize top-K softmax weights to sum to 1
    // Vocab & norms
    int n_vocab = 248320;
    float rms_eps = 1e-6f;

    __host__ __device__ constexpr bool is_qsa(int layer) const {
        return qsa_interval > 0 && (layer % qsa_interval) == (qsa_interval - 1);
    }
    __host__ __device__ constexpr int hc_dim() const { return hc * n_embd; }
    __host__ __device__ constexpr int qsa_q_dim() const { return n_head * head_dim; }
    __host__ __device__ constexpr int qsa_q_full_dim() const { return 2 * n_head * head_dim; }
    __host__ __device__ constexpr int qsa_kv_dim() const { return n_head_kv * head_dim; }
    __host__ __device__ constexpr int gdn_conv_channels() const {
        return 2 * ssm_state_size * ssm_k_heads + ssm_state_size * ssm_v_heads;
    }
    __host__ __device__ constexpr int gdn_value_dim() const { return ssm_state_size * ssm_v_heads; }
};

// Mirrors basalt::models::qwen4exp::lora::Target exactly.
enum class TrainTarget : int {
    Q = 0,           // QSA attn_q:       in = n_embd (2048),    out = 2*n_head*head_dim (8192)
    K = 1,           // QSA attn_k:       in = n_embd (2048),    out = n_head_kv*head_dim (512)
    V = 2,           // QSA attn_v:       in = n_embd (2048),    out = n_head_kv*head_dim (512)
    O = 3,           // QSA attn_output:  in = n_head*head_dim (4096), out = n_embd (2048)
    GdnOut = 4,      // GDN ssm_out:      in = ssm_value_dim (4096),   out = n_embd (2048)
    SharedDown = 5,  // MoE shared down:  in = n_ff (512),       out = n_embd (2048)
    ExpertDown = 6,  // MoE routed down:  in = n_ff (512),       out = n_embd (2048), per expert
};

// ============================================================================
// 2. Read-Only Quantized Base Weight Views (direct device pointers, ZERO BF16 copy)
// ============================================================================

struct HeadI8View {
    const uint8_t* codes = nullptr;   // [n_out][n_in]: raw signed int8 (if !packed_i8p) OR i8p bit-planes (if packed_i8p)
    const float* scales = nullptr;    // [n_out] FP32 per-row scale (at plane + align16(n_out*n_in))
    int n_in = 0;                     // 2048 (must be multiple of 128 when packed_i8p == true)
    int n_out = 0;                    // 248320
    bool packed_i8p = true;           // true for NativeHead::i8p() after NativeHead::finish()
};

// GGML block_q8_0 (type 8): 2-byte fp16 scale + 32 signed int8 quants = 34 bytes per 32 elements.
struct Q8_0WeightView {
    const void* data = nullptr;       // device pointer to row-major block_q8_0 [n_out][n_in / 32]
    int n_in = 0;                     // multiple of 32
    int n_out = 0;
};

struct Bf16WeightView {
    const uint16_t* data = nullptr;   // device pointer to row-major BF16 [n_out][n_in]
    int n_in = 0;
    int n_out = 0;
};

enum class HcFormat : int {
    BF16 = 0,    // uint16_t [rows][cols]
    HC8 = 1,     // int8_t q[rows][cols] + uint16_t fp16 scales s[rows][srow], group=32 (Qwen4-35B-A3B hc8 section)
    HC_FP8 = 2,  // uint8_t E4M3 codes[rows][cols] + uint16_t bf16 row scales[rows] (hc_fp8_mix section)
};

struct HcMatrixView {
    HcFormat format = HcFormat::BF16;
    const void* codes = nullptr;      // BF16: uint16_t*, HC8: int8_t*, HC_FP8: uint8_t*
    const void* scales = nullptr;     // BF16: nullptr, HC8: uint16_t* (fp16), HC_FP8: uint16_t* (bf16)
    int rows = 0;
    int cols = 0;
    int srow = 0;                     // HC8 only: scale stride per row in fp16 elems = ((cols/32 + 7) & ~7)
};

// Basalt MXFP8 (type 46) matrix view: 132 bytes per 128 values (4 UE8M0 scales + 128 OCP E4M3 codes).
struct Mxfp8WeightView {
    const void* data = nullptr;       // device pointer to [n_out][n_in / 128] of block_mxfp8
    int n_in = 0;                     // multiple of 128
    int n_out = 0;
};

// Complete read-only view of one Hyper-Connection half (hc_attn_* or hc_ffn_* or output_hc_*).
struct HcHalfWeightsView {
    const float* w_norm = nullptr;    // FP32 [hc * n_embd] (already has +1 folded)
    HcMatrixView w_down;              // [hc_lr][hc * n_embd]
    HcMatrixView w_up;                // [hc * n_embd][hc_lr]
    HcMatrixView w_inject;            // [hc][hc * n_embd] (unused/null codes for output_hc)
    bool has_inject = true;
};

// Layout of a single MXFP8 routed expert blob on GPU (matches moe_tile.cu::layout_of).
struct Mxfp8ExpertLayout {
    size_t gu_row = 0;    // (n_embd / 128) * 132
    size_t d_row = 0;     // (n_ff / 128) * 132
    size_t up_off = 0;    // n_ff * gu_row
    size_t down_off = 0;  // 2 * up_off
    size_t bytes = 0;     // down_off + n_embd * d_row

    static Mxfp8ExpertLayout make(int n_embd, int n_ff) {
        Mxfp8ExpertLayout L;
        L.gu_row = static_cast<size_t>(n_embd / 128) * 132u;
        L.d_row = static_cast<size_t>(n_ff / 128) * 132u;
        L.up_off = static_cast<size_t>(n_ff) * L.gu_row;
        L.down_off = 2u * L.up_off;
        L.bytes = L.down_off + static_cast<size_t>(n_embd) * L.d_row;
        return L;
    }
};

struct LayerWeightsView {
    int layer = 0;
    bool is_qsa = false;

    HcHalfWeightsView hc_attn;
    HcHalfWeightsView hc_ffn;

    // QSA frozen weights (valid iff is_qsa)
    Q8_0WeightView w_q;               // [n_embd -> 2*n_head*head_dim]
    Q8_0WeightView w_k;               // [n_embd -> n_head_kv*head_dim]
    Q8_0WeightView w_v;               // [n_embd -> n_head_kv*head_dim]
    Q8_0WeightView w_o;               // [n_head*head_dim -> n_embd]
    const float* w_q_norm = nullptr;  // FP32 [head_dim]
    const float* w_k_norm = nullptr;  // FP32 [head_dim]

    // GDN frozen weights (valid iff !is_qsa)
    Q8_0WeightView w_qkv;             // [n_embd -> C]
    Q8_0WeightView w_gate;            // [n_embd -> ZV]
    Q8_0WeightView w_ssm_out;         // [ZV -> n_embd]
    Bf16WeightView w_alpha;           // [n_embd -> HV]
    Bf16WeightView w_beta;            // [n_embd -> HV]
    const float* w_conv = nullptr;    // FP32 [C][4]
    const float* w_ssm_norm = nullptr;// FP32 [S]
    const float* w_dt_bias = nullptr; // FP32 [HV]
    const float* w_ssm_a = nullptr;   // FP32 [HV]

    // MoE frozen weights (all layers)
    Bf16WeightView w_router;          // [n_embd -> n_expert]
    Bf16WeightView w_shared_gate_inp; // [n_embd -> 1]
    Q8_0WeightView w_shared_gate;     // [n_embd -> n_ff]
    Q8_0WeightView w_shared_up;       // [n_embd -> n_ff]
    Q8_0WeightView w_shared_down;     // [n_ff -> n_embd]
    Mxfp8ExpertLayout expert_layout;
};

// ============================================================================
// 3. Mutable Trainable LoRA Slot (device-resident FP32 factors & gradients)
// ============================================================================

// Device-resident (VRAM cudaMalloc ONLY -- never cudaHostAllocMapped) mutable LoRA factors & gradients.
// GdnOut factors follow Basalt's GGUF-native interleaved value-head channel order (matching b.y / v_.y_ / m.yn
// and qh = head % ssm_k_heads) so forward and analytical backward match 100% with zero channel permutation.
struct TrainLoraSlot {
    int layer = -1;
    TrainTarget target = TrainTarget::O;
    int expert_id = -1;       // >= 0 only for TrainTarget::ExpertDown; -1 for ordinary projections
    int rank = 0;
    int in = 0;
    int out = 0;
    float scale = 0.0f;       // alpha / rank
    bool active = false;      // false -> skip LoRA forward/backward (reproduces base exactly)

    float* a = nullptr;       // device FP32 [rank][in], row-major
    float* b = nullptr;       // device FP32 [out][rank], row-major
    float* grad_a = nullptr;  // device FP32 [rank][in], accumulated across backward calls
    float* grad_b = nullptr;  // device FP32 [out][rank], accumulated across backward calls
};

// ============================================================================
// 4. Forward Activation Tape (captures exact FP32 activations from Basalt forward)
// ============================================================================

struct LayerTape {
    int layer = 0;
    bool is_qsa = false;

    // Hyper-Connection Half 1 (Attention / Mixer)
    float* R_in_attn = nullptr;       // [hc * n_embd] residual entering layer l
    float* mixed_attn = nullptr;      // [n_embd] gr_read output entering QSA/GDN
    float* inj_attn = nullptr;        // [hc] raw injection logits from hc_attn gr_read
    float* bo_attn = nullptr;         // [n_embd] QSA/GDN block output before gr_write

    // Hyper-Connection Half 2 (MoE / FFN)
    float* R_in_ffn = nullptr;        // [hc * n_embd] residual after attn gr_write
    float* mixed_ffn = nullptr;       // [n_embd] gr_read output entering MoE
    float* inj_ffn = nullptr;         // [hc] raw injection logits from hc_ffn gr_read
    float* bo_ffn = nullptr;          // [n_embd] MoE block output before gr_write

    // QSA activation records (valid iff is_qsa)
    float* q_full = nullptr;          // [2 * n_head * head_dim] post-(W_q + LoRA_Q)
    float* k_raw = nullptr;           // [n_head_kv * head_dim]  post-(W_k + LoRA_K), pre-norm/RoPE
    float* v_cur = nullptr;           // [n_head_kv * head_dim]  post-(W_v + LoRA_V)
    float* q_rot = nullptr;           // [n_head * head_dim]     post-norm + post-RoPE
    float* k_rot = nullptr;           // [n_head_kv * head_dim]  post-norm + post-RoPE
    float* attn_pre_gate = nullptr;   // [n_head * head_dim]     attention output before sigmoid gate
    float* attn_gated = nullptr;      // [n_head * head_dim]     gated attention output entering W_o + LoRA_O
    // Selected KV cells (dequantized FP32 [n_head_kv][sel_count][head_dim]) for exact attention backward
    float* k_sel = nullptr;           // device pointer (may live in tape or caller scratch)
    float* v_sel = nullptr;           // device pointer
    int pos = 0;                      // token position for RoPE / inverse RoPE
    int sel_count = 0;                // number of attended KV cells (1..max_kv_cells)
    int self_kv_idx = -1;             // index in [0, sel_count) corresponding to current token's own K/V (-1 if absent)

    // GDN activation records (valid iff !is_qsa)
    float* state_prev = nullptr;      // [S * HV * S] GDN recurrent state snapshot BEFORE current token step
    float* qkv_raw = nullptr;         // [C]          post W_qkv
    float* conv_out = nullptr;        // [C]          pre-SiLU conv1d output
    float* h_silu_qk = nullptr;       // [2 * HK * S] post-SiLU, pre-L2-norm q and k
    float* h_post_l2 = nullptr;       // [C]          post-L2-norm q, k and post-SiLU v
    float* alpha_raw = nullptr;       // [HV]         pre-softplus W_alpha @ mixed
    float* beta_raw = nullptr;        // [HV]         pre-sigmoid  W_beta  @ mixed
    float* gate = nullptr;            // [HV]         softplus(alpha + dt) * ssm_a
    float* beta = nullptr;            // [HV]         sigmoid(beta_raw)
    float* z = nullptr;               // [ZV]         W_gate @ mixed
    float* o_pre_norm = nullptr;      // [ZV]         recurrence output before out_norm
    float* y_out = nullptr;           // [ZV]         gated RMSNorm output entering ssm_out + LoRA_GdnOut

    // MoE activation records (all layers)
    float* router_logits = nullptr;   // [n_expert]
    int32_t* router_ids = nullptr;    // [K] device array of forward-selected expert IDs
    float* router_weights = nullptr;  // [K] device array of forward router weights
    uint64_t* routed_ptrs = nullptr;  // [K] device array of GPU pointers to selected MXFP8 expert blobs
    float* routed_parts = nullptr;    // [K * n_embd] unweighted expert outputs (incl. ExpertDown LoRA if active)
    float* routed_gate = nullptr;     // [K * n_ff]   pre-SwiGLU gate outputs of selected experts
    float* routed_up = nullptr;       // [K * n_ff]   pre-SwiGLU up outputs of selected experts
    float* shared_gate = nullptr;     // [n_ff]       shared expert pre-SwiGLU gate
    float* shared_up = nullptr;       // [n_ff]       shared expert pre-SwiGLU up
    float* shared_raw = nullptr;      // [n_embd]     shared expert output BEFORE scalar sigmoid gate
    float* shared_gate_logit = nullptr; // [1]        w_shared_gate_inp . mixed_ffn
    int k_active = 0;                 // active top-K routed experts (<= n_expert_used; 0 skips routed experts)
    bool has_routed_experts = true;   // false only in dense/ablation mode
};

// Complete forward tape for layers [layer_start, n_layers) + output head for one target decision position.
class ForwardTape {
public:
    ForwardTape() = default;
    ~ForwardTape();
    ForwardTape(const ForwardTape&) = delete;
    ForwardTape& operator=(const ForwardTape&) = delete;

    // Allocates one contiguous device arena for layers [layer_start, g.n_layers).
    // max_kv_cells: capacity for recorded K_sel/V_sel per QSA layer (e.g. 2048).
    // max_legal_actions: capacity for legal action token IDs & raw FP32 logits (e.g. 64).
    bool init(const TrainGeometry& g, int layer_start, int max_kv_cells, int max_legal_actions, std::string& err);
    void release();

    bool ready() const { return arena_ != nullptr; }
    int layer_start() const { return layer_start_; }
    int layer_count() const { return static_cast<int>(layers_.size()); }
    size_t arena_bytes() const { return arena_bytes_; }
    const TrainGeometry& geom() const { return g_; }

    LayerTape* layer(int l);
    const LayerTape* layer(int l) const;

    // Final output head records (device pointers)
    float* R_final() const { return R_final_; }              // [hc * n_embd]
    float* head_mixed() const { return head_mixed_; }        // [n_embd]
    float* legal_logits() const { return legal_logits_; }    // [max_legal_actions] exact raw FP32 logits
    int32_t* legal_ids() const { return legal_ids_; }        // [max_legal_actions] vocab token IDs
    int n_legal = 0;
    int target_legal_idx = -1;       // index in [0, n_legal) for legal-action CE loss
    // Optional full-vocab mode (when use_full_vocab_loss == true):
    bool use_full_vocab_loss = false;
    const float* full_vocab_logits = nullptr;  // non-owning pointer to Verifier::head_logits_ [n_vocab]
    int target_vocab_id = -1;

    // Recording helpers invoked directly from Basalt's eager forward pass (stream-ordered async D2D copies).
    // HARD INVARIANT: head_was_screened MUST be false (head_keep == 0, exact all-row i8p_head). Passing true
    // returns cudaErrorInvalidValue so top-6-bit screened i8p_vhead logits can NEVER corrupt legal-action CE.
    cudaError_t record_hc_attn(int l, const float* R_in, const float* mixed, const float* inj,
                               const float* bo, cudaStream_t stream);
    cudaError_t record_hc_ffn(int l, const float* R_in, const float* mixed, const float* inj,
                              const float* bo, cudaStream_t stream);
    cudaError_t record_final_head(const float* R_final, const float* head_mixed, const float* all_logits,
                                  const int32_t* host_legal_ids, int num_legal, int target_idx,
                                  bool head_was_screened, cudaStream_t stream);

private:
    TrainGeometry g_{};
    int layer_start_ = 0;
    int max_kv_cells_ = 0;
    int max_legal_actions_ = 0;
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    std::vector<LayerTape> layers_;
    float* R_final_ = nullptr;
    float* head_mixed_ = nullptr;
    float* legal_logits_ = nullptr;
    int32_t* legal_ids_ = nullptr;
};

// ============================================================================
// 5. Reusable Backward Scratch Workspace (zero per-step allocations)
// ============================================================================

struct BackpropWorkspace {
    BackpropWorkspace() = default;
    ~BackpropWorkspace();
    BackpropWorkspace(const BackpropWorkspace&) = delete;
    BackpropWorkspace& operator=(const BackpropWorkspace&) = delete;

    bool init(const TrainGeometry& g, int max_rank, int max_kv_cells, int max_legal_actions, std::string& err);
    void release();
    bool ready() const { return arena_ != nullptr; }
    size_t bytes() const { return bytes_; }

    // Primary residual & projection gradients
    float* d_logits = nullptr;         // [max(n_vocab, max_legal_actions)]
    float* d_loss = nullptr;           // [1] scalar CE loss on device
    float* d_probs = nullptr;          // [max_legal_actions]
    float* d_head_mixed = nullptr;     // [n_embd]
    float* dR = nullptr;               // [hc * n_embd]
    float* dR_tmp = nullptr;           // [hc * n_embd]
    float* dbo = nullptr;              // [n_embd]
    float* dmixed = nullptr;           // [n_embd]
    float* dinj = nullptr;             // [hc]

    // HC intermediate recomputation & backward buffers
    float* hc_rs = nullptr;            // [hc]
    float* hc_xn = nullptr;            // [hc * n_embd]
    float* hc_u_down = nullptr;        // [hc_lr]
    float* hc_lo = nullptr;            // [hc_lr]
    float* hc_gate_raw = nullptr;      // [hc * n_embd]
    float* hc_dxn = nullptr;           // [hc * n_embd]
    float* hc_dgate_raw = nullptr;     // [hc * n_embd]
    float* hc_dlo = nullptr;           // [hc_lr]
    float* hc_du_down = nullptr;       // [hc_lr]

    // LoRA intermediate rank scratch (size >= max_rank)
    float* lora_z = nullptr;           // [max_rank] = A x
    float* lora_u = nullptr;           // [max_rank] = B^T g

    // QSA backward scratch
    float* qsa_dattn_gated = nullptr;  // [n_head * head_dim]
    float* qsa_dattn = nullptr;        // [n_head * head_dim]
    float* qsa_dq_full = nullptr;      // [2 * n_head * head_dim]
    float* qsa_dq_rot = nullptr;       // [n_head * head_dim]
    float* qsa_dq_norm = nullptr;      // [n_head * head_dim]
    float* qsa_dk_rot = nullptr;       // [n_head_kv * head_dim]
    float* qsa_dk_norm = nullptr;      // [n_head_kv * head_dim]
    float* qsa_dk_raw = nullptr;       // [n_head_kv * head_dim]
    float* qsa_dv_cur = nullptr;       // [n_head_kv * head_dim]
    float* qsa_scores = nullptr;       // [n_head * max_kv_cells]

    // GDN backward scratch
    float* gdn_dy = nullptr;           // [ZV]
    float* gdn_do_norm = nullptr;      // [ZV]
    float* gdn_do = nullptr;           // [ZV]
    float* gdn_dz = nullptr;           // [ZV]
    float* gdn_dh_post = nullptr;      // [C] (dq, dk, dv)
    float* gdn_dh_silu = nullptr;      // [C]
    float* gdn_dqkv = nullptr;         // [C]
    float* gdn_dgate = nullptr;        // [HV]
    float* gdn_dbeta = nullptr;        // [HV]
    float* gdn_dalpha = nullptr;       // [HV]
    float* gdn_dbeta_raw = nullptr;    // [HV]

    // MoE backward scratch
    float* moe_dpart = nullptr;        // [n_embd]
    float* moe_dh = nullptr;           // [n_ff]
    float* moe_dgate = nullptr;        // [n_ff]
    float* moe_dup = nullptr;          // [n_ff]
    float* moe_h = nullptr;            // [n_ff]
    float* moe_dw_router = nullptr;    // [n_expert_used]
    float* moe_dlogits = nullptr;      // [n_expert]
    float* moe_dy_shared = nullptr;    // [n_embd]

    // Reduction scratch for gradient norm telemetry
    float* norm_scratch = nullptr;     // [1]

    int max_rank = 0;
    int max_kv_cells = 0;
    int max_legal_actions = 0;

private:
    uint8_t* arena_ = nullptr;
    size_t bytes_ = 0;
};

// ============================================================================
// 6. Exact Analytical CUDA Kernel Launchers (implemented in basalt_lora_backprop.cu)
// ============================================================================

// --- 6.1 Cross-Entropy Loss & Softmax Gradient ---

// Computes exact CE loss L = -log softmax(legal_logits)[target_idx] and g[i] = softmax[i] - (i == target_idx).
cudaError_t launch_legal_ce_loss_and_grad(const float* legal_logits, int n_legal, int target_idx,
                                          float* out_grad, float* out_probs, float* out_loss,
                                          cudaStream_t stream);

// Full-vocabulary exact CE loss & gradient over logits[n_vocab].
cudaError_t launch_full_vocab_ce_loss_and_grad(const float* logits, int n_vocab, int target_id,
                                               float* out_grad, float* out_loss, cudaStream_t stream);

// Gather exact raw FP32 logits at legal_ids[0..n_legal) from full vocab logits[n_vocab].
cudaError_t launch_gather_legal_logits(const float* full_logits, const int32_t* legal_ids, int n_legal,
                                       float* out_legal_logits, cudaStream_t stream);

// --- 6.2 Frozen head_i8 Backward (Raw row-major AND in-place i8p bit-plane packed) ---

// Sparse legal-action backward: d_h[j] = sum_{m=0}^{n_legal-1} g_legal[m] * W_head[legal_ids[m], j].
// If accumulate == false, overwrites d_h; if true, adds into d_h.
cudaError_t launch_head_i8_backward_dx_sparse(const HeadI8View& head, const int32_t* legal_ids,
                                              const float* g_legal, int n_legal,
                                              float* d_h, bool accumulate, cudaStream_t stream);

// Dense full-vocab backward: d_h[j] = sum_{r=0}^{n_out-1} g_vocab[r] * W_head[r, j].
cudaError_t launch_head_i8_backward_dx_dense(const HeadI8View& head, const float* g_vocab,
                                             float* d_h, bool accumulate, cudaStream_t stream);

// Exact reference forward & i8p in-place bit-plane packer (matches rego_src/src/models/qwen4exp/kernels/i8p_head.cu).
cudaError_t launch_i8p_pack_rows(uint8_t* codes, int n_in, int n_out, cudaStream_t stream);
cudaError_t launch_head_i8_forward_ref(const HeadI8View& head, const float* h, float* logits,
                                       const int32_t* row_ids, int n_rows, cudaStream_t stream);

// --- 6.3 Exact RMSNorm Backward (Direct + Variance Coupling) ---

// Forward: y[r, j] = x[r, j] * rsqrt(mean_k(x[r, k]^2) + eps) * w[w_per_row ? r*n_cols + j : j].
// Backward: exact Jacobian dx[r, j] (accumulated if accumulate == true).
cudaError_t launch_rmsnorm_backward(const float* x, const float* w, const float* dy,
                                    float* dx, int n_rows, int n_cols, float eps,
                                    bool w_per_row, bool accumulate, cudaStream_t stream);

// --- 6.4 Exact Qwen4 Hyper-Connection (GR) Forward-Recompute & Backward ---

// Exact backward of gr_write: R_out[c, d] = R[c, d] + 2*sigmoid(inj[c]/hc) * bo[d].
// Computes: dR[c,d] = dR_out[c,d] (or += if accum_dR), dbo[d], dinj[c].
cudaError_t launch_hc_write_backward(const float* bo, const float* inj, const float* dR_out,
                                     float* dR, float* dbo, float* dinj,
                                     int n_embd, int hc, bool accum_dR, cudaStream_t stream);

// Exact recomputation of HC read intermediates (rs, xn, u_down, lo, gate_raw, mixed, inj_out) directly from
// R_in and frozen HcHalfWeightsView (supports BF16, HC8, HC_FP8). Used both by forward reference and backward.
cudaError_t launch_hc_read_forward_exact(const float* R_in, const HcHalfWeightsView& w, float eps,
                                         int n_embd, int hc, int hc_lr,
                                         float* rs, float* xn, float* u_down, float* lo, float* gate_raw,
                                         float* mixed_out, float* inj_out, cudaStream_t stream);

// Exact analytical backward through Qwen4's nonlinear gr_read:
//   dmixed[n_embd] + (optional) dinj[hc] -> accumulates exact dR_in[hc * n_embd] into dR_in (when accum_dR=true).
cudaError_t launch_hc_read_backward(const float* R_in, const HcHalfWeightsView& w, float eps,
                                    int n_embd, int hc, int hc_lr,
                                    const float* dmixed, const float* dinj,
                                    float* rs, float* xn, float* u_down, float* lo, float* gate_raw,
                                    float* dxn, float* dgate_raw, float* dlo, float* du_down,
                                    float* dR_in, bool accum_dR, cudaStream_t stream);

// --- 6.5 Exact LoRA Forward & Backward (dB, dA, dx_lora) ---

// Forward: y[t, o] += scale * (B @ (A @ x[t]))[o], contiguous rows (t = 0..rows-1).
cudaError_t launch_lora_forward_add(const float* a, const float* b, float scale, int rank, int in, int out,
                                    const float* x, float* y, int rows, float* scratch_z, cudaStream_t stream);

// Backward: for y = f_quant(x) + scale * B (A x), given upstream g[rows][out] and input x[rows][in]:
//   grad_b[o, r] += sum_t scale * g[t, o] * (A x[t])[r]
//   grad_a[r, i] += sum_t scale * (B^T g[t])[r] * x[t, i]
//   dx[t, i]     += scale * (A^T (B^T g[t]))[i]  (or overwrites if !accum_dx)
cudaError_t launch_lora_backward(const float* a, const float* b, float scale, int rank, int in, int out,
                                 const float* x, const float* g, int rows,
                                 float* grad_a, float* grad_b, float* dx,
                                 bool accum_grad, bool accum_dx,
                                 float* scratch_z, float* scratch_u, cudaStream_t stream);

// --- 6.6 Frozen Quantized Weight Matrix Transposes (dx_quant = W^T @ g) & Reference Forwards ---

// Q8_0 (type 8, 34B per 32 vals): exact dequantized transpose dx[i] += sum_o W_q8_0[o, i] * g[o].
cudaError_t launch_q8_0_transpose_dx(const Q8_0WeightView& w, const float* g, float* dx,
                                     bool accumulate, cudaStream_t stream);
cudaError_t launch_q8_0_forward_ref(const Q8_0WeightView& w, const float* x, float* y,
                                    bool accumulate, cudaStream_t stream);

// BF16 (row-major uint16_t [n_out][n_in]): exact transpose dx[i] += sum_o bf16(W[o, i]) * g[o].
cudaError_t launch_bf16_transpose_dx(const Bf16WeightView& w, const float* g, float* dx,
                                     bool accumulate, cudaStream_t stream);
cudaError_t launch_bf16_forward_ref(const Bf16WeightView& w, const float* x, float* y,
                                    bool accumulate, cudaStream_t stream);

// MXFP8 (type 46, 132B per 128 vals: 4 UE8M0 + 128 OCP E4M3): exact dequantized transpose dx[i] += sum_o W[o, i] * g[o].
cudaError_t launch_mxfp8_transpose_dx(const Mxfp8WeightView& w, const float* g, float* dx,
                                      bool accumulate, cudaStream_t stream);
cudaError_t launch_mxfp8_forward_ref(const Mxfp8WeightView& w, const float* x, float* y,
                                     bool accumulate, cudaStream_t stream);

// --- 6.7 Exact Elementwise / RoPE / QSA / GDN / MoE Sub-Block Kernels ---

// SwiGLU forward: h = silu(g) * u; backward: dg = dh * u * silu'(g), du = dh * silu(g).
cudaError_t launch_swiglu_forward(const float* g, const float* u, float* h, int n, cudaStream_t stream);
cudaError_t launch_swiglu_backward(const float* g, const float* u, const float* dh,
                                   float* dg, float* du, int n, cudaStream_t stream);

// Half-split RoPE (matches rego_src native_rope.cu): inverse == false (forward), inverse == true (exact transpose).
cudaError_t launch_rope_apply_or_transpose(const float* x, float* out, int rows, int head_dim, int n_rot,
                                           int pos, float freq_base, bool inverse, cudaStream_t stream);

// QSA output gate forward/backward: attn_gated[h, d] = attn[h, d] * sigmoid(q_full[h, head_dim + d]).
cudaError_t launch_qsa_gate_backward(const float* attn, const float* q_full, const float* dattn_gated,
                                     float* dattn, float* dq_full, int n_head, int head_dim, cudaStream_t stream);

// QSA single-position GQA attention backward (kvh = h / (n_head / n_head_kv)):
// Computes exact dq_rot[n_head, head_dim], plus self-token dk_rot[n_head_kv, head_dim] & dv_cur[n_head_kv, head_dim]
// when self_kv_idx >= 0.
cudaError_t launch_qsa_attn_backward(const float* q_rot, const float* k_sel, const float* v_sel,
                                     const float* dattn, int n_head, int n_head_kv, int head_dim,
                                     int sel_count, int self_kv_idx,
                                     float* scores_scratch, float* dq_rot, float* dk_rot, float* dv_cur,
                                     cudaStream_t stream);

// GDN output RMSNorm + gate backward: y[h, s] = RMSNorm(o[h], gamma, eps)[s] * act(z[h, s]).
cudaError_t launch_gdn_out_norm_gate_backward(const float* o, const float* z, const float* gamma,
                                              const float* dy, float* do_out, float* dz_out,
                                              int h_v, int state_size, float eps, bool gate_silu,
                                              cudaStream_t stream);

// GDN single-step delta-rule recurrence backward (qh = head % h_k, scale = 1/sqrt(S)):
// Exact analytical derivatives w.r.t. q, k, v, gate, beta (holding state_prev fixed at decision step).
cudaError_t launch_gdn_recurrence_backward(const float* state_prev, const float* q, const float* k, const float* v,
                                           const float* gate, const float* beta, const float* do_in,
                                           int h_k, int h_v, int state_size,
                                           float* dq_out, float* dk_out, float* dv_out,
                                           float* dgate_out, float* dbeta_out, cudaStream_t stream);

// GDN L2-norm backward on q and k heads (y = u / sqrt(sum(u^2) + eps)):
cudaError_t launch_l2_norm_backward(const float* u, const float* dy, float* du,
                                    int n_rows, int n_cols, float eps, cudaStream_t stream);

// GDN conv1d tap-3 + SiLU backward + alpha/beta activation backward:
cudaError_t launch_gdn_pre_backward(const float* conv_out, const float* w_conv, const float* dh_silu,
                                    float* dqkv, int conv_channels, cudaStream_t stream);
cudaError_t launch_gdn_ab_act_backward(const float* alpha_raw, const float* dt_bias, const float* ssm_a,
                                       const float* beta, const float* dgate, const float* dbeta,
                                       float* dalpha_raw, float* dbeta_raw, int h_v, cudaStream_t stream);

// MoE combine + continuous router weight backward (holding discrete top-K ids fixed):
// moe_out = sum_{j=0}^{K-1} w[j] * part[j] + sigmoid(g_sh) * shared_raw.
cudaError_t launch_moe_router_weights_backward(const float* router_logits, const int32_t* router_ids,
                                               const float* router_weights, const float* routed_parts,
                                               const float* dmoe_out, int n_expert, int k_active, int n_embd,
                                               bool norm_topk, float* dw_scratch, float* dlogits_out,
                                               cudaStream_t stream);

// Shared expert scalar sigmoid gate backward:
// shared_out = sigmoid(g_logit) * shared_raw -> dy_shared_raw = sig * dmoe_out,
// dmixed += sig*(1-sig) * (shared_raw . dmoe_out) * w_shared_gate_inp.
cudaError_t launch_shared_gate_backward(const float* shared_raw, const float* shared_gate_logit,
                                        const Bf16WeightView& w_gate_inp, const float* dmoe_out,
                                        float* dy_shared_raw, float* dmixed, bool accum_dmixed,
                                        cudaStream_t stream);

// Vector L2 norm helper (device -> host float) for telemetry.
cudaError_t compute_device_l2_norm(const float* vec, size_t count, float* d_scratch, float& out_norm,
                                   cudaStream_t stream);

// Zero a device buffer cleanly.
cudaError_t zero_device_floats(float* ptr, size_t count, cudaStream_t stream);

// ============================================================================
// 7. Full Multi-Layer Analytical Backpropagation Orchestrator (basalt_lora_train_step.cpp)
// ============================================================================

struct SlotGradStats {
    int layer = -1;
    TrainTarget target = TrainTarget::O;
    int expert_id = -1;
    float grad_a_l2 = 0.0f;
    float grad_b_l2 = 0.0f;
    float param_a_l2 = 0.0f;
    float param_b_l2 = 0.0f;
};

struct LayerGradStats {
    int layer = -1;
    float dR_out_l2 = 0.0f;
    float dR_in_l2 = 0.0f;
    float dmixed_ffn_l2 = 0.0f;
    float dmixed_attn_l2 = 0.0f;
};

struct BackwardConfig {
    bool accumulate_grads = false;          // false -> zero grad_a/grad_b before backward
    bool include_router_weight_grad = true; // continuous softmax+renorm grad w.r.t. router_logits (top-K ids fixed)
    bool include_routed_experts = true;     // exact MXFP8 transpose through top-K active experts
    bool collect_telemetry = true;          // compute ||dA||, ||dB||, ||dR|| diagnostics
    bool use_precomputed_d_logits_vocab = false; // C8-D/E: feed ws.d_logits[n_vocab] straight into head_i8_backward_dense
};

struct BackwardStats {
    float loss_ce = 0.0f;
    std::vector<float> legal_probs;
    float d_head_mixed_l2 = 0.0f;
    float dR_final_l2 = 0.0f;
    std::vector<LayerGradStats> layer_stats;
    std::vector<SlotGradStats> slot_stats;
};

class BackpropEngine {
public:
    BackpropEngine() = default;

    // Runs complete exact analytical reverse-mode backpropagation from captured raw logits through:
    //   CE loss -> head_i8 (raw or i8p) -> output_hc -> layers [g.n_layers - 1 .. tape.layer_start()].
    // Populates grad_a and grad_b on every active TrainLoraSlot in `slots`.
    // Frozen quantized base weights are strictly read-only.
    bool backward(const TrainGeometry& g,
                  const HeadI8View& head,
                  const HcHalfWeightsView& output_hc,
                  const std::vector<LayerWeightsView>& layer_weights,  // indexed by (l - tape.layer_start())
                  const ForwardTape& tape,
                  std::vector<TrainLoraSlot>& slots,
                  BackpropWorkspace& ws,
                  const BackwardConfig& cfg,
                  BackwardStats& stats,
                  cudaStream_t stream,
                  std::string& err) const;

    // Helper: zero grad_a and grad_b on all active slots.
    bool zero_grads(std::vector<TrainLoraSlot>& slots, cudaStream_t stream, std::string& err) const;

private:
    static TrainLoraSlot* find_slot(std::vector<TrainLoraSlot>& slots, int layer, TrainTarget target,
                                    int expert_id = -1);
};

}  // namespace basalt::models::qwen4exp::train
