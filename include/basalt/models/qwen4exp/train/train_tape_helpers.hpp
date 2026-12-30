// train_tape_helpers.hpp
// Device helper kernels for live Verifier::WindowRecorder ForwardTape recording,
// VRAM-only routed LoRA B transpose, vector perturbation/dot products, and real-35B-weights smooth-STE
// evaluation for C3 directional finite-difference oracle checks.
#pragma once

#include "basalt/models/qwen4exp/train/basalt_lora_backprop.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::train {

// ============================================================================
// 1. Live Verifier::WindowRecorder ForwardTape Recording Helpers
// ============================================================================

// Dequantizes selected QSA K/V cells [0..sel_count) from QsaState into contiguous FP32
// out_k[n_head_kv][sel_count][head_dim] and out_v[n_head_kv][sel_count][head_dim].
// Supports both FP16 (kv_int8 == false) and INT8+FP16-scale-per-64 (kv_int8 == true) paged pools.
cudaError_t launch_tape_gather_qsa_kv(bool kv_int8,
                                      const uint16_t* k_pool_f16, const uint16_t* v_pool_f16,
                                      const int8_t* k_q_i8, const int8_t* v_q_i8,
                                      const uint16_t* k_scale_f16, const uint16_t* v_scale_f16,
                                      const int32_t* page_table, const int32_t* sel_ids,
                                      int sel_count, int n_head_kv, int head_dim, int page_size,
                                      float* out_k, float* out_v, cudaStream_t stream);

// Computes exact GDN pre-recurrence intermediates from untouched conv_hist[C][3], qkv[C], w_conv[C][4],
// mixed_attn[N], w_alpha[HV][N] (BF16), w_beta[HV][N] (BF16):
//   conv_out[C], h_silu_qk[2*HK*S], alpha_raw[HV], beta_raw[HV].
cudaError_t launch_tape_gdn_pre_intermediates(const float* conv_hist, const float* qkv,
                                              const float* w_conv, const float* mixed_attn,
                                              const uint16_t* w_alpha_bf16, const uint16_t* w_beta_bf16,
                                              int n_embd, int C, int h_k, int h_v, int state_size,
                                              float* out_conv, float* out_h_silu_qk,
                                              float* out_alpha_raw, float* out_beta_raw,
                                              cudaStream_t stream);

// Computes exact GDN single-step delta-rule recurrence output o_pre_norm[HV * S]
// from untouched state_prev[S * HV * S], post-L2 h_post_l2[C], gate[HV], beta[HV]
// (matching gdn_step_norm_multi and basalt_lora_backprop.cu: qh = head % h_k, scale = 1/sqrt(S)).
cudaError_t launch_tape_gdn_recurrence_o(const float* state_prev, const float* h_post_l2,
                                         const float* gate, const float* beta,
                                         int h_k, int h_v, int state_size,
                                         float* out_o_pre_norm, cudaStream_t stream);

// Shared expert unfused SwiGLU (silu(gate)*up matching shared_expert.cu) and scalar sigmoid scale.
cudaError_t launch_tape_swiglu_f32(const float* gate, const float* up, float* out, int n, cudaStream_t stream);
cudaError_t launch_tape_sigmoid_scale_f32(float* out, const float* gate_logit, int n, cudaStream_t stream);

// Resolves GPU pointers to the K selected routed expert blobs directly from residency table d_res[n_expert].
// If slot_off_d != nullptr, ptr = cache_base + slot_off_d[slot]; else ptr = cache_base + slot * blob_stride.
cudaError_t launch_tape_resolve_routed_ptrs(const int32_t* router_ids, const int32_t* layer_d_res,
                                            const uint8_t* cache_base, const unsigned long long* slot_off_d,
                                            int64_t blob_stride, int k_active, int n_expert,
                                            uint64_t* out_routed_ptrs, cudaStream_t stream);

// Computes exact pre-SwiGLU routed_gate[K][n_ff] and routed_up[K][n_ff] from live MXFP8 (type 46)
// expert blobs pointed to by routed_ptrs[0..K-1] for input mixed_ffn[n_embd].
cudaError_t launch_tape_mxfp8_routed_gate_up(const float* mixed_ffn, const uint64_t* routed_ptrs,
                                             int k_active, int n_embd, int n_ff,
                                             float* out_routed_gate, float* out_routed_up,
                                             cudaStream_t stream);

// ============================================================================
// 2. VRAM-Only Routed LoRA B Transpose & Perturbation / Inner-Product Helpers
// ============================================================================

// Transposes ExpertDown LoRA B directly in VRAM (ZERO host round-trip, ZERO cudaHostAllocMapped):
//   src_b: [n_expert, n_out, rank] (L4 LoraParamBank / L2 TrainLoraSlot layout)
//   dst_b: [n_expert, rank, n_out] (ReGo routed_lora.cu tile_rows layout)
cudaError_t launch_transpose_routed_b_gpu(const float* src_b, float* dst_b,
                                          int n_expert, int n_out, int rank, cudaStream_t stream);

// In-place vector axpy: y[i] += alpha * x[i] (for directional FD perturbation).
cudaError_t launch_axpy_f32(float* y, const float* x, float alpha, size_t n, cudaStream_t stream);

// Exact FP64 accumulation dot product of two device FP32 vectors -> host double.
cudaError_t compute_device_dot_f64(const float* a, const float* b, size_t n,
                                   double* d_scratch_256, double& out_dot, cudaStream_t stream);

// Dequantizes a single Q8_0 weight matrix [n_out][n_in] to FP32 on device (diagnostic snapshot export only,
// for L5 independent_grad_oracle.py verify-projection; never stored or used as base weights).
cudaError_t launch_dequant_q8_0_matrix_f32(const Q8_0WeightView& w, float* out_f32, cudaStream_t stream);

// ============================================================================
// 3. Real-35B-Weights FP64 Smooth-STE Forward Evaluator (for C3 FD Verification)
// ============================================================================

// Optional exact FP64 parameter perturbation applied on-the-fly inside eval_smooth_ste_from_layer_start:
//   A_eff = double(slot.a) + delta * d_ua,  B_eff = double(slot.b) + delta * d_ub.
// Avoids FP32 rounding of (theta + eps * u) and FP32 forward cancellation at eps = 1e-4, 1e-5, 1e-6!
struct SmoothStePerturbation {
    int slot_idx = -1;             // index into slots[]
    const double* d_ua = nullptr;  // optional device FP64 direction for A[rank * in]
    const double* d_ub = nullptr;  // optional device FP64 direction for B[out * rank]
    double delta = 0.0;            // scalar perturbation (+eps / -eps)
};

// Scratch workspace for eval_smooth_ste_from_layer_start (all FP64 activations, ~12 MiB for 35B).
struct SmoothSteScratch {
    SmoothSteScratch() = default;
    ~SmoothSteScratch();
    SmoothSteScratch(const SmoothSteScratch&) = delete;
    SmoothSteScratch& operator=(const SmoothSteScratch&) = delete;

    bool init(const TrainGeometry& g, int max_rank, int max_kv_cells, int max_legal, std::string& err);
    void release();
    bool ready() const { return arena_ != nullptr; }

    double* R = nullptr;              // [hc * n_embd]
    double* mixed = nullptr;          // [n_embd]
    double* inj = nullptr;            // [hc]
    double* bo = nullptr;             // [n_embd]
    double* rs = nullptr;             // [hc]
    double* xn = nullptr;             // [hc * n_embd]
    double* u_down = nullptr;         // [hc_lr]
    double* lo = nullptr;             // [hc_lr]
    double* gate_raw = nullptr;       // [hc * n_embd]
    double* lora_z = nullptr;         // [max_rank]

    // QSA scratch
    double* q_full = nullptr;         // [2 * n_head * head_dim]
    double* k_raw = nullptr;          // [n_head_kv * head_dim]
    double* v_cur = nullptr;          // [n_head_kv * head_dim]
    double* q_norm = nullptr;         // [n_head * head_dim]
    double* q_rot = nullptr;          // [n_head * head_dim]
    double* k_norm = nullptr;         // [n_head_kv * head_dim]
    double* k_rot = nullptr;          // [n_head_kv * head_dim]
    double* k_sel = nullptr;          // [n_head_kv * max_kv_cells * head_dim]
    double* v_sel = nullptr;          // [n_head_kv * max_kv_cells * head_dim]
    double* attn_pre = nullptr;       // [n_head * head_dim]
    double* attn_gated = nullptr;     // [n_head * head_dim]

    // GDN scratch
    double* qkv = nullptr;            // [C]
    double* conv_out = nullptr;       // [C]
    double* h_silu_qk = nullptr;      // [2 * HK * S]
    double* h_post_l2 = nullptr;      // [C]
    double* alpha_raw = nullptr;      // [HV]
    double* beta_raw = nullptr;       // [HV]
    double* gate = nullptr;           // [HV]
    double* beta = nullptr;           // [HV]
    double* z = nullptr;              // [ZV]
    double* o_pre = nullptr;          // [ZV]
    double* y_out = nullptr;          // [ZV]

    // MoE scratch
    double* router_logits = nullptr;  // [n_expert]
    double* router_weights = nullptr; // [K]
    double* routed_gate = nullptr;    // [K * n_ff]
    double* routed_up = nullptr;      // [K * n_ff]
    double* routed_h = nullptr;       // [K * n_ff]
    double* routed_parts = nullptr;   // [K * n_embd]
    double* sh_gate = nullptr;        // [n_ff]
    double* sh_up = nullptr;          // [n_ff]
    double* sh_h = nullptr;           // [n_ff]
    double* sh_raw = nullptr;         // [n_embd]
    double* sh_g_logit = nullptr;     // [1]

    // Head & loss scratch
    double* legal_logits = nullptr;   // [max_legal]

    int max_rank = 0;
    int max_kv_cells = 0;
    int max_legal = 0;

private:
    uint8_t* arena_ = nullptr;
    size_t bytes_ = 0;
};

// Runs exact FP64 smooth-STE forward pass over the REAL frozen quantized weights (Q8_0, BF16, HC_FP8/HC8/BF16,
// MXFP8 type-46 at fixed forward-selected router_ids, i8p head_i8) starting from base_tape.layer(layer_start)->R_in_attn
// using fixed prefix states (gdn_conv_hist_ptrs[l - layer_start], base_tape state_prev/k_sel/v_sel/router_ids/routed_ptrs)
// and the current live TrainLoraSlot parameters (plus optional exact FP64 perturbations for FD probes).
// Optionally populates `out_tape` (if non-null) so BackpropEngine::backward can run directly on smooth-STE activations.
bool eval_smooth_ste_from_layer_start(const TrainGeometry& g,
                                      const HeadI8View& head,
                                      const HcHalfWeightsView& output_hc,
                                      const std::vector<LayerWeightsView>& layer_weights,
                                      const ForwardTape& base_tape,
                                      const std::vector<const float*>& gdn_conv_hist_ptrs,
                                      const std::vector<TrainLoraSlot>& slots,
                                      SmoothSteScratch& sc,
                                      bool include_router_weight_recompute,
                                      bool include_routed_experts,
                                      ForwardTape* out_tape,
                                      double& out_loss_ce,
                                      std::vector<float>& out_legal_logits,
                                      cudaStream_t stream,
                                      std::string& err,
                                      const std::vector<SmoothStePerturbation>* perturbations = nullptr);

}  // namespace basalt::models::qwen4exp::train
