// basalt_lora_train_step.cpp
// ForwardTape, BackpropWorkspace, and Multi-Layer Analytical Backprop Orchestrator.
//
// Executes exact reverse-mode analytical backpropagation directly through Basalt's quantized Qwen4-35B-A3B forward
// computation graph:
//   CE Loss (all legal actions / full vocab)
//     -> frozen head_i8 (raw or in-place i8p bit-planes, head_keep == 0 mandatory)
//     -> frozen output_hc (4-stream nonlinear GR read)
//     -> for l = n_layers - 1 down to layer_start:
//          HC_FFN write -> MoE (Shared Q8_0 + SharedDown LoRA + Top-K MXFP8 routed experts + ExpertDown LoRA
//                               + continuous router weights) -> HC_FFN read
//          HC_ATTN write -> QSA (O+LoRA_O -> gate -> GQA attn w/ self-KV -> RoPE^T -> Q/K RMSNorm -> Q/K/V+LoRA)
//                        OR GDN (ssm_out+LoRA_GdnOut -> out RMSNorm+gate -> delta-rule recurrence
//                                -> Q/K L2-norm -> SiLU+conv1d tap-3 -> alpha/beta -> Q8_0/BF16 transposes)
//                        -> HC_ATTN read
// All trainable LoRA parameters & gradients reside strictly in GPU VRAM (zero cudaHostAllocMapped).
// All frozen quantized base weights are strictly read-only.
#include "basalt_lora_backprop.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::qwen4exp::train {

// Internal helper defined in basalt_lora_backprop.cu.
cudaError_t launch_scale_vec_internal(const float* src, float alpha, float* dst, int n, cudaStream_t stream);

namespace {

inline size_t align256(size_t n) { return (n + 255u) & ~size_t{255u}; }

struct ArenaCursor {
    uint8_t* base = nullptr;
    size_t offset = 0;

    template <class T>
    T* take(size_t count) {
        const size_t bytes = count * sizeof(T);
        T* ptr = base ? reinterpret_cast<T*>(base + offset) : nullptr;
        offset = align256(offset + bytes);
        return ptr;
    }
};

inline bool check_cuda(cudaError_t st, const char* what, std::string& err) {
    if (st == cudaSuccess) return true;
    err = std::string("basalt_lora_backprop: ") + what + ": " + cudaGetErrorString(st);
    return false;
}

}  // namespace

// ============================================================================
// 1. ForwardTape Implementation
// ============================================================================

ForwardTape::~ForwardTape() { release(); }

void ForwardTape::release() {
    if (arena_) {
        cudaFree(arena_);
        arena_ = nullptr;
    }
    arena_bytes_ = 0;
    layers_.clear();
    R_final_ = nullptr;
    head_mixed_ = nullptr;
    legal_logits_ = nullptr;
    legal_ids_ = nullptr;
    n_legal = 0;
    target_legal_idx = -1;
    use_full_vocab_loss = false;
    full_vocab_logits = nullptr;
    target_vocab_id = -1;
}

bool ForwardTape::init(const TrainGeometry& g, int layer_start, int max_kv_cells, int max_legal_actions,
                       std::string& err) {
    release();
    if (g.n_layers <= 0 || layer_start < 0 || layer_start >= g.n_layers ||
        g.n_embd <= 0 || g.hc <= 0 || g.hc > 4 || max_kv_cells <= 0 || max_legal_actions <= 0) {
        err = "ForwardTape::init: invalid geometry or layer range";
        return false;
    }
    g_ = g;
    layer_start_ = layer_start;
    max_kv_cells_ = max_kv_cells;
    max_legal_actions_ = max_legal_actions;
    const int n_taped = g.n_layers - layer_start;
    layers_.assign(static_cast<size_t>(n_taped), LayerTape{});

    auto carve = [&](uint8_t* base) -> size_t {
        ArenaCursor c{base, 0};
        const size_t H = static_cast<size_t>(g.n_embd);
        const size_t D = static_cast<size_t>(g.hc_dim());
        const size_t HC = static_cast<size_t>(g.hc);
        const size_t K = static_cast<size_t>(g.n_expert_used);
        const size_t FF = static_cast<size_t>(g.n_ff);

        R_final_ = c.take<float>(D);
        head_mixed_ = c.take<float>(H);
        legal_logits_ = c.take<float>(static_cast<size_t>(max_legal_actions));
        legal_ids_ = c.take<int32_t>(static_cast<size_t>(max_legal_actions));

        for (int idx = 0; idx < n_taped; ++idx) {
            const int l = layer_start + idx;
            LayerTape& lt = layers_[static_cast<size_t>(idx)];
            lt.layer = l;
            lt.is_qsa = g.is_qsa(l);

            lt.R_in_attn = c.take<float>(D);
            lt.mixed_attn = c.take<float>(H);
            lt.inj_attn = c.take<float>(HC);
            lt.bo_attn = c.take<float>(H);

            lt.R_in_ffn = c.take<float>(D);
            lt.mixed_ffn = c.take<float>(H);
            lt.inj_ffn = c.take<float>(HC);
            lt.bo_ffn = c.take<float>(H);

            if (lt.is_qsa) {
                const size_t Q = static_cast<size_t>(g.qsa_q_dim());
                const size_t KV = static_cast<size_t>(g.qsa_kv_dim());
                lt.q_full = c.take<float>(2u * Q);
                lt.k_raw = c.take<float>(KV);
                lt.v_cur = c.take<float>(KV);
                lt.q_rot = c.take<float>(Q);
                lt.k_rot = c.take<float>(KV);
                lt.attn_pre_gate = c.take<float>(Q);
                lt.attn_gated = c.take<float>(Q);
                lt.k_sel = c.take<float>(static_cast<size_t>(g.n_head_kv) * max_kv_cells * g.head_dim);
                lt.v_sel = c.take<float>(static_cast<size_t>(g.n_head_kv) * max_kv_cells * g.head_dim);
            } else {
                const size_t S = static_cast<size_t>(g.ssm_state_size);
                const size_t HK = static_cast<size_t>(g.ssm_k_heads);
                const size_t HV = static_cast<size_t>(g.ssm_v_heads);
                const size_t C = static_cast<size_t>(g.gdn_conv_channels());
                const size_t ZV = static_cast<size_t>(g.gdn_value_dim());
                lt.state_prev = c.take<float>(S * HV * S);
                lt.qkv_raw = c.take<float>(C);
                lt.conv_out = c.take<float>(C);
                lt.h_silu_qk = c.take<float>(2u * HK * S);
                lt.h_post_l2 = c.take<float>(C);
                lt.alpha_raw = c.take<float>(HV);
                lt.beta_raw = c.take<float>(HV);
                lt.gate = c.take<float>(HV);
                lt.beta = c.take<float>(HV);
                lt.z = c.take<float>(ZV);
                lt.o_pre_norm = c.take<float>(ZV);
                lt.y_out = c.take<float>(ZV);
            }

            // MoE activation slots
            lt.router_logits = c.take<float>(static_cast<size_t>(g.n_expert));
            lt.router_ids = c.take<int32_t>(K);
            lt.router_weights = c.take<float>(K);
            lt.routed_ptrs = c.take<uint64_t>(K);
            lt.routed_parts = c.take<float>(K * H);
            lt.routed_gate = c.take<float>(K * FF);
            lt.routed_up = c.take<float>(K * FF);
            lt.shared_gate = c.take<float>(FF);
            lt.shared_up = c.take<float>(FF);
            lt.shared_raw = c.take<float>(H);
            lt.shared_gate_logit = c.take<float>(1);
            lt.k_active = g.n_expert_used;
            lt.has_routed_experts = (g.n_expert > 0 && g.n_expert_used > 0);
        }
        return c.offset;
    };

    const size_t total = carve(nullptr);
    void* dev = nullptr;
    if (!check_cuda(cudaMalloc(&dev, total), "ForwardTape cudaMalloc", err)) return false;
    if (!check_cuda(cudaMemset(dev, 0, total), "ForwardTape cudaMemset", err)) {
        cudaFree(dev);
        return false;
    }
    arena_ = static_cast<uint8_t*>(dev);
    arena_bytes_ = total;
    carve(arena_);
    return true;
}

LayerTape* ForwardTape::layer(int l) {
    if (l < layer_start_ || l >= g_.n_layers) return nullptr;
    return &layers_[static_cast<size_t>(l - layer_start_)];
}

const LayerTape* ForwardTape::layer(int l) const {
    if (l < layer_start_ || l >= g_.n_layers) return nullptr;
    return &layers_[static_cast<size_t>(l - layer_start_)];
}

cudaError_t ForwardTape::record_hc_attn(int l, const float* R_in, const float* mixed, const float* inj,
                                        const float* bo, cudaStream_t stream) {
    LayerTape* lt = layer(l);
    if (!lt) return cudaSuccess;  // layers before layer_start are not taped
    cudaError_t e = cudaSuccess;
    if (R_in) e = cudaMemcpyAsync(lt->R_in_attn, R_in, static_cast<size_t>(g_.hc_dim()) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess && mixed) e = cudaMemcpyAsync(lt->mixed_attn, mixed, static_cast<size_t>(g_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess && inj) e = cudaMemcpyAsync(lt->inj_attn, inj, static_cast<size_t>(g_.hc) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess && bo) e = cudaMemcpyAsync(lt->bo_attn, bo, static_cast<size_t>(g_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    return e;
}

cudaError_t ForwardTape::record_hc_ffn(int l, const float* R_in, const float* mixed, const float* inj,
                                       const float* bo, cudaStream_t stream) {
    LayerTape* lt = layer(l);
    if (!lt) return cudaSuccess;
    cudaError_t e = cudaSuccess;
    if (R_in) e = cudaMemcpyAsync(lt->R_in_ffn, R_in, static_cast<size_t>(g_.hc_dim()) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess && mixed) e = cudaMemcpyAsync(lt->mixed_ffn, mixed, static_cast<size_t>(g_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess && inj) e = cudaMemcpyAsync(lt->inj_ffn, inj, static_cast<size_t>(g_.hc) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess && bo) e = cudaMemcpyAsync(lt->bo_ffn, bo, static_cast<size_t>(g_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    return e;
}

cudaError_t ForwardTape::record_final_head(const float* R_final, const float* head_mixed, const float* all_logits,
                                           const int32_t* host_legal_ids, int num_legal, int target_idx,
                                           bool head_was_screened, cudaStream_t stream) {
    // HARD INVARIANT: Refuse screened top-6-bit i8p_vhead logits; caller MUST force head_keep = 0 (i8p_head).
    if (head_was_screened) return cudaErrorInvalidValue;
    if (!arena_ || !R_final || !head_mixed || !all_logits) return cudaErrorInvalidValue;
    if (num_legal <= 0 || num_legal > max_legal_actions_ || !host_legal_ids ||
        target_idx < 0 || target_idx >= num_legal)
        return cudaErrorInvalidValue;

    cudaError_t e = cudaMemcpyAsync(R_final_, R_final, static_cast<size_t>(g_.hc_dim()) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(head_mixed_, head_mixed, static_cast<size_t>(g_.n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(legal_ids_, host_legal_ids, static_cast<size_t>(num_legal) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    n_legal = num_legal;
    target_legal_idx = target_idx;
    return launch_gather_legal_logits(all_logits, legal_ids_, num_legal, legal_logits_, stream);
}

// ============================================================================
// 2. BackpropWorkspace Implementation
// ============================================================================

BackpropWorkspace::~BackpropWorkspace() { release(); }

void BackpropWorkspace::release() {
    if (arena_) {
        cudaFree(arena_);
        arena_ = nullptr;
    }
    bytes_ = 0;
}

bool BackpropWorkspace::init(const TrainGeometry& g, int max_rank_in, int max_kv_cells_in,
                             int max_legal_actions_in, std::string& err) {
    release();
    if (g.n_embd <= 0 || g.hc <= 0 || max_rank_in <= 0 || max_kv_cells_in <= 0 || max_legal_actions_in <= 0) {
        err = "BackpropWorkspace::init: invalid dimensions";
        return false;
    }
    max_rank = max_rank_in;
    max_kv_cells = max_kv_cells_in;
    max_legal_actions = max_legal_actions_in;

    auto carve = [&](uint8_t* base) -> size_t {
        ArenaCursor c{base, 0};
        const size_t H = static_cast<size_t>(g.n_embd);
        const size_t D = static_cast<size_t>(g.hc_dim());
        const size_t HC = static_cast<size_t>(g.hc);
        const size_t LR = static_cast<size_t>(g.hc_lr);
        const size_t Q = static_cast<size_t>(g.qsa_q_dim());
        const size_t KV = static_cast<size_t>(g.qsa_kv_dim());
        const size_t C = static_cast<size_t>(g.gdn_conv_channels());
        const size_t ZV = static_cast<size_t>(g.gdn_value_dim());
        const size_t HV = static_cast<size_t>(g.ssm_v_heads);
        const size_t FF = static_cast<size_t>(g.n_ff);

        const size_t logit_cap = static_cast<size_t>(std::max(g.n_vocab, max_legal_actions));
        d_logits = c.take<float>(logit_cap);
        d_loss = c.take<float>(1);
        d_probs = c.take<float>(static_cast<size_t>(max_legal_actions));
        d_head_mixed = c.take<float>(H);
        dR = c.take<float>(D);
        dR_tmp = c.take<float>(D);
        dbo = c.take<float>(H);
        dmixed = c.take<float>(H);
        dinj = c.take<float>(HC);

        hc_rs = c.take<float>(HC);
        hc_xn = c.take<float>(D);
        hc_u_down = c.take<float>(LR);
        hc_lo = c.take<float>(LR);
        hc_gate_raw = c.take<float>(D);
        hc_dxn = c.take<float>(D);
        hc_dgate_raw = c.take<float>(D);
        hc_dlo = c.take<float>(LR);
        hc_du_down = c.take<float>(LR);

        lora_z = c.take<float>(static_cast<size_t>(max_rank));
        lora_u = c.take<float>(static_cast<size_t>(max_rank));

        qsa_dattn_gated = c.take<float>(Q);
        qsa_dattn = c.take<float>(Q);
        qsa_dq_full = c.take<float>(2u * Q);
        qsa_dq_rot = c.take<float>(Q);
        qsa_dq_norm = c.take<float>(Q);
        qsa_dk_rot = c.take<float>(KV);
        qsa_dk_norm = c.take<float>(KV);
        qsa_dk_raw = c.take<float>(KV);
        qsa_dv_cur = c.take<float>(KV);
        qsa_scores = c.take<float>(static_cast<size_t>(g.n_head) * max_kv_cells);

        gdn_dy = c.take<float>(ZV);
        gdn_do_norm = c.take<float>(ZV);
        gdn_do = c.take<float>(ZV);
        gdn_dz = c.take<float>(ZV);
        gdn_dh_post = c.take<float>(C);
        gdn_dh_silu = c.take<float>(C);
        gdn_dqkv = c.take<float>(C);
        gdn_dgate = c.take<float>(HV);
        gdn_dbeta = c.take<float>(HV);
        gdn_dalpha = c.take<float>(HV);
        gdn_dbeta_raw = c.take<float>(HV);

        moe_dpart = c.take<float>(H);
        moe_dh = c.take<float>(FF);
        moe_dgate = c.take<float>(FF);
        moe_dup = c.take<float>(FF);
        moe_h = c.take<float>(FF);
        moe_dw_router = c.take<float>(static_cast<size_t>(std::max(1, g.n_expert_used)));
        moe_dlogits = c.take<float>(static_cast<size_t>(std::max(1, g.n_expert)));
        moe_dy_shared = c.take<float>(H);

        norm_scratch = c.take<float>(1);
        return c.offset;
    };

    const size_t total = carve(nullptr);
    void* dev = nullptr;
    if (!check_cuda(cudaMalloc(&dev, total), "BackpropWorkspace cudaMalloc", err)) return false;
    if (!check_cuda(cudaMemset(dev, 0, total), "BackpropWorkspace cudaMemset", err)) {
        cudaFree(dev);
        return false;
    }
    arena_ = static_cast<uint8_t*>(dev);
    bytes_ = total;
    carve(arena_);
    return true;
}

// ============================================================================
// 3. BackpropEngine Multi-Layer Analytical Autodiff Orchestrator
// ============================================================================

TrainLoraSlot* BackpropEngine::find_slot(std::vector<TrainLoraSlot>& slots, int layer, TrainTarget target,
                                         int expert_id) {
    for (auto& s : slots) {
        if (s.active && s.layer == layer && s.target == target && s.expert_id == expert_id && s.rank > 0)
            return &s;
    }
    return nullptr;
}

bool BackpropEngine::zero_grads(std::vector<TrainLoraSlot>& slots, cudaStream_t stream, std::string& err) const {
    for (auto& s : slots) {
        if (!s.active || s.rank <= 0) continue;
        if (s.grad_a && !check_cuda(zero_device_floats(s.grad_a, static_cast<size_t>(s.rank) * s.in, stream),
                                    "zero grad_a", err))
            return false;
        if (s.grad_b && !check_cuda(zero_device_floats(s.grad_b, static_cast<size_t>(s.out) * s.rank, stream),
                                    "zero grad_b", err))
            return false;
    }
    return true;
}

bool BackpropEngine::backward(const TrainGeometry& g,
                              const HeadI8View& head,
                              const HcHalfWeightsView& output_hc,
                              const std::vector<LayerWeightsView>& layer_weights,
                              const ForwardTape& tape,
                              std::vector<TrainLoraSlot>& slots,
                              BackpropWorkspace& ws,
                              const BackwardConfig& cfg,
                              BackwardStats& stats,
                              cudaStream_t stream,
                              std::string& err) const {
    if (!tape.ready() || !ws.ready()) {
        err = "BackpropEngine::backward: tape or workspace not initialized";
        return false;
    }
    const int n_taped = tape.layer_count();
    if (static_cast<int>(layer_weights.size()) != n_taped) {
        err = "BackpropEngine::backward: layer_weights count does not match tape layer count";
        return false;
    }

    stats = BackwardStats{};
    if (!cfg.accumulate_grads) {
        if (!zero_grads(slots, stream, err)) return false;
    }

    // ---- Stage 1: Exact Cross-Entropy Loss & Logit Gradient ----
    if (cfg.use_precomputed_d_logits_vocab) {
        if (!check_cuda(launch_head_i8_backward_dx_dense(head, ws.d_logits, ws.d_head_mixed, false, stream),
                        "head_i8_backward_dense_precomputed", err))
            return false;
    } else if (tape.use_full_vocab_loss) {
        if (!tape.full_vocab_logits || tape.target_vocab_id < 0 || tape.target_vocab_id >= g.n_vocab) {
            err = "BackpropEngine::backward: invalid full-vocab loss target or logits";
            return false;
        }
        if (!check_cuda(launch_full_vocab_ce_loss_and_grad(tape.full_vocab_logits, g.n_vocab, tape.target_vocab_id,
                                                           ws.d_logits, ws.d_loss, stream),
                        "full_vocab_ce", err))
            return false;
        if (!check_cuda(launch_head_i8_backward_dx_dense(head, ws.d_logits, ws.d_head_mixed, false, stream),
                        "head_i8_backward_dense", err))
            return false;
    } else {
        if (tape.n_legal <= 0 || tape.target_legal_idx < 0 || tape.target_legal_idx >= tape.n_legal) {
            err = "BackpropEngine::backward: invalid legal-action CE target";
            return false;
        }
        if (!check_cuda(launch_legal_ce_loss_and_grad(tape.legal_logits(), tape.n_legal, tape.target_legal_idx,
                                                      ws.d_logits, ws.d_probs, ws.d_loss, stream),
                        "legal_ce", err))
            return false;
        if (!check_cuda(launch_head_i8_backward_dx_sparse(head, tape.legal_ids(), ws.d_logits, tape.n_legal,
                                                          ws.d_head_mixed, false, stream),
                        "head_i8_backward_sparse", err))
            return false;
    }

    // Copy CE loss (and legal probs) to host telemetry.
    if (!cfg.use_precomputed_d_logits_vocab) {
        if (!check_cuda(cudaMemcpyAsync(&stats.loss_ce, ws.d_loss, sizeof(float), cudaMemcpyDeviceToHost, stream),
                        "copy loss_ce", err))
            return false;
        if (!tape.use_full_vocab_loss) {
            stats.legal_probs.resize(static_cast<size_t>(tape.n_legal));
            if (!check_cuda(cudaMemcpyAsync(stats.legal_probs.data(), ws.d_probs,
                                            static_cast<size_t>(tape.n_legal) * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream),
                            "copy legal_probs", err))
                return false;
        }
    }
    if (cfg.collect_telemetry) {
        if (!check_cuda(compute_device_l2_norm(ws.d_head_mixed, static_cast<size_t>(g.n_embd),
                                               ws.norm_scratch, stats.d_head_mixed_l2, stream),
                        "norm d_head_mixed", err))
            return false;
    }

    // ---- Stage 2: Exact Output Hyper-Connection (`output_hc`) Backward -> dR[hc * n_embd] ----
    if (!check_cuda(launch_hc_read_backward(tape.R_final(), output_hc, g.rms_eps, g.n_embd, g.hc, g.hc_lr,
                                            ws.d_head_mixed, nullptr,
                                            ws.hc_rs, ws.hc_xn, ws.hc_u_down, ws.hc_lo, ws.hc_gate_raw,
                                            ws.hc_dxn, ws.hc_dgate_raw, ws.hc_dlo, ws.hc_du_down,
                                            ws.dR, false, stream),
                    "output_hc_read_backward", err))
        return false;
    if (cfg.collect_telemetry) {
        if (!check_cuda(compute_device_l2_norm(ws.dR, static_cast<size_t>(g.hc_dim()),
                                               ws.norm_scratch, stats.dR_final_l2, stream),
                        "norm dR_final", err))
            return false;
    }

    // ---- Stage 3: Reverse-Mode Loop Across Layers l = n_layers - 1 down to layer_start ----
    const int l_start = tape.layer_start();
    for (int l = g.n_layers - 1; l >= l_start; --l) {
        const LayerTape* lt = tape.layer(l);
        const LayerWeightsView& lw = layer_weights[static_cast<size_t>(l - l_start)];
        if (!lt || lw.layer != l) {
            err = "BackpropEngine::backward: layer tape/weights mismatch at layer " + std::to_string(l);
            return false;
        }

        LayerGradStats lstat{};
        lstat.layer = l;
        if (cfg.collect_telemetry) {
            if (!check_cuda(compute_device_l2_norm(ws.dR, static_cast<size_t>(g.hc_dim()),
                                                   ws.norm_scratch, lstat.dR_out_l2, stream),
                            "norm dR_out", err))
                return false;
        }

        // ====================================================================
        // Half 2 (MoE / FFN) Backward
        // ====================================================================

        // 2a. HC_FFN gr_write backward: R_after_ffn = R_in_ffn + 2*sigmoid(inj_ffn/hc) * bo_ffn
        // Writes direct residual gradient into ws.dR_tmp, dbo into ws.dbo, dinj into ws.dinj.
        if (!check_cuda(launch_hc_write_backward(lt->bo_ffn, lt->inj_ffn, ws.dR,
                                                 ws.dR_tmp, ws.dbo, ws.dinj,
                                                 g.n_embd, g.hc, false, stream),
                        "hc_ffn_write_backward", err))
            return false;

        // 2b. MoE block backward: dbo -> dmixed_ffn (and SharedDown / ExpertDown LoRA grads)
        if (!check_cuda(zero_device_floats(ws.dmixed, static_cast<size_t>(g.n_embd), stream),
                        "zero dmixed_ffn", err))
            return false;

        // 2b-i. Shared Expert backward:
        // shared_out = sigmoid(g_sh) * (W_sdown @ h_sh + LoRA_SharedDown(h_sh)), h_sh = silu(sgate) * sup
        if (lw.w_shared_gate_inp.data && lw.w_shared_down.data && lw.w_shared_gate.data && lw.w_shared_up.data) {
            if (!check_cuda(launch_shared_gate_backward(lt->shared_raw, lt->shared_gate_logit,
                                                        lw.w_shared_gate_inp, ws.dbo,
                                                        ws.moe_dy_shared, ws.dmixed, true, stream),
                            "shared_gate_backward", err))
                return false;

            // Recompute h_sh = silu(shared_gate) * shared_up into ws.moe_h.
            if (!check_cuda(launch_swiglu_forward(lt->shared_gate, lt->shared_up, ws.moe_h, g.n_ff, stream),
                            "shared_swiglu_recompute", err))
                return false;

            // dh_sh = W_sdown^T @ dy_shared_raw + dx_lora_SharedDown
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_shared_down, ws.moe_dy_shared, ws.moe_dh, false, stream),
                            "shared_down_q8_0_transpose", err))
                return false;
            if (TrainLoraSlot* sdown = find_slot(slots, l, TrainTarget::SharedDown)) {
                if (!check_cuda(launch_lora_backward(sdown->a, sdown->b, sdown->scale, sdown->rank,
                                                     sdown->in, sdown->out, ws.moe_h, ws.moe_dy_shared, 1,
                                                     sdown->grad_a, sdown->grad_b, ws.moe_dh,
                                                     true, true, ws.lora_z, ws.lora_u, stream),
                                "shared_down_lora_backward", err))
                    return false;
            }
            // SwiGLU backward -> dgate, dup
            if (!check_cuda(launch_swiglu_backward(lt->shared_gate, lt->shared_up, ws.moe_dh,
                                                   ws.moe_dgate, ws.moe_dup, g.n_ff, stream),
                            "shared_swiglu_backward", err))
                return false;
            // W_sgate^T @ dgate + W_sup^T @ dup -> accumulate into ws.dmixed
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_shared_gate, ws.moe_dgate, ws.dmixed, true, stream),
                            "shared_gate_q8_0_transpose", err))
                return false;
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_shared_up, ws.moe_dup, ws.dmixed, true, stream),
                            "shared_up_q8_0_transpose", err))
                return false;
        }

        // 2b-ii. Routed MXFP8 Experts backward (active top-K selected experts held fixed):
        if (cfg.include_routed_experts && lt->has_routed_experts && lt->k_active > 0) {
            // Optional continuous router-weight gradient through softmax (+ norm_topk) -> W_router^T -> dmixed
            if (cfg.include_router_weight_grad && lw.w_router.data) {
                if (!check_cuda(launch_moe_router_weights_backward(
                                    lt->router_logits, lt->router_ids, lt->router_weights, lt->routed_parts,
                                    ws.dbo, g.n_expert, lt->k_active, g.n_embd, g.norm_topk,
                                    ws.moe_dw_router, ws.moe_dlogits, stream),
                                "moe_router_weights_backward", err))
                    return false;
                if (!check_cuda(launch_bf16_transpose_dx(lw.w_router, ws.moe_dlogits, ws.dmixed, true, stream),
                                "moe_router_bf16_transpose", err))
                    return false;
            }

            // Copy K router ids, weights, and device expert blob pointers to host (K <= 10, tiny 128B sync).
            std::vector<int32_t> h_ids(static_cast<size_t>(lt->k_active));
            std::vector<float> h_w(static_cast<size_t>(lt->k_active));
            std::vector<uint64_t> h_ptrs(static_cast<size_t>(lt->k_active));
            if (!check_cuda(cudaMemcpyAsync(h_ids.data(), lt->router_ids,
                                            static_cast<size_t>(lt->k_active) * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, stream),
                            "copy router_ids", err) ||
                !check_cuda(cudaMemcpyAsync(h_w.data(), lt->router_weights,
                                            static_cast<size_t>(lt->k_active) * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream),
                            "copy router_weights", err) ||
                !check_cuda(cudaMemcpyAsync(h_ptrs.data(), lt->routed_ptrs,
                                            static_cast<size_t>(lt->k_active) * sizeof(uint64_t),
                                            cudaMemcpyDeviceToHost, stream),
                            "copy routed_ptrs", err) ||
                !check_cuda(cudaStreamSynchronize(stream), "sync router metadata", err))
                return false;

            for (int j = 0; j < lt->k_active; ++j) {
                const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(h_ptrs[static_cast<size_t>(j)]));
                if (!blob || h_w[static_cast<size_t>(j)] == 0.0f) continue;

                // dpart_j = w[j] * dbo
                if (!check_cuda(launch_scale_vec_internal(ws.dbo, h_w[static_cast<size_t>(j)], ws.moe_dpart,
                                                          g.n_embd, stream),
                                "scale moe_dpart", err))
                    return false;

                const float* g_j = lt->routed_gate + static_cast<size_t>(j) * g.n_ff;
                const float* u_j = lt->routed_up + static_cast<size_t>(j) * g.n_ff;
                if (!check_cuda(launch_swiglu_forward(g_j, u_j, ws.moe_h, g.n_ff, stream),
                                "routed_swiglu_recompute", err))
                    return false;

                // dh_e = W_down_e^T @ dpart_j (+ optional ExpertDown LoRA)
                Mxfp8WeightView w_down_e{blob + lw.expert_layout.down_off, g.n_ff, g.n_embd};
                if (!check_cuda(launch_mxfp8_transpose_dx(w_down_e, ws.moe_dpart, ws.moe_dh, false, stream),
                                "routed_down_mxfp8_transpose", err))
                    return false;
                if (TrainLoraSlot* edown = find_slot(slots, l, TrainTarget::ExpertDown, h_ids[static_cast<size_t>(j)])) {
                    if (!check_cuda(launch_lora_backward(edown->a, edown->b, edown->scale, edown->rank,
                                                         edown->in, edown->out, ws.moe_h, ws.moe_dpart, 1,
                                                         edown->grad_a, edown->grad_b, ws.moe_dh,
                                                         true, true, ws.lora_z, ws.lora_u, stream),
                                    "routed_down_lora_backward", err))
                        return false;
                }

                // SwiGLU backward -> dgate_e, dup_e
                if (!check_cuda(launch_swiglu_backward(g_j, u_j, ws.moe_dh, ws.moe_dgate, ws.moe_dup, g.n_ff, stream),
                                "routed_swiglu_backward", err))
                    return false;

                // W_gate_e^T @ dgate_e + W_up_e^T @ dup_e -> accumulate into ws.dmixed
                Mxfp8WeightView w_gate_e{blob, g.n_embd, g.n_ff};
                Mxfp8WeightView w_up_e{blob + lw.expert_layout.up_off, g.n_embd, g.n_ff};
                if (!check_cuda(launch_mxfp8_transpose_dx(w_gate_e, ws.moe_dgate, ws.dmixed, true, stream),
                                "routed_gate_mxfp8_transpose", err) ||
                    !check_cuda(launch_mxfp8_transpose_dx(w_up_e, ws.moe_dup, ws.dmixed, true, stream),
                                "routed_up_mxfp8_transpose", err))
                    return false;
            }
        }

        if (cfg.collect_telemetry) {
            if (!check_cuda(compute_device_l2_norm(ws.dmixed, static_cast<size_t>(g.n_embd),
                                                   ws.norm_scratch, lstat.dmixed_ffn_l2, stream),
                            "norm dmixed_ffn", err))
                return false;
        }

        // 2c. HC_FFN gr_read backward: accumulates exact dR_in_ffn (from dmixed_ffn & dinj_ffn) into ws.dR_tmp.
        if (!check_cuda(launch_hc_read_backward(lt->R_in_ffn, lw.hc_ffn, g.rms_eps, g.n_embd, g.hc, g.hc_lr,
                                                ws.dmixed, ws.dinj,
                                                ws.hc_rs, ws.hc_xn, ws.hc_u_down, ws.hc_lo, ws.hc_gate_raw,
                                                ws.hc_dxn, ws.hc_dgate_raw, ws.hc_dlo, ws.hc_du_down,
                                                ws.dR_tmp, true, stream),
                        "hc_ffn_read_backward", err))
            return false;

        // ====================================================================
        // Half 1 (Attention / Mixer: QSA or GDN) Backward
        // ====================================================================

        // 1a. HC_ATTN gr_write backward: R_in_ffn = R_in_attn + 2*sigmoid(inj_attn/hc) * bo_attn
        // Reads upstream gradient from ws.dR_tmp, writes direct residual gradient into ws.dR, dbo, dinj.
        if (!check_cuda(launch_hc_write_backward(lt->bo_attn, lt->inj_attn, ws.dR_tmp,
                                                 ws.dR, ws.dbo, ws.dinj,
                                                 g.n_embd, g.hc, false, stream),
                        "hc_attn_write_backward", err))
            return false;

        if (!check_cuda(zero_device_floats(ws.dmixed, static_cast<size_t>(g.n_embd), stream),
                        "zero dmixed_attn", err))
            return false;

        if (lt->is_qsa) {
            // 1b-QSA: O_proj -> sigmoid gate -> GQA attn -> RoPE^T -> Q/K RMSNorm -> Q/K/V_proj (+ LoRAs)
            const int Q = g.qsa_q_dim();
            const int HD = g.head_dim;
            const int NH = g.n_head;
            const int NKV = g.n_head_kv;

            // O projection backward: dattn_gated = W_o^T @ dbo + dx_lora_O
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_o, ws.dbo, ws.qsa_dattn_gated, false, stream),
                            "qsa_o_q8_0_transpose", err))
                return false;
            if (TrainLoraSlot* so = find_slot(slots, l, TrainTarget::O)) {
                if (!check_cuda(launch_lora_backward(so->a, so->b, so->scale, so->rank, so->in, so->out,
                                                     lt->attn_gated, ws.dbo, 1,
                                                     so->grad_a, so->grad_b, ws.qsa_dattn_gated,
                                                     true, true, ws.lora_z, ws.lora_u, stream),
                                "qsa_o_lora_backward", err))
                    return false;
            }

            // Output gate backward: writes dattn and second half (gate half) of dq_full.
            if (!check_cuda(zero_device_floats(ws.qsa_dq_full, static_cast<size_t>(2 * Q), stream),
                            "zero qsa_dq_full", err) ||
                !check_cuda(launch_qsa_gate_backward(lt->attn_pre_gate, lt->q_full, ws.qsa_dattn_gated,
                                                     ws.qsa_dattn, ws.qsa_dq_full, NH, HD, stream),
                            "qsa_gate_backward", err))
                return false;

            // Single-position GQA attention backward (exact, including self-token K/V gradient).
            if (lt->sel_count > 0 && lt->k_sel && lt->v_sel) {
                if (!check_cuda(launch_qsa_attn_backward(lt->q_rot, lt->k_sel, lt->v_sel, ws.qsa_dattn,
                                                         NH, NKV, HD, lt->sel_count, lt->self_kv_idx,
                                                         ws.qsa_scores, ws.qsa_dq_rot, ws.qsa_dk_rot, ws.qsa_dv_cur,
                                                         stream),
                                "qsa_attn_backward", err))
                    return false;

                // Inverse half-split RoPE on dq_rot -> dq_norm and dk_rot -> dk_norm.
                if (!check_cuda(launch_rope_apply_or_transpose(ws.qsa_dq_rot, ws.qsa_dq_norm, NH, HD, g.n_rot,
                                                               lt->pos, g.rope_freq_base, true, stream),
                                "qsa_q_rope_transpose", err) ||
                    !check_cuda(launch_rope_apply_or_transpose(ws.qsa_dk_rot, ws.qsa_dk_norm, NKV, HD, g.n_rot,
                                                               lt->pos, g.rope_freq_base, true, stream),
                                "qsa_k_rope_transpose", err))
                    return false;

                // Extract q_raw [NH][HD] from first half of q_full [NH][2*HD] into ws.qsa_dq_rot (now free) for RMSNorm backward.
                if (!check_cuda(cudaMemcpy2DAsync(ws.qsa_dq_rot, static_cast<size_t>(HD) * sizeof(float),
                                                  lt->q_full, static_cast<size_t>(2 * HD) * sizeof(float),
                                                  static_cast<size_t>(HD) * sizeof(float), static_cast<size_t>(NH),
                                                  cudaMemcpyDeviceToDevice, stream),
                                "qsa_extract_q_raw", err))
                    return false;
                // RMSNorm backward for Q (writes into ws.qsa_dattn, now free) and K (writes into ws.qsa_dk_raw).
                if (!check_cuda(launch_rmsnorm_backward(ws.qsa_dq_rot, lw.w_q_norm, ws.qsa_dq_norm,
                                                        ws.qsa_dattn, NH, HD, g.rms_eps, false, false, stream),
                                "qsa_q_norm_backward", err) ||
                    !check_cuda(launch_rmsnorm_backward(lt->k_raw, lw.w_k_norm, ws.qsa_dk_norm,
                                                        ws.qsa_dk_raw, NKV, HD, g.rms_eps, false, false, stream),
                                "qsa_k_norm_backward", err))
                    return false;
                // Place dq_raw into first half of ws.qsa_dq_full [NH][2*HD].
                if (!check_cuda(cudaMemcpy2DAsync(ws.qsa_dq_full, static_cast<size_t>(2 * HD) * sizeof(float),
                                                  ws.qsa_dattn, static_cast<size_t>(HD) * sizeof(float),
                                                  static_cast<size_t>(HD) * sizeof(float), static_cast<size_t>(NH),
                                                  cudaMemcpyDeviceToDevice, stream),
                                "qsa_scatter_dq_raw", err))
                    return false;

                // K & V projections backward into ws.dmixed (+ optional LoRA_K / LoRA_V).
                if (!check_cuda(launch_q8_0_transpose_dx(lw.w_k, ws.qsa_dk_raw, ws.dmixed, true, stream),
                                "qsa_k_q8_0_transpose", err) ||
                    !check_cuda(launch_q8_0_transpose_dx(lw.w_v, ws.qsa_dv_cur, ws.dmixed, true, stream),
                                "qsa_v_q8_0_transpose", err))
                    return false;
                if (TrainLoraSlot* sk = find_slot(slots, l, TrainTarget::K)) {
                    if (!check_cuda(launch_lora_backward(sk->a, sk->b, sk->scale, sk->rank, sk->in, sk->out,
                                                         lt->mixed_attn, ws.qsa_dk_raw, 1,
                                                         sk->grad_a, sk->grad_b, ws.dmixed,
                                                         true, true, ws.lora_z, ws.lora_u, stream),
                                    "qsa_k_lora_backward", err))
                        return false;
                }
                if (TrainLoraSlot* sv = find_slot(slots, l, TrainTarget::V)) {
                    if (!check_cuda(launch_lora_backward(sv->a, sv->b, sv->scale, sv->rank, sv->in, sv->out,
                                                         lt->mixed_attn, ws.qsa_dv_cur, 1,
                                                         sv->grad_a, sv->grad_b, ws.dmixed,
                                                         true, true, ws.lora_z, ws.lora_u, stream),
                                    "qsa_v_lora_backward", err))
                        return false;
                }
            }

            // Q projection backward (carries both Q-branch AND gate-branch gradients!) into ws.dmixed (+ LoRA_Q).
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_q, ws.qsa_dq_full, ws.dmixed, true, stream),
                            "qsa_q_q8_0_transpose", err))
                return false;
            if (TrainLoraSlot* sq = find_slot(slots, l, TrainTarget::Q)) {
                if (!check_cuda(launch_lora_backward(sq->a, sq->b, sq->scale, sq->rank, sq->in, sq->out,
                                                     lt->mixed_attn, ws.qsa_dq_full, 1,
                                                     sq->grad_a, sq->grad_b, ws.dmixed,
                                                     true, true, ws.lora_z, ws.lora_u, stream),
                                "qsa_q_lora_backward", err))
                    return false;
            }
        } else {
            // 1b-GDN: ssm_out (+ LoRA_GdnOut) -> out RMSNorm + gate -> delta-rule recurrence
            //         -> Q/K L2-norm -> SiLU + conv1d tap-3 -> alpha/beta -> Q8_0/BF16 transposes.
            // All channels remain in Basalt's exact GGUF-native interleaved head order (qh = head % ssm_k_heads).
            const int S = g.ssm_state_size;
            const int HK = g.ssm_k_heads;
            const int HV = g.ssm_v_heads;
            const int C = g.gdn_conv_channels();
            const int QK = HK * S;

            // ssm_out backward: dy = W_ssm_out^T @ dbo + dx_lora_GdnOut
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_ssm_out, ws.dbo, ws.gdn_dy, false, stream),
                            "gdn_out_q8_0_transpose", err))
                return false;
            if (TrainLoraSlot* sg = find_slot(slots, l, TrainTarget::GdnOut)) {
                if (!check_cuda(launch_lora_backward(sg->a, sg->b, sg->scale, sg->rank, sg->in, sg->out,
                                                     lt->y_out, ws.dbo, 1,
                                                     sg->grad_a, sg->grad_b, ws.gdn_dy,
                                                     true, true, ws.lora_z, ws.lora_u, stream),
                                "gdn_out_lora_backward", err))
                    return false;
            }

            // Output RMSNorm + gate backward -> do, dz
            if (!check_cuda(launch_gdn_out_norm_gate_backward(lt->o_pre_norm, lt->z, lw.w_ssm_norm, ws.gdn_dy,
                                                              ws.gdn_do, ws.gdn_dz, HV, S, g.rms_eps,
                                                              g.gdn_gate_silu, stream),
                            "gdn_out_norm_gate_backward", err))
                return false;

            // Delta-rule recurrence backward -> dq, dk, dv (packed contiguously in gdn_dh_post), dgate, dbeta
            if (!check_cuda(launch_gdn_recurrence_backward(lt->state_prev,
                                                           lt->h_post_l2,
                                                           lt->h_post_l2 + QK,
                                                           lt->h_post_l2 + 2 * QK,
                                                           lt->gate, lt->beta, ws.gdn_do,
                                                           HK, HV, S,
                                                           ws.gdn_dh_post,
                                                           ws.gdn_dh_post + QK,
                                                           ws.gdn_dh_post + 2 * QK,
                                                           ws.gdn_dgate, ws.gdn_dbeta, stream),
                            "gdn_recurrence_backward", err))
                return false;

            // L2-norm backward on Q and K (2 * HK heads of width S); V is unnormalized (direct copy to dh_silu + 2*QK).
            if (!check_cuda(launch_l2_norm_backward(lt->h_silu_qk, ws.gdn_dh_post, ws.gdn_dh_silu,
                                                    2 * HK, S, g.rms_eps, stream),
                            "gdn_l2_norm_backward", err) ||
                !check_cuda(cudaMemcpyAsync(ws.gdn_dh_silu + 2 * QK, ws.gdn_dh_post + 2 * QK,
                                            static_cast<size_t>(HV * S) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream),
                            "gdn_copy_dv", err))
                return false;

            // SiLU + conv1d tap-3 backward -> dqkv[C]
            if (!check_cuda(launch_gdn_pre_backward(lt->conv_out, lw.w_conv, ws.gdn_dh_silu, ws.gdn_dqkv, C, stream),
                            "gdn_pre_backward", err))
                return false;

            // Alpha softplus & beta sigmoid backward -> dalpha_raw, dbeta_raw
            if (!check_cuda(launch_gdn_ab_act_backward(lt->alpha_raw, lw.w_dt_bias, lw.w_ssm_a, lt->beta,
                                                       ws.gdn_dgate, ws.gdn_dbeta,
                                                       ws.gdn_dalpha, ws.gdn_dbeta_raw, HV, stream),
                            "gdn_ab_act_backward", err))
                return false;

            // Accumulate all 4 input projections into ws.dmixed (Q8_0 qkv + Q8_0 gate + BF16 alpha + BF16 beta).
            if (!check_cuda(launch_q8_0_transpose_dx(lw.w_qkv, ws.gdn_dqkv, ws.dmixed, true, stream),
                            "gdn_qkv_q8_0_transpose", err) ||
                !check_cuda(launch_q8_0_transpose_dx(lw.w_gate, ws.gdn_dz, ws.dmixed, true, stream),
                            "gdn_gate_q8_0_transpose", err) ||
                !check_cuda(launch_bf16_transpose_dx(lw.w_alpha, ws.gdn_dalpha, ws.dmixed, true, stream),
                            "gdn_alpha_bf16_transpose", err) ||
                !check_cuda(launch_bf16_transpose_dx(lw.w_beta, ws.gdn_dbeta_raw, ws.dmixed, true, stream),
                            "gdn_beta_bf16_transpose", err))
                return false;
        }

        if (cfg.collect_telemetry) {
            if (!check_cuda(compute_device_l2_norm(ws.dmixed, static_cast<size_t>(g.n_embd),
                                                   ws.norm_scratch, lstat.dmixed_attn_l2, stream),
                            "norm dmixed_attn", err))
                return false;
        }

        // 1c. HC_ATTN gr_read backward: accumulates exact dR_in_attn into ws.dR (becoming dR entering layer l - 1).
        if (!check_cuda(launch_hc_read_backward(lt->R_in_attn, lw.hc_attn, g.rms_eps, g.n_embd, g.hc, g.hc_lr,
                                                ws.dmixed, ws.dinj,
                                                ws.hc_rs, ws.hc_xn, ws.hc_u_down, ws.hc_lo, ws.hc_gate_raw,
                                                ws.hc_dxn, ws.hc_dgate_raw, ws.hc_dlo, ws.hc_du_down,
                                                ws.dR, true, stream),
                        "hc_attn_read_backward", err))
            return false;

        if (cfg.collect_telemetry) {
            if (!check_cuda(compute_device_l2_norm(ws.dR, static_cast<size_t>(g.hc_dim()),
                                                   ws.norm_scratch, lstat.dR_in_l2, stream),
                            "norm dR_in", err))
                return false;
            stats.layer_stats.push_back(lstat);
        }
    }

    // ---- Stage 4: Collect Per-Slot Gradient & Parameter Norm Telemetry ----
    if (cfg.collect_telemetry) {
        for (const auto& s : slots) {
            if (!s.active || s.rank <= 0) continue;
            SlotGradStats ss{};
            ss.layer = s.layer;
            ss.target = s.target;
            ss.expert_id = s.expert_id;
            const size_t na = static_cast<size_t>(s.rank) * s.in;
            const size_t nb = static_cast<size_t>(s.out) * s.rank;
            if (!check_cuda(compute_device_l2_norm(s.grad_a, na, ws.norm_scratch, ss.grad_a_l2, stream),
                            "norm grad_a", err) ||
                !check_cuda(compute_device_l2_norm(s.grad_b, nb, ws.norm_scratch, ss.grad_b_l2, stream),
                            "norm grad_b", err) ||
                !check_cuda(compute_device_l2_norm(s.a, na, ws.norm_scratch, ss.param_a_l2, stream),
                            "norm param_a", err) ||
                !check_cuda(compute_device_l2_norm(s.b, nb, ws.norm_scratch, ss.param_b_l2, stream),
                            "norm param_b", err))
                return false;
            stats.slot_stats.push_back(ss);
        }
    } else {
        if (!check_cuda(cudaStreamSynchronize(stream), "sync backward", err)) return false;
    }

    return true;
}

}  // namespace basalt::models::qwen4exp::train
