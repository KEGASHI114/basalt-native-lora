// c8_loss_and_phase.hpp
// (C8): Pure C++20 Header-Only Locked Loss, Exact Full-Vocab (248,320) FP64
// Gradient Computation, and Causal 3-Phase LoRA Mounting Schedule (`s_in, s_think, s_act`).
//
// Zero CUDA dependencies -- directly unit-testable on CPU (`test_c8_training.cpp`) AND
// included verbatim by the native Basalt trainer overlay (`c6_train_driver.cpp`).
//
// Supported phase and loss configurations:
//   - m = P(A) + P(B), y in {A, B}, L2 = -log(P(y) / m)
//   - C8-A: phase_scales = [0, 0, 0],    untrained clean base
//   - C8-B: phase_scales = [1, 1, 1],    loss_mode = "ce2"                 (L2)
//   - C8-C: phase_scales = [0, 0, 1],    loss_mode = "ce2"                 (L2)
//   - C8-D: phase_scales = [1, 1, 1],    loss_mode = "ce2_plus_legal_mass" (L2 - 1.0 * log(m) == full-vocab CE)
//   - C8-E: phase_scales = [1, 1, 1],    loss_mode = "ce2_plus_kl_ref"     (L2 + 0.1 * KL(P0 || P), P0 stop-grad)
//   - C8-F: phase_scales = [0, 0.25, 1], loss_mode = "ce2"                 (L2)
//
// Causal 3-Phase Timing Rule:
//   1. Prompt tokens `pos in [0, n_prompt - 2]` -> `s_in`
//   2. Last prompt token `pos == n_prompt - 1` (`<think> = 248068`) through sampling `</think> (248069)` -> `s_think`
//   3. Immediately AFTER naturally sampling `</think> (248069)` and BEFORE feeding `</think>` -> `s_act`,
//      held constant across natural whitespace gap tokens (<= 8) through `decision_pos` and to end.
//   Strictly ZERO peeking ahead, ZERO re-feeding `</think>`, ZERO recomputing past KV/GDN/conv state.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::train::c8 {

inline constexpr int32_t kOpenThinkTokenId = 248068;
inline constexpr int32_t kCloseThinkTokenId = 248069;
inline constexpr int kDefaultMaxGapTokens = 8;

enum class C8LossMode : int {
    CE2 = 0,               // L2 = -log(P(y) / (P(A) + P(B)))  [Arms C8-B, C8-C, C8-F, legacy C6]
    CE2PlusLegalMass = 1,  // L2 + w_m * (-log(P(A) + P(B)))   [Arm C8-D, w_m = 1.0 == full-vocab CE]
    CE2PlusKlRef = 2,      // L2 + w_kl * KL(P0 || P)          [Arm C8-E, w_kl = 0.1, P0 stop-grad]
};

inline const char* c8_loss_mode_name(C8LossMode m) {
    switch (m) {
        case C8LossMode::CE2: return "ce2";
        case C8LossMode::CE2PlusLegalMass: return "ce2_plus_legal_mass";
        case C8LossMode::CE2PlusKlRef: return "ce2_plus_kl_ref";
    }
    return "unknown";
}

inline bool parse_c8_loss_mode(const std::string& s, C8LossMode& out) {
    if (s == "ce2") { out = C8LossMode::CE2; return true; }
    if (s == "ce2_plus_legal_mass") { out = C8LossMode::CE2PlusLegalMass; return true; }
    if (s == "ce2_plus_kl_ref") { out = C8LossMode::CE2PlusKlRef; return true; }
    return false;
}

inline bool c8_loss_mode_needs_dense_vocab_backward(C8LossMode m) {
    return (m == C8LossMode::CE2PlusLegalMass) || (m == C8LossMode::CE2PlusKlRef);
}

struct C8PhaseScales {
    double s_in = 1.0;     // prompt tokens [0, n_prompt - 2]
    double s_think = 1.0;  // pos == n_prompt - 1 (<think>) through sampling </think>
    double s_act = 1.0;    // feeding </think> through <=8 gap tokens & decision_pos to end

    bool valid(std::string& err) const {
        if (!std::isfinite(s_in) || !std::isfinite(s_think) || !std::isfinite(s_act)) {
            err = "C8PhaseScales: non-finite scale value";
            return false;
        }
        if (s_in < 0.0 || s_think < 0.0 || s_act < 0.0) {
            err = "C8PhaseScales: negative phase scale forbidden";
            return false;
        }
        return true;
    }

    bool is_uniform_full() const {
        return (s_in == 1.0 && s_think == 1.0 && s_act == 1.0);
    }

    bool equals(const C8PhaseScales& o, double tol = 1e-12) const {
        return std::fabs(s_in - o.s_in) <= tol &&
               std::fabs(s_think - o.s_think) <= tol &&
               std::fabs(s_act - o.s_act) <= tol;
    }
};

struct C8ArmConfig {
    std::string arm_id = "C6";  // "C6" (legacy), "C8-B", "C8-C", "C8-D", "C8-E", "C8-F"
    C8PhaseScales phase_scales{1.0, 1.0, 1.0};
    C8LossMode loss_mode = C8LossMode::CE2;
    double legal_mass_weight = 1.0;
    double kl_ref_weight = 0.1;
    int teacher_replay_chunk_t = 8;  // [1, 8] solo Verify chunk width for Arm E clean-BASE replay
    bool allow_custom_ablation = false;

    bool validate(std::string& err) const {
        if (!phase_scales.valid(err)) return false;
        if (!std::isfinite(legal_mass_weight) || legal_mass_weight < 0.0) {
            err = "C8ArmConfig: invalid legal_mass_weight";
            return false;
        }
        if (!std::isfinite(kl_ref_weight) || kl_ref_weight < 0.0) {
            err = "C8ArmConfig: invalid kl_ref_weight";
            return false;
        }
        if (teacher_replay_chunk_t < 1 || teacher_replay_chunk_t > 8) {
            err = "C8ArmConfig: teacher_replay_chunk_t must be in [1, 8]";
            return false;
        }
        if (arm_id == "C8-A") {
            err = "Training config refused: C8-A is untrained clean base (cannot run training)";
            return false;
        }
        if (allow_custom_ablation || arm_id == "C6" || arm_id.empty()) {
            return true;
        }
        // Enforce locked phase scales and loss modes.
        if (arm_id == "C8-B") {
            if (!phase_scales.equals({1.0, 1.0, 1.0}) || loss_mode != C8LossMode::CE2) {
                err = "Training config refused: C8-B requires phase_scales=[1,1,1] and loss_mode='ce2'";
                return false;
            }
        } else if (arm_id == "C8-C") {
            if (!phase_scales.equals({0.0, 0.0, 1.0}) || loss_mode != C8LossMode::CE2) {
                err = "Training config refused: C8-C requires phase_scales=[0,0,1] and loss_mode='ce2'";
                return false;
            }
        } else if (arm_id == "C8-D") {
            if (!phase_scales.equals({1.0, 1.0, 1.0}) ||
                loss_mode != C8LossMode::CE2PlusLegalMass ||
                std::fabs(legal_mass_weight - 1.0) > 1e-12) {
                err = "Training config refused: C8-D requires phase_scales=[1,1,1], loss_mode='ce2_plus_legal_mass', legal_mass_weight=1.0";
                return false;
            }
        } else if (arm_id == "C8-E") {
            if (!phase_scales.equals({1.0, 1.0, 1.0}) ||
                loss_mode != C8LossMode::CE2PlusKlRef ||
                std::fabs(kl_ref_weight - 0.1) > 1e-12) {
                err = "Training config refused: C8-E requires phase_scales=[1,1,1], loss_mode='ce2_plus_kl_ref', kl_ref_weight=0.1";
                return false;
            }
        } else if (arm_id == "C8-F") {
            if (!phase_scales.equals({0.0, 0.25, 1.0}) || loss_mode != C8LossMode::CE2) {
                err = "Training config refused: C8-F requires phase_scales=[0,0.25,1] and loss_mode='ce2'";
                return false;
            }
        } else {
            err = "Training config refused: unrecognized arm_id '" + arm_id + "'";
            return false;
        }
        return true;
    }
};

inline bool make_locked_c8_arm_preset(const std::string& arm_id, C8ArmConfig& out, std::string& err) {
    out = C8ArmConfig{};
    out.arm_id = arm_id;
    if (arm_id == "C8-B") {
        out.phase_scales = {1.0, 1.0, 1.0};
        out.loss_mode = C8LossMode::CE2;
    } else if (arm_id == "C8-C") {
        out.phase_scales = {0.0, 0.0, 1.0};
        out.loss_mode = C8LossMode::CE2;
    } else if (arm_id == "C8-D") {
        out.phase_scales = {1.0, 1.0, 1.0};
        out.loss_mode = C8LossMode::CE2PlusLegalMass;
        out.legal_mass_weight = 1.0;
    } else if (arm_id == "C8-E") {
        out.phase_scales = {1.0, 1.0, 1.0};
        out.loss_mode = C8LossMode::CE2PlusKlRef;
        out.kl_ref_weight = 0.1;
    } else if (arm_id == "C8-F") {
        out.phase_scales = {0.0, 0.25, 1.0};
        out.loss_mode = C8LossMode::CE2;
    } else if (arm_id == "C6") {
        out.phase_scales = {1.0, 1.0, 1.0};
        out.loss_mode = C8LossMode::CE2;
    } else {
        err = "unknown C8 arm preset: " + arm_id;
        return false;
    }
    return out.validate(err);
}

// ============================================================================
// Causal 3-Phase Finite State Machine
// ============================================================================

enum class C8MountPhase : int {
    Input = 0,   // Prompt tokens 0 .. n_prompt - 2
    Think = 1,   // Last prompt token (<think>) through sampling </think>
    Action = 2,  // Feeding </think> through <= 8 gap tokens, decision_pos, and to end
};

inline const char* c8_mount_phase_name(C8MountPhase p) {
    switch (p) {
        case C8MountPhase::Input: return "input";
        case C8MountPhase::Think: return "think";
        case C8MountPhase::Action: return "action";
    }
    return "unknown";
}

struct C8PhaseStateMachine {
    C8PhaseScales scales{1.0, 1.0, 1.0};
    int64_t n_prompt = 0;
    C8MountPhase phase = C8MountPhase::Input;
    int64_t input_steps = 0;
    int64_t think_steps = 0;
    int64_t action_steps = 0;
    int64_t transition_to_think_pos = -1;
    int64_t transition_to_action_pos = -1;
    bool close_think_sampled = false;

    void reset(const C8PhaseScales& sc, int64_t prompt_len) {
        scales = sc;
        n_prompt = prompt_len;
        phase = (prompt_len <= 1) ? C8MountPhase::Think : C8MountPhase::Input;
        input_steps = 0;
        think_steps = 0;
        action_steps = 0;
        transition_to_think_pos = (prompt_len >= 1) ? (prompt_len - 1) : 0;
        transition_to_action_pos = -1;
        close_think_sampled = false;
    }

    // Returns the EXACT LoRA multiplier to apply BEFORE executing the forward pass
    // that feeds `input_token` at position `pos` (strictly causal: never inspects output!).
    double scale_for_step(int64_t pos) const {
        if (close_think_sampled) return scales.s_act;
        if (pos < n_prompt - 1) return scales.s_in;
        return scales.s_think;
    }

    C8MountPhase phase_for_step(int64_t pos) const {
        if (close_think_sampled) return C8MountPhase::Action;
        if (pos < n_prompt - 1) return C8MountPhase::Input;
        return C8MountPhase::Think;
    }

    // Records a committed forward step `(pos, sampled_next_tok)`.
    // For prompt prefill (`pos < n_prompt - 1`), pass `sampled_next_tok = -1`.
    // When `sampled_next_tok == 248069 (</think>)` during Think phase, transitions to
    // Action phase IMMEDIATELY so the very next step (feeding </think>) runs at `s_act`!
    void on_step_committed(int64_t pos, int32_t sampled_next_tok) {
        const C8MountPhase ph = phase_for_step(pos);
        phase = ph;
        if (ph == C8MountPhase::Input) {
            ++input_steps;
            if (pos + 1 == n_prompt - 1) {
                phase = C8MountPhase::Think;
            }
        } else if (ph == C8MountPhase::Think) {
            ++think_steps;
            if (sampled_next_tok == kCloseThinkTokenId) {
                close_think_sampled = true;
                transition_to_action_pos = pos + 1;
                phase = C8MountPhase::Action;
            }
        } else {
            ++action_steps;
        }
    }
};

// ============================================================================
// Exact FP64 Full-Vocab (248,320) Loss & Logit-Gradient Computation
// ============================================================================

struct C8LossGradStats {
    double loss_2way = 0.0;        // L2 = -log(P(y) / m)
    double loss_legal_mass = 0.0;  // -log(m) = LSE_full - LSE_2  (always logged!)
    double loss_kl_ref = 0.0;      // KL(P0 || P) (0.0 unless mode == CE2PlusKlRef)
    double loss_total = 0.0;       // Actual objective minimized
    double legal_mass_ab = 0.0;    // m = P(A) + P(B) = exp(LSE_2 - LSE_full)
    double log_legal_mass = 0.0;   // log(m) = LSE_2 - LSE_full
    double prob_2way_0 = 0.5;
    double prob_2way_1 = 0.5;
    double grad_sum_f64_abs = 0.0; // |sum_{v=0}^{V-1} dL/dz_v| in FP64 (conservation check)
    double grad_l2_f64 = 0.0;
    double tail_grad_l2_f64 = 0.0; // ||dL/dz_{v not in {A,B}}||_2 (proves non-truncated tail!)
    int32_t top1_vocab_id = -1;
    bool dense_vocab_grad_written = false;
};

// Computes exact FP64-accumulated loss and (when dense_out != nullptr) full-vocabulary
// FP32 logit gradients dL/dz_v across ALL v in [0, V) with strict ascending-index
// summation (100% bit-exact deterministic, ZERO tail truncation, ZERO 1/m singularity).
//
// `ref_logits` MUST be non-null and length V when `mode == C8LossMode::CE2PlusKlRef`,
// and is ignored otherwise.
inline bool compute_c8_loss_and_grad_f64(C8LossMode mode,
                                         const std::vector<float>& logits,
                                         const std::vector<float>* ref_logits,
                                         int32_t legal_0,
                                         int32_t legal_1,
                                         int target_legal_idx,
                                         double legal_mass_weight,
                                         double kl_ref_weight,
                                         std::vector<float>* dense_grad_out_f32,
                                         C8LossGradStats& out,
                                         std::string& err) {
    out = C8LossGradStats{};
    const size_t V = logits.size();
    if (V < 2u) {
        err = "compute_c8_loss_and_grad_f64: logits size < 2";
        return false;
    }
    if (legal_0 < 0 || legal_1 < 0 || legal_0 == legal_1 ||
        static_cast<size_t>(legal_0) >= V || static_cast<size_t>(legal_1) >= V) {
        err = "compute_c8_loss_and_grad_f64: invalid legal token IDs";
        return false;
    }
    if (target_legal_idx != 0 && target_legal_idx != 1) {
        err = "compute_c8_loss_and_grad_f64: target_legal_idx must be 0 or 1";
        return false;
    }
    if (mode == C8LossMode::CE2PlusKlRef) {
        if (!ref_logits || ref_logits->size() != V) {
            err = "compute_c8_loss_and_grad_f64: Arm E requires ref_logits of length V";
            return false;
        }
    }

    // Pass 1: Max scan + finiteness guard (student logits)
    double vmax = -std::numeric_limits<double>::infinity();
    int32_t argmax = 0;
    for (size_t v = 0; v < V; ++v) {
        const double zv = static_cast<double>(logits[v]);
        if (!std::isfinite(zv)) {
            err = "compute_c8_loss_and_grad_f64: non-finite student logit at v=" + std::to_string(v);
            return false;
        }
        if (zv > vmax) {
            vmax = zv;
            argmax = static_cast<int32_t>(v);
        }
    }

    // Pass 2: Full-vocab LSE in strict ascending FP64 order
    double sum_exp = 0.0;
    for (size_t v = 0; v < V; ++v) {
        sum_exp += std::exp(static_cast<double>(logits[v]) - vmax);
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        err = "compute_c8_loss_and_grad_f64: invalid full-vocab partition sum_exp";
        return false;
    }
    const double lse_full = vmax + std::log(sum_exp);

    // Legal 2-way LSE & softmax
    const double z0 = static_cast<double>(logits[static_cast<size_t>(legal_0)]);
    const double z1 = static_cast<double>(logits[static_cast<size_t>(legal_1)]);
    const double m2 = std::max(z0, z1);
    const double e0 = std::exp(z0 - m2);
    const double e1 = std::exp(z1 - m2);
    const double s2 = e0 + e1;
    const double lse_2 = m2 + std::log(s2);
    const double q0 = e0 / s2;
    const double q1 = e1 / s2;
    const double zt = (target_legal_idx == 0) ? z0 : z1;

    out.loss_2way = lse_2 - zt;
    out.prob_2way_0 = q0;
    out.prob_2way_1 = q1;
    out.log_legal_mass = lse_2 - lse_full;
    out.loss_legal_mass = std::max(0.0, lse_full - lse_2);
    out.legal_mass_ab = (out.log_legal_mass > -745.0) ? std::exp(out.log_legal_mass) : 0.0;
    out.top1_vocab_id = argmax;

    // Optional clean-base reference LSE for Arm E (forward KL: KL(P0 || P))
    double lse_ref = 0.0;
    if (mode == C8LossMode::CE2PlusKlRef) {
        const auto& zr = *ref_logits;
        double rmax = -std::numeric_limits<double>::infinity();
        for (size_t v = 0; v < V; ++v) {
            const double rv = static_cast<double>(zr[v]);
            if (!std::isfinite(rv)) {
                err = "compute_c8_loss_and_grad_f64: non-finite ref logit at v=" + std::to_string(v);
                return false;
            }
            if (rv > rmax) rmax = rv;
        }
        double rsum = 0.0;
        for (size_t v = 0; v < V; ++v) {
            rsum += std::exp(static_cast<double>(zr[v]) - rmax);
        }
        if (!(rsum > 0.0) || !std::isfinite(rsum)) {
            err = "compute_c8_loss_and_grad_f64: invalid ref partition sum_exp";
            return false;
        }
        lse_ref = rmax + std::log(rsum);
    }

    // Pass 3: Exact FP64 KL (if Arm E) + exact full-vocab gradient dL/dz[0..V-1]
    const bool write_dense = (dense_grad_out_f32 != nullptr);
    if (write_dense) {
        dense_grad_out_f32->resize(V);
    }

    const size_t idx0 = static_cast<size_t>(legal_0);
    const size_t idx1 = static_cast<size_t>(legal_1);
    const double g2_0 = q0 - (target_legal_idx == 0 ? 1.0 : 0.0);
    const double g2_1 = q1 - (target_legal_idx == 1 ? 1.0 : 0.0);

    double kl_acc = 0.0;
    double gsum = 0.0;
    double gsq = 0.0;
    double tailsq = 0.0;

    if (mode == C8LossMode::CE2) {
        out.loss_kl_ref = 0.0;
        out.loss_total = out.loss_2way;
        if (write_dense) {
            std::fill(dense_grad_out_f32->begin(), dense_grad_out_f32->end(), 0.0f);
            (*dense_grad_out_f32)[idx0] = static_cast<float>(g2_0);
            (*dense_grad_out_f32)[idx1] = static_cast<float>(g2_1);
            out.dense_vocab_grad_written = true;
        }
        gsum = g2_0 + g2_1;
        gsq = g2_0 * g2_0 + g2_1 * g2_1;
        tailsq = 0.0;
    } else if (mode == C8LossMode::CE2PlusLegalMass) {
        // L = L2 + w_m * (-log m)
        // dL/dz_v = w_m * P(v) + ((1 - w_m) * q_v - 1[v==y]) * 1[v in {A, B}]
        // At w_m == 1.0: reduces identically to P(v) - 1[v==y] (exact full-vocab CE!).
        out.loss_kl_ref = 0.0;
        out.loss_total = out.loss_2way + legal_mass_weight * out.loss_legal_mass;
        const double one_minus_w = 1.0 - legal_mass_weight;
        const double add0 = one_minus_w * q0 - (target_legal_idx == 0 ? 1.0 : 0.0);
        const double add1 = one_minus_w * q1 - (target_legal_idx == 1 ? 1.0 : 0.0);
        for (size_t v = 0; v < V; ++v) {
            const double pv = std::exp(static_cast<double>(logits[v]) - lse_full);
            double gv = legal_mass_weight * pv;
            const bool is_leg = (v == idx0 || v == idx1);
            if (v == idx0) gv += add0;
            else if (v == idx1) gv += add1;
            if (!std::isfinite(gv)) {
                err = "compute_c8_loss_and_grad_f64: non-finite Arm D grad at v=" + std::to_string(v);
                return false;
            }
            if (write_dense) (*dense_grad_out_f32)[v] = static_cast<float>(gv);
            gsum += gv;
            gsq += gv * gv;
            if (!is_leg) tailsq += gv * gv;
        }
        out.dense_vocab_grad_written = write_dense;
    } else {
        // Arm E: L = L2 + w_kl * KL(P0 || P)
        // KL(P0 || P) = sum_v P0(v) * (log P0(v) - log P(v))
        // dL/dz_v = w_kl * (P(v) - P0(v)) + (q_v - 1[v==y]) * 1[v in {A, B}]
        const auto& zr = *ref_logits;
        for (size_t v = 0; v < V; ++v) {
            const double lp = static_cast<double>(logits[v]) - lse_full;
            const double lp0 = static_cast<double>(zr[v]) - lse_ref;
            const double pv = std::exp(lp);
            const double p0v = std::exp(lp0);
            if (p0v > 0.0) {
                kl_acc += p0v * (lp0 - lp);
            }
            double gv = kl_ref_weight * (pv - p0v);
            const bool is_leg = (v == idx0 || v == idx1);
            if (v == idx0) gv += g2_0;
            else if (v == idx1) gv += g2_1;
            if (!std::isfinite(gv)) {
                err = "compute_c8_loss_and_grad_f64: non-finite Arm E grad at v=" + std::to_string(v);
                return false;
            }
            if (write_dense) (*dense_grad_out_f32)[v] = static_cast<float>(gv);
            gsum += gv;
            gsq += gv * gv;
            if (!is_leg) tailsq += gv * gv;
        }
        if (kl_acc < 0.0 && kl_acc > -1e-12) kl_acc = 0.0;  // tiny FP64 roundoff guard near P == P0
        if (!(kl_acc >= 0.0) || !std::isfinite(kl_acc)) {
            err = "compute_c8_loss_and_grad_f64: invalid negative/nonfinite KL=" + std::to_string(kl_acc);
            return false;
        }
        out.loss_kl_ref = kl_acc;
        out.loss_total = out.loss_2way + kl_ref_weight * kl_acc;
        out.dense_vocab_grad_written = write_dense;
    }

    out.grad_sum_f64_abs = std::fabs(gsum);
    out.grad_l2_f64 = std::sqrt(gsq);
    out.tail_grad_l2_f64 = std::sqrt(tailsq);
    if (!std::isfinite(out.loss_total) || !std::isfinite(out.grad_l2_f64) || out.grad_sum_f64_abs > 1e-9) {
        err = "compute_c8_loss_and_grad_f64: conservation or finiteness invariant failed (|sum(g)|=" +
              std::to_string(out.grad_sum_f64_abs) + ")";
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::train::c8
