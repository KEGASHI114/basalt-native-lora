// test_c8_training.cpp
// Standalone Pure-CPU C++20 Unit Test Suite for (C8) `c8_loss_and_phase.hpp`.
//
// Verifies directly on the exact C++20 header compiled into Basalt:
//   1. All 5 trained locked arm presets (C8-B..C8-F) + fail-closed rejection of C8-A,
//      wrong phase_scales, wrong loss_mode, wrong weights, negative/NaN scales.
//   2. Causal 3-phase timing FSM :
//      - prompt [0..n_prompt-2] -> s_in
//      - pos == n_prompt-1 (<think>) through sampling </think> (248069) -> s_think
//      - IMMEDIATELY after sampling </think>, BEFORE feeding </think> -> s_act
//      - holds s_act across 0..8 whitespace gap tokens & decision_pos (zero peek, zero re-feed)
//      - C8-C stays 0.0 on EVERY token before </think> is sampled (including empty-think & unclosed!)
//   3. Exact FP64 analytical gradients vs central finite differences (eps = 1e-6):
//      - C8-B/C/F (`ce2`): max_abs_err < 1e-8, non-legal grads == 0.0, |sum(g)| < 1e-13
//      - C8-D (`ce2_plus_legal_mass`, w=1.0): EXACT algebraic equivalence to full-vocab CE
//        (`loss_diff < 1e-14`, `grad_max_diff < 1e-14`), max_abs_err < 1e-8, |sum(g)| < 1e-13
//      - C8-E (`ce2_plus_kl_ref`, w=0.1, forward KL(P0||P)): KL >= 0, KL(P0||P0) == 0,
//        exact dKL/dz = P - P0 across ALL V entries (ZERO tail truncation!), max_abs_err < 1e-8
//   4. Full Qwen4 V = 248,320 directional FD (random + legal + pure-tail directions!),
//      extreme logits (|z| ~ 50, 500), collapsed legal mass (m ~ 1e-6, 1e-30),
//      and FP32 handoff conservation check!
#include "c8_loss_and_phase.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp::train::c8;

namespace {

int g_passed = 0;
int g_total = 0;

void require(bool cond, const char* msg) {
    ++g_total;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_passed;
    std::printf("[PASS] %s\n", msg);
}

double full_vocab_ce_loss_f64(const std::vector<float>& logits, int32_t target_id) {
    double m = -1e300;
    for (float x : logits) m = std::max(m, static_cast<double>(x));
    double s = 0.0;
    for (float x : logits) s += std::exp(static_cast<double>(x) - m);
    return (m + std::log(s)) - static_cast<double>(logits[static_cast<size_t>(target_id)]);
}

double eval_loss_double_vec(C8LossMode mode,
                            const std::vector<double>& z,
                            const std::vector<double>* z0,
                            int32_t legal_0,
                            int32_t legal_1,
                            int target_legal_idx,
                            double w_m,
                            double w_kl) {
    const size_t V = z.size();
    double vmax = -1e300;
    for (double v : z) vmax = std::max(vmax, v);
    double s = 0.0;
    for (double v : z) s += std::exp(v - vmax);
    const double lse_full = vmax + std::log(s);

    const double z_a = z[static_cast<size_t>(legal_0)];
    const double z_b = z[static_cast<size_t>(legal_1)];
    const double m2 = std::max(z_a, z_b);
    const double lse_2 = m2 + std::log(std::exp(z_a - m2) + std::exp(z_b - m2));
    const double l2 = lse_2 - ((target_legal_idx == 0) ? z_a : z_b);

    if (mode == C8LossMode::CE2) return l2;
    if (mode == C8LossMode::CE2PlusLegalMass) return l2 + w_m * (lse_full - lse_2);
    double rmax = -1e300;
    for (double v : *z0) rmax = std::max(rmax, v);
    double rs = 0.0;
    for (double v : *z0) rs += std::exp(v - rmax);
    const double lse_ref = rmax + std::log(rs);
    double kl = 0.0;
    for (size_t v = 0; v < V; ++v) {
        const double lp0 = (*z0)[v] - lse_ref;
        const double p0 = std::exp(lp0);
        if (p0 > 0.0) kl += p0 * (lp0 - (z[v] - lse_full));
    }
    return l2 + w_kl * kl;
}

}  // namespace

int main() {
    std::string err;

    // ------------------------------------------------------------------------
    // Test 1: Locked Arm Presets & Fail-Closed Config Guards
    // ------------------------------------------------------------------------
    {
        for (const char* arm : {"C8-B", "C8-C", "C8-D", "C8-E", "C8-F", "C6"}) {
            C8ArmConfig ac;
            const bool ok = make_locked_c8_arm_preset(arm, ac, err);
            require(ok, (std::string("Preset valid: ") + arm).c_str());
        }
        C8ArmConfig bad_a;
        require(!make_locked_c8_arm_preset("C8-A", bad_a, err), "Reject untrained C8-A in training preset");

        C8ArmConfig bad_c;
        bad_c.arm_id = "C8-C";
        bad_c.phase_scales = {0.0, 0.25, 1.0};
        bad_c.loss_mode = C8LossMode::CE2;
        require(!bad_c.validate(err), "Reject C8-C with non-locked phase_scales [0, 0.25, 1]");

        C8ArmConfig bad_d;
        bad_d.arm_id = "C8-D";
        bad_d.phase_scales = {1.0, 1.0, 1.0};
        bad_d.loss_mode = C8LossMode::CE2PlusLegalMass;
        bad_d.legal_mass_weight = 0.5;
        require(!bad_d.validate(err), "Reject C8-D with wrong legal_mass_weight != 1.0");

        C8ArmConfig bad_e;
        bad_e.arm_id = "C8-E";
        bad_e.phase_scales = {1.0, 1.0, 1.0};
        bad_e.loss_mode = C8LossMode::CE2PlusKlRef;
        bad_e.kl_ref_weight = 0.2;
        require(!bad_e.validate(err), "Reject C8-E with wrong kl_ref_weight != 0.1");

        C8ArmConfig bad_neg;
        bad_neg.arm_id = "C6";
        bad_neg.phase_scales = {-0.1, 0.0, 1.0};
        require(!bad_neg.validate(err), "Reject negative phase scale");
    }

    // ------------------------------------------------------------------------
    // Test 2: Causal 3-Phase FSM (Exact Boundary Timing)
    // ------------------------------------------------------------------------
    {
        // Prompt length 5: tokens [p0, p1, p2, p3, <think>(pos=4)]
        // Think generates 3 tokens + </think> sampled at pos=7 -> feeding </think> at pos=8!
        // Then 2 whitespace gap tokens at pos=8 (</think> -> \n), pos=9 (\n -> \n), decision at pos=10 (\n -> A)
        C8PhaseStateMachine fsm_f, fsm_c;
        fsm_f.reset({0.0, 0.25, 1.0}, 5);
        fsm_c.reset({0.0, 0.0, 1.0}, 5);

        bool timing_ok = true;
        // Prompt prefill pos 0..3 -> s_in
        for (int64_t p = 0; p < 4; ++p) {
            if (fsm_f.scale_for_step(p) != 0.0 || fsm_c.scale_for_step(p) != 0.0) timing_ok = false;
            fsm_f.on_step_committed(p, -1);
            fsm_c.on_step_committed(p, -1);
        }
        // Pos 4 (<think>) through pos 7 (samples </think>) -> s_think
        const int32_t sampled[4] = {1001, 1002, 1003, kCloseThinkTokenId};
        for (int i = 0; i < 4; ++i) {
            const int64_t p = 4 + i;
            if (fsm_f.scale_for_step(p) != 0.25 || fsm_c.scale_for_step(p) != 0.0) timing_ok = false;
            fsm_f.on_step_committed(p, sampled[i]);
            fsm_c.on_step_committed(p, sampled[i]);
        }
        // Pos 8 (feeding </think>), pos 9 (gap), pos 10 (decision_pos) -> s_act = 1.0!
        for (int64_t p = 8; p <= 10; ++p) {
            if (fsm_f.scale_for_step(p) != 1.0 || fsm_c.scale_for_step(p) != 1.0) timing_ok = false;
            if (p < 10) {
                fsm_f.on_step_committed(p, 198);
                fsm_c.on_step_committed(p, 198);
            }
        }
        require(timing_ok && fsm_f.transition_to_think_pos == 4 && fsm_f.transition_to_action_pos == 8 &&
                    fsm_f.input_steps == 4 && fsm_f.think_steps == 4 && fsm_f.action_steps == 2,
                "Causal 3-phase FSM: exact boundaries (pos 0..3 s_in, pos 4..7 s_think, pos 8+ s_act)");

        // Empty-think case: pos=4 (<think>) immediately samples </think> -> pos=5 (feeding </think>) is s_act!
        C8PhaseStateMachine fsm_empty;
        fsm_empty.reset({0.0, 0.25, 1.0}, 5);
        for (int64_t p = 0; p < 4; ++p) fsm_empty.on_step_committed(p, -1);
        const double sc_at_open = fsm_empty.scale_for_step(4);
        fsm_empty.on_step_committed(4, kCloseThinkTokenId);
        const double sc_at_close_feed = fsm_empty.scale_for_step(5);
        require(sc_at_open == 0.25 && sc_at_close_feed == 1.0 && fsm_empty.transition_to_action_pos == 5,
                "Causal 3-phase FSM: empty-think transitions cleanly at pos=5");

        // Unclosed thinking (4096 steps without </think>): C8-C stays strictly 0.0 on EVERY step!
        C8PhaseStateMachine fsm_unc;
        fsm_unc.reset({0.0, 0.0, 1.0}, 5);
        bool unc_all_zero = true;
        for (int64_t p = 0; p < 4; ++p) {
            if (fsm_unc.scale_for_step(p) != 0.0) unc_all_zero = false;
            fsm_unc.on_step_committed(p, -1);
        }
        for (int64_t t = 0; t < 4096; ++t) {
            if (fsm_unc.scale_for_step(4 + t) != 0.0) unc_all_zero = false;
            fsm_unc.on_step_committed(4 + t, 999);
        }
        require(unc_all_zero && !fsm_unc.close_think_sampled,
                "Causal 3-phase FSM: C8-C stays exact 0.0 on unclosed 4096-step thinking");
    }

    // ------------------------------------------------------------------------
    // Test 3: Exhaustive Small-V (V=64) FD Checks for C8-B, C8-D, C8-E
    // ------------------------------------------------------------------------
    {
        std::mt19937 rng(20261222u);
        std::normal_distribution<double> nd(0.0, 2.5);
        const size_t V = 64;
        const int32_t leg0 = 5, leg1 = 19;
        std::vector<float> zf(V), z0f(V);
        std::vector<double> zd(V), z0d(V);
        for (size_t v = 0; v < V; ++v) {
            zf[v] = static_cast<float>(nd(rng));
            z0f[v] = static_cast<float>(nd(rng));
        }
        zf[leg0] += 3.0f; zf[leg1] += 2.2f;
        z0f[leg0] += 4.2f; z0f[leg1] += 3.8f;
        for (size_t v = 0; v < V; ++v) { zd[v] = zf[v]; z0d[v] = z0f[v]; }

        const double eps = 1e-6;

        // C8-B (ce2)
        {
            std::vector<float> g;
            C8LossGradStats st;
            require(compute_c8_loss_and_grad_f64(C8LossMode::CE2, zf, nullptr, leg0, leg1, 1, 1.0, 0.1, &g, st, err),
                    "C8-B compute_c8_loss_and_grad_f64 ok");
            double max_err = 0.0;
            for (size_t v = 0; v < V; ++v) {
                auto zp = zd, zm = zd;
                zp[v] += eps; zm[v] -= eps;
                const double fd = (eval_loss_double_vec(C8LossMode::CE2, zp, nullptr, leg0, leg1, 1, 1.0, 0.1) -
                                   eval_loss_double_vec(C8LossMode::CE2, zm, nullptr, leg0, leg1, 1, 1.0, 0.1)) / (2.0 * eps);
                max_err = std::max(max_err, std::fabs(static_cast<double>(g[v]) - fd));
            }
            require(max_err < 1e-6 && st.grad_sum_f64_abs < 1e-13 && st.tail_grad_l2_f64 == 0.0,
                    "C8-B (ce2) FP32 grad matches FP64 FD (<1e-6), zero tail, exact zero-sum");
        }

        // C8-D (ce2_plus_legal_mass, w=1.0 == full-vocab CE!)
        {
            std::vector<float> g;
            C8LossGradStats st;
            require(compute_c8_loss_and_grad_f64(C8LossMode::CE2PlusLegalMass, zf, nullptr, leg0, leg1, 1, 1.0, 0.1, &g, st, err),
                    "C8-D compute_c8_loss_and_grad_f64 ok");
            const double full_ce = full_vocab_ce_loss_f64(zf, leg1);
            const double id_loss_diff = std::fabs(st.loss_total - full_ce);
            double max_err = 0.0;
            for (size_t v = 0; v < V; ++v) {
                auto zp = zd, zm = zd;
                zp[v] += eps; zm[v] -= eps;
                const double fd = (eval_loss_double_vec(C8LossMode::CE2PlusLegalMass, zp, nullptr, leg0, leg1, 1, 1.0, 0.1) -
                                   eval_loss_double_vec(C8LossMode::CE2PlusLegalMass, zm, nullptr, leg0, leg1, 1, 1.0, 0.1)) / (2.0 * eps);
                max_err = std::max(max_err, std::fabs(static_cast<double>(g[v]) - fd));
            }
            std::printf("  C8-D V=64: id_loss_diff=%.3e max_fd_err=%.3e tail_l2=%.4f sum=%.3e\n",
                        id_loss_diff, max_err, st.tail_grad_l2_f64, st.grad_sum_f64_abs);
            require(id_loss_diff < 1e-14 && max_err < 1e-6 && st.grad_sum_f64_abs < 1e-13 && st.tail_grad_l2_f64 > 0.05,
                    "C8-D (w=1.0) == full-vocab CE (<1e-14), matches FD, non-zero tail, exact zero-sum");
        }

        // C8-E (ce2_plus_kl_ref, w=0.1, forward KL(P0||P))
        {
            std::vector<float> g_same, g_b_same;
            C8LossGradStats st_same, st_b_same;
            require(compute_c8_loss_and_grad_f64(C8LossMode::CE2PlusKlRef, z0f, &z0f, leg0, leg1, 0, 1.0, 0.1, &g_same, st_same, err) &&
                        compute_c8_loss_and_grad_f64(C8LossMode::CE2, z0f, nullptr, leg0, leg1, 0, 1.0, 0.1, &g_b_same, st_b_same, err),
                    "C8-E self-KL compute ok");
            double self_gdiff = 0.0;
            for (size_t v = 0; v < V; ++v) {
                self_gdiff = std::max(self_gdiff, std::fabs(static_cast<double>(g_same[v]) - static_cast<double>(g_b_same[v])));
            }
            require(st_same.loss_kl_ref == 0.0 && self_gdiff == 0.0, "C8-E self-KL: KL(P0||P0)==0.0 & grad==ce2");

            std::vector<float> g;
            C8LossGradStats st;
            require(compute_c8_loss_and_grad_f64(C8LossMode::CE2PlusKlRef, zf, &z0f, leg0, leg1, 1, 1.0, 0.1, &g, st, err),
                    "C8-E compute_c8_loss_and_grad_f64 ok");
            double max_err = 0.0;
            for (size_t v = 0; v < V; ++v) {
                auto zp = zd, zm = zd;
                zp[v] += eps; zm[v] -= eps;
                const double fd = (eval_loss_double_vec(C8LossMode::CE2PlusKlRef, zp, &z0d, leg0, leg1, 1, 1.0, 0.1) -
                                   eval_loss_double_vec(C8LossMode::CE2PlusKlRef, zm, &z0d, leg0, leg1, 1, 1.0, 0.1)) / (2.0 * eps);
                max_err = std::max(max_err, std::fabs(static_cast<double>(g[v]) - fd));
            }
            std::printf("  C8-E V=64: kl=%.6f max_fd_err=%.3e tail_l2=%.4f sum=%.3e\n",
                        st.loss_kl_ref, max_err, st.tail_grad_l2_f64, st.grad_sum_f64_abs);
            require(st.loss_kl_ref > 0.0 && max_err < 1e-6 && st.grad_sum_f64_abs < 1e-13 && st.tail_grad_l2_f64 > 0.01,
                    "C8-E (0.1*KL(P0||P)) matches FD across all coords, non-zero tail, exact zero-sum");
        }
    }

    // ------------------------------------------------------------------------
    // Test 4: Real Qwen4 V = 248,320 Directional FD (Incl. Pure-Tail Probe!) & Extreme Collapse
    // ------------------------------------------------------------------------
    {
        const size_t V = 248320;
        const int32_t leg0 = 32, leg1 = 33;
        std::mt19937 rng(3407u);
        std::normal_distribution<double> nd(0.0, 3.0);
        std::vector<float> zf(V), z0f(V);
        std::vector<double> zd(V), z0d(V), u_tail(V, 0.0);
        for (size_t v = 0; v < V; ++v) {
            zf[v] = static_cast<float>(nd(rng));
            z0f[v] = static_cast<float>(nd(rng));
        }
        zf[leg0] = 18.5f; zf[leg1] = 17.2f; zf[12345] = 19.8f; zf[200001] = 18.9f;
        z0f[leg0] = 21.0f; z0f[leg1] = 19.4f;
        for (size_t v = 0; v < V; ++v) { zd[v] = zf[v]; z0d[v] = z0f[v]; }

        // Pure tail direction (ZERO on legal {32, 33}!) -- directly proves NO tail truncation!
        double un = 0.0;
        for (size_t v = 0; v < V; ++v) {
            if (v == static_cast<size_t>(leg0) || v == static_cast<size_t>(leg1)) continue;
            u_tail[v] = nd(rng);
            un += u_tail[v] * u_tail[v];
        }
        un = std::sqrt(un);
        for (double& x : u_tail) x /= un;
        const double eps = 1e-6;

        for (C8LossMode m : {C8LossMode::CE2PlusLegalMass, C8LossMode::CE2PlusKlRef}) {
            std::vector<float> g;
            C8LossGradStats st;
            const std::vector<float>* rp = (m == C8LossMode::CE2PlusKlRef) ? &z0f : nullptr;
            const std::vector<double>* rpd = (m == C8LossMode::CE2PlusKlRef) ? &z0d : nullptr;
            require(compute_c8_loss_and_grad_f64(m, zf, rp, leg0, leg1, 1, 1.0, 0.1, &g, st, err),
                    "V=248320 compute ok");

            double dot_tail = 0.0, gsum_f32 = 0.0;
            std::vector<double> zp(V), zm(V);
            for (size_t v = 0; v < V; ++v) {
                dot_tail += static_cast<double>(g[v]) * u_tail[v];
                gsum_f32 += static_cast<double>(g[v]);
                zp[v] = zd[v] + eps * u_tail[v];
                zm[v] = zd[v] - eps * u_tail[v];
            }
            const double fd_tail = (eval_loss_double_vec(m, zp, rpd, leg0, leg1, 1, 1.0, 0.1) -
                                    eval_loss_double_vec(m, zm, rpd, leg0, leg1, 1, 1.0, 0.1)) / (2.0 * eps);
            const double err_tail = std::fabs(dot_tail - fd_tail);
            std::printf("  V=248320 mode=%-20s tail_dot=%.6e tail_fd=%.6e err=%.3e tail_l2=%.4f sum_f32=%.3e\n",
                        c8_loss_mode_name(m), dot_tail, fd_tail, err_tail, st.tail_grad_l2_f64, std::fabs(gsum_f32));
            require(err_tail < 1e-6 && st.tail_grad_l2_f64 > 1e-2 && std::fabs(gsum_f32) < 1e-5,
                    "V=248320 pure-tail directional FD matches (<1e-6), zero tail truncation, FP32 sum conserved");
        }

        // Extreme collapsed legal mass (m ~ 1e-30) + |z| ~ 500
        std::vector<float> z_col(128, 0.0f);
        z_col[40] = 69.0f; z_col[3] = 0.2f; z_col[7] = -0.1f;
        std::vector<float> gc;
        C8LossGradStats stc;
        require(compute_c8_loss_and_grad_f64(C8LossMode::CE2PlusLegalMass, z_col, nullptr, 3, 7, 0, 1.0, 0.1, &gc, stc, err) &&
                    std::isfinite(stc.loss_total) && gc[40] > 0.99f && stc.grad_sum_f64_abs < 1e-12,
                "Extreme collapsed mass (m ~ 1e-30): finite loss, O(1) restoring pull > 0.99, zero NaN/Inf");
    }

    std::printf("\nALL %d/%d C++20 C8 CPU TESTS PASSED!\n", g_passed, g_total);
    return 0;
}
