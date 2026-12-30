// tests/program/c8_phased_serve_test.cpp - (C8) native phased LoRA serve unit tests (CPU only).
#include "basalt/core/lora_cache_scope.hpp"
#include "basalt/core/lora_phase_schedule.hpp"
#if __has_include("lora.hpp")
#  include "lora.hpp"
#  define C8_HAS_PROGRAM_SERVE_LORA_HPP 1
#else
#  define C8_HAS_PROGRAM_SERVE_LORA_HPP 0
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

struct MockSession {
    int pinned_slot = -1;
    uint64_t pinned_gen = 0;
    std::string pinned_npc;
    basalt::core::LoraPhaseConfig slot_phase[4]{};

    bool pin_slot_lora(int sid, uint64_t gen, const std::string& npc, std::string&) {
        pinned_slot = sid;
        pinned_gen = gen;
        pinned_npc = npc;
        if (sid >= 0 && sid < 4) slot_phase[sid] = {};
        return true;
    }
    bool set_lora(uint64_t gen, std::string&) {
        pinned_gen = gen;
        return true;
    }
    bool set_slot_lora_phase(int sid, const basalt::core::LoraPhaseConfig& cfg, std::string&) {
        if (sid >= 0 && sid < 4) slot_phase[sid] = cfg;
        return true;
    }
    void note_slot_lora_close_think(int sid, int64_t close_pos) {
        if (sid >= 0 && sid < 4 && slot_phase[sid].enabled && slot_phase[sid].close_pos < 0 &&
            close_pos >= slot_phase[sid].n_prompt) {
            slot_phase[sid].close_pos = close_pos;
        }
    }
    void unpin_slot_lora(int sid) {
        if (sid >= 0 && sid < 4) slot_phase[sid] = {};
    }
};

struct MockCache {
    std::string base_model_sha256 = "70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6";
    basalt::core::CacheScope selected_scope{};
    void select_cache_scope(const basalt::core::CacheScope& sc) { selected_scope = sc; }
};

void test_parse_and_validation() {
    using namespace basalt::core;
    LoraPhaseConfig cfg{};
    std::string err;

    // Valid C8-A, C8-B, C8-C, C8-F schedules
    check(parse_lora_phase_csv("0,0,0", cfg, err) && cfg.enabled && cfg.s_in == 0.0f && cfg.s_think == 0.0f && cfg.s_act == 0.0f,
          "parse C8-A (0,0,0)");
    check(parse_lora_phase_csv("1,1,1", cfg, err) && cfg.enabled && cfg.is_uniform_one(),
          "parse C8-B (1,1,1) uniform");
    check(parse_lora_phase_csv("0,0,1", cfg, err) && cfg.enabled && cfg.s_in == 0.0f && cfg.s_think == 0.0f && cfg.s_act == 1.0f,
          "parse C8-C (0,0,1)");
    check(parse_lora_phase_csv("0,0.25,1", cfg, err) && cfg.enabled && cfg.s_in == 0.0f && cfg.s_think == 0.25f && cfg.s_act == 1.0f,
          "parse C8-F (0,0.25,1)");

    // Invalid CSV counterexamples
    check(!parse_lora_phase_csv("", cfg, err), "reject empty csv");
    check(!parse_lora_phase_csv("0,1", cfg, err), "reject 2 values");
    check(!parse_lora_phase_csv("0,0.25,1,1", cfg, err), "reject 4 values");
    check(!parse_lora_phase_csv("-0.25,0,1", cfg, err), "reject negative scale");
    check(!parse_lora_phase_csv("0,nan,1", cfg, err), "reject NaN");
    check(!parse_lora_phase_csv("0,inf,1", cfg, err), "reject Inf");
    check(!parse_lora_phase_csv("0,0.25,1x", cfg, err), "reject trailing junk");

    // Off-by-one and token mismatch rejection on score replay
    // Prompt len = 5 (idx 0..4, idx 4 = <think>=248068), thinking idx 5..7, </think>=248069 at idx 8,
    // whitespace gap at idx 9, decision_pos = 9 (eff_prefix_len = 10), dummy target at idx 10.
    std::vector<int64_t> ids = {10, 11, 12, 13, 248068, 100, 101, 102, 248069, 198, 32};

    // Valid: n_prompt=5, close_pos=8, decision_pos=9 -> eff_prefix_len=10
    check(parse_lora_phase_csv("0,0.25,1", cfg, err), "reparse C8-F");
    check(validate_phase_config_for_request(cfg, 10, true, 5, true, 8, ids.data(), (int64_t) ids.size(), err),
          "accept exact valid score replay (n_prompt=5, close_pos=8, decision_pos=9)");
    check(cfg.n_prompt == 5 && cfg.close_pos == 8, "validated fields match");

    // Valid with gap=0: decision_pos == close_pos == 8 -> eff_prefix_len = 9
    check(parse_lora_phase_csv("0,0,1", cfg, err), "reparse C8-C");
    check(validate_phase_config_for_request(cfg, 9, true, 5, true, 8, ids.data(), (int64_t) ids.size(), err),
          "accept exact valid score replay with zero gap (close_pos == decision_pos)");

    // Off-by-one: close_pos = 7 (token 102 != 248069)
    check(parse_lora_phase_csv("0,0,1", cfg, err), "reparse for off-by-one -1");
    check(!validate_phase_config_for_request(cfg, 10, true, 5, true, 7, ids.data(), (int64_t) ids.size(), err),
          "reject close_pos - 1 token mismatch");

    // Off-by-one: close_pos = 9 (token 198 != 248069)
    check(parse_lora_phase_csv("0,0,1", cfg, err), "reparse for off-by-one +1");
    check(!validate_phase_config_for_request(cfg, 10, true, 5, true, 9, ids.data(), (int64_t) ids.size(), err),
          "reject close_pos + 1 token mismatch");

    // Off-by-one: close_pos = 4 (< n_prompt)
    check(parse_lora_phase_csv("0,0,1", cfg, err), "reparse for close_pos < n_prompt");
    check(!validate_phase_config_for_request(cfg, 10, true, 5, true, 4, ids.data(), (int64_t) ids.size(), err),
          "reject close_pos < n_prompt");

    // Off-by-one: close_pos = 10 (== eff_prefix_len, past decision_pos)
    check(parse_lora_phase_csv("0,0,1", cfg, err), "reparse for close_pos >= eff_prefix_len");
    check(!validate_phase_config_for_request(cfg, 10, true, 5, true, 10, ids.data(), (int64_t) ids.size(), err),
          "reject close_pos >= eff_prefix_len");

    // Omitted lora_n_prompt when lora_close_pos is given -> must fail closed
    check(parse_lora_phase_csv("0,0,1", cfg, err), "reparse for omitted n_prompt");
    check(!validate_phase_config_for_request(cfg, 10, false, 0, true, 8, ids.data(), (int64_t) ids.size(), err),
          "reject lora_close_pos when lora_n_prompt omitted");

    // lora_n_prompt without lora_phase -> must fail closed
    cfg = {};
    check(!validate_phase_config_for_request(cfg, 10, true, 5, false, -1, ids.data(), (int64_t) ids.size(), err),
          "reject lora_n_prompt without lora_phase");
}

void test_exact_phase_transitions_and_edge_cases() {
    using namespace basalt::core;
    std::string err;

    // 1. C8-C (0, 0, 1) normal trajectory: n_prompt = 5, thinking tokens at pos 5,6,7; pos 7 samples </think>
    LoraPhaseConfig c8c{};
    check(parse_lora_phase_csv("0,0,1", c8c, err), "parse C8-C");
    c8c.n_prompt = 5;

    // Prompt tokens 0..3 -> Input (0.0)
    for (int64_t pos = 0; pos <= 3; ++pos) {
        check(phase_id_at_pos(c8c, pos) == LoraPhaseId::Input, "C8-C prompt[0..n-2] is Input");
        check(phase_scale_at_pos(c8c, pos) == 0.0f, "C8-C Input scale is 0.0");
    }
    // Last prompt token pos=4 (<think>) -> Think (0.0)
    check(phase_id_at_pos(c8c, 4) == LoraPhaseId::Think, "C8-C pos=n_prompt-1 is Think");
    check(phase_scale_at_pos(c8c, 4) == 0.0f, "C8-C Think scale is 0.0");

    // Thinking tokens 5, 6, 7 sampled -> non-close tokens keep close_pos == -1
    check(!note_sampled_token(c8c, 100, 5), "non-close token at next_pos=5 does not close");
    check(!note_sampled_token(c8c, 101, 6), "non-close token at next_pos=6 does not close");
    check(!note_sampled_token(c8c, 102, 7), "non-close token at next_pos=7 does not close");
    check(c8c.close_pos == -1 && phase_id_at_pos(c8c, 7) == LoraPhaseId::Think, "still Think before </think>");

    // Step 7 samples </think> (248069) -> next_pos = 8 -> switches BEFORE feeding 248069 at pos 8!
    check(note_sampled_token(c8c, kQwen4ThinkCloseTokenId, 8), "sampling </think> switches immediately");
    check(c8c.close_pos == 8, "close_pos latched to 8");
    // Feeding </think> at pos 8, gap token at pos 9, decision at pos 10 -> ALL Action (1.0)
    for (int64_t pos = 8; pos <= 12; ++pos) {
        check(phase_id_at_pos(c8c, pos) == LoraPhaseId::Action, "C8-C pos>=close_pos is Action");
        check(phase_scale_at_pos(c8c, pos) == 1.0f, "C8-C Action scale is 1.0");
    }
    // Idempotence: second </think> later does NOT move close_pos
    check(!note_sampled_token(c8c, kQwen4ThinkCloseTokenId, 11), "second </think> is ignored (latched)");
    check(c8c.close_pos == 8, "close_pos remains 8");

    // 2. C8-F (0, 0.25, 1) exact scales
    LoraPhaseConfig c8f{};
    check(parse_lora_phase_csv("0,0.25,1", c8f, err), "parse C8-F");
    c8f.n_prompt = 5;
    check(phase_scale_at_pos(c8f, 3) == 0.0f, "C8-F pos=n_prompt-2 is 0.0");
    check(phase_scale_at_pos(c8f, 4) == 0.25f, "C8-F pos=n_prompt-1 is 0.25");
    check(phase_scale_at_pos(c8f, 7) == 0.25f, "C8-F thinking token is 0.25");
    check(note_sampled_token(c8f, kQwen4ThinkCloseTokenId, 8), "C8-F closes at pos=8");
    check(phase_scale_at_pos(c8f, 8) == 1.0f, "C8-F </think> at pos=8 is 1.0");
    check(phase_scale_at_pos(c8f, 9) == 1.0f, "C8-F gap/decision pos=9 is 1.0");

    // 3. Empty-think: last prompt token (pos=4) immediately samples 248069 -> next_pos = 5 = n_prompt
    LoraPhaseConfig empty_th = c8f;
    empty_th.close_pos = -1;
    check(phase_id_at_pos(empty_th, 4) == LoraPhaseId::Think && phase_scale_at_pos(empty_th, 4) == 0.25f,
          "empty-think pos=n_prompt-1 runs at s_think");
    check(note_sampled_token(empty_th, kQwen4ThinkCloseTokenId, 5), "empty-think closes at next_pos=n_prompt");
    check(phase_id_at_pos(empty_th, 5) == LoraPhaseId::Action && phase_scale_at_pos(empty_th, 5) == 1.0f,
          "empty-think feeds </think> at pos=n_prompt with s_act=1.0");

    // 4. Unclosed truncation (4096 thinking tokens without </think>)
    LoraPhaseConfig unclosed{};
    check(parse_lora_phase_csv("0,0,1", unclosed, err), "parse C8-C unclosed");
    unclosed.n_prompt = 165;
    for (int64_t step = 164; step < 165 + 4096; ++step) {
        check(!note_sampled_token(unclosed, 999, step + 1), "unclosed never triggers close");
        check(phase_scale_at_pos(unclosed, step) == 0.0f, "unclosed C8-C stays strictly 0.0f");
    }
    check(unclosed.close_pos == -1, "unclosed close_pos stays -1");

    // 5. Global LORA SCALE 0 override across all phases
    check(effective_phase_row_scale(0.0f, c8c, 8) == 0.0f, "LORA SCALE 0 zeroes C8-C Action");
    check(effective_phase_row_scale(0.0f, c8f, 4) == 0.0f, "LORA SCALE 0 zeroes C8-F Think");
    check(effective_phase_row_scale(0.0f, c8f, 8) == 0.0f, "LORA SCALE 0 zeroes C8-F Action");
    check(std::fabs(effective_phase_row_scale(2.0f, c8f, 4) - 0.5f) < 1e-7f, "LORA SCALE 2 multiplies C8-F Think 0.25 -> 0.5");
}

void test_prefill_boundary_splitting() {
    using namespace basalt::core;
    LoraPhaseConfig cfg{};
    std::string err;
    check(parse_lora_phase_csv("0,0.25,1", cfg, err), "parse C8-F for prefill split");
    cfg.n_prompt = 165;
    cfg.close_pos = 420;
    const int64_t decision_pos = 422;
    const std::vector<int64_t> stops = merge_phase_prefill_boundaries(0, decision_pos, {-1, 80, -1, -1}, cfg);
    // Expected stops: 80, 164 (n_prompt-1), 420 (close_pos), 422 (decision_pos)
    check(stops.size() == 4 && stops[0] == 80 && stops[1] == 164 && stops[2] == 420 && stops[3] == 422,
          "prefill stops include n_prompt-1 and close_pos sorted");
    int64_t cur = 0;
    for (int64_t to : stops) {
        const auto ph_first = phase_id_at_pos(cfg, cur);
        const auto ph_last = phase_id_at_pos(cfg, to - 1);
        check(ph_first == ph_last, "no prefill span straddles a phase boundary");
        cur = to;
    }
}

void test_concurrent_mixed_phase_isolation_and_reset() {
    using namespace basalt::core;
    std::string err;

    // Two slots in the SAME physical batch:
    // Slot 0: alpha_c6 (gen=1), C8-C (0,0,1), currently in Think (pos=180, close_pos=-1 -> scale=0.0)
    // Slot 1: beta_c6  (gen=2), C8-C (0,0,1), currently in Action (pos=205, close_pos=204 -> scale=1.0)
    LoraPhaseConfig s0{}, s1{};
    check(parse_lora_phase_csv("0,0,1", s0, err), "s0 C8-C");
    check(parse_lora_phase_csv("0,0,1", s1, err), "s1 C8-C");
    s0.n_prompt = 165;
    s1.n_prompt = 165;
    check(note_sampled_token(s1, kQwen4ThinkCloseTokenId, 204), "s1 closes at 204");

    // Verify Slot 1 closing does NOT affect Slot 0
    check(s0.close_pos == -1 && phase_scale_at_pos(s0, 180) == 0.0f, "s0 unaffected by s1 closing");
    check(s1.close_pos == 204 && phase_scale_at_pos(s1, 205) == 1.0f, "s1 in Action scale=1.0");

    // Build trace event for Case 1: s0=Think(0.0), s1=Action(1.0)
    LoraBatchTraceEvent ev1;
    ev1.batch_id = 1;
    ev1.step_seq = 1;
    ev1.stage_ok = true;
    ev1.decode_ok = true;
    ev1.cuda_synced = true;
    ev1.slot_bindings.push_back(LoraTraceSlotBinding{
        0, 1, 1, 1, 0, "alpha_c6", "aaa", "gguf_interleaved_native", "npc0", 0, 1, true, false, 0, 0,
        lora_phase_name(phase_id_at_pos(s0, 180)), phase_scale_at_pos(s0, 180), 0.0f, "think", 180
    });
    ev1.slot_bindings.push_back(LoraTraceSlotBinding{
        1, 2, 2, 1, 2, "beta_c6", "bbb", "gguf_interleaved_native", "npc1", 1, 1, true, false, 12, 0,
        lora_phase_name(phase_id_at_pos(s1, 205)), phase_scale_at_pos(s1, 205), 1.0f, "action", 205
    });
    ev1.row_slots = {0, 1};
    ev1.row_adapters = {1, 2};
    ev1.row_generations = {1, 2};
    ev1.finalize_counts();
    check(ev1.distinct_non_base_adapters == 2, "Case 1: 2 distinct non-base adapters in physical batch");
    check(ev1.distinct_nonzero_scale_non_base_adapters == 1, "Case 1: only 1 nonzero scale (s0 is 0.0 in Think)");
    check(ev1.distinct_action_phase_non_base_adapters == 1, "Case 1: only 1 action-phase non-base adapter");

    // Case 2: C8-F s0=Think(0.25), s1=Action(1.0)
    LoraPhaseConfig f0{}, f1{};
    check(parse_lora_phase_csv("0,0.25,1", f0, err), "f0 C8-F");
    check(parse_lora_phase_csv("0,0.25,1", f1, err), "f1 C8-F");
    f0.n_prompt = 165;
    f1.n_prompt = 165;
    check(note_sampled_token(f1, kQwen4ThinkCloseTokenId, 204), "f1 closes at 204");
    LoraBatchTraceEvent ev2 = ev1;
    ev2.slot_bindings[0].staged_slot_scale = phase_scale_at_pos(f0, 180);
    ev2.slot_bindings[0].gpu_confirmed_slot_scale = 0.25f;
    ev2.slot_bindings[0].gpu_confirmed_generation_id = 1;
    ev2.slot_bindings[0].ordinary_row_ops = 12;
    ev2.finalize_counts();
    check(ev2.distinct_non_base_adapters == 2, "Case 2 (C8-F): 2 distinct non-base adapters");
    check(ev2.distinct_nonzero_scale_non_base_adapters == 2, "Case 2 (C8-F): 2 nonzero scale (0.25 & 1.0)");
    check(ev2.distinct_action_phase_non_base_adapters == 1, "Case 2 (C8-F): 1 action-phase (f0 still Think)");

    // Case 3: Both s0 and s1 in Action(1.0)
    check(note_sampled_token(s0, kQwen4ThinkCloseTokenId, 181), "s0 closes at 181");
    LoraBatchTraceEvent ev3 = ev1;
    ev3.slot_bindings[0].lora_phase_name = lora_phase_name(phase_id_at_pos(s0, 181));
    ev3.slot_bindings[0].staged_slot_scale = phase_scale_at_pos(s0, 181);
    ev3.slot_bindings[0].gpu_confirmed_slot_scale = 1.0f;
    ev3.slot_bindings[0].gpu_confirmed_phase = "action";
    ev3.slot_bindings[0].gpu_confirmed_generation_id = 1;
    ev3.slot_bindings[0].ordinary_row_ops = 12;
    ev3.finalize_counts();
    check(ev3.distinct_action_phase_non_base_adapters == 2, "Case 3: 2 distinct action-phase non-base adapters");
    const std::string j = ev3.to_json();
    check(j.find("\"distinct_action_phase_non_base_adapters\":2") != std::string::npos, "JSON has action-phase count");
    check(j.find("\"distinct_nonzero_scale_non_base_adapters\":2") != std::string::npos, "JSON has nonzero-scale count");
    check(j.find("\"gpu_confirmed_phase\":\"action\"") != std::string::npos, "JSON has gpu_confirmed_phase");
    check(j.find("\"staged_slot_scale\":1") != std::string::npos, "JSON has staged_slot_scale");

    // Cancel / slot-reuse reset: zero residual phase state!
    MockSession sess;
    MockCache cache;
#if C8_HAS_PROGRAM_SERVE_LORA_HPP
    check(basalt::program::serve::runtime_lora::bind_request(sess, cache, 1, err, 0, 1, "npc0", canonical_mount_schedule_id(s0)),
          "bind_request slot 0 with schedule");
    check(cache.selected_scope.mount_schedule_id == "phase:0,0,1", "CacheScope carries mount_schedule_id");
#else
    (void) cache;
    check(sess.pin_slot_lora(0, 1, "npc0", err), "pin_slot_lora slot 0");
    check(canonical_mount_schedule_id(s0) == "phase:0,0,1", "canonical_mount_schedule_id is phase:0,0,1");
#endif
    check(sess.set_slot_lora_phase(0, s0, err), "set_slot_lora_phase slot 0");
    check(sess.slot_phase[0].close_pos == 181, "slot 0 was in Action");
    // Cancel -> unpin resets phase completely
    sess.unpin_slot_lora(0);
    check(!sess.slot_phase[0].enabled && sess.slot_phase[0].close_pos == -1, "unpin clears phase state completely");
    // Reuse slot 0 with fresh C8-C request -> starts in Input/Think, NEVER inherits old close_pos=181!
    LoraPhaseConfig fresh{};
    check(parse_lora_phase_csv("0,0,1", fresh, err), "parse fresh C8-C");
    fresh.n_prompt = 165;
    check(sess.set_slot_lora_phase(0, fresh, err), "rebind fresh C8-C on slot 0");
    check(sess.slot_phase[0].close_pos == -1 && phase_scale_at_pos(sess.slot_phase[0], 190) == 0.0f,
          "reused slot 0 starts fresh in Think (zero residual Action state)");
}

void test_six_tuple_cache_isolation() {
    using namespace basalt::core;
    CacheScope sc_full{"base_sha", 1, 1, "npc_a", ""};
    CacheScope sc_c8c{"base_sha", 1, 1, "npc_a", "phase:0,0,1"};
    CacheScope sc_c8f{"base_sha", 1, 1, "npc_a", "phase:0,0.25,1"};
    check(sc_full != sc_c8c && sc_c8c != sc_c8f && sc_full != sc_c8f, "distinct mount_schedule_id => distinct CacheScope");
    check(!can_copy_slot_cells(sc_full, sc_c8c), "cannot copy slot cells across mount schedules");
    check(slot_requires_full_reset(sc_c8c, sc_c8f), "changing mount schedule forces full slot reset");
    const auto k1 = CacheIsolationKey::from_scope(12345ull, sc_c8c);
    const auto k2 = CacheIsolationKey::from_scope(12345ull, sc_c8f);
    check(k1 != k2, "6-tuple CacheIsolationKey separates mount schedules");
    check(CacheIsolationKeyHash{}(k1) != CacheIsolationKeyHash{}(k2), "6-tuple hash differs across schedules");
}

}  // namespace

int main() {
    test_parse_and_validation();
    test_exact_phase_transitions_and_edge_cases();
    test_prefill_boundary_splitting();
    test_concurrent_mixed_phase_isolation_and_reset();
    test_six_tuple_cache_isolation();
    if (g_failed != 0) {
        std::fprintf(stderr, "c8_phased_serve_test: %d FAILED\n", g_failed);
        return 1;
    }
    std::printf("c8_phased_serve_test: ALL PASSED\n");
    return 0;
}
