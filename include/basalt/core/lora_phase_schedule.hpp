// include/basalt/core/lora_phase_schedule.hpp - (C8) native phased LoRA mount schedule.
//
// Exact phase contract:
//   Strength vector (s_in, s_think, s_act) multiplies the regular LoRA delta (base alpha/r counted ONCE):
//     - C8-A (Base):       (0, 0, 0)
//     - C8-B / D / E:      (1, 1, 1)
//     - C8-C (Plan B):     (0, 0, 1)
//     - C8-F (Plan C):     (0, 0.25, 1)
//   Exact token-position partition:
//     - Prompt tokens [0 .. n_prompt - 2]                             -> Input  (s_in)
//     - Last prompt token (n_prompt - 1) and thinking tokens          -> Think  (s_think)
//     - Once </think> (248069) is naturally sampled at step p:
//       BEFORE feeding 248069 at close_pos = p + 1, switch to         -> Action (s_act)
//       and HOLD through </think>, any natural whitespace gap, the action token, until EOS / max_new.
//   Already-formed KV, GDN, and conv1d states are NEVER recomputed or rolled back.
//   Global LORA SCALE multiplies every phase scale so LORA SCALE 0 zeroes all phases bit-exact.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::core {

inline constexpr int32_t kQwen4ThinkOpenTokenId = 248068;
inline constexpr int32_t kQwen4ThinkCloseTokenId = 248069;

enum class LoraPhaseId : uint8_t {
    Input = 0,
    Think = 1,
    Action = 2,
};

inline const char* lora_phase_name(LoraPhaseId phase) noexcept {
    switch (phase) {
        case LoraPhaseId::Input:  return "input";
        case LoraPhaseId::Think:  return "think";
        case LoraPhaseId::Action: return "action";
        default:                  return "unknown";
    }
}

inline const char* lora_phase_name_u8(uint8_t v) noexcept {
    switch (v) {
        case 0:  return "input";
        case 1:  return "think";
        case 2:  return "action";
        default: return "none";
    }
}

struct LoraPhaseConfig {
    bool enabled = false;
    float s_in = 1.0f;
    float s_think = 1.0f;
    float s_act = 1.0f;
    int64_t n_prompt = 0;       // prompt token count (last prompt token is n_prompt - 1)
    int64_t close_pos = -1;     // position where </think> (248069) is fed (-1 until sampled or provided)
    int32_t close_think_token_id = kQwen4ThinkCloseTokenId;

    bool is_uniform_one() const noexcept {
        return !enabled || (s_in == 1.0f && s_think == 1.0f && s_act == 1.0f);
    }

    bool operator==(const LoraPhaseConfig& o) const noexcept {
        return enabled == o.enabled &&
               s_in == o.s_in &&
               s_think == o.s_think &&
               s_act == o.s_act &&
               n_prompt == o.n_prompt &&
               close_pos == o.close_pos &&
               close_think_token_id == o.close_think_token_id;
    }
    bool operator!=(const LoraPhaseConfig& o) const noexcept { return !(*this == o); }
};

inline LoraPhaseId phase_id_at_pos(const LoraPhaseConfig& cfg, int64_t pos) noexcept {
    if (!cfg.enabled) return LoraPhaseId::Action;
    if (cfg.close_pos >= 0 && pos >= cfg.close_pos) return LoraPhaseId::Action;
    if (pos < cfg.n_prompt - 1) return LoraPhaseId::Input;
    return LoraPhaseId::Think;
}

inline float phase_scale_at_pos(const LoraPhaseConfig& cfg, int64_t pos) noexcept {
    if (!cfg.enabled) return 1.0f;
    switch (phase_id_at_pos(cfg, pos)) {
        case LoraPhaseId::Input:  return cfg.s_in;
        case LoraPhaseId::Think:  return cfg.s_think;
        case LoraPhaseId::Action: return cfg.s_act;
    }
    return 1.0f;
}

// Effective per-row multiplier: global LORA SCALE * per-position phase scale.
// Guarantees LORA SCALE 0 -> bit-exact 0.0f across all phases and slots.
inline float effective_phase_row_scale(float global_runtime_scale, const LoraPhaseConfig& cfg, int64_t pos) noexcept {
    if (global_runtime_scale == 0.0f) return 0.0f;
    const float ps = phase_scale_at_pos(cfg, pos);
    if (ps == 0.0f) return 0.0f;
    return global_runtime_scale * ps;
}

// Transition hook called immediately when `sampled_token` is emitted after forward step `step_pos`
// (so `sampled_token` will be fed into the next forward pass at position `next_pos = step_pos + 1`).
// Idempotent: once `close_pos` is latched, stays latched in Action phase until slot release / reset.
inline bool note_sampled_token(LoraPhaseConfig& cfg, int32_t sampled_token, int64_t next_pos) noexcept {
    if (!cfg.enabled || cfg.close_pos >= 0) return false;
    if (sampled_token != cfg.close_think_token_id) return false;
    if (next_pos < cfg.n_prompt) return false;  // cannot close before first generated token
    cfg.close_pos = next_pos;
    return true;
}

// Parse "s_in,s_think,s_act" (strictly 3 finite non-negative floats, no trailing garbage).
inline bool parse_lora_phase_csv(std::string_view sv, LoraPhaseConfig& out, std::string& err) {
    out = LoraPhaseConfig{};
    if (sv.empty()) {
        err = "lora_phase: expected s_in,s_think,s_act";
        return false;
    }
    const size_t c1 = sv.find(',');
    if (c1 == std::string_view::npos) {
        err = "lora_phase: expected three comma-separated floats s_in,s_think,s_act";
        return false;
    }
    const size_t c2 = sv.find(',', c1 + 1);
    if (c2 == std::string_view::npos || sv.find(',', c2 + 1) != std::string_view::npos) {
        err = "lora_phase: expected exactly three comma-separated floats s_in,s_think,s_act";
        return false;
    }
    auto parse_one = [&](std::string_view part, float& dst) -> bool {
        if (part.empty()) return false;
        const std::string tmp(part);
        char* end = nullptr;
        const float v = std::strtof(tmp.c_str(), &end);
        if (end != tmp.c_str() + tmp.size() || !std::isfinite(v) || v < 0.0f) return false;
        dst = (v == 0.0f) ? 0.0f : v;
        return true;
    };
    float v_in = 0.0f, v_think = 0.0f, v_act = 0.0f;
    if (!parse_one(sv.substr(0, c1), v_in) ||
        !parse_one(sv.substr(c1 + 1, c2 - c1 - 1), v_think) ||
        !parse_one(sv.substr(c2 + 1), v_act)) {
        err = "lora_phase: each strength must be a finite float >= 0";
        return false;
    }
    out.enabled = true;
    out.s_in = v_in;
    out.s_think = v_think;
    out.s_act = v_act;
    out.close_pos = -1;
    out.close_think_token_id = kQwen4ThinkCloseTokenId;
    return true;
}

// Canonical mount schedule string included in CacheScope so phased and unphased / differently-phased
// KV/GDN/prefix states NEVER alias each other.
inline std::string canonical_mount_schedule_id(const LoraPhaseConfig& cfg) {
    if (!cfg.enabled) return "";
    char buf[96];
    std::snprintf(buf, sizeof buf, "phase:%.6g,%.6g,%.6g",
                  static_cast<double>(cfg.s_in),
                  static_cast<double>(cfg.s_think),
                  static_cast<double>(cfg.s_act));
    return std::string(buf);
}

// Strict request-time validation (off-by-one and out-of-range guard).
// `effective_prefix_len` is `n` for free generation, or `first_pos + 1` for score=/raw_logits= replay.
// When `close_pos >= 0` and `ids != nullptr`, verifies `ids[close_pos] == close_think_token_id`
// (unless `require_close_token_match` is explicitly false).
inline bool validate_phase_config_for_request(LoraPhaseConfig& cfg,
                                              int64_t effective_prefix_len,
                                              bool explicit_n_prompt,
                                              int64_t raw_n_prompt,
                                              bool explicit_close_pos,
                                              int64_t raw_close_pos,
                                              const int64_t* ids,
                                              int64_t total_ids_len,
                                              std::string& err,
                                              bool require_close_token_match = true) {
    if (!cfg.enabled) {
        if (explicit_n_prompt || explicit_close_pos) {
            err = "lora_n_prompt / lora_close_pos require lora_phase=s_in,s_think,s_act";
            return false;
        }
        return true;
    }
    if (effective_prefix_len < 1) {
        err = "lora_phase: empty prompt";
        return false;
    }
    if (explicit_n_prompt) {
        if (raw_n_prompt < 1 || raw_n_prompt > effective_prefix_len) {
            err = "lora_n_prompt out of range [1, effective_prefix_len]";
            return false;
        }
        cfg.n_prompt = raw_n_prompt;
    } else {
        cfg.n_prompt = effective_prefix_len;
    }
    if (explicit_close_pos) {
        if (raw_close_pos < -1) {
            err = "lora_close_pos must be >= -1";
            return false;
        }
        if (raw_close_pos >= 0) {
            if (raw_close_pos < cfg.n_prompt || raw_close_pos >= effective_prefix_len) {
                err = "lora_close_pos out of range [lora_n_prompt, effective_prefix_len - 1]";
                return false;
            }
            if (require_close_token_match && ids != nullptr) {
                if (raw_close_pos >= total_ids_len || ids[raw_close_pos] != cfg.close_think_token_id) {
                    err = "lora_close_pos token mismatch (expected </think> token id 248069 at lora_close_pos)";
                    return false;
                }
            }
        }
        cfg.close_pos = raw_close_pos;
    } else {
        cfg.close_pos = -1;
    }
    return true;
}

// Compute sorted, deduplicated prefill stop boundaries in (start_pos, end_pos] so no single
// batched Prefill call ever straddles a phase boundary (Input->Think at n_prompt-1 or Think->Action at close_pos).
inline std::vector<int64_t> merge_phase_prefill_boundaries(int64_t start_pos,
                                                           int64_t end_pos,
                                                           const std::vector<int64_t>& base_stops,
                                                           const LoraPhaseConfig& cfg) {
    std::vector<int64_t> stops;
    stops.reserve(base_stops.size() + 3);
    for (int64_t s : base_stops) {
        if (s > start_pos && s <= end_pos) stops.push_back(s);
    }
    if (cfg.enabled) {
        const int64_t think_start = cfg.n_prompt - 1;
        if (think_start > start_pos && think_start < end_pos) stops.push_back(think_start);
        if (cfg.close_pos > start_pos && cfg.close_pos < end_pos) stops.push_back(cfg.close_pos);
    }
    if (end_pos > start_pos) stops.push_back(end_pos);
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    return stops;
}

// Bitwise float <-> uint32 helpers for GPU telemetry storage (strictly portable C++20).
inline uint32_t float_to_u32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

inline float u32_bits_to_float(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof v);
    return v;
}

}  // namespace basalt::core
