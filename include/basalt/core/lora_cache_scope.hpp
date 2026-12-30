// include/basalt/core/lora_cache_scope.hpp - Layering-safe L3 concurrency scope, 5-tuple cache isolation,
// unload policies, post-decode GPU execution telemetry, and L5 [LORA_BATCH_TRACE] JSONL sink.
// Shared code (core, serve) uses ONLY this header -- never model-private headers.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace basalt::core {

enum class LoraUnloadPolicy : uint8_t {
    // New requests immediately fail with "ERR adapter_unloaded".
    // Already-pinned in-flight slots finish cleanly on their pinned immutable snapshot.
    DrainPinned = 0,
    // New requests AND already-pinned in-flight slots immediately fail on next step with
    // "ERR adapter_unloaded" (NEVER silently falls back to BASE or swaps weights mid-generation).
    AbortPinned = 1,
};

// Scope tuple carried by every live slot (BSlot), SoloBook, SlotHeld, SavedConversation, and drafter state.
// Isolates: base checkpoint digest, adapter identity, monotonic version generation, and private NPC scope.
struct CacheScope {
    std::string base_sha256;
    uint32_t adapter_id = 0;           // 0 = BASE
    uint64_t generation_id = 0;        // 0 = BASE; strictly monotonic bank handle across every load & reload
    std::string npc_private_scope_id;  // Isolates distinct NPCs even when sharing identical (adapter_id, generation_id)
    std::string mount_schedule_id;     // (C8): isolates phased mount schedules (e.g. "phase:0,0,1")

    bool is_base() const noexcept { return generation_id == 0; }

    bool operator==(const CacheScope& o) const noexcept {
        return adapter_id == o.adapter_id &&
               generation_id == o.generation_id &&
               base_sha256 == o.base_sha256 &&
               npc_private_scope_id == o.npc_private_scope_id &&
               mount_schedule_id == o.mount_schedule_id;
    }
    bool operator!=(const CacheScope& o) const noexcept { return !(*this == o); }
};

// Full 6-tuple cache lookup key: (prompt_hash, base_sha256, adapter_id, generation_id, npc_private_scope_id, mount_schedule_id).
struct CacheIsolationKey {
    uint64_t prompt_hash = 0;
    std::string base_sha256;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;
    std::string npc_private_scope_id;
    std::string mount_schedule_id;

    static CacheIsolationKey from_scope(uint64_t prompt_hash_v, const CacheScope& s) {
        return CacheIsolationKey{prompt_hash_v, s.base_sha256, s.adapter_id, s.generation_id,
                                 s.npc_private_scope_id, s.mount_schedule_id};
    }

    bool operator==(const CacheIsolationKey& o) const noexcept {
        return prompt_hash == o.prompt_hash &&
               adapter_id == o.adapter_id &&
               generation_id == o.generation_id &&
               base_sha256 == o.base_sha256 &&
               npc_private_scope_id == o.npc_private_scope_id &&
               mount_schedule_id == o.mount_schedule_id;
    }
    bool operator!=(const CacheIsolationKey& o) const noexcept { return !(*this == o); }
};

struct CacheIsolationKeyHash {
    std::size_t operator()(const CacheIsolationKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = 0xcbf29ce484222325ull;
        h = mix(h, k.prompt_hash);
        h = mix(h, static_cast<uint64_t>(std::hash<std::string>{}(k.base_sha256)));
        h = mix(h, static_cast<uint64_t>(k.adapter_id));
        h = mix(h, k.generation_id);
        h = mix(h, static_cast<uint64_t>(std::hash<std::string>{}(k.npc_private_scope_id)));
        h = mix(h, static_cast<uint64_t>(std::hash<std::string>{}(k.mount_schedule_id)));
        return static_cast<std::size_t>(h);
    }
};

// Deterministic FNV-1a prompt hash over token IDs (never logs prompt content).
inline uint64_t hash_prompt_tokens(const int32_t* ids, size_t n) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(ids[i]);
        h ^= static_cast<uint64_t>(v & 0xffu);
        h *= 1099511628211ull;
        h ^= static_cast<uint64_t>((v >> 8) & 0xffu);
        h *= 1099511628211ull;
        h ^= static_cast<uint64_t>((v >> 16) & 0xffu);
        h *= 1099511628211ull;
        h ^= static_cast<uint64_t>((v >> 24) & 0xffu);
        h *= 1099511628211ull;
    }
    return h;
}

// Strict isolation predicates enforced across PMATCH, slot_copy_cells, slot reuse, and drafters.
inline bool can_copy_slot_cells(const CacheScope& src, const CacheScope& dst) noexcept {
    return src == dst;
}

inline bool slot_requires_full_reset(const CacheScope& prev_slot_scope, const CacheScope& next_req_scope) noexcept {
    return prev_slot_scope != next_req_scope;
}

inline bool draft_vocab_scope_compatible(const CacheScope& active_draft_scope, const CacheScope& req_scope) noexcept {
    return active_draft_scope == req_scope;
}

// Provenance & runtime identity summary for one loaded immutable LoRA generation.
// Separates bank_generation_id (runtime monotonic handle) from published_generation_id (R2 provenance version).
struct LoraGenerationInfo {
    uint32_t adapter_id = 0;
    uint64_t bank_generation_id = 0;
    uint64_t published_generation_id = 0;
    std::string adapter_name = "BASE";
    std::string content_sha256;
    std::string training_origin;
    std::string effective_gdn_channel_order;
    bool has_ordinary = false;
    bool has_routed = false;
};

// Post-decode GPU-confirmed execution readback for a single physical batch / solo window (0005).
// Populated strictly AFTER decode_batch()/decode_window() completes and CUDA stream synchronizes.
struct LoraBatchExecSnapshot {
    struct SlotExecInfo {
        int32_t slot_id = -1;
        uint32_t adapter_id = 0;
        uint64_t bank_generation_id = 0;
        uint64_t published_generation_id = 0;
        uint64_t gpu_confirmed_generation_id = 0;
        std::string adapter_name = "BASE";
        std::string content_sha256;
        std::string effective_gdn_channel_order;
        std::string npc_session_id;
        int32_t row_offset = 0;
        int32_t row_count = 0;
        bool has_ordinary = false;
        bool has_routed = false;
        uint32_t ordinary_row_ops = 0;
        uint32_t routed_entry_ops = 0;
        // (C8): per-slot phased mount telemetry (staged vs GPU-confirmed).
        std::string lora_phase_name = "action";
        float staged_slot_scale = 1.0f;
        float gpu_confirmed_slot_scale = 0.0f;
        std::string gpu_confirmed_phase = "none";
        int64_t last_row_pos = -1;
    };

    bool valid = false;
    bool stage_ok = false;
    bool cuda_synced = false;
    bool fallback_occurred = false;
    int32_t valid_rows = 0;
    int32_t padding_rows = 0;
    int32_t padded_T = 0;
    uint64_t bind_seq_before = 0;
    uint64_t bind_seq_after = 0;
    uint32_t ordinary_kernel_launches = 0;
    uint32_t ordinary_nonzero_row_ops = 0;
    uint32_t routed_kernel_launches = 0;
    uint32_t routed_nonzero_entry_ops = 0;
    uint32_t gpu_revoked_traps = 0;
    std::vector<SlotExecInfo> slots;
};

// L5-spec [LORA_BATCH_TRACE] sanitized physical-batch telemetry event.
// Contains ZERO prompt text, ZERO token IDs, ZERO thinking content, and ZERO secrets.
struct LoraTraceSlotBinding {
    int32_t slot_id = -1;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;            // bank_generation_id (monotonic runtime handle)
    uint64_t published_generation_id = 0;  // R2 provenance generation_id (separate from runtime handle)
    uint64_t gpu_confirmed_generation_id = 0;
    std::string adapter_name = "BASE";
    std::string content_sha256;
    std::string effective_gdn_channel_order;
    std::string npc_session_id;
    int32_t row_offset = 0;
    int32_t row_count = 0;
    bool has_ordinary = false;
    bool has_routed = false;
    uint32_t ordinary_row_ops = 0;
    uint32_t routed_entry_ops = 0;
    // (C8): per-slot phased mount telemetry (staged vs GPU-confirmed).
    std::string lora_phase_name = "action";
    float staged_slot_scale = 1.0f;
    float gpu_confirmed_slot_scale = 0.0f;
    std::string gpu_confirmed_phase = "none";
    int64_t last_row_pos = -1;
};

struct LoraBatchTraceEvent {
    std::string phase = "executed";  // "scheduled" (intent) or "executed" (post-decode GPU-confirmed)
    uint64_t batch_id = 0;
    uint64_t step_seq = 0;
    int32_t row_count = 0;
    int32_t valid_rows = 0;
    int32_t padding_rows = 0;
    int32_t padded_T = 0;
    int32_t distinct_adapters = 0;
    int32_t distinct_non_base_adapters = 0;
    int32_t distinct_nonzero_scale_non_base_adapters = 0;
    int32_t distinct_action_phase_non_base_adapters = 0;
    std::string forward_call = "decode_batch";
    bool stage_ok = false;
    bool decode_ok = false;
    bool cuda_synced = false;
    bool fallback_occurred = false;
    uint64_t bind_seq_before = 0;
    uint64_t bind_seq_after = 0;
    bool global_mutable_weight_swapped = false;
    double elapsed_ms = 0.0;
    uint32_t ordinary_kernel_launches = 0;
    uint32_t ordinary_nonzero_row_ops = 0;
    uint32_t routed_kernel_launches = 0;
    uint32_t routed_nonzero_entry_ops = 0;
    uint32_t gpu_revoked_traps = 0;
    std::vector<LoraTraceSlotBinding> slot_bindings;
    std::vector<int32_t> row_slots;
    std::vector<uint32_t> row_adapters;
    std::vector<uint64_t> row_generations;

    static int current_pid() noexcept {
#ifdef _WIN32
        return _getpid();
#else
        return static_cast<int>(getpid());
#endif
    }

    static std::string escape_json(const std::string& s) {
        std::ostringstream oss;
        for (unsigned char c : s) {
            switch (c) {
                case '"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (c < 0x20u) {
                        oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                    } else {
                        oss << static_cast<char>(c);
                    }
            }
        }
        return oss.str();
    }

    void finalize_counts() {
        std::set<std::pair<uint32_t, uint64_t>> all_pairs;
        std::set<uint64_t> non_base_gens;
        int32_t active_n = 0;
        for (size_t i = 0; i < row_slots.size(); ++i) {
            if (row_slots[i] < 0) continue;
            ++active_n;
            const uint32_t aid = i < row_adapters.size() ? row_adapters[i] : 0u;
            const uint64_t gid = i < row_generations.size() ? row_generations[i] : 0ull;
            all_pairs.insert({aid, gid});
            if (gid > 0) non_base_gens.insert(gid);
        }
        row_count = active_n;
        if (valid_rows <= 0) valid_rows = active_n;
        if (padded_T < valid_rows) padded_T = valid_rows;
        padding_rows = padded_T - valid_rows;
        distinct_adapters = static_cast<int32_t>(all_pairs.size());
        distinct_non_base_adapters = static_cast<int32_t>(non_base_gens.size());
        std::set<uint64_t> nonzero_scale_gens;
        std::set<uint64_t> action_phase_gens;
        for (const auto& sb : slot_bindings) {
            if (sb.generation_id == 0) continue;
            if (sb.staged_slot_scale > 0.0f) {
                nonzero_scale_gens.insert(sb.generation_id);
                if (sb.lora_phase_name == "action") action_phase_gens.insert(sb.generation_id);
            }
        }
        distinct_nonzero_scale_non_base_adapters = static_cast<int32_t>(nonzero_scale_gens.size());
        distinct_action_phase_non_base_adapters = static_cast<int32_t>(action_phase_gens.size());
        global_mutable_weight_swapped = (bind_seq_after != bind_seq_before);
    }

    std::string to_json() const {
        std::ostringstream oss;
        auto emit_rows_array = [&](std::ostringstream& out) {
            out << "[";
            int32_t row_idx = 0;
            bool first = true;
            for (const auto& sb : slot_bindings) {
                const int32_t rc = sb.row_count > 0 ? sb.row_count : 1;
                for (int32_t r = 0; r < rc; ++r) {
                    if (!first) out << ",";
                    first = false;
                    out << "{"
                        << "\"row_idx\":" << row_idx++ << ","
                        << "\"slot_id\":" << sb.slot_id << ","
                        << "\"adapter_name\":\"" << escape_json(sb.adapter_name) << "\","
                        << "\"adapter_id\":" << sb.adapter_id << ","
                        << "\"bank_generation_id\":" << sb.generation_id << ","
                        << "\"generation\":" << sb.generation_id << ","
                        << "\"generation_id\":" << sb.generation_id << ","
                        << "\"published_generation_id\":" << sb.published_generation_id << ","
                        << "\"content_sha256\":\"" << escape_json(sb.content_sha256) << "\","
                        << "\"effective_gdn_channel_order\":\"" << escape_json(sb.effective_gdn_channel_order) << "\","
                        << "\"npc_session_id\":\"" << escape_json(sb.npc_session_id) << "\","
                        << "\"phase\":\"" << escape_json(phase) << "\","
                        << "\"lora_phase\":\"" << escape_json(sb.lora_phase_name) << "\","
                        << "\"staged_slot_scale\":" << sb.staged_slot_scale << ","
                        << "\"gpu_confirmed_slot_scale\":" << sb.gpu_confirmed_slot_scale << ","
                        << "\"gpu_confirmed_phase\":\"" << escape_json(sb.gpu_confirmed_phase) << "\","
                        << "\"is_padding\":false"
                        << "}";
                }
            }
            out << "]";
        };
        oss << "{"
            << "\"phase\":\"" << escape_json(phase) << "\","
            << "\"batch_id\":" << batch_id << ","
            << "\"schedule_step\":" << step_seq << ","
            << "\"step_seq\":" << step_seq << ","
            << "\"engine_pid\":" << current_pid() << ","
            << "\"forward_call\":\"" << escape_json(forward_call) << "\","
            << "\"stage_ok\":" << (stage_ok ? "true" : "false") << ","
            << "\"decode_ok\":" << (decode_ok ? "true" : "false") << ","
            << "\"cuda_synced\":" << (cuda_synced ? "true" : "false") << ","
            << "\"fallback_occurred\":" << (fallback_occurred ? "true" : "false") << ","
            << "\"valid_rows\":" << valid_rows << ","
            << "\"padding_rows\":" << padding_rows << ","
            << "\"padded_T\":" << padded_T << ","
            << "\"bind_seq_before\":" << bind_seq_before << ","
            << "\"bind_seq_after\":" << bind_seq_after << ","
            << "\"global_mutable_weight_swapped\":" << (global_mutable_weight_swapped ? "true" : "false") << ","
            << "\"elapsed_ms\":" << std::fixed << std::setprecision(3) << elapsed_ms << std::defaultfloat << ","
            << "\"row_count\":" << row_count << ","
            << "\"distinct_adapters_in_batch\":" << distinct_adapters << ","
            << "\"distinct_non_base_adapters_in_batch\":" << distinct_non_base_adapters << ","
            << "\"distinct_adapters\":" << distinct_adapters << ","
            << "\"distinct_non_base_adapters\":" << distinct_non_base_adapters << ","
            << "\"distinct_nonzero_scale_non_base_adapters\":" << distinct_nonzero_scale_non_base_adapters << ","
            << "\"distinct_action_phase_non_base_adapters\":" << distinct_action_phase_non_base_adapters << ","
            << "\"gpu_exec\":{"
            << "\"ordinary_kernel_launches\":" << ordinary_kernel_launches << ","
            << "\"ordinary_nonzero_row_ops\":" << ordinary_nonzero_row_ops << ","
            << "\"routed_kernel_launches\":" << routed_kernel_launches << ","
            << "\"routed_nonzero_entry_ops\":" << routed_nonzero_entry_ops << ","
            << "\"gpu_revoked_traps\":" << gpu_revoked_traps << ","
            << "\"executed_slots\":[";
        for (size_t i = 0; i < slot_bindings.size(); ++i) {
            const auto& sb = slot_bindings[i];
            if (i > 0) oss << ",";
            oss << "{"
                << "\"slot_id\":" << sb.slot_id << ","
                << "\"adapter_name\":\"" << escape_json(sb.adapter_name) << "\","
                << "\"adapter_id\":" << sb.adapter_id << ","
                << "\"bank_generation_id\":" << sb.generation_id << ","
                << "\"generation_id\":" << sb.generation_id << ","
                << "\"published_generation_id\":" << sb.published_generation_id << ","
                << "\"gpu_confirmed_generation_id\":" << sb.gpu_confirmed_generation_id << ","
                << "\"content_sha256\":\"" << escape_json(sb.content_sha256) << "\","
                << "\"effective_gdn_channel_order\":\"" << escape_json(sb.effective_gdn_channel_order) << "\","
                << "\"has_ordinary\":" << (sb.has_ordinary ? "true" : "false") << ","
                << "\"has_routed\":" << (sb.has_routed ? "true" : "false") << ","
                << "\"ordinary_row_ops\":" << sb.ordinary_row_ops << ","
                << "\"routed_entry_ops\":" << sb.routed_entry_ops << ","
                << "\"lora_phase\":\"" << escape_json(sb.lora_phase_name) << "\","
                << "\"staged_slot_scale\":" << sb.staged_slot_scale << ","
                << "\"gpu_confirmed_slot_scale\":" << sb.gpu_confirmed_slot_scale << ","
                << "\"gpu_confirmed_phase\":\"" << escape_json(sb.gpu_confirmed_phase) << "\""
                << "}";
        }
        oss << "]},\"rows\":";
        emit_rows_array(oss);
        oss << ",\"slots\":";
        emit_rows_array(oss);
        oss << ",\"slot_bindings\":[";
        for (size_t i = 0; i < slot_bindings.size(); ++i) {
            const auto& sb = slot_bindings[i];
            if (i > 0) oss << ",";
            oss << "{"
                << "\"slot_id\":" << sb.slot_id << ","
                << "\"adapter_id\":" << sb.adapter_id << ","
                << "\"bank_generation_id\":" << sb.generation_id << ","
                << "\"generation\":" << sb.generation_id << ","
                << "\"generation_id\":" << sb.generation_id << ","
                << "\"published_generation_id\":" << sb.published_generation_id << ","
                << "\"gpu_confirmed_generation_id\":" << sb.gpu_confirmed_generation_id << ","
                << "\"adapter_name\":\"" << escape_json(sb.adapter_name) << "\","
                << "\"content_sha256\":\"" << escape_json(sb.content_sha256) << "\","
                << "\"effective_gdn_channel_order\":\"" << escape_json(sb.effective_gdn_channel_order) << "\","
                << "\"npc_session_id\":\"" << escape_json(sb.npc_session_id) << "\","
                << "\"row_offset\":" << sb.row_offset << ","
                << "\"row_count\":" << sb.row_count << ","
                << "\"lora_phase\":\"" << escape_json(sb.lora_phase_name) << "\","
                << "\"staged_slot_scale\":" << sb.staged_slot_scale << ","
                << "\"gpu_confirmed_slot_scale\":" << sb.gpu_confirmed_slot_scale << ","
                << "\"gpu_confirmed_phase\":\"" << escape_json(sb.gpu_confirmed_phase) << "\","
                << "\"last_row_pos\":" << sb.last_row_pos
                << "}";
        }
        oss << "],\"row_slots\":[";
        for (size_t i = 0; i < row_slots.size(); ++i) {
            if (i > 0) oss << ",";
            oss << row_slots[i];
        }
        oss << "],\"row_adapters\":[";
        for (size_t i = 0; i < row_adapters.size(); ++i) {
            if (i > 0) oss << ",";
            oss << row_adapters[i];
        }
        oss << "],\"row_generations\":[";
        for (size_t i = 0; i < row_generations.size(); ++i) {
            if (i > 0) oss << ",";
            oss << row_generations[i];
        }
        oss << "]}";
        return oss.str();
    }
};

// Resolved runtime LoRA trace configuration shared by load/model.cpp (pre-graph-capture)
// and program/serve/session_engine.cpp (sink initialization + startup audit log).
struct LoraTraceConfig {
    bool enabled = false;
    bool mirror_stdout = false;
    std::string path;
    const char* source = "off";
};

inline LoraTraceConfig resolve_lora_trace_config(const std::string& cli_trace_log,
                                                 const char* env_trace_file = std::getenv("BASALT_LORA_BATCH_TRACE_FILE"),
                                                 const char* env_trace_flag = std::getenv("BASALT_LORA_BATCH_TRACE")) {
    LoraTraceConfig cfg;
    if (!cli_trace_log.empty()) {
        cfg.enabled = true;
        cfg.mirror_stdout = false;
        cfg.path = cli_trace_log;
        cfg.source = "--lora-trace-log";
        return cfg;
    }
    if (env_trace_file && *env_trace_file) {
        cfg.enabled = true;
        cfg.mirror_stdout = false;
        cfg.path = env_trace_file;
        cfg.source = "BASALT_LORA_BATCH_TRACE_FILE";
        return cfg;
    }
    if (env_trace_flag && *env_trace_flag) {
        const std::string v(env_trace_flag);
        if (v == "1" || v == "true" || v == "TRUE") {
            cfg.enabled = true;
            cfg.mirror_stdout = true;
            cfg.source = "BASALT_LORA_BATCH_TRACE";
            return cfg;
        }
    }
    return cfg;
}

inline bool lora_trace_configured(const std::string& cli_trace_log,
                                  const char* env_trace_file = std::getenv("BASALT_LORA_BATCH_TRACE_FILE"),
                                  const char* env_trace_flag = std::getenv("BASALT_LORA_BATCH_TRACE")) {
    return resolve_lora_trace_config(cli_trace_log, env_trace_file, env_trace_flag).enabled;
}

// Thread-safe JSONL writer for --lora-trace-log <path> (and optional stdout [LORA_BATCH_TRACE] relay).
class LoraBatchTraceSink {
public:
    bool open(const std::string& path, bool mirror_stdout = false) {
        std::lock_guard<std::mutex> lk(mu_);
        mirror_stdout_ = mirror_stdout;
        path_ = path;
        if (path.empty()) {
            ofs_.close();
            enabled_ = mirror_stdout_;
            return true;
        }
        ofs_.open(path, std::ios::out | std::ios::app);
        enabled_ = ofs_.is_open() || mirror_stdout_;
        return ofs_.is_open();
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    void emit(const LoraBatchTraceEvent& ev) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return;
        const std::string json = ev.to_json();
        if (ofs_.is_open()) {
            ofs_ << json << "\n";
            ofs_.flush();
        }
        if (mirror_stdout_) {
            std::printf("[LORA_BATCH_TRACE] %s\n", json.c_str());
            std::fflush(stdout);
        }
    }

private:
    mutable std::mutex mu_;
    std::string path_;
    std::ofstream ofs_;
    bool mirror_stdout_ = false;
    bool enabled_ = false;
};

}  // namespace basalt::core
