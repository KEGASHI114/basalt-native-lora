// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "lora.hpp"
#include "prefix_anchor.hpp"
#include "state.hpp"

#include <sstream>

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media,
                                                   const basalt::core::CacheScope* scope) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        // L3 (H13): Filter idle slots strictly by full 4-field CacheScope (base_sha256, adapter_id,
        // generation_id, npc_private_scope_id) so distinct adapters or distinct NPCs sharing Alpha NEVER match!
        if (scope != nullptr) {
            const bool is_live0 = (b == 0 && slot0_solo() && live_ok && !live.empty());
            const auto& slot_scope = is_live0 ? live_lora_scope : bs[b].lora_scope;
            if (!basalt::core::can_copy_slot_cells(slot_scope, *scope)) continue;
        }
        out[b].held = (int64_t) h->size();
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = b == 0 && slot0_solo() && live_ok && !live.empty() ? checks : bs[b].checks;
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
        }
        out[b].match = match;
        out[b].turn = !media && match > 0 && match < out[b].held &&
                      basalt::core::conversation_keeps_latest_turn(cks, match);
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    // Parse optional trailing scope keys on PMATCH: `PMATCH <handle> [lora=<gen>] [adapter_id=<id>] [npc=<scope>]`
    basalt::core::CacheScope query_scope{};
    query_scope.base_sha256 = base_model_sha256;
    bool have_scope = !o.lora_root.empty();
    {
        std::istringstream iss(cmd);
        std::string verb, htok, kv;
        iss >> verb >> htok;
        while (iss >> kv) {
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = kv.substr(0, eq);
            const std::string v = kv.substr(eq + 1);
            if (k == "lora") {
                uint64_t g = 0;
                if (!runtime_lora::generation_or_base(v, g)) {
                    std::printf("ERR PMATCH invalid lora generation\n");
                    std::fflush(stdout);
                    return;
                }
                query_scope.generation_id = g;
                have_scope = true;
            } else if (k == "adapter_id") {
                uint32_t aid = 0;
                if (!runtime_lora::adapter_id_token(v, aid)) {
                    std::printf("ERR PMATCH invalid adapter_id\n");
                    std::fflush(stdout);
                    return;
                }
                query_scope.adapter_id = aid;
                have_scope = true;
            } else if (k == "npc") {
                if (!runtime_lora::valid_scope_id(v)) {
                    std::printf("ERR PMATCH invalid npc scope\n");
                    std::fflush(stdout);
                    return;
                }
                query_scope.npc_private_scope_id = (v == "-") ? std::string() : v;
                have_scope = true;
            }
        }
        if (query_scope.generation_id != 0 && query_scope.adapter_id == 0) {
            query_scope.adapter_id = static_cast<uint32_t>(query_scope.generation_id);
        }
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media, have_scope ? &query_scope : nullptr))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held) +
                 (m.turn ? ":turn" : "");
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
