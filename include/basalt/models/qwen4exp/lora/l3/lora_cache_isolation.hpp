#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::lora::l3 {

// Identifies which stateful cache/runtime structure an entry belongs to.
enum class CachedStateKind : uint8_t {
    KvCache = 0,
    PrefixCache = 1,
    GdnRecurrentState = 2,
    PleHistory = 3,
    DraftSpecState = 4,
};

// Scope tuple carried by every live batch slot (BSlot), parked conversation, and draft context.
// Guarantees isolation across:
//   - base model checkpoint revisions (base_sha256)
//   - distinct adapters (BASE(0) vs Alpha vs Beta)
//   - same-name reloads / training steps (Alpha_v1(gen=1) vs Alpha_v2(gen=2))
//   - distinct NPCs sharing the exact same adapter version (npc_private_scope_id)
struct CacheIsolationScope {
    std::string base_sha256;
    uint32_t adapter_id = 0;          // 0 = BASE
    uint64_t generation_id = 0;       // 0 = BASE; strictly monotonic per publish/reload
    std::string npc_private_scope_id; // empty ONLY for explicitly public non-NPC prompts

    bool operator==(const CacheIsolationScope& o) const noexcept {
        return adapter_id == o.adapter_id &&
               generation_id == o.generation_id &&
               base_sha256 == o.base_sha256 &&
               npc_private_scope_id == o.npc_private_scope_id;
    }
    bool operator!=(const CacheIsolationScope& o) const noexcept { return !(*this == o); }
};

// Five fields identify a cache entry.
//   (prompt_hash, base_sha256, adapter_id, generation_id, npc_private_scope_id)
struct CacheIsolationKey {
    uint64_t prompt_hash = 0;
    std::string base_sha256;
    uint32_t adapter_id = 0;
    uint64_t generation_id = 0;
    std::string npc_private_scope_id;

    static CacheIsolationKey make(uint64_t prompt_hash_v, const CacheIsolationScope& scope) {
        return CacheIsolationKey{
            prompt_hash_v,
            scope.base_sha256,
            scope.adapter_id,
            scope.generation_id,
            scope.npc_private_scope_id,
        };
    }

    CacheIsolationScope scope() const {
        return CacheIsolationScope{base_sha256, adapter_id, generation_id, npc_private_scope_id};
    }

    bool operator==(const CacheIsolationKey& o) const noexcept {
        return prompt_hash == o.prompt_hash &&
               adapter_id == o.adapter_id &&
               generation_id == o.generation_id &&
               base_sha256 == o.base_sha256 &&
               npc_private_scope_id == o.npc_private_scope_id;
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
        return static_cast<std::size_t>(h);
    }
};

struct TypedCacheKey {
    CachedStateKind kind = CachedStateKind::KvCache;
    CacheIsolationKey key;

    bool operator==(const TypedCacheKey& o) const noexcept {
        return kind == o.kind && key == o.key;
    }
};

struct TypedCacheKeyHash {
    std::size_t operator()(const TypedCacheKey& tk) const noexcept {
        const std::size_t kh = CacheIsolationKeyHash{}(tk.key);
        return kh ^ (static_cast<std::size_t>(tk.kind) * 0x9e3779b9u + (kh << 6) + (kh >> 2));
    }
};

// Pure policy predicates for direct wiring into rego_src serve/request_restore.cpp,
// prompt_handles.cpp, slots.cpp, dflash2.hpp, and mtp.hpp.
inline bool can_share_or_copy_slot_cells(
    const CacheIsolationScope& src_slot_scope,
    const CacheIsolationScope& dst_req_scope) noexcept {
    // Reject cross-base, cross-adapter, cross-generation, and cross-NPC private cell copies.
    // Even two NPCs sharing identical (adapter_id, generation_id) NEVER share private prefix/KV/GDN state.
    return src_slot_scope == dst_req_scope;
}

inline bool slot_requires_full_reset(
    const CacheIsolationScope& prev_slot_scope,
    const CacheIsolationScope& next_req_scope) noexcept {
    // Any mismatch in (base_sha256, adapter_id, generation_id, npc_private_scope_id) MUST force
    // resume = 0 and full zero_slot(b) across KV, GDN recurrent/conv, PLE, QSA indexer, and drafter rings.
    return prev_slot_scope != next_req_scope;
}

inline bool draft_vocab_scope_compatible(
    const CacheIsolationScope& active_draft_scope,
    const CacheIsolationScope& req_scope) noexcept {
    // Guards Dflash2Drafter::vocab_map_ and MtpDrafter context-vocab tables against cross-NPC
    // or cross-adapter state leakage.
    return active_draft_scope == req_scope;
}

// Thread-safe multi-state isolated cache index (KV, Prefix, GDN recurrent, PLE, Draft/Spec).
// Provides training-step invalidation hooks that immediately purge stale cached states whenever
// a new adapter version is published or an adapter generation is unloaded.
class IsolatedCacheRegistry {
public:
    struct Entry {
        uint64_t handle_id = 0;      // Opaque handle into ConversationCache / KV pool / GDN state bank
        int32_t cached_tokens = 0;
        uint64_t last_access_seq = 0;
    };

    void insert(CachedStateKind kind, const CacheIsolationKey& key, uint64_t handle_id, int32_t cached_tokens) {
        std::lock_guard<std::mutex> lock(mu_);
        TypedCacheKey tk{kind, key};
        entries_[std::move(tk)] = Entry{handle_id, cached_tokens, ++access_seq_};
    }

    std::optional<Entry> lookup(CachedStateKind kind, const CacheIsolationKey& key) {
        std::lock_guard<std::mutex> lock(mu_);
        TypedCacheKey tk{kind, key};
        auto it = entries_.find(tk);
        if (it == entries_.end()) {
            return std::nullopt;
        }
        it->second.last_access_seq = ++access_seq_;
        return it->second;
    }

    // Training step / hot-reload invalidation hook:
    // Publishing Alpha_v2 (new_generation_id > old) IMMEDIATELY invalidates all stale cached states
    // belonging to adapter_id with generation_id < new_generation_id across ALL CachedStateKinds.
    std::size_t on_adapter_version_published(uint32_t adapter_id, uint64_t new_generation_id) {
        if (adapter_id == 0) {
            return 0;  // BASE is never invalidated by non-base adapter publishes
        }
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t evicted = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->first.key.adapter_id == adapter_id && it->first.key.generation_id < new_generation_id) {
                it = entries_.erase(it);
                ++evicted;
            } else {
                ++it;
            }
        }
        return evicted;
    }

    // Unload invalidation hook: immediately evicts all cached states for an unloaded generation_id.
    std::size_t on_adapter_unloaded(uint64_t generation_id) {
        if (generation_id == 0) {
            return 0;
        }
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t evicted = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->first.key.generation_id == generation_id) {
                it = entries_.erase(it);
                ++evicted;
            } else {
                ++it;
            }
        }
        return evicted;
    }

    // NPC session teardown hook: purges only that NPC's private state across all caches,
    // leaving other NPCs (even those sharing the exact same adapter_id & generation_id) untouched.
    std::size_t on_npc_session_closed(const std::string& npc_private_scope_id) {
        if (npc_private_scope_id.empty()) {
            return 0;
        }
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t evicted = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->first.key.npc_private_scope_id == npc_private_scope_id) {
                it = entries_.erase(it);
                ++evicted;
            } else {
                ++it;
            }
        }
        return evicted;
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return entries_.size();
    }

    std::size_t count_for_generation(uint64_t generation_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t c = 0;
        for (const auto& kv : entries_) {
            if (kv.first.key.generation_id == generation_id) {
                ++c;
            }
        }
        return c;
    }

private:
    mutable std::mutex mu_;
    uint64_t access_seq_ = 0;
    std::unordered_map<TypedCacheKey, Entry, TypedCacheKeyHash> entries_;
};

}  // namespace basalt::models::qwen4exp::lora::l3
