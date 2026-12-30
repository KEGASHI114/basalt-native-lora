// src/program/serve/lora.hpp - request keys and local-only adapter control for solo & concurrent batch serving.
#pragma once

#include "basalt/core/lora_cache_scope.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>

namespace basalt::program::serve::runtime_lora {

inline bool generation(std::string_view text, uint64_t& out) {
    if (text.empty()) return false;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc{} && r.ptr == text.data() + text.size() && out != 0;
}

inline bool generation_or_base(std::string_view text, uint64_t& out) {
    if (text.empty()) return false;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc{} && r.ptr == text.data() + text.size();
}

inline bool adapter_id_token(std::string_view text, uint32_t& out) {
    if (text.empty()) return false;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc{} && r.ptr == text.data() + text.size();
}

inline bool valid_scope_id(std::string_view scope) {
    if (scope.empty() || scope == "-") return true;
    if (scope.size() > 128) return false;
    for (char c : scope) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '-' || c == '_' || c == '.' || c == ':' || c == '@' || c == '/';
        if (!ok) return false;
    }
    return true;
}

inline bool valid_name(std::string_view name) {
    const auto alnum = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (name.empty() || name.size() > 64 || !alnum(name.front()) || name.back() == '.') return false;
    for (char c : name) if (!alnum(c) && c != '-' && c != '_' && c != '.') return false;
    return true;
}

inline std::string utf8(const std::filesystem::path& path) {
    const auto bytes = path.u8string();
    return {bytes.begin(), bytes.end()};
}

/// Resolve the operator's root once at startup. The operator owns it and must keep it read-only to clients.
inline bool canonical_root(std::string& root) {
    namespace fs = std::filesystem;
    const fs::path path(std::u8string(root.begin(), root.end()));
    std::error_code ec;
    if (!path.is_absolute() || !fs::is_directory(path, ec)) return false;
    const auto dir = fs::canonical(path, ec);
    if (ec) return false;
    root = utf8(dir);
    return true;
}

/// The protocol takes a name only, never a path. Reject symlinks, junction escapes and non-regular payloads.
inline bool directory(const std::string& root, const std::string& name, std::string& out) {
    namespace fs = std::filesystem;
    if (root.empty() || !valid_name(name)) return false;
    const fs::path path = fs::path(std::u8string(root.begin(), root.end())) / name;
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(path, ec)) || fs::canonical(path, ec) != path || ec) return false;
    for (const char* file : {"adapter_config.json", "adapter_model.safetensors"}) {
        const auto item = path / file;
        if (!fs::is_regular_file(fs::symlink_status(item, ec)) || fs::canonical(item, ec) != item || ec) return false;
    }
    out = utf8(path);
    return true;
}

/// A validation error can quote untrusted config text. Never let it write another protocol line.
inline std::string reason(std::string error) {
    if (error.empty()) return "operation refused";
    for (char& c : error) if ((unsigned char) c < 32) c = ' ';
    return error.substr(0, 512);
}

inline bool parse_scale(const std::string& text, float& out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const float v = std::strtof(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !std::isfinite(v)) return false;
    out = (v == 0.0f) ? 0.0f : v;
    return true;
}

/// Pins a slot to an immutable adapter generation and records its full 5-tuple CacheScope.
/// Zero is the base model. A failed bind NEVER silently falls back to BASE or switches namespaces.
template<class Session, class Cache>
bool bind_request(Session& session, Cache& cache, uint64_t gen, std::string& error,
                  int slot_id = 0, uint32_t adapter_id = 0, const std::string& npc_scope = {},
                  const std::string& mount_schedule_id = {}) {
    if constexpr (requires (Session& s, int sid, uint64_t g, const std::string& sc, std::string& e) {
                      s.pin_slot_lora(sid, g, sc, e);
                  }) {
        if (slot_id > 0) {
            if (!session.pin_slot_lora(slot_id, gen, npc_scope, error)) return false;
        } else {
            if (!session.pin_slot_lora(0, gen, npc_scope, error)) return false;
            if (!session.set_lora(gen, error)) return false;
        }
    } else {
        if (!session.set_lora(gen, error)) return false;
    }
    if constexpr (requires (Cache& c, const basalt::core::CacheScope& sc) { c.select_cache_scope(sc); }) {
        basalt::core::CacheScope scope;
        scope.base_sha256 = cache.base_model_sha256;
        scope.adapter_id = gen == 0 ? 0u : (adapter_id ? adapter_id : static_cast<uint32_t>(gen));
        scope.generation_id = gen;
        scope.npc_private_scope_id = npc_scope;
        scope.mount_schedule_id = mount_schedule_id;
        cache.select_cache_scope(scope);
    } else {
        cache.select_cache_generation(gen);
    }
    return true;
}

/// Unified L1 + L3 adapter lifecycle control (usable while concurrent batch slots decode!):
///   LORA LOAD <generation> <name>
///   LORA RELOAD <generation> <name>
///   LORA UNLOAD <generation> [drain|abort]
///   LORA SCALE <finite-float>
/// Retired generations are never reused, even if the same name reloads (Alpha_v1 -> Alpha_v2).
template<class Session, class Cache>
std::string change(const std::string& line, const std::string& root, uint64_t& last, Session& session, Cache& cache) {
    if (root.empty() || !session.supports_lora()) return "LORA ERR runtime LoRA is disabled";
    std::istringstream input(line);
    std::string cmd, op, id, arg1, extra, path, err;
    if (!(input >> cmd >> op >> id) || cmd != "LORA")
        return "LORA ERR expected LOAD|RELOAD <generation> <name>, UNLOAD <generation> [drain|abort], or SCALE <float>";

    if (op == "SCALE") {
        float scale = 1.0f;
        if ((input >> extra) || !parse_scale(id, scale))
            return "LORA ERR expected SCALE <finite-float>";
        if constexpr (requires (Session& s, float sc, std::string& e) { s.set_lora_scale(sc, e); }) {
            if (!session.set_lora_scale(scale, err)) return "LORA ERR " + reason(err);
        } else {
            return "LORA ERR runtime LoRA scaling is not supported";
        }
        if constexpr (requires (Cache& c) { c.invalidate_lora_cache(); }) {
            cache.invalidate_lora_cache();
        }
        char reply[64];
        std::snprintf(reply, sizeof reply, "LORA OK SCALE %.9g", (double) scale);
        return reply;
    }

    uint64_t gen = 0;
    if (!generation(id, gen) || (op != "LOAD" && op != "RELOAD" && op != "UNLOAD"))
        return "LORA ERR expected LOAD|RELOAD <generation> <name>, UNLOAD <generation> [drain|abort], or SCALE <float>";

    if (op == "LOAD" || op == "RELOAD") {
        if (!(input >> arg1) || (input >> extra))
            return "LORA ERR expected LOAD|RELOAD <generation> <name>";
        if (gen <= last) return "LORA ERR expected a new monotonic generation";
        if (!directory(root, arg1, path)) return "LORA ERR invalid local adapter directory";
        if constexpr (requires (Session& s, uint64_t g, const std::string& n, const std::string& p,
                                uint64_t& og, uint32_t& oa, std::string& e) {
                          s.load_lora_named(g, n, p, og, oa, e);
                      }) {
            uint64_t out_gen = 0;
            uint32_t out_adapter_id = 0;
            if (!session.load_lora_named(gen, arg1, path, out_gen, out_adapter_id, err))
                return "LORA ERR " + reason(err);
            last = out_gen;
            if constexpr (requires (Cache& c) { c.lora_gen_names[out_gen] = arg1; }) {
                cache.lora_gen_names[out_gen] = arg1;
            }
            if constexpr (requires (Cache& c) { c.invalidate_adapter_before(out_adapter_id, out_gen); }) {
                cache.invalidate_adapter_before(out_adapter_id, out_gen);
            }
            std::string reply = "LORA OK " + std::to_string(out_gen) + " adapter_id=" + std::to_string(out_adapter_id);
            if constexpr (requires (const Session& s, uint64_t g, basalt::core::LoraGenerationInfo& info) {
                              s.describe_lora_generation(g, info);
                          }) {
                basalt::core::LoraGenerationInfo info;
                if (session.describe_lora_generation(out_gen, info)) {
                    reply += " published_generation_id=" + std::to_string(info.published_generation_id);
                    if (!info.content_sha256.empty()) reply += " content_sha256=" + info.content_sha256;
                    if (!info.effective_gdn_channel_order.empty())
                        reply += " gdn_order=" + info.effective_gdn_channel_order;
                }
            }
            return reply;
        } else {
            if (!session.load_lora(gen, path, err)) return "LORA ERR " + reason(err);
            last = gen;
            return "LORA OK " + std::to_string(gen);
        }
    } else {
        auto policy = basalt::core::LoraUnloadPolicy::DrainPinned;
        bool has_policy_arg = false;
        if (input >> arg1) {
            if (input >> extra) return "LORA ERR expected UNLOAD <generation> [drain|abort]";
            if (arg1 == "abort") policy = basalt::core::LoraUnloadPolicy::AbortPinned;
            else if (arg1 == "drain") policy = basalt::core::LoraUnloadPolicy::DrainPinned;
            else return "LORA ERR unknown unload policy (expected drain or abort)";
            has_policy_arg = true;
        }
        if constexpr (requires (Session& s, uint64_t g, basalt::core::LoraUnloadPolicy p, std::string& e) {
                          s.unload_lora_policy(g, p, e);
                      }) {
            if (!session.unload_lora_policy(gen, policy, err)) return "LORA ERR " + reason(err);
        } else {
            if (has_policy_arg) return "LORA ERR expected UNLOAD <generation>";
            if (!session.set_lora(0, err) || !session.unload_lora(gen, err)) return "LORA ERR " + reason(err);
        }
        cache.forget_cache_generation(gen);
        return "LORA OK " + std::to_string(gen);
    }
}

}  // namespace basalt::program::serve::runtime_lora
