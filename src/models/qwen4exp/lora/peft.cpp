// Qwen4-35B-A3B LoRA import. Validate the entire manifest, provenance, safetensors __metadata__,
// and optional BASALT_LORA_WHITELIST_JSON before allocating or decoding the first matrix.
#include "basalt/models/qwen4exp/lora/peft.hpp"
#include "basalt/models/qwen4exp/lora/unified_lora_desc.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "../../../program/grammar/json_value.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace basalt::models::qwen4exp::lora {
namespace {

using Json = program::grammar::JsonValue;
using Type = Json::Type;
using View = std::string_view;
using Path = std::filesystem::path;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

// The grammar reader preserves every key. Reject duplicates after unescaping (including in metadata),
// invalid Unicode and unescaped controls, which are not errors for the grammar reader.
bool utf8(View text) {
    for (size_t i = 0; i < text.size();) {
        const auto first = (uint8_t) text[i++];
        if (first < 128) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const int n = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        uint32_t cp = first & (0x3fU >> n);
        for (int j = 0; j < n; ++j) {
            if (i == text.size() || (text[i] & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (text[i++] & 0x3f);
        }
        if ((n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) || (cp >= 0xd800 && cp <= 0xdfff) ||
            cp > 0x10ffff) return false;
    }
    return true;
}

void check_json(const Json& value) {
    if (value.is(Type::String)) require(utf8(value.s), "invalid UTF-8 in JSON");
    std::set<View> seen;
    for (const auto& [key, child] : value.members) {
        require(utf8(key) && seen.insert(key).second, "invalid or duplicate JSON key");
        check_json(child);
    }
    for (const auto& child : value.items) check_json(child);
}

Json read_json_limit(std::ifstream& file, uint64_t bytes, bool header, uint64_t max_bytes, bool allow_array = false) {
    require(bytes > 0 && bytes <= max_bytes, "invalid JSON size");
    std::string text((size_t) bytes, '\0');
    require(bool(file.read(text.data(), (std::streamsize) bytes)), "truncated JSON");
    if (header) require(text.front() == '{', "invalid safetensors header");
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        if (quoted && text[i] == '\\') ++i;
        else if (text[i] == '"') quoted = !quoted;
        else if (quoted && (uint8_t) text[i] < 32) throw std::runtime_error("unescaped control in JSON");
    }
    Json obj;
    std::string err;
    if (!program::grammar::JsonReader::parse(text, obj, err)) throw std::runtime_error(err);
    require(obj.is(Type::Object) || (allow_array && obj.is(Type::Array)), "expected a JSON object");
    check_json(obj);
    return obj;
}

Json read_json(std::ifstream& file, uint64_t bytes, bool header) {
    return read_json_limit(file, bytes, header, 256 * 1024, false);
}

std::ifstream open_file(const Path& dir, const char* name, uint64_t& size) {
    const auto path = dir / name;
    std::error_code ec;
    require(std::filesystem::is_regular_file(path, ec), std::string("missing file: ") + name);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = file.tellg();
    require(end >= 0 && bool(file.seekg(0)), std::string("cannot read ") + name);
    size = (uint64_t) end;
    return file;
}

const Json& field(const Json& obj, const char* name, Type t) {
    const auto* v = obj.get(name);
    require(v && v->is(t), std::string("missing or invalid ") + name);
    return *v;
}

int64_t number(const Json& j) {
    int64_t n = 0;
    require(j.parse_int64(n) && !j.s.empty() && j.s.front() != '-', "expected a nonnegative integer");
    return n;
}

std::string ascii_lower(View s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return out;
}

uint64_t parse_pos_u64_string(View s, const char* label) {
    require(!s.empty(), std::string("empty integer for ") + label);
    uint64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    require(r.ec == std::errc{} && r.ptr == s.data() + s.size() && v >= 1,
            std::string("expected positive integer for ") + label);
    return v;
}

uint64_t parse_pos_u64_json(const Json& j, const char* label) {
    if (j.is(Type::Number)) {
        const int64_t n = number(j);
        require(n >= 1, std::string("expected positive integer for ") + label);
        return static_cast<uint64_t>(n);
    }
    if (j.is(Type::String)) {
        return parse_pos_u64_string(j.s, label);
    }
    throw std::runtime_error(std::string("expected positive integer for ") + label);
}

using Key = std::pair<int, Target>;

struct Module {
    Target target;
    View name;
    int in, out;
};

constexpr int kExperts = 256;
constexpr Module routed{Target::ExpertDown, "mlp.experts.down_proj", kA3b.ff, kA3b.embd};
constexpr Module modules[] = {
    {Target::Q, "self_attn.q_proj", kA3b.embd, 2 * kA3b.value()},
    {Target::K, "self_attn.k_proj", kA3b.embd, 2 * 256},
    {Target::V, "self_attn.v_proj", kA3b.embd, 2 * 256},
    {Target::O, "self_attn.o_proj", kA3b.value(), kA3b.embd},
    {Target::GdnOut, "linear_attn.out_proj", kA3b.value(), kA3b.embd},
    {Target::SharedDown, "mlp.shared_expert.down_proj", kA3b.ff, kA3b.embd},
};

bool strip(View& s, View token) {
    if (!s.starts_with(token)) return false;
    s.remove_prefix(token.size());
    return true;
}

bool text_layers(View& s) {
    auto part = s;
    strip(part, "base_model.model.");
    strip(part, "model.");
    strip(part, "language_model.");
    if (!strip(part, "layers.")) return false;
    s = part;
    return true;
}

int layer_index(int64_t n) {
    require(n >= 0 && n < 40, "expected a Qwen4-35B-A3B text layer in [0,39]");
    return (int) n;
}

int take_layer(View& s) {
    int layer = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), layer);
    require(result.ec == std::errc{} && !s.empty() && s.front() != '-' &&
            (s.front() != '0' || result.ptr == s.data() + 1), "invalid layer number");
    s.remove_prefix((size_t) (result.ptr - s.data()));
    require(strip(s, "."), "missing layer module");
    return layer_index(layer);
}

bool applies(int layer, Target t) {
    if (t == Target::SharedDown || t == Target::ExpertDown) return true;
    return (layer % 4 == 3) == (t != Target::GdnOut);
}

// PEFT accepts a module name suffix in the config, but the tensor path is always fully qualified.
const Module& module(View name, bool suffix) {
    for (const auto& m : modules) {
        if (m.name == name) return m;
        if (suffix && !name.empty() && m.name.size() > name.size() &&
            m.name.ends_with(name) && m.name[m.name.size() - name.size() - 1] == '.') return m;
    }
    throw std::runtime_error("unsupported LoRA module: " + Json::quote(std::string(name.substr(0, 100))));
}

int rank_value(const Json& value) {
    const auto rank = number(value);
    require(rank > 0 && rank <= 128, "LoRA rank must be in [1,128]");
    return (int) rank;
}

float alpha_value(const Json& value) {
    const auto& text = value.s;
    float alpha = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), alpha);
    require(value.is(Type::Number) && parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
            std::isfinite(alpha) && alpha > 0, "invalid lora_alpha");
    return alpha;
}

// PEFT get_pattern_key uses the first matching module/parameter suffix in JSON order. Accept
// literal dotted paths (also escaped dots, ^ and $), not arbitrary adapter-supplied regexes.
template<class T>
struct Pattern {
    std::string key;
    T value;
    bool anchored, matched = false;
};

template<class T>
std::vector<Pattern<T>> patterns(const Json& obj, const char* field_name, T (*parse)(const Json&)) {
    const auto* entries = obj.get(field_name);
    if (!entries || entries->is(Type::Null)) return {};
    require(entries->is(Type::Object) && entries->members.size() <= 256, std::string("invalid ") + field_name);
    std::vector<Pattern<T>> rules;
    for (const auto& [raw, value] : entries->members) {
        View path = raw;
        const bool anchored = strip(path, "^");
        if (path.ends_with('$')) path.remove_suffix(1);
        std::string key;
        while (!path.empty()) {
            if (strip(path, "\\.")) {
                key += '.';
                continue;
            }
            const char ch = path.front();
            require((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.',
                    std::string("only literal module paths supported in ") + field_name);
            key += ch;
            path.remove_prefix(1);
        }
        require(!key.empty() && key.size() <= 128 && key.front() != '.' && key.back() != '.' &&
                key.find("..") == std::string::npos, std::string("invalid path in ") + field_name);
        rules.push_back({std::move(key), parse(value), anchored});
    }
    return rules;
}

template<class T>
T resolve(std::vector<Pattern<T>>& rules, View path, T fallback) {
    bool found = false;
    for (auto& rule : rules) {
        const auto& k = rule.key;
        if (path != k && (rule.anchored || !path.ends_with(k) || path[path.size() - k.size() - 1] != '.')) continue;
        rule.matched = true;
        if (!found) fallback = rule.value;
        found = true;
    }
    return fallback;
}

struct Config {
    int rank;
    float alpha;
    std::vector<Pattern<int>> ranks;
    std::vector<Pattern<float>> alphas;
    std::set<Target> targets;     // suffixes without an explicit layer
    std::set<Key> exact;          // layer-qualified declarations
    std::set<int> layers;
    std::string gdn_channel_order; // empty = unset
};

// Self-contained pure-C++20 SHA-256 (zero external OpenSSL dependency) for provenance verification.
class Sha256 {
public:
    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                compress(buf_);
                total_bits_ += 512;
                buf_len_ = 0;
            }
        }
    }

    std::string finish_hex() {
        total_bits_ += static_cast<uint64_t>(buf_len_) * 8ull;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0u;
            compress(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xffu);
        }
        compress(buf_);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[(size_t) i * 8 + (size_t) j] = kHex[(h_[i] >> ((7 - j) * 4)) & 0xfu];
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

std::string sha256_file(const Path& path) {
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "cannot hash file: " + path.filename().string());
    Sha256 hasher;
    std::array<uint8_t, 65536> chunk{};
    while (f) {
        f.read(reinterpret_cast<char*>(chunk.data()), (std::streamsize) chunk.size());
        const auto got = f.gcount();
        if (got > 0) hasher.update(chunk.data(), (size_t) got);
    }
    return hasher.finish_hex();
}

std::string normalize_sha256(View s, const char* label) {
    require(s.size() == 64, std::string("invalid SHA-256 length for ") + label);
    std::string out(64, '0');
    for (size_t i = 0; i < 64; ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'F') c = char(c - 'A' + 'a');
        require((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'),
                std::string("non-hex SHA-256 character for ") + label);
        out[i] = c;
    }
    return out;
}

bool is_all_zero_sha256(View hex64) {
    return hex64.size() == 64 && hex64.find_first_not_of('0') == View::npos;
}

void validate_gdn_channel_order(const std::string& order) {
    require(order.empty() || order == "hf_sequential" || order == "gguf_interleaved_native",
            "unsupported gdn_channel_order: " + Json::quote(order.substr(0, 64)));
}

void check_no_temp_files(const Path& dir) {
    std::error_code ec;
    require(std::filesystem::is_directory(dir, ec) && !ec, "adapter directory does not exist");
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        require(!ec, "cannot scan adapter directory");
        const auto name_u8 = entry.path().filename().u8string();
        std::string name(name_u8.begin(), name_u8.end());
        require(!name.ends_with(".tmp"),
                "interrupted write detected: temporary file present (" + Json::quote(name.substr(0, 64)) + ")");
    }
}

struct LineageValue {
    bool is_null = true;
    std::string text;
};

struct ProvenanceInfo {
    bool present = false;
    std::string base_model_sha256;
    std::string adapter_model_sha256;
    std::string adapter_config_sha256;
    std::string adapter_name;
    uint64_t published_generation_id = 0;
    std::string training_origin;
    std::string gdn_channel_order;
    std::map<std::string, LineageValue> lineage;  // resumed_from_* and parent_adapter_sha256
};

// Reads a synonym group of string SHA-256 keys from a JSON object; rejects any conflict between synonyms.
std::string read_synonym_sha256(const Json& obj, std::initializer_list<const char*> keys, const char* label,
                                bool required) {
    std::string resolved;
    for (const char* k : keys) {
        const auto* v = obj.get(k);
        if (!v || v->is(Type::Null)) continue;
        require(v->is(Type::String), std::string("basalt_provenance.json: ") + k + " must be a string");
        const std::string norm = normalize_sha256(v->s, label);
        if (!resolved.empty()) {
            require(resolved == norm, std::string("basalt_provenance.json: conflicting synonym values for ") + label);
        }
        resolved = norm;
    }
    if (required) require(!resolved.empty(), std::string("basalt_provenance.json: missing required ") + label);
    return resolved;
}

std::string read_synonym_string(const Json& obj, std::initializer_list<const char*> keys, const char* label,
                                bool required) {
    std::string resolved;
    for (const char* k : keys) {
        const auto* v = obj.get(k);
        if (!v || v->is(Type::Null)) continue;
        require(v->is(Type::String), std::string("basalt_provenance.json: ") + k + " must be a string");
        require(!v->s.empty(), std::string("basalt_provenance.json: empty ") + k);
        if (!resolved.empty()) {
            require(resolved == v->s, std::string("basalt_provenance.json: conflicting synonym values for ") + label);
        }
        resolved = v->s;
    }
    if (required) require(!resolved.empty(), std::string("basalt_provenance.json: missing required ") + label);
    return resolved;
}

uint64_t read_synonym_u64(const Json& obj, std::initializer_list<const char*> keys, const char* label, bool required) {
    bool found = false;
    uint64_t resolved = 0;
    for (const char* k : keys) {
        const auto* v = obj.get(k);
        if (!v || v->is(Type::Null)) continue;
        const uint64_t parsed = parse_pos_u64_json(*v, label);
        if (found) {
            require(resolved == parsed, std::string("basalt_provenance.json: conflicting synonym values for ") + label);
        }
        resolved = parsed;
        found = true;
    }
    if (required) require(found, std::string("basalt_provenance.json: missing required ") + label);
    return resolved;
}

ProvenanceInfo check_provenance_file(const Path& dir, const std::string& expected_base_sha256,
                                     const std::string& actual_st_sha, const std::string& actual_cfg_sha) {
    ProvenanceInfo info;
    const Path ppath = dir / "basalt_provenance.json";
    std::error_code ec;
    if (!std::filesystem::exists(ppath, ec) || ec) return info;
    require(std::filesystem::is_regular_file(std::filesystem::symlink_status(ppath, ec)) && !ec,
            "basalt_provenance.json is not a regular file");
    uint64_t bytes = 0;
    auto file = open_file(dir, "basalt_provenance.json", bytes);
    const auto obj = read_json(file, bytes, false);
    info.present = true;

    // 1. Canonical required fields + strict synonym conflict detection.
    info.base_model_sha256 = read_synonym_sha256(
        obj, {"base_model_sha256", "basalt_base_model_sha256", "base_sha256", "basalt_base_sha256"},
        "base_model_sha256", true);
    require(!is_all_zero_sha256(info.base_model_sha256),
            "basalt_provenance.json: base_model_sha256 is all zeros (unverified base)");
    if (!expected_base_sha256.empty()) {
        const auto exp = normalize_sha256(expected_base_sha256, "expected_base_sha256");
        require(info.base_model_sha256 == exp,
                "basalt_provenance.json: base_model_sha256 mismatch against loaded base checkpoint");
    }

    info.adapter_model_sha256 = read_synonym_sha256(
        obj, {"adapter_model_safetensors_sha256", "adapter_model_sha256", "safetensors_sha256", "weights_sha256"},
        "adapter_model_safetensors_sha256", true);
    require(info.adapter_model_sha256 == actual_st_sha,
            "basalt_provenance.json: adapter_model_safetensors_sha256 digest mismatch against on-disk safetensors");

    info.adapter_config_sha256 = read_synonym_sha256(
        obj, {"adapter_config_sha256", "config_sha256"}, "adapter_config_sha256", true);
    require(info.adapter_config_sha256 == actual_cfg_sha,
            "basalt_provenance.json: adapter_config_sha256 digest mismatch against on-disk adapter_config.json");

    info.training_origin = read_synonym_string(
        obj, {"training_origin", "origin", "basalt_training_origin"}, "training_origin", true);

    info.adapter_name = read_synonym_string(
        obj, {"adapter_name", "lora_name", "basalt_adapter_name"}, "adapter_name", true);

    info.published_generation_id = read_synonym_u64(
        obj, {"generation_id", "published_generation_id", "basalt_generation_id"}, "generation_id", true);

    info.gdn_channel_order = read_synonym_string(
        obj, {"gdn_channel_order", "basalt_gdn_channel_order"}, "gdn_channel_order", false);
    validate_gdn_channel_order(info.gdn_channel_order);

    // 2. Collect all resumed_from_* and parent_adapter_sha256 lineage entries for strict __metadata__ cross-check.
    for (const auto& [key, val] : obj.members) {
        if (!View(key).starts_with("resumed_from_") && key != "parent_adapter_sha256") continue;
        LineageValue lv{};
        if (val.is(Type::Null)) {
            lv.is_null = true;
        } else if (val.is(Type::String)) {
            lv.is_null = false;
            lv.text = val.s;
        } else if (val.is(Type::Number)) {
            lv.is_null = false;
            lv.text = val.s;
        } else if (val.is(Type::Bool)) {
            lv.is_null = false;
            lv.text = val.b ? "true" : "false";
        } else {
            throw std::runtime_error("basalt_provenance.json: unsupported value type for " + key);
        }
        info.lineage[key] = std::move(lv);
    }
    return info;
}

void check_whitelist_env(const Adapter& adapter) {
    const char* wl_env = std::getenv("BASALT_LORA_WHITELIST_JSON");
    if (!wl_env || !*wl_env) return;
    const Path wl_path(std::u8string(wl_env, wl_env + std::char_traits<char>::length(wl_env)));
    std::error_code ec;
    require(std::filesystem::is_regular_file(wl_path, ec) && !ec,
            "BASALT_LORA_WHITELIST_JSON file does not exist or is not a regular file");
    std::ifstream wf(wl_path, std::ios::binary | std::ios::ate);
    const std::streamoff end = wf.tellg();
    require(end > 0 && bool(wf.seekg(0)), "cannot read BASALT_LORA_WHITELIST_JSON");
    const Json root = read_json_limit(wf, static_cast<uint64_t>(end), false, 4u * 1024u * 1024u, true);

    const Json* entries = nullptr;
    if (root.is(Type::Array)) {
        entries = &root;
    } else {
        if (const auto* req_base = root.get("base_model_sha256"); req_base && !req_base->is(Type::Null)) {
            require(req_base->is(Type::String), "whitelist: base_model_sha256 must be a string");
            const std::string exp = normalize_sha256(req_base->s, "whitelist base_model_sha256");
            require(!adapter.base_model_sha256.empty() && adapter.base_model_sha256 == exp,
                    "adapter rejected by BASALT_LORA_WHITELIST_JSON: base_model_sha256 mismatch");
        }
        if (const auto* req_orig = root.get("required_training_origin"); req_orig && !req_orig->is(Type::Null)) {
            require(req_orig->is(Type::String), "whitelist: required_training_origin must be a string");
            require(adapter.training_origin == req_orig->s,
                    "adapter rejected by BASALT_LORA_WHITELIST_JSON: training_origin mismatch");
        }
        if (const auto* allowed_shas = root.get("allowed_safetensors_sha256s");
            allowed_shas && !allowed_shas->is(Type::Null)) {
            require(allowed_shas->is(Type::Array), "whitelist: allowed_safetensors_sha256s must be an array");
            bool sha_found = false;
            for (const auto& item : allowed_shas->items) {
                require(item.is(Type::String), "whitelist: allowed_safetensors_sha256s entry must be string");
                if (normalize_sha256(item.s, "whitelist sha256") == adapter.content_sha256) {
                    sha_found = true;
                    break;
                }
            }
            require(sha_found, "adapter rejected by BASALT_LORA_WHITELIST_JSON: safetensors SHA-256 not allowed");
        }
        entries = root.get("allowed_adapters");
        require(entries && entries->is(Type::Array), "whitelist: missing allowed_adapters array");
    }

    for (const auto& entry : entries->items) {
        require(entry.is(Type::Object), "whitelist: entry must be a JSON object");
        // Content SHA-256 is required on every whitelist entry.
        const std::string entry_sha = read_synonym_sha256(
            entry, {"adapter_model_safetensors_sha256", "content_sha256", "adapter_model_sha256"},
            "whitelist content_sha256", true);
        if (entry_sha != adapter.content_sha256) continue;

        if (const auto* v = entry.get("adapter_name"); v && !v->is(Type::Null)) {
            require(v->is(Type::String), "whitelist: adapter_name must be a string");
            if (adapter.published_adapter_name != v->s) continue;
        }
        if (const auto* v = entry.get("published_generation_id"); v && !v->is(Type::Null)) {
            if (adapter.published_generation_id != parse_pos_u64_json(*v, "whitelist published_generation_id")) continue;
        } else if (const auto* v2 = entry.get("generation_id"); v2 && !v2->is(Type::Null)) {
            if (adapter.published_generation_id != parse_pos_u64_json(*v2, "whitelist generation_id")) continue;
        }
        if (const auto* v = entry.get("training_origin"); v && !v->is(Type::Null)) {
            require(v->is(Type::String), "whitelist: training_origin must be a string");
            if (adapter.training_origin != v->s) continue;
        }
        if (const auto* v = entry.get("base_model_sha256"); v && !v->is(Type::Null)) {
            require(v->is(Type::String), "whitelist: base_model_sha256 must be a string");
            if (adapter.base_model_sha256 != normalize_sha256(v->s, "whitelist entry base_model_sha256")) continue;
        }
        if (const auto* v = entry.get("adapter_config_sha256"); v && !v->is(Type::Null)) {
            require(v->is(Type::String), "whitelist: adapter_config_sha256 must be a string");
            if (adapter.adapter_config_sha256 != normalize_sha256(v->s, "whitelist entry adapter_config_sha256")) continue;
        }
        if (const auto* v = entry.get("expected_effective_gdn_channel_order"); v && !v->is(Type::Null)) {
            require(v->is(Type::String), "whitelist: expected_effective_gdn_channel_order must be a string");
            if (adapter.effective_gdn_channel_order != v->s) continue;
        }
        return;  // Exact match!
    }
    throw std::runtime_error("adapter rejected by BASALT_LORA_WHITELIST_JSON: no matching whitelisted entry for " +
                             Json::quote(adapter.published_adapter_name) + " sha256=" +
                             adapter.content_sha256.substr(0, 16));
}

void add_target(Config& c, const Json& entry, bool parameter) {
    require(entry.is(Type::String), "expected a string in LoRA targets");
    View name = entry.s;
    const bool qualified = text_layers(name);
    const int layer = qualified ? take_layer(name) : -1;
    Target t;
    if (parameter) {
        require(name == routed.name || (!qualified && name == "experts.down_proj"),
                "target_parameters only supports mlp.experts.down_proj");
        t = routed.target;
    } else {
        t = module(name, !qualified).target;
    }
    if (qualified) {
        require(applies(layer, t) && (parameter || c.layers.empty() || c.layers.contains(layer)),
                "module incompatible with declared layer: " + Json::quote(entry.s.substr(0, 100)));
        require(c.exact.emplace(layer, t).second, "duplicate qualified LoRA target");
    } else {
        require(c.targets.insert(t).second, "duplicate LoRA target");
    }
}

Config config(const Path& dir) {
    uint64_t bytes;
    auto file = open_file(dir, "adapter_config.json", bytes);
    const auto obj = read_json(file, bytes, false);
    require(field(obj, "peft_type", Type::String).s == "LORA", "expected peft_type=LORA");
    {
        auto id = field(obj, "base_model_name_or_path", Type::String).s;
        for (char& c : id) {
            if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            if (c == '\\') c = '/';
        }
        while (!id.empty() && id.back() == '/') id.pop_back();
        constexpr View cache = "models--qwen--qwen4-35b-a3b/snapshots/";
        const auto pos = id.rfind(cache);
        const bool snapshot = pos != std::string::npos && (!pos || id[pos - 1] == '/') &&
                id.size() == pos + cache.size() + 40 &&
                id.find_first_not_of("0123456789abcdef", pos + cache.size()) == std::string::npos;
        const auto slash = id.rfind('/');
        const View tail = slash == std::string::npos ? View(id) : View(id).substr(slash + 1);
        const bool named_qwen4 = tail == "qwen4-35b-a3b" || tail.starts_with("qwen4-35b-a3b-") ||
                                 tail.starts_with("qwen4-35b-a3b_");
        require(id.find('\0') == std::string::npos && (named_qwen4 || snapshot),
                "base_model_name_or_path is not Qwen4-35B-A3B");
    }
    if (const auto* b = obj.get("bias")) require(b->s == "none", "LoRA bias is unsupported");
    if (const auto* init = obj.get("init_lora_weights"))
        require(init->is(Type::Bool) || init->s == "gaussian", "unsupported init_lora_weights (requires original base)");
    for (const auto& [key, v] : obj.members) {
        if (key.starts_with("use_") || key == "fan_in_fan_out" || key == "lora_bias" || key == "ensure_weight_tying") {
            if (!v.is(Type::Null) && !(v.is(Type::Bool) && !v.b))
                throw std::runtime_error("unsupported LoRA flag: " + Json::quote(key.substr(0, 64)));
        }
    }
    for (const char* key : {"modules_to_save", "layer_replication",
                            "alora_invocation_tokens", "trainable_token_indices", "exclude_modules", "arrow_config",
                            "kasa_config", "monteclora_config", "velora_config", "astra_config", "loftq_config",
                            "corda_config", "megatron_config"}) {
        const auto* v = obj.get(key);
        require(!v || v->is(Type::Null) || (v->is(Type::Object) && v->members.empty()) ||
                (v->is(Type::Array) && v->items.empty()), std::string("unsupported ") + key);
    }
    Config c{};
    c.rank = rank_value(field(obj, "r", Type::Number));
    c.alpha = alpha_value(field(obj, "lora_alpha", Type::Number));
    if (const auto* order = obj.get("gdn_channel_order"); order && !order->is(Type::Null)) {
        require(order->is(Type::String), "gdn_channel_order must be a string");
        c.gdn_channel_order = order->s;
        validate_gdn_channel_order(c.gdn_channel_order);
    }
    c.ranks = patterns(obj, "rank_pattern", rank_value);
    c.alphas = patterns(obj, "alpha_pattern", alpha_value);
    if (const auto* pattern = obj.get("layers_pattern"))
        require(pattern->is(Type::Null) || pattern->s == "layers", "unsupported layers_pattern");
    if (const auto* layers = obj.get("layers_to_transform"); layers && !layers->is(Type::Null)) {
        if (layers->is(Type::Number)) c.layers.insert(layer_index(number(*layers)));
        else {
            require(layers->is(Type::Array) && !layers->items.empty(), "invalid layers_to_transform");
            for (const auto& l : layers->items)
                require(c.layers.insert(layer_index(number(l))).second, "duplicate layers_to_transform entry");
        }
    }
    for (bool parameter : {false, true}) {
        const auto* entries = obj.get(parameter ? "target_parameters" : "target_modules");
        if (!entries || entries->is(Type::Null)) continue;
        require(entries->is(Type::Array), "expected an array of LoRA targets");
        if (parameter && !entries->items.empty()) {
            if (const auto* d = obj.get("lora_dropout"))
                require(d->is(Type::Number) && d->as_double() == 0, "target_parameters requires zero dropout");
        }
        for (const auto& entry : entries->items) add_target(c, entry, parameter);
    }
    require(!c.targets.empty() || !c.exact.empty(), "empty target_modules and target_parameters");
    for (const auto& key : c.exact)
        require(!c.targets.contains(key.second), "overlapping qualified and generic LoRA targets");
    for (int l : c.layers) {
        for (auto t : c.targets) if (t != routed.target && applies(l, t)) c.exact.emplace(l, t);
    }
    return c;
}

const Module& tensor_module(View name, int& layer, bool& is_a, View& prefix) {
    auto s = name;
    require(text_layers(s), "unknown tensor prefix (expected text layers)");
    auto root = name.substr(0, name.size() - s.size());
    require(prefix.empty() || prefix == root, "mixed tensor prefixes");
    prefix = root;
    layer = take_layer(s);
    constexpr View a = ".lora_A.weight", b = ".lora_B.weight";
    is_a = s.ends_with(a);
    require(is_a || s.ends_with(b), "expected lora_A.weight or lora_B.weight");
    s.remove_suffix(a.size());
    const auto& m = s == "mlp.experts" ? routed : module(s, false);
    require(applies(layer, m.target), "projection does not belong to this text layer");
    return m;
}

struct Matrix {
    int64_t begin, end;
    View dtype;
    std::vector<float>* dst;
    bool interleaved;
};

Matrix matrix(const Json& desc, Projection& p, bool a) {
    require(desc.is(Type::Object) && desc.members.size() == 3, "invalid safetensors descriptor");
    const View dtype = field(desc, "dtype", Type::String).s;
    require(dtype == "F16" || dtype == "BF16" || dtype == "F32", "expected F16, BF16 or F32");
    const auto& shape = field(desc, "shape", Type::Array).items;
    const bool experts = p.target == routed.target;
    const int packed_rank = p.rank * (experts ? kExperts : 1);
    const int rows = a ? packed_rank : p.out, cols = a ? p.in : packed_rank;
    require(shape.size() == 2 && number(shape[0]) == rows && number(shape[1]) == cols,
            "wrong tensor shape: expected [" + std::to_string(rows) + "," + std::to_string(cols) + "]");
    const auto& offsets = field(desc, "data_offsets", Type::Array).items;
    require(offsets.size() == 2, "invalid data_offsets");
    Matrix m{number(offsets[0]), number(offsets[1]), dtype, a ? &p.a : &p.b, experts && !a};
    require(m.end - m.begin == rows * cols * (dtype == "F32" ? 4 : 2), "tensor byte count does not match shape");
    return m;
}

template<class T, class Decode>
void decode_matrix(std::ifstream& f, const Matrix& m, Decode decode) {
    auto& dst = *m.dst;
    dst.resize((size_t) (m.end - m.begin) / sizeof(T));
    if constexpr (std::is_same_v<T, float>) {
        if (!m.interleaved) {
            require(bool(f.read(reinterpret_cast<char*>(dst.data()), m.end - m.begin)), "truncated F32 data");
            return;
        }
    }
    constexpr size_t block = 32768;
    static_assert(block % kExperts == 0);
    std::vector<T> buf(std::min(block, dst.size()));
    for (size_t i = 0; i < dst.size(); i += block) {
        const size_t count = std::min(block, dst.size() - i);
        require(bool(f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) (count * sizeof(T)))),
                "truncated LoRA factor data");
        if (m.interleaved) {
            for (size_t e = 0; e < kExperts; ++e) {
                auto* out = dst.data() + e * (dst.size() / kExperts) + i / kExperts;
                for (size_t j = e; j < count; j += kExperts) *out++ = decode(buf[j]);
            }
        } else {
            std::transform(buf.begin(), buf.begin() + count, dst.begin() + i, decode);
        }
    }
}

void read_matrix(std::ifstream& f, const Matrix& m) {
    if (m.dtype == "F32") decode_matrix<float>(f, m, [](float v) { return v; });
    else decode_matrix<uint16_t>(f, m, m.dtype == "F16" ? fp16_to_fp32 : bf16_to_fp32);
    for (float x : *m.dst) if (!std::isfinite(x)) throw std::runtime_error("nonfinite LoRA weight");
}

Adapter weights(const Path& dir, Config c, size_t max_bytes, const ProvenanceInfo& prov,
                const std::string& expected_base_sha256,
                const std::string& actual_st_sha, const std::string& actual_cfg_sha) {
    uint64_t bytes, n = 0;
    auto file = open_file(dir, "adapter_model.safetensors", bytes);
    require(bytes >= sizeof n && bool(file.read(reinterpret_cast<char*>(&n), sizeof n)) && n <= bytes - sizeof n,
            "invalid header size");
    const auto header = read_json(file, n, true);
    std::map<Key, Projection> pairs;
    std::set<Target> present;
    std::vector<Matrix> matrices;
    View prefix;

    std::string meta_base_sha;
    std::string meta_training_origin;
    std::string meta_adapter_name;
    uint64_t meta_generation_id = 0;
    bool meta_has_generation_id = false;
    std::string meta_gdn_order;
    std::map<std::string, std::string> meta_lineage;

    auto set_unique_str = [](std::string& slot, const std::string& val, const char* label) {
        if (!slot.empty()) {
            require(slot == val, std::string("safetensors __metadata__: conflicting synonyms for ") + label);
        }
        slot = val;
    };

    for (const auto& [name, desc] : header.members) {
        if (name == "__metadata__") {
            require(desc.is(Type::Object), "invalid safetensors metadata");
            for (const auto& kv : desc.members) {
                require(kv.second.is(Type::String), "non-string metadata");
                const View k = kv.first;
                const std::string& val = kv.second.s;
                if (k == "basalt_base_model_sha256" || k == "base_model_sha256" ||
                    k == "basalt_base_sha256" || k == "base_sha256") {
                    const std::string norm = normalize_sha256(val, "safetensors __metadata__ base_model_sha256");
                    require(!is_all_zero_sha256(norm),
                            "safetensors __metadata__: base_model_sha256 is all zeros (unverified base)");
                    set_unique_str(meta_base_sha, norm, "base_model_sha256");
                } else if (k == "basalt_training_origin" || k == "training_origin") {
                    require(!val.empty(), "safetensors __metadata__: empty training_origin");
                    set_unique_str(meta_training_origin, val, "training_origin");
                } else if (k == "basalt_adapter_name" || k == "adapter_name") {
                    require(!val.empty(), "safetensors __metadata__: empty adapter_name");
                    set_unique_str(meta_adapter_name, val, "adapter_name");
                } else if (k == "basalt_generation_id" || k == "generation_id") {
                    const uint64_t parsed = parse_pos_u64_string(val, "safetensors __metadata__ generation_id");
                    if (meta_has_generation_id) {
                        require(meta_generation_id == parsed,
                                "safetensors __metadata__: conflicting synonyms for generation_id");
                    }
                    meta_generation_id = parsed;
                    meta_has_generation_id = true;
                } else if (k == "adapter_config_sha256" || k == "basalt_adapter_config_sha256") {
                    const std::string meta_cfg = normalize_sha256(val, "safetensors __metadata__ adapter_config_sha256");
                    require(meta_cfg == actual_cfg_sha,
                            "safetensors __metadata__: adapter_config_sha256 digest mismatch");
                    if (!prov.adapter_config_sha256.empty()) {
                        require(meta_cfg == prov.adapter_config_sha256,
                                "safetensors __metadata__ adapter_config_sha256 disagrees with basalt_provenance.json");
                    }
                } else if (k == "basalt_gdn_channel_order" || k == "gdn_channel_order") {
                    validate_gdn_channel_order(val);
                    set_unique_str(meta_gdn_order, val, "gdn_channel_order");
                } else if (k.starts_with("basalt_resumed_from_")) {
                    const std::string stripped(k.substr(sizeof("basalt_") - 1));
                    meta_lineage[stripped] = val;
                } else if (k == "basalt_parent_adapter_sha256") {
                    meta_lineage["parent_adapter_sha256"] = val;
                }
            }
            continue;
        }
        try {
            int layer;
            bool a;
            const auto& mod = tensor_module(name, layer, a, prefix);
            const auto t = mod.target;
            const Key key{layer, t};
            require(c.exact.contains(key) || ((t == routed.target || c.layers.empty()) && c.targets.contains(t)),
                    "tensor not declared by config");
            auto& p = pairs[key];
            if (!p.rank) {
                View root = prefix;
                strip(root, "base_model.model.");
                const auto path = std::string(root) + std::to_string(layer) + "." + std::string(mod.name);
                p.layer = layer;
                p.target = t;
                p.rank = resolve(c.ranks, path, c.rank);
                p.scale = resolve(c.alphas, path, c.alpha) / (float) p.rank;
                require(std::isfinite(p.scale) && p.scale > 0, "invalid LoRA scale");
                p.in = mod.in;
                p.out = mod.out;
            }
            matrices.push_back(matrix(desc, p, a));
            present.insert(t);
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(Json::quote(name.substr(0, 160)) + ": " + e.what());
        }
    }

    // Cross-validate safetensors __metadata__ against expected_base_sha256 and basalt_provenance.json.
    if (!meta_base_sha.empty() && !expected_base_sha256.empty()) {
        const auto exp = normalize_sha256(expected_base_sha256, "expected_base_sha256");
        require(meta_base_sha == exp,
                "safetensors __metadata__: base_model_sha256 mismatch against loaded base checkpoint");
    }
    if (prov.present) {
        require(!meta_base_sha.empty() && meta_base_sha == prov.base_model_sha256,
                "safetensors __metadata__ missing or conflicting basalt_base_model_sha256 vs basalt_provenance.json");
        require(!meta_training_origin.empty() && meta_training_origin == prov.training_origin,
                "safetensors __metadata__ missing or conflicting basalt_training_origin vs basalt_provenance.json");
        require(!meta_adapter_name.empty() && meta_adapter_name == prov.adapter_name,
                "safetensors __metadata__ missing or conflicting basalt_adapter_name vs basalt_provenance.json");
        require(meta_has_generation_id && meta_generation_id == prov.published_generation_id,
                "safetensors __metadata__ missing or conflicting basalt_generation_id vs basalt_provenance.json");

        // Enforce 1:1 cross-consistency of resumed_from_* and parent_adapter_sha256 lineage fields.
        // JSON null corresponds to empty string "" (or "none"/"null") in safetensors __metadata__.
        std::set<std::string> all_lineage_keys;
        for (const auto& [lk, _] : prov.lineage) all_lineage_keys.insert(lk);
        for (const auto& [lk, _] : meta_lineage) all_lineage_keys.insert(lk);
        for (const auto& lk : all_lineage_keys) {
            const auto pit = prov.lineage.find(lk);
            const auto mit = meta_lineage.find(lk);
            require(pit != prov.lineage.end() && mit != meta_lineage.end(),
                    "provenance/metadata resume lineage key mismatch (missing on one side): " + lk);
            const LineageValue& pv = pit->second;
            const std::string& mv = mit->second;
            if (pv.is_null) {
                const std::string mv_l = ascii_lower(mv);
                require(mv.empty() || mv_l == "none" || mv_l == "null",
                        "provenance/metadata resume lineage conflict for " + lk + ": JSON null vs __metadata__=" +
                        Json::quote(mv.substr(0, 64)));
            } else {
                const bool is_sha = View(lk).ends_with("_sha256");
                const bool eq = is_sha ? (ascii_lower(pv.text) == ascii_lower(mv)) : (pv.text == mv);
                require(eq, "provenance/metadata resume lineage conflict for " + lk + ": prov=" +
                        Json::quote(pv.text.substr(0, 64)) + " vs __metadata__=" + Json::quote(mv.substr(0, 64)));
            }
        }
    }

    // A single prefix, canonical decimal layer indices and unique JSON keys leave at most one A and one B per pair.
    require(matrices.size() == pairs.size() * 2, "missing LoRA factor");
    for (Target t : c.targets) require(present.contains(t), "missing declared LoRA target");
    for (const auto& key : c.exact)
        require(pairs.contains(key), "missing declared projection on layer " + std::to_string(key.first));
    for (const auto& r : c.ranks) require(r.matched, "unmatched rank_pattern: " + r.key);
    for (const auto& a : c.alphas) require(a.matched, "unmatched alpha_pattern: " + a.key);
    std::sort(matrices.begin(), matrices.end(), [](const Matrix& x, const Matrix& y) { return x.begin < y.begin; });
    int64_t end = 0;
    uint64_t fp32_bytes = 0;
    for (const auto& m : matrices) {
        require(m.begin == end, "gap or overlap in safetensors data");
        end = m.end;
        fp32_bytes += (uint64_t) (m.end - m.begin) * (m.dtype == "F32" ? 1 : 2);
    }
    require(fp32_bytes <= max_bytes, "adapter needs " + std::to_string(fp32_bytes) +
            " bytes of FP32 factors; available budget " + std::to_string(max_bytes));
    require((uint64_t) end == bytes - sizeof n - n, "truncated or trailing safetensors data");
    for (const auto& m : matrices) read_matrix(file, m);

    const std::string resolved_origin = !prov.training_origin.empty() ? prov.training_origin : meta_training_origin;
    const std::string resolved_base = !prov.base_model_sha256.empty() ? prov.base_model_sha256 : meta_base_sha;
    const std::string resolved_name = !prov.adapter_name.empty() ? prov.adapter_name : meta_adapter_name;
    const uint64_t resolved_pub_gen = prov.present ? prov.published_generation_id
                                                   : (meta_has_generation_id ? meta_generation_id : 0ull);

    // Reconcile explicit gdn_channel_order across adapter_config.json, basalt_provenance.json, and __metadata__.
    std::string effective_gdn_order;
    for (const std::string& candidate : {c.gdn_channel_order, prov.gdn_channel_order, meta_gdn_order}) {
        if (candidate.empty()) continue;
        if (!effective_gdn_order.empty()) {
            require(effective_gdn_order == candidate,
                    "conflicting gdn_channel_order across adapter_config.json, basalt_provenance.json, and __metadata__");
        }
        effective_gdn_order = candidate;
    }
    // Critical GDN column-order rule:
    // - Explicit gdn_channel_order is always obeyed.
    // - Absent gdn_channel_order + verified training_origin == "basalt_native_quantized_scratch":
    //   R2 trained GdnOut directly on Basalt's GGUF-interleaved norm_out and exported native columns (ZERO permute!).
    // - Absent gdn_channel_order otherwise (external HF PEFT):
    //   apply HF -> GGUF interleaved head permutation gdn_block_source(32, 16) = [0,2,...,30,1,3,...,31].
    if (effective_gdn_order.empty()) {
        if (resolved_origin == "basalt_native_quantized_scratch") {
            effective_gdn_order = "gguf_interleaved_native";
        } else {
            effective_gdn_order = "hf_sequential";
        }
    }

    Adapter adapter;
    adapter.content_sha256 = actual_st_sha;
    adapter.adapter_config_sha256 = actual_cfg_sha;
    adapter.base_model_sha256 = resolved_base;
    adapter.published_adapter_name = resolved_name;
    adapter.published_generation_id = resolved_pub_gen;
    adapter.training_origin = resolved_origin;
    adapter.effective_gdn_channel_order = effective_gdn_order;

    // Enforce optional strict round whitelist BEFORE moving tensors out.
    check_whitelist_env(adapter);

    for (auto& pair : pairs) {
        auto& p = pair.second;
        if (p.target == Target::GdnOut && effective_gdn_order == "hf_sequential") {
            std::vector<float> permuted(p.a.size());
            require(p.in == r1::kA3bGdnVHeads * r1::kA3bGdnHeadDim &&
                    r1::permute_gdn_lora_a_hf_to_gguf(p.a.data(), permuted.data(), p.rank),
                    "GDN out_proj lora_A channel permutation failed");
            p.a.swap(permuted);
        }
        adapter.projections.push_back(std::move(p));
    }
    return adapter;
}

}  // namespace

bool load_peft(const std::string& directory, Adapter& out, std::string& err) {
    return load_peft(directory, out, err, 512u << 20, {});
}

bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes) {
    return load_peft(directory, out, err, max_bytes, {});
}

bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes,
               const std::string& expected_base_sha256) {
    try {
        require(!directory.empty() && directory.find('\0') == std::string::npos, "invalid adapter directory");
        const Path dir(std::u8string(directory.begin(), directory.end()));
        check_no_temp_files(dir);
        Config cfg = config(dir);
        const std::string actual_cfg_sha = sha256_file(dir / "adapter_config.json");
        const std::string actual_st_sha = sha256_file(dir / "adapter_model.safetensors");
        ProvenanceInfo prov = check_provenance_file(dir, expected_base_sha256, actual_st_sha, actual_cfg_sha);
        out = weights(dir, std::move(cfg), max_bytes, prov, expected_base_sha256, actual_st_sha, actual_cfg_sha);
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("LoRA: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::qwen4exp::lora
