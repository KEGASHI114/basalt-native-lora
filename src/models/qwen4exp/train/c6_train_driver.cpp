// c6_train_driver.cpp
// (C6): Native Basalt Fresh-From-Scratch Dual-LoRA Training Driver.
//
// Core architectural guarantees:
//   1. Frozen clean Qwen4-35B-A3B-MXFP8 base (`70435cde...`), 100% VRAM resident experts
//      (`ar_on() == true`), RAM PLE, exact unscreened `i8p` head (`head_keep == 0`), FP32
//      internal LoRA A/B projections ONLY (ZERO BF16, ZERO external classifier head,
//      ZERO external trainer).
//   2. Fresh-from-scratch initialization (`rank=8`, `alpha=16`, identical fixed seed `3407`,
//      exact zero `B` so step-0 delta == 0.0). Hard refusal of ANY warm-start or prior-run
//      adapter/checkpoint. Only same-task recovery checkpoints matching `task_run_id`
//      and `adapter_name` inside `allowed_same_task_ckpt_root` are permitted.
//   3. 100% `high`-only live in-RAM prefix generation on `Verifier` using current live VRAM
//      LoRA weights (updated in place after every AdamW step; ZERO second GPU process, ZERO
//      model reload, ZERO thinking text or thinking token IDs persisted anywhere).
//   4. Boundary forward parity check between generation-side exact logits and training-side
//      taped eager forward at the exact post-</think> (+ up to 8 whitespace gap tokens)
//      first-action decision boundary, before target action token input.
//   5. Exact 2-candidate cross-entropy loss (`local_t1_decision_boundary_objective`,
//      prefix state stop-gradient) over real legal candidate logits `[z_A, z_B]` from `lm_head`,
//      while logging full-vocab `248,320` legal mass `P(A)+P(B)` at every valid sample.
//   6. Honest missing-boundary accounting: truncated/unclosed samples are skipped without
//      fabricating scores, retrying, or resampling; micro-batch gradients average strictly over
//      valid samples in the batch (skipping AdamW if 0 valid samples).
//   7. Honest per-step wall-clock breakdown (`prefix_gen_ms`, `train_fwd_bwd_ms`, `optim_step_ms`,
//      `total_step_ms`, separate `model_startup_ms`) + `peak_vram_mib`, ZERO assumed startup
//      subtraction, fixed final step lock (NEVER cherry-picking intermediate checkpoints),
//      and ReGo PEFT export stamped with `gdn_channel_order = "gguf_interleaved_native"`.
#include "basalt/models/qwen4exp/train/c6_train_driver.hpp"

#include "basalt/models/qwen4exp/train/basalt_lora_backprop.hpp"
#include "basalt/models/qwen4exp/train/c8_loss_and_phase.hpp"
#include "basalt/models/qwen4exp/train/lora_adamw.hpp"
#include "basalt/models/qwen4exp/train/lora_checkpoint.hpp"
#include "basalt/models/qwen4exp/train/train_tape_helpers.hpp"

#include "../load/context.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace basalt::models::qwen4exp::train {
namespace {

namespace fs = std::filesystem;
namespace l4 = basalt::models::qwen4exp::lora::train;
using SteadyClock = std::chrono::steady_clock;

constexpr int32_t kQwen4TokenA = 32;
constexpr int32_t kQwen4TokenB = 33;
constexpr int32_t kQwen4LeadingSpaceA = 357;
constexpr int32_t kQwen4LeadingSpaceB = 417;
constexpr int32_t kQwen4PadId = 248044;
constexpr int32_t kQwen4EosId = 248046;
constexpr int32_t kQwen4OpenThinkId = 248068;
constexpr int32_t kQwen4CloseThinkId = 248069;
constexpr int kDefaultMaxGapTokens = 8;
constexpr int kDefaultMaxThinkingTokens = 4096;
constexpr int kDefaultMaxKvCells = 8192;
constexpr uint64_t kDefaultTrainingSeed = 3407ULL;
constexpr double kFrozenForwardParityTol = 1e-4;
constexpr const char* kC6CommitPrefix = "bc-3407-15-c6-native:";
constexpr const char* kC8CommitPrefix = "bc-3407-16-c8-native:";
constexpr const char* kObjectiveScopeTag = "local_t1_decision_boundary_objective";
constexpr const char* kGdnChannelOrderNative = "gguf_interleaved_native";

int64_t current_os_pid() {
#ifdef _WIN32
    return static_cast<int64_t>(_getpid());
#else
    return static_cast<int64_t>(getpid());
#endif
}

double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double current_vram_used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b < free_b) return 0.0;
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ============================================================================
// 1. Lossless UTF-8 JSON Parser (supports full Unicode \uXXXX + surrogates)
// ============================================================================

struct JVal {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_obj() const { return type == Type::Object; }
    bool is_arr() const { return type == Type::Array; }
    bool is_str() const { return type == Type::String; }
    bool is_num() const { return type == Type::Number; }
    bool is_bool() const { return type == Type::Bool; }

    const JVal* get(const std::string& k) const {
        if (!is_obj()) return nullptr;
        const auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k);
        return (v && v->is_str()) ? v->str : def;
    }
    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        const JVal* v = get(k);
        return (v && v->is_num()) ? static_cast<int64_t>(std::llround(v->num)) : def;
    }
    double get_f64(const std::string& k, double def = 0.0) const {
        const JVal* v = get(k);
        return (v && v->is_num()) ? v->num : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JVal* v = get(k);
        return (v && v->is_bool()) ? v->b : def;
    }
};

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters after JSON root";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_hex4(uint32_t& cp, std::string& err) {
        if (pos_ + 4 > s_.size()) {
            err = "short \\u escape";
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
            else {
                err = "invalid hex digit in \\u escape";
                return false;
            }
        }
        cp = v;
        return true;
    }

    bool parse_value(JVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected EOF in JSON"; return false; }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            out = JVal{};
            out.type = JVal::Type::String;
            return parse_string(out.str, err);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; out = JVal{}; out.type = JVal::Type::Bool; out.b = true; return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; out = JVal{}; out.type = JVal::Type::Bool; out.b = false; return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; out = JVal{}; out.type = JVal::Type::Null; return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number(out, err);
        err = std::string("unexpected char in JSON: ") + c;
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "unterminated escape"; return false; }
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp, err)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo, err)) return false;
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                }
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: err = "invalid JSON escape"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(JVal& out, std::string& err) {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        const double val = std::strtod(start, &end);
        if (end == start || !std::isfinite(val)) {
            err = "invalid JSON number";
            return false;
        }
        pos_ = static_cast<size_t>(end - s_.c_str());
        out = JVal{};
        out.type = JVal::Type::Number;
        out.num = val;
        return true;
    }

    bool parse_array(JVal& out, std::string& err) {
        ++pos_;
        out = JVal{};
        out.type = JVal::Type::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        for (;;) {
            JVal elem;
            if (!parse_value(elem, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) { err = "unterminated array"; return false; }
            if (s_[pos_] == ']') { ++pos_; return true; }
            if (s_[pos_] != ',') { err = "expected ',' or ']' in array"; return false; }
            ++pos_;
        }
    }

    bool parse_object(JVal& out, std::string& err) {
        ++pos_;
        out = JVal{};
        out.type = JVal::Type::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            if (out.obj.count(key) != 0u) {
                err = "duplicate JSON object key: " + key;
                return false;
            }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':' in object"; return false; }
            ++pos_;
            JVal val;
            if (!parse_value(val, err)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) { err = "unterminated object"; return false; }
            if (s_[pos_] == '}') { ++pos_; return true; }
            if (s_[pos_] != ',') { err = "expected ',' or '}' in object"; return false; }
            ++pos_;
        }
    }

    std::string s_;
    size_t pos_ = 0;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_opt_str(bool present, const std::string& s) {
    if (!present) return "null";
    return "\"" + json_escape(s) + "\"";
}

std::string fmt_f64(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return std::string(buf);
}

bool read_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open file: " + path; return false; }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

bool write_text_file_atomic(const std::string& path, const std::string& text, std::string& err) {
    const fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    return l4::write_bytes_atomic(path, text.data(), text.size(), err);
}

bool append_line_fsync(const std::string& path, const std::string& line, std::string& err) {
    const fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::FILE* fp = std::fopen(path.c_str(), "ab");
    if (!fp) {
        err = "cannot open for append: " + path;
        return false;
    }
    const std::string payload = line + "\n";
    const size_t nw = std::fwrite(payload.data(), 1, payload.size(), fp);
    const bool flush_ok = (std::fflush(fp) == 0);
#ifndef _WIN32
    const bool sync_ok = (fsync(fileno(fp)) == 0);
#else
    const bool sync_ok = true;
#endif
    const bool close_ok = (std::fclose(fp) == 0);
    if (nw != payload.size() || !flush_ok || !sync_ok || !close_ok) {
        err = "append/fsync failed on: " + path;
        return false;
    }
    return true;
}

// ============================================================================
// 2. Hard No-Old-Weight / No-BF16 / No-External-Head Guards
// ============================================================================

bool has_forbidden_old_weight_pattern(const std::string& path_str, std::string& hit) {
    const std::string low = to_lower_ascii(path_str);
    static const char* kForbidden[] = {
        "runs_r2", "c23_live", "c45_live", "c45_r2_live", "c6_live", "bc15_c6", "stage2b",
        "alpha_v1", "beta_v1", "alpha_v2", "v17", "v29", "v30", "v37", "v42",
        "historical", "warm_start", "bf16", "peft_seed", "external_head",
    };
    for (const char* pat : kForbidden) {
        if (low.find(pat) != std::string::npos) {
            hit = pat;
            return true;
        }
    }
    return false;
}

bool validate_c6_config_guards(const JVal& cfg, std::string& err) {
    static const char* kForbiddenKeys[] = {
        "warm_start_peft_dir", "init_from_adapter", "init_from_peft",
        "load_adapter_weights", "init_ckpt_path", "warm_start_ckpt",
        "bf16_base_path", "external_classifier_head", "logit_bias",
    };
    for (const char* k : kForbiddenKeys) {
        if (const JVal* v = cfg.get(k); v != nullptr && !v->is_null()) {
            if (v->is_str() && v->str.empty()) continue;
            if (v->is_bool() && !v->b) continue;
            err = std::string("Training config refused: forbidden config key present: ") + k;
            return false;
        }
    }
    if (cfg.get_bool("use_bf16", false) || cfg.get_bool("bf16", false)) {
        err = "Training config refused: BF16 is strictly forbidden";
        return false;
    }
    if (cfg.get_bool("enable_thinking", true) == false) {
        err = "Training config refused: enable_thinking=false is strictly forbidden (100% high only)";
        return false;
    }
    const std::string eff = cfg.get_str("reasoning_effort", "high");
    if (eff != "high") {
        err = "Training config refused: reasoning_effort must be 'high', got '" + eff + "'";
        return false;
    }
    if (const JVal* fpt = cfg.get("forward_parity_tol"); fpt != nullptr && !fpt->is_null()) {
        if (!fpt->is_num() || !std::isfinite(fpt->num) || fpt->num <= 0.0 || fpt->num > kFrozenForwardParityTol) {
            err = "Training config refused: forward_parity_tol must be finite in (0, 1e-4]; 1e-3 or looser is strictly forbidden";
            return false;
        }
    }
    if (const JVal* gzt = cfg.get("gate1_zero_tol"); gzt != nullptr && !gzt->is_null()) {
        if (!gzt->is_num() || !std::isfinite(gzt->num) || gzt->num != 0.0) {
            err = "Training config refused: gate1_zero_tol must be exact 0.0 (relaxing zero-init/disable parity is strictly forbidden)";
            return false;
        }
    }
    const std::string resume_ckpt = cfg.get_str("resume_ckpt_path", "");
    if (!resume_ckpt.empty()) {
        if (!cfg.get_bool("allow_same_task_resume", false)) {
            err = "Training config refused: resume_ckpt_path supplied without allow_same_task_resume=true";
            return false;
        }
        std::string pat;
        if (has_forbidden_old_weight_pattern(resume_ckpt, pat)) {
            err = "Training config refused: resume_ckpt_path matches forbidden prior-weight pattern '" + pat + "'";
            return false;
        }
        const std::string allowed_root = cfg.get_str("allowed_same_task_ckpt_root", "");
        if (allowed_root.empty()) {
            err = "Training config refused: resume_ckpt_path requires allowed_same_task_ckpt_root";
            return false;
        }
        std::error_code ec1, ec2;
        const fs::path can_ckpt = fs::weakly_canonical(fs::path(resume_ckpt), ec1);
        const fs::path can_root = fs::weakly_canonical(fs::path(allowed_root), ec2);
        if (ec1 || ec2) {
            err = "Training config refused: cannot canonicalize resume_ckpt_path or allowed_same_task_ckpt_root";
            return false;
        }
        const std::string s_ckpt = can_ckpt.generic_string();
        std::string s_root = can_root.generic_string();
        if (!s_root.empty() && s_root.back() != '/') s_root.push_back('/');
        if (s_ckpt.compare(0, s_root.size(), s_root) != 0) {
            err = "Training config refused: resume_ckpt_path escapes allowed_same_task_ckpt_root";
            return false;
        }
    }
    return true;
}

// ============================================================================
// 3. Pack Tokenizer Loader & Whitespace Gap Table (Exact Basalt Serve Parity)
// ============================================================================

struct PackTokenizerBundle {
    basalt::program::Tokenizer tok;
    std::unordered_set<int32_t> whitespace_gap_ids;
    bool ignore_merges = false;
    bool loaded = false;

    bool init_from_model_file(const basalt::core::ModelFile& model_file,
                              int64_t n_vocab,
                              std::string& err) {
        std::vector<uint8_t> vj, mj, tj, cj;
        if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, err) ||
            !basalt::core::read_range(model_file.range("tokenizer/merges.txt"), mj, err) ||
            !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, err)) {
            err = "PackTokenizerBundle: failed to read pack tokenizer tables: " + err;
            return false;
        }
        ignore_merges = true;  // Qwen4 packs default to qwen4 (ignore_merges=true)
        std::string cj_err;
        if (basalt::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, cj_err)) {
            const std::string_view jv(reinterpret_cast<const char*>(cj.data()), cj.size());
            if (jv.find("\"pre\": \"qwen4\"") != std::string_view::npos) {
                ignore_merges = true;
            } else if (jv.find("\"pre\": \"qwen35\"") != std::string_view::npos) {
                ignore_merges = false;
            }
        }
        tok.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
        tok.set_ignore_merges(ignore_merges);
        tok.set_sentencepiece(false);
        if (!tok.load(std::string_view(reinterpret_cast<const char*>(vj.data()), vj.size()),
                      std::string_view(reinterpret_cast<const char*>(mj.data()), mj.size()),
                      std::string_view(reinterpret_cast<const char*>(tj.data()), tj.size()),
                      err)) {
            err = "PackTokenizerBundle: Tokenizer::load failed: " + err;
            return false;
        }
        if (static_cast<int64_t>(tok.vocab_size()) <= kQwen4CloseThinkId ||
            static_cast<int64_t>(tok.vocab_size()) > n_vocab) {
            err = "PackTokenizerBundle: unexpected vocab_size=" + std::to_string(tok.vocab_size());
            return false;
        }
        if (tok.token_bytes(kQwen4TokenA) != "A" || tok.token_bytes(kQwen4TokenB) != "B" ||
            tok.token_bytes(kQwen4OpenThinkId) != "<think>" ||
            tok.token_bytes(kQwen4CloseThinkId) != "</think>") {
            err = "PackTokenizerBundle: Qwen4 special/action token IDs do not match pinned [32=A, 33=B, 248068=<think>, 248069=</think>]";
            return false;
        }
        whitespace_gap_ids.clear();
        for (size_t id = 0; id < tok.vocab_size(); ++id) {
            const int32_t tid = static_cast<int32_t>(id);
            if (tok.is_special(tid)) continue;
            const std::string& bytes = tok.token_bytes(tid);
            if (bytes.empty()) continue;
            bool all_ws = true;
            for (unsigned char ch : bytes) {
                if (!(ch == '\t' || ch == '\n' || ch == '\v' || ch == '\f' || ch == '\r' || ch == ' ')) {
                    all_ws = false;
                    break;
                }
            }
            if (all_ws) whitespace_gap_ids.insert(tid);
        }
        if (whitespace_gap_ids.empty()) {
            err = "PackTokenizerBundle: no whitespace gap token IDs discovered in pack vocab";
            return false;
        }
        loaded = true;
        return true;
    }

    bool encode_prompt_text(const std::string& text,
                            const std::vector<basalt::program::Tokenizer::Span>& plain_spans,
                            const std::vector<size_t>& cuts,
                            std::vector<int32_t>& out,
                            std::string& err) {
        if (!loaded) {
            err = "PackTokenizerBundle not initialized";
            return false;
        }
        out.clear();
        return tok.encode(text, /*parse_special=*/true, plain_spans, cuts, out, err);
    }
};

// ============================================================================
// 4. Model Geometry, Frozen Weight Views, Prefix Snapshot & Live VRAM Binding
// ============================================================================

TrainGeometry build_train_geometry(const basalt::core::ModelGeometry& g,
                                   const basalt::kernels::RopeScaling& rope,
                                   int64_t n_vocab) {
    TrainGeometry tg;
    tg.n_layers = static_cast<int>(g.n_layers);
    tg.qsa_interval = static_cast<int>(g.qsa_interval);
    tg.n_embd = static_cast<int>(g.n_embd);
    tg.hc = static_cast<int>(g.hc);
    tg.hc_lr = static_cast<int>(g.hc_lr);
    tg.n_head = static_cast<int>(g.n_head);
    tg.n_head_kv = static_cast<int>(g.n_head_kv);
    tg.head_dim = static_cast<int>(g.head_dim);
    tg.n_rot = static_cast<int>(g.n_rot);
    tg.rope_freq_base = rope.freq_base > 0.0 ? static_cast<float>(rope.freq_base) : 10000000.0f;
    tg.ssm_state_size = static_cast<int>(g.ssm_state_size);
    tg.ssm_k_heads = static_cast<int>(g.ssm_k_heads);
    tg.ssm_v_heads = static_cast<int>(g.ssm_v_heads);
    tg.ssm_d_conv = static_cast<int>(g.ssm_d_conv);
    tg.gdn_gate_silu = g.gdn_gate_silu;
    tg.n_expert = static_cast<int>(g.n_expert);
    tg.n_expert_used = static_cast<int>(g.n_expert_used);
    tg.n_ff = static_cast<int>(g.n_ff);
    tg.norm_topk = g.norm_topk;
    tg.n_vocab = static_cast<int>(n_vocab);
    tg.rms_eps = 1e-6f;
    return tg;
}

bool make_hc_matrix_view(const basalt::core::WeightRef* w, HcMatrixView& out,
                         std::string& err, const char* label) {
    if (!w || !w->data) {
        err = std::string("missing HC matrix: ") + label;
        return false;
    }
    out.cols = static_cast<int>(w->ne0);
    out.rows = static_cast<int>(w->ne1);
    out.srow = 0;
    if (w->fp8_scales != nullptr) {
        out.format = HcFormat::HC_FP8;
        out.codes = w->data;
        out.scales = w->fp8_scales;
        return true;
    }
    basalt::kernels::Hc8View hv;
    if (basalt::kernels::hc8_view(w->data, hv)) {
        out.format = HcFormat::HC8;
        out.codes = hv.q;
        out.scales = hv.s;
        out.srow = hv.srow;
        return true;
    }
    out.format = HcFormat::BF16;
    out.codes = w->data;
    out.scales = nullptr;
    return true;
}

bool make_hc_half_view(const basalt::core::WeightRef* wn, const basalt::core::WeightRef* wd,
                       const basalt::core::WeightRef* wu, const basalt::core::WeightRef* wi,
                       bool has_inject, HcHalfWeightsView& out,
                       std::string& err, const std::string& prefix) {
    if (!wn || !wn->data) { err = "missing " + prefix + "norm.weight"; return false; }
    out.w_norm = static_cast<const float*>(wn->data);
    if (!make_hc_matrix_view(wd, out.w_down, err, (prefix + "down.weight").c_str())) return false;
    if (!make_hc_matrix_view(wu, out.w_up, err, (prefix + "up.weight").c_str())) return false;
    out.has_inject = has_inject;
    if (has_inject) {
        if (!make_hc_matrix_view(wi, out.w_inject, err, (prefix + "inject.weight").c_str())) return false;
    } else {
        out.w_inject = HcMatrixView{};
    }
    return true;
}

bool make_q8_0_view(const basalt::core::WeightRef* w, int n_in, int n_out, Q8_0WeightView& out,
                    std::string& err, const std::string& name) {
    if (!w || !w->native_data) { err = "missing native weight: " + name; return false; }
    if (w->native_type != 8) {
        err = "expected Q8_0 (type 8) for " + name + ", got type " + std::to_string(w->native_type);
        return false;
    }
    out.data = w->native_data;
    out.n_in = n_in;
    out.n_out = n_out;
    return true;
}

bool build_all_weight_views(const basalt::core::WeightTable& wt,
                            const basalt::core::NativeHead& native_head,
                            const TrainGeometry& tg,
                            int layer_start,
                            HeadI8View& head_view,
                            HcHalfWeightsView& output_hc,
                            std::vector<LayerWeightsView>& layer_weights,
                            std::string& err) {
    if (!native_head.loaded() || native_head.i8p() == nullptr) {
        err = "C6 driver requires loaded head_i8 (i8p) native head";
        return false;
    }
    head_view.codes = static_cast<const uint8_t*>(native_head.i8p());
    head_view.scales = native_head.i8p_scales();
    head_view.n_in = native_head.n_in();
    head_view.n_out = native_head.n_out();
    head_view.packed_i8p = true;

    if (!make_hc_half_view(wt.find("output_hc_norm.weight"), wt.find("output_hc_down.weight"),
                           wt.find("output_hc_up.weight"), nullptr, false, output_hc, err, "output_hc_"))
        return false;

    const int n_taped = tg.n_layers - layer_start;
    layer_weights.assign(static_cast<size_t>(n_taped), LayerWeightsView{});
    for (int idx = 0; idx < n_taped; ++idx) {
        const int l = layer_start + idx;
        LayerWeightsView& lw = layer_weights[static_cast<size_t>(idx)];
        lw.layer = l;
        lw.is_qsa = tg.is_qsa(l);
        const basalt::core::LayerView lv(wt, l);
        const std::string blk = "blk." + std::to_string(l) + ".";

        if (!make_hc_half_view(lv.get("hc_attn_norm.weight"), lv.get("hc_attn_down.weight"),
                               lv.get("hc_attn_up.weight"), lv.get("hc_attn_inject.weight"),
                               true, lw.hc_attn, err, blk + "hc_attn_") ||
            !make_hc_half_view(lv.get("hc_ffn_norm.weight"), lv.get("hc_ffn_down.weight"),
                               lv.get("hc_ffn_up.weight"), lv.get("hc_ffn_inject.weight"),
                               true, lw.hc_ffn, err, blk + "hc_ffn_"))
            return false;

        if (lw.is_qsa) {
            if (!make_q8_0_view(lv.get("attn_q.weight"), tg.n_embd, tg.qsa_q_full_dim(), lw.w_q, err, blk + "attn_q") ||
                !make_q8_0_view(lv.get("attn_k.weight"), tg.n_embd, tg.qsa_kv_dim(), lw.w_k, err, blk + "attn_k") ||
                !make_q8_0_view(lv.get("attn_v.weight"), tg.n_embd, tg.qsa_kv_dim(), lw.w_v, err, blk + "attn_v") ||
                !make_q8_0_view(lv.get("attn_output.weight"), tg.qsa_q_dim(), tg.n_embd, lw.w_o, err, blk + "attn_output"))
                return false;
            const auto* wqn = lv.get("attn_q_norm.weight");
            const auto* wkn = lv.get("attn_k_norm.weight");
            if (!wqn || !wkn || !wqn->data || !wkn->data) {
                err = "missing q/k norm at layer " + std::to_string(l);
                return false;
            }
            lw.w_q_norm = static_cast<const float*>(wqn->data);
            lw.w_k_norm = static_cast<const float*>(wkn->data);
        } else {
            const int C = tg.gdn_conv_channels();
            const int ZV = tg.gdn_value_dim();
            if (!make_q8_0_view(lv.get("attn_qkv.weight"), tg.n_embd, C, lw.w_qkv, err, blk + "attn_qkv") ||
                !make_q8_0_view(lv.get("attn_gate.weight"), tg.n_embd, ZV, lw.w_gate, err, blk + "attn_gate") ||
                !make_q8_0_view(lv.get("ssm_out.weight"), ZV, tg.n_embd, lw.w_ssm_out, err, blk + "ssm_out"))
                return false;
            const auto* wa = lv.get("ssm_alpha.weight");
            const auto* wb = lv.get("ssm_beta.weight");
            const auto* wc = lv.get("ssm_conv1d.weight");
            const auto* wnm = lv.get("ssm_norm.weight");
            const auto* wdt = lv.get("ssm_dt.bias");
            const auto* wsa = lv.get("ssm_a");
            if (!wa || !wb || !wc || !wnm || !wdt || !wsa) {
                err = "missing GDN weight at layer " + std::to_string(l);
                return false;
            }
            lw.w_alpha = {static_cast<const uint16_t*>(wa->data), tg.n_embd, tg.ssm_v_heads};
            lw.w_beta = {static_cast<const uint16_t*>(wb->data), tg.n_embd, tg.ssm_v_heads};
            lw.w_conv = static_cast<const float*>(wc->data);
            lw.w_ssm_norm = static_cast<const float*>(wnm->data);
            lw.w_dt_bias = static_cast<const float*>(wdt->data);
            lw.w_ssm_a = static_cast<const float*>(wsa->data);
        }

        const auto* wr = lv.get("ffn_gate_inp.weight");
        const auto* wgi = lv.get("ffn_gate_inp_shexp.weight");
        if (!wr || !wgi) { err = "missing MoE router/shared gate at layer " + std::to_string(l); return false; }
        lw.w_router = {static_cast<const uint16_t*>(wr->data), tg.n_embd, tg.n_expert};
        lw.w_shared_gate_inp = {static_cast<const uint16_t*>(wgi->data), tg.n_embd, 1};
        if (!make_q8_0_view(lv.get("ffn_gate_shexp.weight"), tg.n_embd, tg.n_ff, lw.w_shared_gate, err, blk + "ffn_gate_shexp") ||
            !make_q8_0_view(lv.get("ffn_up_shexp.weight"), tg.n_embd, tg.n_ff, lw.w_shared_up, err, blk + "ffn_up_shexp") ||
            !make_q8_0_view(lv.get("ffn_down_shexp.weight"), tg.n_ff, tg.n_embd, lw.w_shared_down, err, blk + "ffn_down_shexp"))
            return false;
        lw.expert_layout = Mxfp8ExpertLayout::make(tg.n_embd, tg.n_ff);
    }
    return true;
}

inline uint64_t c6_gdn_state_floats(const basalt::core::ModelGeometry& g) {
    return static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
               static_cast<uint64_t>(g.ssm_state_size) +
           static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);
}

struct PrefixSnapshot {
    struct QsaIdxSnap {
        std::vector<float> tail;
        std::vector<float> dead;
        std::vector<float> pooled;
        int32_t block_pos = 0;
        size_t pooled_floats = 0;
    };
    std::vector<QsaIdxSnap> qsa;
    std::vector<float> ple_hist;
    int32_t ple_prev[2] = {-1, -1};
    int64_t prefix_len = 0;

    // Reusable GPU-resident snapshot of ALL GDN layers' recurrent + conv1d state (`ss.gdn_state`).
    // Mandatory because `Verifier::run(1, ...)` runs with `gdn_in_place_ == true` and mutates
    // `ss.gdn_state` in-place BEFORE `ver.commit(1)` is called!
    float* d_gdn_state = nullptr;
    size_t d_gdn_cap_bytes = 0;
    size_t gdn_saved_bytes = 0;

    PrefixSnapshot() = default;
    ~PrefixSnapshot() { release_device(); }
    PrefixSnapshot(const PrefixSnapshot&) = delete;
    PrefixSnapshot& operator=(const PrefixSnapshot&) = delete;

    PrefixSnapshot(PrefixSnapshot&& o) noexcept
        : qsa(std::move(o.qsa)),
          ple_hist(std::move(o.ple_hist)),
          prefix_len(o.prefix_len),
          d_gdn_state(o.d_gdn_state),
          d_gdn_cap_bytes(o.d_gdn_cap_bytes),
          gdn_saved_bytes(o.gdn_saved_bytes) {
        ple_prev[0] = o.ple_prev[0];
        ple_prev[1] = o.ple_prev[1];
        o.d_gdn_state = nullptr;
        o.d_gdn_cap_bytes = 0;
        o.gdn_saved_bytes = 0;
    }

    PrefixSnapshot& operator=(PrefixSnapshot&& o) noexcept {
        if (this != &o) {
            release_device();
            qsa = std::move(o.qsa);
            ple_hist = std::move(o.ple_hist);
            ple_prev[0] = o.ple_prev[0];
            ple_prev[1] = o.ple_prev[1];
            prefix_len = o.prefix_len;
            d_gdn_state = o.d_gdn_state;
            d_gdn_cap_bytes = o.d_gdn_cap_bytes;
            gdn_saved_bytes = o.gdn_saved_bytes;
            o.d_gdn_state = nullptr;
            o.d_gdn_cap_bytes = 0;
            o.gdn_saved_bytes = 0;
        }
        return *this;
    }

    void release_device() {
        if (d_gdn_state != nullptr) {
            cudaFree(d_gdn_state);
            d_gdn_state = nullptr;
        }
        d_gdn_cap_bytes = 0;
        gdn_saved_bytes = 0;
    }

    bool capture(const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
                 int64_t prefix_len_in, cudaStream_t cs, std::string& err) {
        prefix_len = prefix_len_in;
        // 1. Capture ALL GDN layers' recurrent + conv1d state D2D on stream `cs`
        gdn_saved_bytes = 0;
        if (ss.gdn_state != nullptr && ss.gdn_alloc > 0) {
            const size_t need_bytes = static_cast<size_t>(ss.gdn_alloc) *
                                      static_cast<size_t>(c6_gdn_state_floats(g)) * sizeof(float);
            if (need_bytes > d_gdn_cap_bytes) {
                release_device();
                if (cudaMalloc(&d_gdn_state, need_bytes) != cudaSuccess) {
                    err = "PrefixSnapshot::capture: cudaMalloc d_gdn_state failed";
                    return false;
                }
                d_gdn_cap_bytes = need_bytes;
            }
            if (cudaMemcpyAsync(d_gdn_state, ss.gdn_state, need_bytes,
                                cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "PrefixSnapshot::capture: GDN state D2D failed";
                return false;
            }
            gdn_saved_bytes = need_bytes;
        }

        // 2. Capture QSA indexer tails / pooled keys
        const int64_t nq = g.n_qsa_layers();
        const int64_t ID = g.idx_key_dim;
        const int64_t tail_floats = (g.idx_block - 1) * ID;
        const int64_t pooled_rows = std::min<int64_t>(prefix_len / g.idx_block + 3,
                                                      ss.qsa_states[0].max_cells / g.idx_block + 1);
        qsa.resize(static_cast<size_t>(nq));
        for (int64_t qi = 0; qi < nq; ++qi) {
            const auto& st = ss.qsa_states[qi];
            auto& dst = qsa[static_cast<size_t>(qi)];
            dst.tail.resize(static_cast<size_t>(tail_floats));
            dst.dead.resize(static_cast<size_t>(ID));
            dst.pooled_floats = static_cast<size_t>(pooled_rows * st.idx_pooled_stride);
            dst.pooled.resize(dst.pooled_floats);
            if (cudaMemcpyAsync(dst.tail.data(), st.idx_tail, dst.tail.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaMemcpyAsync(dst.dead.data(), st.idx_dead, dst.dead.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaMemcpyAsync(dst.pooled.data(), st.idx_pooled, dst.pooled.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaMemcpyAsync(&dst.block_pos, st.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
                err = "PrefixSnapshot::capture: QSA indexer D2H failed";
                return false;
            }
        }

        // 3. Capture PLE history & previous token window
        ple_prev[0] = ss.ple_prev[0];
        ple_prev[1] = ss.ple_prev[1];
        if (ss.ple.ready() && ss.ple.hist != nullptr) {
            const size_t hs = static_cast<size_t>(basalt::kernels::NG_HIST) *
                              static_cast<size_t>(basalt::kernels::ple_hc_dim());
            ple_hist.resize(hs);
            if (cudaMemcpyAsync(ple_hist.data(), ss.ple.hist, hs * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
                err = "PrefixSnapshot::capture: PLE hist D2H failed";
                return false;
            }
        } else {
            ple_hist.clear();
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "PrefixSnapshot::capture: stream sync failed";
            return false;
        }
        return true;
    }

    bool restore(basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
                 cudaStream_t cs, std::string& err) const {
        // 1. Restore ALL GDN layers' recurrent + conv1d state D2D (prevents double-stepping after Verifier::run!)
        if (gdn_saved_bytes > 0) {
            if (d_gdn_state == nullptr || ss.gdn_state == nullptr) {
                err = "PrefixSnapshot::restore: null GDN state buffer";
                return false;
            }
            const size_t expected_bytes = static_cast<size_t>(ss.gdn_alloc) *
                                          static_cast<size_t>(c6_gdn_state_floats(g)) * sizeof(float);
            if (gdn_saved_bytes != expected_bytes) {
                err = "PrefixSnapshot::restore: GDN state byte-size mismatch";
                return false;
            }
            if (cudaMemcpyAsync(ss.gdn_state, d_gdn_state, gdn_saved_bytes,
                                cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "PrefixSnapshot::restore: GDN state D2D failed";
                return false;
            }
        }

        // 2. Restore QSA indexer tails / pooled keys
        const int64_t nq = g.n_qsa_layers();
        for (int64_t qi = 0; qi < nq; ++qi) {
            const auto& st = ss.qsa_states[qi];
            const auto& src = qsa[static_cast<size_t>(qi)];
            if (cudaMemcpyAsync(st.idx_tail, src.tail.data(), src.tail.size() * sizeof(float), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(st.idx_dead, src.dead.data(), src.dead.size() * sizeof(float), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(st.idx_pooled, src.pooled.data(), src.pooled.size() * sizeof(float), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(st.idx_block_pos, &src.block_pos, sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = "PrefixSnapshot::restore: QSA indexer H2D failed";
                return false;
            }
        }

        // 3. Restore PLE history & previous token window
        ss.ple_prev[0] = ple_prev[0];
        ss.ple_prev[1] = ple_prev[1];
        if (ss.ple.ready() && ss.ple.hist != nullptr && !ple_hist.empty()) {
            if (cudaMemcpyAsync(ss.ple.hist, ple_hist.data(), ple_hist.size() * sizeof(float), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = "PrefixSnapshot::restore: PLE hist H2D failed";
                return false;
            }
        }
        return cudaStreamSynchronize(cs) == cudaSuccess;
    }
};

struct LiveDeviceBinding {
    std::map<int, float*> routed_b_t;
    std::vector<TrainLoraSlot> train_slots;

    ~LiveDeviceBinding() { release(); }
    void release() {
        for (auto& kv : routed_b_t) {
            if (kv.second) cudaFree(kv.second);
        }
        routed_b_t.clear();
        train_slots.clear();
    }

    bool sync_and_bind(const l4::LoraParamBank& bank,
                       basalt::models::qwen4exp::lora::Device& lora_dev,
                       float runtime_scale,
                       cudaStream_t cs,
                       std::string& err) {
        train_slots.clear();
        std::vector<basalt::models::qwen4exp::lora::LiveDeviceSlot> live;
        const auto& views = bank.views();
        for (size_t vi = 0; vi < views.size(); ++vi) {
            const auto& v = views[vi];
            const float eff_scale = v.desc.scale() * runtime_scale;
            if (v.desc.proj_kind == l4::ProjKind::ExpertDown) {
                float*& bt = routed_b_t[v.desc.layer_idx];
                if (!bt) {
                    if (cudaMalloc(&bt, v.desc.b_numel() * sizeof(float)) != cudaSuccess) {
                        err = "LiveDeviceBinding: cudaMalloc routed_b_t failed";
                        return false;
                    }
                }
                if (eff_scale != 0.0f) {
                    if (launch_transpose_routed_b_gpu(v.d_b, bt, v.desc.num_experts,
                                                      v.desc.out_dim, v.desc.rank, cs) != cudaSuccess) {
                        err = "LiveDeviceBinding: launch_transpose_routed_b_gpu failed";
                        return false;
                    }
                    basalt::models::qwen4exp::lora::LiveDeviceSlot ls;
                    ls.layer = v.desc.layer_idx;
                    ls.target = basalt::models::qwen4exp::lora::Target::ExpertDown;
                    ls.rank = v.desc.rank;
                    ls.scale = eff_scale;
                    ls.a = v.d_a;
                    ls.b = bt;
                    live.push_back(ls);
                }
                const size_t a_stride = static_cast<size_t>(v.desc.rank) * v.desc.in_dim;
                const size_t b_stride = static_cast<size_t>(v.desc.out_dim) * v.desc.rank;
                for (int e = 0; e < v.desc.num_experts; ++e) {
                    TrainLoraSlot ts;
                    ts.layer = v.desc.layer_idx;
                    ts.target = TrainTarget::ExpertDown;
                    ts.expert_id = e;
                    ts.rank = v.desc.rank;
                    ts.in = v.desc.in_dim;
                    ts.out = v.desc.out_dim;
                    ts.scale = eff_scale;
                    ts.active = (runtime_scale != 0.0f);
                    ts.a = v.d_a + static_cast<size_t>(e) * a_stride;
                    ts.b = v.d_b + static_cast<size_t>(e) * b_stride;
                    ts.grad_a = v.d_grad_a + static_cast<size_t>(e) * a_stride;
                    ts.grad_b = v.d_grad_b + static_cast<size_t>(e) * b_stride;
                    train_slots.push_back(ts);
                }
            } else {
                const auto tgt = static_cast<basalt::models::qwen4exp::lora::Target>(
                    static_cast<int>(v.desc.proj_kind));
                if (runtime_scale != 0.0f) {
                    basalt::models::qwen4exp::lora::LiveDeviceSlot ls;
                    ls.layer = v.desc.layer_idx;
                    ls.target = tgt;
                    ls.rank = v.desc.rank;
                    ls.scale = eff_scale;
                    ls.a = v.d_a;
                    ls.b = v.d_b;
                    live.push_back(ls);
                }
                TrainLoraSlot ts;
                ts.layer = v.desc.layer_idx;
                ts.target = static_cast<TrainTarget>(static_cast<int>(v.desc.proj_kind));
                ts.expert_id = -1;
                ts.rank = v.desc.rank;
                ts.in = v.desc.in_dim;
                ts.out = v.desc.out_dim;
                ts.scale = eff_scale;
                ts.active = (runtime_scale != 0.0f);
                ts.a = v.d_a;
                ts.b = v.d_b;
                ts.grad_a = v.d_grad_a;
                ts.grad_b = v.d_grad_b;
                train_slots.push_back(ts);
            }
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "LiveDeviceBinding: stream sync before bind failed";
            return false;
        }
        return lora_dev.bind_live_device_slots(live, err);
    }
};

// Causal single-slot live scale switcher for 3-phase mounting (`s_in, s_think, s_act`)
// and Arm E clean-BASE (`0.0f`) teacher replay. Strictly leaves SessionState (KV/GDN/conv/PLE) intact!
struct LiveScaleController {
    LiveDeviceBinding* binding = nullptr;
    const l4::LoraParamBank* bank = nullptr;
    basalt::models::qwen4exp::lora::Device* lora_dev = nullptr;
    cudaStream_t cs = nullptr;
    bool has_bound_state = false;
    float current_scale = -1.0f;

    void invalidate() {
        has_bound_state = false;
        current_scale = -1.0f;
    }

    bool apply_scale(float sc, std::string& err) {
        if (!std::isfinite(sc) || sc < 0.0f) {
            err = "LiveScaleController::apply_scale: invalid scale";
            return false;
        }
        if (has_bound_state && current_scale == sc) return true;
        bool ok = false;
        if (sc == 0.0f) {
            // Unbind all live slots -> guaranteed bit-exact 0.0 BASE (zero LoRA kernels launched!)
            ok = lora_dev->bind_live_device_slots({}, err);
        } else {
            ok = binding->sync_and_bind(*bank, *lora_dev, sc, cs, err);
        }
        if (ok) {
            has_bound_state = true;
            current_scale = sc;
        }
        return ok;
    }
};

bool parse_c8_arm_config(const JVal& cfg, c8::C8ArmConfig& out, std::string& err) {
    out = c8::C8ArmConfig{};
    const std::string arm_id = cfg.get_str("arm_id", "C6");
    if (arm_id != "C6" && !arm_id.empty()) {
        if (!c8::make_locked_c8_arm_preset(arm_id, out, err)) return false;
    } else {
        out.arm_id = "C6";
    }
    out.allow_custom_ablation = cfg.get_bool("allow_custom_ablation", false);

    if (const JVal* ps = cfg.get("phase_scales"); ps != nullptr && !ps->is_null()) {
        if (!ps->is_arr() || ps->arr.size() != 3u) {
            err = "phase_scales must be a 3-element array [s_in, s_think, s_act]";
            return false;
        }
        for (size_t i = 0; i < 3u; ++i) {
            if (!ps->arr[i].is_num()) {
                err = "phase_scales elements must be numeric";
                return false;
            }
        }
        out.phase_scales.s_in = ps->arr[0].num;
        out.phase_scales.s_think = ps->arr[1].num;
        out.phase_scales.s_act = ps->arr[2].num;
    }
    if (const JVal* lm = cfg.get("loss_mode"); lm != nullptr && !lm->is_null()) {
        if (!lm->is_str() || !c8::parse_c8_loss_mode(lm->str, out.loss_mode)) {
            err = "invalid loss_mode (expected 'ce2', 'ce2_plus_legal_mass', or 'ce2_plus_kl_ref')";
            return false;
        }
    }
    if (const JVal* lmw = cfg.get("legal_mass_weight"); lmw != nullptr && !lmw->is_null()) {
        if (!lmw->is_num()) { err = "legal_mass_weight must be numeric"; return false; }
        out.legal_mass_weight = lmw->num;
    }
    if (const JVal* klw = cfg.get("kl_ref_weight"); klw != nullptr && !klw->is_null()) {
        if (!klw->is_num()) { err = "kl_ref_weight must be numeric"; return false; }
        out.kl_ref_weight = klw->num;
    }
    if (const JVal* tc = cfg.get("teacher_replay_chunk_t"); tc != nullptr && !tc->is_null()) {
        if (!tc->is_num()) { err = "teacher_replay_chunk_t must be numeric"; return false; }
        out.teacher_replay_chunk_t = static_cast<int>(std::llround(tc->num));
    }
    return out.validate(err);
}

// ============================================================================
// 5. Dataset Loader (JSONL with pack tokenization)
// ============================================================================

struct C6TrainSample {
    int64_t schedule_idx = 0;
    int64_t epoch = 1;
    int64_t step_idx = 0;
    int64_t slot_in_batch = 0;
    std::string item_id;
    std::string input_sha256;
    std::string adapter_name;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> legal_token_ids;
    int32_t target_token_id = -1;
    int target_legal_idx = -1;
};

bool load_c6_train_jsonl(const std::string& path,
                         const std::string& expected_adapter_name,
                         PackTokenizerBundle& pack_tok,
                         std::vector<C6TrainSample>& out,
                         std::string& err) {
    std::string text;
    if (!read_text_file(path, text, err)) return false;
    out.clear();
    std::istringstream iss(text);
    std::string line;
    int line_no = 0;
    while (std::getline(iss, line)) {
        ++line_no;
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
        size_t first = 0;
        while (first < line.size() && std::isspace(static_cast<unsigned char>(line[first]))) ++first;
        if (first >= line.size()) continue;

        JVal j;
        JsonParser jp(line.substr(first));
        if (!jp.parse(j, err) || !j.is_obj()) {
            err = path + ":" + std::to_string(line_no) + ": " + err;
            return false;
        }

        // Guard against accidentally feeding diag/eval items into training!
        const std::string split_tag = j.get_str("split_public_tag", j.get_str("split", "train"));
        if (split_tag != "train") {
            err = path + ":" + std::to_string(line_no) + ": forbidden non-train split '" + split_tag + "'";
            return false;
        }

        C6TrainSample s;
        s.schedule_idx = j.get_i64("schedule_idx", static_cast<int64_t>(out.size()));
        s.epoch = j.get_i64("epoch", 1);
        s.step_idx = j.get_i64("step_idx", static_cast<int64_t>(out.size() / 2));
        s.slot_in_batch = j.get_i64("slot_in_batch", static_cast<int64_t>(out.size() % 2));
        s.item_id = j.get_str("item_id", j.get_str("id", "sample_" + std::to_string(s.schedule_idx)));
        s.input_sha256 = j.get_str("input_sha256", "");
        s.adapter_name = j.get_str("adapter_name", "");

        if (s.item_id.find("_d0") != std::string::npos) {
            err = path + ":" + std::to_string(line_no) + ": diagnostic item '" + s.item_id + "' forbidden in train file";
            return false;
        }
        if (!s.adapter_name.empty() && !expected_adapter_name.empty() &&
            s.adapter_name != expected_adapter_name) {
            err = path + ":" + std::to_string(line_no) + ": adapter_name mismatch (" +
                  s.adapter_name + " != " + expected_adapter_name + ")";
            return false;
        }

        // Legal candidate IDs (exact 2 candidates [32, 33] = ["A", "B"])
        const JVal* leg = j.get("legal_token_ids");
        if (!leg || !leg->is_arr() || leg->arr.size() != 2u) {
            err = path + ":" + std::to_string(line_no) + ": legal_token_ids must have exact length 2";
            return false;
        }
        for (const auto& lv : leg->arr) {
            if (!lv.is_num()) {
                err = path + ":" + std::to_string(line_no) + ": non-numeric legal_token_ids";
                return false;
            }
            s.legal_token_ids.push_back(static_cast<int32_t>(std::llround(lv.num)));
        }
        if (s.legal_token_ids[0] == s.legal_token_ids[1]) {
            err = path + ":" + std::to_string(line_no) + ": duplicate legal_token_ids";
            return false;
        }

        s.target_token_id = static_cast<int32_t>(j.get_i64("target_token_id", -1));
        for (size_t k = 0; k < s.legal_token_ids.size(); ++k) {
            if (s.legal_token_ids[k] == s.target_token_id) {
                s.target_legal_idx = static_cast<int>(k);
                break;
            }
        }
        if (s.target_legal_idx < 0) {
            err = path + ":" + std::to_string(line_no) + ": target_token_id not in legal_token_ids";
            return false;
        }
        if (const JVal* tli = j.get("target_legal_idx"); tli && tli->is_num()) {
            if (static_cast<int>(std::llround(tli->num)) != s.target_legal_idx) {
                err = path + ":" + std::to_string(line_no) + ": target_legal_idx inconsistent with target_token_id";
                return false;
            }
        }

        // Either use pre-tokenized `prompt_token_ids` OR encode `prompt_text` via pack Tokenizer!
        if (const JVal* ptoks = j.get("prompt_token_ids"); ptoks && ptoks->is_arr() && !ptoks->arr.empty()) {
            for (const auto& tv : ptoks->arr) {
                s.prompt_tokens.push_back(static_cast<int32_t>(std::llround(tv.num)));
            }
        } else {
            const std::string prompt_text = j.get_str("prompt_text", "");
            if (prompt_text.empty()) {
                err = path + ":" + std::to_string(line_no) + ": missing both prompt_token_ids and prompt_text";
                return false;
            }
            if (prompt_text.find("Reasoning effort is set to high.") == std::string::npos) {
                err = path + ":" + std::to_string(line_no) + ": prompt_text missing high reasoning instruction";
                return false;
            }
            std::vector<basalt::program::Tokenizer::Span> plain_spans;
            if (const JVal* ps = j.get("prompt_plain_byte_spans"); ps && ps->is_arr()) {
                for (const auto& sp : ps->arr) {
                    if (!sp.is_arr() || sp.arr.size() != 2u) {
                        err = path + ":" + std::to_string(line_no) + ": malformed prompt_plain_byte_spans";
                        return false;
                    }
                    plain_spans.push_back({
                        static_cast<size_t>(std::llround(sp.arr[0].num)),
                        static_cast<size_t>(std::llround(sp.arr[1].num)),
                    });
                }
            }
            std::vector<size_t> cuts;
            if (const JVal* cs_arr = j.get("prompt_cut_byte_offsets"); cs_arr && cs_arr->is_arr()) {
                for (const auto& cv : cs_arr->arr) {
                    cuts.push_back(static_cast<size_t>(std::llround(cv.num)));
                }
            }
            std::string terr;
            if (!pack_tok.encode_prompt_text(prompt_text, plain_spans, cuts, s.prompt_tokens, terr)) {
                err = path + ":" + std::to_string(line_no) + ": pack tokenize failed: " + terr;
                return false;
            }
        }

        // Strict high-only prompt invariant: MUST end with <think> (248068) and NEVER contain </think> (248069)!
        if (s.prompt_tokens.size() < 2u || s.prompt_tokens.back() != kQwen4OpenThinkId) {
            err = path + ":" + std::to_string(line_no) + ": prompt_tokens must end with <think> (248068)";
            return false;
        }
        for (int32_t tid : s.prompt_tokens) {
            if (tid == kQwen4CloseThinkId) {
                err = path + ":" + std::to_string(line_no) + ": prompt_tokens contains forbidden </think> (248069)";
                return false;
            }
        }
        out.push_back(std::move(s));
    }
    if (out.empty()) {
        err = "no samples loaded from " + path;
        return false;
    }
    return true;
}

bool parse_proj_kind(const std::string& name, l4::ProjKind& out) {
    if (name == "Q" || name == "q_proj" || name == "self_attn.q_proj") { out = l4::ProjKind::Q; return true; }
    if (name == "K" || name == "k_proj" || name == "self_attn.k_proj") { out = l4::ProjKind::K; return true; }
    if (name == "V" || name == "v_proj" || name == "self_attn.v_proj") { out = l4::ProjKind::V; return true; }
    if (name == "O" || name == "o_proj" || name == "self_attn.o_proj") { out = l4::ProjKind::O; return true; }
    if (name == "GdnOut" || name == "out_proj" || name == "linear_attn.out_proj") { out = l4::ProjKind::GdnOut; return true; }
    if (name == "SharedDown" || name == "shared_down" || name == "mlp.shared_expert.down_proj") { out = l4::ProjKind::SharedDown; return true; }
    if (name == "ExpertDown" || name == "expert_down" || name == "mlp.experts.down_proj") { out = l4::ProjKind::ExpertDown; return true; }
    return false;
}

bool parse_targets_from_config(const JVal& cfg,
                               std::vector<l4::LayerTargetDesc>& descs,
                               int& out_layer_start,
                               std::string& err) {
    descs.clear();
    const int default_rank = static_cast<int>(cfg.get_i64("rank", 8));
    const float default_alpha = static_cast<float>(cfg.get_f64("alpha", 16.0));
    const JVal* tarr = cfg.get("targets");
    if (tarr && tarr->is_arr() && !tarr->arr.empty()) {
        for (const auto& item : tarr->arr) {
            l4::LayerTargetDesc d;
            d.layer_idx = static_cast<int32_t>(item.get_i64("layer", -1));
            const std::string kind_s = item.get_str("target", "");
            if (!parse_proj_kind(kind_s, d.proj_kind)) {
                err = "unknown target kind: " + kind_s;
                return false;
            }
            if (!l4::qwen4_a3b_expected_dims(d.layer_idx, d.proj_kind, d.in_dim, d.out_dim, d.num_experts, err))
                return false;
            d.rank = static_cast<int32_t>(item.get_i64("rank", default_rank));
            d.alpha = static_cast<float>(item.get_f64("alpha", default_alpha));
            d.init_seed = static_cast<uint64_t>(item.get_i64("init_seed", 0));
            descs.push_back(d);
        }
    } else {
        // Default proven 7-target cross-frozen-layer set (L37 GDN -> L38 FROZEN -> L39 QSA)
        const std::vector<std::pair<int32_t, l4::ProjKind>> defaults = {
            {37, l4::ProjKind::GdnOut},
            {37, l4::ProjKind::SharedDown},
            {39, l4::ProjKind::Q},
            {39, l4::ProjKind::K},
            {39, l4::ProjKind::V},
            {39, l4::ProjKind::O},
            {39, l4::ProjKind::SharedDown},
        };
        for (const auto& [l, pk] : defaults) {
            l4::LayerTargetDesc d;
            d.layer_idx = l;
            d.proj_kind = pk;
            if (!l4::qwen4_a3b_expected_dims(d.layer_idx, d.proj_kind, d.in_dim, d.out_dim, d.num_experts, err))
                return false;
            d.rank = default_rank;
            d.alpha = default_alpha;
            descs.push_back(d);
        }
    }
    if (!l4::validate_layer_descs(descs, true, err)) return false;
    int min_l = 39;
    for (const auto& d : descs) min_l = std::min(min_l, static_cast<int>(d.layer_idx));
    out_layer_start = static_cast<int>(cfg.get_i64("layer_start", min_l));
    if (out_layer_start > min_l) out_layer_start = min_l;
    return true;
}

// ============================================================================
// 6. Math Helpers (FP64 2-Way CE, Full-Vocab Legal Mass, Parameter Delta L2)
// ============================================================================

struct VocabLogitStats {
    double loss_2way = 0.0;
    double prob_2way_0 = 0.5;
    double prob_2way_1 = 0.5;
    double legal_mass_ab = 0.0;
    int32_t top1_vocab_id = -1;
};

VocabLogitStats compute_2way_and_legal_mass(const std::vector<float>& full_logits,
                                            int32_t legal_0,
                                            int32_t legal_1,
                                            int target_idx) {
    VocabLogitStats st;
    const double z0 = static_cast<double>(full_logits[static_cast<size_t>(legal_0)]);
    const double z1 = static_cast<double>(full_logits[static_cast<size_t>(legal_1)]);
    const double m2 = std::max(z0, z1);
    const double e0 = std::exp(z0 - m2);
    const double e1 = std::exp(z1 - m2);
    const double s2 = e0 + e1;
    st.prob_2way_0 = e0 / s2;
    st.prob_2way_1 = e1 / s2;
    const double zt = (target_idx == 0) ? z0 : z1;
    st.loss_2way = (m2 + std::log(s2)) - zt;

    double vmax = static_cast<double>(full_logits[0]);
    int32_t argmax = 0;
    for (size_t i = 1; i < full_logits.size(); ++i) {
        const double v = static_cast<double>(full_logits[i]);
        if (v > vmax) {
            vmax = v;
            argmax = static_cast<int32_t>(i);
        }
    }
    double sum_exp = 0.0;
    for (float fv : full_logits) {
        sum_exp += std::exp(static_cast<double>(fv) - vmax);
    }
    const double num_ab = std::exp(z0 - vmax) + std::exp(z1 - vmax);
    st.legal_mass_ab = (sum_exp > 0.0) ? (num_ab / sum_exp) : 0.0;
    st.top1_vocab_id = argmax;
    return st;
}

double compute_param_delta_l2(const l4::LoraBankHostSnapshot& before,
                              const l4::LoraBankHostSnapshot& after) {
    double sq = 0.0;
    const size_t n = std::min(before.layers.size(), after.layers.size());
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < before.layers[i].a.size() && k < after.layers[i].a.size(); ++k) {
            const double d = static_cast<double>(after.layers[i].a[k]) - static_cast<double>(before.layers[i].a[k]);
            sq += d * d;
        }
        for (size_t k = 0; k < before.layers[i].b.size() && k < after.layers[i].b.size(); ++k) {
            const double d = static_cast<double>(after.layers[i].b[k]) - static_cast<double>(before.layers[i].b[k]);
            sq += d * d;
        }
    }
    return std::sqrt(sq);
}

double compute_max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) return std::numeric_limits<double>::infinity();
        m = std::max(m, std::abs(va - vb));
    }
    return m;
}

// Dual raw-logit & identical FP64 log_softmax parity across BOTH 2-candidate {A,B}
// (including A-B margin) AND the full 248,320 vocabulary (strictly fail-closed on NaN/Inf).
struct LogitParityMetrics {
    bool all_finite = false;
    bool top1_match = false;
    int32_t gen_top1_id = -1;
    int32_t train_top1_id = -1;
    double gen_raw_ab[2] = {0.0, 0.0};
    double train_raw_ab[2] = {0.0, 0.0};
    double raw_max_abs_ab = std::numeric_limits<double>::infinity();
    double raw_abs_margin_diff = std::numeric_limits<double>::infinity();
    double raw_max_abs_full = std::numeric_limits<double>::infinity();
    double gen_lp_ab[2] = {0.0, 0.0};
    double train_lp_ab[2] = {0.0, 0.0};
    double lp_max_abs_ab = std::numeric_limits<double>::infinity();
    double lp_abs_margin_diff = std::numeric_limits<double>::infinity();
    double lp_max_abs_full = std::numeric_limits<double>::infinity();
    double gen_legal_mass_ab = 0.0;
    double train_legal_mass_ab = 0.0;
    bool passed_raw = false;
    bool passed_lp = false;
    bool passed = false;
};

LogitParityMetrics compute_logit_parity_fp64(const std::vector<float>& gen_full,
                                             const std::vector<float>& train_full,
                                             int32_t legal_0,
                                             int32_t legal_1,
                                             double tol) {
    LogitParityMetrics m;
    if (gen_full.size() != train_full.size() || gen_full.size() < 2u ||
        legal_0 < 0 || legal_1 < 0 ||
        static_cast<size_t>(legal_0) >= gen_full.size() ||
        static_cast<size_t>(legal_1) >= gen_full.size() ||
        legal_0 == legal_1 || !std::isfinite(tol) || tol <= 0.0) {
        return m;
    }

    const size_t n = gen_full.size();
    double gmax = -std::numeric_limits<double>::infinity();
    double tmax = -std::numeric_limits<double>::infinity();
    int32_t gtop = -1, ttop = -1;
    double raw_max_full = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const double gv = static_cast<double>(gen_full[i]);
        const double tv = static_cast<double>(train_full[i]);
        if (!std::isfinite(gv) || !std::isfinite(tv)) {
            m.all_finite = false;
            return m;
        }
        if (gv > gmax) { gmax = gv; gtop = static_cast<int32_t>(i); }
        if (tv > tmax) { tmax = tv; ttop = static_cast<int32_t>(i); }
        raw_max_full = std::max(raw_max_full, std::abs(gv - tv));
    }

    double gsum = 0.0, tsum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        gsum += std::exp(static_cast<double>(gen_full[i]) - gmax);
        tsum += std::exp(static_cast<double>(train_full[i]) - tmax);
    }
    if (!(gsum > 0.0 && tsum > 0.0 && std::isfinite(gsum) && std::isfinite(tsum))) {
        m.all_finite = false;
        return m;
    }
    const double glse = gmax + std::log(gsum);
    const double tlse = tmax + std::log(tsum);

    double lp_max_full = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double glp = static_cast<double>(gen_full[i]) - glse;
        const double tlp = static_cast<double>(train_full[i]) - tlse;
        lp_max_full = std::max(lp_max_full, std::abs(glp - tlp));
    }

    m.all_finite = true;
    m.gen_top1_id = gtop;
    m.train_top1_id = ttop;
    m.top1_match = (gtop == ttop);

    m.gen_raw_ab[0] = static_cast<double>(gen_full[static_cast<size_t>(legal_0)]);
    m.gen_raw_ab[1] = static_cast<double>(gen_full[static_cast<size_t>(legal_1)]);
    m.train_raw_ab[0] = static_cast<double>(train_full[static_cast<size_t>(legal_0)]);
    m.train_raw_ab[1] = static_cast<double>(train_full[static_cast<size_t>(legal_1)]);
    m.raw_max_abs_ab = std::max(std::abs(m.gen_raw_ab[0] - m.train_raw_ab[0]),
                                std::abs(m.gen_raw_ab[1] - m.train_raw_ab[1]));
    m.raw_abs_margin_diff = std::abs((m.gen_raw_ab[0] - m.gen_raw_ab[1]) -
                                     (m.train_raw_ab[0] - m.train_raw_ab[1]));
    m.raw_max_abs_full = raw_max_full;

    m.gen_lp_ab[0] = m.gen_raw_ab[0] - glse;
    m.gen_lp_ab[1] = m.gen_raw_ab[1] - glse;
    m.train_lp_ab[0] = m.train_raw_ab[0] - tlse;
    m.train_lp_ab[1] = m.train_raw_ab[1] - tlse;
    m.lp_max_abs_ab = std::max(std::abs(m.gen_lp_ab[0] - m.train_lp_ab[0]),
                               std::abs(m.gen_lp_ab[1] - m.train_lp_ab[1]));
    m.lp_abs_margin_diff = std::abs((m.gen_lp_ab[0] - m.gen_lp_ab[1]) -
                                    (m.train_lp_ab[0] - m.train_lp_ab[1]));
    m.lp_max_abs_full = lp_max_full;
    m.gen_legal_mass_ab = std::exp(m.gen_lp_ab[0]) + std::exp(m.gen_lp_ab[1]);
    m.train_legal_mass_ab = std::exp(m.train_lp_ab[0]) + std::exp(m.train_lp_ab[1]);

    m.passed_raw = m.all_finite && m.top1_match &&
                   (m.raw_max_abs_ab <= tol) &&
                   (m.raw_abs_margin_diff <= tol) &&
                   (m.raw_max_abs_full <= tol);
    m.passed_lp = m.all_finite && m.top1_match &&
                  (m.lp_max_abs_ab <= tol) &&
                  (m.lp_abs_margin_diff <= tol) &&
                  (m.lp_max_abs_full <= tol);
    m.passed = m.passed_raw && m.passed_lp;
    return m;
}

bool has_path_traversal_segment(const std::string& p) {
    if (p.empty() || p.find("..") != std::string::npos) return true;
    size_t i = 0;
    while (i < p.size()) {
        while (i < p.size() && (p[i] == '/' || p[i] == '\\')) ++i;
        size_t j = i;
        while (j < p.size() && p[j] != '/' && p[j] != '\\') ++j;
        if (j > i && p.compare(i, j - i, "..") == 0) return true;
        i = j;
    }
    return false;
}

bool is_all_ascii_digits(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

bool is_in_ram_fd_path(const std::string& p) {
    if (has_path_traversal_segment(p)) return false;
    if (p.rfind("/proc/self/fd/", 0) == 0) {
        return is_all_ascii_digits(p.substr(14));
    }
    if (p.rfind("/proc/", 0) == 0) {
        const size_t fd_pos = p.find("/fd/", 6);
        if (fd_pos == std::string::npos || fd_pos == 6) return false;
        return is_all_ascii_digits(p.substr(6, fd_pos - 6)) &&
               is_all_ascii_digits(p.substr(fd_pos + 4));
    }
    return false;
}

bool is_ephemeral_ram_dump_path(const std::string& p) {
    if (has_path_traversal_segment(p)) return false;
    if (is_in_ram_fd_path(p)) return true;
    if (p.rfind("/dev/shm/", 0) == 0 && p.size() > 9u) return true;
    return false;
}

bool write_raw_logits_fp32_file(const std::string& path,
                                const std::vector<float>& logits,
                                std::string& err) {
    if (path.empty()) return true;
    if (!is_ephemeral_ram_dump_path(path)) {
        err = "Training config refused: raw logits dump path must be under /dev/shm/ or /proc/.../fd/: " + path;
        return false;
    }
    const size_t nbytes = logits.size() * sizeof(float);
    if (is_in_ram_fd_path(path)) {
        std::FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) { err = "cannot open fd path for raw logits: " + path; return false; }
        const size_t nw = std::fwrite(logits.data(), 1, nbytes, fp);
        const bool ok = (nw == nbytes) && (std::fflush(fp) == 0) && (std::fclose(fp) == 0);
        if (!ok) { err = "failed writing raw logits to fd path: " + path; return false; }
        return true;
    }
    const fs::path fp(path);
    if (fp.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(fp.parent_path(), ec);
    }
    return l4::write_bytes_atomic(path, logits.data(), nbytes, err);
}

// ============================================================================
// 7. In-RAM Live `high` Prefix Generation up to Post-</think> Decision Boundary
//    (ZERO thinking text / token IDs persisted anywhere!)
// ============================================================================

struct LiveHighBoundary {
    bool boundary_valid = false;
    bool thinking_closed = false;
    bool empty_think = false;
    std::string status = "uninitialized";
    int64_t prompt_tokens_count = 0;
    int thinking_tokens_count = 0;
    int gap_tokens_count = 0;
    int visible_tokens_count = 0;
    int64_t boundary_pos = -1;
    int32_t boundary_input_token = -1;
    std::string gen_first_vis_category = "none";  // "A" | "B" | "leading_space_A" | "leading_space_B" | "eos" | "other" | "none"
    std::vector<float> gen_full_logits;           // [n_vocab] exact unscreened head at boundary
    PrefixSnapshot snap_before_boundary;
    c8::C8PhaseStateMachine phase_fsm;
    // Volatile in-RAM student prefix [0..boundary_pos] ONLY populated for Arm E clean-BASE
    // teacher replay, NEVER logged/persisted, and wiped immediately after replay (and on dtor)!
    std::vector<int32_t> ephemeral_prefix_tokens;
    // Volatile in-RAM pre-</think> exact logits ONLY captured during C8-C zero-update probe
    // to prove `c8_c_pre_close_think_vs_c8_a_max_abs_248320 == 0.0`, wiped immediately after diff!
    std::vector<float> pre_close_full_logits;

    ~LiveHighBoundary() { wipe_ephemeral_prefix(); }

    void wipe_ephemeral_prefix() {
        if (!ephemeral_prefix_tokens.empty()) {
            std::fill(ephemeral_prefix_tokens.begin(), ephemeral_prefix_tokens.end(), 0);
            ephemeral_prefix_tokens.clear();
            ephemeral_prefix_tokens.shrink_to_fit();
        }
        if (!pre_close_full_logits.empty()) {
            std::fill(pre_close_full_logits.begin(), pre_close_full_logits.end(), 0.0f);
            pre_close_full_logits.clear();
            pre_close_full_logits.shrink_to_fit();
        }
    }

    void reset_keep_device_buf() {
        boundary_valid = false;
        thinking_closed = false;
        empty_think = false;
        status = "uninitialized";
        prompt_tokens_count = 0;
        thinking_tokens_count = 0;
        gap_tokens_count = 0;
        visible_tokens_count = 0;
        boundary_pos = -1;
        boundary_input_token = -1;
        gen_first_vis_category = "none";
        gen_full_logits.clear();
        snap_before_boundary.gdn_saved_bytes = 0;
        phase_fsm = c8::C8PhaseStateMachine{};
        wipe_ephemeral_prefix();
    }
};

bool run_live_high_prefix_to_boundary(basalt::core::Verifier& ver,
                                      basalt::core::SessionState& ss,
                                      const basalt::core::ModelGeometry& g,
                                      const std::vector<int32_t>& prompt_tokens,
                                      const std::unordered_set<int32_t>& whitespace_gap_ids,
                                      int max_thinking_tokens,
                                      int max_gap_tokens,
                                      int max_kv_cells,
                                      int64_t n_vocab,
                                      int32_t legal_0,
                                      int32_t legal_1,
                                      LiveHighBoundary& out,
                                      std::string& err,
                                      const c8::C8PhaseScales* phase_scales = nullptr,
                                      LiveScaleController* scale_ctrl = nullptr,
                                      bool record_prefix_in_ram = false,
                                      bool capture_pre_close_logits = false) {
    out.reset_keep_device_buf();
    out.prompt_tokens_count = static_cast<int64_t>(prompt_tokens.size());
    if (prompt_tokens.size() < 2u || prompt_tokens.back() != kQwen4OpenThinkId) {
        err = "run_live_high_prefix_to_boundary: prompt must end with <think> (248068)";
        return false;
    }

    const c8::C8PhaseScales eff_scales = phase_scales ? *phase_scales : c8::C8PhaseScales{1.0, 1.0, 1.0};
    const int64_t n_prompt = static_cast<int64_t>(prompt_tokens.size());
    out.phase_fsm.reset(eff_scales, n_prompt);

    cudaStream_t cs = ver.stream();
    if (!ver.wait_commit(err)) return false;
    basalt::core::session_zero(ss, g, nullptr, cs);
    ss.ple_prev[0] = -1;
    ss.ple_prev[1] = -1;
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "run_live_high_prefix_to_boundary: session_zero sync failed";
        return false;
    }

    const int64_t max_ctx = ss.qsa_states[ss.qsa_primary()].max_cells;
    if (n_prompt + 4 >= max_ctx) {
        out.boundary_valid = false;
        out.status = "prompt_exceeds_context";
        return true;
    }

    if (record_prefix_in_ram) {
        out.ephemeral_prefix_tokens.reserve(static_cast<size_t>(n_prompt + 512));
    }

    // 1. Input phase: Prefill prompt_tokens[0 .. n_prompt - 2] at `s_in` (head sampling OFF)
    if (scale_ctrl && !scale_ctrl->apply_scale(static_cast<float>(eff_scales.s_in), err)) return false;
    ver.set_head_sampling(false);
    for (int64_t p = 0; p < n_prompt - 1; ++p) {
        int32_t tok = prompt_tokens[static_cast<size_t>(p)];
        int32_t dummy = 0;
        if (!ver.run(1, &tok, p, nullptr, nullptr, &dummy, err)) return false;
        if (!ver.commit(1, err)) return false;
        out.phase_fsm.on_step_committed(p, -1);
        if (record_prefix_in_ram) out.ephemeral_prefix_tokens.push_back(tok);
    }
    if (!ver.wait_commit(err)) return false;

    // 2. Think phase: Switch to `s_think` BEFORE feeding last prompt token `<think>` (248068)
    //    and hold `s_think` through naturally sampling `</think>` (248069).
    if (scale_ctrl && !scale_ctrl->apply_scale(static_cast<float>(eff_scales.s_think), err)) return false;
    basalt::kernels::SamplerParams sp_greedy{};
    sp_greedy.greedy = true;
    sp_greedy.temperature = 0.0f;
    ver.set_sampling(sp_greedy);
    ver.set_head_sampling(true);

    int32_t cur_tok = prompt_tokens.back();  // 248068 (<think>)
    int64_t pos = n_prompt - 1;
    int think_count = 0;
    bool closed = false;
    std::string fail_status;

    for (int step_t = 0; step_t < max_thinking_tokens; ++step_t) {
        if (pos + 2 >= max_ctx) {
            fail_status = "context_limit_in_thinking";
            break;
        }
        int32_t next_tok = -1;
        if (!ver.run(1, &cur_tok, pos, nullptr, nullptr, &next_tok, err)) return false;
        if (capture_pre_close_logits && next_tok == kQwen4CloseThinkId) {
            if (!ver.exact_head_rows(1, err)) return false;
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                err = "run_live_high_prefix_to_boundary: sync failed after pre-close exact_head_rows";
                return false;
            }
            out.pre_close_full_logits.resize(static_cast<size_t>(n_vocab));
            if (!ver.copy_logits(0, out.pre_close_full_logits.data())) {
                err = "run_live_high_prefix_to_boundary: copy_logits failed for pre-close logits";
                return false;
            }
        }
        if (!ver.commit(1, err)) return false;
        out.phase_fsm.on_step_committed(pos, next_tok);
        if (record_prefix_in_ram) out.ephemeral_prefix_tokens.push_back(cur_tok);
        ++pos;

        if (next_tok == kQwen4CloseThinkId) {
            closed = true;
            cur_tok = next_tok;  // </think> ready to feed at `pos`
            break;
        }
        if (next_tok == kQwen4EosId || next_tok == kQwen4PadId) {
            fail_status = "early_eos_before_close_think";
            break;
        }
        ++think_count;
        cur_tok = next_tok;  // overwritten next iteration -- ZERO persistence!
    }

    out.thinking_tokens_count = think_count;
    out.thinking_closed = closed;
    out.empty_think = closed && (think_count == 0);
    if (!closed) {
        out.boundary_valid = false;
        out.status = fail_status.empty() ? "truncated_in_thinking" : fail_status;
        out.wipe_ephemeral_prefix();
        return true;
    }

    // 3. Action phase:
    //    Immediately AFTER sampling </think> (248069) and BEFORE feeding </think>, switch to `s_act`
    //    and hold `s_act` through natural whitespace gaps (<= 8) and decision_pos!
    //    Zero peeking ahead, zero re-feeding </think>, zero recomputation of past KV/GDN/conv state.
    if (!ver.wait_commit(err)) return false;
    if (scale_ctrl && !scale_ctrl->apply_scale(static_cast<float>(eff_scales.s_act), err)) return false;

    int gap_count = 0;
    for (int gstep = 0; gstep <= max_gap_tokens; ++gstep) {
        if (pos + 1 >= max_ctx) {
            out.boundary_valid = false;
            out.status = "context_limit_at_boundary";
            out.wipe_ephemeral_prefix();
            return true;
        }
        if (pos + 1 > max_kv_cells) {
            out.boundary_valid = false;
            out.status = "boundary_pos_exceeds_tape_max_kv_cells";
            out.wipe_ephemeral_prefix();
            return true;
        }
        if (!ver.wait_commit(err)) return false;
        if (!out.snap_before_boundary.capture(ss, g, pos, cs, err)) return false;

        int32_t next_tok = -1;
        if (!ver.run(1, &cur_tok, pos, nullptr, nullptr, &next_tok, err)) return false;

        if (gstep < max_gap_tokens && whitespace_gap_ids.count(next_tok) != 0u) {
            if (!ver.commit(1, err)) return false;
            out.phase_fsm.on_step_committed(pos, next_tok);
            if (record_prefix_in_ram) out.ephemeral_prefix_tokens.push_back(cur_tok);
            cur_tok = next_tok;
            ++pos;
            ++gap_count;
            continue;
        }

        // Exact decision boundary reached! Note ver.commit(1) was NOT called for `(cur_tok, pos)`.
        if (record_prefix_in_ram) {
            out.ephemeral_prefix_tokens.push_back(cur_tok);
            if (static_cast<int64_t>(out.ephemeral_prefix_tokens.size()) != pos + 1 ||
                out.ephemeral_prefix_tokens.back() != cur_tok) {
                out.wipe_ephemeral_prefix();
                err = "run_live_high_prefix_to_boundary: ephemeral_prefix_tokens alignment mismatch";
                return false;
            }
        }
        if (!ver.exact_head_rows(1, err)) return false;
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "run_live_high_prefix_to_boundary: cudaStreamSynchronize failed after exact_head_rows";
            return false;
        }
        out.gen_full_logits.resize(static_cast<size_t>(n_vocab));
        if (!ver.copy_logits(0, out.gen_full_logits.data())) {
            err = "run_live_high_prefix_to_boundary: copy_logits failed";
            return false;
        }
        out.gap_tokens_count = gap_count;
        out.boundary_pos = pos;
        out.boundary_input_token = cur_tok;
        out.boundary_valid = true;
        out.status = "ok";
        if (next_tok == kQwen4EosId || next_tok == kQwen4PadId) {
            out.visible_tokens_count = 0;
            out.gen_first_vis_category = "eos";
        } else {
            out.visible_tokens_count = 1;
            if (next_tok == legal_0) out.gen_first_vis_category = "A";
            else if (next_tok == legal_1) out.gen_first_vis_category = "B";
            else if (next_tok == kQwen4LeadingSpaceA) out.gen_first_vis_category = "leading_space_A";
            else if (next_tok == kQwen4LeadingSpaceB) out.gen_first_vis_category = "leading_space_B";
            else out.gen_first_vis_category = "other";
        }
        return true;
    }

    out.boundary_valid = false;
    out.status = "exceeded_max_gap_tokens";
    out.wipe_ephemeral_prefix();
    return true;
}

// Arm E (C8-E): Clean-BASE same-prefix teacher replay strictly in RAM!
// Disables LoRA across ALL tokens [0 .. decision_pos] (scale == 0.0f), replays the EXACT
// student prefix without generating a separate thinking trace, and returns unscreened
// `z_0[n_vocab]` at `decision_pos` (stop-grad; never mutates student tape/bank/grads!).
bool run_clean_base_teacher_replay(basalt::core::Verifier& ver,
                                   basalt::core::SessionState& ss,
                                   const basalt::core::ModelGeometry& g,
                                   const std::vector<int32_t>& prefix_tokens,
                                   int chunk_t,
                                   int64_t n_vocab,
                                   LiveScaleController& scale_ctrl,
                                   std::vector<float>& out_z0,
                                   double& out_replay_ms,
                                   std::string& err) {
    out_replay_ms = 0.0;
    if (prefix_tokens.size() < 2u) {
        err = "run_clean_base_teacher_replay: prefix_tokens size < 2";
        return false;
    }
    const auto t0 = SteadyClock::now();
    cudaStream_t cs = ver.stream();
    if (!ver.wait_commit(err)) return false;
    if (!scale_ctrl.apply_scale(0.0f, err)) return false;

    basalt::core::session_zero(ss, g, nullptr, cs);
    ss.ple_prev[0] = -1;
    ss.ple_prev[1] = -1;
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "run_clean_base_teacher_replay: session_zero sync failed";
        return false;
    }

    const int64_t dec_pos = static_cast<int64_t>(prefix_tokens.size()) - 1;
    const int eff_chunk = std::clamp(chunk_t, 1, std::min(8, ver.solo_max_t()));

    // Replay [0 .. dec_pos - 1] with head sampling OFF: full chunks of `eff_chunk`, then T=1 tail
    // (avoids capturing intermediate chunk graphs T=2..7).
    ver.set_head_sampling(false);
    int32_t dummy_out[8] = {};
    int64_t p = 0;
    while (p + eff_chunk <= dec_pos && eff_chunk > 1) {
        if (!ver.run(eff_chunk, prefix_tokens.data() + p, p, nullptr, nullptr, dummy_out, err)) return false;
        if (!ver.commit(eff_chunk, err)) return false;
        p += eff_chunk;
    }
    while (p < dec_pos) {
        int32_t tok = prefix_tokens[static_cast<size_t>(p)];
        int32_t dummy = 0;
        if (!ver.run(1, &tok, p, nullptr, nullptr, &dummy, err)) return false;
        if (!ver.commit(1, err)) return false;
        ++p;
    }
    if (!ver.wait_commit(err)) return false;

    // Decision position: exact unscreened all-248,320 logits
    basalt::kernels::SamplerParams sp_g{};
    sp_g.greedy = true;
    sp_g.temperature = 0.0f;
    ver.set_sampling(sp_g);
    ver.set_head_sampling(true);
    int32_t dec_tok = prefix_tokens[static_cast<size_t>(dec_pos)];
    int32_t next_tok = -1;
    if (!ver.run(1, &dec_tok, dec_pos, nullptr, nullptr, &next_tok, err)) return false;
    if (!ver.exact_head_rows(1, err)) return false;
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "run_clean_base_teacher_replay: sync failed after exact_head_rows";
        return false;
    }
    out_z0.resize(static_cast<size_t>(n_vocab));
    if (!ver.copy_logits(0, out_z0.data())) {
        err = "run_clean_base_teacher_replay: copy_logits failed";
        return false;
    }
    out_replay_ms = elapsed_ms(t0, SteadyClock::now());
    return true;
}

// ============================================================================
// 8. Enriched PEFT Metadata & Provenance Writer (Stamps gguf_interleaved_native)
// ============================================================================

struct C6ExportMeta {
    std::string directive = "BC-3407-15";
    std::string arm_id = "C6";
    c8::C8PhaseScales phase_scales{1.0, 1.0, 1.0};
    c8::C8LossMode loss_mode = c8::C8LossMode::CE2;
    double legal_mass_weight = 1.0;
    double kl_ref_weight = 0.1;
    std::string init_weight_sha256;
    std::string task_run_id;
    std::string resumed_from_ckpt_basename;
    std::string resumed_from_ckpt_sha256;
    uint64_t resumed_from_step = 0;
    bool has_resume = false;
    uint64_t init_seed = kDefaultTrainingSeed;
    uint64_t planned_updates = 32;
    uint64_t effective_updates_applied = 0;
    int batch_size = 2;
    int num_epochs = 2;
};

bool enrich_c6_safetensors_metadata(const std::string& peft_dir,
                                    const C6ExportMeta& em,
                                    l4::PeftExportReport& prep,
                                    std::string& err) {
    const std::string st_path = (fs::path(peft_dir) / "adapter_model.safetensors").string();
    std::string raw;
    if (!read_text_file(st_path, raw, err)) return false;
    if (raw.size() < 16u) {
        err = "enrich_c6_safetensors_metadata: safetensors too small";
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, raw.data(), sizeof(uint64_t));
    if (8u + hdr_len > raw.size()) {
        err = "enrich_c6_safetensors_metadata: invalid header length";
        return false;
    }
    std::string hdr = raw.substr(8u, static_cast<size_t>(hdr_len));
    const size_t meta_pos = hdr.find("\"__metadata__\"");
    if (meta_pos == std::string::npos) {
        err = "enrich_c6_safetensors_metadata: missing __metadata__";
        return false;
    }
    const size_t brace_open = hdr.find('{', meta_pos);
    const size_t brace_close = (brace_open == std::string::npos) ? std::string::npos : hdr.find('}', brace_open);
    if (brace_close == std::string::npos) {
        err = "enrich_c6_safetensors_metadata: malformed __metadata__";
        return false;
    }

    const std::string meta_slice = hdr.substr(brace_open, brace_close - brace_open + 1u);
    static const char* kAppendKeys[] = {
        "basalt_gdn_channel_order",
        "basalt_directive",
        "basalt_arm_id",
        "basalt_phase_scales",
        "basalt_loss_mode",
        "basalt_init_weight_sha256",
        "basalt_bc15_task_run_id",
        "basalt_objective_scope",
        "basalt_init_seed",
        "basalt_planned_updates",
        "basalt_effective_updates_applied",
        "basalt_resumed_from_ckpt_path",
        "basalt_resumed_from_ckpt_sha256",
        "basalt_resumed_from_step",
    };
    for (const char* k : kAppendKeys) {
        const std::string quoted = std::string("\"") + k + "\"";
        if (meta_slice.find(quoted) != std::string::npos) {
            err = std::string("enrich_c6_safetensors_metadata: duplicate __metadata__ key: ") + k;
            return false;
        }
    }

    const std::string phase_scales_str = fmt_f64(em.phase_scales.s_in) + "," +
                                         fmt_f64(em.phase_scales.s_think) + "," +
                                         fmt_f64(em.phase_scales.s_act);
    std::ostringstream extra;
    extra << ",\"basalt_gdn_channel_order\":\"" << kGdnChannelOrderNative << "\""
          << ",\"basalt_directive\":\"" << json_escape(em.directive) << "\""
          << ",\"basalt_arm_id\":\"" << json_escape(em.arm_id) << "\""
          << ",\"basalt_phase_scales\":\"" << phase_scales_str << "\""
          << ",\"basalt_loss_mode\":\"" << c8::c8_loss_mode_name(em.loss_mode) << "\""
          << ",\"basalt_init_weight_sha256\":\"" << json_escape(em.init_weight_sha256) << "\""
          << ",\"basalt_bc15_task_run_id\":\"" << json_escape(em.task_run_id) << "\""
          << ",\"basalt_objective_scope\":\"" << kObjectiveScopeTag << "\""
          << ",\"basalt_init_seed\":\"" << em.init_seed << "\""
          << ",\"basalt_planned_updates\":\"" << em.planned_updates << "\""
          << ",\"basalt_effective_updates_applied\":\"" << em.effective_updates_applied << "\""
          << ",\"basalt_resumed_from_ckpt_path\":\"" << json_escape(em.has_resume ? em.resumed_from_ckpt_basename : "") << "\""
          << ",\"basalt_resumed_from_ckpt_sha256\":\"" << json_escape(em.has_resume ? em.resumed_from_ckpt_sha256 : "") << "\""
          << ",\"basalt_resumed_from_step\":\"" << (em.has_resume ? std::to_string(em.resumed_from_step) : std::string("")) << "\"";

    std::string new_hdr = hdr.substr(0, brace_close) + extra.str() + hdr.substr(brace_close);
    while (!new_hdr.empty() && new_hdr.back() == ' ') new_hdr.pop_back();
    while ((new_hdr.size() % 8u) != 0u) new_hdr.push_back(' ');

    const uint64_t new_hdr_len = static_cast<uint64_t>(new_hdr.size());
    const size_t payload_off = 8u + static_cast<size_t>(hdr_len);
    const size_t payload_len = raw.size() - payload_off;
    std::string out_buf;
    out_buf.resize(8u + new_hdr.size() + payload_len);
    std::memcpy(out_buf.data(), &new_hdr_len, sizeof(uint64_t));
    std::memcpy(out_buf.data() + 8u, new_hdr.data(), new_hdr.size());
    if (payload_len > 0u) {
        std::memcpy(out_buf.data() + 8u + new_hdr.size(), raw.data() + payload_off, payload_len);
    }
    if (!l4::write_bytes_atomic(st_path, out_buf.data(), out_buf.size(), err)) return false;
    prep.safetensors_sha256 = l4::Sha256::hash_hex(out_buf.data(), out_buf.size());
    prep.safetensors_bytes = static_cast<uint64_t>(out_buf.size());
    return true;
}

bool write_c6_peft_provenance(const std::string& peft_dir,
                              const l4::CheckpointBundle& bundle,
                              const l4::PeftExportReport& prep,
                              const C6ExportMeta& em,
                              std::string& err) {
    std::ostringstream p;
    p << "{\n"
      << "  \"snapshot_type\": \"rego_peft_fp32_immutable\",\n"
      << "  \"directive\": \"" << json_escape(em.directive) << "\",\n"
      << "  \"arm_id\": \"" << json_escape(em.arm_id) << "\",\n"
      << "  \"phase_scales\": [" << fmt_f64(em.phase_scales.s_in) << ", "
                                 << fmt_f64(em.phase_scales.s_think) << ", "
                                 << fmt_f64(em.phase_scales.s_act) << "],\n"
      << "  \"loss_mode\": \"" << c8::c8_loss_mode_name(em.loss_mode) << "\",\n"
      << "  \"legal_mass_weight\": " << fmt_f64(em.legal_mass_weight) << ",\n"
      << "  \"kl_ref_weight\": " << fmt_f64(em.kl_ref_weight) << ",\n"
      << "  \"init_weight_sha256\": " << json_opt_str(!em.init_weight_sha256.empty(), em.init_weight_sha256) << ",\n"
      << "  \"dtype\": \"F32\",\n"
      << "  \"bf16_used\": false,\n"
      << "  \"external_classifier_head\": false,\n"
      << "  \"gdn_channel_order\": \"" << kGdnChannelOrderNative << "\",\n"
      << "  \"objective_scope\": \"" << kObjectiveScopeTag << "\",\n"
      << "  \"prefix_stop_gradient\": true,\n"
      << "  \"fixed_final_step_locked\": true,\n"
      << "  \"zero_old_weight_reuse_verified\": true,\n"
      << "  \"thinking_text_persisted\": false,\n"
      << "  \"base_model_sha256\": \"" << json_escape(bundle.provenance.base_model_sha256) << "\",\n"
      << "  \"engine_git_commit\": \"" << json_escape(bundle.provenance.engine_git_commit) << "\",\n"
      << "  \"rego_parent_commit\": \"" << json_escape(bundle.provenance.rego_parent_commit) << "\",\n"
      << "  \"model_arch\": \"" << json_escape(bundle.provenance.model_arch) << "\",\n"
      << "  \"adapter_name\": \"" << json_escape(bundle.provenance.adapter_name) << "\",\n"
      << "  \"generation_id\": " << bundle.provenance.generation_id << ",\n"
      << "  \"training_origin\": \"" << json_escape(bundle.provenance.training_origin) << "\",\n"
      << "  \"bc15_task_run_id\": \"" << json_escape(em.task_run_id) << "\",\n"
      << "  \"init_seed\": " << em.init_seed << ",\n"
      << "  \"step\": " << bundle.bank_snapshot.step << ",\n"
      << "  \"planned_updates\": " << em.planned_updates << ",\n"
      << "  \"effective_updates_applied\": " << em.effective_updates_applied << ",\n"
      << "  \"batch_size\": " << em.batch_size << ",\n"
      << "  \"num_epochs\": " << em.num_epochs << ",\n"
      << "  \"adapter_config_sha256\": \"" << json_escape(prep.config_sha256) << "\",\n"
      << "  \"adapter_model_safetensors_sha256\": \"" << json_escape(prep.safetensors_sha256) << "\",\n"
      << "  \"adapter_model_safetensors_bytes\": " << prep.safetensors_bytes << ",\n"
      << "  \"resumed_from_ckpt_path\": " << json_opt_str(em.has_resume, em.resumed_from_ckpt_basename) << ",\n"
      << "  \"resumed_from_ckpt_sha256\": " << json_opt_str(em.has_resume, em.resumed_from_ckpt_sha256) << ",\n"
      << "  \"resumed_from_step\": " << (em.has_resume ? std::to_string(em.resumed_from_step) : std::string("null")) << "\n"
      << "}\n";
    return write_text_file_atomic((fs::path(peft_dir) / "basalt_provenance.json").string(), p.str(), err);
}

}  // namespace

// ============================================================================
// 9. Public Driver Entrypoint (`mode == "c6_train"`)
// ============================================================================

int run_c6_train_driver(basalt::models::qwen4exp::generate::Context& context,
                        const std::string& cfg_path) {
    const auto t_driver_enter = SteadyClock::now();
    auto& g = *context.g;
    auto& wt = *context.wt;
    auto& ss = *context.ss;
    auto& native_head = *context.native_head;
    auto& thits = *context.thits;
    auto& host_res = *context.host_res;
    auto& xcache = *context.xcache;
    const int64_t n_vocab = *context.n_vocab;
    std::string err;

    basalt::log::info("basalt train-c6", "C6 native LoRA driver starting: %s", cfg_path.c_str());

    if (!context.train_lora_dev) {
        basalt::log::error("basalt train-c6", "train_lora_dev is null");
        return 2;
    }
    if (!context.model_file) {
        basalt::log::error("basalt train-c6", "model_file is null (pack tokenizer required)");
        return 2;
    }
    auto& lora_dev = *context.train_lora_dev;

    std::string cfg_text;
    if (!read_text_file(cfg_path, cfg_text, err)) {
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 2;
    }
    JVal cfg;
    JsonParser jp(cfg_text);
    if (!jp.parse(cfg, err) || !cfg.is_obj()) {
        basalt::log::error("basalt train-c6", "invalid config JSON: %s", err.c_str());
        return 2;
    }
    if (!validate_c6_config_guards(cfg, err)) {
        std::fprintf(stderr, "[C6_HARD_REFUSAL] %s\n", err.c_str());
        std::fflush(stderr);
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 2;
    }

    const std::string mode = cfg.get_str("mode", "c6_train");
    const bool zero_update_probe =
        (mode == "c6_zero_update_probe") || (mode == "c6_m1_boundary_probe") ||
        (mode == "c8_zero_update_probe") || cfg.get_bool("zero_update_probe", false);
    if (mode != "c6_train" && mode != "c6_zero_update_probe" && mode != "c6_m1_boundary_probe" &&
        mode != "c8_train" && mode != "c8_zero_update_probe") {
        basalt::log::error("basalt train-c6", "unsupported C6/C8 mode: %s", mode.c_str());
        return 2;
    }

    c8::C8ArmConfig arm_cfg;
    if (!parse_c8_arm_config(cfg, arm_cfg, err)) {
        std::fprintf(stderr, "[C8_HARD_REFUSAL] %s\n", err.c_str());
        std::fflush(stderr);
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 2;
    }
    const bool is_c8_run = (mode == "c8_train" || mode == "c8_zero_update_probe" ||
                            arm_cfg.arm_id.rfind("C8-", 0) == 0);
    const std::string directive_tag = is_c8_run ? "BC-3407-16" : "BC-3407-15";

    const std::string out_dir = cfg.get_str("out_dir", is_c8_run ? "c8_out" : "c6_out");
    {
        std::error_code ec;
        fs::create_directories(out_dir, ec);
    }

    const std::string adapter_name = cfg.get_str("adapter_name", "alpha_c6");
    if (!l4::is_valid_adapter_name(adapter_name)) {
        basalt::log::error("basalt train-c6", "invalid adapter_name: %s", adapter_name.c_str());
        return 2;
    }
    const std::string task_run_id = cfg.get_str("task_run_id", (is_c8_run ? "bc16_c8_" : "bc15_c6_") + adapter_name);
    const std::string expected_commit = std::string(is_c8_run ? kC8CommitPrefix : kC6CommitPrefix) + task_run_id;
    const uint64_t generation_id = static_cast<uint64_t>(cfg.get_i64("generation_id", 1));
    // Decoupled `init_seed` (valid initialization seeds) strictly controls fresh LoRA A/B init ONLY!
    const uint64_t init_seed = static_cast<uint64_t>(
        cfg.get_i64("init_seed", cfg.get_i64("seed", static_cast<int64_t>(kDefaultTrainingSeed))));
    const uint64_t decode_rng_seed = static_cast<uint64_t>(
        cfg.get_i64("decode_seed", static_cast<int64_t>(kDefaultTrainingSeed)));
    const int batch_size = static_cast<int>(cfg.get_i64("batch_size", 2));
    const int num_epochs = static_cast<int>(cfg.get_i64("num_epochs", 2));
    const uint64_t planned_updates = static_cast<uint64_t>(cfg.get_i64("planned_updates", zero_update_probe ? 0 : 32));
    const uint64_t stop_after_planned_step = static_cast<uint64_t>(
        cfg.get_i64("stop_after_planned_step", static_cast<int64_t>(planned_updates)));
    const int max_thinking_tokens = static_cast<int>(cfg.get_i64("max_thinking_tokens", kDefaultMaxThinkingTokens));
    const int max_gap_tokens = static_cast<int>(cfg.get_i64("max_gap_tokens", kDefaultMaxGapTokens));
    const double forward_parity_tol = cfg.get_f64("forward_parity_tol", kFrozenForwardParityTol);
    const double gate1_zero_tol = cfg.get_f64("gate1_zero_tol", 0.0);
    const bool run_gate1 = cfg.get_bool("run_gate1_zero_init_parity", true);
    const bool run_post_disable_check = cfg.get_bool("run_post_train_disable_parity", !zero_update_probe);
    const bool include_routed = cfg.get_bool("include_routed_experts", true);
    const bool include_router_grad = cfg.get_bool("include_router_weight_grad", true);
    const uint64_t save_ckpt_at_planned_step = static_cast<uint64_t>(cfg.get_i64("save_ckpt_at_planned_step", 0));
    const std::string save_ckpt_path = cfg.get_str("save_ckpt_path", "");
    const std::string resume_ckpt_path = cfg.get_str("resume_ckpt_path", "");
    const std::string peft_export_dir = cfg.get_str("peft_export_dir", "");
    const std::string data_jsonl = cfg.get_str("data_jsonl", "");

    if (forward_parity_tol <= 0.0 || forward_parity_tol > kFrozenForwardParityTol || !std::isfinite(forward_parity_tol)) {
        basalt::log::error("basalt train-c6", "Training config refused: invalid forward_parity_tol=%.6e (> 1e-4)",
                           forward_parity_tol);
        return 2;
    }
    if (!std::isfinite(gate1_zero_tol) || gate1_zero_tol != 0.0) {
        basalt::log::error("basalt train-c6", "Training config refused: invalid gate1_zero_tol=%.6e (must be exact 0.0)",
                           gate1_zero_tol);
        return 2;
    }

    if (zero_update_probe) {
        if (planned_updates != 0 || stop_after_planned_step != 0) {
            basalt::log::error("basalt train-c6",
                               "Training config refused: zero_update_probe requires planned_updates==0 and stop_after_planned_step==0");
            return 2;
        }
        if (!resume_ckpt_path.empty() || !peft_export_dir.empty()) {
            basalt::log::error("basalt train-c6",
                               "Training config refused: zero_update_probe forbids resume_ckpt_path and peft_export_dir");
            return 2;
        }
    } else if (batch_size <= 0 || (planned_updates == 0 && stop_after_planned_step != 0) || data_jsonl.empty()) {
        basalt::log::error("basalt train-c6", "invalid batch_size/planned_updates or empty data_jsonl");
        return 2;
    }

    // 1. Initialize Pack Tokenizer & Load Scheduled Training Samples (or Probe Items for zero_update_probe)
    PackTokenizerBundle pack_tok;
    if (!pack_tok.init_from_model_file(*context.model_file, n_vocab, err)) {
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 1;
    }

    struct ZeroUpdateProbeItem {
        std::string item_id;
        std::string input_sha256;
        std::string probe_kind;   // "fixed_prefix_replay" | "live_high_same_round"
        std::string prefix_kind;  // "public_engineering_vector" | "high_thinking_memfd" | "live_high"
        std::vector<int32_t> tokens;
        int64_t decision_pos = -1;
        int32_t legal_0 = kQwen4TokenA;
        int32_t legal_1 = kQwen4TokenB;
        std::string gen_raw_logits_out;
        std::string train_raw_logits_out;
        bool self_repeat_check = true;
    };
    std::vector<ZeroUpdateProbeItem> probe_items;
    std::vector<C6TrainSample> samples;

    if (zero_update_probe) {
        const bool default_live_high = cfg.get_bool("live_high_gen", false);
        const bool allow_public_disk = cfg.get_bool("allow_public_deterministic_disk_file", false);
        auto parse_probe_obj = [&](const JVal& item, bool from_in_ram_fd, const std::string& loc) -> bool {
            if (!item.is_obj()) { err = loc + ": expected JSON object"; return false; }
            ZeroUpdateProbeItem pi;
            pi.item_id = item.get_str("item_id", item.get_str("id", "probe_" + std::to_string(probe_items.size())));
            pi.input_sha256 = item.get_str("input_sha256", "");
            pi.probe_kind = item.get_str(
                "probe_kind", default_live_high ? "live_high_same_round" : "fixed_prefix_replay");
            pi.prefix_kind = item.get_str(
                "prefix_kind",
                pi.probe_kind == "live_high_same_round"
                    ? "live_high"
                    : (from_in_ram_fd ? "high_thinking_memfd" : "public_engineering_vector"));
            pi.gen_raw_logits_out = item.get_str("dump_gen_raw_logits_path", item.get_str("gen_raw_logits_out", ""));
            pi.train_raw_logits_out = item.get_str("dump_train_raw_logits_path", item.get_str("train_raw_logits_out", ""));
            pi.self_repeat_check = item.get_bool("self_repeat_check", true);
            if (!pi.gen_raw_logits_out.empty() && !is_ephemeral_ram_dump_path(pi.gen_raw_logits_out)) {
                err = loc + ": Training config refused: dump_gen_raw_logits_path must be under /dev/shm/ or /proc/.../fd/";
                return false;
            }
            if (!pi.train_raw_logits_out.empty() && !is_ephemeral_ram_dump_path(pi.train_raw_logits_out)) {
                err = loc + ": Training config refused: dump_train_raw_logits_path must be under /dev/shm/ or /proc/.../fd/";
                return false;
            }
            if (const JVal* leg = item.get("legal_token_ids"); leg && leg->is_arr() && leg->arr.size() == 2u) {
                pi.legal_0 = static_cast<int32_t>(std::llround(leg->arr[0].num));
                pi.legal_1 = static_cast<int32_t>(std::llround(leg->arr[1].num));
            }
            if (pi.legal_0 == pi.legal_1) { err = loc + ": duplicate legal_token_ids"; return false; }

            if (pi.probe_kind == "fixed_prefix_replay") {
                const bool public_disk_ok =
                    allow_public_disk && item.get_bool("prefix_is_public_non_thinking", false) &&
                    (pi.prefix_kind == "public_engineering_vector");
                if (!from_in_ram_fd && !public_disk_ok) {
                    err = loc + ": Training config refused: fixed_prefix_replay MUST arrive via /proc/.../fd/ memfd (NEVER on disk!)";
                    return false;
                }
                const JVal* toks = item.get("full_prefix_ids");
                if (!toks) toks = item.get("prompt_token_ids");
                if (!toks || !toks->is_arr() || toks->arr.size() < 2u) {
                    err = loc + ": fixed_prefix_replay requires full_prefix_ids/prompt_token_ids (len >= 2)";
                    return false;
                }
                pi.tokens.reserve(toks->arr.size());
                for (const auto& tv : toks->arr) {
                    const int32_t tid = static_cast<int32_t>(std::llround(tv.num));
                    if (tid < 0 || tid >= n_vocab) { err = loc + ": token ID out of vocab range"; return false; }
                    pi.tokens.push_back(tid);
                }
                pi.decision_pos = item.get_i64("decision_pos", static_cast<int64_t>(pi.tokens.size()) - 1);
                if (pi.decision_pos != static_cast<int64_t>(pi.tokens.size()) - 1) {
                    err = loc + ": decision_pos (" + std::to_string(pi.decision_pos) +
                          ") MUST equal len(full_prefix_ids)-1 (" + std::to_string(pi.tokens.size() - 1) +
                          ") -- off-by-one or target action leaked into prefix!";
                    return false;
                }
            } else if (pi.probe_kind == "live_high_same_round") {
                if (const JVal* ptoks = item.get("prompt_token_ids"); ptoks && ptoks->is_arr() && !ptoks->arr.empty()) {
                    for (const auto& tv : ptoks->arr) pi.tokens.push_back(static_cast<int32_t>(std::llround(tv.num)));
                } else {
                    const std::string ptxt = item.get_str("prompt_text", "");
                    if (ptxt.empty() || ptxt.find("Reasoning effort is set to high.") == std::string::npos) {
                        err = loc + ": live_high_same_round requires high prompt_text or prompt_token_ids";
                        return false;
                    }
                    std::vector<basalt::program::Tokenizer::Span> pspans;
                    if (const JVal* ps = item.get("prompt_plain_byte_spans"); ps && ps->is_arr()) {
                        for (const auto& sp : ps->arr) {
                            if (sp.is_arr() && sp.arr.size() == 2u) {
                                pspans.push_back({static_cast<size_t>(std::llround(sp.arr[0].num)),
                                                  static_cast<size_t>(std::llround(sp.arr[1].num))});
                            }
                        }
                    }
                    std::vector<size_t> cuts;
                    if (const JVal* ca = item.get("prompt_cut_byte_offsets"); ca && ca->is_arr()) {
                        for (const auto& cv : ca->arr) cuts.push_back(static_cast<size_t>(std::llround(cv.num)));
                    }
                    if (!pack_tok.encode_prompt_text(ptxt, pspans, cuts, pi.tokens, err)) return false;
                }
                if (pi.tokens.size() < 2u || pi.tokens.back() != kQwen4OpenThinkId) {
                    err = loc + ": live_high_same_round prompt must end with <think> (248068)";
                    return false;
                }
                for (int32_t tid : pi.tokens) {
                    if (tid == kQwen4CloseThinkId) {
                        err = loc + ": live_high_same_round prompt contains forbidden </think> (248069)";
                        return false;
                    }
                }
            } else {
                err = loc + ": unsupported probe_kind: " + pi.probe_kind;
                return false;
            }
            probe_items.push_back(std::move(pi));
            return true;
        };

        const std::string in_ram_fd = cfg.get_str("in_ram_prefix_fd_path", "");
        const std::string probe_jsonl = !in_ram_fd.empty() ? in_ram_fd : cfg.get_str("probe_jsonl", "");
        if (!in_ram_fd.empty() && !is_in_ram_fd_path(in_ram_fd)) {
            basalt::log::error("basalt train-c6",
                               "Training config refused: in_ram_prefix_fd_path must be /proc/self/fd/<N> or /proc/<pid>/fd/<N>");
            return 2;
        }
        if (!probe_jsonl.empty()) {
            const bool from_fd = is_in_ram_fd_path(probe_jsonl);
            std::string ptext;
            if (!read_text_file(probe_jsonl, ptext, err)) {
                basalt::log::error("basalt train-c6", "probe_jsonl read failed: %s", err.c_str());
                return 2;
            }
            std::istringstream piss(ptext);
            std::string pline;
            int lno = 0;
            while (std::getline(piss, pline)) {
                ++lno;
                while (!pline.empty() && std::isspace(static_cast<unsigned char>(pline.back()))) pline.pop_back();
                size_t first = 0;
                while (first < pline.size() && std::isspace(static_cast<unsigned char>(pline[first]))) ++first;
                if (first >= pline.size()) continue;
                JVal pj;
                JsonParser pjp(pline.substr(first));
                if (!pjp.parse(pj, err) || !parse_probe_obj(pj, from_fd, probe_jsonl + ":" + std::to_string(lno))) {
                    basalt::log::error("basalt train-c6", "%s", err.c_str());
                    return 2;
                }
            }
            // Wipe raw memfd JSON text from RAM immediately after parsing!
            std::fill(ptext.begin(), ptext.end(), '\0');
            ptext.clear();
        }
        if (const JVal* parr = cfg.get("probe_items"); parr && parr->is_arr()) {
            for (size_t idx = 0; idx < parr->arr.size(); ++idx) {
                if (!parse_probe_obj(parr->arr[idx], false, "probe_items[" + std::to_string(idx) + "]")) {
                    basalt::log::error("basalt train-c6", "%s", err.c_str());
                    return 2;
                }
            }
        }
        if (probe_items.empty()) {
            basalt::log::error("basalt train-c6", "zero_update_probe requires >= 1 item in probe_jsonl or probe_items");
            return 2;
        }
    } else {
        if (!load_c6_train_jsonl(data_jsonl, adapter_name, pack_tok, samples, err)) {
            basalt::log::error("basalt train-c6", "dataset load failed: %s", err.c_str());
            return 2;
        }
        const size_t required_samples = static_cast<size_t>(planned_updates) * static_cast<size_t>(batch_size);
        if (samples.size() < required_samples) {
            basalt::log::error("basalt train-c6",
                               "dataset has %zu rows < planned_updates(%llu) * batch_size(%d) = %zu",
                               samples.size(), (unsigned long long)planned_updates, batch_size, required_samples);
            return 2;
        }
    }

    // 2. Initialize Verifier over 100% VRAM Resident MXFP8 Experts
    basalt::core::VerifyHits vh;
    vh.d_res = thits.d_res;
    vh.h_res = host_res.empty() ? nullptr : host_res.data();
    vh.cache_base = thits.cache_base;
    vh.blob = thits.blob;
    vh.slot_off = xcache.slot_offsets();
    vh.n_slots = xcache.slots();

    basalt::core::Verifier ver;
    const int ver_max_t = (arm_cfg.loss_mode == c8::C8LossMode::CE2PlusKlRef)
                              ? std::max(2, arm_cfg.teacher_replay_chunk_t)
                              : 2;
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, ver_max_t, err)) {
        basalt::log::error("basalt train-c6", "Verifier::init failed: %s", err.c_str());
        return 1;
    }
    if (!ver.is_all_resident()) {
        basalt::log::error("basalt train-c6",
                           "Verifier NOT 100%% VRAM resident (ar_on == false); refusing C6 training");
        return 1;
    }
    cudaStream_t cs = ver.stream();
    const TrainGeometry tg = build_train_geometry(g, *context.rope_cfg, n_vocab);

    // 3. Parse Target Descriptors, Build Frozen Weight Views & Allocate Tape/Workspace
    std::vector<l4::LayerTargetDesc> descs;
    int layer_start = 37;
    if (!parse_targets_from_config(cfg, descs, layer_start, err)) {
        basalt::log::error("basalt train-c6", "targets error: %s", err.c_str());
        return 2;
    }
    int max_rank = 1;
    for (const auto& d : descs) max_rank = std::max(max_rank, static_cast<int>(d.rank));

    size_t max_prompt_len = 0;
    for (const auto& s : samples) max_prompt_len = std::max(max_prompt_len, s.prompt_tokens.size());
    for (const auto& pi : probe_items) max_prompt_len = std::max(max_prompt_len, pi.tokens.size());
    const int req_kv_cells = static_cast<int>(max_prompt_len) + max_thinking_tokens + max_gap_tokens + 64;
    const int cfg_kv_cells = static_cast<int>(cfg.get_i64("max_kv_cells", kDefaultMaxKvCells));
    const int max_kv_cells = std::clamp(std::max(req_kv_cells, cfg_kv_cells), 4096, 16384);

    HeadI8View head_view;
    HcHalfWeightsView output_hc;
    std::vector<LayerWeightsView> layer_weights;
    if (!build_all_weight_views(wt, native_head, tg, layer_start, head_view, output_hc, layer_weights, err)) {
        basalt::log::error("basalt train-c6", "weight views failed: %s", err.c_str());
        return 1;
    }

    ForwardTape tape;
    BackpropWorkspace ws;
    if (!tape.init(tg, layer_start, max_kv_cells, /*max_legal=*/4, err) ||
        !ws.init(tg, max_rank, max_kv_cells, /*max_legal=*/4, err)) {
        basalt::log::error("basalt train-c6", "tape/ws init failed (max_kv_cells=%d): %s", max_kv_cells, err.c_str());
        return 1;
    }
    BackpropEngine backprop;

    // 4. Optimizer Config & Fresh-From-Scratch (OR Verified Same-Task Recovery) ParamBank
    l4::AdamWConfig opt_cfg;
    opt_cfg.lr = static_cast<float>(cfg.get_f64("lr", 1e-3));
    opt_cfg.beta1 = static_cast<float>(cfg.get_f64("beta1", 0.9));
    opt_cfg.beta2 = static_cast<float>(cfg.get_f64("beta2", 0.999));
    opt_cfg.eps = static_cast<float>(cfg.get_f64("eps", 1e-8));
    opt_cfg.weight_decay = static_cast<float>(cfg.get_f64("weight_decay", 0.01));
    opt_cfg.max_grad_norm = static_cast<float>(cfg.get_f64("max_grad_norm", 1.0));

    l4::CheckpointProvenance publish_prov;
    publish_prov.adapter_name = adapter_name;
    publish_prov.generation_id = generation_id;
    publish_prov.base_model_sha256 = cfg.get_str("base_model_sha256", l4::kExpectedBaseModelSha256);
    publish_prov.engine_git_commit = expected_commit;
    if (publish_prov.base_model_sha256 != l4::kExpectedBaseModelSha256) {
        basalt::log::error("basalt train-c6", "base_model_sha256 mismatch vs pinned 70435cde...");
        return 2;
    }

    l4::LoraParamBank bank;
    l4::DeterministicRng rng = l4::DeterministicRng::from_seed(decode_rng_seed);
    uint64_t batch_cursor = 0;
    std::string init_weight_sha256;
    C6ExportMeta export_meta;
    export_meta.directive = directive_tag;
    export_meta.arm_id = arm_cfg.arm_id;
    export_meta.phase_scales = arm_cfg.phase_scales;
    export_meta.loss_mode = arm_cfg.loss_mode;
    export_meta.legal_mass_weight = arm_cfg.legal_mass_weight;
    export_meta.kl_ref_weight = arm_cfg.kl_ref_weight;
    export_meta.task_run_id = task_run_id;
    export_meta.init_seed = init_seed;
    export_meta.planned_updates = planned_updates;
    export_meta.batch_size = batch_size;
    export_meta.num_epochs = num_epochs;

    if (!resume_ckpt_path.empty()) {
        l4::LoadExpectation expect;
        expect.expected_base_model_sha256 = l4::kExpectedBaseModelSha256;
        expect.expected_layers = descs;
        l4::CheckpointBundle staged;
        l4::CheckpointIntegrityReport rep;
        const auto st_b = l4::load_checkpoint_bundle(resume_ckpt_path, expect, staged, &rep, err);
        if (st_b != l4::CheckpointStatus::OK) {
            std::fprintf(stderr, "[C6_RESUME_REFUSED] status=%s detail=%s\n",
                         l4::checkpoint_status_name(st_b), err.c_str());
            return 1;
        }
        // Strict same-task lineage check BEFORE loading into GPU bank!
        if (staged.provenance.adapter_name != adapter_name ||
            staged.provenance.engine_git_commit != expected_commit) {
            std::fprintf(stderr,
                         "[C6_HARD_REFUSAL] cross-task or cross-adapter resume rejected: "
                         "ckpt=(adapter=%s commit=%s) expected=(adapter=%s commit=%s)\n",
                         staged.provenance.adapter_name.c_str(),
                         staged.provenance.engine_git_commit.c_str(),
                         adapter_name.c_str(), expected_commit.c_str());
            return 2;
        }
        l4::CheckpointProvenance loaded_prov;
        const auto st = l4::load_checkpoint_into_bank(
            resume_ckpt_path, expect, bank, loaded_prov, opt_cfg, rng, batch_cursor, cs, &rep, err);
        if (st != l4::CheckpointStatus::OK) {
            basalt::log::error("basalt train-c6", "load_checkpoint_into_bank failed: %s", err.c_str());
            return 1;
        }
        init_weight_sha256 = cfg.get_str("expected_init_weight_sha256", "");
        export_meta.init_weight_sha256 = init_weight_sha256;
        export_meta.has_resume = true;
        export_meta.resumed_from_ckpt_basename = fs::path(resume_ckpt_path).filename().string();
        export_meta.resumed_from_ckpt_sha256 = rep.whole_file_disk_sha256;
        export_meta.resumed_from_step = bank.step();
    } else {
        if (!bank.init_fresh(descs, init_seed, true, cs, err)) {
            basalt::log::error("basalt train-c6", "bank init_fresh failed: %s", err.c_str());
            return 1;
        }
        if (!l4::compute_bank_state_sha256(bank, cs, init_weight_sha256, err)) {
            basalt::log::error("basalt train-c6", "init_weight_sha256 computation failed: %s", err.c_str());
            return 1;
        }
        export_meta.init_weight_sha256 = init_weight_sha256;
    }

    const double driver_setup_ms = elapsed_ms(t_driver_enter, SteadyClock::now());
    const double model_startup_ms =
        (context.t_start != nullptr) ? elapsed_ms(*context.t_start, SteadyClock::now()) : driver_setup_ms;
    double peak_vram_mib = current_vram_used_mib();

    LiveDeviceBinding binding;
    LiveScaleController scale_ctrl{&binding, &bank, &lora_dev, cs, false, -1.0f};

    // Reusable non-aliasing device scratch buffer for exact micro-batch gradient averaging
    // (avoids __restrict__ aliasing UB in launch_axpy_f32 and eliminates cancellation).
    struct GradScaleScratch {
        float* d_tmp = nullptr;
        size_t cap_numel = 0;
        ~GradScaleScratch() { if (d_tmp) cudaFree(d_tmp); }
        bool init(size_t n, std::string& e) {
            if (n == 0) return true;
            if (cudaMalloc(&d_tmp, n * sizeof(float)) != cudaSuccess) {
                e = "GradScaleScratch: cudaMalloc failed";
                return false;
            }
            cap_numel = n;
            return true;
        }
        bool scale_non_aliasing(float* d_grad, float factor, size_t n, cudaStream_t s) const {
            if (n == 0) return true;
            if (!d_tmp || n > cap_numel) return false;
            return cudaMemsetAsync(d_tmp, 0, n * sizeof(float), s) == cudaSuccess &&
                   launch_axpy_f32(d_tmp, d_grad, factor, n, s) == cudaSuccess &&
                   cudaMemcpyAsync(d_grad, d_tmp, n * sizeof(float), cudaMemcpyDeviceToDevice, s) == cudaSuccess;
        }
    } grad_scale_scratch;
    if (!grad_scale_scratch.init(std::max(bank.total_a_numel(), bank.total_b_numel()), err)) {
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 1;
    }

    // Reusable boundary snapshot container (holds single ~62.8 MiB d_gdn_state VRAM buffer across all samples!)
    LiveHighBoundary reusable_bnd;

    // ========================================================================
    // 4B. Strict Zero-Update Boundary Parity Probe Mode (0 AdamW updates!)
    // ========================================================================
    if (zero_update_probe) {
        const bool is_c8_probe = (mode == "c8_zero_update_probe") || is_c8_run;
        const bool probe_use_arm_phase = cfg.get_bool("probe_use_arm_phase_scales", is_c8_probe);
        const bool check_c8c_pre_close =
            probe_use_arm_phase &&
            arm_cfg.phase_scales.s_in == 0.0 &&
            arm_cfg.phase_scales.s_think == 0.0 &&
            arm_cfg.phase_scales.s_act > 0.0;
        const bool probe_need_teacher =
            probe_use_arm_phase && (arm_cfg.loss_mode == c8::C8LossMode::CE2PlusKlRef);
        const bool probe_use_dense_bwd =
            (arm_cfg.loss_mode == c8::C8LossMode::CE2PlusLegalMass) ||
            (arm_cfg.loss_mode == c8::C8LossMode::CE2PlusKlRef);

        std::ostringstream rep;
        rep << "{\n"
            << "  \"schema_version\": \"" << (is_c8_probe ? "bc_3407_16_c8_zero_update_probe_v1"
                                                           : "bc_3407_15_c6_zero_update_probe_v1") << "\",\n"
            << "  \"directive\": \"" << json_escape(directive_tag) << "\",\n"
            << "  \"arm_id\": \"" << json_escape(arm_cfg.arm_id) << "\",\n"
            << "  \"phase_scales\": [" << fmt_f64(arm_cfg.phase_scales.s_in) << ", "
            << fmt_f64(arm_cfg.phase_scales.s_think) << ", " << fmt_f64(arm_cfg.phase_scales.s_act) << "],\n"
            << "  \"loss_mode\": \"" << c8::c8_loss_mode_name(arm_cfg.loss_mode) << "\",\n"
            << "  \"legal_mass_weight\": " << fmt_f64(arm_cfg.legal_mass_weight) << ",\n"
            << "  \"kl_ref_weight\": " << fmt_f64(arm_cfg.kl_ref_weight) << ",\n"
            << "  \"dense_head_backward_used\": " << (probe_use_dense_bwd ? "true" : "false") << ",\n"
            << "  \"init_seed\": " << init_seed << ",\n"
            << "  \"init_weight_sha256\": " << json_opt_str(!init_weight_sha256.empty(), init_weight_sha256) << ",\n"
            << "  \"bank_step_at_probe\": " << bank.step() << ",\n"
            << "  \"pid\": " << current_os_pid() << ",\n"
            << "  \"adapter_name\": \"" << json_escape(adapter_name) << "\",\n"
            << "  \"base_model_sha256\": \"" << json_escape(publish_prov.base_model_sha256) << "\",\n"
            << "  \"effective_updates_applied\": 0,\n"
            << "  \"adamw_steps_executed\": 0,\n"
            << "  \"prefill_path\": \"verifier_token_by_token_T1\",\n"
            << "  \"decode_window_width\": 1,\n"
            << "  \"ar_on\": true,\n"
            << "  \"head_keep\": 0,\n"
            << "  \"forward_parity_tol\": " << fmt_f64(forward_parity_tol) << ",\n"
            << "  \"gate1_zero_tol\": " << fmt_f64(gate1_zero_tol) << ",\n"
            << "  \"model_startup_ms\": " << fmt_f64(model_startup_ms) << ",\n"
            << "  \"thinking_text_persisted\": false,\n"
            << "  \"items\": [\n";

        bool all_items_passed = true;
        for (size_t idx = 0; idx < probe_items.size(); ++idx) {
            auto& pi = probe_items[idx];
            const auto t_item0 = SteadyClock::now();
            const int32_t legal_arr[2] = {pi.legal_0, pi.legal_1};
            std::string prefix_token_sha;
            bool bnd_valid = false;
            std::string bnd_status = "ok";
            int64_t dec_pos = -1;
            int32_t dec_tok = -1;
            int think_cnt = 0;
            int gap_cnt = 0;
            bool empty_think = false;
            int64_t trans_think_pos = -1;
            int64_t trans_act_pos = -1;
            std::string first_vis_cat = "none";
            std::vector<float> gen_full(static_cast<size_t>(n_vocab), 0.0f);
            bool has_c8c_pre_close_cmp = false;
            double c8c_pre_close_max_abs = -1.0;
            bool c8c_pre_close_think_cnt_match = false;
            std::vector<float> c8c_pre_close_logits;
            int c8c_think_cnt = -1;

            scale_ctrl.invalidate();
            if (!lora_dev.bind_live_device_slots({}, err)) {
                basalt::log::error("basalt train-c6", "probe unbind failed: %s", err.c_str());
                return 1;
            }

            if (pi.probe_kind == "fixed_prefix_replay") {
                prefix_token_sha = l4::Sha256::hash_hex(pi.tokens.data(), pi.tokens.size() * sizeof(int32_t));
                dec_pos = pi.decision_pos;
                dec_tok = pi.tokens[static_cast<size_t>(dec_pos)];
                if (dec_pos + 1 > max_kv_cells) {
                    basalt::log::error("basalt train-c6", "probe item %s decision_pos=%lld exceeds max_kv_cells=%d",
                                       pi.item_id.c_str(), (long long)dec_pos, max_kv_cells);
                    return 1;
                }
                if (!ver.wait_commit(err)) return 1;
                basalt::core::session_zero(ss, g, nullptr, cs);
                ss.ple_prev[0] = -1;
                ss.ple_prev[1] = -1;
                if (cudaStreamSynchronize(cs) != cudaSuccess) return 1;

                ver.set_head_sampling(false);
                for (int64_t p = 0; p < dec_pos; ++p) {
                    int32_t tok = pi.tokens[static_cast<size_t>(p)];
                    int32_t dummy = 0;
                    if (!ver.run(1, &tok, p, nullptr, nullptr, &dummy, err)) return 1;
                    if (!ver.commit(1, err)) return 1;
                }
                if (!ver.wait_commit(err)) return 1;
                if (!reusable_bnd.snap_before_boundary.capture(ss, g, dec_pos, cs, err)) return 1;

                basalt::kernels::SamplerParams sp_g{};
                sp_g.greedy = true;
                sp_g.temperature = 0.0f;
                ver.set_sampling(sp_g);
                ver.set_head_sampling(true);
                int32_t next_tok = -1;
                if (!ver.run(1, &dec_tok, dec_pos, nullptr, nullptr, &next_tok, err)) return 1;
                if (!ver.exact_head_rows(1, err)) return 1;
                if (cudaStreamSynchronize(cs) != cudaSuccess) {
                    basalt::log::error("basalt train-c6", "probe cudaStreamSynchronize failed after exact_head_rows");
                    return 1;
                }
                if (!ver.copy_logits(0, gen_full.data())) return 1;
                bnd_valid = true;
                if (next_tok == pi.legal_0) first_vis_cat = "A";
                else if (next_tok == pi.legal_1) first_vis_cat = "B";
                else if (next_tok == kQwen4LeadingSpaceA) first_vis_cat = "leading_space_A";
                else if (next_tok == kQwen4LeadingSpaceB) first_vis_cat = "leading_space_B";
                else if (next_tok == kQwen4EosId || next_tok == kQwen4PadId) first_vis_cat = "eos";
                else first_vis_cat = "other";
            } else {
                if (!run_live_high_prefix_to_boundary(ver, ss, g, pi.tokens, pack_tok.whitespace_gap_ids,
                                                      max_thinking_tokens, max_gap_tokens, max_kv_cells,
                                                      n_vocab, pi.legal_0, pi.legal_1, reusable_bnd, err,
                                                      probe_use_arm_phase ? &arm_cfg.phase_scales : nullptr,
                                                      probe_use_arm_phase ? &scale_ctrl : nullptr,
                                                      probe_need_teacher,
                                                      check_c8c_pre_close))
                    return 1;
                bnd_valid = reusable_bnd.boundary_valid;
                bnd_status = reusable_bnd.status;
                dec_pos = reusable_bnd.boundary_pos;
                dec_tok = reusable_bnd.boundary_input_token;
                think_cnt = reusable_bnd.thinking_tokens_count;
                gap_cnt = reusable_bnd.gap_tokens_count;
                empty_think = reusable_bnd.empty_think;
                trans_think_pos = reusable_bnd.phase_fsm.transition_to_think_pos;
                trans_act_pos = reusable_bnd.phase_fsm.transition_to_action_pos;
                first_vis_cat = reusable_bnd.gen_first_vis_category;
                if (bnd_valid) gen_full = reusable_bnd.gen_full_logits;
                if (check_c8c_pre_close && bnd_valid && !reusable_bnd.pre_close_full_logits.empty()) {
                    c8c_pre_close_logits = std::move(reusable_bnd.pre_close_full_logits);
                    c8c_think_cnt = think_cnt;
                }
            }

            LogitParityMetrics pm;
            double z_b_max = std::numeric_limits<double>::infinity();
            double dis_max = std::numeric_limits<double>::infinity();
            double rep_max = std::numeric_limits<double>::infinity();
            bool head_screened = false;
            int head_keep_val = -1;
            bool has_c8_loss_diag = false;
            c8::C8LossGradStats probe_lst{};
            double probe_teacher_ms = 0.0;

            if (bnd_valid) {
                auto eval_probe_train = [&](bool mount, float sc, std::vector<float>& out_f) -> bool {
                    if (!reusable_bnd.snap_before_boundary.restore(ss, g, cs, err)) return false;
                    scale_ctrl.invalidate();
                    if (!mount) {
                        if (!lora_dev.bind_live_device_slots({}, err)) return false;
                    } else {
                        if (!binding.sync_and_bind(bank, lora_dev, sc, cs, err)) return false;
                    }
                    basalt::core::Verifier::TrainForwardRequest req;
                    req.token = dec_tok;
                    req.pos = dec_pos;
                    req.tape = &tape;
                    req.host_legal_ids = legal_arr;
                    req.num_legal = 2;
                    req.target_legal_idx = 0;  // dummy: backward() is NEVER called!
                    int32_t amax = -1;
                    if (!ver.run_eager_for_train(req, &amax, err)) return false;
                    head_screened = head_screened || ver.head_was_screened();
                    head_keep_val = ver.head_keep_setting();
                    if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
                        err = "HARD INVARIANT VIOLATION: head was screened in zero_update_probe";
                        return false;
                    }
                    if (cudaStreamSynchronize(cs) != cudaSuccess) {
                        err = "zero_update_probe: cudaStreamSynchronize failed before copy_logits";
                        return false;
                    }
                    out_f.resize(static_cast<size_t>(n_vocab));
                    return ver.copy_logits(0, out_f.data());
                };

                const float act_sc = probe_use_arm_phase ? static_cast<float>(arm_cfg.phase_scales.s_act) : 1.0f;
                std::vector<float> t_base, t_base_rep, t_act, t_dis;
                if (!eval_probe_train(false, 0.0f, t_base) ||
                    !eval_probe_train(true, act_sc, t_act) ||
                    !eval_probe_train(true, 0.0f, t_dis)) {
                    basalt::log::error("basalt train-c6", "probe train forward failed: %s", err.c_str());
                    return 1;
                }
                if (pi.self_repeat_check) {
                    if (!eval_probe_train(false, 0.0f, t_base_rep)) return 1;
                    rep_max = compute_max_abs_diff(t_base, t_base_rep);
                } else {
                    rep_max = 0.0;
                }

                const std::vector<float>& t_cmp =
                    (probe_use_arm_phase && pi.probe_kind != "fixed_prefix_replay") ? t_act : t_base;
                pm = compute_logit_parity_fp64(gen_full, t_cmp, pi.legal_0, pi.legal_1, forward_parity_tol);
                z_b_max = compute_max_abs_diff(t_act, t_base);
                dis_max = compute_max_abs_diff(t_dis, t_base);

                // Optional C8 loss & Arm E clean-BASE same-prefix teacher replay diagnostic (0 updates!)
                if (is_c8_probe) {
                    std::vector<float> probe_z0;
                    if (probe_need_teacher && !reusable_bnd.ephemeral_prefix_tokens.empty()) {
                        scale_ctrl.invalidate();
                        if (!run_clean_base_teacher_replay(ver, ss, g, reusable_bnd.ephemeral_prefix_tokens,
                                                           arm_cfg.teacher_replay_chunk_t, n_vocab, scale_ctrl,
                                                           probe_z0, probe_teacher_ms, err)) {
                            reusable_bnd.wipe_ephemeral_prefix();
                            basalt::log::error("basalt train-c6", "probe teacher replay failed: %s", err.c_str());
                            return 1;
                        }
                    }
                    reusable_bnd.wipe_ephemeral_prefix();
                    std::vector<float> tmp_g;
                    const bool need_z0 = (arm_cfg.loss_mode == c8::C8LossMode::CE2PlusKlRef);
                    if (!need_z0 || !probe_z0.empty()) {
                        if (!c8::compute_c8_loss_and_grad_f64(
                                arm_cfg.loss_mode, t_cmp, need_z0 ? &probe_z0 : nullptr,
                                pi.legal_0, pi.legal_1, 0, arm_cfg.legal_mass_weight, arm_cfg.kl_ref_weight,
                                probe_use_dense_bwd ? &tmp_g : nullptr, probe_lst, err)) {
                            basalt::log::error("basalt train-c6", "probe C8 loss diag failed: %s", err.c_str());
                            return 1;
                        }
                        has_c8_loss_diag = true;
                    }
                    if (!probe_z0.empty()) {
                        std::fill(probe_z0.begin(), probe_z0.end(), 0.0f);
                        probe_z0.clear();
                        probe_z0.shrink_to_fit();
                    }
                } else {
                    reusable_bnd.wipe_ephemeral_prefix();
                }

                // Optional C8-C pre-close-think exact BASE prefix identity check
                if (check_c8c_pre_close && !c8c_pre_close_logits.empty() && pi.probe_kind != "fixed_prefix_replay") {
                    scale_ctrl.invalidate();
                    if (!lora_dev.bind_live_device_slots({}, err)) return 1;
                    if (!run_live_high_prefix_to_boundary(ver, ss, g, pi.tokens, pack_tok.whitespace_gap_ids,
                                                          max_thinking_tokens, max_gap_tokens, max_kv_cells,
                                                          n_vocab, pi.legal_0, pi.legal_1, reusable_bnd, err,
                                                          nullptr, nullptr, false, true))
                        return 1;
                    if (reusable_bnd.thinking_closed && !reusable_bnd.pre_close_full_logits.empty()) {
                        has_c8c_pre_close_cmp = true;
                        c8c_pre_close_think_cnt_match = (reusable_bnd.thinking_tokens_count == c8c_think_cnt);
                        c8c_pre_close_max_abs =
                            compute_max_abs_diff(c8c_pre_close_logits, reusable_bnd.pre_close_full_logits);
                    }
                    reusable_bnd.wipe_ephemeral_prefix();
                }
                if (!c8c_pre_close_logits.empty()) {
                    std::fill(c8c_pre_close_logits.begin(), c8c_pre_close_logits.end(), 0.0f);
                    c8c_pre_close_logits.clear();
                    c8c_pre_close_logits.shrink_to_fit();
                }

                if (!write_raw_logits_fp32_file(pi.gen_raw_logits_out, gen_full, err) ||
                    !write_raw_logits_fp32_file(pi.train_raw_logits_out, t_cmp, err)) {
                    basalt::log::error("basalt train-c6", "%s", err.c_str());
                    return 1;
                }
            } else {
                reusable_bnd.wipe_ephemeral_prefix();
            }

            // Immediately wipe token vector in RAM!
            std::fill(pi.tokens.begin(), pi.tokens.end(), 0);
            pi.tokens.clear();

            const bool z_ok = (bank.step() > 0) || (std::isfinite(z_b_max) && (z_b_max <= gate1_zero_tol));
            const bool d_ok = std::isfinite(dis_max) && (dis_max <= gate1_zero_tol);
            const bool r_ok = std::isfinite(rep_max) && (rep_max <= gate1_zero_tol);
            const bool c8c_ok = !has_c8c_pre_close_cmp ||
                                (c8c_pre_close_think_cnt_match && std::isfinite(c8c_pre_close_max_abs) &&
                                 c8c_pre_close_max_abs <= gate1_zero_tol);
            const bool kl_b0_ok = !(has_c8_loss_diag && arm_cfg.loss_mode == c8::C8LossMode::CE2PlusKlRef &&
                                    bank.step() == 0) ||
                                  (std::fabs(probe_lst.loss_kl_ref) <= gate1_zero_tol);
            const bool item_ok = bnd_valid && !head_screened && (head_keep_val == 0) &&
                                 pm.passed && z_ok && d_ok && r_ok && c8c_ok && kl_b0_ok;
            all_items_passed = all_items_passed && item_ok;
            const double item_ms = elapsed_ms(t_item0, SteadyClock::now());

            if (idx > 0) rep << ",\n";
            rep << "    {\n"
                << "      \"item_id\": \"" << json_escape(pi.item_id) << "\",\n"
                << "      \"input_sha256\": \"" << json_escape(pi.input_sha256) << "\",\n"
                << "      \"probe_kind\": \"" << json_escape(pi.probe_kind) << "\",\n"
                << "      \"prefix_kind\": \"" << json_escape(pi.prefix_kind) << "\",\n"
                << "      \"prefix_token_sha256\": " << json_opt_str(!prefix_token_sha.empty(), prefix_token_sha) << ",\n"
                << "      \"boundary_valid\": " << (bnd_valid ? "true" : "false") << ",\n"
                << "      \"boundary_status\": \"" << json_escape(bnd_status) << "\",\n"
                << "      \"decision_pos\": " << dec_pos << ",\n"
                << "      \"predicted_target_pos\": " << (bnd_valid ? (dec_pos + 1) : -1) << ",\n"
                << "      \"thinking_tokens_count\": " << think_cnt << ",\n"
                << "      \"gap_tokens_count\": " << gap_cnt << ",\n"
                << "      \"empty_think\": " << (empty_think ? "true" : "false") << ",\n"
                << "      \"phase_transition_think_pos\": " << trans_think_pos << ",\n"
                << "      \"phase_transition_act_pos\": " << trans_act_pos << ",\n"
                << "      \"gen_first_vis_category\": \"" << json_escape(first_vis_cat) << "\",\n"
                << "      \"head_keep\": " << head_keep_val << ",\n"
                << "      \"head_was_screened\": " << (head_screened ? "true" : "false") << ",\n"
                << "      \"raw_logits_parity\": {\n"
                << "        \"all_finite\": " << (pm.all_finite ? "true" : "false") << ",\n"
                << "        \"top1_match\": " << (pm.top1_match ? "true" : "false") << ",\n"
                << "        \"gen_top1_id\": " << pm.gen_top1_id << ",\n"
                << "        \"train_top1_id\": " << pm.train_top1_id << ",\n"
                << "        \"gen_raw_AB\": [" << fmt_f64(pm.gen_raw_ab[0]) << ", " << fmt_f64(pm.gen_raw_ab[1]) << "],\n"
                << "        \"train_raw_AB\": [" << fmt_f64(pm.train_raw_ab[0]) << ", " << fmt_f64(pm.train_raw_ab[1]) << "],\n"
                << "        \"raw_max_abs_ab\": " << fmt_f64(pm.raw_max_abs_ab) << ",\n"
                << "        \"raw_abs_margin_diff\": " << fmt_f64(pm.raw_abs_margin_diff) << ",\n"
                << "        \"raw_max_abs_248320\": " << fmt_f64(pm.raw_max_abs_full) << ",\n"
                << "        \"passed_raw\": " << (pm.passed_raw ? "true" : "false") << "\n"
                << "      },\n"
                << "      \"fp64_log_softmax_parity\": {\n"
                << "        \"gen_lp_AB\": [" << fmt_f64(pm.gen_lp_ab[0]) << ", " << fmt_f64(pm.gen_lp_ab[1]) << "],\n"
                << "        \"train_lp_AB\": [" << fmt_f64(pm.train_lp_ab[0]) << ", " << fmt_f64(pm.train_lp_ab[1]) << "],\n"
                << "        \"lp_max_abs_ab\": " << fmt_f64(pm.lp_max_abs_ab) << ",\n"
                << "        \"lp_abs_margin_diff\": " << fmt_f64(pm.lp_abs_margin_diff) << ",\n"
                << "        \"lp_max_abs_248320\": " << fmt_f64(pm.lp_max_abs_full) << ",\n"
                << "        \"gen_legal_mass_AB\": " << fmt_f64(pm.gen_legal_mass_ab) << ",\n"
                << "        \"train_legal_mass_AB\": " << fmt_f64(pm.train_legal_mass_ab) << ",\n"
                << "        \"passed_lp\": " << (pm.passed_lp ? "true" : "false") << "\n"
                << "      },\n"
                << "      \"zero_init_and_disable_parity\": {\n"
                << "        \"zero_b_vs_base_max_abs_248320\": " << fmt_f64(z_b_max) << ",\n"
                << "        \"disabled_vs_base_max_abs_248320\": " << fmt_f64(dis_max) << ",\n"
                << "        \"train_self_repeat_max_abs_248320\": " << fmt_f64(rep_max) << ",\n"
                << "        \"zero_init_exact_zero\": " << (z_ok ? "true" : "false") << ",\n"
                << "        \"disable_exact_zero\": " << (d_ok ? "true" : "false") << ",\n"
                << "        \"self_repeat_exact_zero\": " << (r_ok ? "true" : "false") << "\n"
                << "      },\n"
                << "      \"c8_probe_diagnostics\": {\n"
                << "        \"has_loss_diag\": " << (has_c8_loss_diag ? "true" : "false") << ",\n"
                << "        \"loss_2way\": " << fmt_f64(probe_lst.loss_2way) << ",\n"
                << "        \"legal_mass_AB\": " << fmt_f64(probe_lst.legal_mass_ab) << ",\n"
                << "        \"loss_legal_mass\": " << fmt_f64(probe_lst.loss_legal_mass) << ",\n"
                << "        \"loss_kl_ref\": " << fmt_f64(probe_lst.loss_kl_ref) << ",\n"
                << "        \"loss_total\": " << fmt_f64(probe_lst.loss_total) << ",\n"
                << "        \"d_logits_vocab_sum_abs\": " << fmt_f64(probe_lst.grad_sum_f64_abs) << ",\n"
                << "        \"tail_grad_l2\": " << fmt_f64(probe_lst.tail_grad_l2_f64) << ",\n"
                << "        \"teacher_ref_ms\": " << fmt_f64(probe_teacher_ms) << ",\n"
                << "        \"kl_b0_identity_ok\": " << (kl_b0_ok ? "true" : "false") << ",\n"
                << "        \"c8_c_pre_close_checked\": " << (has_c8c_pre_close_cmp ? "true" : "false") << ",\n"
                << "        \"c8_c_pre_close_think_count_match\": " << (c8c_pre_close_think_cnt_match ? "true" : "false") << ",\n"
                << "        \"c8_c_pre_close_think_vs_c8_a_max_abs_248320\": " << fmt_f64(c8c_pre_close_max_abs) << ",\n"
                << "        \"c8_c_pre_close_ok\": " << (c8c_ok ? "true" : "false") << "\n"
                << "      },\n"
                << "      \"item_ms\": " << fmt_f64(item_ms) << ",\n"
                << "      \"item_passed\": " << (item_ok ? "true" : "false") << "\n"
                << "    }";
            basalt::log::info("basalt train-c6",
                              "ZERO-UPDATE PROBE [%zu/%zu] %s (%s arm=%s): raw_full=%.3e lp_full=%.3e zB=%.3e dis=%.3e kl=%.3e c8c_pre=%.3e pass=%s",
                              idx + 1, probe_items.size(), pi.item_id.c_str(), pi.probe_kind.c_str(),
                              arm_cfg.arm_id.c_str(), pm.raw_max_abs_full, pm.lp_max_abs_full,
                              z_b_max, dis_max, probe_lst.loss_kl_ref, c8c_pre_close_max_abs,
                              item_ok ? "true" : "false");
        }
        rep << "\n  ],\n"
            << "  \"all_items_passed\": " << (all_items_passed ? "true" : "false") << ",\n"
            << "  \"peak_vram_mib\": " << fmt_f64(std::max(peak_vram_mib, current_vram_used_mib())) << "\n"
            << "}\n";
        const std::string probe_rep_str = rep.str();
        if (!write_text_file_atomic(out_dir + "/c6_zero_update_probe_report.json", probe_rep_str, err)) {
            basalt::log::error("basalt train-c6", "%s", err.c_str());
            return 1;
        }
        if (is_c8_probe) {
            if (!write_text_file_atomic(out_dir + "/c8_zero_update_probe_report.json", probe_rep_str, err)) {
                basalt::log::error("basalt train-c6", "%s", err.c_str());
                return 1;
            }
        }
        return all_items_passed ? 0 : 1;
    }

    // 5. Gate 1: Zero-Init (B=0) & Disabled (scale=0) Exact Parity vs Clean BASE on Live `high` Boundary
    bool gate1_passed = false;
    double gate1_zero_b_max_abs = -1.0;
    double gate1_disabled_max_abs = -1.0;
    if (run_gate1 && bank.step() == 0 && batch_cursor == 0) {
        const C6TrainSample& s0 = samples[0];
        if (!lora_dev.bind_live_device_slots({}, err)) {
            basalt::log::error("basalt train-c6", "Gate 1 unbind failed: %s", err.c_str());
            return 1;
        }
        LiveHighBoundary& b_base = reusable_bnd;
        if (!run_live_high_prefix_to_boundary(ver, ss, g, s0.prompt_tokens, pack_tok.whitespace_gap_ids,
                                              max_thinking_tokens, max_gap_tokens, max_kv_cells,
                                              n_vocab, s0.legal_token_ids[0], s0.legal_token_ids[1],
                                              b_base, err)) {
            basalt::log::error("basalt train-c6", "Gate 1 live high prefix failed: %s", err.c_str());
            return 1;
        }
        if (!b_base.boundary_valid) {
            basalt::log::error("basalt train-c6", "Gate 1 FAILED: sample 0 did not close </think> cleanly (%s)",
                               b_base.status.c_str());
            return 1;
        }

        auto eval_at_boundary = [&](bool mount, float sc, std::vector<float>& out_full) -> bool {
            if (!b_base.snap_before_boundary.restore(ss, g, cs, err)) return false;
            if (!mount) {
                if (!lora_dev.bind_live_device_slots({}, err)) return false;
            } else {
                if (!binding.sync_and_bind(bank, lora_dev, sc, cs, err)) return false;
            }
            basalt::core::Verifier::TrainForwardRequest req;
            req.token = b_base.boundary_input_token;
            req.pos = b_base.boundary_pos;
            req.tape = &tape;
            req.host_legal_ids = s0.legal_token_ids.data();
            req.num_legal = static_cast<int>(s0.legal_token_ids.size());
            req.target_legal_idx = s0.target_legal_idx;
            int32_t amax = -1;
            if (!ver.run_eager_for_train(req, &amax, err)) return false;
            if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
                err = "HARD INVARIANT VIOLATION: head was screened in Gate 1";
                return false;
            }
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                err = "Gate 1: cudaStreamSynchronize failed before copy_logits";
                return false;
            }
            out_full.resize(static_cast<size_t>(n_vocab));
            return ver.copy_logits(0, out_full.data());
        };

        std::vector<float> logits_base, logits_zero_b, logits_disabled;
        if (!eval_at_boundary(false, 0.0f, logits_base) ||
            !eval_at_boundary(true, 1.0f, logits_zero_b) ||
            !eval_at_boundary(true, 0.0f, logits_disabled)) {
            basalt::log::error("basalt train-c6", "Gate 1 forward failed: %s", err.c_str());
            return 1;
        }
        gate1_zero_b_max_abs = compute_max_abs_diff(logits_zero_b, logits_base);
        gate1_disabled_max_abs = compute_max_abs_diff(logits_disabled, logits_base);
        const LogitParityMetrics g1_pm = compute_logit_parity_fp64(
            b_base.gen_full_logits, logits_base, s0.legal_token_ids[0], s0.legal_token_ids[1], forward_parity_tol);
        const double gen_vs_train_base = g1_pm.raw_max_abs_full;
        gate1_passed = std::isfinite(gate1_zero_b_max_abs) && (gate1_zero_b_max_abs <= gate1_zero_tol) &&
                       std::isfinite(gate1_disabled_max_abs) && (gate1_disabled_max_abs <= gate1_zero_tol) &&
                       g1_pm.passed;

        std::ostringstream g1;
        g1 << "{\n"
           << "  \"gate\": \"gate1_zero_init_and_disable_parity\",\n"
           << "  \"passed\": " << (gate1_passed ? "true" : "false") << ",\n"
           << "  \"item_id\": \"" << json_escape(s0.item_id) << "\",\n"
           << "  \"input_sha256\": \"" << json_escape(s0.input_sha256) << "\",\n"
           << "  \"n_vocab\": " << n_vocab << ",\n"
           << "  \"boundary_pos\": " << b_base.boundary_pos << ",\n"
           << "  \"decision_pos\": " << b_base.boundary_pos << ",\n"
           << "  \"predicted_target_pos\": " << (b_base.boundary_pos + 1) << ",\n"
           << "  \"prefix_end_in_gen\": " << (b_base.thinking_tokens_count + 1 + b_base.gap_tokens_count) << ",\n"
           << "  \"thinking_tokens_count\": " << b_base.thinking_tokens_count << ",\n"
           << "  \"gap_tokens_count\": " << b_base.gap_tokens_count << ",\n"
           << "  \"empty_think\": " << (b_base.empty_think ? "true" : "false") << ",\n"
           << "  \"all_finite\": " << (g1_pm.all_finite ? "true" : "false") << ",\n"
           << "  \"top1_match\": " << (g1_pm.top1_match ? "true" : "false") << ",\n"
           << "  \"zero_b_vs_base_max_abs_248320\": " << fmt_f64(gate1_zero_b_max_abs) << ",\n"
           << "  \"disabled_vs_base_max_abs_248320\": " << fmt_f64(gate1_disabled_max_abs) << ",\n"
           << "  \"gen_vs_train_base_max_abs_ab\": " << fmt_f64(g1_pm.raw_max_abs_ab) << ",\n"
           << "  \"gen_vs_train_base_raw_abs_margin_diff\": " << fmt_f64(g1_pm.raw_abs_margin_diff) << ",\n"
           << "  \"gen_vs_train_base_max_abs_248320\": " << fmt_f64(gen_vs_train_base) << ",\n"
           << "  \"gen_vs_train_lp_max_abs_ab\": " << fmt_f64(g1_pm.lp_max_abs_ab) << ",\n"
           << "  \"gen_vs_train_lp_abs_margin_diff\": " << fmt_f64(g1_pm.lp_abs_margin_diff) << ",\n"
           << "  \"gen_vs_train_lp_max_abs_248320\": " << fmt_f64(g1_pm.lp_max_abs_full) << ",\n"
           << "  \"gate1_zero_tol\": " << fmt_f64(gate1_zero_tol) << ",\n"
           << "  \"forward_parity_tol\": " << fmt_f64(forward_parity_tol) << ",\n"
           << "  \"thinking_text_persisted\": false\n"
           << "}\n";
        if (!write_text_file_atomic(out_dir + "/gate1_zero_init_and_disable_parity.json", g1.str(), err)) {
            basalt::log::error("basalt train-c6", "%s", err.c_str());
            return 1;
        }
        if (!gate1_passed) {
            basalt::log::error("basalt train-c6",
                               "Gate 1 FAILED: zero_b_max=%.3e disabled_max=%.3e gen_vs_train=%.3e",
                               gate1_zero_b_max_abs, gate1_disabled_max_abs, gen_vs_train_base);
            return 1;
        }
        basalt::log::info("basalt train-c6",
                          "Gate 1 PASS: zero_b_max=%.3e disabled_max=%.3e gen_vs_train=%.3e (pos=%lld think=%d)",
                          gate1_zero_b_max_abs, gate1_disabled_max_abs, gen_vs_train_base,
                          (long long)b_base.boundary_pos, b_base.thinking_tokens_count);
    }

    // 6. Main Scheduled Training Loop (planned steps up to stop_after_planned_step)
    const std::string steps_jsonl_path = out_dir + "/steps.jsonl";
    uint64_t planned_step_start = static_cast<uint64_t>(batch_cursor / static_cast<uint64_t>(batch_size));
    uint64_t total_valid_samples = 0;
    uint64_t total_skipped_samples = 0;
    uint64_t total_updates_this_process = 0;
    double sum_prefix_gen_ms = 0.0;
    double sum_teacher_ref_ms = 0.0;
    double sum_train_fwd_bwd_ms = 0.0;
    double sum_optim_step_ms = 0.0;
    double sum_total_step_ms = 0.0;
    double last_loss_2way = -1.0;
    double last_loss_total = -1.0;
    double last_loss_legal_mass = -1.0;
    double last_loss_kl_ref = -1.0;
    double last_legal_mass_ab = -1.0;
    std::string saved_ckpt_sha256;

    const bool use_dense_vocab_bwd = c8::c8_loss_mode_needs_dense_vocab_backward(arm_cfg.loss_mode);
    const bool need_teacher_replay = (arm_cfg.loss_mode == c8::C8LossMode::CE2PlusKlRef);
    std::vector<float> dense_d_logits_host;
    if (use_dense_vocab_bwd) {
        dense_d_logits_host.resize(static_cast<size_t>(n_vocab), 0.0f);
    }

    for (uint64_t pstep = planned_step_start + 1; pstep <= stop_after_planned_step; ++pstep) {
        const auto t_step0 = SteadyClock::now();
        const uint64_t cursor_before = batch_cursor;

        if (!bank.zero_grad(cs, err)) {
            basalt::log::error("basalt train-c6", "step %llu zero_grad failed: %s",
                               (unsigned long long)pstep, err.c_str());
            return 1;
        }
        scale_ctrl.invalidate();
        l4::LoraBankHostSnapshot snap_before;
        if (!bank.export_to_host(snap_before, cs, err)) {
            basalt::log::error("basalt train-c6", "export_to_host snap_before failed: %s", err.c_str());
            return 1;
        }

        double step_prefix_ms = 0.0;
        double step_teacher_ref_ms = 0.0;
        double step_fwd_bwd_ms = 0.0;
        double batch_loss_2way_sum = 0.0;
        double batch_loss_total_sum = 0.0;
        double batch_loss_lm_sum = 0.0;
        double batch_loss_kl_sum = 0.0;
        double batch_mass_sum = 0.0;
        int valid_in_batch = 0;
        int skipped_in_batch = 0;
        int64_t epoch_for_step = samples[static_cast<size_t>(cursor_before)].epoch;

        std::ostringstream ps_arr;
        ps_arr << "[";

        for (int bi = 0; bi < batch_size; ++bi) {
            const C6TrainSample& s = samples[static_cast<size_t>(batch_cursor)];
            ++batch_cursor;

            // Phase A: Live in-RAM `high` prefix generation with causal 3-phase mounting [s_in, s_think, s_act]
            const auto t_p0 = SteadyClock::now();
            LiveHighBoundary& bnd = reusable_bnd;
            if (!run_live_high_prefix_to_boundary(ver, ss, g, s.prompt_tokens, pack_tok.whitespace_gap_ids,
                                                  max_thinking_tokens, max_gap_tokens, max_kv_cells,
                                                  n_vocab, s.legal_token_ids[0], s.legal_token_ids[1],
                                                  bnd, err, &arm_cfg.phase_scales, &scale_ctrl,
                                                  need_teacher_replay)) {
                basalt::log::error("basalt train-c6", "step %llu sample %s live prefix error: %s",
                                   (unsigned long long)pstep, s.item_id.c_str(), err.c_str());
                return 1;
            }
            const auto t_p1 = SteadyClock::now();
            step_prefix_ms += elapsed_ms(t_p0, t_p1);

            if (bi > 0) ps_arr << ", ";

            if (!bnd.boundary_valid) {
                bnd.wipe_ephemeral_prefix();
                ++skipped_in_batch;
                ++total_skipped_samples;
                ps_arr << "{\"item_id\":\"" << json_escape(s.item_id) << "\""
                       << ",\"input_sha256\":\"" << json_escape(s.input_sha256) << "\""
                       << ",\"boundary_valid\":false"
                       << ",\"boundary_status\":\"" << json_escape(bnd.status) << "\""
                       << ",\"thinking_closed\":" << (bnd.thinking_closed ? "true" : "false")
                       << ",\"empty_think\":" << (bnd.empty_think ? "true" : "false")
                       << ",\"prompt_tokens\":" << bnd.prompt_tokens_count
                       << ",\"thinking_tokens_count\":" << bnd.thinking_tokens_count
                       << ",\"gap_tokens_count\":" << bnd.gap_tokens_count
                       << ",\"visible_tokens_count\":0"
                       << ",\"loss_2way\":null,\"loss_legal_mass\":null,\"loss_kl_ref\":null"
                       << ",\"loss_total\":null,\"legal_mass_AB\":null,\"teacher_ref_ms\":0.0}";
                continue;
            }

            // Phase B: Restore boundary state -> taped eager forward at s_act -> Gen-vs-Train parity
            //          -> optional Arm E clean-BASE same-prefix replay -> exact Loss & Backward!
            const auto t_fb0 = SteadyClock::now();
            if (!bnd.snap_before_boundary.restore(ss, g, cs, err)) {
                bnd.wipe_ephemeral_prefix();
                basalt::log::error("basalt train-c6", "step %llu restore boundary failed: %s",
                                   (unsigned long long)pstep, err.c_str());
                return 1;
            }
            if (!scale_ctrl.apply_scale(static_cast<float>(arm_cfg.phase_scales.s_act), err)) {
                bnd.wipe_ephemeral_prefix();
                basalt::log::error("basalt train-c6", "step %llu bind s_act failed: %s",
                                   (unsigned long long)pstep, err.c_str());
                return 1;
            }
            basalt::core::Verifier::TrainForwardRequest req;
            req.token = bnd.boundary_input_token;
            req.pos = bnd.boundary_pos;
            req.tape = &tape;
            req.host_legal_ids = s.legal_token_ids.data();
            req.num_legal = static_cast<int>(s.legal_token_ids.size());
            req.target_legal_idx = s.target_legal_idx;
            int32_t train_amax = -1;
            if (!ver.run_eager_for_train(req, &train_amax, err)) {
                bnd.wipe_ephemeral_prefix();
                basalt::log::error("basalt train-c6", "step %llu run_eager_for_train failed: %s",
                                   (unsigned long long)pstep, err.c_str());
                return 1;
            }
            if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
                bnd.wipe_ephemeral_prefix();
                basalt::log::error("basalt train-c6", "HARD INVARIANT VIOLATION: head_was_screened!");
                return 1;
            }

            std::vector<float> train_legal(2, 0.0f);
            std::vector<float> train_full(static_cast<size_t>(n_vocab), 0.0f);
            if (cudaMemcpyAsync(train_legal.data(), tape.legal_logits(), 2u * sizeof(float),
                                cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess ||
                !ver.copy_logits(0, train_full.data())) {
                bnd.wipe_ephemeral_prefix();
                basalt::log::error("basalt train-c6", "step %llu logits D2H failed", (unsigned long long)pstep);
                return 1;
            }

            const float gen_z0 = bnd.gen_full_logits[static_cast<size_t>(s.legal_token_ids[0])];
            const float gen_z1 = bnd.gen_full_logits[static_cast<size_t>(s.legal_token_ids[1])];
            const LogitParityMetrics step_pm = compute_logit_parity_fp64(
                bnd.gen_full_logits, train_full, s.legal_token_ids[0], s.legal_token_ids[1], forward_parity_tol);
            const double tape_ab_diff = std::max(
                std::abs(static_cast<double>(train_full[static_cast<size_t>(s.legal_token_ids[0])]) - static_cast<double>(train_legal[0])),
                std::abs(static_cast<double>(train_full[static_cast<size_t>(s.legal_token_ids[1])]) - static_cast<double>(train_legal[1])));
            if (!step_pm.passed || !std::isfinite(tape_ab_diff) || tape_ab_diff > forward_parity_tol) {
                bnd.wipe_ephemeral_prefix();
                basalt::log::error("basalt train-c6",
                                   "HARD PARITY FAILURE step %llu sample %s: finite=%d top1=%d "
                                   "raw_ab=%.3e raw_full=%.3e lp_ab=%.3e lp_margin=%.3e lp_full=%.3e tape_ab=%.3e tol=%.3e",
                                   (unsigned long long)pstep, s.item_id.c_str(),
                                   step_pm.all_finite ? 1 : 0, step_pm.top1_match ? 1 : 0,
                                   step_pm.raw_max_abs_ab, step_pm.raw_max_abs_full,
                                   step_pm.lp_max_abs_ab, step_pm.lp_abs_margin_diff,
                                   step_pm.lp_max_abs_full, tape_ab_diff, forward_parity_tol);
                return 1;
            }

            // Optional Arm E clean-BASE same-prefix teacher replay (in-RAM ONLY; wiped immediately!)
            double sample_teacher_ref_ms = 0.0;
            std::vector<float> teacher_ref_logits;
            if (need_teacher_replay) {
                const bool t_ok = run_clean_base_teacher_replay(
                    ver, ss, g, bnd.ephemeral_prefix_tokens, arm_cfg.teacher_replay_chunk_t,
                    n_vocab, scale_ctrl, teacher_ref_logits, sample_teacher_ref_ms, err);
                bnd.wipe_ephemeral_prefix();
                if (!t_ok) {
                    basalt::log::error("basalt train-c6", "step %llu sample %s teacher replay failed: %s",
                                       (unsigned long long)pstep, s.item_id.c_str(), err.c_str());
                    return 1;
                }
                step_teacher_ref_ms += sample_teacher_ref_ms;
                // Restore s_act binding cleanly before backward (tape & train_slots are untouched,
                // but keep lora_dev consistent with student s_act).
                if (!scale_ctrl.apply_scale(static_cast<float>(arm_cfg.phase_scales.s_act), err)) {
                    basalt::log::error("basalt train-c6", "step %llu re-bind s_act after teacher replay failed: %s",
                                       (unsigned long long)pstep, err.c_str());
                    return 1;
                }
            } else {
                bnd.wipe_ephemeral_prefix();
            }

            // Compute exact FP64 loss & (for Arm D / Arm E) full 248,320-vocab dL/dz (ZERO tail truncation!)
            c8::C8LossGradStats lst;
            const bool lg_ok = c8::compute_c8_loss_and_grad_f64(
                arm_cfg.loss_mode, train_full,
                need_teacher_replay ? &teacher_ref_logits : nullptr,
                s.legal_token_ids[0], s.legal_token_ids[1], s.target_legal_idx,
                arm_cfg.legal_mass_weight, arm_cfg.kl_ref_weight,
                use_dense_vocab_bwd ? &dense_d_logits_host : nullptr,
                lst, err);
            // Immediately wipe teacher logits buffer from RAM!
            if (!teacher_ref_logits.empty()) {
                std::fill(teacher_ref_logits.begin(), teacher_ref_logits.end(), 0.0f);
                teacher_ref_logits.clear();
                teacher_ref_logits.shrink_to_fit();
            }
            if (!lg_ok) {
                basalt::log::error("basalt train-c6", "step %llu sample %s C8 loss/grad failed: %s",
                                   (unsigned long long)pstep, s.item_id.c_str(), err.c_str());
                return 1;
            }

            if (use_dense_vocab_bwd) {
                if (cudaMemcpyAsync(ws.d_logits, dense_d_logits_host.data(),
                                    static_cast<size_t>(n_vocab) * sizeof(float),
                                    cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                    basalt::log::error("basalt train-c6", "step %llu H2D full-vocab d_logits failed",
                                       (unsigned long long)pstep);
                    return 1;
                }
            }

            BackwardConfig bcfg;
            bcfg.accumulate_grads = (valid_in_batch > 0);
            bcfg.include_router_weight_grad = include_router_grad;
            bcfg.include_routed_experts = include_routed;
            bcfg.collect_telemetry = true;
            bcfg.use_precomputed_d_logits_vocab = use_dense_vocab_bwd;
            BackwardStats bstats;
            if (!backprop.backward(tg, head_view, output_hc, layer_weights, tape,
                                   binding.train_slots, ws, bcfg, bstats, cs, err)) {
                basalt::log::error("basalt train-c6", "step %llu backward failed: %s",
                                   (unsigned long long)pstep, err.c_str());
                return 1;
            }
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                basalt::log::error("basalt train-c6", "step %llu backward sync failed", (unsigned long long)pstep);
                return 1;
            }
            const auto t_fb1 = SteadyClock::now();
            step_fwd_bwd_ms += elapsed_ms(t_fb0, t_fb1);

            ++valid_in_batch;
            ++total_valid_samples;
            batch_loss_2way_sum += lst.loss_2way;
            batch_loss_total_sum += lst.loss_total;
            batch_loss_lm_sum += lst.loss_legal_mass;
            batch_loss_kl_sum += lst.loss_kl_ref;
            batch_mass_sum += lst.legal_mass_ab;

            ps_arr << "{\"item_id\":\"" << json_escape(s.item_id) << "\""
                   << ",\"input_sha256\":\"" << json_escape(s.input_sha256) << "\""
                   << ",\"boundary_valid\":true"
                   << ",\"boundary_status\":\"ok\""
                   << ",\"thinking_closed\":true"
                   << ",\"empty_think\":" << (bnd.empty_think ? "true" : "false")
                   << ",\"prompt_tokens\":" << bnd.prompt_tokens_count
                   << ",\"boundary_pos\":" << bnd.boundary_pos
                   << ",\"decision_pos\":" << bnd.boundary_pos
                   << ",\"predicted_target_pos\":" << (bnd.boundary_pos + 1)
                   << ",\"prefix_end_in_gen\":" << (bnd.thinking_tokens_count + 1 + bnd.gap_tokens_count)
                   << ",\"thinking_tokens_count\":" << bnd.thinking_tokens_count
                   << ",\"gap_tokens_count\":" << bnd.gap_tokens_count
                   << ",\"visible_tokens_count\":" << bnd.visible_tokens_count
                   << ",\"phase_transition_think_pos\":" << bnd.phase_fsm.transition_to_think_pos
                   << ",\"phase_transition_act_pos\":" << bnd.phase_fsm.transition_to_action_pos
                   << ",\"gen_first_vis_category\":\"" << json_escape(bnd.gen_first_vis_category) << "\""
                   << ",\"gen_logits_AB\":[" << fmt_f64(gen_z0) << "," << fmt_f64(gen_z1) << "]"
                   << ",\"train_logits_AB\":[" << fmt_f64(train_legal[0]) << "," << fmt_f64(train_legal[1]) << "]"
                   << ",\"all_finite\":" << (step_pm.all_finite ? "true" : "false")
                   << ",\"top1_match\":" << (step_pm.top1_match ? "true" : "false")
                   << ",\"fwd_parity_max_abs_ab\":" << fmt_f64(step_pm.raw_max_abs_ab)
                   << ",\"fwd_parity_raw_abs_margin_diff\":" << fmt_f64(step_pm.raw_abs_margin_diff)
                   << ",\"fwd_parity_max_abs_full\":" << fmt_f64(step_pm.raw_max_abs_full)
                   << ",\"lp_max_abs_ab\":" << fmt_f64(step_pm.lp_max_abs_ab)
                   << ",\"lp_abs_margin_diff\":" << fmt_f64(step_pm.lp_abs_margin_diff)
                   << ",\"lp_max_abs_248320\":" << fmt_f64(step_pm.lp_max_abs_full)
                   << ",\"loss_2way\":" << fmt_f64(lst.loss_2way)
                   << ",\"loss_legal_mass\":" << fmt_f64(lst.loss_legal_mass)
                   << ",\"loss_kl_ref\":" << fmt_f64(lst.loss_kl_ref)
                   << ",\"loss_total\":" << fmt_f64(lst.loss_total)
                   << ",\"d_logits_vocab_sum_abs\":" << fmt_f64(lst.grad_sum_f64_abs)
                   << ",\"tail_grad_l2\":" << fmt_f64(lst.tail_grad_l2_f64)
                   << ",\"dense_head_backward_used\":" << (use_dense_vocab_bwd ? "true" : "false")
                   << ",\"teacher_ref_ms\":" << fmt_f64(sample_teacher_ref_ms)
                   << ",\"prob_2way\":[" << fmt_f64(lst.prob_2way_0) << "," << fmt_f64(lst.prob_2way_1) << "]"
                   << ",\"legal_mass_AB\":" << fmt_f64(lst.legal_mass_ab)
                   << ",\"top1_vocab_id\":" << lst.top1_vocab_id << "}";
        }
        ps_arr << "]";

        // Phase C: Gradient Averaging over valid_in_batch + Decoupled FP32 AdamW Step
        const auto t_opt0 = SteadyClock::now();
        bool update_applied = false;
        l4::AdamWStepStats opt_stats{};
        double param_delta_l2 = 0.0;
        double step_loss_2way = -1.0;
        double step_loss_total = -1.0;
        double step_loss_lm = -1.0;
        double step_loss_kl = -1.0;
        double step_mass = -1.0;
        std::string step_bank_sha256;

        if (valid_in_batch > 0) {
            if (valid_in_batch > 1) {
                const float inv_v = 1.0f / static_cast<float>(valid_in_batch);
                if (!grad_scale_scratch.scale_non_aliasing(bank.flat_grad_a(), inv_v, bank.total_a_numel(), cs) ||
                    !grad_scale_scratch.scale_non_aliasing(bank.flat_grad_b(), inv_v, bank.total_b_numel(), cs)) {
                    basalt::log::error("basalt train-c6", "step %llu grad averaging failed", (unsigned long long)pstep);
                    return 1;
                }
            }
            if (!bank.step_adamw(opt_cfg, opt_stats, cs, err)) {
                basalt::log::error("basalt train-c6", "step %llu AdamW failed: %s",
                                   (unsigned long long)pstep, err.c_str());
                return 1;
            }
            l4::LoraBankHostSnapshot snap_after;
            if (!bank.export_to_host(snap_after, cs, err)) {
                basalt::log::error("basalt train-c6", "export_to_host snap_after failed: %s", err.c_str());
                return 1;
            }
            param_delta_l2 = compute_param_delta_l2(snap_before, snap_after);
            const double inv_vb = 1.0 / static_cast<double>(valid_in_batch);
            step_loss_2way = batch_loss_2way_sum * inv_vb;
            step_loss_total = batch_loss_total_sum * inv_vb;
            step_loss_lm = batch_loss_lm_sum * inv_vb;
            step_loss_kl = batch_loss_kl_sum * inv_vb;
            step_mass = batch_mass_sum * inv_vb;
            last_loss_2way = step_loss_2way;
            last_loss_total = step_loss_total;
            last_loss_legal_mass = step_loss_lm;
            last_loss_kl_ref = step_loss_kl;
            last_legal_mass_ab = step_mass;
            update_applied = true;
            ++total_updates_this_process;
            if (pstep == stop_after_planned_step ||
                (save_ckpt_at_planned_step > 0 && pstep == save_ckpt_at_planned_step + 1)) {
                if (!l4::compute_bank_state_sha256(bank, cs, step_bank_sha256, err)) {
                    basalt::log::error("basalt train-c6", "step %llu bank_state_sha256 failed: %s",
                                       (unsigned long long)pstep, err.c_str());
                    return 1;
                }
            }
        }
        const auto t_opt1 = SteadyClock::now();
        const double step_optim_ms = elapsed_ms(t_opt0, t_opt1);
        const double step_total_ms = elapsed_ms(t_step0, t_opt1);
        const double cur_vram_mib = current_vram_used_mib();
        peak_vram_mib = std::max(peak_vram_mib, cur_vram_mib);

        sum_prefix_gen_ms += step_prefix_ms;
        sum_teacher_ref_ms += step_teacher_ref_ms;
        sum_train_fwd_bwd_ms += step_fwd_bwd_ms;
        sum_optim_step_ms += step_optim_ms;
        sum_total_step_ms += step_total_ms;

        std::ostringstream row;
        row << "{\"planned_step\":" << pstep
            << ",\"effective_update_step\":" << bank.step()
            << ",\"update_applied\":" << (update_applied ? "true" : "false")
            << ",\"epoch\":" << epoch_for_step
            << ",\"adapter_name\":\"" << json_escape(adapter_name) << "\""
            << ",\"arm_id\":\"" << json_escape(arm_cfg.arm_id) << "\""
            << ",\"phase_scales\":[" << fmt_f64(arm_cfg.phase_scales.s_in) << ","
                                     << fmt_f64(arm_cfg.phase_scales.s_think) << ","
                                     << fmt_f64(arm_cfg.phase_scales.s_act) << "]"
            << ",\"loss_mode\":\"" << c8::c8_loss_mode_name(arm_cfg.loss_mode) << "\""
            << ",\"objective_scope\":\"" << kObjectiveScopeTag << "\""
            << ",\"prefix_stop_gradient\":true"
            << ",\"init_seed\":" << init_seed
            << ",\"init_weight_sha256\":" << json_opt_str(!init_weight_sha256.empty(), init_weight_sha256)
            << ",\"cursor_before\":" << cursor_before
            << ",\"cursor_after\":" << batch_cursor
            << ",\"batch_size\":" << batch_size
            << ",\"valid_samples_in_batch\":" << valid_in_batch
            << ",\"skipped_samples_in_batch\":" << skipped_in_batch
            << ",\"loss_2way\":" << (update_applied ? fmt_f64(step_loss_2way) : std::string("null"))
            << ",\"loss_legal_mass\":" << (update_applied ? fmt_f64(step_loss_lm) : std::string("null"))
            << ",\"loss_kl_ref\":" << (update_applied ? fmt_f64(step_loss_kl) : std::string("null"))
            << ",\"loss_total\":" << (update_applied ? fmt_f64(step_loss_total) : std::string("null"))
            << ",\"legal_mass_AB\":" << (update_applied ? fmt_f64(step_mass) : std::string("null"))
            << ",\"grad_norm\":" << fmt_f64(opt_stats.raw_grad_norm)
            << ",\"grad_norm_total\":" << fmt_f64(opt_stats.raw_grad_norm)
            << ",\"grad_norm_a\":" << fmt_f64(opt_stats.grad_norm_a)
            << ",\"grad_norm_b\":" << fmt_f64(opt_stats.grad_norm_b)
            << ",\"clip_scale\":" << fmt_f64(opt_stats.clip_scale)
            << ",\"nonfinite_grad_count\":" << opt_stats.nonfinite_grad_count
            << ",\"param_delta_l2\":" << fmt_f64(param_delta_l2)
            << ",\"bank_state_sha256\":" << json_opt_str(!step_bank_sha256.empty(), step_bank_sha256)
            << ",\"prefix_gen_ms\":" << fmt_f64(step_prefix_ms)
            << ",\"teacher_ref_ms\":" << fmt_f64(step_teacher_ref_ms)
            << ",\"train_fwd_bwd_ms\":" << fmt_f64(step_fwd_bwd_ms)
            << ",\"optim_step_ms\":" << fmt_f64(step_optim_ms)
            << ",\"total_step_ms\":" << fmt_f64(step_total_ms)
            << ",\"vram_used_mib\":" << fmt_f64(cur_vram_mib)
            << ",\"peak_vram_mib\":" << fmt_f64(peak_vram_mib)
            << ",\"per_sample\":" << ps_arr.str()
            << ",\"thinking_text_persisted\":false}";
        if (!append_line_fsync(steps_jsonl_path, row.str(), err)) {
            basalt::log::error("basalt train-c6", "%s", err.c_str());
            return 1;
        }

        basalt::log::info(
            "basalt train-c6",
            "[%s] step %llu/%llu (eff=%llu valid=%d/%d): L_tot=%s L2=%s mass=%s kl=%s ||g||=%.4e dW=%.4e "
            "ms(pfx=%.1f ref=%.1f fb=%.1f opt=%.1f tot=%.1f) vram=%.0fMiB",
            arm_cfg.arm_id.c_str(),
            (unsigned long long)pstep, (unsigned long long)planned_updates,
            (unsigned long long)bank.step(), valid_in_batch, batch_size,
            update_applied ? fmt_f64(step_loss_total).c_str() : "skipped",
            update_applied ? fmt_f64(step_loss_2way).c_str() : "skipped",
            update_applied ? fmt_f64(step_mass).c_str() : "skipped",
            update_applied ? fmt_f64(step_loss_kl).c_str() : "skipped",
            opt_stats.raw_grad_norm, param_delta_l2,
            step_prefix_ms, step_teacher_ref_ms, step_fwd_bwd_ms, step_optim_ms, step_total_ms, cur_vram_mib);

        // Save atomic same-task checkpoint at save_ckpt_at_planned_step
        if (save_ckpt_at_planned_step > 0 && pstep == save_ckpt_at_planned_step && !save_ckpt_path.empty()) {
            l4::CheckpointBundle bundle;
            bundle.provenance = publish_prov;
            bundle.opt_config = opt_cfg;
            bundle.rng = rng;
            bundle.batch_cursor = batch_cursor;
            if (!bank.export_to_host(bundle.bank_snapshot, cs, err)) {
                basalt::log::error("basalt train-c6", "export_to_host for ckpt failed: %s", err.c_str());
                return 1;
            }
            l4::CheckpointIntegrityReport rep;
            const auto st = l4::save_checkpoint_bundle(save_ckpt_path, bundle, true, &rep, err);
            if (st != l4::CheckpointStatus::OK) {
                basalt::log::error("basalt train-c6", "save_checkpoint_bundle failed (%s): %s",
                                   l4::checkpoint_status_name(st), err.c_str());
                return 1;
            }
            saved_ckpt_sha256 = rep.whole_file_disk_sha256;
            basalt::log::info("basalt train-c6", "saved same-task checkpoint %s (sha256=%s)",
                              save_ckpt_path.c_str(), saved_ckpt_sha256.c_str());
        }
    }

    // 7. Post-Train Disable Parity Check (adapter disabled scale=0 == BASE 0.0; trained ON != BASE)
    bool post_disable_passed = false;
    double post_disable_max_abs = -1.0;
    double post_trained_delta_max_abs = -1.0;
    if (run_post_disable_check) {
        const C6TrainSample& s0 = samples[0];
        if (!lora_dev.bind_live_device_slots({}, err)) return 1;
        LiveHighBoundary& b_base = reusable_bnd;
        if (!run_live_high_prefix_to_boundary(ver, ss, g, s0.prompt_tokens, pack_tok.whitespace_gap_ids,
                                              max_thinking_tokens, max_gap_tokens, max_kv_cells,
                                              n_vocab, s0.legal_token_ids[0], s0.legal_token_ids[1],
                                              b_base, err))
            return 1;
        if (b_base.boundary_valid) {
            auto eval_post = [&](bool mount, float sc, std::vector<float>& out_full) -> bool {
                if (!b_base.snap_before_boundary.restore(ss, g, cs, err)) return false;
                if (!mount) {
                    if (!lora_dev.bind_live_device_slots({}, err)) return false;
                } else {
                    if (!binding.sync_and_bind(bank, lora_dev, sc, cs, err)) return false;
                }
                basalt::core::Verifier::TrainForwardRequest req;
                req.token = b_base.boundary_input_token;
                req.pos = b_base.boundary_pos;
                req.tape = &tape;
                req.host_legal_ids = s0.legal_token_ids.data();
                req.num_legal = static_cast<int>(s0.legal_token_ids.size());
                req.target_legal_idx = s0.target_legal_idx;
                int32_t amax = -1;
                if (!ver.run_eager_for_train(req, &amax, err)) return false;
                if (cudaStreamSynchronize(cs) != cudaSuccess) {
                    err = "post_train_disable: cudaStreamSynchronize failed before copy_logits";
                    return false;
                }
                out_full.resize(static_cast<size_t>(n_vocab));
                return ver.copy_logits(0, out_full.data());
            };
            std::vector<float> lb, ld, lon;
            if (!eval_post(false, 0.0f, lb) || !eval_post(true, 0.0f, ld) || !eval_post(true, 1.0f, lon)) {
                basalt::log::error("basalt train-c6", "post-train disable parity forward failed: %s", err.c_str());
                return 1;
            }
            post_disable_max_abs = compute_max_abs_diff(ld, lb);
            post_trained_delta_max_abs = compute_max_abs_diff(lon, lb);
            post_disable_passed = std::isfinite(post_disable_max_abs) && (post_disable_max_abs <= gate1_zero_tol);
            std::ostringstream pd;
            pd << "{\n"
               << "  \"gate\": \"post_train_disable_parity\",\n"
               << "  \"passed\": " << (post_disable_passed ? "true" : "false") << ",\n"
               << "  \"disabled_vs_base_max_abs_248320\": " << fmt_f64(post_disable_max_abs) << ",\n"
               << "  \"trained_on_vs_base_max_abs_248320\": " << fmt_f64(post_trained_delta_max_abs) << ",\n"
               << "  \"effective_updates_applied\": " << bank.step() << ",\n"
               << "  \"thinking_text_persisted\": false\n"
               << "}\n";
            if (!write_text_file_atomic(out_dir + "/post_train_disable_parity.json", pd.str(), err)) return 1;
            if (!post_disable_passed) {
                basalt::log::error("basalt train-c6", "post-train disable parity FAILED: max_abs=%.3e",
                                   post_disable_max_abs);
                return 1;
            }
        }
    }

    // 8. Export Fixed Final Step ReGo PEFT Snapshot (NEVER cherry-picked!)
    std::string peft_st_sha, peft_cfg_sha, bank_state_sha;
    if (!l4::compute_bank_state_sha256(bank, cs, bank_state_sha, err)) {
        basalt::log::error("basalt train-c6", "compute_bank_state_sha256 failed: %s", err.c_str());
        return 1;
    }
    export_meta.effective_updates_applied = bank.step();
    if (!peft_export_dir.empty()) {
        l4::CheckpointBundle bundle;
        bundle.provenance = publish_prov;
        bundle.opt_config = opt_cfg;
        bundle.rng = rng;
        bundle.batch_cursor = batch_cursor;
        if (!bank.export_to_host(bundle.bank_snapshot, cs, err)) {
            basalt::log::error("basalt train-c6", "export_to_host for PEFT failed: %s", err.c_str());
            return 1;
        }
        l4::PeftExportReport prep;
        const auto st = l4::export_rego_peft_snapshot(peft_export_dir, bundle, &prep, err);
        if (st != l4::CheckpointStatus::OK) {
            basalt::log::error("basalt train-c6", "export_rego_peft_snapshot failed: %s", err.c_str());
            return 1;
        }
        if (!enrich_c6_safetensors_metadata(peft_export_dir, export_meta, prep, err) ||
            !write_c6_peft_provenance(peft_export_dir, bundle, prep, export_meta, err)) {
            basalt::log::error("basalt train-c6", "PEFT metadata/provenance enrich failed: %s", err.c_str());
            return 1;
        }
        peft_st_sha = prep.safetensors_sha256;
        peft_cfg_sha = prep.config_sha256;
    }

    // 9. Write Sanitized Summary JSON (separating startup cost from per-step training wall time!)
    std::ostringstream sum;
    sum << "{\n"
        << "  \"schema_version\": \"" << (is_c8_run ? "bc_3407_16_c8_train_summary_v1" : "bc_3407_15_c6_train_summary_v1") << "\",\n"
        << "  \"directive\": \"" << json_escape(directive_tag) << "\",\n"
        << "  \"arm_id\": \"" << json_escape(arm_cfg.arm_id) << "\",\n"
        << "  \"phase_scales\": [" << fmt_f64(arm_cfg.phase_scales.s_in) << ", "
                                   << fmt_f64(arm_cfg.phase_scales.s_think) << ", "
                                   << fmt_f64(arm_cfg.phase_scales.s_act) << "],\n"
        << "  \"loss_mode\": \"" << c8::c8_loss_mode_name(arm_cfg.loss_mode) << "\",\n"
        << "  \"legal_mass_weight\": " << fmt_f64(arm_cfg.legal_mass_weight) << ",\n"
        << "  \"kl_ref_weight\": " << fmt_f64(arm_cfg.kl_ref_weight) << ",\n"
        << "  \"dense_head_backward_used\": " << (use_dense_vocab_bwd ? "true" : "false") << ",\n"
        << "  \"teacher_replay_chunk_t\": " << arm_cfg.teacher_replay_chunk_t << ",\n"
        << "  \"pid\": " << current_os_pid() << ",\n"
        << "  \"adapter_name\": \"" << json_escape(adapter_name) << "\",\n"
        << "  \"task_run_id\": \"" << json_escape(task_run_id) << "\",\n"
        << "  \"generation_id\": " << generation_id << ",\n"
        << "  \"base_model_sha256\": \"" << json_escape(publish_prov.base_model_sha256) << "\",\n"
        << "  \"gdn_channel_order\": \"" << kGdnChannelOrderNative << "\",\n"
        << "  \"objective_scope\": \"" << kObjectiveScopeTag << "\",\n"
        << "  \"prefix_stop_gradient\": true,\n"
        << "  \"fixed_final_step_locked\": true,\n"
        << "  \"zero_old_weight_reuse_verified\": true,\n"
        << "  \"bf16_used\": false,\n"
        << "  \"external_classifier_head\": false,\n"
        << "  \"thinking_text_persisted\": false,\n"
        << "  \"init_seed\": " << init_seed << ",\n"
        << "  \"init_weight_sha256\": " << json_opt_str(!init_weight_sha256.empty(), init_weight_sha256) << ",\n"
        << "  \"batch_size\": " << batch_size << ",\n"
        << "  \"num_epochs\": " << num_epochs << ",\n"
        << "  \"planned_updates\": " << planned_updates << ",\n"
        << "  \"stop_after_planned_step\": " << stop_after_planned_step << ",\n"
        << "  \"effective_updates_applied\": " << bank.step() << ",\n"
        << "  \"updates_applied_this_process\": " << total_updates_this_process << ",\n"
        << "  \"valid_samples_trained\": " << total_valid_samples << ",\n"
        << "  \"skipped_samples_missing_boundary\": " << total_skipped_samples << ",\n"
        << "  \"batch_cursor_end\": " << batch_cursor << ",\n"
        << "  \"max_kv_cells\": " << max_kv_cells << ",\n"
        << "  \"ar_on\": true,\n"
        << "  \"head_keep\": 0,\n"
        << "  \"gate1_zero_init_passed\": " << (gate1_passed ? "true" : "false") << ",\n"
        << "  \"gate1_zero_b_max_abs_248320\": " << fmt_f64(gate1_zero_b_max_abs) << ",\n"
        << "  \"gate1_disabled_max_abs_248320\": " << fmt_f64(gate1_disabled_max_abs) << ",\n"
        << "  \"post_train_disable_passed\": " << (post_disable_passed ? "true" : "false") << ",\n"
        << "  \"post_train_disable_max_abs_248320\": " << fmt_f64(post_disable_max_abs) << ",\n"
        << "  \"post_train_trained_delta_max_abs_248320\": " << fmt_f64(post_trained_delta_max_abs) << ",\n"
        << "  \"last_loss_2way\": " << (last_loss_2way >= 0.0 ? fmt_f64(last_loss_2way) : std::string("null")) << ",\n"
        << "  \"last_loss_legal_mass\": " << (last_loss_legal_mass >= 0.0 ? fmt_f64(last_loss_legal_mass) : std::string("null")) << ",\n"
        << "  \"last_loss_kl_ref\": " << (last_loss_kl_ref >= 0.0 ? fmt_f64(last_loss_kl_ref) : std::string("null")) << ",\n"
        << "  \"last_loss_total\": " << (last_loss_total >= 0.0 ? fmt_f64(last_loss_total) : std::string("null")) << ",\n"
        << "  \"last_legal_mass_AB\": " << (last_legal_mass_ab >= 0.0 ? fmt_f64(last_legal_mass_ab) : std::string("null")) << ",\n"
        << "  \"timing\": {\n"
        << "    \"assumed_startup_subtraction_used\": false,\n"
        << "    \"model_startup_ms\": " << fmt_f64(model_startup_ms) << ",\n"
        << "    \"driver_setup_ms\": " << fmt_f64(driver_setup_ms) << ",\n"
        << "    \"sum_prefix_gen_ms\": " << fmt_f64(sum_prefix_gen_ms) << ",\n"
        << "    \"sum_teacher_ref_ms\": " << fmt_f64(sum_teacher_ref_ms) << ",\n"
        << "    \"sum_train_fwd_bwd_ms\": " << fmt_f64(sum_train_fwd_bwd_ms) << ",\n"
        << "    \"sum_optim_step_ms\": " << fmt_f64(sum_optim_step_ms) << ",\n"
        << "    \"sum_total_step_ms\": " << fmt_f64(sum_total_step_ms) << "\n"
        << "  },\n"
        << "  \"peak_vram_mib\": " << fmt_f64(peak_vram_mib) << ",\n"
        << "  \"bank_state_sha256\": \"" << bank_state_sha << "\",\n"
        << "  \"saved_ckpt_sha256\": " << json_opt_str(!saved_ckpt_sha256.empty(), saved_ckpt_sha256) << ",\n"
        << "  \"peft_export_dir\": " << json_opt_str(!peft_export_dir.empty(), peft_export_dir) << ",\n"
        << "  \"adapter_config_sha256\": " << json_opt_str(!peft_cfg_sha.empty(), peft_cfg_sha) << ",\n"
        << "  \"adapter_model_safetensors_sha256\": " << json_opt_str(!peft_st_sha.empty(), peft_st_sha) << "\n"
        << "}\n";
    if (!write_text_file_atomic(out_dir + "/c6_train_summary.json", sum.str(), err)) {
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 1;
    }
    if (is_c8_run && !write_text_file_atomic(out_dir + "/c8_train_summary.json", sum.str(), err)) {
        basalt::log::error("basalt train-c6", "%s", err.c_str());
        return 1;
    }

    basalt::log::info("basalt train-c6",
                      "C6 DONE (%s): eff_updates=%llu/%llu valid=%llu skipped=%llu peak_vram=%.0fMiB bank_sha=%s",
                      adapter_name.c_str(), (unsigned long long)bank.step(),
                      (unsigned long long)planned_updates, (unsigned long long)total_valid_samples,
                      (unsigned long long)total_skipped_samples, peak_vram_mib,
                      bank_state_sha.substr(0, 16).c_str());
    return 0;
}

}  // namespace basalt::models::qwen4exp::train
