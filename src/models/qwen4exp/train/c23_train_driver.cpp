// c23_train_driver.cpp
// Real 35B Qwen4-35B-A3B-MXFP8 Training & Verification Driver.
//
// Runs directly on Verifier::WindowRecorder (100% VRAM resident MXFP8 experts, ar_on() == true,
// zero CPU doorbell, tty == 46 tiles(), head_keep == 0 exact all-row i8p_head).
// Strictly ZERO BF16 base weights, ZERO cudaHostAllocMapped for trained LoRA weights,
// ZERO token_path --no-capture, ZERO head-only / logit_bias / MeZO / probe substitutes.
//
// Supported JSON config modes (`--lora-train-c23 <cfg.json>`):
//   - "c0_raw_logits"   : 2+ zero-mount repeats dumping full 248,320 raw un-softmaxed FP32 .npy logits.
//   - "c1_scale_parity" : dumps y_base, y_0x, y_1x, y_2x, y_neg1x raw logits + L5 verification artifacts.
//   - "c2_train"        : multi-step FP32 decoupled AdamW training with atomic BSLT_LORA_CKPT_V1 save/resume,
//                         L5 step_<N>/ snapshots, ReGo PEFT export,
//                         and optional adapter-off/zero-B/after-unload parity dump.
//   - "c3_cross_layer"  : real-35B cross-frozen-layer verification (default L37 GDN -> L38 FROZEN -> L39 QSA),
//                         supporting upstream_only / downstream_only / joint modes, smooth-STE real-35B-weights
//                         central directional FD (eps=1e-4,1e-5,1e-6 -> c3_fd_probes.json) AND live quantized-act
//                         Verifier FD + monotonic loss descent (c3_fd_probes_quant_act.json).
#include "basalt/models/qwen4exp/train/c23_train_driver.hpp"
#include "basalt/models/qwen4exp/train/c6_train_driver.hpp"

#include "basalt/models/qwen4exp/train/basalt_lora_backprop.hpp"
#include "basalt/models/qwen4exp/train/lora_adamw.hpp"
#include "basalt/models/qwen4exp/train/lora_checkpoint.hpp"
#include "basalt/models/qwen4exp/train/train_tape_helpers.hpp"

#include "../load/context.hpp"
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
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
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

int64_t current_os_pid() {
#ifdef _WIN32
    return static_cast<int64_t>(_getpid());
#else
    return static_cast<int64_t>(getpid());
#endif
}

// ============================================================================
// 1. Minimal Self-Contained JSON Parser (no 64-element cap) & Writers
// ============================================================================

struct JVal {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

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
                        if (pos_ + 4 > s_.size()) { err = "short \\u escape"; return false; }
                        const unsigned cp = static_cast<unsigned>(std::strtoul(s_.substr(pos_, 4).c_str(), nullptr, 16));
                        pos_ += 4;
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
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
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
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

// Writes a NumPy .npy v1.0 file for a contiguous float32 array with shape `dims`.
bool write_npy_f32(const std::string& path, const float* data, const std::vector<size_t>& dims, std::string& err) {
    std::ostringstream hdr;
    hdr << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < dims.size(); ++i) {
        hdr << dims[i];
        if (dims.size() == 1 || i + 1 < dims.size()) hdr << ",";
        if (i + 1 < dims.size()) hdr << " ";
    }
    hdr << "), }";
    std::string h = hdr.str();
    // 10-byte preamble: \x93NUMPY (6) + version 1.0 (2) + header_len uint16 LE (2)
    while ((10u + h.size() + 1u) % 64u != 0u) h.push_back(' ');
    h.push_back('\n');

    size_t numel = 1;
    for (size_t d : dims) numel *= d;
    const size_t data_bytes = numel * sizeof(float);
    std::vector<uint8_t> buf(10u + h.size() + data_bytes);
    buf[0] = 0x93; buf[1] = 'N'; buf[2] = 'U'; buf[3] = 'M'; buf[4] = 'P'; buf[5] = 'Y';
    buf[6] = 1; buf[7] = 0;
    const uint16_t hlen = static_cast<uint16_t>(h.size());
    buf[8] = static_cast<uint8_t>(hlen & 0xFFu);
    buf[9] = static_cast<uint8_t>((hlen >> 8) & 0xFFu);
    std::memcpy(buf.data() + 10u, h.data(), h.size());
    if (data_bytes > 0) std::memcpy(buf.data() + 10u + h.size(), data, data_bytes);

    const fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    return l4::write_bytes_atomic(path, buf.data(), buf.size(), err);
}

// ============================================================================
// 2. Model Geometry & Quantized Weight View Builders (100% Frozen Device Views)
// ============================================================================

TrainGeometry build_train_geometry(const basalt::core::ModelGeometry& g, const basalt::kernels::RopeScaling& rope,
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

bool make_hc_matrix_view(const basalt::core::WeightRef* w, HcMatrixView& out, std::string& err, const char* label) {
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
                       bool has_inject, HcHalfWeightsView& out, std::string& err, const std::string& prefix) {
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
        err = "C2/C3 driver requires loaded head_i8 (i8p) native head";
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
            if (!wqn || !wkn || !wqn->data || !wkn->data) { err = "missing q/k norm at layer " + std::to_string(l); return false; }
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
            if (!wa || !wb || !wc || !wnm || !wdt || !wsa) { err = "missing GDN weight at layer " + std::to_string(l); return false; }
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

// ============================================================================
// 3. Frozen-Prefix State Snapshot / Restore (100% Bit-Exact Repeatable T=1 Calls)
// ============================================================================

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

    bool capture(const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
                 int64_t prefix_len_in, cudaStream_t cs, std::string& err) {
        prefix_len = prefix_len_in;
        const int64_t nq = g.n_qsa_layers();
        const int64_t ID = g.idx_key_dim;
        const int64_t tail_floats = (g.idx_block - 1) * ID;
        const int64_t pooled_rows = std::min<int64_t>(prefix_len / g.idx_block + 3, ss.qsa_states[0].max_cells / g.idx_block + 1);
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
        ple_prev[0] = ss.ple_prev[0];
        ple_prev[1] = ss.ple_prev[1];
        if (ss.ple.ready() && ss.ple.hist != nullptr) {
            const size_t hs = static_cast<size_t>(basalt::kernels::NG_HIST) * static_cast<size_t>(basalt::kernels::ple_hc_dim());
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

// ============================================================================
// 4. Training Sample & Live VRAM LoRA Bank -> ReGo Device Binding
// ============================================================================

struct TrainSample {
    int64_t sample_index = 0;
    int64_t batch_index = 0;
    int64_t slot_in_batch = 0;
    std::string example_id;
    std::string adapter_role;
    std::vector<int32_t> prompt_tokens;
    int64_t decision_pos = 0;
    std::vector<int32_t> legal_token_ids;
    int32_t target_token_id = -1;
    int target_legal_idx = -1;
};

bool load_jsonl_samples(const std::string& path, std::vector<TrainSample>& out, std::string& err) {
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
        if (!jp.parse(j, err)) {
            err = path + ":" + std::to_string(line_no) + ": " + err;
            return false;
        }
        TrainSample s;
        s.sample_index = j.get_i64("sample_index", static_cast<int64_t>(out.size()));
        s.batch_index = j.get_i64("batch_index", 0);
        s.slot_in_batch = j.get_i64("slot_in_batch", 0);
        s.example_id = j.get_str("example_id", "sample_" + std::to_string(s.sample_index));
        s.adapter_role = j.get_str("adapter_role", "");
        s.decision_pos = j.get_i64("decision_pos", -1);
        s.target_token_id = static_cast<int32_t>(j.get_i64("target_token_id", -1));
        const JVal* ptoks = j.get("prompt_token_ids");
        const JVal* leg = j.get("legal_token_ids");
        if (!ptoks || !ptoks->is_arr() || ptoks->arr.empty() || !leg || !leg->is_arr() || leg->arr.size() < 2) {
            err = path + ":" + std::to_string(line_no) + ": missing prompt_token_ids or legal_token_ids";
            return false;
        }
        for (const auto& t : ptoks->arr) s.prompt_tokens.push_back(static_cast<int32_t>(std::llround(t.num)));
        for (const auto& l : leg->arr) s.legal_token_ids.push_back(static_cast<int32_t>(std::llround(l.num)));
        if (s.decision_pos < 0) s.decision_pos = static_cast<int64_t>(s.prompt_tokens.size()) - 1;
        if (s.decision_pos >= static_cast<int64_t>(s.prompt_tokens.size())) {
            err = path + ":" + std::to_string(line_no) + ": decision_pos out of bounds";
            return false;
        }
        for (size_t i = 0; i < s.legal_token_ids.size(); ++i) {
            if (s.legal_token_ids[i] == s.target_token_id) {
                s.target_legal_idx = static_cast<int>(i);
                break;
            }
        }
        if (s.target_legal_idx < 0) {
            err = path + ":" + std::to_string(line_no) + ": target_token_id not in legal_token_ids";
            return false;
        }
        out.push_back(std::move(s));
    }
    if (out.empty()) { err = "no samples loaded from " + path; return false; }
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

const char* proj_kind_short(l4::ProjKind k) {
    switch (k) {
        case l4::ProjKind::Q: return "Q";
        case l4::ProjKind::K: return "K";
        case l4::ProjKind::V: return "V";
        case l4::ProjKind::O: return "O";
        case l4::ProjKind::GdnOut: return "GdnOut";
        case l4::ProjKind::SharedDown: return "SharedDown";
        case l4::ProjKind::ExpertDown: return "ExpertDown";
    }
    return "Unknown";
}

// Holds VRAM-only transposed B scratch buffers for ExpertDown targets so ReGo routed_lora.cu
// reads VRAM directly (ZERO host round-trip, ZERO cudaHostAllocMapped).
struct LiveDeviceBinding {
    std::map<int, float*> routed_b_t;  // layer -> VRAM [256, rank, 2048]
    std::vector<TrainLoraSlot> train_slots;

    ~LiveDeviceBinding() { release(); }
    void release() {
        for (auto& kv : routed_b_t) {
            if (kv.second) cudaFree(kv.second);
        }
        routed_b_t.clear();
        train_slots.clear();
    }

    // Rebuilds train_slots and binds bank's VRAM pointers directly into lora_dev (with runtime_scale).
    // `layer_mask_fn`: optional predicate (layer, ProjKind) -> bool to enable/disable targets (for C3 modes).
    bool sync_and_bind(const l4::LoraParamBank& bank,
                       basalt::models::qwen4exp::lora::Device& lora_dev,
                       float runtime_scale,
                       const std::vector<bool>* view_enabled,
                       cudaStream_t cs,
                       std::string& err) {
        train_slots.clear();
        std::vector<basalt::models::qwen4exp::lora::LiveDeviceSlot> live;
        const auto& views = bank.views();
        for (size_t vi = 0; vi < views.size(); ++vi) {
            const auto& v = views[vi];
            const bool en = (view_enabled == nullptr) || ((*view_enabled)[vi]);
            const float eff_scale = en ? (v.desc.scale() * runtime_scale) : 0.0f;
            if (v.desc.proj_kind == l4::ProjKind::ExpertDown) {
                // Allocate VRAM transposed B buffer [256, rank, 2048] once per ExpertDown layer
                float*& bt = routed_b_t[v.desc.layer_idx];
                if (!bt) {
                    if (cudaMalloc(&bt, v.desc.b_numel() * sizeof(float)) != cudaSuccess) {
                        err = "LiveDeviceBinding: cudaMalloc routed_b_t failed";
                        return false;
                    }
                }
                if (en && eff_scale != 0.0f) {
                    if (launch_transpose_routed_b_gpu(v.d_b, bt, v.desc.num_experts, v.desc.out_dim, v.desc.rank, cs) != cudaSuccess) {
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
                // Populate per-expert TrainLoraSlot entries (directly referencing VRAM d_a / d_b / d_grad_a / d_grad_b)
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
                    ts.active = en && (runtime_scale != 0.0f);
                    ts.a = v.d_a + static_cast<size_t>(e) * a_stride;
                    ts.b = v.d_b + static_cast<size_t>(e) * b_stride;
                    ts.grad_a = v.d_grad_a + static_cast<size_t>(e) * a_stride;
                    ts.grad_b = v.d_grad_b + static_cast<size_t>(e) * b_stride;
                    train_slots.push_back(ts);
                }
            } else {
                const auto tgt = static_cast<basalt::models::qwen4exp::lora::Target>(static_cast<int>(v.desc.proj_kind));
                if (en && runtime_scale != 0.0f) {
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
                ts.active = en && (runtime_scale != 0.0f);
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

// Runs prefix tokens [0 .. decision_pos - 1] through Verifier::run + Verifier::commit(1),
// leaving SessionState ready at `decision_pos` and capturing the tiny QSA indexer + PLE snapshot.
bool build_frozen_prefix(basalt::core::Verifier& ver,
                         basalt::core::SessionState& ss,
                         const basalt::core::ModelGeometry& g,
                         const std::vector<int32_t>& prompt_tokens,
                         int64_t decision_pos,
                         PrefixSnapshot& snap,
                         std::string& err) {
    cudaStream_t cs = ver.stream();
    if (!ver.wait_commit(err)) return false;
    basalt::core::session_zero(ss, g, nullptr, cs);
    ss.ple_prev[0] = -1;
    ss.ple_prev[1] = -1;
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "build_frozen_prefix: session_zero sync failed";
        return false;
    }
    ver.set_head_sampling(false);
    for (int64_t p = 0; p < decision_pos; ++p) {
        int32_t tok = prompt_tokens[static_cast<size_t>(p)];
        int32_t dummy = 0;
        if (!ver.run(1, &tok, p, nullptr, nullptr, &dummy, err)) return false;
        if (!ver.commit(1, err)) return false;
    }
    if (!ver.wait_commit(err)) return false;
    ver.set_head_sampling(true);
    return snap.capture(ss, g, decision_pos, cs, err);
}

// Collects routed-expert proof telemetry from the last taped layer (l = n_layers - 1).
struct RoutedProof {
    int layer = 39;
    int tile_type = 0;
    std::vector<int32_t> router_ids;
    std::vector<float> router_weights;
    float routed_parts_l2_norm = 0.0f;
};

bool collect_routed_proof(const basalt::core::Verifier& ver, const ForwardTape& tape,
                          const TrainGeometry& tg, int layer, float* d_norm_scratch,
                          RoutedProof& out, cudaStream_t cs, std::string& err) {
    out.layer = layer;
    out.tile_type = ver.layer_tile_type(layer);
    const LayerTape* lt = tape.layer(layer);
    if (!lt) { err = "collect_routed_proof: layer not taped"; return false; }
    const int K = lt->k_active;
    out.router_ids.assign(static_cast<size_t>(K), -1);
    out.router_weights.assign(static_cast<size_t>(K), 0.0f);
    if (K > 0) {
        if (cudaMemcpyAsync(out.router_ids.data(), lt->router_ids, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaMemcpyAsync(out.router_weights.data(), lt->router_weights, static_cast<size_t>(K) * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
            err = "collect_routed_proof: D2H failed";
            return false;
        }
        if (compute_device_l2_norm(lt->routed_parts, static_cast<size_t>(K) * tg.n_embd, d_norm_scratch,
                                   out.routed_parts_l2_norm, cs) != cudaSuccess) {
            err = "collect_routed_proof: routed_parts norm failed";
            return false;
        }
    }
    return true;
}

std::vector<const float*> build_gdn_conv_hist_ptrs(const basalt::core::SessionState& ss,
                                                   const basalt::core::ModelGeometry& g,
                                                   int layer_start) {
    const uint64_t gdn_floats = static_cast<uint64_t>(g.ssm_state_size) * g.ssm_v_heads * g.ssm_state_size +
                                static_cast<uint64_t>(g.ssm_conv_channels) * (g.ssm_d_conv - 1);
    const uint64_t conv_off = static_cast<uint64_t>(g.ssm_state_size) * g.ssm_v_heads * g.ssm_state_size;
    std::vector<const float*> ptrs(static_cast<size_t>(g.n_layers - layer_start), nullptr);
    int64_t gi = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (basalt::core::is_qsa_layer(g, l)) continue;
        if (l >= layer_start) {
            ptrs[static_cast<size_t>(l - layer_start)] =
                ss.gdn_state + static_cast<size_t>(gi - ss.gdn_ord0) * gdn_floats + conv_off;
        }
        ++gi;
    }
    return ptrs;
}

bool parse_targets_from_config(const JVal& cfg, std::vector<l4::LayerTargetDesc>& descs,
                               int& out_layer_start, std::string& err) {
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
        // Default cross-frozen-layer set: L37 (GDN: GdnOut + SharedDown) -> L38 FROZEN -> L39 (QSA: Q, K, V, O, SharedDown)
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

struct PerSampleStepDiag {
    uint64_t sample_index = 0;
    std::string sample_id;
    double loss = 0.0;
    std::vector<float> action_logits;
    RoutedProof routed_proof;
    double h_l2 = 0.0;
    std::string h_sha256;
};

struct ResumeLineage {
    bool has_resume = false;
    std::string ckpt_path_full;
    std::string ckpt_basename;
    std::string ckpt_sha256;
    std::string adapter_name;
    uint64_t generation_id = 0;
    uint64_t step = 0;
    std::string parent_adapter_sha256;
};

double vec_l2_f64(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) {
        const double d = static_cast<double>(x);
        s += d * d;
    }
    return std::sqrt(s);
}

std::string vec_sha256(const std::vector<float>& v) {
    if (v.empty()) return l4::Sha256::hash_hex("", 0);
    return l4::Sha256::hash_hex(v.data(), v.size() * sizeof(float));
}

std::string json_opt_str(bool present, const std::string& s) {
    if (!present) return "null";
    return "\"" + json_escape(s) + "\"";
}

// Flat concatenation of A_before, B_before, A, B, dA, dB, AdamW m/v, and ALL per-sample diagnostics.
bool dump_step_snapshot_dir(const std::string& step_dir,
                            uint64_t step_idx,
                            double loss_val,
                            uint64_t data_cursor_before,
                            uint64_t data_cursor_after,
                            const l4::AdamWStepStats& opt_stats,
                            const l4::LoraBankHostSnapshot& snap_before,
                            const l4::LoraParamBank& bank,
                            const std::vector<PerSampleStepDiag>& per_sample,
                            bool head_was_screened,
                            int head_keep,
                            bool ar_on,
                            cudaStream_t cs,
                            std::string& err) {
    if (per_sample.empty()) {
        err = "dump_step_snapshot_dir: empty per_sample diagnostics";
        return false;
    }
    l4::LoraBankHostSnapshot snap;
    if (!bank.export_to_host(snap, cs, err)) return false;
    std::vector<std::vector<float>> ga, gb;
    if (!bank.download_grads_to_host(ga, gb, cs, err)) return false;

    std::vector<float> flat_a_before, flat_b_before;
    std::vector<float> flat_a, flat_b, flat_da, flat_db;
    std::vector<float> flat_m_a, flat_v_a, flat_m_b, flat_v_b;
    for (size_t i = 0; i < snap.layers.size(); ++i) {
        if (i < snap_before.layers.size()) {
            flat_a_before.insert(flat_a_before.end(), snap_before.layers[i].a.begin(), snap_before.layers[i].a.end());
            flat_b_before.insert(flat_b_before.end(), snap_before.layers[i].b.begin(), snap_before.layers[i].b.end());
        }
        flat_a.insert(flat_a.end(), snap.layers[i].a.begin(), snap.layers[i].a.end());
        flat_b.insert(flat_b.end(), snap.layers[i].b.begin(), snap.layers[i].b.end());
        flat_da.insert(flat_da.end(), ga[i].begin(), ga[i].end());
        flat_db.insert(flat_db.end(), gb[i].begin(), gb[i].end());
        flat_m_a.insert(flat_m_a.end(), snap.layers[i].m_a.begin(), snap.layers[i].m_a.end());
        flat_v_a.insert(flat_v_a.end(), snap.layers[i].v_a.begin(), snap.layers[i].v_a.end());
        flat_m_b.insert(flat_m_b.end(), snap.layers[i].m_b.begin(), snap.layers[i].m_b.end());
        flat_v_b.insert(flat_v_b.end(), snap.layers[i].v_b.begin(), snap.layers[i].v_b.end());
    }

    const std::vector<float>& first_logits = per_sample[0].action_logits;
    const RoutedProof& rp = per_sample[0].routed_proof;

    size_t max_actions = 0;
    for (const auto& ps : per_sample) max_actions = std::max(max_actions, ps.action_logits.size());
    std::vector<float> logits_all(per_sample.size() * max_actions, 0.0f);
    for (size_t bi = 0; bi < per_sample.size(); ++bi) {
        for (size_t j = 0; j < per_sample[bi].action_logits.size(); ++j) {
            logits_all[bi * max_actions + j] = per_sample[bi].action_logits[j];
        }
    }

    if (!write_npy_f32(step_dir + "/A_before.npy", flat_a_before.data(), {flat_a_before.size()}, err) ||
        !write_npy_f32(step_dir + "/B_before.npy", flat_b_before.data(), {flat_b_before.size()}, err) ||
        !write_npy_f32(step_dir + "/A.npy", flat_a.data(), {flat_a.size()}, err) ||
        !write_npy_f32(step_dir + "/B.npy", flat_b.data(), {flat_b.size()}, err) ||
        !write_npy_f32(step_dir + "/dA.npy", flat_da.data(), {flat_da.size()}, err) ||
        !write_npy_f32(step_dir + "/dB.npy", flat_db.data(), {flat_db.size()}, err) ||
        !write_npy_f32(step_dir + "/adam_m_A.npy", flat_m_a.data(), {flat_m_a.size()}, err) ||
        !write_npy_f32(step_dir + "/adam_v_A.npy", flat_v_a.data(), {flat_v_a.size()}, err) ||
        !write_npy_f32(step_dir + "/adam_m_B.npy", flat_m_b.data(), {flat_m_b.size()}, err) ||
        !write_npy_f32(step_dir + "/adam_v_B.npy", flat_v_b.data(), {flat_v_b.size()}, err) ||
        !write_npy_f32(step_dir + "/action_logits.npy", first_logits.data(), {first_logits.size()}, err) ||
        !write_npy_f32(step_dir + "/action_logits_all.npy", logits_all.data(), {per_sample.size(), max_actions}, err))
        return false;

    std::ostringstream js;
    js << "{\n"
       << "  \"step\": " << step_idx << ",\n"
       << "  \"adam_step\": " << snap.step << ",\n"
       << "  \"batch_size\": " << per_sample.size() << ",\n"
       << "  \"data_cursor_before\": " << data_cursor_before << ",\n"
       << "  \"data_cursor_after\": " << data_cursor_after << ",\n"
       << "  \"loss\": " << fmt_f64(loss_val) << ",\n"
       << "  \"raw_grad_norm\": " << fmt_f64(opt_stats.raw_grad_norm) << ",\n"
       << "  \"grad_norm_a\": " << fmt_f64(opt_stats.grad_norm_a) << ",\n"
       << "  \"grad_norm_b\": " << fmt_f64(opt_stats.grad_norm_b) << ",\n"
       << "  \"clip_scale\": " << fmt_f64(opt_stats.clip_scale) << ",\n"
       << "  \"nonfinite_grad_count\": " << opt_stats.nonfinite_grad_count << ",\n"
       << "  \"head_keep\": " << head_keep << ",\n"
       << "  \"head_was_screened\": " << (head_was_screened ? "true" : "false") << ",\n"
       << "  \"ar_on\": " << (ar_on ? "true" : "false") << ",\n"
       << "  \"tty\": " << rp.tile_type << ",\n"
       << "  \"gradient_scope\": \"T1_frozen_prefix_analytical\",\n"
       << "  \"routed_proof_layer\": " << rp.layer << ",\n"
       << "  \"routed_parts_l2_norm\": " << fmt_f64(rp.routed_parts_l2_norm) << ",\n"
       << "  \"router_ids\": [";
    for (size_t i = 0; i < rp.router_ids.size(); ++i) js << (i ? ", " : "") << rp.router_ids[i];
    js << "],\n  \"router_weights\": [";
    for (size_t i = 0; i < rp.router_weights.size(); ++i) js << (i ? ", " : "") << fmt_f64(rp.router_weights[i]);
    js << "],\n  \"per_sample_indices\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) js << (bi ? ", " : "") << per_sample[bi].sample_index;
    js << "],\n  \"per_sample_sample_ids\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) js << (bi ? ", " : "") << "\"" << json_escape(per_sample[bi].sample_id) << "\"";
    js << "],\n  \"per_sample_losses\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) js << (bi ? ", " : "") << fmt_f64(per_sample[bi].loss);
    js << "],\n  \"per_sample_action_logits\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) {
        js << (bi ? ", [" : "[");
        for (size_t j = 0; j < per_sample[bi].action_logits.size(); ++j) {
            js << (j ? ", " : "") << fmt_f64(per_sample[bi].action_logits[j]);
        }
        js << "]";
    }
    js << "],\n  \"per_sample_routed_top8_ids\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) {
        js << (bi ? ", [" : "[");
        for (size_t j = 0; j < per_sample[bi].routed_proof.router_ids.size(); ++j) {
            js << (j ? ", " : "") << per_sample[bi].routed_proof.router_ids[j];
        }
        js << "]";
    }
    js << "],\n  \"per_sample_routed_top8_weights\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) {
        js << (bi ? ", [" : "[");
        for (size_t j = 0; j < per_sample[bi].routed_proof.router_weights.size(); ++j) {
            js << (j ? ", " : "") << fmt_f64(per_sample[bi].routed_proof.router_weights[j]);
        }
        js << "]";
    }
    js << "],\n  \"per_sample_routed_parts_l2\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) {
        js << (bi ? ", " : "") << fmt_f64(per_sample[bi].routed_proof.routed_parts_l2_norm);
    }
    js << "],\n  \"per_sample_h_l2\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) js << (bi ? ", " : "") << fmt_f64(per_sample[bi].h_l2);
    js << "],\n  \"per_sample_h_sha256\": [";
    for (size_t bi = 0; bi < per_sample.size(); ++bi) {
        js << (bi ? ", " : "") << "\"" << json_escape(per_sample[bi].h_sha256) << "\"";
    }
    js << "],\n  \"tensor_digests\": {\n"
       << "    \"A_before\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_a_before)) << ", \"sha256\": \"" << vec_sha256(flat_a_before) << "\"},\n"
       << "    \"B_before\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_b_before)) << ", \"sha256\": \"" << vec_sha256(flat_b_before) << "\"},\n"
       << "    \"A\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_a)) << ", \"sha256\": \"" << vec_sha256(flat_a) << "\"},\n"
       << "    \"B\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_b)) << ", \"sha256\": \"" << vec_sha256(flat_b) << "\"},\n"
       << "    \"dA\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_da)) << ", \"sha256\": \"" << vec_sha256(flat_da) << "\"},\n"
       << "    \"dB\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_db)) << ", \"sha256\": \"" << vec_sha256(flat_db) << "\"},\n"
       << "    \"adam_m_A\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_m_a)) << ", \"sha256\": \"" << vec_sha256(flat_m_a) << "\"},\n"
       << "    \"adam_v_A\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_v_a)) << ", \"sha256\": \"" << vec_sha256(flat_v_a) << "\"},\n"
       << "    \"adam_m_B\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_m_b)) << ", \"sha256\": \"" << vec_sha256(flat_m_b) << "\"},\n"
       << "    \"adam_v_B\": {\"l2\": " << fmt_f64(vec_l2_f64(flat_v_b)) << ", \"sha256\": \"" << vec_sha256(flat_v_b) << "\"}\n"
       << "  }\n}\n";
    return write_text_file_atomic(step_dir + "/meta.json", js.str(), err);
}

bool enrich_safetensors_lineage_metadata(const std::string& peft_dir,
                                         const ResumeLineage& lineage,
                                         l4::PeftExportReport& prep,
                                         std::string& err) {
    const std::string st_path = (fs::path(peft_dir) / "adapter_model.safetensors").string();
    std::string raw;
    if (!read_text_file(st_path, raw, err)) return false;
    if (raw.size() < 16u) {
        err = "enrich_safetensors_lineage_metadata: safetensors too small";
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, raw.data(), sizeof(uint64_t));
    if (8u + hdr_len > raw.size()) {
        err = "enrich_safetensors_lineage_metadata: invalid safetensors header length";
        return false;
    }
    std::string hdr = raw.substr(8u, static_cast<size_t>(hdr_len));
    // Locate the end of "__metadata__":{...} (safetensors __metadata__ values MUST be JSON strings).
    const size_t meta_pos = hdr.find("\"__metadata__\"");
    if (meta_pos == std::string::npos) {
        err = "enrich_safetensors_lineage_metadata: missing __metadata__";
        return false;
    }
    const size_t brace_open = hdr.find('{', meta_pos);
    const size_t brace_close = (brace_open == std::string::npos) ? std::string::npos : hdr.find('}', brace_open);
    if (brace_close == std::string::npos) {
        err = "enrich_safetensors_lineage_metadata: malformed __metadata__ block";
        return false;
    }
    std::ostringstream extra;
    extra << ",\"basalt_resumed_from_ckpt_path\":\"" << json_escape(lineage.has_resume ? lineage.ckpt_basename : "") << "\""
          << ",\"basalt_resumed_from_ckpt_sha256\":\"" << json_escape(lineage.has_resume ? lineage.ckpt_sha256 : "") << "\""
          << ",\"basalt_resumed_from_adapter_name\":\"" << json_escape(lineage.has_resume ? lineage.adapter_name : "") << "\""
          << ",\"basalt_resumed_from_generation_id\":\"" << (lineage.has_resume ? std::to_string(lineage.generation_id) : std::string("")) << "\""
          << ",\"basalt_resumed_from_step\":\"" << (lineage.has_resume ? std::to_string(lineage.step) : std::string("")) << "\""
          << ",\"basalt_parent_adapter_sha256\":\"" << json_escape(lineage.parent_adapter_sha256) << "\"";

    // Trim trailing padding spaces, insert extra metadata string fields, and re-pad header to 8-byte alignment.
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

bool write_enriched_peft_provenance(const std::string& peft_dir,
                                    const l4::CheckpointBundle& bundle,
                                    const l4::PeftExportReport& prep,
                                    const ResumeLineage& lineage,
                                    std::string& err) {
    std::ostringstream p;
    p << "{\n"
      << "  \"snapshot_type\": \"rego_peft_fp32_immutable\",\n"
      << "  \"dtype\": \"F32\",\n"
      << "  \"bf16_used\": false,\n"
      << "  \"base_model_sha256\": \"" << json_escape(bundle.provenance.base_model_sha256) << "\",\n"
      << "  \"engine_git_commit\": \"" << json_escape(bundle.provenance.engine_git_commit) << "\",\n"
      << "  \"rego_parent_commit\": \"" << json_escape(bundle.provenance.rego_parent_commit) << "\",\n"
      << "  \"model_arch\": \"" << json_escape(bundle.provenance.model_arch) << "\",\n"
      << "  \"adapter_name\": \"" << json_escape(bundle.provenance.adapter_name) << "\",\n"
      << "  \"generation_id\": " << bundle.provenance.generation_id << ",\n"
      << "  \"training_origin\": \"" << json_escape(bundle.provenance.training_origin) << "\",\n"
      << "  \"step\": " << bundle.bank_snapshot.step << ",\n"
      << "  \"adapter_config_sha256\": \"" << json_escape(prep.config_sha256) << "\",\n"
      << "  \"adapter_model_safetensors_sha256\": \"" << json_escape(prep.safetensors_sha256) << "\",\n"
      << "  \"adapter_model_safetensors_bytes\": " << prep.safetensors_bytes << ",\n"
      << "  \"resumed_from_ckpt_path\": " << json_opt_str(lineage.has_resume, lineage.ckpt_basename) << ",\n"
      << "  \"resumed_from_ckpt_sha256\": " << json_opt_str(lineage.has_resume, lineage.ckpt_sha256) << ",\n"
      << "  \"resumed_from_adapter_name\": " << json_opt_str(lineage.has_resume, lineage.adapter_name) << ",\n"
      << "  \"resumed_from_generation_id\": " << (lineage.has_resume ? std::to_string(lineage.generation_id) : std::string("null")) << ",\n"
      << "  \"resumed_from_step\": " << (lineage.has_resume ? std::to_string(lineage.step) : std::string("null")) << ",\n"
      << "  \"parent_adapter_sha256\": " << json_opt_str(!lineage.parent_adapter_sha256.empty(), lineage.parent_adapter_sha256) << "\n"
      << "}\n";
    return write_text_file_atomic((fs::path(peft_dir) / "basalt_provenance.json").string(), p.str(), err);
}

bool write_l5_checkpoint_meta(const std::string& path,
                              const l4::CheckpointBundle& bundle,
                              const l4::CheckpointIntegrityReport& report,
                              const std::string& ckpt_path,
                              std::string& err) {
    const auto rng_bytes = bundle.rng.serialize_bytes();
    const std::string rng_hex = l4::Sha256::to_hex(rng_bytes.data());
    std::ostringstream js;
    js << "{\n"
       << "  \"step\": " << bundle.bank_snapshot.step << ",\n"
       << "  \"batch_cursor\": " << bundle.batch_cursor << ",\n"
       << "  \"base_model_sha256\": \"" << json_escape(bundle.provenance.base_model_sha256) << "\",\n"
       << "  \"rng_state\": \"" << rng_hex << "\",\n"
       << "  \"ckpt_path\": \"" << json_escape(ckpt_path) << "\",\n"
       << "  \"whole_file_disk_sha256\": \"" << report.whole_file_disk_sha256 << "\",\n"
       << "  \"optimizer_state\": {\n"
       << "    \"has_moments\": " << (bundle.bank_snapshot.has_moments ? "true" : "false") << ",\n"
       << "    \"lr\": " << fmt_f64(bundle.opt_config.lr) << ",\n"
       << "    \"beta1\": " << fmt_f64(bundle.opt_config.beta1) << ",\n"
       << "    \"beta2\": " << fmt_f64(bundle.opt_config.beta2) << ",\n"
       << "    \"eps\": " << fmt_f64(bundle.opt_config.eps) << ",\n"
       << "    \"weight_decay\": " << fmt_f64(bundle.opt_config.weight_decay) << ",\n"
       << "    \"max_grad_norm\": " << fmt_f64(bundle.opt_config.max_grad_norm) << ",\n"
       << "    \"sec_optimizer_meta_sha256\": \"" << report.sec_optimizer_meta_sha256 << "\"\n"
       << "  }\n"
       << "}\n";
    return write_text_file_atomic(path, js.str(), err);
}

double compute_legal_ce_f64(const std::vector<float>& logits, int target_idx) {
    double m = static_cast<double>(logits[0]);
    for (size_t i = 1; i < logits.size(); ++i) m = std::max(m, static_cast<double>(logits[i]));
    double se = 0.0;
    for (float v : logits) se += std::exp(static_cast<double>(v) - m);
    return (m + std::log(se)) - static_cast<double>(logits[static_cast<size_t>(target_idx)]);
}

double cosine_f64(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y; na += x * x; nb += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Dumps a single-projection FP32 snapshot directory for L5 `independent_grad_oracle.py verify-projection`
// using the live L39 SharedDown (512 -> 2048) Q8_0 projection & real 35B activations/gradients.
bool dump_l39_shared_down_projection_snapshot(const std::string& snap_dir,
                                              const LayerWeightsView& lw_last,
                                              const LayerTape& lt_last,
                                              const BackpropWorkspace& ws,
                                              const l4::LoraParamBank& bank,
                                              cudaStream_t cs,
                                              std::string& err) {
    const l4::LoraLayerDeviceView* v = bank.find_layer(lw_last.layer, l4::ProjKind::SharedDown);
    if (!v) return true;  // target not present in this config
    const int d_in = v->desc.in_dim;
    const int d_out = v->desc.out_dim;
    const int r = v->desc.rank;
    const float sc = v->desc.scale();

    float *d_x = nullptr, *d_wq = nullptr, *d_ybase = nullptr, *d_y = nullptr;
    float *d_dxq = nullptr, *d_dxl = nullptr, *d_dxt = nullptr;
    float *d_da = nullptr, *d_db = nullptr, *d_z = nullptr, *d_u = nullptr;
    auto free_all = [&]() {
        cudaFree(d_x); cudaFree(d_wq); cudaFree(d_ybase); cudaFree(d_y);
        cudaFree(d_dxq); cudaFree(d_dxl); cudaFree(d_dxt);
        cudaFree(d_da); cudaFree(d_db); cudaFree(d_z); cudaFree(d_u);
    };
    if (cudaMalloc(&d_x, static_cast<size_t>(d_in) * 4) != cudaSuccess ||
        cudaMalloc(&d_wq, static_cast<size_t>(d_out) * d_in * 4) != cudaSuccess ||
        cudaMalloc(&d_ybase, static_cast<size_t>(d_out) * 4) != cudaSuccess ||
        cudaMalloc(&d_y, static_cast<size_t>(d_out) * 4) != cudaSuccess ||
        cudaMalloc(&d_dxq, static_cast<size_t>(d_in) * 4) != cudaSuccess ||
        cudaMalloc(&d_dxl, static_cast<size_t>(d_in) * 4) != cudaSuccess ||
        cudaMalloc(&d_dxt, static_cast<size_t>(d_in) * 4) != cudaSuccess ||
        cudaMalloc(&d_da, static_cast<size_t>(r) * d_in * 4) != cudaSuccess ||
        cudaMalloc(&d_db, static_cast<size_t>(d_out) * r * 4) != cudaSuccess ||
        cudaMalloc(&d_z, static_cast<size_t>(r) * 4) != cudaSuccess ||
        cudaMalloc(&d_u, static_cast<size_t>(r) * 4) != cudaSuccess) {
        free_all();
        err = "dump_projection_snapshot: cudaMalloc failed";
        return false;
    }

    // Recompute exact SwiGLU input x = silu(shared_gate) * shared_up from live L39 ForwardTape
    // and evaluate exact frozen Q8_0 y_base, y = y_base + s*B*(A*x), and exact backward kernels on upstream g = ws.moe_dy_shared.
    if (launch_swiglu_forward(lt_last.shared_gate, lt_last.shared_up, d_x, d_in, cs) != cudaSuccess ||
        launch_dequant_q8_0_matrix_f32(lw_last.w_shared_down, d_wq, cs) != cudaSuccess ||
        launch_q8_0_forward_ref(lw_last.w_shared_down, d_x, d_ybase, false, cs) != cudaSuccess ||
        cudaMemcpyAsync(d_y, d_ybase, static_cast<size_t>(d_out) * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
        launch_lora_forward_add(v->d_a, v->d_b, sc, r, d_in, d_out, d_x, d_y, 1, d_z, cs) != cudaSuccess ||
        launch_q8_0_transpose_dx(lw_last.w_shared_down, ws.moe_dy_shared, d_dxq, false, cs) != cudaSuccess ||
        launch_lora_backward(v->d_a, v->d_b, sc, r, d_in, d_out, d_x, ws.moe_dy_shared, 1,
                             d_da, d_db, d_dxl, false, false, d_z, d_u, cs) != cudaSuccess ||
        cudaMemcpyAsync(d_dxt, d_dxq, static_cast<size_t>(d_in) * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
        launch_axpy_f32(d_dxt, d_dxl, 1.0f, static_cast<size_t>(d_in), cs) != cudaSuccess) {
        free_all();
        err = "dump_projection_snapshot: kernel launch failed";
        return false;
    }

    std::vector<float> hx(d_in), hA(r * d_in), hB(d_out * r), hWq(d_out * d_in), hg(d_out);
    std::vector<float> hyb(d_out), hy(d_out), hdA(r * d_in), hdB(d_out * r);
    std::vector<float> hdxq(d_in), hdxl(d_in), hdxt(d_in);
    const bool ok_d2h =
        cudaMemcpyAsync(hx.data(), d_x, hx.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hA.data(), v->d_a, hA.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hB.data(), v->d_b, hB.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hWq.data(), d_wq, hWq.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hg.data(), ws.moe_dy_shared, hg.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hyb.data(), d_ybase, hyb.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hy.data(), d_y, hy.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hdA.data(), d_da, hdA.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hdB.data(), d_db, hdB.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hdxq.data(), d_dxq, hdxq.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hdxl.data(), d_dxl, hdxl.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaMemcpyAsync(hdxt.data(), d_dxt, hdxt.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
        cudaStreamSynchronize(cs) == cudaSuccess;
    free_all();
    if (!ok_d2h) { err = "dump_projection_snapshot: D2H failed"; return false; }

    if (!write_npy_f32(snap_dir + "/x.npy", hx.data(), {static_cast<size_t>(d_in)}, err) ||
        !write_npy_f32(snap_dir + "/A.npy", hA.data(), {static_cast<size_t>(r), static_cast<size_t>(d_in)}, err) ||
        !write_npy_f32(snap_dir + "/B.npy", hB.data(), {static_cast<size_t>(d_out), static_cast<size_t>(r)}, err) ||
        !write_npy_f32(snap_dir + "/W_q.npy", hWq.data(), {static_cast<size_t>(d_out), static_cast<size_t>(d_in)}, err) ||
        !write_npy_f32(snap_dir + "/g.npy", hg.data(), {static_cast<size_t>(d_out)}, err) ||
        !write_npy_f32(snap_dir + "/y_base.npy", hyb.data(), {static_cast<size_t>(d_out)}, err) ||
        !write_npy_f32(snap_dir + "/y.npy", hy.data(), {static_cast<size_t>(d_out)}, err) ||
        !write_npy_f32(snap_dir + "/dA.npy", hdA.data(), {static_cast<size_t>(r), static_cast<size_t>(d_in)}, err) ||
        !write_npy_f32(snap_dir + "/dB.npy", hdB.data(), {static_cast<size_t>(d_out), static_cast<size_t>(r)}, err) ||
        !write_npy_f32(snap_dir + "/dx_quant.npy", hdxq.data(), {static_cast<size_t>(d_in)}, err) ||
        !write_npy_f32(snap_dir + "/dx_lora.npy", hdxl.data(), {static_cast<size_t>(d_in)}, err) ||
        !write_npy_f32(snap_dir + "/dx_total.npy", hdxt.data(), {static_cast<size_t>(d_in)}, err))
        return false;

    std::ostringstream mj;
    mj << "{\n  \"scale\": " << fmt_f64(sc) << ",\n  \"layer\": " << lw_last.layer
       << ",\n  \"target\": \"SharedDown\",\n  \"in_dim\": " << d_in << ",\n  \"out_dim\": " << d_out
       << ",\n  \"rank\": " << r << "\n}\n";
    return write_text_file_atomic(snap_dir + "/meta.json", mj.str(), err);
}

}  // namespace

// ============================================================================
// 5. Unified Driver Entrypoint
// ============================================================================

int run_c23_train_driver(basalt::models::qwen4exp::generate::Context& context) {
    auto& o = *context.o;
    auto& g = *context.g;
    auto& wt = *context.wt;
    auto& ss = *context.ss;
    auto& native_head = *context.native_head;
    auto& thits = *context.thits;
    auto& host_res = *context.host_res;
    auto& xcache = *context.xcache;
    const int64_t n_vocab = *context.n_vocab;
    std::string err;

    basalt::log::info("basalt train-c23", "starting real 35B C0/C1/C2/C3 driver with config: %s",
                      o.lora_train_c23.c_str());

    if (!context.train_lora_dev) {
        basalt::log::error("basalt train-c23", "train_lora_dev is null (model.cpp must initialize lora::Device)");
        return 2;
    }
    auto& lora_dev = *context.train_lora_dev;

    std::string cfg_text;
    if (!read_text_file(o.lora_train_c23, cfg_text, err)) {
        basalt::log::error("basalt train-c23", "%s", err.c_str());
        return 2;
    }
    JVal cfg;
    JsonParser jp(cfg_text);
    if (!jp.parse(cfg, err) || !cfg.is_obj()) {
        basalt::log::error("basalt train-c23", "invalid config JSON: %s", err.c_str());
        return 2;
    }

    const std::string mode = cfg.get_str("mode", "c2_train");
    if (mode == "c6_train" || mode == "c6_zero_update_probe" || mode == "c6_m1_boundary_probe" ||
        mode == "c8_train" || mode == "c8_zero_update_probe")
        return run_c6_train_driver(context, o.lora_train_c23);
    const std::string out_dir = cfg.get_str("out_dir", "c23_out");
    {
        std::error_code ec;
        fs::create_directories(out_dir, ec);
    }

    // Initialize real Verifier over 100% VRAM resident MXFP8 experts (zero CPU doorbell).
    basalt::core::VerifyHits vh;
    vh.d_res = thits.d_res;
    vh.h_res = host_res.empty() ? nullptr : host_res.data();
    vh.cache_base = thits.cache_base;
    vh.blob = thits.blob;
    vh.slot_off = xcache.slot_offsets();
    vh.n_slots = xcache.slots();

    basalt::core::Verifier ver;
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, 2, err)) {
        basalt::log::error("basalt train-c23", "Verifier::init failed: %s", err.c_str());
        return 1;
    }
    if (!ver.is_all_resident()) {
        basalt::log::error("basalt train-c23",
                           "Verifier is NOT 100%% VRAM resident (ar_on == false). "
                           "Real 35B C2/C3 training requires all 40x256 MXFP8 experts in VRAM.");
        return 1;
    }
    cudaStream_t cs = ver.stream();
    const TrainGeometry tg = build_train_geometry(g, *context.rope_cfg, n_vocab);

    basalt::log::info("basalt train-c23",
                      "Verifier ready: ar_on=true, tty(L39)=%d, n_vocab=%lld, head_i8=%s, pid=%lld",
                      ver.layer_tile_type(tg.n_layers - 1), (long long)n_vocab,
                      native_head.i8p() ? "i8p_packed" : "other", (long long)current_os_pid());

    // Load dataset samples (or synthesize default prompt if mode == c0_raw_logits without dataset)
    std::vector<TrainSample> samples;
    const std::string data_path = cfg.get_str("data_jsonl", "");
    if (!data_path.empty()) {
        if (!load_jsonl_samples(data_path, samples, err)) {
            basalt::log::error("basalt train-c23", "%s", err.c_str());
            return 2;
        }
    } else {
        TrainSample s;
        s.example_id = "default_c0_prompt";
        s.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        s.decision_pos = 15;
        s.legal_token_ids = {32, 33};
        s.target_token_id = 32;
        s.target_legal_idx = 0;
        samples.push_back(std::move(s));
    }

    int max_kv_cells = 64;
    int max_legal = 16;
    for (const auto& s : samples) {
        max_kv_cells = std::max(max_kv_cells, static_cast<int>(s.decision_pos + 8));
        max_legal = std::max(max_legal, static_cast<int>(s.legal_token_ids.size()));
    }

    // ========================================================================
    // MODE A: c0_raw_logits (Zero-mount raw 248,320-dim logits repeatability)
    // ========================================================================
    if (mode == "c0_raw_logits") {
        const int repeats = static_cast<int>(cfg.get_i64("repeats", 2));
        const int sample_idx = static_cast<int>(cfg.get_i64("sample_index", 0));
        const TrainSample& s = samples[static_cast<size_t>(sample_idx) % samples.size()];

        // Unbind all LoRA slots -> pure zero-mount base
        if (!lora_dev.bind_live_device_slots({}, err)) {
            basalt::log::error("basalt train-c23", "c0 unbind failed: %s", err.c_str());
            return 1;
        }
        ForwardTape tape;
        if (!tape.init(tg, tg.n_layers - 1, max_kv_cells, max_legal, err)) {
            basalt::log::error("basalt train-c23", "tape init: %s", err.c_str());
            return 1;
        }
        float* d_norm = nullptr;
        if (cudaMalloc(&d_norm, sizeof(float)) != cudaSuccess) return 1;

        std::vector<std::vector<float>> repeat_logits(static_cast<size_t>(repeats),
                                                      std::vector<float>(static_cast<size_t>(n_vocab)));
        std::vector<int32_t> argmaxes(static_cast<size_t>(repeats), -1);
        RoutedProof rp_last;

        for (int r = 0; r < repeats; ++r) {
            PrefixSnapshot snap;
            if (!build_frozen_prefix(ver, ss, g, s.prompt_tokens, s.decision_pos, snap, err)) {
                cudaFree(d_norm);
                basalt::log::error("basalt train-c23", "c0 prefix failed: %s", err.c_str());
                return 1;
            }
            basalt::core::Verifier::TrainForwardRequest req;
            req.token = s.prompt_tokens[static_cast<size_t>(s.decision_pos)];
            req.pos = s.decision_pos;
            req.tape = &tape;
            req.host_legal_ids = s.legal_token_ids.data();
            req.num_legal = static_cast<int>(s.legal_token_ids.size());
            req.target_legal_idx = s.target_legal_idx;
            int32_t amax = -1;
            if (!ver.run_eager_for_train(req, &amax, err)) {
                cudaFree(d_norm);
                basalt::log::error("basalt train-c23", "c0 eager forward failed: %s", err.c_str());
                return 1;
            }
            if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
                cudaFree(d_norm);
                basalt::log::error("basalt train-c23", "HARD INVARIANT VIOLATION: head was screened in C0!");
                return 1;
            }
            if (!ver.copy_logits(0, repeat_logits[static_cast<size_t>(r)].data())) {
                cudaFree(d_norm);
                basalt::log::error("basalt train-c23", "c0 copy_logits failed");
                return 1;
            }
            argmaxes[static_cast<size_t>(r)] = amax;
            if (!collect_routed_proof(ver, tape, tg, tg.n_layers - 1, d_norm, rp_last, cs, err)) {
                cudaFree(d_norm);
                basalt::log::error("basalt train-c23", "c0 routed proof failed: %s", err.c_str());
                return 1;
            }
            const std::string npy_path = out_dir + "/repeat_" + std::to_string(r) + ".npy";
            if (!write_npy_f32(npy_path, repeat_logits[static_cast<size_t>(r)].data(),
                               {static_cast<size_t>(n_vocab)}, err)) {
                cudaFree(d_norm);
                basalt::log::error("basalt train-c23", "write npy failed: %s", err.c_str());
                return 1;
            }
        }
        cudaFree(d_norm);

        double max_abs_diff = 0.0;
        double diff_sq = 0.0, ref_sq = 0.0;
        if (repeats >= 2) {
            for (int64_t i = 0; i < n_vocab; ++i) {
                const double a = repeat_logits[0][static_cast<size_t>(i)];
                const double b = repeat_logits[1][static_cast<size_t>(i)];
                max_abs_diff = std::max(max_abs_diff, std::abs(a - b));
                diff_sq += (a - b) * (a - b);
                ref_sq += a * a;
            }
        }
        const double rel_l2 = ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : 0.0;

        std::ostringstream js;
        js << "{\n"
           << "  \"mode\": \"c0_raw_logits\",\n"
           << "  \"pid\": " << current_os_pid() << ",\n"
           << "  \"repeats\": " << repeats << ",\n"
           << "  \"n_vocab\": " << n_vocab << ",\n"
           << "  \"example_id\": \"" << json_escape(s.example_id) << "\",\n"
           << "  \"decision_pos\": " << s.decision_pos << ",\n"
           << "  \"head_keep\": " << ver.head_keep_setting() << ",\n"
           << "  \"head_was_screened\": " << (ver.head_was_screened() ? "true" : "false") << ",\n"
           << "  \"ar_on\": true,\n"
           << "  \"tty\": " << rp_last.tile_type << ",\n"
           << "  \"routed_parts_l2_norm\": " << fmt_f64(rp_last.routed_parts_l2_norm) << ",\n"
           << "  \"router_ids\": [";
        for (size_t i = 0; i < rp_last.router_ids.size(); ++i) js << (i ? ", " : "") << rp_last.router_ids[i];
        js << "],\n  \"router_weights\": [";
        for (size_t i = 0; i < rp_last.router_weights.size(); ++i) js << (i ? ", " : "") << fmt_f64(rp_last.router_weights[i]);
        js << "],\n"
           << "  \"argmax_0\": " << argmaxes[0] << ",\n"
           << "  \"max_abs_diff_r0_r1\": " << fmt_f64(max_abs_diff) << ",\n"
           << "  \"rel_l2_diff_r0_r1\": " << fmt_f64(rel_l2) << "\n"
           << "}\n";
        if (!write_text_file_atomic(out_dir + "/c0_summary.json", js.str(), err)) {
            basalt::log::error("basalt train-c23", "%s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt train-c23", "C0 done: max_abs_diff=%.3e rel_l2=%.3e routed_parts_l2=%.4f",
                          max_abs_diff, rel_l2, rp_last.routed_parts_l2_norm);
        return 0;
    }

    // Parse target descriptors & allocate Tape + Workspace + WeightViews for C1 / C2 / C3
    std::vector<l4::LayerTargetDesc> descs;
    int layer_start = 37;
    if (!parse_targets_from_config(cfg, descs, layer_start, err)) {
        basalt::log::error("basalt train-c23", "config targets error: %s", err.c_str());
        return 2;
    }
    int max_rank = 1;
    for (const auto& d : descs) max_rank = std::max(max_rank, static_cast<int>(d.rank));

    HeadI8View head_view;
    HcHalfWeightsView output_hc;
    std::vector<LayerWeightsView> layer_weights;
    if (!build_all_weight_views(wt, native_head, tg, layer_start, head_view, output_hc, layer_weights, err)) {
        basalt::log::error("basalt train-c23", "weight views failed: %s", err.c_str());
        return 1;
    }

    ForwardTape tape;
    BackpropWorkspace ws;
    if (!tape.init(tg, layer_start, max_kv_cells, max_legal, err) ||
        !ws.init(tg, max_rank, max_kv_cells, max_legal, err)) {
        basalt::log::error("basalt train-c23", "tape/ws init failed: %s", err.c_str());
        return 1;
    }
    BackpropEngine backprop;

    // ========================================================================
    // MODE B: c1_scale_parity (0x / 1x / 2x / -1x scale linearity & no double-delta)
    // ========================================================================
    if (mode == "c1_scale_parity") {
        const uint64_t seed = static_cast<uint64_t>(cfg.get_i64("seed", 20261221));
        l4::LoraParamBank bank;
        if (!bank.init_fresh(descs, seed, true, cs, err)) {
            basalt::log::error("basalt train-c23", "bank init failed: %s", err.c_str());
            return 1;
        }
        // Populate non-zero B deterministically so 1x/2x/-1x produce non-zero deltas!
        l4::LoraBankHostSnapshot snap;
        if (!bank.export_to_host(snap, cs, err)) return 1;
        l4::DeterministicRng brng = l4::DeterministicRng::from_seed(seed ^ 0x5A5A5A5A12345678ull);
        const float b_std = static_cast<float>(cfg.get_f64("b_init_scale", 0.02));
        for (auto& ly : snap.layers) {
            for (float& v : ly.b) v = brng.next_uniform_f32(-b_std, b_std);
        }
        if (!bank.atomic_load_from_host(snap, true, true, cs, err)) {
            basalt::log::error("basalt train-c23", "load non-zero B failed: %s", err.c_str());
            return 1;
        }

        const TrainSample& s = samples[0];
        PrefixSnapshot pfx;
        if (!lora_dev.bind_live_device_slots({}, err) ||
            !build_frozen_prefix(ver, ss, g, s.prompt_tokens, s.decision_pos, pfx, err)) {
            basalt::log::error("basalt train-c23", "c1 prefix failed: %s", err.c_str());
            return 1;
        }

        LiveDeviceBinding binding;
        auto run_at_scale = [&](bool mount, float sc, std::vector<float>& out_logits) -> bool {
            if (!pfx.restore(ss, g, cs, err)) return false;
            if (!mount) {
                if (!lora_dev.bind_live_device_slots({}, err)) return false;
            } else {
                if (!binding.sync_and_bind(bank, lora_dev, sc, nullptr, cs, err)) return false;
            }
            basalt::core::Verifier::TrainForwardRequest req;
            req.token = s.prompt_tokens[static_cast<size_t>(s.decision_pos)];
            req.pos = s.decision_pos;
            req.tape = &tape;
            req.host_legal_ids = s.legal_token_ids.data();
            req.num_legal = static_cast<int>(s.legal_token_ids.size());
            req.target_legal_idx = s.target_legal_idx;
            int32_t amax = -1;
            if (!ver.run_eager_for_train(req, &amax, err)) return false;
            out_logits.resize(s.legal_token_ids.size());
            if (cudaMemcpyAsync(out_logits.data(), tape.legal_logits(),
                                out_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                err = "c1 legal logits D2H failed";
                return false;
            }
            return true;
        };

        std::vector<float> y_base, y_0x, y_1x, y_2x, y_neg1x;
        // Also capture live L39 SharedDown output tensor (shared_raw) at each scale for exact gain_ratio=1.000000 check
        std::vector<float> p_base, p_0x, p_1x, p_2x, p_neg1x, p_x, p_A, p_B;
        float p_scale = 0.0f;
        const l4::LoraLayerDeviceView* sd_last = bank.find_layer(tg.n_layers - 1, l4::ProjKind::SharedDown);
        auto capture_sd_raw = [&](std::vector<float>& dst) -> bool {
            if (!sd_last) return true;
            const LayerTape* lt_last = tape.layer(tg.n_layers - 1);
            dst.resize(static_cast<size_t>(tg.n_embd));
            return cudaMemcpyAsync(dst.data(), lt_last->shared_raw, dst.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                   cudaStreamSynchronize(cs) == cudaSuccess;
        };
        if (!run_at_scale(false, 0.0f, y_base) || !capture_sd_raw(p_base) ||
            !run_at_scale(true, 0.0f, y_0x) || !capture_sd_raw(p_0x) ||
            !run_at_scale(true, 1.0f, y_1x) || !capture_sd_raw(p_1x) ||
            !run_at_scale(true, 2.0f, y_2x) || !capture_sd_raw(p_2x) ||
            !run_at_scale(true, -1.0f, y_neg1x) || !capture_sd_raw(p_neg1x)) {
            basalt::log::error("basalt train-c23", "c1 scale run failed: %s", err.c_str());
            return 1;
        }
        if (!write_npy_f32(out_dir + "/y_base.npy", y_base.data(), {y_base.size()}, err) ||
            !write_npy_f32(out_dir + "/y_0x.npy", y_0x.data(), {y_0x.size()}, err) ||
            !write_npy_f32(out_dir + "/y_1x.npy", y_1x.data(), {y_1x.size()}, err) ||
            !write_npy_f32(out_dir + "/y_2x.npy", y_2x.data(), {y_2x.size()}, err) ||
            !write_npy_f32(out_dir + "/y_neg1x.npy", y_neg1x.data(), {y_neg1x.size()}, err)) {
            basalt::log::error("basalt train-c23", "%s", err.c_str());
            return 1;
        }
        if (sd_last) {
            const LayerTape* lt_last = tape.layer(tg.n_layers - 1);
            float* d_px = nullptr;
            if (cudaMalloc(&d_px, static_cast<size_t>(sd_last->desc.in_dim) * 4) == cudaSuccess) {
                p_x.resize(static_cast<size_t>(sd_last->desc.in_dim));
                p_A.resize(sd_last->desc.a_numel());
                p_B.resize(sd_last->desc.b_numel());
                p_scale = sd_last->desc.scale();
                if (launch_swiglu_forward(lt_last->shared_gate, lt_last->shared_up, d_px, sd_last->desc.in_dim, cs) == cudaSuccess &&
                    cudaMemcpyAsync(p_x.data(), d_px, p_x.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                    cudaMemcpyAsync(p_A.data(), sd_last->d_a, p_A.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                    cudaMemcpyAsync(p_B.data(), sd_last->d_b, p_B.size() * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                    cudaStreamSynchronize(cs) == cudaSuccess) {
                    const std::string pdir = out_dir + "/proj_scale";
                    (void)write_npy_f32(pdir + "/y_base.npy", p_base.data(), {p_base.size()}, err);
                    (void)write_npy_f32(pdir + "/y_0x.npy", p_0x.data(), {p_0x.size()}, err);
                    (void)write_npy_f32(pdir + "/y_1x.npy", p_1x.data(), {p_1x.size()}, err);
                    (void)write_npy_f32(pdir + "/y_2x.npy", p_2x.data(), {p_2x.size()}, err);
                    (void)write_npy_f32(pdir + "/y_neg1x.npy", p_neg1x.data(), {p_neg1x.size()}, err);
                    (void)write_npy_f32(pdir + "/x.npy", p_x.data(), {p_x.size()}, err);
                    (void)write_npy_f32(pdir + "/A.npy", p_A.data(), {static_cast<size_t>(sd_last->desc.rank), static_cast<size_t>(sd_last->desc.in_dim)}, err);
                    (void)write_npy_f32(pdir + "/B.npy", p_B.data(), {static_cast<size_t>(sd_last->desc.out_dim), static_cast<size_t>(sd_last->desc.rank)}, err);
                    std::ostringstream mj;
                    mj << "{\n  \"scale\": " << fmt_f64(p_scale) << ",\n  \"layer\": " << (tg.n_layers - 1)
                       << ",\n  \"target\": \"SharedDown\"\n}\n";
                    (void)write_text_file_atomic(pdir + "/meta.json", mj.str(), err);
                }
                cudaFree(d_px);
            }
        }
        basalt::log::info("basalt train-c23", "C1 scale parity artifacts written to %s", out_dir.c_str());
        return 0;
    }

    // ========================================================================
    // MODE C: c2_train (Real 35B Multi-Step Training, Save/Resume, PEFT Export)
    // ========================================================================
    if (mode == "c2_train") {
        const uint64_t master_seed = static_cast<uint64_t>(cfg.get_i64("seed", 20261221));
        const uint64_t total_steps = static_cast<uint64_t>(cfg.get_i64("num_steps", 3));
        const int batch_size = static_cast<int>(cfg.get_i64("batch_size", 1));
        const uint64_t save_ckpt_at_step = static_cast<uint64_t>(cfg.get_i64("save_ckpt_at_step", 0));
        const std::string save_ckpt_path = cfg.get_str("save_ckpt_path", "");
        const std::string resume_ckpt_path = cfg.get_str("resume_ckpt_path", "");
        const std::string peft_export_dir = cfg.get_str("peft_export_dir", "");
        const std::string adapter_name = cfg.get_str("adapter_name", "alpha_v1");
        const uint64_t generation_id = static_cast<uint64_t>(cfg.get_i64("generation_id", 1));
        const bool prefix_uses_lora = cfg.get_bool("prefix_uses_lora", true);
        const bool dump_adapter_parity = cfg.get_bool("dump_adapter_parity", false);
        const bool dump_projection_snapshot = cfg.get_bool("dump_projection_snapshot", false);
        const bool include_routed = cfg.get_bool("include_routed_experts", true);
        const bool include_router_grad = cfg.get_bool("include_router_weight_grad", true);

        l4::AdamWConfig opt_cfg;
        opt_cfg.lr = static_cast<float>(cfg.get_f64("lr", 1e-3));
        opt_cfg.beta1 = static_cast<float>(cfg.get_f64("beta1", 0.9));
        opt_cfg.beta2 = static_cast<float>(cfg.get_f64("beta2", 0.999));
        opt_cfg.eps = static_cast<float>(cfg.get_f64("eps", 1e-8));
        opt_cfg.weight_decay = static_cast<float>(cfg.get_f64("weight_decay", 0.01));
        opt_cfg.max_grad_norm = static_cast<float>(cfg.get_f64("max_grad_norm", 1.0));

        // Strictly separate published target identity (from cfg, NEVER overwritten on resume)
        // from resume-source lineage (populated from loaded checkpoint header when resuming).
        l4::CheckpointProvenance publish_prov;
        publish_prov.adapter_name = adapter_name;
        publish_prov.generation_id = generation_id;
        publish_prov.base_model_sha256 = cfg.get_str("base_model_sha256", l4::kExpectedBaseModelSha256);
        publish_prov.engine_git_commit = cfg.get_str("engine_git_commit", "basalt-native-lora-dev");

        ResumeLineage lineage;
        lineage.parent_adapter_sha256 = cfg.get_str("parent_adapter_sha256", "");

        l4::LoraParamBank bank;
        l4::DeterministicRng rng = l4::DeterministicRng::from_seed(master_seed);
        uint64_t batch_cursor = 0;

        if (!resume_ckpt_path.empty()) {
            l4::LoadExpectation expect;
            expect.expected_base_model_sha256 = cfg.get_str("expected_base_model_sha256", publish_prov.base_model_sha256);
            expect.expected_layers = descs;
            l4::CheckpointProvenance loaded_prov;
            l4::CheckpointIntegrityReport rep;
            const auto st = l4::load_checkpoint_into_bank(
                resume_ckpt_path, expect, bank, loaded_prov, opt_cfg, rng, batch_cursor, cs, &rep, err);
            if (st != l4::CheckpointStatus::OK) {
                const char* code = l4::checkpoint_status_name(st);
                std::fprintf(stderr, "[CHECKPOINT_LOAD_ERROR] status=%s detail=%s\n", code, err.c_str());
                std::fflush(stderr);
                basalt::log::error("basalt train-c23", "resume failed (%s): %s", code, err.c_str());
                return 1;
            }
            lineage.has_resume = true;
            lineage.ckpt_path_full = resume_ckpt_path;
            lineage.ckpt_basename = fs::path(resume_ckpt_path).filename().string();
            lineage.ckpt_sha256 = rep.whole_file_disk_sha256;
            lineage.adapter_name = loaded_prov.adapter_name;
            lineage.generation_id = loaded_prov.generation_id;
            lineage.step = bank.step();
            basalt::log::info("basalt train-c23",
                              "resumed checkpoint %s (src=%s gen=%llu step=%llu) -> publish target (%s gen=%llu) cursor=%llu sha256=%s",
                              lineage.ckpt_basename.c_str(), lineage.adapter_name.c_str(),
                              (unsigned long long)lineage.generation_id, (unsigned long long)lineage.step,
                              publish_prov.adapter_name.c_str(), (unsigned long long)publish_prov.generation_id,
                              (unsigned long long)batch_cursor, rep.whole_file_disk_sha256.c_str());
        } else {
            if (!bank.init_fresh(descs, master_seed, true, cs, err)) {
                basalt::log::error("basalt train-c23", "bank init_fresh failed: %s", err.c_str());
                return 1;
            }
        }

        const uint64_t initial_step = bank.step();
        auto write_run_meta = [&](const std::string& st_sha, const std::string& cfg_sha) -> bool {
            std::ostringstream rm;
            rm << "{\n"
               << "  \"pid\": " << current_os_pid() << ",\n"
               << "  \"mode\": \"c2_train\",\n"
               << "  \"adapter_name\": \"" << json_escape(publish_prov.adapter_name) << "\",\n"
               << "  \"generation_id\": " << publish_prov.generation_id << ",\n"
               << "  \"adapter_model_safetensors_sha256\": " << json_opt_str(!st_sha.empty(), st_sha) << ",\n"
               << "  \"adapter_config_sha256\": " << json_opt_str(!cfg_sha.empty(), cfg_sha) << ",\n"
               << "  \"resumed_from\": \"" << json_escape(resume_ckpt_path) << "\",\n"
               << "  \"resumed_from_ckpt_path\": " << json_opt_str(lineage.has_resume, lineage.ckpt_basename) << ",\n"
               << "  \"resumed_from_ckpt_sha256\": " << json_opt_str(lineage.has_resume, lineage.ckpt_sha256) << ",\n"
               << "  \"resumed_from_adapter_name\": " << json_opt_str(lineage.has_resume, lineage.adapter_name) << ",\n"
               << "  \"resumed_from_generation_id\": " << (lineage.has_resume ? std::to_string(lineage.generation_id) : std::string("null")) << ",\n"
               << "  \"resumed_from_step\": " << (lineage.has_resume ? std::to_string(lineage.step) : std::string("null")) << ",\n"
               << "  \"parent_adapter_sha256\": " << json_opt_str(!lineage.parent_adapter_sha256.empty(), lineage.parent_adapter_sha256) << ",\n"
               << "  \"initial_step\": " << initial_step << ",\n"
               << "  \"target_steps\": " << total_steps << ",\n"
               << "  \"batch_size\": " << batch_size << ",\n"
               << "  \"layer_start\": " << layer_start << ",\n"
               << "  \"ar_on\": true,\n"
               << "  \"head_keep\": 0,\n"
               << "  \"gradient_scope\": \"T1_frozen_prefix_analytical\"\n"
               << "}\n";
            return write_text_file_atomic(out_dir + "/run_meta.json", rm.str(), err);
        };
        if (!write_run_meta("", "")) {
            basalt::log::error("basalt train-c23", "%s", err.c_str());
            return 1;
        }

        LiveDeviceBinding binding;

        // Optional baseline & zero-B parity capture BEFORE training step 1
        std::vector<float> parity_baseline_logits, parity_off_logits, parity_zero_b_logits;
        const TrainSample& parity_s = samples[0];
        auto eval_legal_logits_once = [&](bool mount, float sc, std::vector<float>& out_l) -> bool {
            if (!mount) {
                if (!lora_dev.bind_live_device_slots({}, err)) return false;
            } else {
                if (!binding.sync_and_bind(bank, lora_dev, sc, nullptr, cs, err)) return false;
            }
            PrefixSnapshot pfx;
            if (!build_frozen_prefix(ver, ss, g, parity_s.prompt_tokens, parity_s.decision_pos, pfx, err))
                return false;
            basalt::core::Verifier::TrainForwardRequest req;
            req.token = parity_s.prompt_tokens[static_cast<size_t>(parity_s.decision_pos)];
            req.pos = parity_s.decision_pos;
            req.tape = &tape;
            req.host_legal_ids = parity_s.legal_token_ids.data();
            req.num_legal = static_cast<int>(parity_s.legal_token_ids.size());
            req.target_legal_idx = parity_s.target_legal_idx;
            int32_t amax = -1;
            if (!ver.run_eager_for_train(req, &amax, err)) return false;
            out_l.resize(parity_s.legal_token_ids.size());
            return cudaMemcpyAsync(out_l.data(), tape.legal_logits(), out_l.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                   cudaStreamSynchronize(cs) == cudaSuccess;
        };

        if (dump_adapter_parity && bank.step() == 0) {
            if (!eval_legal_logits_once(false, 0.0f, parity_baseline_logits) ||
                !eval_legal_logits_once(true, 0.0f, parity_off_logits) ||
                !eval_legal_logits_once(true, 1.0f, parity_zero_b_logits)) {
                basalt::log::error("basalt train-c23", "pre-train adapter parity failed: %s", err.c_str());
                return 1;
            }
        }

        // Training loop: steps (bank.step() + 1) .. total_steps
        std::vector<double> step_losses;
        while (bank.step() < total_steps) {
            const uint64_t next_step = bank.step() + 1;
            const uint64_t cursor_before = batch_cursor;
            if (!bank.zero_grad(cs, err)) {
                basalt::log::error("basalt train-c23", "zero_grad: %s", err.c_str());
                return 1;
            }
            if (!binding.sync_and_bind(bank, lora_dev, 1.0f, nullptr, cs, err)) {
                basalt::log::error("basalt train-c23", "sync_and_bind: %s", err.c_str());
                return 1;
            }

            // Capture exact pre-step weights A_before / B_before for full step diagnostics
            l4::LoraBankHostSnapshot snap_before;
            if (!bank.export_to_host(snap_before, cs, err)) {
                basalt::log::error("basalt train-c23", "export_to_host snap_before failed: %s", err.c_str());
                return 1;
            }

            double batch_loss_sum = 0.0;
            std::vector<PerSampleStepDiag> per_sample_diags;
            per_sample_diags.reserve(static_cast<size_t>(batch_size));

            for (int bi = 0; bi < batch_size; ++bi) {
                const uint64_t sample_idx = static_cast<uint64_t>(batch_cursor % samples.size());
                const TrainSample& s = samples[static_cast<size_t>(sample_idx)];
                ++batch_cursor;

                if (!prefix_uses_lora) {
                    if (!lora_dev.bind_live_device_slots({}, err)) return 1;
                }
                PrefixSnapshot pfx;
                if (!build_frozen_prefix(ver, ss, g, s.prompt_tokens, s.decision_pos, pfx, err)) {
                    basalt::log::error("basalt train-c23", "step %llu prefix failed: %s",
                                       (unsigned long long)next_step, err.c_str());
                    return 1;
                }
                if (!prefix_uses_lora) {
                    if (!binding.sync_and_bind(bank, lora_dev, 1.0f, nullptr, cs, err)) return 1;
                }

                basalt::core::Verifier::TrainForwardRequest req;
                req.token = s.prompt_tokens[static_cast<size_t>(s.decision_pos)];
                req.pos = s.decision_pos;
                req.tape = &tape;
                req.host_legal_ids = s.legal_token_ids.data();
                req.num_legal = static_cast<int>(s.legal_token_ids.size());
                req.target_legal_idx = s.target_legal_idx;
                int32_t amax = -1;
                if (!ver.run_eager_for_train(req, &amax, err)) {
                    basalt::log::error("basalt train-c23", "step %llu forward failed: %s",
                                       (unsigned long long)next_step, err.c_str());
                    return 1;
                }
                if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
                    basalt::log::error("basalt train-c23", "HARD INVARIANT VIOLATION: head_was_screened!");
                    return 1;
                }

                std::vector<float> cur_logits(s.legal_token_ids.size());
                std::vector<float> cur_head_mixed(static_cast<size_t>(tg.n_embd));
                if (cudaMemcpyAsync(cur_logits.data(), tape.legal_logits(), cur_logits.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                    cudaMemcpyAsync(cur_head_mixed.data(), tape.head_mixed(), cur_head_mixed.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                    cudaStreamSynchronize(cs) != cudaSuccess) {
                    basalt::log::error("basalt train-c23", "legal logits / head_mixed D2H failed");
                    return 1;
                }

                PerSampleStepDiag diag;
                diag.sample_index = sample_idx;
                diag.sample_id = s.example_id;
                diag.action_logits = cur_logits;
                diag.loss = compute_legal_ce_f64(cur_logits, s.target_legal_idx);
                diag.h_l2 = vec_l2_f64(cur_head_mixed);
                diag.h_sha256 = vec_sha256(cur_head_mixed);
                if (!collect_routed_proof(ver, tape, tg, tg.n_layers - 1, ws.norm_scratch, diag.routed_proof, cs, err)) {
                    basalt::log::error("basalt train-c23", "routed proof (bi=%d) failed: %s", bi, err.c_str());
                    return 1;
                }
                batch_loss_sum += diag.loss;
                per_sample_diags.push_back(std::move(diag));

                BackwardConfig bcfg;
                bcfg.accumulate_grads = (bi > 0);
                bcfg.include_router_weight_grad = include_router_grad;
                bcfg.include_routed_experts = include_routed;
                bcfg.collect_telemetry = true;

                BackwardStats bstats;
                if (!backprop.backward(tg, head_view, output_hc, layer_weights, tape,
                                       binding.train_slots, ws, bcfg, bstats, cs, err)) {
                    basalt::log::error("basalt train-c23", "step %llu backward failed: %s",
                                       (unsigned long long)next_step, err.c_str());
                    return 1;
                }
                if (dump_projection_snapshot && bi == 0 && (next_step == 1 || next_step == 2)) {
                    const std::string psdir = out_dir + "/proj_snap_step_" + std::to_string(next_step);
                    const LayerTape* lt_first = tape.layer(layer_start);
                    if (lt_first && !dump_l39_shared_down_projection_snapshot(
                                        psdir, layer_weights.front(), *lt_first, ws, bank, cs, err)) {
                        basalt::log::error("basalt train-c23", "dump_projection_snapshot failed: %s", err.c_str());
                        return 1;
                    }
                }
            }
            const uint64_t cursor_after = batch_cursor;

            // Average accumulated gradients by 1/batch_size if batch_size > 1
            if (batch_size > 1) {
                const float inv_bs = 1.0f / static_cast<float>(batch_size);
                // Scale flat_grad_a and flat_grad_b in-place by adding (inv_bs - 1)*g
                if (launch_axpy_f32(bank.flat_grad_a(), bank.flat_grad_a(), inv_bs - 1.0f, bank.total_a_numel(), cs) != cudaSuccess ||
                    launch_axpy_f32(bank.flat_grad_b(), bank.flat_grad_b(), inv_bs - 1.0f, bank.total_b_numel(), cs) != cudaSuccess) {
                    basalt::log::error("basalt train-c23", "grad averaging failed");
                    return 1;
                }
            }
            const double step_loss = batch_loss_sum / static_cast<double>(batch_size);
            step_losses.push_back(step_loss);

            l4::AdamWStepStats opt_stats;
            if (!bank.step_adamw(opt_cfg, opt_stats, cs, err)) {
                basalt::log::error("basalt train-c23", "step %llu AdamW failed: %s",
                                   (unsigned long long)next_step, err.c_str());
                return 1;
            }

            basalt::log::info("basalt train-c23",
                              "step %llu/%llu: loss=%.6f ||dA||=%.6e ||dB||=%.6e routed_l2=%.4f head_keep=%d",
                              (unsigned long long)opt_stats.step, (unsigned long long)total_steps,
                              step_loss, opt_stats.grad_norm_a, opt_stats.grad_norm_b,
                              per_sample_diags[0].routed_proof.routed_parts_l2_norm, ver.head_keep_setting());

            const std::string step_dir = out_dir + "/step_" + std::to_string(opt_stats.step);
            if (!dump_step_snapshot_dir(step_dir, opt_stats.step, step_loss, cursor_before, cursor_after,
                                        opt_stats, snap_before, bank, per_sample_diags,
                                        ver.head_was_screened(), ver.head_keep_setting(),
                                        ver.is_all_resident(), cs, err)) {
                basalt::log::error("basalt train-c23", "dump step snapshot failed: %s", err.c_str());
                return 1;
            }

            // Optional atomic checkpoint save at save_ckpt_at_step
            if (save_ckpt_at_step > 0 && opt_stats.step == save_ckpt_at_step && !save_ckpt_path.empty()) {
                l4::CheckpointBundle bundle;
                bundle.provenance = publish_prov;
                bundle.opt_config = opt_cfg;
                bundle.rng = rng;
                bundle.batch_cursor = batch_cursor;
                if (!bank.export_to_host(bundle.bank_snapshot, cs, err)) {
                    basalt::log::error("basalt train-c23", "export_to_host for ckpt failed: %s", err.c_str());
                    return 1;
                }
                l4::CheckpointIntegrityReport rep;
                const auto st = l4::save_checkpoint_bundle(save_ckpt_path, bundle, true, &rep, err);
                if (st != l4::CheckpointStatus::OK) {
                    basalt::log::error("basalt train-c23", "save_checkpoint_bundle failed (%s): %s",
                                       l4::checkpoint_status_name(st), err.c_str());
                    return 1;
                }
                if (!write_l5_checkpoint_meta(save_ckpt_path + ".l5_meta.json", bundle, rep, save_ckpt_path, err)) {
                    basalt::log::error("basalt train-c23", "write l5 ckpt meta failed: %s", err.c_str());
                    return 1;
                }
                basalt::log::info("basalt train-c23", "saved atomic checkpoint %s (sha256=%s)",
                                  save_ckpt_path.c_str(), rep.whole_file_disk_sha256.c_str());
            }
        }

        // Optional post-train adapter parity dump (trained ON vs after unload)
        if (dump_adapter_parity && !parity_baseline_logits.empty()) {
            std::vector<float> trained_on, after_unload;
            if (!eval_legal_logits_once(true, 1.0f, trained_on) ||
                !eval_legal_logits_once(false, 0.0f, after_unload)) {
                basalt::log::error("basalt train-c23", "post-train adapter parity failed: %s", err.c_str());
                return 1;
            }
            const std::string pdir = out_dir + "/adapter_parity";
            if (!write_npy_f32(pdir + "/baseline_logits.npy", parity_baseline_logits.data(), {parity_baseline_logits.size()}, err) ||
                !write_npy_f32(pdir + "/adapter_off_logits.npy", parity_off_logits.data(), {parity_off_logits.size()}, err) ||
                !write_npy_f32(pdir + "/adapter_zero_b_logits.npy", parity_zero_b_logits.data(), {parity_zero_b_logits.size()}, err) ||
                !write_npy_f32(pdir + "/trained_adapter_on_logits.npy", trained_on.data(), {trained_on.size()}, err) ||
                !write_npy_f32(pdir + "/adapter_after_unload_logits.npy", after_unload.data(), {after_unload.size()}, err)) {
                basalt::log::error("basalt train-c23", "write adapter_parity failed: %s", err.c_str());
                return 1;
            }
            std::ostringstream pm;
            pm << "{\n"
               << "  \"expected_num_legal_actions\": " << parity_baseline_logits.size() << ",\n"
               << "  \"head_keep\": 0,\n"
               << "  \"head_was_screened\": false\n"
               << "}\n";
            if (!write_text_file_atomic(pdir + "/meta.json", pm.str(), err)) return 1;
        }

        // Optional immutable ReGo PEFT export (for C4/C5 hot-swap & isolation!)
        if (!peft_export_dir.empty()) {
            l4::CheckpointBundle bundle;
            bundle.provenance = publish_prov;
            bundle.opt_config = opt_cfg;
            bundle.rng = rng;
            bundle.batch_cursor = batch_cursor;
            if (!bank.export_to_host(bundle.bank_snapshot, cs, err)) {
                basalt::log::error("basalt train-c23", "export_to_host for PEFT failed: %s", err.c_str());
                return 1;
            }
            l4::PeftExportReport prep;
            const auto st = l4::export_rego_peft_snapshot(peft_export_dir, bundle, &prep, err);
            if (st != l4::CheckpointStatus::OK) {
                basalt::log::error("basalt train-c23", "export_rego_peft_snapshot failed (%s): %s",
                                   l4::checkpoint_status_name(st), err.c_str());
                return 1;
            }
            if (!enrich_safetensors_lineage_metadata(peft_export_dir, lineage, prep, err) ||
                !write_enriched_peft_provenance(peft_export_dir, bundle, prep, lineage, err) ||
                !write_run_meta(prep.safetensors_sha256, prep.config_sha256)) {
                basalt::log::error("basalt train-c23", "enriched provenance/run_meta write failed: %s", err.c_str());
                return 1;
            }
            basalt::log::info("basalt train-c23",
                              "exported ReGo PEFT snapshot %s (adapter=%s gen=%llu safetensors sha256=%s)",
                              peft_export_dir.c_str(), publish_prov.adapter_name.c_str(),
                              (unsigned long long)publish_prov.generation_id, prep.safetensors_sha256.c_str());
        }

        return 0;
    }

    // ========================================================================
    // MODE D: c3_cross_layer (Real 35B Cross-Frozen-Layer Verification & FD)
    // ========================================================================
    if (mode == "c3_cross_layer") {
        const uint64_t seed = static_cast<uint64_t>(cfg.get_i64("seed", 20261221));
        const std::string c3_submode = cfg.get_str("c3_mode", "joint");  // upstream_only | downstream_only | joint
        const int upstream_layer = static_cast<int>(cfg.get_i64("upstream_layer", layer_start));
        const int downstream_layer = static_cast<int>(cfg.get_i64("downstream_layer", tg.n_layers - 1));
        const int dirs_per_block = static_cast<int>(cfg.get_i64("dirs_per_block", 2));
        const int global_dirs = static_cast<int>(cfg.get_i64("global_dirs", 3));
        const float b_init_scale = static_cast<float>(cfg.get_f64("b_init_scale", 0.01));
        const bool include_routed = cfg.get_bool("include_routed_experts", true);
        const bool include_router_grad = cfg.get_bool("include_router_weight_grad", true);

        std::vector<double> eps_list = {1e-4, 1e-5, 1e-6};
        if (const JVal* ea = cfg.get("eps_list"); ea && ea->is_arr() && !ea->arr.empty()) {
            eps_list.clear();
            for (const auto& v : ea->arr) eps_list.push_back(v.num);
        }

        l4::LoraParamBank bank;
        if (!bank.init_fresh(descs, seed, true, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 bank init failed: %s", err.c_str());
            return 1;
        }
        // Populate non-zero B so both A and B gradients are active and non-zero (post-Step-1 regime)
        l4::LoraBankHostSnapshot snap0;
        if (!bank.export_to_host(snap0, cs, err)) return 1;
        l4::DeterministicRng brng = l4::DeterministicRng::from_seed(seed ^ 0xBEEF1234CAFE5678ull);
        for (auto& ly : snap0.layers) {
            for (float& v : ly.b) v = brng.next_uniform_f32(-b_init_scale, b_init_scale);
        }
        if (!bank.atomic_load_from_host(snap0, true, true, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 non-zero B load failed: %s", err.c_str());
            return 1;
        }

        // Enable mask according to c3_submode
        std::vector<bool> view_enabled(bank.views().size(), true);
        for (size_t i = 0; i < bank.views().size(); ++i) {
            const int l = bank.views()[i].desc.layer_idx;
            if (c3_submode == "upstream_only") view_enabled[i] = (l == upstream_layer);
            else if (c3_submode == "downstream_only") view_enabled[i] = (l == downstream_layer);
            else view_enabled[i] = true;
        }

        LiveDeviceBinding binding;
        if (!binding.sync_and_bind(bank, lora_dev, 1.0f, &view_enabled, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 sync_and_bind failed: %s", err.c_str());
            return 1;
        }

        const TrainSample& s = samples[static_cast<size_t>(cfg.get_i64("sample_index", 0)) % samples.size()];
        PrefixSnapshot pfx;
        if (!build_frozen_prefix(ver, ss, g, s.prompt_tokens, s.decision_pos, pfx, err)) {
            basalt::log::error("basalt train-c23", "c3 prefix failed: %s", err.c_str());
            return 1;
        }

        // 1. Run LIVE quantized-activation Verifier::run_eager_for_train -> capture live ForwardTape & g_live
        basalt::core::Verifier::TrainForwardRequest req;
        req.token = s.prompt_tokens[static_cast<size_t>(s.decision_pos)];
        req.pos = s.decision_pos;
        req.tape = &tape;
        req.host_legal_ids = s.legal_token_ids.data();
        req.num_legal = static_cast<int>(s.legal_token_ids.size());
        req.target_legal_idx = s.target_legal_idx;
        int32_t amax = -1;
        if (!ver.run_eager_for_train(req, &amax, err)) {
            basalt::log::error("basalt train-c23", "c3 live forward failed: %s", err.c_str());
            return 1;
        }
        if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
            basalt::log::error("basalt train-c23", "HARD INVARIANT VIOLATION: head screened in C3!");
            return 1;
        }

        RoutedProof rp_live;
        if (!collect_routed_proof(ver, tape, tg, tg.n_layers - 1, ws.norm_scratch, rp_live, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 routed proof failed: %s", err.c_str());
            return 1;
        }
        std::vector<float> logits_live(s.legal_token_ids.size());
        if (cudaMemcpyAsync(logits_live.data(), tape.legal_logits(), logits_live.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) return 1;
        const double loss_live = compute_legal_ce_f64(logits_live, s.target_legal_idx);

        BackwardConfig bcfg;
        bcfg.accumulate_grads = false;
        bcfg.include_router_weight_grad = include_router_grad;
        bcfg.include_routed_experts = include_routed;
        bcfg.collect_telemetry = true;

        BackwardStats bstats_live;
        if (!backprop.backward(tg, head_view, output_hc, layer_weights, tape,
                               binding.train_slots, ws, bcfg, bstats_live, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 live backward failed: %s", err.c_str());
            return 1;
        }
        std::vector<std::vector<float>> ga_live, gb_live;
        if (!bank.download_grads_to_host(ga_live, gb_live, cs, err)) return 1;

        // 2. Run Smooth-STE Real-35B-Weights Forward + Exact BackpropEngine::backward on smooth activations
        //    (Uses exact frozen 35B Q8_0, BF16, HC_FP8/HC8, MXFP8 type-46 VRAM blobs, i8p head_i8,
        //     and exact live Verifier prefix states at layer_start!)
        SmoothSteScratch sc;
        ForwardTape tape_smooth;
        if (!sc.init(tg, max_rank, max_kv_cells, max_legal, err) ||
            !tape_smooth.init(tg, layer_start, max_kv_cells, max_legal, err)) {
            basalt::log::error("basalt train-c23", "c3 smooth_ste init failed: %s", err.c_str());
            return 1;
        }
        const auto gdn_conv_ptrs = build_gdn_conv_hist_ptrs(ss, g, layer_start);

        double loss_smooth0 = 0.0;
        std::vector<float> logits_smooth0;
        if (!eval_smooth_ste_from_layer_start(tg, head_view, output_hc, layer_weights, tape, gdn_conv_ptrs,
                                              binding.train_slots, sc, include_router_grad, include_routed,
                                              &tape_smooth, loss_smooth0, logits_smooth0, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 smooth_ste eval failed: %s", err.c_str());
            return 1;
        }

        BackwardStats bstats_smooth;
        if (!backprop.backward(tg, head_view, output_hc, layer_weights, tape_smooth,
                               binding.train_slots, ws, bcfg, bstats_smooth, cs, err)) {
            basalt::log::error("basalt train-c23", "c3 smooth_ste backward failed: %s", err.c_str());
            return 1;
        }
        std::vector<std::vector<float>> ga_smooth, gb_smooth;
        if (!bank.download_grads_to_host(ga_smooth, gb_smooth, cs, err)) return 1;

        // Compare g_live vs g_smooth (cosine & relative difference)
        std::vector<float> flat_glive, flat_gsmooth;
        for (size_t i = 0; i < bank.views().size(); ++i) {
            if (!view_enabled[i]) continue;
            flat_glive.insert(flat_glive.end(), ga_live[i].begin(), ga_live[i].end());
            flat_glive.insert(flat_glive.end(), gb_live[i].begin(), gb_live[i].end());
            flat_gsmooth.insert(flat_gsmooth.end(), ga_smooth[i].begin(), ga_smooth[i].end());
            flat_gsmooth.insert(flat_gsmooth.end(), gb_smooth[i].begin(), gb_smooth[i].end());
        }
        const double grad_live_vs_smooth_cos = cosine_f64(flat_glive, flat_gsmooth);
        const double logit_live_vs_smooth_cos = cosine_f64(logits_live, logits_smooth0);

        // 3. Build deterministic FP64 unit probe directions (global + isolated per-block for every enabled layer/target A & B!)
        struct ProbeDir {
            std::string label;
            std::string block;
            std::vector<std::vector<double>> ua;
            std::vector<std::vector<double>> ub;
            double dot_smooth = 0.0;
            double dot_live = 0.0;
        };
        std::vector<ProbeDir> dirs;
        l4::DeterministicRng drng = l4::DeterministicRng::from_seed(seed ^ 0x13579BDF2468ACE0ull);

        auto finalize_dir = [&](ProbeDir& pd) {
            double norm_sq = 0.0;
            for (size_t i = 0; i < bank.views().size(); ++i) {
                for (double v : pd.ua[i]) norm_sq += v * v;
                for (double v : pd.ub[i]) norm_sq += v * v;
            }
            const double inv = norm_sq > 0.0 ? (1.0 / std::sqrt(norm_sq)) : 0.0;
            double ds = 0.0, dl = 0.0;
            for (size_t i = 0; i < bank.views().size(); ++i) {
                for (size_t k = 0; k < pd.ua[i].size(); ++k) {
                    pd.ua[i][k] *= inv;
                    ds += pd.ua[i][k] * static_cast<double>(ga_smooth[i][k]);
                    dl += pd.ua[i][k] * static_cast<double>(ga_live[i][k]);
                }
                for (size_t k = 0; k < pd.ub[i].size(); ++k) {
                    pd.ub[i][k] *= inv;
                    ds += pd.ub[i][k] * static_cast<double>(gb_smooth[i][k]);
                    dl += pd.ub[i][k] * static_cast<double>(gb_live[i][k]);
                }
            }
            pd.dot_smooth = ds;
            pd.dot_live = dl;
        };

        // Global directions across all enabled blocks
        for (int gidx = 0; gidx < global_dirs; ++gidx) {
            ProbeDir pd;
            pd.label = "global_" + std::to_string(gidx);
            pd.block = "all";
            pd.ua.resize(bank.views().size());
            pd.ub.resize(bank.views().size());
            for (size_t i = 0; i < bank.views().size(); ++i) {
                const auto& d = bank.views()[i].desc;
                pd.ua[i].assign(d.a_numel(), 0.0);
                pd.ub[i].assign(d.b_numel(), 0.0);
                if (!view_enabled[i]) continue;
                for (double& v : pd.ua[i]) v = static_cast<double>(drng.next_uniform_f32(-1.0f, 1.0f));
                for (double& v : pd.ub[i]) v = static_cast<double>(drng.next_uniform_f32(-1.0f, 1.0f));
            }
            finalize_dir(pd);
            dirs.push_back(std::move(pd));
        }
        // Per-block isolated directions (explicitly isolating upstream L37 A/B and downstream L39 A/B!)
        for (size_t vi = 0; vi < bank.views().size(); ++vi) {
            if (!view_enabled[vi]) continue;
            const auto& d = bank.views()[vi].desc;
            const std::string tag = "L" + std::to_string(d.layer_idx) + "_" + proj_kind_short(d.proj_kind);
            for (int is_b = 0; is_b < 2; ++is_b) {
                const std::string blk = tag + (is_b ? "_B" : "_A");
                for (int k = 0; k < dirs_per_block; ++k) {
                    ProbeDir pd;
                    pd.label = "block:" + blk + "_" + std::to_string(k);
                    pd.block = blk;
                    pd.ua.resize(bank.views().size());
                    pd.ub.resize(bank.views().size());
                    for (size_t j = 0; j < bank.views().size(); ++j) {
                        pd.ua[j].assign(bank.views()[j].desc.a_numel(), 0.0);
                        pd.ub[j].assign(bank.views()[j].desc.b_numel(), 0.0);
                    }
                    auto& target_vec = is_b ? pd.ub[vi] : pd.ua[vi];
                    // For ExpertDown, perturb along active routed experts so direction isn't orthogonal to active set
                    if (d.proj_kind == l4::ProjKind::ExpertDown) {
                        const auto& grad_ref = is_b ? gb_smooth[vi] : ga_smooth[vi];
                        for (size_t idx = 0; idx < target_vec.size(); ++idx) {
                            if (grad_ref[idx] != 0.0f) target_vec[idx] = static_cast<double>(drng.next_uniform_f32(-1.0f, 1.0f));
                        }
                    } else {
                        for (double& v : target_vec) v = static_cast<double>(drng.next_uniform_f32(-1.0f, 1.0f));
                    }
                    finalize_dir(pd);
                    dirs.push_back(std::move(pd));
                }
            }
        }

        // Allocate reusable device FP64 direction buffers (one per bank view) for exact FP64 smooth-STE FD!
        struct DirDevArena {
            std::vector<double*> d_ua;
            std::vector<double*> d_ub;
            ~DirDevArena() {
                for (double* p : d_ua) if (p) cudaFree(p);
                for (double* p : d_ub) if (p) cudaFree(p);
            }
        } dir_arena;
        dir_arena.d_ua.assign(bank.views().size(), nullptr);
        dir_arena.d_ub.assign(bank.views().size(), nullptr);
        for (size_t vi = 0; vi < bank.views().size(); ++vi) {
            const auto& d = bank.views()[vi].desc;
            if (cudaMalloc(&dir_arena.d_ua[vi], d.a_numel() * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&dir_arena.d_ub[vi], d.b_numel() * sizeof(double)) != cudaSuccess) {
                basalt::log::error("basalt train-c23", "c3 cudaMalloc FP64 direction arena failed");
                return 1;
            }
        }
        // Map each binding.train_slots[si] -> (view_idx, a_offset, b_offset)
        struct SlotViewMap { size_t vi; size_t a_off; size_t b_off; };
        std::vector<SlotViewMap> slot_maps;
        slot_maps.reserve(binding.train_slots.size());
        for (size_t vi = 0; vi < bank.views().size(); ++vi) {
            const auto& v = bank.views()[vi];
            if (v.desc.proj_kind == l4::ProjKind::ExpertDown) {
                const size_t a_stride = static_cast<size_t>(v.desc.rank) * v.desc.in_dim;
                const size_t b_stride = static_cast<size_t>(v.desc.out_dim) * v.desc.rank;
                for (int e = 0; e < v.desc.num_experts; ++e) {
                    slot_maps.push_back({vi, static_cast<size_t>(e) * a_stride, static_cast<size_t>(e) * b_stride});
                }
            } else {
                slot_maps.push_back({vi, 0u, 0u});
            }
        }

        // Helper to set bank parameters to theta0 + scale * u (used ONLY for live quantized-activation Verifier probes)
        auto load_perturbed = [&](const ProbeDir& pd, double scale_eps) -> bool {
            l4::LoraBankHostSnapshot tmp = snap0;
            for (size_t i = 0; i < tmp.layers.size(); ++i) {
                for (size_t k = 0; k < tmp.layers[i].a.size(); ++k) {
                    tmp.layers[i].a[k] = static_cast<float>(static_cast<double>(snap0.layers[i].a[k]) + scale_eps * pd.ua[i][k]);
                }
                for (size_t k = 0; k < tmp.layers[i].b.size(); ++k) {
                    tmp.layers[i].b[k] = static_cast<float>(static_cast<double>(snap0.layers[i].b[k]) + scale_eps * pd.ub[i][k]);
                }
            }
            return bank.atomic_load_from_host(tmp, true, true, cs, err);
        };

        // 4. Evaluate Exact FP64 Smooth-STE Real-35B-Weights Central Directional FD (L5 verify-fd-bundle format)
        std::ostringstream fd_js;
        fd_js << "{\n"
              << "  \"mode\": \"c3_cross_layer\",\n"
              << "  \"c3_submode\": \"" << json_escape(c3_submode) << "\",\n"
              << "  \"upstream_layer\": " << upstream_layer << ",\n"
              << "  \"downstream_layer\": " << downstream_layer << ",\n"
              << "  \"layer_start\": " << layer_start << ",\n"
              << "  \"ar_on\": true,\n"
              << "  \"tty\": " << rp_live.tile_type << ",\n"
              << "  \"head_keep\": 0,\n"
              << "  \"head_was_screened\": false,\n"
              << "  \"routed_parts_l2_norm\": " << fmt_f64(rp_live.routed_parts_l2_norm) << ",\n"
              << "  \"grad_live_vs_smooth_cosine\": " << fmt_f64(grad_live_vs_smooth_cos) << ",\n"
              << "  \"logit_live_vs_smooth_cosine\": " << fmt_f64(logit_live_vs_smooth_cos) << ",\n"
              << "  \"gradient_approximation_disclosure\": {\n"
              << "    \"derivative_kind\": \"T1_frozen_prefix_analytical_smooth_ste_over_real_35b_quantized_weights\",\n"
              << "    \"gradient_scope\": \"T1_frozen_prefix_analytical\",\n"
              << "    \"activation_rounding_ste\": true,\n"
              << "    \"discrete_moe_routing_held_fixed\": true,\n"
              << "    \"notes\": \"Real 35B frozen quantized weights (Q8_0, BF16, HC_FP8/HC8, MXFP8 type-46, i8p head_i8) evaluated in exact FP64 smooth-STE with exact T=1 frozen Verifier prefix state. Discrete top-K MoE router_ids are held fixed at forward selection; continuous softmax+renorm router weights, MXFP8 experts, Q8_0 projections, RMSNorm, HC, GDN recurrence, QSA self-KV, and head_i8 are differentiated analytically. Live quantized-activation (w8a8/q8_1) probes and monotonic descent are reported separately in c3_fd_probes_quant_act.json.\"\n"
              << "  },\n"
              << "  \"probes\": [\n";

        bool first_probe = true;
        double worst_rel_at_1e5 = 0.0;
        for (const auto& pd : dirs) {
            // Upload FP64 direction once per probe direction, then sweep all epsilons with ZERO bank mutations!
            for (size_t vi = 0; vi < bank.views().size(); ++vi) {
                if (cudaMemcpyAsync(dir_arena.d_ua[vi], pd.ua[vi].data(), pd.ua[vi].size() * sizeof(double), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                    cudaMemcpyAsync(dir_arena.d_ub[vi], pd.ub[vi].data(), pd.ub[vi].size() * sizeof(double), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                    basalt::log::error("basalt train-c23", "c3 H2D FP64 direction failed");
                    return 1;
                }
            }
            std::vector<SmoothStePerturbation> perts;
            perts.reserve(binding.train_slots.size());
            for (size_t si = 0; si < binding.train_slots.size(); ++si) {
                if (!binding.train_slots[si].active) continue;
                const auto& sm = slot_maps[si];
                perts.push_back({static_cast<int>(si), dir_arena.d_ua[sm.vi] + sm.a_off, dir_arena.d_ub[sm.vi] + sm.b_off, 0.0});
            }
            for (double eps : eps_list) {
                double lp = 0.0, lm = 0.0;
                std::vector<float> dummy_l;
                for (auto& p : perts) p.delta = +eps;
                if (!eval_smooth_ste_from_layer_start(tg, head_view, output_hc, layer_weights, tape, gdn_conv_ptrs,
                                                      binding.train_slots, sc, include_router_grad, include_routed,
                                                      nullptr, lp, dummy_l, cs, err, &perts)) {
                    basalt::log::error("basalt train-c23", "c3 smooth FD +eps failed: %s", err.c_str());
                    return 1;
                }
                for (auto& p : perts) p.delta = -eps;
                if (!eval_smooth_ste_from_layer_start(tg, head_view, output_hc, layer_weights, tape, gdn_conv_ptrs,
                                                      binding.train_slots, sc, include_router_grad, include_routed,
                                                      nullptr, lm, dummy_l, cs, err, &perts)) {
                    basalt::log::error("basalt train-c23", "c3 smooth FD -eps failed: %s", err.c_str());
                    return 1;
                }
                const double fd_c = (lp - lm) / (2.0 * eps);
                if (std::abs(eps - 1e-5) < 1e-10 && std::abs(fd_c) > 1e-8) {
                    worst_rel_at_1e5 = std::max(worst_rel_at_1e5, std::abs(pd.dot_smooth - fd_c) / std::abs(fd_c));
                }
                if (!first_probe) fd_js << ",\n";
                first_probe = false;
                fd_js << "    {\"direction\": \"" << json_escape(pd.label) << "\", "
                      << "\"block\": \"" << json_escape(pd.block) << "\", "
                      << "\"eps\": " << fmt_f64(eps) << ", "
                      << "\"loss_plus\": " << fmt_f64(lp) << ", "
                      << "\"loss_minus\": " << fmt_f64(lm) << ", "
                      << "\"dot_engine\": " << fmt_f64(pd.dot_smooth) << "}";
            }
        }
        fd_js << "\n  ]\n}\n";
        if (!write_text_file_atomic(out_dir + "/c3_fd_probes.json", fd_js.str(), err)) {
            basalt::log::error("basalt train-c23", "%s", err.c_str());
            return 1;
        }

        // 5. Evaluate LIVE quantized-activation Verifier FD + Empirical Finite-Step Descent
        //    (honestly exposing w8a8/q8_1 quantization granularity alongside smooth-STE fidelity!)
        const std::vector<double> quant_eps_list = {1e-2, 1e-3, 1e-4};
        std::ostringstream qjs;
        qjs << "{\n"
            << "  \"mode\": \"c3_cross_layer_live_quantized_act\",\n"
            << "  \"c3_submode\": \"" << json_escape(c3_submode) << "\",\n"
            << "  \"loss_live_base\": " << fmt_f64(loss_live) << ",\n"
            << "  \"loss_smooth_base\": " << fmt_f64(loss_smooth0) << ",\n"
            << "  \"grad_live_vs_smooth_cosine\": " << fmt_f64(grad_live_vs_smooth_cos) << ",\n"
            << "  \"logit_live_vs_smooth_cosine\": " << fmt_f64(logit_live_vs_smooth_cos) << ",\n"
            << "  \"activation_rounding_ste\": true,\n"
            << "  \"probes\": [\n";
        bool qfirst = true;
        auto eval_live_loss = [&](double& out_loss) -> bool {
            if (!pfx.restore(ss, g, cs, err)) return false;
            basalt::core::Verifier::TrainForwardRequest qreq;
            qreq.token = s.prompt_tokens[static_cast<size_t>(s.decision_pos)];
            qreq.pos = s.decision_pos;
            qreq.tape = &tape;
            qreq.host_legal_ids = s.legal_token_ids.data();
            qreq.num_legal = static_cast<int>(s.legal_token_ids.size());
            qreq.target_legal_idx = s.target_legal_idx;
            int32_t am = -1;
            if (!ver.run_eager_for_train(qreq, &am, err)) return false;
            std::vector<float> lg(s.legal_token_ids.size());
            if (cudaMemcpyAsync(lg.data(), tape.legal_logits(), lg.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) return false;
            out_loss = compute_legal_ce_f64(lg, s.target_legal_idx);
            return true;
        };

        // Run live quantized FD on global directions + first direction per block
        for (double eps : quant_eps_list) {
            for (size_t di = 0; di < dirs.size(); ++di) {
                const auto& pd = dirs[di];
                if (pd.block != "all" && pd.label.rfind("_0") != pd.label.size() - 2) continue;
                double lp = 0.0, lm = 0.0;
                if (!load_perturbed(pd, +eps) ||
                    !binding.sync_and_bind(bank, lora_dev, 1.0f, &view_enabled, cs, err) ||
                    !eval_live_loss(lp)) return 1;
                if (!load_perturbed(pd, -eps) ||
                    !binding.sync_and_bind(bank, lora_dev, 1.0f, &view_enabled, cs, err) ||
                    !eval_live_loss(lm)) return 1;
                if (!qfirst) qjs << ",\n";
                qfirst = false;
                qjs << "    {\"direction\": \"" << json_escape(pd.label) << "\", "
                    << "\"block\": \"" << json_escape(pd.block) << "\", "
                    << "\"eps\": " << fmt_f64(eps) << ", "
                    << "\"loss_plus\": " << fmt_f64(lp) << ", "
                    << "\"loss_minus\": " << fmt_f64(lm) << ", "
                    << "\"dot_engine\": " << fmt_f64(pd.dot_live) << "}";
            }
        }

        // Empirical finite-step descent along -g_live on live quantized Verifier
        double g_live_norm_sq = 0.0;
        for (float v : flat_glive) g_live_norm_sq += static_cast<double>(v) * v;
        const double g_live_norm = std::sqrt(g_live_norm_sq);
        const double descent_eta = g_live_norm > 1e-12 ? (5e-3 / g_live_norm) : 0.0;
        l4::LoraBankHostSnapshot snap_desc = snap0;
        for (size_t i = 0; i < snap_desc.layers.size(); ++i) {
            if (!view_enabled[i]) continue;
            for (size_t k = 0; k < snap_desc.layers[i].a.size(); ++k)
                snap_desc.layers[i].a[k] = static_cast<float>(snap0.layers[i].a[k] - descent_eta * ga_live[i][k]);
            for (size_t k = 0; k < snap_desc.layers[i].b.size(); ++k)
                snap_desc.layers[i].b[k] = static_cast<float>(snap0.layers[i].b[k] - descent_eta * gb_live[i][k]);
        }
        double loss_live_after_step = loss_live;
        if (!bank.atomic_load_from_host(snap_desc, true, true, cs, err) ||
            !binding.sync_and_bind(bank, lora_dev, 1.0f, &view_enabled, cs, err) ||
            !eval_live_loss(loss_live_after_step)) {
            basalt::log::error("basalt train-c23", "c3 live descent eval failed: %s", err.c_str());
            return 1;
        }
        // Restore theta0
        (void)bank.atomic_load_from_host(snap0, true, true, cs, err);

        qjs << "\n  ],\n"
            << "  \"empirical_live_descent\": {\n"
            << "    \"g_live_l2_norm\": " << fmt_f64(g_live_norm) << ",\n"
            << "    \"step_size_eta\": " << fmt_f64(descent_eta) << ",\n"
            << "    \"loss_before\": " << fmt_f64(loss_live) << ",\n"
            << "    \"loss_after\": " << fmt_f64(loss_live_after_step) << ",\n"
            << "    \"loss_decreased\": " << (loss_live_after_step < loss_live ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"per_layer_grad_stats\": [\n";
        for (size_t i = 0; i < bstats_live.layer_stats.size(); ++i) {
            const auto& ls = bstats_live.layer_stats[i];
            qjs << "    {\"layer\": " << ls.layer
                << ", \"dR_out_l2\": " << fmt_f64(ls.dR_out_l2)
                << ", \"dR_in_l2\": " << fmt_f64(ls.dR_in_l2)
                << ", \"dmixed_ffn_l2\": " << fmt_f64(ls.dmixed_ffn_l2)
                << ", \"dmixed_attn_l2\": " << fmt_f64(ls.dmixed_attn_l2) << "}"
                << (i + 1 < bstats_live.layer_stats.size() ? ",\n" : "\n");
        }
        qjs << "  ]\n}\n";
        if (!write_text_file_atomic(out_dir + "/c3_fd_probes_quant_act.json", qjs.str(), err)) {
            basalt::log::error("basalt train-c23", "%s", err.c_str());
            return 1;
        }

        basalt::log::info("basalt train-c23",
                          "C3 (%s) done: smooth_fd_worst_rel@1e-5=%.3e, live_vs_smooth_grad_cos=%.6f, "
                          "live_loss %.6f -> %.6f (decreased=%s), routed_l2=%.4f",
                          c3_submode.c_str(), worst_rel_at_1e5, grad_live_vs_smooth_cos,
                          loss_live, loss_live_after_step,
                          loss_live_after_step < loss_live ? "true" : "false",
                          rp_live.routed_parts_l2_norm);
        return 0;
    }

    // ========================================================================
    // MODE E: c4_stage0_native_ref (Read-Only Stage-0A Pre-Export vs C4 peft.cpp Parity)
    // ========================================================================
    if (mode == "c4_stage0_native_ref") {
        const uint64_t master_seed = static_cast<uint64_t>(cfg.get_i64("seed", 20261221));
        const uint64_t total_steps = static_cast<uint64_t>(cfg.get_i64("num_steps", 3));
        const int batch_size = static_cast<int>(cfg.get_i64("batch_size", 2));
        const std::string resume_ckpt_path = cfg.get_str("resume_ckpt_path", "");
        const std::string sealed_peft_dir = cfg.get_str("sealed_peft_dir", "");
        const bool prefix_uses_lora = cfg.get_bool("prefix_uses_lora", true);
        const bool include_routed = cfg.get_bool("include_routed_experts", true);
        const bool include_router_grad = cfg.get_bool("include_router_weight_grad", true);
        const int gdn_layer = static_cast<int>(cfg.get_i64("gdn_layer", 37));
        const std::string expected_base_sha =
            cfg.get_str("expected_base_model_sha256", cfg.get_str("base_model_sha256", l4::kExpectedBaseModelSha256));

        if (sealed_peft_dir.empty()) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref requires sealed_peft_dir");
            return 2;
        }
        if (gdn_layer < layer_start || gdn_layer >= tg.n_layers || tg.is_qsa(gdn_layer)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref: invalid GDN layer %d (layer_start=%d)", gdn_layer, layer_start);
            return 2;
        }

        l4::AdamWConfig opt_cfg;
        opt_cfg.lr = static_cast<float>(cfg.get_f64("lr", 1e-3));
        opt_cfg.beta1 = static_cast<float>(cfg.get_f64("beta1", 0.9));
        opt_cfg.beta2 = static_cast<float>(cfg.get_f64("beta2", 0.999));
        opt_cfg.eps = static_cast<float>(cfg.get_f64("eps", 1e-8));
        opt_cfg.weight_decay = static_cast<float>(cfg.get_f64("weight_decay", 0.01));
        opt_cfg.max_grad_norm = static_cast<float>(cfg.get_f64("max_grad_norm", 1.0));

        // 1. Reproduce exact R2 snapshot strictly in memory
        l4::LoraParamBank bank;
        l4::DeterministicRng rng = l4::DeterministicRng::from_seed(master_seed);
        uint64_t batch_cursor = 0;
        if (!resume_ckpt_path.empty()) {
            l4::LoadExpectation expect;
            expect.expected_base_model_sha256 = expected_base_sha;
            expect.expected_layers = descs;
            l4::CheckpointProvenance loaded_prov;
            l4::CheckpointIntegrityReport rep;
            const auto st = l4::load_checkpoint_into_bank(
                resume_ckpt_path, expect, bank, loaded_prov, opt_cfg, rng, batch_cursor, cs, &rep, err);
            if (st != l4::CheckpointStatus::OK) {
                basalt::log::error("basalt train-c23", "c4_stage0_native_ref resume failed (%s): %s",
                                   l4::checkpoint_status_name(st), err.c_str());
                return 1;
            }
        } else {
            if (!bank.init_fresh(descs, master_seed, true, cs, err)) {
                basalt::log::error("basalt train-c23", "c4_stage0_native_ref init_fresh failed: %s", err.c_str());
                return 1;
            }
        }

        LiveDeviceBinding binding;
        while (bank.step() < total_steps) {
            if (!bank.zero_grad(cs, err) ||
                !binding.sync_and_bind(bank, lora_dev, 1.0f, nullptr, cs, err)) {
                basalt::log::error("basalt train-c23", "c4_stage0_native_ref step setup failed: %s", err.c_str());
                return 1;
            }
            for (int bi = 0; bi < batch_size; ++bi) {
                const uint64_t sample_idx = static_cast<uint64_t>(batch_cursor % samples.size());
                const TrainSample& s = samples[static_cast<size_t>(sample_idx)];
                ++batch_cursor;
                if (!prefix_uses_lora && !lora_dev.bind_live_device_slots({}, err)) return 1;
                PrefixSnapshot pfx;
                if (!build_frozen_prefix(ver, ss, g, s.prompt_tokens, s.decision_pos, pfx, err)) {
                    basalt::log::error("basalt train-c23", "c4_stage0_native_ref train prefix failed: %s", err.c_str());
                    return 1;
                }
                if (!prefix_uses_lora && !binding.sync_and_bind(bank, lora_dev, 1.0f, nullptr, cs, err)) return 1;
                basalt::core::Verifier::TrainForwardRequest req;
                req.token = s.prompt_tokens[static_cast<size_t>(s.decision_pos)];
                req.pos = s.decision_pos;
                req.tape = &tape;
                req.host_legal_ids = s.legal_token_ids.data();
                req.num_legal = static_cast<int>(s.legal_token_ids.size());
                req.target_legal_idx = s.target_legal_idx;
                int32_t amax = -1;
                if (!ver.run_eager_for_train(req, &amax, err)) {
                    basalt::log::error("basalt train-c23", "c4_stage0_native_ref train forward failed: %s", err.c_str());
                    return 1;
                }
                BackwardConfig bcfg;
                bcfg.accumulate_grads = (bi > 0);
                bcfg.include_router_weight_grad = include_router_grad;
                bcfg.include_routed_experts = include_routed;
                bcfg.collect_telemetry = false;
                BackwardStats bstats;
                if (!backprop.backward(tg, head_view, output_hc, layer_weights, tape,
                                       binding.train_slots, ws, bcfg, bstats, cs, err)) {
                    basalt::log::error("basalt train-c23", "c4_stage0_native_ref train backward failed: %s", err.c_str());
                    return 1;
                }
            }
            if (batch_size > 1) {
                const float inv_bs = 1.0f / static_cast<float>(batch_size);
                if (launch_axpy_f32(bank.flat_grad_a(), bank.flat_grad_a(), inv_bs - 1.0f, bank.total_a_numel(), cs) != cudaSuccess ||
                    launch_axpy_f32(bank.flat_grad_b(), bank.flat_grad_b(), inv_bs - 1.0f, bank.total_b_numel(), cs) != cudaSuccess) {
                    basalt::log::error("basalt train-c23", "c4_stage0_native_ref grad average failed");
                    return 1;
                }
            }
            l4::AdamWStepStats opt_stats;
            if (!bank.step_adamw(opt_cfg, opt_stats, cs, err)) {
                basalt::log::error("basalt train-c23", "c4_stage0_native_ref AdamW failed: %s", err.c_str());
                return 1;
            }
        }

        // 2. Load sealed_peft_dir via C4's actual lora::load_peft(...) and fail-closed compare ALL tensors!
        l4::LoraBankHostSnapshot snap_repro;
        if (!bank.export_to_host(snap_repro, cs, err)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref export_to_host failed: %s", err.c_str());
            return 1;
        }
        basalt::models::qwen4exp::lora::Adapter peft_adapter;
        if (!basalt::models::qwen4exp::lora::load_peft(sealed_peft_dir, peft_adapter, err, 512u << 20, expected_base_sha)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref load_peft(%s) failed: %s",
                               sealed_peft_dir.c_str(), err.c_str());
            return 1;
        }

        using ProjKey = std::pair<int, int>;
        using LayerSnap = decltype(snap_repro.layers)::value_type;
        std::map<ProjKey, const LayerSnap*> repro_map;
        for (const auto& ly : snap_repro.layers) {
            repro_map[{ly.desc.layer_idx, static_cast<int>(ly.desc.proj_kind)}] = &ly;
        }
        std::map<ProjKey, const basalt::models::qwen4exp::lora::Projection*> peft_map;
        for (const auto& pr : peft_adapter.projections) {
            peft_map[{pr.layer, static_cast<int>(pr.target)}] = &pr;
        }

        auto hash_tensor_map_repro = [&]() -> std::string {
            l4::Sha256 hasher;
            for (const auto& [k, ly] : repro_map) {
                const int32_t meta[5] = {k.first, k.second, ly->desc.rank, ly->desc.in_dim, ly->desc.out_dim};
                hasher.update(meta, sizeof(meta));
                if (!ly->a.empty()) hasher.update(ly->a.data(), ly->a.size() * sizeof(float));
                if (!ly->b.empty()) hasher.update(ly->b.data(), ly->b.size() * sizeof(float));
            }
            const auto dig = hasher.finalize();
            return l4::Sha256::to_hex(dig.data());
        };
        auto hash_tensor_map_peft = [&]() -> std::string {
            l4::Sha256 hasher;
            for (const auto& [k, pr] : peft_map) {
                const int32_t meta[5] = {k.first, k.second, pr->rank, pr->in, pr->out};
                hasher.update(meta, sizeof(meta));
                if (!pr->a.empty()) hasher.update(pr->a.data(), pr->a.size() * sizeof(float));
                if (!pr->b.empty()) hasher.update(pr->b.data(), pr->b.size() * sizeof(float));
            }
            const auto dig = hasher.finalize();
            return l4::Sha256::to_hex(dig.data());
        };

        const std::string repro_payload_sha = hash_tensor_map_repro();
        const std::string sealed_payload_sha = hash_tensor_map_peft();

        bool all_tensors_bit_exact = (repro_map.size() == peft_map.size()) && (repro_payload_sha == sealed_payload_sha);
        if (all_tensors_bit_exact) {
            for (const auto& [k, ly] : repro_map) {
                const auto it = peft_map.find(k);
                if (it == peft_map.end()) { all_tensors_bit_exact = false; break; }
                const auto* pr = it->second;
                if (ly->a.size() != pr->a.size() || ly->b.size() != pr->b.size() ||
                    std::memcmp(ly->a.data(), pr->a.data(), ly->a.size() * sizeof(float)) != 0 ||
                    std::memcmp(ly->b.data(), pr->b.data(), ly->b.size() * sizeof(float)) != 0) {
                    all_tensors_bit_exact = false;
                    break;
                }
            }
        }

        const ProjKey gdn_key{gdn_layer, static_cast<int>(basalt::models::qwen4exp::lora::Target::GdnOut)};
        const auto rit_gdn = repro_map.find(gdn_key);
        const auto pit_gdn = peft_map.find(gdn_key);
        if (rit_gdn == repro_map.end() || pit_gdn == peft_map.end()) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref: missing L%d GdnOut in native or sealed PEFT", gdn_layer);
            return 1;
        }
        const auto& native_gdn_ly = *rit_gdn->second;
        const auto& peft_gdn_pr = *pit_gdn->second;
        const std::string native_gdn_a_sha = vec_sha256(native_gdn_ly.a);
        const std::string sealed_peft_gdn_a_sha = vec_sha256(peft_gdn_pr.a);
        const bool l37_gdn_a_bit_exact =
            (native_gdn_ly.a.size() == peft_gdn_pr.a.size()) &&
            (std::memcmp(native_gdn_ly.a.data(), peft_gdn_pr.a.data(), native_gdn_ly.a.size() * sizeof(float)) == 0);

        if (!all_tensors_bit_exact) {
            basalt::log::error("basalt train-c23",
                               "c4_stage0_native_ref FAIL-CLOSED: reproduced native bank tensors differ from sealed PEFT "
                               "(repro_sha=%s sealed_sha=%s l%d_gdn_A_exact=%s peft_gdn_order=%s)",
                               repro_payload_sha.c_str(), sealed_payload_sha.c_str(), gdn_layer,
                               l37_gdn_a_bit_exact ? "true" : "false",
                               peft_adapter.effective_gdn_channel_order.c_str());
            return 1;
        }

        // 3. Read-only forward passes on frozen samples[0] (--kv fp16, head_keep == 0):
        const TrainSample& s0 = samples[0];
        const int gdn_in_dim = tg.gdn_value_dim();
        const int gdn_out_dim = tg.n_embd;

        auto run_eval_pass = [&](std::vector<float>& full_logits,
                                 std::vector<float>& legal_logits,
                                 std::vector<float>& gdn_x,
                                 std::vector<float>& gdn_y) -> bool {
            basalt::core::Verifier::TrainForwardRequest req;
            req.token = s0.prompt_tokens[static_cast<size_t>(s0.decision_pos)];
            req.pos = s0.decision_pos;
            req.tape = &tape;
            req.host_legal_ids = s0.legal_token_ids.data();
            req.num_legal = static_cast<int>(s0.legal_token_ids.size());
            req.target_legal_idx = s0.target_legal_idx;
            int32_t amax = -1;
            if (!ver.run_eager_for_train(req, &amax, err)) return false;
            if (ver.head_was_screened() || ver.head_keep_setting() != 0) {
                err = "HARD INVARIANT VIOLATION: head was screened in c4_stage0_native_ref";
                return false;
            }
            full_logits.resize(static_cast<size_t>(n_vocab));
            if (!ver.copy_logits(0, full_logits.data())) {
                err = "copy_logits failed";
                return false;
            }
            legal_logits.resize(s0.legal_token_ids.size());
            gdn_x.resize(static_cast<size_t>(gdn_in_dim));
            gdn_y.resize(static_cast<size_t>(gdn_out_dim));
            const LayerTape* lt_gdn = tape.layer(gdn_layer);
            if (!lt_gdn || !lt_gdn->y_out || !lt_gdn->bo_attn) {
                err = "missing L37 GDN LayerTape buffers";
                return false;
            }
            if (cudaMemcpyAsync(legal_logits.data(), tape.legal_logits(), legal_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaMemcpyAsync(gdn_x.data(), lt_gdn->y_out, gdn_x.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaMemcpyAsync(gdn_y.data(), lt_gdn->bo_attn, gdn_y.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                err = "D2H copy failed in c4_stage0_native_ref";
                return false;
            }
            return true;
        };

        // Pass 3a: Adapter OFF end-to-end (true BASE full 248,320 logits)
        std::vector<float> base_full_logits, base_legal_logits, x_off_dummy, y_off_dummy;
        PrefixSnapshot pfx_off;
        if (!lora_dev.bind_live_device_slots({}, err) ||
            !build_frozen_prefix(ver, ss, g, s0.prompt_tokens, s0.decision_pos, pfx_off, err) ||
            !run_eval_pass(base_full_logits, base_legal_logits, x_off_dummy, y_off_dummy)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref BASE pass failed: %s", err.c_str());
            return 1;
        }

        // Pass 3b: Native-mounted LoraParamBank ON (scale=1.0) end-to-end (full 248,320 logits + L37 x & y_lora)
        std::vector<float> native_full_logits, native_legal_logits, native_gdn_x, native_gdn_y_lora;
        PrefixSnapshot pfx_on;
        if (!binding.sync_and_bind(bank, lora_dev, 1.0f, nullptr, cs, err)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref native bind failed: %s", err.c_str());
            return 1;
        }
        if (!prefix_uses_lora && !lora_dev.bind_live_device_slots({}, err)) return 1;
        if (!build_frozen_prefix(ver, ss, g, s0.prompt_tokens, s0.decision_pos, pfx_on, err)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref ON prefix failed: %s", err.c_str());
            return 1;
        }
        if (!prefix_uses_lora && !binding.sync_and_bind(bank, lora_dev, 1.0f, nullptr, cs, err)) return 1;
        if (!run_eval_pass(native_full_logits, native_legal_logits, native_gdn_x, native_gdn_y_lora)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref native ON pass failed: %s", err.c_str());
            return 1;
        }

        // Pass 3c: Same frozen prefix pfx_on with Adapter OFF at decision_pos -> exact same-x y_base for L37 GdnOut!
        std::vector<float> same_pfx_full_dummy, same_pfx_legal_dummy, gdn_x_base_same_pfx, native_gdn_y_base;
        if (!pfx_on.restore(ss, g, cs, err) ||
            !lora_dev.bind_live_device_slots({}, err) ||
            !run_eval_pass(same_pfx_full_dummy, same_pfx_legal_dummy, gdn_x_base_same_pfx, native_gdn_y_base)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref same-prefix y_base pass failed: %s", err.c_str());
            return 1;
        }

        double x_base_vs_lora_max_abs = 0.0;
        for (size_t i = 0; i < native_gdn_x.size(); ++i) {
            x_base_vs_lora_max_abs = std::max(x_base_vs_lora_max_abs,
                std::abs(static_cast<double>(native_gdn_x[i]) - static_cast<double>(gdn_x_base_same_pfx[i])));
        }

        std::vector<float> native_gdn_delta(static_cast<size_t>(gdn_out_dim), 0.0f);
        for (size_t j = 0; j < static_cast<size_t>(gdn_out_dim); ++j) {
            native_gdn_delta[j] = native_gdn_y_lora[j] - native_gdn_y_base[j];
        }

        // 4. Compute EXACT C4 peft.cpp-reloaded L37 GdnOut delta & y_lora on that EXACT SAME x!
        const int r_peft = peft_gdn_pr.rank;
        const double sc_peft = static_cast<double>(peft_gdn_pr.scale);
        std::vector<double> z_peft(static_cast<size_t>(r_peft), 0.0);
        for (int r = 0; r < r_peft; ++r) {
            double dot = 0.0;
            const float* a_row = peft_gdn_pr.a.data() + static_cast<size_t>(r) * static_cast<size_t>(gdn_in_dim);
            for (int i = 0; i < gdn_in_dim; ++i) {
                dot += static_cast<double>(a_row[i]) * static_cast<double>(native_gdn_x[static_cast<size_t>(i)]);
            }
            z_peft[static_cast<size_t>(r)] = dot;
        }
        std::vector<float> c4_peft_gdn_delta(static_cast<size_t>(gdn_out_dim), 0.0f);
        std::vector<float> c4_peft_gdn_y_lora(static_cast<size_t>(gdn_out_dim), 0.0f);
        double l37_delta_max_abs = 0.0;
        double l37_y_lora_max_abs = 0.0;
        for (int j = 0; j < gdn_out_dim; ++j) {
            double sum = 0.0;
            const float* b_row = peft_gdn_pr.b.data() + static_cast<size_t>(j) * static_cast<size_t>(r_peft);
            for (int r = 0; r < r_peft; ++r) {
                sum += static_cast<double>(b_row[r]) * z_peft[static_cast<size_t>(r)];
            }
            const float d_val = static_cast<float>(sc_peft * sum);
            const float y_val = native_gdn_y_base[static_cast<size_t>(j)] + d_val;
            c4_peft_gdn_delta[static_cast<size_t>(j)] = d_val;
            c4_peft_gdn_y_lora[static_cast<size_t>(j)] = y_val;
            l37_delta_max_abs = std::max(l37_delta_max_abs,
                std::abs(static_cast<double>(d_val) - static_cast<double>(native_gdn_delta[static_cast<size_t>(j)])));
            l37_y_lora_max_abs = std::max(l37_y_lora_max_abs,
                std::abs(static_cast<double>(y_val) - static_cast<double>(native_gdn_y_lora[static_cast<size_t>(j)])));
        }

        // Write all Stage-0A .npy artifacts + stage0_native_ref_meta.json into isolated out_dir
        if (!write_npy_f32(out_dir + "/native_base_full_logits_248320.npy", base_full_logits.data(), {static_cast<size_t>(n_vocab)}, err) ||
            !write_npy_f32(out_dir + "/native_full_logits_248320.npy", native_full_logits.data(), {static_cast<size_t>(n_vocab)}, err) ||
            !write_npy_f32(out_dir + "/native_legal_logits.npy", native_legal_logits.data(), {native_legal_logits.size()}, err) ||
            !write_npy_f32(out_dir + "/native_l37_gdn_out_x.npy", native_gdn_x.data(), {static_cast<size_t>(gdn_in_dim)}, err) ||
            !write_npy_f32(out_dir + "/native_l37_gdn_out_y_base.npy", native_gdn_y_base.data(), {static_cast<size_t>(gdn_out_dim)}, err) ||
            !write_npy_f32(out_dir + "/native_l37_gdn_out_y_lora.npy", native_gdn_y_lora.data(), {static_cast<size_t>(gdn_out_dim)}, err) ||
            !write_npy_f32(out_dir + "/native_l37_gdn_out_delta.npy", native_gdn_delta.data(), {static_cast<size_t>(gdn_out_dim)}, err) ||
            !write_npy_f32(out_dir + "/c4_peft_l37_gdn_out_y_lora.npy", c4_peft_gdn_y_lora.data(), {static_cast<size_t>(gdn_out_dim)}, err) ||
            !write_npy_f32(out_dir + "/c4_peft_l37_gdn_out_delta.npy", c4_peft_gdn_delta.data(), {static_cast<size_t>(gdn_out_dim)}, err)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref write npy failed: %s", err.c_str());
            return 1;
        }

        std::ostringstream mj;
        mj << "{\n"
           << "  \"mode\": \"c4_stage0_native_ref\",\n"
           << "  \"pid\": " << current_os_pid() << ",\n"
           << "  \"reproduced_matches_sealed_peft_tensors_bit_exact\": " << (all_tensors_bit_exact ? "true" : "false") << ",\n"
           << "  \"reproduced_tensor_payload_sha256\": \"" << repro_payload_sha << "\",\n"
           << "  \"sealed_peft_tensor_payload_sha256\": \"" << sealed_payload_sha << "\",\n"
           << "  \"native_l37_gdn_out_A_sha256\": \"" << native_gdn_a_sha << "\",\n"
           << "  \"sealed_peft_l37_gdn_out_A_sha256\": \"" << sealed_peft_gdn_a_sha << "\",\n"
           << "  \"peft_effective_gdn_channel_order\": \"" << json_escape(peft_adapter.effective_gdn_channel_order) << "\",\n"
           << "  \"peft_training_origin\": \"" << json_escape(peft_adapter.training_origin) << "\",\n"
           << "  \"peft_content_sha256\": \"" << json_escape(peft_adapter.content_sha256) << "\",\n"
           << "  \"peft_published_generation_id\": " << peft_adapter.published_generation_id << ",\n"
           << "  \"l37_gdn_out_A_bit_exact\": " << (l37_gdn_a_bit_exact ? "true" : "false") << ",\n"
           << "  \"l37_gdn_out_delta_max_abs\": " << fmt_f64(l37_delta_max_abs) << ",\n"
           << "  \"l37_gdn_out_y_lora_max_abs\": " << fmt_f64(l37_y_lora_max_abs) << ",\n"
           << "  \"l37_gdn_out_x_base_vs_lora_max_abs\": " << fmt_f64(x_base_vs_lora_max_abs) << ",\n"
           << "  \"native_full_logits_dim\": " << n_vocab << ",\n"
           << "  \"l37_gdn_out_dim\": " << gdn_out_dim << ",\n"
           << "  \"l37_gdn_in_dim\": " << gdn_in_dim << ",\n"
           << "  \"sample0_example_id\": \"" << json_escape(s0.example_id) << "\",\n"
           << "  \"sample0_decision_pos\": " << s0.decision_pos << ",\n"
           << "  \"sample0_prompt_tokens\": [";
        for (size_t i = 0; i < s0.prompt_tokens.size(); ++i) mj << (i ? ", " : "") << s0.prompt_tokens[i];
        mj << "],\n  \"sample0_legal_token_ids\": [";
        for (size_t i = 0; i < s0.legal_token_ids.size(); ++i) mj << (i ? ", " : "") << s0.legal_token_ids[i];
        mj << "]\n}\n";
        if (!write_text_file_atomic(out_dir + "/stage0_native_ref_meta.json", mj.str(), err)) {
            basalt::log::error("basalt train-c23", "c4_stage0_native_ref write meta failed: %s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt train-c23",
                          "Stage-0A native ref DONE: tensors_exact=%s gdn_order=%s l%d_gdn_A_exact=%s "
                          "l%d_delta_max_abs=%.3e l%d_y_max_abs=%.3e",
                          all_tensors_bit_exact ? "true" : "false",
                          peft_adapter.effective_gdn_channel_order.c_str(),
                          gdn_layer, l37_gdn_a_bit_exact ? "true" : "false",
                          gdn_layer, l37_delta_max_abs, gdn_layer, l37_y_lora_max_abs);
        return 0;
    }

    basalt::log::error("basalt train-c23", "unknown mode: %s", mode.c_str());
    return 2;
}

}  // namespace basalt::models::qwen4exp::train
