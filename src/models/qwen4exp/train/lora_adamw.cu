#include "lora_adamw.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace basalt::models::qwen4exp::lora::train {

namespace {

constexpr int kReduceBlockThreads = 256;
constexpr int kAdamWBlockThreads  = 256;
constexpr size_t kMaxReduceBlocks = 4096;  // Fixed upper bound for two-stage deterministic tree reduction.

inline bool cuda_ok(cudaError_t status, const char* op, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("L4 AdamW CUDA ") + op + ": " + cudaGetErrorString(status);
    return false;
}

inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

inline uint64_t derive_layer_seed(uint64_t master_seed, int32_t layer_idx, ProjKind kind) {
    uint64_t mix = master_seed ^ 0x9E3779B97F4A7C15ULL;
    mix ^= (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) + 1ULL) * 0xBF58476D1CE4E5B9ULL;
    mix ^= (static_cast<uint64_t>(static_cast<uint32_t>(kind)) + 1ULL) * 0x94D049BB133111EBULL;
    return DeterministicRng::splitmix64(mix);
}

inline bool desc_less(const LayerTargetDesc& x, const LayerTargetDesc& y) {
    if (x.layer_idx != y.layer_idx) return x.layer_idx < y.layer_idx;
    return static_cast<uint32_t>(x.proj_kind) < static_cast<uint32_t>(y.proj_kind);
}

// Stage 1: Deterministic per-block sum-of-squares + non-finite detection (ZERO atomics).
__global__ void grad_norm_stage1_kernel(const float* __restrict__ data,
                                        size_t n,
                                        double* __restrict__ partial_sq,
                                        uint32_t* __restrict__ partial_nonfinite) {
    __shared__ double   s_sq[kReduceBlockThreads];
    __shared__ uint32_t s_nf[kReduceBlockThreads];

    const size_t tid    = static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx          = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + tid;

    double   local_sq = 0.0;
    uint32_t local_nf = 0u;
    for (; idx < n; idx += stride) {
        const float g = data[idx];
        if (!isfinite(g)) {
            local_nf += 1u;
        } else {
            const double gd = static_cast<double>(g);
            local_sq += gd * gd;
        }
    }

    s_sq[tid] = local_sq;
    s_nf[tid] = local_nf;
    __syncthreads();

    for (unsigned int offset = kReduceBlockThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sq[tid] += s_sq[tid + offset];
            s_nf[tid] += s_nf[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sq[blockIdx.x]        = s_sq[0];
        partial_nonfinite[blockIdx.x] = s_nf[0];
    }
}

// Stage 2: Single-block deterministic tree reduction across fixed block partials.
__global__ void grad_norm_stage2_kernel(const double* __restrict__ partial_sq_a,
                                        size_t blocks_a,
                                        const double* __restrict__ partial_sq_b,
                                        size_t blocks_b,
                                        const uint32_t* __restrict__ partial_nf_a,
                                        const uint32_t* __restrict__ partial_nf_b,
                                        float max_grad_norm,
                                        double* __restrict__ out_stats,
                                        uint32_t* __restrict__ out_nonfinite) {
    __shared__ double   s_a[kReduceBlockThreads];
    __shared__ double   s_b[kReduceBlockThreads];
    __shared__ uint32_t s_nf[kReduceBlockThreads];

    const size_t tid = static_cast<size_t>(threadIdx.x);

    double   acc_a = 0.0;
    double   acc_b = 0.0;
    uint32_t acc_nf = 0u;

    for (size_t i = tid; i < blocks_a; i += kReduceBlockThreads) {
        acc_a += partial_sq_a[i];
        acc_nf += partial_nf_a[i];
    }
    for (size_t i = tid; i < blocks_b; i += kReduceBlockThreads) {
        acc_b += partial_sq_b[i];
        acc_nf += partial_nf_b[i];
    }

    s_a[tid]  = acc_a;
    s_b[tid]  = acc_b;
    s_nf[tid] = acc_nf;
    __syncthreads();

    for (unsigned int offset = kReduceBlockThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_a[tid]  += s_a[tid + offset];
            s_b[tid]  += s_b[tid + offset];
            s_nf[tid] += s_nf[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const double sum_a = s_a[0];
        const double sum_b = s_b[0];
        const double total_norm = sqrt(sum_a + sum_b);
        double clip_scale = 1.0;
        if (max_grad_norm > 0.0f && total_norm > static_cast<double>(max_grad_norm)) {
            clip_scale = static_cast<double>(max_grad_norm) / total_norm;
        }
        out_stats[0]     = sum_a;
        out_stats[1]     = sum_b;
        out_stats[2]     = clip_scale;
        out_nonfinite[0] = s_nf[0];
    }
}

// Exact FP32 decoupled AdamW update kernel (strictly IEEE-754 FP32; no fast-math approximations).
__global__ void adamw_update_fp32_kernel(float* __restrict__ param,
                                         const float* __restrict__ grad,
                                         float* __restrict__ m_buf,
                                         float* __restrict__ v_buf,
                                         size_t n,
                                         float lr,
                                         float beta1,
                                         float beta2,
                                         float eps,
                                         float weight_decay,
                                         float inv_bc1,
                                         float inv_bc2,
                                         float clip_scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= n) return;

    const float g = grad[idx] * clip_scale;

    float m = m_buf[idx];
    float v = v_buf[idx];

    m = beta1 * m + (1.0f - beta1) * g;
    v = beta2 * v + (1.0f - beta2) * (g * g);

    m_buf[idx] = m;
    v_buf[idx] = v;

    float w = param[idx];
    if (weight_decay != 0.0f) {
        w = w * (1.0f - lr * weight_decay);
    }

    const float m_hat = m * inv_bc1;
    const float v_hat = v * inv_bc2;
    const float denom = sqrtf(v_hat) + eps;
    w = w - lr * (m_hat / denom);

    param[idx] = w;
}

size_t choose_reduce_blocks(size_t n) {
    if (n == 0) return 1;
    const size_t raw = (n + kReduceBlockThreads - 1) / kReduceBlockThreads;
    return std::min<size_t>(raw, kMaxReduceBlocks);
}

}  // namespace

const char* proj_kind_module_name(ProjKind kind) {
    switch (kind) {
        case ProjKind::Q:          return "self_attn.q_proj";
        case ProjKind::K:          return "self_attn.k_proj";
        case ProjKind::V:          return "self_attn.v_proj";
        case ProjKind::O:          return "self_attn.o_proj";
        case ProjKind::GdnOut:     return "linear_attn.out_proj";
        case ProjKind::SharedDown: return "mlp.shared_expert.down_proj";
        case ProjKind::ExpertDown: return "mlp.experts.down_proj";
    }
    return "unknown";
}

bool qwen4_a3b_expected_dims(int32_t layer_idx,
                             ProjKind kind,
                             int32_t& out_in_dim,
                             int32_t& out_out_dim,
                             int32_t& out_num_experts,
                             std::string& err) {
    if (layer_idx < 0 || layer_idx >= kQwen4A3bLayers) {
        err = "layer_idx " + std::to_string(layer_idx) + " out of Qwen4-35B-A3B range [0, 39]";
        return false;
    }
    const bool is_qsa = (layer_idx % kQwen4A3bInterval) == (kQwen4A3bInterval - 1);
    out_num_experts   = 1;
    switch (kind) {
        case ProjKind::Q:
            if (!is_qsa) {
                err = "self_attn.q_proj is invalid on GDN layer " + std::to_string(layer_idx);
                return false;
            }
            out_in_dim  = kQwen4A3bEmbd;
            out_out_dim = 2 * kQwen4A3bValue;
            return true;
        case ProjKind::K:
            if (!is_qsa) {
                err = "self_attn.k_proj is invalid on GDN layer " + std::to_string(layer_idx);
                return false;
            }
            out_in_dim  = kQwen4A3bEmbd;
            out_out_dim = kQwen4A3bKv;
            return true;
        case ProjKind::V:
            if (!is_qsa) {
                err = "self_attn.v_proj is invalid on GDN layer " + std::to_string(layer_idx);
                return false;
            }
            out_in_dim  = kQwen4A3bEmbd;
            out_out_dim = kQwen4A3bKv;
            return true;
        case ProjKind::O:
            if (!is_qsa) {
                err = "self_attn.o_proj is invalid on GDN layer " + std::to_string(layer_idx);
                return false;
            }
            out_in_dim  = kQwen4A3bValue;
            out_out_dim = kQwen4A3bEmbd;
            return true;
        case ProjKind::GdnOut:
            if (is_qsa) {
                err = "linear_attn.out_proj is invalid on QSA layer " + std::to_string(layer_idx);
                return false;
            }
            out_in_dim  = kQwen4A3bValue;
            out_out_dim = kQwen4A3bEmbd;
            return true;
        case ProjKind::SharedDown:
            out_in_dim  = kQwen4A3bFf;
            out_out_dim = kQwen4A3bEmbd;
            return true;
        case ProjKind::ExpertDown:
            out_in_dim      = kQwen4A3bFf;
            out_out_dim     = kQwen4A3bEmbd;
            out_num_experts = kQwen4A3bExperts;
            return true;
    }
    err = "unknown ProjKind value " + std::to_string(static_cast<uint32_t>(kind));
    return false;
}

// ---------------- DeterministicRng (SplitMix64 + xoshiro256**) ----------------

uint64_t DeterministicRng::splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

DeterministicRng::DeterministicRng() : state_{} {
    uint64_t x = 3407ULL;
    for (int i = 0; i < 4; ++i) {
        state_[i] = splitmix64(x);
    }
}

DeterministicRng DeterministicRng::from_seed(uint64_t seed) {
    std::array<uint64_t, 4> st{};
    uint64_t x = seed;
    for (int i = 0; i < 4; ++i) {
        st[i] = splitmix64(x);
    }
    if ((st[0] | st[1] | st[2] | st[3]) == 0ULL) {
        st[0] = 0x9E3779B97F4A7C15ULL;
    }
    return DeterministicRng(st);
}

uint64_t DeterministicRng::next_u64() {
    const uint64_t result = rotl64(state_[1] * 5ULL, 7) * 9ULL;
    const uint64_t t      = state_[1] << 17;

    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl64(state_[3], 45);

    return result;
}

double DeterministicRng::next_uniform01() {
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;  // 2^-53
    return static_cast<double>(next_u64() >> 11) * kInv2Pow53;
}

float DeterministicRng::next_uniform_f32(float lo, float hi) {
    const double u = next_uniform01();
    const double v = static_cast<double>(lo) + u * (static_cast<double>(hi) - static_cast<double>(lo));
    return static_cast<float>(v);
}

uint64_t DeterministicRng::next_bounded(uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    const uint64_t threshold = (0ULL - bound) % bound;
    for (;;) {
        const uint64_t r = next_u64();
        if (r >= threshold) return r % bound;
    }
}

void DeterministicRng::shuffle_indices(std::vector<uint64_t>& indices) {
    if (indices.size() <= 1) return;
    for (size_t i = indices.size() - 1; i > 0; --i) {
        const size_t j = static_cast<size_t>(next_bounded(static_cast<uint64_t>(i + 1)));
        std::swap(indices[i], indices[j]);
    }
}

std::array<uint8_t, DeterministicRng::kStateBytes> DeterministicRng::serialize_bytes() const {
    std::array<uint8_t, kStateBytes> out{};
    for (size_t w = 0; w < 4; ++w) {
        const uint64_t v = state_[w];
        for (size_t b = 0; b < 8; ++b) {
            out[w * 8 + b] = static_cast<uint8_t>((v >> (b * 8)) & 0xFFULL);
        }
    }
    return out;
}

bool DeterministicRng::deserialize_bytes(const uint8_t bytes[kStateBytes],
                                         DeterministicRng& out,
                                         std::string& err) {
    std::array<uint64_t, 4> st{};
    for (size_t w = 0; w < 4; ++w) {
        uint64_t v = 0;
        for (size_t b = 0; b < 8; ++b) {
            v |= (static_cast<uint64_t>(bytes[w * 8 + b]) << (b * 8));
        }
        st[w] = v;
    }
    if ((st[0] | st[1] | st[2] | st[3]) == 0ULL) {
        err = "invalid all-zero xoshiro256** RNG state";
        return false;
    }
    out.state_ = st;
    return true;
}

// ---------------- Validation & Kaiming Initialization ----------------

bool validate_layer_descs(const std::vector<LayerTargetDesc>& descs,
                          bool check_qwen4_a3b,
                          std::string& err) {
    if (descs.empty()) {
        err = "LoRA descriptor list is empty";
        return false;
    }
    std::set<std::pair<int32_t, uint32_t>> seen;
    for (const auto& d : descs) {
        if (static_cast<uint32_t>(d.proj_kind) > static_cast<uint32_t>(ProjKind::ExpertDown)) {
            err = "invalid ProjKind enum value";
            return false;
        }
        if (d.in_dim <= 0 || d.out_dim <= 0) {
            err = "LoRA projection dimensions must be positive";
            return false;
        }
        if (d.rank < 1 || d.rank > kMaxLoraRank) {
            err = "LoRA rank " + std::to_string(d.rank) + " out of valid range [1, 128]";
            return false;
        }
        if (!std::isfinite(d.alpha) || d.alpha <= 0.0f) {
            err = "LoRA alpha must be finite and positive";
            return false;
        }
        if (d.num_experts <= 0) {
            err = "LoRA num_experts must be positive";
            return false;
        }
        if (check_qwen4_a3b) {
            int32_t exp_in = 0, exp_out = 0, exp_experts = 1;
            if (!qwen4_a3b_expected_dims(d.layer_idx, d.proj_kind, exp_in, exp_out, exp_experts, err)) {
                return false;
            }
            if (d.in_dim != exp_in || d.out_dim != exp_out || d.num_experts != exp_experts) {
                err = "Qwen4-35B-A3B dimension mismatch on layer " + std::to_string(d.layer_idx) +
                      " " + proj_kind_module_name(d.proj_kind) + ": got (" +
                      std::to_string(d.in_dim) + "," + std::to_string(d.out_dim) + ",exp=" +
                      std::to_string(d.num_experts) + "), expected (" +
                      std::to_string(exp_in) + "," + std::to_string(exp_out) + ",exp=" +
                      std::to_string(exp_experts) + ")";
                return false;
            }
        }
        if (!seen.emplace(d.layer_idx, static_cast<uint32_t>(d.proj_kind)).second) {
            err = "duplicate LoRA projection (layer=" + std::to_string(d.layer_idx) +
                  ", proj=" + proj_kind_module_name(d.proj_kind) + ")";
            return false;
        }
    }
    return true;
}

bool validate_adamw_config(const AdamWConfig& cfg, std::string& err) {
    if (!std::isfinite(cfg.lr) || cfg.lr <= 0.0f) {
        err = "AdamW lr must be finite and > 0";
        return false;
    }
    if (!std::isfinite(cfg.beta1) || cfg.beta1 < 0.0f || cfg.beta1 >= 1.0f) {
        err = "AdamW beta1 must be in [0, 1)";
        return false;
    }
    if (!std::isfinite(cfg.beta2) || cfg.beta2 < 0.0f || cfg.beta2 >= 1.0f) {
        err = "AdamW beta2 must be in [0, 1)";
        return false;
    }
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f) {
        err = "AdamW eps must be finite and > 0";
        return false;
    }
    if (!std::isfinite(cfg.weight_decay) || cfg.weight_decay < 0.0f) {
        err = "AdamW weight_decay must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(cfg.max_grad_norm)) {
        err = "AdamW max_grad_norm must be finite";
        return false;
    }
    return true;
}

size_t LoraBankHostSnapshot::total_a_numel() const {
    size_t n = 0;
    for (const auto& l : layers) n += l.desc.a_numel();
    return n;
}

size_t LoraBankHostSnapshot::total_b_numel() const {
    size_t n = 0;
    for (const auto& l : layers) n += l.desc.b_numel();
    return n;
}

bool validate_host_snapshot(const LoraBankHostSnapshot& snap, bool check_qwen4_a3b, std::string& err) {
    std::vector<LayerTargetDesc> descs;
    descs.reserve(snap.layers.size());
    for (const auto& l : snap.layers) descs.push_back(l.desc);
    if (!validate_layer_descs(descs, check_qwen4_a3b, err)) return false;

    for (size_t i = 0; i < snap.layers.size(); ++i) {
        const auto& l = snap.layers[i];
        const size_t na = l.desc.a_numel();
        const size_t nb = l.desc.b_numel();
        if (l.a.size() != na || l.b.size() != nb) {
            err = "layer " + std::to_string(i) + " A/B element count mismatch";
            return false;
        }
        for (float x : l.a) {
            if (!std::isfinite(x)) { err = "non-finite value in LoRA A"; return false; }
        }
        for (float x : l.b) {
            if (!std::isfinite(x)) { err = "non-finite value in LoRA B"; return false; }
        }
        if (snap.has_moments) {
            if (l.m_a.size() != na || l.v_a.size() != na || l.m_b.size() != nb || l.v_b.size() != nb) {
                err = "layer " + std::to_string(i) + " AdamW moment size mismatch";
                return false;
            }
            for (float x : l.m_a) {
                if (!std::isfinite(x)) { err = "non-finite value in m_A"; return false; }
            }
            for (float x : l.v_a) {
                if (!std::isfinite(x) || x < 0.0f) { err = "invalid value in v_A"; return false; }
            }
            for (float x : l.m_b) {
                if (!std::isfinite(x)) { err = "non-finite value in m_B"; return false; }
            }
            for (float x : l.v_b) {
                if (!std::isfinite(x) || x < 0.0f) { err = "invalid value in v_B"; return false; }
            }
        }
    }
    return true;
}

bool init_layer_kaiming_zero_b(const LayerTargetDesc& desc, LoraLayerHostState& out, std::string& err) {
    if (desc.in_dim <= 0 || desc.out_dim <= 0 || desc.rank < 1 || desc.rank > kMaxLoraRank || desc.num_experts <= 0) {
        err = "invalid LayerTargetDesc for Kaiming initialization";
        return false;
    }
    out.desc = desc;
    const size_t na = desc.a_numel();
    const size_t nb = desc.b_numel();
    out.a.resize(na);
    out.b.assign(nb, 0.0f);    // Exact IEEE-754 +0.0f so Step 1 has dA == 0 and delta == 0.
    out.m_a.assign(na, 0.0f);
    out.v_a.assign(na, 0.0f);
    out.m_b.assign(nb, 0.0f);
    out.v_b.assign(nb, 0.0f);

    // PyTorch / PEFT kaiming_uniform_(A, a=sqrt(5)): bound = 1 / sqrt(fan_in) where fan_in = in_dim.
    const double bound = 1.0 / std::sqrt(static_cast<double>(desc.in_dim));
    const float lo = static_cast<float>(-bound);
    const float hi = static_cast<float>(bound);

    DeterministicRng rng = DeterministicRng::from_seed(desc.init_seed);
    for (size_t i = 0; i < na; ++i) {
        out.a[i] = rng.next_uniform_f32(lo, hi);
    }
    return true;
}

// ---------------- LoraParamBank ----------------

LoraParamBank::~LoraParamBank() {
    release();
}

LoraParamBank::LoraParamBank(LoraParamBank&& other) noexcept {
    swap(other);
}

LoraParamBank& LoraParamBank::operator=(LoraParamBank&& other) noexcept {
    if (this != &other) {
        release();
        swap(other);
    }
    return *this;
}

void LoraParamBank::swap(LoraParamBank& other) noexcept {
    std::swap(initialized_, other.initialized_);
    std::swap(device_id_, other.device_id_);
    std::swap(step_, other.step_);
    std::swap(total_a_numel_, other.total_a_numel_);
    std::swap(total_b_numel_, other.total_b_numel_);
    std::swap(views_, other.views_);
    std::swap(d_a_, other.d_a_);
    std::swap(d_b_, other.d_b_);
    std::swap(d_grad_a_, other.d_grad_a_);
    std::swap(d_grad_b_, other.d_grad_b_);
    std::swap(d_m_a_, other.d_m_a_);
    std::swap(d_v_a_, other.d_v_a_);
    std::swap(d_m_b_, other.d_m_b_);
    std::swap(d_v_b_, other.d_v_b_);
    std::swap(reduce_capacity_blocks_, other.reduce_capacity_blocks_);
    std::swap(d_partial_sq_a_, other.d_partial_sq_a_);
    std::swap(d_partial_sq_b_, other.d_partial_sq_b_);
    std::swap(d_partial_nonfinite_, other.d_partial_nonfinite_);
    std::swap(d_reduced_stats_, other.d_reduced_stats_);
    std::swap(d_reduced_nonfinite_, other.d_reduced_nonfinite_);
}

void LoraParamBank::release() {
    auto free_ptr = [](auto*& ptr) {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    };
    free_ptr(d_a_);
    free_ptr(d_b_);
    free_ptr(d_grad_a_);
    free_ptr(d_grad_b_);
    free_ptr(d_m_a_);
    free_ptr(d_v_a_);
    free_ptr(d_m_b_);
    free_ptr(d_v_b_);
    free_ptr(d_partial_sq_a_);
    free_ptr(d_partial_sq_b_);
    free_ptr(d_partial_nonfinite_);
    free_ptr(d_reduced_stats_);
    free_ptr(d_reduced_nonfinite_);

    views_.clear();
    initialized_            = false;
    device_id_              = -1;
    step_                   = 0;
    total_a_numel_          = 0;
    total_b_numel_          = 0;
    reduce_capacity_blocks_ = 0;
}

bool LoraParamBank::allocate_arenas(const std::vector<LayerTargetDesc>& sorted_descs, std::string& err) {
    release();

    int dev = -1;
    if (!cuda_ok(cudaGetDevice(&dev), "cudaGetDevice", err)) return false;

    size_t tot_a = 0, tot_b = 0;
    for (const auto& d : sorted_descs) {
        tot_a += d.a_numel();
        tot_b += d.b_numel();
    }
    if (tot_a == 0 || tot_b == 0) {
        err = "zero parameter count in LoRA bank";
        return false;
    }

    const size_t bytes_a = tot_a * sizeof(float);
    const size_t bytes_b = tot_b * sizeof(float);
    const size_t blocks_a = choose_reduce_blocks(tot_a);
    const size_t blocks_b = choose_reduce_blocks(tot_b);
    const size_t max_blk  = std::max(blocks_a, blocks_b);

    auto fail = [&]() {
        release();
        return false;
    };

    if (!cuda_ok(cudaMalloc(&d_a_, bytes_a), "malloc d_a", err) ||
        !cuda_ok(cudaMalloc(&d_b_, bytes_b), "malloc d_b", err) ||
        !cuda_ok(cudaMalloc(&d_grad_a_, bytes_a), "malloc d_grad_a", err) ||
        !cuda_ok(cudaMalloc(&d_grad_b_, bytes_b), "malloc d_grad_b", err) ||
        !cuda_ok(cudaMalloc(&d_m_a_, bytes_a), "malloc d_m_a", err) ||
        !cuda_ok(cudaMalloc(&d_v_a_, bytes_a), "malloc d_v_a", err) ||
        !cuda_ok(cudaMalloc(&d_m_b_, bytes_b), "malloc d_m_b", err) ||
        !cuda_ok(cudaMalloc(&d_v_b_, bytes_b), "malloc d_v_b", err) ||
        !cuda_ok(cudaMalloc(&d_partial_sq_a_, max_blk * sizeof(double)), "malloc partial_sq_a", err) ||
        !cuda_ok(cudaMalloc(&d_partial_sq_b_, max_blk * sizeof(double)), "malloc partial_sq_b", err) ||
        !cuda_ok(cudaMalloc(&d_partial_nonfinite_, 2 * max_blk * sizeof(uint32_t)), "malloc partial_nf", err) ||
        !cuda_ok(cudaMalloc(&d_reduced_stats_, 3 * sizeof(double)), "malloc reduced_stats", err) ||
        !cuda_ok(cudaMalloc(&d_reduced_nonfinite_, sizeof(uint32_t)), "malloc reduced_nf", err)) {
        return fail();
    }

    if (!cuda_ok(cudaMemset(d_grad_a_, 0, bytes_a), "memset d_grad_a", err) ||
        !cuda_ok(cudaMemset(d_grad_b_, 0, bytes_b), "memset d_grad_b", err) ||
        !cuda_ok(cudaMemset(d_m_a_, 0, bytes_a), "memset d_m_a", err) ||
        !cuda_ok(cudaMemset(d_v_a_, 0, bytes_a), "memset d_v_a", err) ||
        !cuda_ok(cudaMemset(d_m_b_, 0, bytes_b), "memset d_m_b", err) ||
        !cuda_ok(cudaMemset(d_v_b_, 0, bytes_b), "memset d_v_b", err)) {
        return fail();
    }

    views_.clear();
    views_.reserve(sorted_descs.size());
    size_t off_a = 0, off_b = 0;
    for (const auto& d : sorted_descs) {
        LoraLayerDeviceView v{};
        v.desc     = d;
        v.d_a      = d_a_ + off_a;
        v.d_b      = d_b_ + off_b;
        v.d_grad_a = d_grad_a_ + off_a;
        v.d_grad_b = d_grad_b_ + off_b;
        v.d_m_a    = d_m_a_ + off_a;
        v.d_v_a    = d_v_a_ + off_a;
        v.d_m_b    = d_m_b_ + off_b;
        v.d_v_b    = d_v_b_ + off_b;
        v.a_offset = off_a;
        v.b_offset = off_b;
        views_.push_back(v);
        off_a += d.a_numel();
        off_b += d.b_numel();
    }

    device_id_              = dev;
    total_a_numel_          = tot_a;
    total_b_numel_          = tot_b;
    reduce_capacity_blocks_ = max_blk;
    step_                   = 0;
    initialized_            = true;
    return true;
}

bool LoraParamBank::init_fresh(std::vector<LayerTargetDesc> descs,
                               uint64_t master_seed,
                               bool check_qwen4_a3b,
                               void* stream,
                               std::string& err) {
    if (!validate_layer_descs(descs, check_qwen4_a3b, err)) return false;
    std::sort(descs.begin(), descs.end(), desc_less);

    LoraBankHostSnapshot snap;
    snap.step        = 0;
    snap.has_moments = true;
    snap.layers.resize(descs.size());
    for (size_t i = 0; i < descs.size(); ++i) {
        if (descs[i].init_seed == 0ULL) {
            descs[i].init_seed = derive_layer_seed(master_seed, descs[i].layer_idx, descs[i].proj_kind);
        }
        if (!init_layer_kaiming_zero_b(descs[i], snap.layers[i], err)) return false;
    }

    return atomic_load_from_host(snap, check_qwen4_a3b, /*require_matching_geometry=*/false, stream, err);
}

bool LoraParamBank::atomic_load_from_host(const LoraBankHostSnapshot& snapshot,
                                          bool check_qwen4_a3b,
                                          bool require_matching_geometry,
                                          void* stream,
                                          std::string& err) {
    if (!validate_host_snapshot(snapshot, check_qwen4_a3b, err)) return false;

    // Sort a local index permutation into canonical (layer_idx, proj_kind) order.
    std::vector<size_t> order(snapshot.layers.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
        return desc_less(snapshot.layers[lhs].desc, snapshot.layers[rhs].desc);
    });

    std::vector<LayerTargetDesc> sorted_descs;
    sorted_descs.reserve(order.size());
    for (size_t idx : order) sorted_descs.push_back(snapshot.layers[idx].desc);

    // If matching geometry against an already-live bank is requested, enforce BEFORE allocating or mutating anything!
    if (require_matching_geometry && initialized_) {
        if (sorted_descs.size() != views_.size()) {
            err = "layer count mismatch against active bank: incoming=" +
                  std::to_string(sorted_descs.size()) + ", active=" + std::to_string(views_.size());
            return false;
        }
        for (size_t i = 0; i < sorted_descs.size(); ++i) {
            if (!sorted_descs[i].same_geometry(views_[i].desc)) {
                err = "geometry mismatch at slot " + std::to_string(i) + " (incoming layer=" +
                      std::to_string(sorted_descs[i].layer_idx) + ", active layer=" +
                      std::to_string(views_[i].desc.layer_idx) + ")";
                return false;
            }
        }
    }

    // Build an entirely separate staged GPU bank; only swap into *this after full upload + sync succeeds!
    LoraParamBank staged;
    if (!staged.allocate_arenas(sorted_descs, err)) return false;

    std::vector<float> flat_a(staged.total_a_numel_);
    std::vector<float> flat_b(staged.total_b_numel_);
    std::vector<float> flat_ma(staged.total_a_numel_, 0.0f);
    std::vector<float> flat_va(staged.total_a_numel_, 0.0f);
    std::vector<float> flat_mb(staged.total_b_numel_, 0.0f);
    std::vector<float> flat_vb(staged.total_b_numel_, 0.0f);

    size_t off_a = 0, off_b = 0;
    for (size_t idx : order) {
        const auto& l = snapshot.layers[idx];
        const size_t na = l.desc.a_numel();
        const size_t nb = l.desc.b_numel();
        std::memcpy(flat_a.data() + off_a, l.a.data(), na * sizeof(float));
        std::memcpy(flat_b.data() + off_b, l.b.data(), nb * sizeof(float));
        if (snapshot.has_moments) {
            std::memcpy(flat_ma.data() + off_a, l.m_a.data(), na * sizeof(float));
            std::memcpy(flat_va.data() + off_a, l.v_a.data(), na * sizeof(float));
            std::memcpy(flat_mb.data() + off_b, l.m_b.data(), nb * sizeof(float));
            std::memcpy(flat_vb.data() + off_b, l.v_b.data(), nb * sizeof(float));
        }
        off_a += na;
        off_b += nb;
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!cuda_ok(cudaMemcpyAsync(staged.d_a_, flat_a.data(), flat_a.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload A", err) ||
        !cuda_ok(cudaMemcpyAsync(staged.d_b_, flat_b.data(), flat_b.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload B", err) ||
        !cuda_ok(cudaMemcpyAsync(staged.d_m_a_, flat_ma.data(), flat_ma.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload m_A", err) ||
        !cuda_ok(cudaMemcpyAsync(staged.d_v_a_, flat_va.data(), flat_va.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload v_A", err) ||
        !cuda_ok(cudaMemcpyAsync(staged.d_m_b_, flat_mb.data(), flat_mb.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload m_B", err) ||
        !cuda_ok(cudaMemcpyAsync(staged.d_v_b_, flat_vb.data(), flat_vb.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload v_B", err) ||
        !cuda_ok(cudaStreamSynchronize(cs), "sync staged upload", err)) {
        return false;
    }

    staged.step_ = snapshot.step;
    // Atomic commit: live bank swaps cleanly with fully staged bank; old GPU buffers free when `staged` goes out of scope.
    swap(staged);
    return true;
}

bool LoraParamBank::export_to_host(LoraBankHostSnapshot& out, void* stream, std::string& err) const {
    if (!initialized_) {
        err = "cannot export uninitialized LoraParamBank";
        return false;
    }
    std::vector<float> flat_a(total_a_numel_);
    std::vector<float> flat_b(total_b_numel_);
    std::vector<float> flat_ma(total_a_numel_);
    std::vector<float> flat_va(total_a_numel_);
    std::vector<float> flat_mb(total_b_numel_);
    std::vector<float> flat_vb(total_b_numel_);

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!cuda_ok(cudaMemcpyAsync(flat_a.data(), d_a_, flat_a.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download A", err) ||
        !cuda_ok(cudaMemcpyAsync(flat_b.data(), d_b_, flat_b.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download B", err) ||
        !cuda_ok(cudaMemcpyAsync(flat_ma.data(), d_m_a_, flat_ma.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download m_A", err) ||
        !cuda_ok(cudaMemcpyAsync(flat_va.data(), d_v_a_, flat_va.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download v_A", err) ||
        !cuda_ok(cudaMemcpyAsync(flat_mb.data(), d_m_b_, flat_mb.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download m_B", err) ||
        !cuda_ok(cudaMemcpyAsync(flat_vb.data(), d_v_b_, flat_vb.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download v_B", err) ||
        !cuda_ok(cudaStreamSynchronize(cs), "sync export", err)) {
        return false;
    }

    LoraBankHostSnapshot snap;
    snap.step        = step_;
    snap.has_moments = true;
    snap.layers.resize(views_.size());
    for (size_t i = 0; i < views_.size(); ++i) {
        const auto& v = views_[i];
        auto& dst     = snap.layers[i];
        const size_t na = v.desc.a_numel();
        const size_t nb = v.desc.b_numel();
        dst.desc = v.desc;
        dst.a.assign(flat_a.begin() + v.a_offset, flat_a.begin() + v.a_offset + na);
        dst.b.assign(flat_b.begin() + v.b_offset, flat_b.begin() + v.b_offset + nb);
        dst.m_a.assign(flat_ma.begin() + v.a_offset, flat_ma.begin() + v.a_offset + na);
        dst.v_a.assign(flat_va.begin() + v.a_offset, flat_va.begin() + v.a_offset + na);
        dst.m_b.assign(flat_mb.begin() + v.b_offset, flat_mb.begin() + v.b_offset + nb);
        dst.v_b.assign(flat_vb.begin() + v.b_offset, flat_vb.begin() + v.b_offset + nb);
    }

    out = std::move(snap);
    return true;
}

bool LoraParamBank::zero_grad(void* stream, std::string& err) {
    if (!initialized_) {
        err = "cannot zero_grad uninitialized LoraParamBank";
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    return cuda_ok(cudaMemsetAsync(d_grad_a_, 0, total_a_numel_ * sizeof(float), cs), "zero grad_a", err) &&
           cuda_ok(cudaMemsetAsync(d_grad_b_, 0, total_b_numel_ * sizeof(float), cs), "zero grad_b", err);
}

bool LoraParamBank::upload_grads_from_host(const std::vector<std::vector<float>>& grad_a,
                                           const std::vector<std::vector<float>>& grad_b,
                                           void* stream,
                                           std::string& err) {
    if (!initialized_) {
        err = "cannot upload grads to uninitialized LoraParamBank";
        return false;
    }
    if (grad_a.size() != views_.size() || grad_b.size() != views_.size()) {
        err = "host gradient vector count mismatch";
        return false;
    }
    std::vector<float> flat_ga(total_a_numel_);
    std::vector<float> flat_gb(total_b_numel_);
    for (size_t i = 0; i < views_.size(); ++i) {
        const size_t na = views_[i].desc.a_numel();
        const size_t nb = views_[i].desc.b_numel();
        if (grad_a[i].size() != na || grad_b[i].size() != nb) {
            err = "host gradient shape mismatch on layer " + std::to_string(i);
            return false;
        }
        std::memcpy(flat_ga.data() + views_[i].a_offset, grad_a[i].data(), na * sizeof(float));
        std::memcpy(flat_gb.data() + views_[i].b_offset, grad_b[i].data(), nb * sizeof(float));
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    return cuda_ok(cudaMemcpyAsync(d_grad_a_, flat_ga.data(), flat_ga.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload grad_a", err) &&
           cuda_ok(cudaMemcpyAsync(d_grad_b_, flat_gb.data(), flat_gb.size() * sizeof(float), cudaMemcpyHostToDevice, cs), "upload grad_b", err) &&
           cuda_ok(cudaStreamSynchronize(cs), "sync upload grads", err);
}

bool LoraParamBank::download_grads_to_host(std::vector<std::vector<float>>& grad_a,
                                           std::vector<std::vector<float>>& grad_b,
                                           void* stream,
                                           std::string& err) const {
    if (!initialized_) {
        err = "cannot download grads from uninitialized LoraParamBank";
        return false;
    }
    std::vector<float> flat_ga(total_a_numel_);
    std::vector<float> flat_gb(total_b_numel_);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!cuda_ok(cudaMemcpyAsync(flat_ga.data(), d_grad_a_, flat_ga.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download grad_a", err) ||
        !cuda_ok(cudaMemcpyAsync(flat_gb.data(), d_grad_b_, flat_gb.size() * sizeof(float), cudaMemcpyDeviceToHost, cs), "download grad_b", err) ||
        !cuda_ok(cudaStreamSynchronize(cs), "sync download grads", err)) {
        return false;
    }
    grad_a.resize(views_.size());
    grad_b.resize(views_.size());
    for (size_t i = 0; i < views_.size(); ++i) {
        const auto& v = views_[i];
        grad_a[i].assign(flat_ga.begin() + v.a_offset, flat_ga.begin() + v.a_offset + v.desc.a_numel());
        grad_b[i].assign(flat_gb.begin() + v.b_offset, flat_gb.begin() + v.b_offset + v.desc.b_numel());
    }
    return true;
}

bool LoraParamBank::step_adamw(const AdamWConfig& cfg,
                               AdamWStepStats& stats,
                               void* stream,
                               std::string& err) {
    if (!initialized_) {
        err = "cannot step uninitialized LoraParamBank";
        return false;
    }
    if (!validate_adamw_config(cfg, err)) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t blocks_a = choose_reduce_blocks(total_a_numel_);
    const size_t blocks_b = choose_reduce_blocks(total_b_numel_);

    uint32_t* d_nf_a = d_partial_nonfinite_;
    uint32_t* d_nf_b = d_partial_nonfinite_ + reduce_capacity_blocks_;

    // Deterministic two-stage gradient norm reduction + non-finite check (ZERO atomics).
    grad_norm_stage1_kernel<<<static_cast<unsigned int>(blocks_a), kReduceBlockThreads, 0, cs>>>(
        d_grad_a_, total_a_numel_, d_partial_sq_a_, d_nf_a);
    if (!cuda_ok(cudaGetLastError(), "grad_norm_stage1 A", err)) return false;

    grad_norm_stage1_kernel<<<static_cast<unsigned int>(blocks_b), kReduceBlockThreads, 0, cs>>>(
        d_grad_b_, total_b_numel_, d_partial_sq_b_, d_nf_b);
    if (!cuda_ok(cudaGetLastError(), "grad_norm_stage1 B", err)) return false;

    grad_norm_stage2_kernel<<<1, kReduceBlockThreads, 0, cs>>>(
        d_partial_sq_a_, blocks_a, d_partial_sq_b_, blocks_b,
        d_nf_a, d_nf_b, cfg.max_grad_norm, d_reduced_stats_, d_reduced_nonfinite_);
    if (!cuda_ok(cudaGetLastError(), "grad_norm_stage2", err)) return false;

    double   h_stats[3] = {0.0, 0.0, 1.0};
    uint32_t h_nf       = 0u;
    if (!cuda_ok(cudaMemcpyAsync(h_stats, d_reduced_stats_, sizeof(h_stats), cudaMemcpyDeviceToHost, cs), "copy grad stats", err) ||
        !cuda_ok(cudaMemcpyAsync(&h_nf, d_reduced_nonfinite_, sizeof(h_nf), cudaMemcpyDeviceToHost, cs), "copy nonfinite count", err) ||
        !cuda_ok(cudaStreamSynchronize(cs), "sync grad reduction", err)) {
        return false;
    }

    stats.step                 = step_;
    stats.grad_norm_a          = std::sqrt(h_stats[0]);
    stats.grad_norm_b          = std::sqrt(h_stats[1]);
    stats.raw_grad_norm        = std::sqrt(h_stats[0] + h_stats[1]);
    stats.clip_scale           = static_cast<float>(h_stats[2]);
    stats.nonfinite_grad_count = h_nf;

    if (h_nf > 0u || !std::isfinite(stats.raw_grad_norm) || !std::isfinite(stats.clip_scale)) {
        err = "non-finite gradients detected (" + std::to_string(h_nf) + " elements); step aborted without mutating state";
        return false;
    }

    const uint64_t next_step = step_ + 1ULL;
    const double bc1 = 1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(next_step));
    const double bc2 = 1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(next_step));
    const float inv_bc1 = static_cast<float>(1.0 / bc1);
    const float inv_bc2 = static_cast<float>(1.0 / bc2);

    const unsigned int grid_a = static_cast<unsigned int>((total_a_numel_ + kAdamWBlockThreads - 1) / kAdamWBlockThreads);
    const unsigned int grid_b = static_cast<unsigned int>((total_b_numel_ + kAdamWBlockThreads - 1) / kAdamWBlockThreads);

    adamw_update_fp32_kernel<<<grid_a, kAdamWBlockThreads, 0, cs>>>(
        d_a_, d_grad_a_, d_m_a_, d_v_a_, total_a_numel_,
        cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay, inv_bc1, inv_bc2, stats.clip_scale);
    if (!cuda_ok(cudaGetLastError(), "adamw_update A", err)) return false;

    adamw_update_fp32_kernel<<<grid_b, kAdamWBlockThreads, 0, cs>>>(
        d_b_, d_grad_b_, d_m_b_, d_v_b_, total_b_numel_,
        cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay, inv_bc1, inv_bc2, stats.clip_scale);
    if (!cuda_ok(cudaGetLastError(), "adamw_update B", err)) return false;

    if (!cuda_ok(cudaStreamSynchronize(cs), "sync adamw update", err)) return false;

    step_      = next_step;
    stats.step = step_;
    return true;
}

const LoraLayerDeviceView* LoraParamBank::find_layer(int32_t layer_idx, ProjKind kind) const {
    for (const auto& v : views_) {
        if (v.desc.layer_idx == layer_idx && v.desc.proj_kind == kind) return &v;
    }
    return nullptr;
}

std::vector<LayerTargetDesc> LoraParamBank::descriptors() const {
    std::vector<LayerTargetDesc> out;
    out.reserve(views_.size());
    for (const auto& v : views_) out.push_back(v.desc);
    return out;
}

// ---------------- Pure CPU FP32 Reference ----------------

bool adamw_step_cpu_reference(LoraBankHostSnapshot& snap,
                              const std::vector<std::vector<float>>& grad_a,
                              const std::vector<std::vector<float>>& grad_b,
                              const AdamWConfig& cfg,
                              AdamWStepStats& stats,
                              std::string& err) {
    if (!validate_adamw_config(cfg, err)) return false;
    if (!snap.has_moments) {
        err = "CPU AdamW reference requires optimizer moments";
        return false;
    }
    if (grad_a.size() != snap.layers.size() || grad_b.size() != snap.layers.size()) {
        err = "CPU AdamW gradient layer count mismatch";
        return false;
    }

    double sum_a = 0.0, sum_b = 0.0;
    uint32_t nf = 0u;
    for (size_t l = 0; l < snap.layers.size(); ++l) {
        if (grad_a[l].size() != snap.layers[l].a.size() || grad_b[l].size() != snap.layers[l].b.size()) {
            err = "CPU AdamW gradient size mismatch";
            return false;
        }
        for (float g : grad_a[l]) {
            if (!std::isfinite(g)) ++nf;
            else sum_a += static_cast<double>(g) * static_cast<double>(g);
        }
        for (float g : grad_b[l]) {
            if (!std::isfinite(g)) ++nf;
            else sum_b += static_cast<double>(g) * static_cast<double>(g);
        }
    }

    const double total_norm = std::sqrt(sum_a + sum_b);
    float clip_scale = 1.0f;
    if (cfg.max_grad_norm > 0.0f && total_norm > static_cast<double>(cfg.max_grad_norm)) {
        clip_scale = static_cast<float>(static_cast<double>(cfg.max_grad_norm) / total_norm);
    }

    stats.step                 = snap.step;
    stats.grad_norm_a          = std::sqrt(sum_a);
    stats.grad_norm_b          = std::sqrt(sum_b);
    stats.raw_grad_norm        = total_norm;
    stats.clip_scale           = clip_scale;
    stats.nonfinite_grad_count = nf;

    if (nf > 0u || !std::isfinite(total_norm) || !std::isfinite(clip_scale)) {
        err = "CPU AdamW detected non-finite gradients";
        return false;
    }

    const uint64_t next_step = snap.step + 1ULL;
    const double bc1 = 1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(next_step));
    const double bc2 = 1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(next_step));
    const float inv_bc1 = static_cast<float>(1.0 / bc1);
    const float inv_bc2 = static_cast<float>(1.0 / bc2);

    auto update_vec = [&](std::vector<float>& w_vec,
                          const std::vector<float>& g_vec,
                          std::vector<float>& m_vec,
                          std::vector<float>& v_vec) {
        for (size_t i = 0; i < w_vec.size(); ++i) {
            const float g = g_vec[i] * clip_scale;
            float m = cfg.beta1 * m_vec[i] + (1.0f - cfg.beta1) * g;
            float v = cfg.beta2 * v_vec[i] + (1.0f - cfg.beta2) * (g * g);
            m_vec[i] = m;
            v_vec[i] = v;
            float w = w_vec[i];
            if (cfg.weight_decay != 0.0f) {
                w = w * (1.0f - cfg.lr * cfg.weight_decay);
            }
            const float m_hat = m * inv_bc1;
            const float v_hat = v * inv_bc2;
            const float denom = std::sqrt(v_hat) + cfg.eps;
            w_vec[i] = w - cfg.lr * (m_hat / denom);
        }
    };

    for (size_t l = 0; l < snap.layers.size(); ++l) {
        update_vec(snap.layers[l].a, grad_a[l], snap.layers[l].m_a, snap.layers[l].v_a);
        update_vec(snap.layers[l].b, grad_b[l], snap.layers[l].m_b, snap.layers[l].v_b);
    }

    snap.step  = next_step;
    stats.step = snap.step;
    return true;
}

}  // namespace basalt::models::qwen4exp::lora::train
