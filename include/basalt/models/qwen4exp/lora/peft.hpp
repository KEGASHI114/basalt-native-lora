// Qwen4-35B-A3B: a validated PEFT adapter, separate from the model's weights.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora {

enum class Target { Q, K, V, O, GdnOut, SharedDown, ExpertDown };

struct Projection {
    int layer = 0;      ///< zero-based model layer, not the QSA ordinal
    Target target = Target::Q;
    int rank = 0, in = 0, out = 0;
    float scale = 0;    ///< alpha / rank
    // Row-major [rank,in] and [out,rank]; Q includes its output gate. For ExpertDown each is
    // prefixed by a 256-entry logical expert dimension; rank and scale are per expert.
    std::vector<float> a, b;
};

struct Adapter {
    std::vector<Projection> projections;   ///< unique, sorted by (layer, target)
    // Audited provenance & content identity captured on load (never mutated after load_peft).
    std::string content_sha256;            ///< actual on-disk SHA-256 of adapter_model.safetensors
    std::string adapter_config_sha256;     ///< actual on-disk SHA-256 of adapter_config.json
    std::string base_model_sha256;         ///< verified base checkpoint SHA-256 (empty if unannotated legacy PEFT)
    std::string published_adapter_name;    ///< adapter_name declared in provenance/__metadata__
    uint64_t published_generation_id = 0;  ///< published generation_id in provenance (distinct from Bank handle!)
    std::string training_origin;           ///< e.g. "basalt_native_quantized_scratch"
    std::string effective_gdn_channel_order;  ///< "gguf_interleaved_native" or "hf_sequential"
};

/// Reads adapter_config.json and adapter_model.safetensors only. On failure out is unchanged.
bool load_peft(const std::string& directory, Adapter& out, std::string& err);
/// The host budget counts decoded FP32 factors, checked before allocating any of them.
bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes);
/// Validates optional basalt_provenance.json, safetensors __metadata__, and BASALT_LORA_WHITELIST_JSON
/// against expected_base_sha256 (if non-empty).
bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes,
               const std::string& expected_base_sha256);

}  // namespace basalt::models::qwen4exp::lora
