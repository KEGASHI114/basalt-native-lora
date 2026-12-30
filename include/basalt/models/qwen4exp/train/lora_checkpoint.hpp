#pragma once

// Atomic Provenance-Locked Checkpoint & ReGo PEFT Snapshot Serializer
// Format: BSLT_LORA_CKPT_V1 (self-verifying binary container + companion JSON manifest + ReGo PEFT export).
// Strictly FP32 (ZERO BF16), zero external crypto dependencies (embedded FIPS 180-4 SHA-256).

#include "lora_adamw.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora::train {

// Pinned cryptographic provenance constants for Qwen4-35B-A3B-MXFP8.
inline constexpr const char* kExpectedBaseModelSha256  =
    "70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6";
inline constexpr const char* kExpectedBaseModelPath    =
    "Qwen4-35B-A3B-MXFP8.basalt";
inline constexpr const char* kExpectedRegoParentCommit =
    "96a0e4a3591e121f5bcdd8a5f885ed25341b18b7";
inline constexpr const char* kExpectedModelArch        = "qwen4-35b-a3b-mxfp8";
inline constexpr const char* kExpectedTrainingOrigin   = "basalt_native_quantized_scratch";
inline constexpr const char* kCheckpointFormatMagic    = "BSLT_LORA_CKPT_V1";
inline constexpr uint32_t    kCheckpointFormatVersion  = 1u;

// Self-contained FIPS 180-4 SHA-256 implementation (zero external library dependencies).
class Sha256 {
public:
    static constexpr size_t kDigestBytes = 32;

    Sha256();
    void update(const void* data, size_t len);
    std::array<uint8_t, kDigestBytes> finalize();

    static std::array<uint8_t, kDigestBytes> hash_bytes(const void* data, size_t len);
    static std::string hash_hex(const void* data, size_t len);
    static bool hash_file_hex(const std::string& path, std::string& out_hex, std::string& err);
    static std::string to_hex(const uint8_t digest[kDigestBytes]);
    static bool is_valid_hex64(const std::string& s);

private:
    void transform(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t bitlen_;
    uint8_t  buffer_[64];
    size_t   buffer_len_;
    bool     finalized_;
};

// Typed rejection status for strict negative-rejection verification.
enum class CheckpointStatus : uint32_t {
    OK = 0,
    ERR_IO,
    ERR_MISSING_FILE,
    ERR_TRUNCATED_OR_CORRUPT,
    ERR_INVALID_FORMAT,
    ERR_CHECKSUM_MISMATCH,
    ERR_BASE_MODEL_MISMATCH,
    ERR_PROVENANCE_MISMATCH,
    ERR_SHAPE_MISMATCH,
    ERR_NONFINITE_TENSOR,
    ERR_CUDA,
};

const char* checkpoint_status_name(CheckpointStatus status);

// Mandatory cryptographic provenance header embedded in every BSLT_LORA_CKPT_V1 container.
struct CheckpointProvenance {
    std::string base_model_sha256    = kExpectedBaseModelSha256;
    std::string engine_git_commit    = "basalt-native-lora-dev";
    std::string rego_parent_commit   = kExpectedRegoParentCommit;
    std::string model_arch           = kExpectedModelArch;
    std::string adapter_name         = "eng_adapter";
    uint64_t    generation_id        = 1;
    std::string training_origin      = kExpectedTrainingOrigin;
    uint64_t    created_unix_utc     = 0;  // 0 -> auto-populated on save
    std::string base_model_path_hint = kExpectedBaseModelPath;
};

// Complete in-memory checkpoint bundle (weights + moments + optimizer config + RNG + cursor + provenance).
struct CheckpointBundle {
    CheckpointProvenance provenance;
    AdamWConfig          opt_config;
    DeterministicRng     rng;
    uint64_t             batch_cursor = 0;
    LoraBankHostSnapshot bank_snapshot;
};

// Verification policy enforced BEFORE any live bank or session state is touched.
struct LoadExpectation {
    std::string expected_base_model_sha256  = kExpectedBaseModelSha256;
    std::string expected_rego_parent_commit = kExpectedRegoParentCommit;
    std::string expected_model_arch         = kExpectedModelArch;
    std::string expected_training_origin    = kExpectedTrainingOrigin;
    bool        require_optimizer_state     = true;
    bool        validate_qwen4_a3b_geometry = true;
    // If non-empty, requires exact layer count and identical (layer_idx, proj_kind, in_dim, out_dim, rank, alpha, num_experts).
    std::vector<LayerTargetDesc> expected_layers;
};

// Integrity digest report emitted on save and verified on load.
struct CheckpointIntegrityReport {
    uint64_t    total_file_bytes       = 0;
    std::string whole_file_disk_sha256;  // Matches external sha256sum over all bytes [0, total_file_bytes).
    std::string trailer_body_sha256;     // Embedded trailer SHA-256 over bytes [0, total_file_bytes - 40).
    std::string header_and_table_sha256;
    std::string sec_provenance_sha256;
    std::string sec_descriptors_sha256;
    std::string sec_optimizer_meta_sha256;
    std::string sec_tensor_payload_sha256;
    std::string manifest_path;
};

// Validates adapter_name against ReGo's runtime_lora::valid_name rules.
bool is_valid_adapter_name(const std::string& name);

// Atomic file write: <path>.tmp.<pid>.<seq> -> write all -> fsync(file) -> rename -> fsync(parent dir).
bool write_bytes_atomic(const std::string& target_path,
                        const void* data,
                        size_t size,
                        std::string& err);

// Serializes and atomically persists a CheckpointBundle in BSLT_LORA_CKPT_V1 format.
// When write_manifest is true, also atomically writes `<ckpt_path>.manifest.json`.
CheckpointStatus save_checkpoint_bundle(const std::string& ckpt_path,
                                        const CheckpointBundle& bundle,
                                        bool write_manifest,
                                        CheckpointIntegrityReport* out_report,
                                        std::string& err);

// Convenience wrapper: exports GPU LoraParamBank to host and saves atomically.
CheckpointStatus save_checkpoint_from_bank(const std::string& ckpt_path,
                                           const CheckpointProvenance& provenance,
                                           const AdamWConfig& opt_config,
                                           const DeterministicRng& rng,
                                           uint64_t batch_cursor,
                                           const LoraParamBank& bank,
                                           bool write_manifest,
                                           void* stream,
                                           CheckpointIntegrityReport* out_report,
                                           std::string& err);

// Reads, cryptographically verifies, and validates a BSLT_LORA_CKPT_V1 file into a staged bundle.
// On ANY failure, `out_bundle` is 100% untouched!
CheckpointStatus load_checkpoint_bundle(const std::string& ckpt_path,
                                        const LoadExpectation& expect,
                                        CheckpointBundle& out_bundle,
                                        CheckpointIntegrityReport* out_report,
                                        std::string& err);

// Strict atomic checkpoint loader into a live GPU LoraParamBank + trainer state.
// Validates file, checksums, provenance, geometry, and finite FP32 values into staging FIRST,
// then stages onto separate GPU buffers before atomic pointer swap.
// On ANY failure, `live_bank` and all out-parameters remain 100% UNCHANGED (ZERO session pollution)!
CheckpointStatus load_checkpoint_into_bank(const std::string& ckpt_path,
                                           const LoadExpectation& expect,
                                           LoraParamBank& live_bank,
                                           CheckpointProvenance& out_provenance,
                                           AdamWConfig& out_opt_config,
                                           DeterministicRng& out_rng,
                                           uint64_t& out_batch_cursor,
                                           void* stream,
                                           CheckpointIntegrityReport* out_report,
                                           std::string& err);

// Exports an immutable ReGo-compatible PEFT inference snapshot directory:
//   - adapter_config.json         (strictly compliant with rego_src/src/models/qwen4exp/lora/peft.cpp)
//   - adapter_model.safetensors   (strictly FP32 "F32", ZERO BF16, ReGo tensor names & ExpertDown interleave)
//   - basalt_provenance.json      (cryptographic provenance & file SHA-256s)
// All files written atomically.
struct PeftExportReport {
    std::string dir_path;
    std::string config_sha256;
    std::string safetensors_sha256;
    std::string provenance_sha256;
    uint64_t    safetensors_bytes = 0;
};

CheckpointStatus export_rego_peft_snapshot(const std::string& out_dir,
                                           const CheckpointBundle& bundle,
                                           PeftExportReport* out_report,
                                           std::string& err);

// Computes a deterministic SHA-256 fingerprint of a live GPU bank's entire observable state
// (step, descriptors, A, B, m_A, v_A, m_B, v_B) for zero-mutation verification.
bool compute_bank_state_sha256(const LoraParamBank& bank,
                               void* stream,
                               std::string& out_hex,
                               std::string& err);

}  // namespace basalt::models::qwen4exp::lora::train
