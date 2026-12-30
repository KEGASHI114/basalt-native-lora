#include "lora_checkpoint.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <io.h>
#  include <fcntl.h>
#  include <process.h>
#  include <share.h>
#  include <sys/stat.h>
#else
#  include <cerrno>
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace basalt::models::qwen4exp::lora::train {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4,
              "BSLT_LORA_CKPT_V1 requires little-endian IEEE-754 float32");

namespace {

constexpr size_t   kHeaderBytes          = 128;
constexpr size_t   kSectionEntryBytes    = 64;
constexpr size_t   kSectionCount         = 4;
constexpr size_t   kTrailerBytes         = 40;  // 32B SHA-256 + 8B footer magic
constexpr uint32_t kFlagHasMoments       = 1u << 0;
constexpr uint32_t kFlagFp32Only         = 1u << 1;
constexpr uint32_t kAllowedFlagsMask     = kFlagHasMoments | kFlagFp32Only;
constexpr uint32_t kDtypeCodeFp32        = 1u;
constexpr uint32_t kMaxStringBytes       = 4096u;
constexpr uint32_t kMaxLayers            = 4096u;
constexpr char     kFooterMagic[8]       = {'B', 'S', 'L', 'T', '_', 'E', 'N', 'D'};

enum SectionId : uint32_t {
    kSecProvenance    = 1u,
    kSecDescriptors   = 2u,
    kSecOptimizerMeta = 3u,
    kSecTensorPayload = 4u,
};

struct SectionDirEntry {
    uint32_t section_id    = 0;
    uint32_t reserved      = 0;
    uint64_t offset        = 0;
    uint64_t length        = 0;
    uint8_t  sha256[32]{};
    uint64_t element_count = 0;
};

// ---------------- Little-endian binary reader/writer helpers ----------------

class ByteWriter {
public:
    void reserve(size_t n) { buf_.reserve(n); }
    size_t size() const { return buf_.size(); }
    const uint8_t* data() const { return buf_.data(); }
    uint8_t* mutable_data() { return buf_.data(); }
    const std::vector<uint8_t>& vec() const { return buf_; }

    void write_bytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf_.insert(buf_.end(), b, b + n);
    }
    void write_zeros(size_t n) {
        buf_.insert(buf_.end(), n, static_cast<uint8_t>(0));
    }
    void pad_to_8() {
        const size_t rem = buf_.size() & 7u;
        if (rem != 0) write_zeros(8u - rem);
    }
    void write_u32(uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        write_bytes(b, 4);
    }
    void write_i32(int32_t v) {
        write_u32(static_cast<uint32_t>(v));
    }
    void write_u64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        write_bytes(b, 8);
    }
    void write_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u32(bits);
    }
    void write_str(const std::string& s) {
        write_u32(static_cast<uint32_t>(s.size()));
        if (!s.empty()) write_bytes(s.data(), s.size());
    }
    void write_f32_vec(const std::vector<float>& v) {
        if (!v.empty()) write_bytes(v.data(), v.size() * sizeof(float));
    }

private:
    std::vector<uint8_t> buf_;
};

class ByteReader {
public:
    ByteReader(const uint8_t* data, size_t len) : data_(data), len_(len), pos_(0) {}

    size_t pos() const { return pos_; }
    size_t remaining() const { return len_ - pos_; }

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining()) return false;
        if (n > 0) std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool read_u32(uint32_t& out) {
        uint8_t b[4];
        if (!read_bytes(b, 4)) return false;
        out = static_cast<uint32_t>(b[0]) |
              (static_cast<uint32_t>(b[1]) << 8) |
              (static_cast<uint32_t>(b[2]) << 16) |
              (static_cast<uint32_t>(b[3]) << 24);
        return true;
    }
    bool read_i32(int32_t& out) {
        uint32_t u = 0;
        if (!read_u32(u)) return false;
        out = static_cast<int32_t>(u);
        return true;
    }
    bool read_u64(uint64_t& out) {
        uint8_t b[8];
        if (!read_bytes(b, 8)) return false;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(b[i]) << (i * 8));
        out = v;
        return true;
    }
    bool read_f32(float& out) {
        uint32_t bits = 0;
        if (!read_u32(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    bool read_str(std::string& out) {
        uint32_t n = 0;
        if (!read_u32(n) || n > kMaxStringBytes || n > remaining()) return false;
        out.assign(reinterpret_cast<const char*>(data_ + pos_), n);
        pos_ += n;
        return true;
    }
    bool read_f32_vec(std::vector<float>& out, size_t count) {
        if (count > remaining() / sizeof(float)) return false;
        out.resize(count);
        if (count > 0) {
            std::memcpy(out.data(), data_ + pos_, count * sizeof(float));
            pos_ += count * sizeof(float);
        }
        return true;
    }

private:
    const uint8_t* data_;
    size_t         len_;
    size_t         pos_;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string json_float(float v) {
    // Emit exact integer literal when lossless (e.g. lora_alpha = 16), else full precision FP32.
    if (std::isfinite(v) && std::floor(v) == v && std::fabs(v) < 1e7f) {
        return std::to_string(static_cast<long long>(v));
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
    return std::string(buf);
}

std::string bytes_to_hex_n(const uint8_t* data, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out[i * 2]     = kHex[(data[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[data[i] & 0xFu];
    }
    return out;
}

bool all_zeros(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

std::atomic<uint64_t> g_tmp_seq{0};

std::string make_temp_sibling_path(const std::string& target_path) {
    const uint64_t seq = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    return target_path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
}

std::string build_manifest_json(const std::string& ckpt_path,
                                const CheckpointBundle& bundle,
                                const CheckpointIntegrityReport& rep) {
    const auto rng_bytes = bundle.rng.serialize_bytes();
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"format\": " << json_escape(kCheckpointFormatMagic) << ",\n";
    oss << "  \"format_version\": " << kCheckpointFormatVersion << ",\n";
    oss << "  \"dtype\": \"FP32\",\n";
    oss << "  \"bf16_used\": false,\n";
    oss << "  \"checkpoint_file\": " << json_escape(std::filesystem::path(ckpt_path).filename().string()) << ",\n";
    oss << "  \"total_file_bytes\": " << rep.total_file_bytes << ",\n";
    oss << "  \"whole_file_sha256\": " << json_escape(rep.whole_file_disk_sha256) << ",\n";
    oss << "  \"trailer_body_sha256\": " << json_escape(rep.trailer_body_sha256) << ",\n";
    oss << "  \"section_sha256\": {\n";
    oss << "    \"header_and_table\": " << json_escape(rep.header_and_table_sha256) << ",\n";
    oss << "    \"provenance\": " << json_escape(rep.sec_provenance_sha256) << ",\n";
    oss << "    \"descriptors\": " << json_escape(rep.sec_descriptors_sha256) << ",\n";
    oss << "    \"optimizer_meta\": " << json_escape(rep.sec_optimizer_meta_sha256) << ",\n";
    oss << "    \"tensor_payload\": " << json_escape(rep.sec_tensor_payload_sha256) << "\n";
    oss << "  },\n";
    oss << "  \"provenance\": {\n";
    oss << "    \"base_model_sha256\": " << json_escape(bundle.provenance.base_model_sha256) << ",\n";
    oss << "    \"base_model_path_hint\": " << json_escape(bundle.provenance.base_model_path_hint) << ",\n";
    oss << "    \"engine_git_commit\": " << json_escape(bundle.provenance.engine_git_commit) << ",\n";
    oss << "    \"rego_parent_commit\": " << json_escape(bundle.provenance.rego_parent_commit) << ",\n";
    oss << "    \"model_arch\": " << json_escape(bundle.provenance.model_arch) << ",\n";
    oss << "    \"adapter_name\": " << json_escape(bundle.provenance.adapter_name) << ",\n";
    oss << "    \"generation_id\": " << bundle.provenance.generation_id << ",\n";
    oss << "    \"training_origin\": " << json_escape(bundle.provenance.training_origin) << ",\n";
    oss << "    \"created_unix_utc\": " << bundle.provenance.created_unix_utc << "\n";
    oss << "  },\n";
    oss << "  \"optimizer\": {\n";
    oss << "    \"type\": \"fp32_decoupled_adamw\",\n";
    oss << "    \"step\": " << bundle.bank_snapshot.step << ",\n";
    oss << "    \"has_moments\": " << (bundle.bank_snapshot.has_moments ? "true" : "false") << ",\n";
    oss << "    \"lr\": " << json_float(bundle.opt_config.lr) << ",\n";
    oss << "    \"beta1\": " << json_float(bundle.opt_config.beta1) << ",\n";
    oss << "    \"beta2\": " << json_float(bundle.opt_config.beta2) << ",\n";
    oss << "    \"eps\": " << json_float(bundle.opt_config.eps) << ",\n";
    oss << "    \"weight_decay\": " << json_float(bundle.opt_config.weight_decay) << ",\n";
    oss << "    \"max_grad_norm\": " << json_float(bundle.opt_config.max_grad_norm) << ",\n";
    oss << "    \"rng_state_hex\": " << json_escape(bytes_to_hex_n(rng_bytes.data(), rng_bytes.size())) << ",\n";
    oss << "    \"batch_cursor\": " << bundle.batch_cursor << "\n";
    oss << "  },\n";
    oss << "  \"layers\": [\n";
    for (size_t i = 0; i < bundle.bank_snapshot.layers.size(); ++i) {
        const auto& d = bundle.bank_snapshot.layers[i].desc;
        oss << "    {"
            << "\"layer_idx\": " << d.layer_idx
            << ", \"proj_kind\": " << static_cast<uint32_t>(d.proj_kind)
            << ", \"module\": " << json_escape(proj_kind_module_name(d.proj_kind))
            << ", \"in_dim\": " << d.in_dim
            << ", \"out_dim\": " << d.out_dim
            << ", \"rank\": " << d.rank
            << ", \"alpha\": " << json_float(d.alpha)
            << ", \"scale\": " << json_float(d.scale())
            << ", \"init_seed\": " << d.init_seed
            << ", \"num_experts\": " << d.num_experts
            << "}" << (i + 1 < bundle.bank_snapshot.layers.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

}  // namespace

// ---------------- FIPS 180-4 SHA-256 ----------------

namespace {
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
}  // namespace

Sha256::Sha256()
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
      bitlen_(0),
      buffer_{},
      buffer_len_(0),
      finalized_(false) {}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1    = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch    = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0    = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256::update(const void* data, size_t len) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t i = 0;
    if (buffer_len_ > 0) {
        const size_t take = std::min(len, 64u - buffer_len_);
        std::memcpy(buffer_ + buffer_len_, bytes, take);
        buffer_len_ += take;
        i += take;
        if (buffer_len_ == 64) {
            transform(buffer_);
            bitlen_ += 512ULL;
            buffer_len_ = 0;
        }
    }
    while (i + 64 <= len) {
        transform(bytes + i);
        bitlen_ += 512ULL;
        i += 64;
    }
    if (i < len) {
        buffer_len_ = len - i;
        std::memcpy(buffer_, bytes + i, buffer_len_);
    }
}

std::array<uint8_t, Sha256::kDigestBytes> Sha256::finalize() {
    if (!finalized_) {
        bitlen_ += static_cast<uint64_t>(buffer_len_) * 8ULL;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56) {
            std::memset(buffer_ + buffer_len_, 0, 64 - buffer_len_);
            transform(buffer_);
            buffer_len_ = 0;
        }
        std::memset(buffer_ + buffer_len_, 0, 56 - buffer_len_);
        for (int i = 0; i < 8; ++i) {
            buffer_[56 + i] = static_cast<uint8_t>((bitlen_ >> (56 - i * 8)) & 0xFFu);
        }
        transform(buffer_);
        finalized_ = true;
    }
    std::array<uint8_t, kDigestBytes> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    return out;
}

std::array<uint8_t, Sha256::kDigestBytes> Sha256::hash_bytes(const void* data, size_t len) {
    Sha256 h;
    if (len > 0) h.update(data, len);
    return h.finalize();
}

std::string Sha256::hash_hex(const void* data, size_t len) {
    const auto d = hash_bytes(data, len);
    return to_hex(d.data());
}

bool Sha256::hash_file_hex(const std::string& path, std::string& out_hex, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open file for SHA-256: " + path;
        return false;
    }
    Sha256 h;
    char buf[65536];
    while (f) {
        f.read(buf, sizeof(buf));
        const std::streamsize got = f.gcount();
        if (got > 0) h.update(buf, static_cast<size_t>(got));
    }
    if (!f.eof()) {
        err = "read error while hashing file: " + path;
        return false;
    }
    const auto d = h.finalize();
    out_hex = to_hex(d.data());
    return true;
}

std::string Sha256::to_hex(const uint8_t digest[kDigestBytes]) {
    return bytes_to_hex_n(digest, kDigestBytes);
}

bool Sha256::is_valid_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

// ---------------- Status & Validation Helpers ----------------

const char* checkpoint_status_name(CheckpointStatus status) {
    switch (status) {
        case CheckpointStatus::OK:                       return "OK";
        case CheckpointStatus::ERR_IO:                   return "ERR_IO";
        case CheckpointStatus::ERR_MISSING_FILE:         return "ERR_MISSING_FILE";
        case CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT: return "ERR_TRUNCATED_OR_CORRUPT";
        case CheckpointStatus::ERR_INVALID_FORMAT:       return "ERR_INVALID_FORMAT";
        case CheckpointStatus::ERR_CHECKSUM_MISMATCH:    return "ERR_CHECKSUM_MISMATCH";
        case CheckpointStatus::ERR_BASE_MODEL_MISMATCH:  return "ERR_BASE_MODEL_MISMATCH";
        case CheckpointStatus::ERR_PROVENANCE_MISMATCH:  return "ERR_PROVENANCE_MISMATCH";
        case CheckpointStatus::ERR_SHAPE_MISMATCH:       return "ERR_SHAPE_MISMATCH";
        case CheckpointStatus::ERR_NONFINITE_TENSOR:     return "ERR_NONFINITE_TENSOR";
        case CheckpointStatus::ERR_CUDA:                 return "ERR_CUDA";
    }
    return "UNKNOWN";
}

bool is_valid_adapter_name(const std::string& name) {
    auto is_alnum = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (name.empty() || name.size() > 64 || !is_alnum(name.front()) || name.back() == '.') return false;
    for (char c : name) {
        if (!is_alnum(c) && c != '-' && c != '_' && c != '.') return false;
    }
    return true;
}

// ---------------- Atomic File Persistence ----------------

bool write_bytes_atomic(const std::string& target_path,
                        const void* data,
                        size_t size,
                        std::string& err) {
    if (target_path.empty()) {
        err = "empty target path for atomic write";
        return false;
    }
    const std::filesystem::path dst_path(target_path);
    const std::filesystem::path parent = dst_path.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            err = "cannot create parent directory '" + parent.string() + "': " + ec.message();
            return false;
        }
    }

    const std::string tmp_path = make_temp_sibling_path(target_path);

#if defined(_WIN32)
    int fd = -1;
    if (_sopen_s(&fd, tmp_path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
                 _SH_DENYNO, _S_IREAD | _S_IWRITE) != 0 || fd < 0) {
        err = "cannot create temp file '" + tmp_path + "'";
        return false;
    }
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < size) {
        const unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(size - written, 1u << 28));
        const int n = _write(fd, ptr + written, chunk);
        if (n <= 0) {
            _close(fd);
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            err = "short/failed write to temp file '" + tmp_path + "'";
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (_commit(fd) != 0) {
        _close(fd);
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        err = "fsync/_commit failed on temp file '" + tmp_path + "'";
        return false;
    }
    if (_close(fd) != 0) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        err = "close failed on temp file '" + tmp_path + "'";
        return false;
    }
    const std::wstring wtmp = std::filesystem::path(tmp_path).wstring();
    const std::wstring wdst = dst_path.wstring();
    if (!MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD win_err = GetLastError();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        err = "atomic MoveFileExW failed (win32 error " + std::to_string(win_err) + ")";
        return false;
    }
    return true;
#else
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        err = "open('" + tmp_path + "') failed: " + std::strerror(errno);
        return false;
    }
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < size) {
        const ssize_t n = ::write(fd, ptr + written, size - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            const int saved = errno;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            err = "write('" + tmp_path + "') failed: " + std::strerror(saved);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        const int saved = errno;
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "fsync('" + tmp_path + "') failed: " + std::strerror(saved);
        return false;
    }
    if (::close(fd) != 0) {
        const int saved = errno;
        ::unlink(tmp_path.c_str());
        err = "close('" + tmp_path + "') failed: " + std::strerror(saved);
        return false;
    }
    if (::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        const int saved = errno;
        ::unlink(tmp_path.c_str());
        err = "atomic rename('" + tmp_path + "' -> '" + target_path + "') failed: " + std::strerror(saved);
        return false;
    }
    // Durability: fsync parent directory so the rename directory entry survives power loss.
    const std::string dir_str = parent.empty() ? std::string(".") : parent.string();
    const int dir_fd = ::open(dir_str.c_str(), O_RDONLY | O_DIRECTORY);
    if (dir_fd >= 0) {
        const int rc = ::fsync(dir_fd);
        const int saved = errno;
        ::close(dir_fd);
        if (rc != 0 && saved != EINVAL) {
            err = "directory fsync('" + dir_str + "') failed: " + std::strerror(saved);
            return false;
        }
    }
    return true;
#endif
}

// ---------------- BSLT_LORA_CKPT_V1 Save ----------------

CheckpointStatus save_checkpoint_bundle(const std::string& ckpt_path,
                                        const CheckpointBundle& bundle,
                                        bool write_manifest,
                                        CheckpointIntegrityReport* out_report,
                                        std::string& err) {
    if (!Sha256::is_valid_hex64(bundle.provenance.base_model_sha256)) {
        err = "invalid base_model_sha256 (must be 64 lowercase hex chars)";
        return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
    }
    if (bundle.provenance.engine_git_commit.empty() || bundle.provenance.rego_parent_commit.empty() ||
        bundle.provenance.model_arch.empty() || bundle.provenance.training_origin.empty()) {
        err = "mandatory provenance metadata fields must be non-empty";
        return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
    }
    if (!is_valid_adapter_name(bundle.provenance.adapter_name)) {
        err = "invalid adapter_name: '" + bundle.provenance.adapter_name + "'";
        return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
    }
    if (bundle.provenance.generation_id == 0ULL) {
        err = "generation_id must be non-zero";
        return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
    }
    if (!validate_adamw_config(bundle.opt_config, err)) {
        return CheckpointStatus::ERR_INVALID_FORMAT;
    }
    // Validate host snapshot (geometry checked against structural validity; finite FP32 only).
    if (!validate_host_snapshot(bundle.bank_snapshot, /*check_qwen4_a3b=*/false, err)) {
        return CheckpointStatus::ERR_NONFINITE_TENSOR;
    }

    // Prepare canonical sorted layer order.
    CheckpointBundle canonical = bundle;
    if (canonical.provenance.created_unix_utc == 0ULL) {
        canonical.provenance.created_unix_utc = static_cast<uint64_t>(std::time(nullptr));
    }
    std::sort(canonical.bank_snapshot.layers.begin(), canonical.bank_snapshot.layers.end(),
              [](const LoraLayerHostState& x, const LoraLayerHostState& y) {
                  if (x.desc.layer_idx != y.desc.layer_idx) return x.desc.layer_idx < y.desc.layer_idx;
                  return static_cast<uint32_t>(x.desc.proj_kind) < static_cast<uint32_t>(y.desc.proj_kind);
              });

    // 1) Serialize SEC_PROVENANCE
    ByteWriter sec_prov;
    sec_prov.write_str(canonical.provenance.base_model_sha256);
    sec_prov.write_str(canonical.provenance.engine_git_commit);
    sec_prov.write_str(canonical.provenance.rego_parent_commit);
    sec_prov.write_str(canonical.provenance.model_arch);
    sec_prov.write_str(canonical.provenance.adapter_name);
    sec_prov.write_u64(canonical.provenance.generation_id);
    sec_prov.write_str(canonical.provenance.training_origin);
    sec_prov.write_u64(canonical.provenance.created_unix_utc);
    sec_prov.write_str(canonical.provenance.base_model_path_hint);

    // 2) Serialize SEC_DESCRIPTORS & SEC_TENSOR_PAYLOAD
    ByteWriter sec_desc;
    ByteWriter sec_tensors;
    const uint32_t num_layers = static_cast<uint32_t>(canonical.bank_snapshot.layers.size());
    sec_desc.write_u32(num_layers);
    sec_desc.write_u32(0u);

    uint64_t total_floats = 0;
    for (const auto& l : canonical.bank_snapshot.layers) {
        const uint64_t payload_off = static_cast<uint64_t>(sec_tensors.size());
        sec_desc.write_i32(l.desc.layer_idx);
        sec_desc.write_u32(static_cast<uint32_t>(l.desc.proj_kind));
        sec_desc.write_i32(l.desc.in_dim);
        sec_desc.write_i32(l.desc.out_dim);
        sec_desc.write_i32(l.desc.rank);
        sec_desc.write_f32(l.desc.alpha);
        sec_desc.write_u64(l.desc.init_seed);
        sec_desc.write_i32(l.desc.num_experts);
        sec_desc.write_u32(kDtypeCodeFp32);
        sec_desc.write_u64(payload_off);

        sec_tensors.write_f32_vec(l.a);
        sec_tensors.write_f32_vec(l.b);
        total_floats += l.a.size() + l.b.size();
        if (canonical.bank_snapshot.has_moments) {
            sec_tensors.write_f32_vec(l.m_a);
            sec_tensors.write_f32_vec(l.v_a);
            sec_tensors.write_f32_vec(l.m_b);
            sec_tensors.write_f32_vec(l.v_b);
            total_floats += l.m_a.size() + l.v_a.size() + l.m_b.size() + l.v_b.size();
        }
    }

    // 3) Serialize SEC_OPTIMIZER_META (exact 88 bytes)
    const auto rng_bytes = canonical.rng.serialize_bytes();
    ByteWriter sec_opt;
    sec_opt.write_u64(canonical.bank_snapshot.step);
    sec_opt.write_f32(canonical.opt_config.lr);
    sec_opt.write_f32(canonical.opt_config.beta1);
    sec_opt.write_f32(canonical.opt_config.beta2);
    sec_opt.write_f32(canonical.opt_config.eps);
    sec_opt.write_f32(canonical.opt_config.weight_decay);
    sec_opt.write_f32(canonical.opt_config.max_grad_norm);
    sec_opt.write_bytes(rng_bytes.data(), rng_bytes.size());
    sec_opt.write_u64(canonical.batch_cursor);
    sec_opt.write_u32(canonical.bank_snapshot.has_moments ? 1u : 0u);
    sec_opt.write_u32(0u);
    sec_opt.write_u64(0ULL);

    // Compute exact section offsets (all 8-byte aligned) and per-section SHA-256 digests.
    auto align8 = [](uint64_t x) -> uint64_t { return (x + 7ULL) & ~7ULL; };

    const uint64_t table_offset = kHeaderBytes;
    const uint64_t table_bytes  = kSectionCount * kSectionEntryBytes;

    SectionDirEntry dirs[kSectionCount]{};
    const ByteWriter* secs[kSectionCount] = {&sec_prov, &sec_desc, &sec_opt, &sec_tensors};
    const uint32_t    ids[kSectionCount]  = {kSecProvenance, kSecDescriptors, kSecOptimizerMeta, kSecTensorPayload};
    const uint64_t    cnts[kSectionCount] = {1ULL, num_layers, 1ULL, total_floats};

    uint64_t cursor = align8(table_offset + table_bytes);
    for (size_t i = 0; i < kSectionCount; ++i) {
        dirs[i].section_id    = ids[i];
        dirs[i].reserved      = 0u;
        dirs[i].offset        = cursor;
        dirs[i].length        = static_cast<uint64_t>(secs[i]->size());
        dirs[i].element_count = cnts[i];
        const auto digest = Sha256::hash_bytes(secs[i]->data(), secs[i]->size());
        std::memcpy(dirs[i].sha256, digest.data(), 32);
        cursor = align8(cursor + dirs[i].length);
    }
    const uint64_t body_bytes       = cursor;
    const uint64_t total_file_bytes = body_bytes + kTrailerBytes;

    // Serialize section directory table bytes.
    ByteWriter table_buf;
    table_buf.reserve(table_bytes);
    for (size_t i = 0; i < kSectionCount; ++i) {
        table_buf.write_u32(dirs[i].section_id);
        table_buf.write_u32(dirs[i].reserved);
        table_buf.write_u64(dirs[i].offset);
        table_buf.write_u64(dirs[i].length);
        table_buf.write_bytes(dirs[i].sha256, 32);
        table_buf.write_u64(dirs[i].element_count);
    }

    // Serialize fixed header prefix [0..71] and compute header_and_table_sha256.
    ByteWriter hdr_prefix;
    hdr_prefix.reserve(72);
    char magic_block[24]{};
    std::memcpy(magic_block, kCheckpointFormatMagic, std::strlen(kCheckpointFormatMagic));
    hdr_prefix.write_bytes(magic_block, 24);
    hdr_prefix.write_u32(kCheckpointFormatVersion);
    const uint32_t flags = kFlagFp32Only | (canonical.bank_snapshot.has_moments ? kFlagHasMoments : 0u);
    hdr_prefix.write_u32(flags);
    hdr_prefix.write_u64(total_file_bytes);
    hdr_prefix.write_u64(kHeaderBytes);
    hdr_prefix.write_u64(kSectionCount);
    hdr_prefix.write_u64(table_offset);
    hdr_prefix.write_u64(table_bytes);

    Sha256 hdr_table_hasher;
    hdr_table_hasher.update(hdr_prefix.data(), hdr_prefix.size());
    hdr_table_hasher.update(table_buf.data(), table_buf.size());
    const auto hdr_table_digest = hdr_table_hasher.finalize();

    // Assemble complete binary image in memory before atomic write.
    ByteWriter file_img;
    file_img.reserve(static_cast<size_t>(total_file_bytes));
    file_img.write_bytes(hdr_prefix.data(), hdr_prefix.size());
    file_img.write_bytes(hdr_table_digest.data(), 32);
    file_img.write_zeros(24);  // reserved[24]
    file_img.write_bytes(table_buf.data(), table_buf.size());
    file_img.pad_to_8();

    for (size_t i = 0; i < kSectionCount; ++i) {
        file_img.write_bytes(secs[i]->data(), secs[i]->size());
        file_img.pad_to_8();
    }

    const auto trailer_body_digest = Sha256::hash_bytes(file_img.data(), file_img.size());
    file_img.write_bytes(trailer_body_digest.data(), 32);
    file_img.write_bytes(kFooterMagic, 8);

    if (file_img.size() != total_file_bytes) {
        err = "internal serialization size mismatch";
        return CheckpointStatus::ERR_INVALID_FORMAT;
    }

    if (!write_bytes_atomic(ckpt_path, file_img.data(), file_img.size(), err)) {
        return CheckpointStatus::ERR_IO;
    }

    CheckpointIntegrityReport rep;
    rep.total_file_bytes          = total_file_bytes;
    rep.whole_file_disk_sha256    = Sha256::hash_hex(file_img.data(), file_img.size());
    rep.trailer_body_sha256       = Sha256::to_hex(trailer_body_digest.data());
    rep.header_and_table_sha256   = Sha256::to_hex(hdr_table_digest.data());
    rep.sec_provenance_sha256     = Sha256::to_hex(dirs[0].sha256);
    rep.sec_descriptors_sha256    = Sha256::to_hex(dirs[1].sha256);
    rep.sec_optimizer_meta_sha256 = Sha256::to_hex(dirs[2].sha256);
    rep.sec_tensor_payload_sha256 = Sha256::to_hex(dirs[3].sha256);

    if (write_manifest) {
        rep.manifest_path = ckpt_path + ".manifest.json";
        const std::string manifest_json = build_manifest_json(ckpt_path, canonical, rep);
        if (!write_bytes_atomic(rep.manifest_path, manifest_json.data(), manifest_json.size(), err)) {
            return CheckpointStatus::ERR_IO;
        }
    }

    if (out_report) *out_report = std::move(rep);
    err.clear();
    return CheckpointStatus::OK;
}

CheckpointStatus save_checkpoint_from_bank(const std::string& ckpt_path,
                                           const CheckpointProvenance& provenance,
                                           const AdamWConfig& opt_config,
                                           const DeterministicRng& rng,
                                           uint64_t batch_cursor,
                                           const LoraParamBank& bank,
                                           bool write_manifest,
                                           void* stream,
                                           CheckpointIntegrityReport* out_report,
                                           std::string& err) {
    CheckpointBundle bundle;
    bundle.provenance   = provenance;
    bundle.opt_config   = opt_config;
    bundle.rng          = rng;
    bundle.batch_cursor = batch_cursor;
    if (!bank.export_to_host(bundle.bank_snapshot, stream, err)) {
        return CheckpointStatus::ERR_CUDA;
    }
    return save_checkpoint_bundle(ckpt_path, bundle, write_manifest, out_report, err);
}

// ---------------- BSLT_LORA_CKPT_V1 Strict Staged Load ----------------

CheckpointStatus load_checkpoint_bundle(const std::string& ckpt_path,
                                        const LoadExpectation& expect,
                                        CheckpointBundle& out_bundle,
                                        CheckpointIntegrityReport* out_report,
                                        std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(ckpt_path);
    if (!fs::exists(p, ec) || ec) {
        err = "checkpoint file does not exist: " + ckpt_path;
        return CheckpointStatus::ERR_MISSING_FILE;
    }
    if (!fs::is_regular_file(p, ec) || ec) {
        err = "checkpoint path is not a regular file: " + ckpt_path;
        return CheckpointStatus::ERR_MISSING_FILE;
    }

    const uint64_t file_size = fs::file_size(p, ec);
    if (ec) {
        err = "cannot stat checkpoint file: " + ckpt_path;
        return CheckpointStatus::ERR_IO;
    }
    if (file_size < kHeaderBytes + kSectionCount * kSectionEntryBytes + kTrailerBytes) {
        err = "truncated checkpoint file (" + std::to_string(file_size) + " bytes)";
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }

    std::ifstream f(ckpt_path, std::ios::binary);
    if (!f) {
        err = "cannot open checkpoint file: " + ckpt_path;
        return CheckpointStatus::ERR_IO;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(file_size));
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(file_size))) {
        err = "truncated read from checkpoint file: " + ckpt_path;
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }

    // 1) Parse fixed header (128 bytes)
    ByteReader hr(raw.data(), kHeaderBytes);
    char magic_block[24]{};
    uint32_t version = 0, flags = 0;
    uint64_t total_file_bytes = 0, header_bytes = 0, section_count = 0, table_offset = 0, table_bytes = 0;
    uint8_t  hdr_table_sha[32]{};
    uint8_t  reserved[24]{};

    if (!hr.read_bytes(magic_block, 24) ||
        !hr.read_u32(version) || !hr.read_u32(flags) ||
        !hr.read_u64(total_file_bytes) || !hr.read_u64(header_bytes) ||
        !hr.read_u64(section_count) || !hr.read_u64(table_offset) || !hr.read_u64(table_bytes) ||
        !hr.read_bytes(hdr_table_sha, 32) || !hr.read_bytes(reserved, 24)) {
        err = "failed reading checkpoint header";
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }

    char expected_magic[24]{};
    std::memcpy(expected_magic, kCheckpointFormatMagic, std::strlen(kCheckpointFormatMagic));
    if (std::memcmp(magic_block, expected_magic, 24) != 0) {
        err = "invalid checkpoint magic (expected BSLT_LORA_CKPT_V1)";
        return CheckpointStatus::ERR_INVALID_FORMAT;
    }
    if (version != kCheckpointFormatVersion || header_bytes != kHeaderBytes ||
        section_count != kSectionCount || table_offset != kHeaderBytes ||
        table_bytes != kSectionCount * kSectionEntryBytes || !all_zeros(reserved, 24)) {
        err = "invalid checkpoint header version/layout";
        return CheckpointStatus::ERR_INVALID_FORMAT;
    }
    if ((flags & kFlagFp32Only) == 0u || (flags & ~kAllowedFlagsMask) != 0u) {
        err = "unsupported or non-FP32 checkpoint flags";
        return CheckpointStatus::ERR_INVALID_FORMAT;
    }
    if (total_file_bytes != file_size) {
        err = "checkpoint file size mismatch (actual=" + std::to_string(file_size) +
              ", header=" + std::to_string(total_file_bytes) + "); truncated or interrupted write";
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }

    // 2) Verify footer magic & whole-file trailer SHA-256 BEFORE parsing payload
    const uint64_t body_bytes = file_size - kTrailerBytes;
    if (std::memcmp(raw.data() + body_bytes + 32, kFooterMagic, 8) != 0) {
        err = "missing or corrupted BSLT_END footer magic";
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }
    const auto computed_body_sha = Sha256::hash_bytes(raw.data(), static_cast<size_t>(body_bytes));
    if (std::memcmp(computed_body_sha.data(), raw.data() + body_bytes, 32) != 0) {
        err = "whole-file SHA-256 checksum mismatch (corrupted checkpoint)";
        return CheckpointStatus::ERR_CHECKSUM_MISMATCH;
    }

    // 3) Verify header + section table SHA-256
    Sha256 ht_hasher;
    ht_hasher.update(raw.data(), 72);
    ht_hasher.update(raw.data() + table_offset, static_cast<size_t>(table_bytes));
    const auto computed_ht_sha = ht_hasher.finalize();
    if (std::memcmp(computed_ht_sha.data(), hdr_table_sha, 32) != 0) {
        err = "header/section-table SHA-256 mismatch";
        return CheckpointStatus::ERR_CHECKSUM_MISMATCH;
    }

    // 4) Parse & verify all 4 section entries + per-section SHA-256s + zero padding
    ByteReader tr(raw.data() + table_offset, static_cast<size_t>(table_bytes));
    SectionDirEntry dirs[kSectionCount]{};
    const uint32_t expected_ids[kSectionCount] = {
        kSecProvenance, kSecDescriptors, kSecOptimizerMeta, kSecTensorPayload
    };

    auto align8 = [](uint64_t x) -> uint64_t { return (x + 7ULL) & ~7ULL; };
    uint64_t expected_off = align8(table_offset + table_bytes);

    for (size_t i = 0; i < kSectionCount; ++i) {
        auto& d = dirs[i];
        if (!tr.read_u32(d.section_id) || !tr.read_u32(d.reserved) ||
            !tr.read_u64(d.offset) || !tr.read_u64(d.length) ||
            !tr.read_bytes(d.sha256, 32) || !tr.read_u64(d.element_count)) {
            err = "truncated section directory entry";
            return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
        }
        if (d.section_id != expected_ids[i] || d.reserved != 0u || d.offset != expected_off ||
            d.offset > body_bytes || d.length > body_bytes - d.offset) {
            err = "invalid section bounds or order in directory entry " + std::to_string(i);
            return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
        }
        const auto sec_sha = Sha256::hash_bytes(raw.data() + d.offset, static_cast<size_t>(d.length));
        if (std::memcmp(sec_sha.data(), d.sha256, 32) != 0) {
            err = "section " + std::to_string(d.section_id) + " SHA-256 checksum mismatch";
            return CheckpointStatus::ERR_CHECKSUM_MISMATCH;
        }
        const uint64_t next_off = align8(d.offset + d.length);
        if (next_off > body_bytes || !all_zeros(raw.data() + d.offset + d.length, static_cast<size_t>(next_off - (d.offset + d.length)))) {
            err = "non-zero padding after section " + std::to_string(d.section_id);
            return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
        }
        expected_off = next_off;
    }
    if (expected_off != body_bytes) {
        err = "unexpected trailing bytes between last section and trailer";
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }

    // 5) Decode into a completely isolated staged CheckpointBundle
    CheckpointBundle staged;

    // 5a) Provenance section
    {
        ByteReader pr(raw.data() + dirs[0].offset, static_cast<size_t>(dirs[0].length));
        if (!pr.read_str(staged.provenance.base_model_sha256) ||
            !pr.read_str(staged.provenance.engine_git_commit) ||
            !pr.read_str(staged.provenance.rego_parent_commit) ||
            !pr.read_str(staged.provenance.model_arch) ||
            !pr.read_str(staged.provenance.adapter_name) ||
            !pr.read_u64(staged.provenance.generation_id) ||
            !pr.read_str(staged.provenance.training_origin) ||
            !pr.read_u64(staged.provenance.created_unix_utc) ||
            !pr.read_str(staged.provenance.base_model_path_hint) ||
            pr.remaining() != 0) {
            err = "malformed SEC_PROVENANCE payload";
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
        if (!Sha256::is_valid_hex64(staged.provenance.base_model_sha256)) {
            err = "malformed base_model_sha256 in provenance";
            return CheckpointStatus::ERR_BASE_MODEL_MISMATCH;
        }
        if (!expect.expected_base_model_sha256.empty() &&
            staged.provenance.base_model_sha256 != expect.expected_base_model_sha256) {
            err = "base_model_sha256 mismatch: file=" + staged.provenance.base_model_sha256 +
                  ", expected=" + expect.expected_base_model_sha256;
            return CheckpointStatus::ERR_BASE_MODEL_MISMATCH;
        }
        if (!expect.expected_model_arch.empty() &&
            staged.provenance.model_arch != expect.expected_model_arch) {
            err = "model_arch mismatch: file=" + staged.provenance.model_arch +
                  ", expected=" + expect.expected_model_arch;
            return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
        }
        if (!expect.expected_training_origin.empty() &&
            staged.provenance.training_origin != expect.expected_training_origin) {
            err = "training_origin mismatch: file=" + staged.provenance.training_origin +
                  ", expected=" + expect.expected_training_origin;
            return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
        }
        if (!expect.expected_rego_parent_commit.empty() &&
            staged.provenance.rego_parent_commit != expect.expected_rego_parent_commit) {
            err = "rego_parent_commit mismatch: file=" + staged.provenance.rego_parent_commit +
                  ", expected=" + expect.expected_rego_parent_commit;
            return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
        }
        if (!is_valid_adapter_name(staged.provenance.adapter_name) ||
            staged.provenance.generation_id == 0ULL ||
            staged.provenance.engine_git_commit.empty()) {
            err = "invalid adapter_name, generation_id, or engine_git_commit in provenance";
            return CheckpointStatus::ERR_PROVENANCE_MISMATCH;
        }
    }

    // 5b) Optimizer metadata section
    uint32_t has_moments_u32 = 0;
    {
        ByteReader ordr(raw.data() + dirs[2].offset, static_cast<size_t>(dirs[2].length));
        uint8_t  rng_bytes[DeterministicRng::kStateBytes]{};
        uint32_t opt_res = 0;
        uint64_t opt_res2 = 0;
        if (!ordr.read_u64(staged.bank_snapshot.step) ||
            !ordr.read_f32(staged.opt_config.lr) ||
            !ordr.read_f32(staged.opt_config.beta1) ||
            !ordr.read_f32(staged.opt_config.beta2) ||
            !ordr.read_f32(staged.opt_config.eps) ||
            !ordr.read_f32(staged.opt_config.weight_decay) ||
            !ordr.read_f32(staged.opt_config.max_grad_norm) ||
            !ordr.read_bytes(rng_bytes, DeterministicRng::kStateBytes) ||
            !ordr.read_u64(staged.batch_cursor) ||
            !ordr.read_u32(has_moments_u32) ||
            !ordr.read_u32(opt_res) ||
            !ordr.read_u64(opt_res2) ||
            ordr.remaining() != 0 || opt_res != 0u || opt_res2 != 0ULL) {
            err = "malformed SEC_OPTIMIZER_META payload";
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
        if (has_moments_u32 != 0u && has_moments_u32 != 1u) {
            err = "invalid has_moments flag in SEC_OPTIMIZER_META";
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
        const bool flag_has_moments = (flags & kFlagHasMoments) != 0u;
        if ((has_moments_u32 == 1u) != flag_has_moments) {
            err = "has_moments header/section mismatch";
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
        staged.bank_snapshot.has_moments = flag_has_moments;
        if (expect.require_optimizer_state && !staged.bank_snapshot.has_moments) {
            err = "checkpoint lacks optimizer moment state required for training resume";
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
        if (!validate_adamw_config(staged.opt_config, err)) {
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
        if (!DeterministicRng::deserialize_bytes(rng_bytes, staged.rng, err)) {
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
    }

    // 5c) Descriptors section
    std::vector<uint64_t> tensor_offsets;
    std::vector<LayerTargetDesc> descs;
    {
        ByteReader dr(raw.data() + dirs[1].offset, static_cast<size_t>(dirs[1].length));
        uint32_t num_layers = 0, desc_res = 0;
        if (!dr.read_u32(num_layers) || !dr.read_u32(desc_res) ||
            desc_res != 0u || num_layers == 0u || num_layers > kMaxLayers) {
            err = "invalid layer count in SEC_DESCRIPTORS";
            return CheckpointStatus::ERR_SHAPE_MISMATCH;
        }
        descs.resize(num_layers);
        tensor_offsets.resize(num_layers);
        for (uint32_t i = 0; i < num_layers; ++i) {
            uint32_t pk = 0, dtype_code = 0;
            auto& d = descs[i];
            if (!dr.read_i32(d.layer_idx) || !dr.read_u32(pk) ||
                !dr.read_i32(d.in_dim) || !dr.read_i32(d.out_dim) ||
                !dr.read_i32(d.rank) || !dr.read_f32(d.alpha) ||
                !dr.read_u64(d.init_seed) || !dr.read_i32(d.num_experts) ||
                !dr.read_u32(dtype_code) || !dr.read_u64(tensor_offsets[i])) {
                err = "truncated descriptor entry " + std::to_string(i);
                return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
            }
            if (dtype_code != kDtypeCodeFp32) {
                err = "forbidden non-FP32 tensor dtype_code " + std::to_string(dtype_code);
                return CheckpointStatus::ERR_INVALID_FORMAT;
            }
            if (pk > static_cast<uint32_t>(ProjKind::ExpertDown)) {
                err = "invalid proj_kind " + std::to_string(pk);
                return CheckpointStatus::ERR_SHAPE_MISMATCH;
            }
            d.proj_kind = static_cast<ProjKind>(pk);
        }
        if (dr.remaining() != 0) {
            err = "trailing bytes in SEC_DESCRIPTORS";
            return CheckpointStatus::ERR_INVALID_FORMAT;
        }
    }

    if (!validate_layer_descs(descs, expect.validate_qwen4_a3b_geometry, err)) {
        return CheckpointStatus::ERR_SHAPE_MISMATCH;
    }

    // Check expected_layers match BEFORE reading tensors.
    if (!expect.expected_layers.empty()) {
        std::vector<LayerTargetDesc> exp_sorted = expect.expected_layers;
        std::sort(exp_sorted.begin(), exp_sorted.end(), [](const LayerTargetDesc& x, const LayerTargetDesc& y) {
            if (x.layer_idx != y.layer_idx) return x.layer_idx < y.layer_idx;
            return static_cast<uint32_t>(x.proj_kind) < static_cast<uint32_t>(y.proj_kind);
        });
        if (descs.size() != exp_sorted.size()) {
            err = "layer count mismatch: file=" + std::to_string(descs.size()) +
                  ", expected=" + std::to_string(exp_sorted.size());
            return CheckpointStatus::ERR_SHAPE_MISMATCH;
        }
        for (size_t i = 0; i < descs.size(); ++i) {
            if (!descs[i].same_geometry(exp_sorted[i])) {
                err = "layer/rank/dim mismatch at index " + std::to_string(i) +
                      " (file layer=" + std::to_string(descs[i].layer_idx) +
                      " rank=" + std::to_string(descs[i].rank) +
                      ", expected layer=" + std::to_string(exp_sorted[i].layer_idx) +
                      " rank=" + std::to_string(exp_sorted[i].rank) + ")";
                return CheckpointStatus::ERR_SHAPE_MISMATCH;
            }
        }
    }

    // 5d) Tensor payload section
    if (dirs[1].element_count != static_cast<uint64_t>(descs.size()) ||
        dirs[3].element_count * sizeof(float) != dirs[3].length) {
        err = "section directory element_count mismatch";
        return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
    }
    {
        ByteReader trd(raw.data() + dirs[3].offset, static_cast<size_t>(dirs[3].length));
        staged.bank_snapshot.layers.resize(descs.size());
        for (size_t i = 0; i < descs.size(); ++i) {
            if (trd.pos() != tensor_offsets[i]) {
                err = "tensor offset mismatch at layer index " + std::to_string(i);
                return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
            }
            auto& dst = staged.bank_snapshot.layers[i];
            dst.desc  = descs[i];
            const size_t na = descs[i].a_numel();
            const size_t nb = descs[i].b_numel();
            if (!trd.read_f32_vec(dst.a, na) || !trd.read_f32_vec(dst.b, nb)) {
                err = "truncated A/B tensor payload at layer index " + std::to_string(i);
                return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
            }
            if (staged.bank_snapshot.has_moments) {
                if (!trd.read_f32_vec(dst.m_a, na) || !trd.read_f32_vec(dst.v_a, na) ||
                    !trd.read_f32_vec(dst.m_b, nb) || !trd.read_f32_vec(dst.v_b, nb)) {
                    err = "truncated optimizer moment payload at layer index " + std::to_string(i);
                    return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
                }
            }
        }
        if (trd.remaining() != 0) {
            err = "trailing unconsumed bytes in SEC_TENSOR_PAYLOAD";
            return CheckpointStatus::ERR_TRUNCATED_OR_CORRUPT;
        }
    }

    // 5e) Validate every single float is finite and v moments are non-negative.
    if (!validate_host_snapshot(staged.bank_snapshot, expect.validate_qwen4_a3b_geometry, err)) {
        return CheckpointStatus::ERR_NONFINITE_TENSOR;
    }

    // All verification checks passed -- commit atomically!
    if (out_report) {
        CheckpointIntegrityReport rep;
        rep.total_file_bytes          = total_file_bytes;
        rep.whole_file_disk_sha256    = Sha256::hash_hex(raw.data(), raw.size());
        rep.trailer_body_sha256       = Sha256::to_hex(computed_body_sha.data());
        rep.header_and_table_sha256   = Sha256::to_hex(computed_ht_sha.data());
        rep.sec_provenance_sha256     = Sha256::to_hex(dirs[0].sha256);
        rep.sec_descriptors_sha256    = Sha256::to_hex(dirs[1].sha256);
        rep.sec_optimizer_meta_sha256 = Sha256::to_hex(dirs[2].sha256);
        rep.sec_tensor_payload_sha256 = Sha256::to_hex(dirs[3].sha256);
        *out_report = std::move(rep);
    }

    out_bundle = std::move(staged);
    err.clear();
    return CheckpointStatus::OK;
}

CheckpointStatus load_checkpoint_into_bank(const std::string& ckpt_path,
                                           const LoadExpectation& expect,
                                           LoraParamBank& live_bank,
                                           CheckpointProvenance& out_provenance,
                                           AdamWConfig& out_opt_config,
                                           DeterministicRng& out_rng,
                                           uint64_t& out_batch_cursor,
                                           void* stream,
                                           CheckpointIntegrityReport* out_report,
                                           std::string& err) {
    // If live_bank is already initialized and caller didn't override expected_layers, lock geometry to live_bank!
    LoadExpectation eff_expect = expect;
    const bool lock_to_live = live_bank.initialized();
    if (lock_to_live && eff_expect.expected_layers.empty()) {
        eff_expect.expected_layers = live_bank.descriptors();
    }

    CheckpointBundle staged_bundle;
    CheckpointIntegrityReport staged_report;
    const CheckpointStatus st = load_checkpoint_bundle(ckpt_path, eff_expect, staged_bundle, &staged_report, err);
    if (st != CheckpointStatus::OK) {
        return st;
    }

    // Upload into separate staged GPU arenas and atomically swap ONLY after CUDA sync succeeds!
    if (!live_bank.atomic_load_from_host(staged_bundle.bank_snapshot,
                                         eff_expect.validate_qwen4_a3b_geometry,
                                         /*require_matching_geometry=*/lock_to_live,
                                         stream,
                                         err)) {
        return CheckpointStatus::ERR_CUDA;
    }

    out_provenance   = std::move(staged_bundle.provenance);
    out_opt_config   = staged_bundle.opt_config;
    out_rng          = staged_bundle.rng;
    out_batch_cursor = staged_bundle.batch_cursor;
    if (out_report) *out_report = std::move(staged_report);
    err.clear();
    return CheckpointStatus::OK;
}

// ---------------- ReGo-Compatible PEFT Inference Snapshot Export ----------------

CheckpointStatus export_rego_peft_snapshot(const std::string& out_dir,
                                           const CheckpointBundle& bundle,
                                           PeftExportReport* out_report,
                                           std::string& err) {
    if (!validate_host_snapshot(bundle.bank_snapshot, /*check_qwen4_a3b=*/true, err)) {
        return CheckpointStatus::ERR_SHAPE_MISMATCH;
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        err = "cannot create PEFT snapshot directory '" + out_dir + "': " + ec.message();
        return CheckpointStatus::ERR_IO;
    }

    // Sort layers canonically to match ReGo Adapter::projections order.
    std::vector<const LoraLayerHostState*> layers;
    layers.reserve(bundle.bank_snapshot.layers.size());
    for (const auto& l : bundle.bank_snapshot.layers) layers.push_back(&l);
    std::sort(layers.begin(), layers.end(), [](const LoraLayerHostState* x, const LoraLayerHostState* y) {
        if (x->desc.layer_idx != y->desc.layer_idx) return x->desc.layer_idx < y->desc.layer_idx;
        return static_cast<uint32_t>(x->desc.proj_kind) < static_cast<uint32_t>(y->desc.proj_kind);
    });

    const int32_t default_rank  = layers[0]->desc.rank;
    const float   default_alpha = layers[0]->desc.alpha;

    std::vector<std::string> target_modules;
    std::vector<std::string> target_parameters;
    std::vector<std::pair<std::string, int32_t>> rank_patterns;
    std::vector<std::pair<std::string, float>>   alpha_patterns;

    for (const auto* lp : layers) {
        const auto& d = lp->desc;
        const std::string path = "model.language_model.layers." + std::to_string(d.layer_idx) +
                                 "." + proj_kind_module_name(d.proj_kind);
        if (d.proj_kind == ProjKind::ExpertDown) {
            target_parameters.push_back(path);
        } else {
            target_modules.push_back(path);
        }
        if (d.rank != default_rank) rank_patterns.emplace_back(path, d.rank);
        if (d.alpha != default_alpha) alpha_patterns.emplace_back(path, d.alpha);
    }

    // 1) Build adapter_config.json strictly conforming to rego_src/src/models/qwen4exp/lora/peft.cpp
    std::ostringstream cfg;
    cfg << "{\n";
    cfg << "  \"peft_type\": \"LORA\",\n";
    cfg << "  \"base_model_name_or_path\": \"Qwen/Qwen4-35B-A3B\",\n";
    cfg << "  \"bias\": \"none\",\n";
    cfg << "  \"init_lora_weights\": true,\n";
    cfg << "  \"lora_dropout\": 0,\n";
    cfg << "  \"r\": " << default_rank << ",\n";
    cfg << "  \"lora_alpha\": " << json_float(default_alpha) << ",\n";

    cfg << "  \"rank_pattern\": {";
    for (size_t i = 0; i < rank_patterns.size(); ++i) {
        if (i) cfg << ", ";
        cfg << json_escape(rank_patterns[i].first) << ": " << rank_patterns[i].second;
    }
    cfg << "},\n";

    cfg << "  \"alpha_pattern\": {";
    for (size_t i = 0; i < alpha_patterns.size(); ++i) {
        if (i) cfg << ", ";
        cfg << json_escape(alpha_patterns[i].first) << ": " << json_float(alpha_patterns[i].second);
    }
    cfg << "},\n";

    cfg << "  \"target_modules\": [";
    for (size_t i = 0; i < target_modules.size(); ++i) {
        if (i) cfg << ", ";
        cfg << json_escape(target_modules[i]);
    }
    cfg << "]";
    if (!target_parameters.empty()) {
        cfg << ",\n  \"target_parameters\": [";
        for (size_t i = 0; i < target_parameters.size(); ++i) {
            if (i) cfg << ", ";
            cfg << json_escape(target_parameters[i]);
        }
        cfg << "]";
    }
    cfg << "\n}\n";
    const std::string cfg_str = cfg.str();

    // 2) Build adapter_model.safetensors (strictly F32, ZERO BF16)
    ByteWriter tensor_data;
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{"
        << "\"format\":\"pt\","
        << "\"basalt_base_model_sha256\":" << json_escape(bundle.provenance.base_model_sha256) << ","
        << "\"basalt_rego_parent_commit\":" << json_escape(bundle.provenance.rego_parent_commit) << ","
        << "\"basalt_model_arch\":" << json_escape(bundle.provenance.model_arch) << ","
        << "\"basalt_adapter_name\":" << json_escape(bundle.provenance.adapter_name) << ","
        << "\"basalt_generation_id\":" << json_escape(std::to_string(bundle.provenance.generation_id)) << ","
        << "\"basalt_training_origin\":" << json_escape(bundle.provenance.training_origin) << ","
        << "\"basalt_step\":" << json_escape(std::to_string(bundle.bank_snapshot.step))
        << "}";

    for (const auto* lp : layers) {
        const auto& d = lp->desc;
        const bool is_routed = (d.proj_kind == ProjKind::ExpertDown);
        // ReGo peft.cpp:356 maps ExpertDown tensor stem to "mlp.experts" (not "mlp.experts.down_proj").
        const std::string stem = "base_model.model.model.language_model.layers." +
                                 std::to_string(d.layer_idx) + "." +
                                 (is_routed ? std::string("mlp.experts")
                                            : std::string(proj_kind_module_name(d.proj_kind)));
        const int32_t packed_rank = d.rank * d.num_experts;

        // Tensor A: [packed_rank, in_dim] F32
        const uint64_t a_begin = static_cast<uint64_t>(tensor_data.size());
        tensor_data.write_f32_vec(lp->a);
        const uint64_t a_end = static_cast<uint64_t>(tensor_data.size());
        hdr << "," << json_escape(stem + ".lora_A.weight")
            << ":{\"dtype\":\"F32\",\"shape\":[" << packed_rank << "," << d.in_dim
            << "],\"data_offsets\":[" << a_begin << "," << a_end << "]}";

        // Tensor B: [out_dim, packed_rank] F32
        // For ExpertDown, ReGo peft.cpp:385-408 expects B interleaved as [out_dim, rank, expert].
        const uint64_t b_begin = static_cast<uint64_t>(tensor_data.size());
        if (!is_routed) {
            tensor_data.write_f32_vec(lp->b);
        } else {
            const size_t E = static_cast<size_t>(d.num_experts);
            const size_t O = static_cast<size_t>(d.out_dim);
            const size_t R = static_cast<size_t>(d.rank);
            std::vector<float> interleaved(O * R * E);
            for (size_t o = 0; o < O; ++o) {
                for (size_t r = 0; r < R; ++r) {
                    for (size_t e = 0; e < E; ++e) {
                        interleaved[(o * R + r) * E + e] = lp->b[(e * O + o) * R + r];
                    }
                }
            }
            tensor_data.write_f32_vec(interleaved);
        }
        const uint64_t b_end = static_cast<uint64_t>(tensor_data.size());
        hdr << "," << json_escape(stem + ".lora_B.weight")
            << ":{\"dtype\":\"F32\",\"shape\":[" << d.out_dim << "," << packed_rank
            << "],\"data_offsets\":[" << b_begin << "," << b_end << "]}";
    }
    hdr << "}";

    std::string hdr_str = hdr.str();
    while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');

    ByteWriter st_file;
    st_file.reserve(8 + hdr_str.size() + tensor_data.size());
    st_file.write_u64(static_cast<uint64_t>(hdr_str.size()));
    st_file.write_bytes(hdr_str.data(), hdr_str.size());
    st_file.write_bytes(tensor_data.data(), tensor_data.size());

    const std::filesystem::path dir(out_dir);
    const std::string cfg_path  = (dir / "adapter_config.json").string();
    const std::string st_path   = (dir / "adapter_model.safetensors").string();
    const std::string prov_path = (dir / "basalt_provenance.json").string();

    if (!write_bytes_atomic(cfg_path, cfg_str.data(), cfg_str.size(), err)) {
        return CheckpointStatus::ERR_IO;
    }
    if (!write_bytes_atomic(st_path, st_file.data(), st_file.size(), err)) {
        return CheckpointStatus::ERR_IO;
    }

    const std::string cfg_sha = Sha256::hash_hex(cfg_str.data(), cfg_str.size());
    const std::string st_sha  = Sha256::hash_hex(st_file.data(), st_file.size());

    std::ostringstream prov;
    prov << "{\n"
         << "  \"snapshot_type\": \"rego_peft_fp32_immutable\",\n"
         << "  \"dtype\": \"F32\",\n"
         << "  \"bf16_used\": false,\n"
         << "  \"base_model_sha256\": " << json_escape(bundle.provenance.base_model_sha256) << ",\n"
         << "  \"engine_git_commit\": " << json_escape(bundle.provenance.engine_git_commit) << ",\n"
         << "  \"rego_parent_commit\": " << json_escape(bundle.provenance.rego_parent_commit) << ",\n"
         << "  \"model_arch\": " << json_escape(bundle.provenance.model_arch) << ",\n"
         << "  \"adapter_name\": " << json_escape(bundle.provenance.adapter_name) << ",\n"
         << "  \"generation_id\": " << bundle.provenance.generation_id << ",\n"
         << "  \"training_origin\": " << json_escape(bundle.provenance.training_origin) << ",\n"
         << "  \"step\": " << bundle.bank_snapshot.step << ",\n"
         << "  \"adapter_config_sha256\": " << json_escape(cfg_sha) << ",\n"
         << "  \"adapter_model_safetensors_sha256\": " << json_escape(st_sha) << ",\n"
         << "  \"adapter_model_safetensors_bytes\": " << st_file.size() << "\n"
         << "}\n";
    const std::string prov_str = prov.str();

    if (!write_bytes_atomic(prov_path, prov_str.data(), prov_str.size(), err)) {
        return CheckpointStatus::ERR_IO;
    }

    if (out_report) {
        out_report->dir_path          = out_dir;
        out_report->config_sha256     = cfg_sha;
        out_report->safetensors_sha256 = st_sha;
        out_report->provenance_sha256 = Sha256::hash_hex(prov_str.data(), prov_str.size());
        out_report->safetensors_bytes = static_cast<uint64_t>(st_file.size());
    }

    err.clear();
    return CheckpointStatus::OK;
}

// ---------------- Live Bank State Digest ----------------

bool compute_bank_state_sha256(const LoraParamBank& bank,
                               void* stream,
                               std::string& out_hex,
                               std::string& err) {
    LoraBankHostSnapshot snap;
    if (!bank.export_to_host(snap, stream, err)) return false;

    Sha256 h;
    ByteWriter meta;
    meta.write_u64(snap.step);
    meta.write_u32(snap.has_moments ? 1u : 0u);
    meta.write_u32(static_cast<uint32_t>(snap.layers.size()));
    h.update(meta.data(), meta.size());

    for (const auto& l : snap.layers) {
        ByteWriter dw;
        dw.write_i32(l.desc.layer_idx);
        dw.write_u32(static_cast<uint32_t>(l.desc.proj_kind));
        dw.write_i32(l.desc.in_dim);
        dw.write_i32(l.desc.out_dim);
        dw.write_i32(l.desc.rank);
        dw.write_f32(l.desc.alpha);
        dw.write_u64(l.desc.init_seed);
        dw.write_i32(l.desc.num_experts);
        h.update(dw.data(), dw.size());

        if (!l.a.empty()) h.update(l.a.data(), l.a.size() * sizeof(float));
        if (!l.b.empty()) h.update(l.b.data(), l.b.size() * sizeof(float));
        if (snap.has_moments) {
            if (!l.m_a.empty()) h.update(l.m_a.data(), l.m_a.size() * sizeof(float));
            if (!l.v_a.empty()) h.update(l.v_a.data(), l.v_a.size() * sizeof(float));
            if (!l.m_b.empty()) h.update(l.m_b.data(), l.m_b.size() * sizeof(float));
            if (!l.v_b.empty()) h.update(l.v_b.data(), l.v_b.size() * sizeof(float));
        }
    }

    const auto d = h.finalize();
    out_hex = Sha256::to_hex(d.data());
    return true;
}

}  // namespace basalt::models::qwen4exp::lora::train
