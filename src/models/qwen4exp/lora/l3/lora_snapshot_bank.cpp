#include "lora_snapshot_bank.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace basalt::models::qwen4exp::lora::l3 {
namespace {

// Self-contained FIPS 180-4 SHA-256 implementation (zero external library dependency).
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bytes_ = 0;
    }

    void update(const void* data, std::size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes_ += len;
        while (len > 0) {
            const std::size_t take = std::min<std::size_t>(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t total_bits = total_bytes_ * 8ull;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0x00u;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xffu);
        }
        update(len_be, 8);

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t w : h_) {
            oss << std::setw(8) << w;
        }
        return oss.str();
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) {
        static constexpr std::array<uint32_t, 64> kK = {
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
            const uint32_t temp1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    std::size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

bool check_cuda(cudaError_t err, const char* op, std::string& out_err) {
    if (err == cudaSuccess) {
        return true;
    }
    out_err = std::string("ERR cuda_error ") + op + ": " + cudaGetErrorString(err);
    return false;
}

std::size_t align_floats(std::size_t count) noexcept {
    // Align each tensor allocation to 64 floats (256 bytes) for optimal coalescing on Blackwell sm_120.
    constexpr std::size_t kAlign = 64;
    return ((count + kAlign - 1) / kAlign) * kAlign;
}

}  // namespace

std::atomic<int64_t> AdapterSnapshot::live_non_base_instances_{0};

std::string compute_working_copy_sha256(const TrainingWorkingCopy& wc) {
    Sha256 hasher;
    const uint64_t ord_n = wc.ordinary.size();
    hasher.update(&ord_n, sizeof(ord_n));
    for (const auto& f : wc.ordinary) {
        const int32_t tgt = static_cast<int32_t>(f.target);
        hasher.update(&f.layer, sizeof(f.layer));
        hasher.update(&tgt, sizeof(tgt));
        hasher.update(&f.rank, sizeof(f.rank));
        hasher.update(&f.in_dim, sizeof(f.in_dim));
        hasher.update(&f.out_dim, sizeof(f.out_dim));
        hasher.update(&f.scale, sizeof(f.scale));
        if (!f.a.empty()) hasher.update(f.a.data(), f.a.size() * sizeof(float));
        if (!f.b.empty()) hasher.update(f.b.data(), f.b.size() * sizeof(float));
    }
    const uint64_t rt_n = wc.routed.size();
    hasher.update(&rt_n, sizeof(rt_n));
    for (const auto& r : wc.routed) {
        hasher.update(&r.layer, sizeof(r.layer));
        hasher.update(&r.rank, sizeof(r.rank));
        hasher.update(&r.in_dim, sizeof(r.in_dim));
        hasher.update(&r.out_dim, sizeof(r.out_dim));
        hasher.update(&r.scale, sizeof(r.scale));
        const uint64_t e_n = r.expert_ids.size();
        hasher.update(&e_n, sizeof(e_n));
        if (!r.expert_ids.empty()) hasher.update(r.expert_ids.data(), r.expert_ids.size() * sizeof(int32_t));
        if (!r.a.empty()) hasher.update(r.a.data(), r.a.size() * sizeof(float));
        if (!r.b.empty()) hasher.update(r.b.data(), r.b.size() * sizeof(float));
    }
    return hasher.final_hex();
}

AdapterSnapshot::~AdapterSnapshot() {
    if (d_weight_arena_) cudaFree(d_weight_arena_);
    if (d_ordinary_) cudaFree(d_ordinary_);
    if (d_routed_) cudaFree(d_routed_);
    if (d_routed_maps_) cudaFree(d_routed_maps_);
    if (!is_base_) {
        live_non_base_instances_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

HostRoutedExpertView AdapterSnapshot::host_routed_expert(int layer, int expert_id) const noexcept {
    if (is_base_ || layer < 0 || layer >= kLayers || expert_id < 0 || expert_id >= kExperts) {
        return {};
    }
    if (static_cast<std::size_t>(layer) >= host_routed_layers_.size()) {
        return {};
    }
    const auto& rl = host_routed_layers_[static_cast<std::size_t>(layer)];
    if (rl.rank <= 0 || rl.expert_to_dense.empty()) {
        return {};
    }
    const int32_t dense_idx = rl.expert_to_dense[static_cast<std::size_t>(expert_id)];
    if (dense_idx < 0) {
        return {};
    }
    const std::size_t a_stride = static_cast<std::size_t>(rl.rank) * static_cast<std::size_t>(rl.in_dim);
    const std::size_t b_stride = static_cast<std::size_t>(rl.out_dim) * static_cast<std::size_t>(rl.rank);
    HostRoutedExpertView view;
    view.a = rl.a.data() + static_cast<std::size_t>(dense_idx) * a_stride;
    view.b = rl.b.data() + static_cast<std::size_t>(dense_idx) * b_stride;
    view.rank = rl.rank;
    view.scale = rl.scale;
    view.in_dim = rl.in_dim;
    view.out_dim = rl.out_dim;
    return view;
}

std::shared_ptr<const AdapterSnapshot> AdapterSnapshot::create_base() {
    std::shared_ptr<AdapterSnapshot> snap(new AdapterSnapshot());
    snap->adapter_id_ = 0;
    snap->adapter_name_ = "BASE";
    snap->generation_id_ = 0;
    snap->weights_sha256_ = "0000000000000000000000000000000000000000000000000000000000000000";
    snap->is_base_ = true;
    snap->vram_bytes_ = 0;
    return snap;
}

std::shared_ptr<const AdapterSnapshot> AdapterSnapshot::create_from_working_copy(
    uint32_t adapter_id,
    const std::string& adapter_name,
    uint64_t generation_id,
    const TrainingWorkingCopy& wc,
    std::string& err) {
    // 1. Validate dimensions and compute total flat FP32 weight arena size.
    std::size_t total_floats = 0;
    int32_t max_ord_rank = 0;
    int32_t max_rt_rank = 0;
    std::array<bool, kOrdinarySlots> seen_ord{};
    std::array<bool, kLayers> seen_rt{};

    for (const auto& f : wc.ordinary) {
        const int slot = ordinary_slot_index(f.layer, f.target);
        if (slot < 0 || slot >= kOrdinarySlots) {
            err = "ERR invalid_ordinary_slot layer=" + std::to_string(f.layer);
            return nullptr;
        }
        if (seen_ord[static_cast<std::size_t>(slot)]) {
            err = "ERR duplicate_ordinary_slot slot=" + std::to_string(slot);
            return nullptr;
        }
        if (f.rank <= 0 || f.rank > kMaxRank || f.in_dim <= 0 || f.out_dim <= 0) {
            err = "ERR invalid_ordinary_dims";
            return nullptr;
        }
        const std::size_t expect_a = static_cast<std::size_t>(f.rank) * static_cast<std::size_t>(f.in_dim);
        const std::size_t expect_b = static_cast<std::size_t>(f.out_dim) * static_cast<std::size_t>(f.rank);
        if (f.a.size() != expect_a || f.b.size() != expect_b) {
            err = "ERR ordinary_tensor_size_mismatch";
            return nullptr;
        }
        seen_ord[static_cast<std::size_t>(slot)] = true;
        total_floats += align_floats(expect_a) + align_floats(expect_b);
        max_ord_rank = std::max(max_ord_rank, f.rank);
    }

    std::size_t routed_layer_count = 0;
    for (const auto& r : wc.routed) {
        if (r.layer < 0 || r.layer >= kLayers) {
            err = "ERR invalid_routed_layer";
            return nullptr;
        }
        if (seen_rt[static_cast<std::size_t>(r.layer)]) {
            err = "ERR duplicate_routed_layer";
            return nullptr;
        }
        if (r.rank <= 0 || r.rank > kMaxRank || r.in_dim <= 0 || r.out_dim <= 0 || r.expert_ids.empty()) {
            err = "ERR invalid_routed_dims";
            return nullptr;
        }
        std::array<bool, kExperts> seen_e{};
        for (int32_t eid : r.expert_ids) {
            if (eid < 0 || eid >= kExperts || seen_e[static_cast<std::size_t>(eid)]) {
                err = "ERR invalid_or_duplicate_expert_id";
                return nullptr;
            }
            seen_e[static_cast<std::size_t>(eid)] = true;
        }
        const std::size_t ne = r.expert_ids.size();
        const std::size_t expect_a = ne * static_cast<std::size_t>(r.rank) * static_cast<std::size_t>(r.in_dim);
        const std::size_t expect_b = ne * static_cast<std::size_t>(r.out_dim) * static_cast<std::size_t>(r.rank);
        if (r.a.size() != expect_a || r.b.size() != expect_b) {
            err = "ERR routed_tensor_size_mismatch";
            return nullptr;
        }
        seen_rt[static_cast<std::size_t>(r.layer)] = true;
        total_floats += align_floats(expect_a) + align_floats(expect_b);
        max_rt_rank = std::max(max_rt_rank, r.rank);
        ++routed_layer_count;
    }

    std::shared_ptr<AdapterSnapshot> snap(new AdapterSnapshot());
    snap->adapter_id_ = adapter_id;
    snap->adapter_name_ = adapter_name;
    snap->generation_id_ = generation_id;
    snap->weights_sha256_ = compute_working_copy_sha256(wc);
    snap->max_ordinary_rank_ = max_ord_rank;
    snap->max_routed_rank_ = max_rt_rank;
    snap->is_base_ = false;
    live_non_base_instances_.fetch_add(1, std::memory_order_acq_rel);

    // 2. Pack contiguous host staging buffer (eliminates per-tensor cudaMemcpy overhead).
    const std::size_t arena_bytes = std::max<std::size_t>(total_floats, 64) * sizeof(float);
    std::vector<float> host_arena(arena_bytes / sizeof(float), 0.0f);
    std::array<DeviceSlotDesc, kOrdinarySlots> host_ord{};
    std::array<DeviceRoutedSlotDesc, kLayers> host_rt{};
    std::vector<int32_t> host_maps(routed_layer_count * static_cast<std::size_t>(kExperts), -1);
    snap->host_routed_layers_.resize(kLayers);

    // Allocate immutable GPU buffers dedicated exclusively to this snapshot (NO global arena overwrite!).
    if (!check_cuda(cudaMalloc(&snap->d_weight_arena_, arena_bytes), "cudaMalloc(d_weight_arena)", err)) {
        return nullptr;
    }
    const std::size_t ord_bytes = kOrdinarySlots * sizeof(DeviceSlotDesc);
    if (!check_cuda(cudaMalloc(&snap->d_ordinary_, ord_bytes), "cudaMalloc(d_ordinary)", err)) {
        return nullptr;
    }
    const std::size_t rt_bytes = kLayers * sizeof(DeviceRoutedSlotDesc);
    if (!check_cuda(cudaMalloc(&snap->d_routed_, rt_bytes), "cudaMalloc(d_routed)", err)) {
        return nullptr;
    }
    std::size_t map_bytes = 0;
    if (routed_layer_count > 0) {
        map_bytes = host_maps.size() * sizeof(int32_t);
        if (!check_cuda(cudaMalloc(&snap->d_routed_maps_, map_bytes), "cudaMalloc(d_routed_maps)", err)) {
            return nullptr;
        }
    }

    std::size_t offset_floats = 0;
    for (const auto& f : wc.ordinary) {
        const int slot = ordinary_slot_index(f.layer, f.target);
        const std::size_t a_off = offset_floats;
        std::memcpy(host_arena.data() + a_off, f.a.data(), f.a.size() * sizeof(float));
        offset_floats += align_floats(f.a.size());

        const std::size_t b_off = offset_floats;
        std::memcpy(host_arena.data() + b_off, f.b.data(), f.b.size() * sizeof(float));
        offset_floats += align_floats(f.b.size());

        DeviceSlotDesc desc;
        desc.a = snap->d_weight_arena_ + a_off;
        desc.b = snap->d_weight_arena_ + b_off;
        desc.rank = f.rank;
        desc.scale = f.scale;
        desc.in_dim = f.in_dim;
        desc.out_dim = f.out_dim;
        host_ord[static_cast<std::size_t>(slot)] = desc;
    }

    std::size_t map_layer_idx = 0;
    for (const auto& r : wc.routed) {
        const std::size_t a_off = offset_floats;
        std::memcpy(host_arena.data() + a_off, r.a.data(), r.a.size() * sizeof(float));
        offset_floats += align_floats(r.a.size());

        const std::size_t b_off = offset_floats;
        std::memcpy(host_arena.data() + b_off, r.b.data(), r.b.size() * sizeof(float));
        offset_floats += align_floats(r.b.size());

        const std::size_t map_off = map_layer_idx * static_cast<std::size_t>(kExperts);
        auto& hrl = snap->host_routed_layers_[static_cast<std::size_t>(r.layer)];
        hrl.rank = r.rank;
        hrl.in_dim = r.in_dim;
        hrl.out_dim = r.out_dim;
        hrl.scale = r.scale;
        hrl.expert_to_dense.assign(kExperts, -1);
        hrl.a = r.a;
        hrl.b = r.b;

        for (std::size_t d = 0; d < r.expert_ids.size(); ++d) {
            const int32_t eid = r.expert_ids[d];
            host_maps[map_off + static_cast<std::size_t>(eid)] = static_cast<int32_t>(d);
            hrl.expert_to_dense[static_cast<std::size_t>(eid)] = static_cast<int32_t>(d);
        }

        DeviceRoutedSlotDesc rdesc;
        rdesc.a = snap->d_weight_arena_ + a_off;
        rdesc.b = snap->d_weight_arena_ + b_off;
        rdesc.expert_to_dense = snap->d_routed_maps_ + map_off;
        rdesc.rank = r.rank;
        rdesc.scale = r.scale;
        rdesc.in_dim = r.in_dim;
        rdesc.out_dim = r.out_dim;
        rdesc.dense_experts = static_cast<int32_t>(r.expert_ids.size());
        host_rt[static_cast<std::size_t>(r.layer)] = rdesc;
        ++map_layer_idx;
    }

    // Upload on a dedicated non-blocking stream so concurrent inference streams are NOT stalled
    // by cudaDeviceSynchronize() (eliminating ReGo's Device::bind() global sync bottleneck).
    cudaStream_t upload_stream = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking), "cudaStreamCreate", err)) {
        return nullptr;
    }
    bool ok = check_cuda(
                  cudaMemcpyAsync(snap->d_weight_arena_, host_arena.data(), arena_bytes, cudaMemcpyHostToDevice,
                                  upload_stream),
                  "cudaMemcpyAsync(arena)", err) &&
              check_cuda(
                  cudaMemcpyAsync(snap->d_ordinary_, host_ord.data(), ord_bytes, cudaMemcpyHostToDevice, upload_stream),
                  "cudaMemcpyAsync(ordinary)", err) &&
              check_cuda(
                  cudaMemcpyAsync(snap->d_routed_, host_rt.data(), rt_bytes, cudaMemcpyHostToDevice, upload_stream),
                  "cudaMemcpyAsync(routed)", err);
    if (ok && map_bytes > 0) {
        ok = check_cuda(
            cudaMemcpyAsync(snap->d_routed_maps_, host_maps.data(), map_bytes, cudaMemcpyHostToDevice, upload_stream),
            "cudaMemcpyAsync(maps)", err);
    }
    if (ok) {
        ok = check_cuda(cudaStreamSynchronize(upload_stream), "cudaStreamSynchronize(upload)", err);
    }
    cudaStreamDestroy(upload_stream);
    if (!ok) {
        return nullptr;
    }

    snap->vram_bytes_ = arena_bytes + ord_bytes + rt_bytes + map_bytes;
    return snap;
}

ImmutableAdapterBank::ImmutableAdapterBank(std::size_t max_resident_snapshots)
    : max_resident_snapshots_(max_resident_snapshots), base_snapshot_(AdapterSnapshot::create_base()) {}

bool ImmutableAdapterBank::publish_snapshot(
    const std::string& adapter_name,
    const TrainingWorkingCopy& working_copy,
    uint64_t& out_generation_id,
    std::string& out_error) {
    if (adapter_name.empty() || adapter_name == "BASE") {
        out_error = "ERR invalid_adapter_name";
        return false;
    }

    uint32_t adapter_id = 0;
    uint64_t assigned_gen = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const bool is_reload = (live_name_to_gen_.find(adapter_name) != live_name_to_gen_.end());
        if (!is_reload && live_name_to_gen_.size() >= max_resident_snapshots_) {
            out_error = "ERR adapter_bank_full";
            return false;
        }
        auto it = name_to_adapter_id_.find(adapter_name);
        if (it == name_to_adapter_id_.end()) {
            adapter_id = next_adapter_id_++;
            name_to_adapter_id_[adapter_name] = adapter_id;
        } else {
            adapter_id = it->second;
        }
        // Strictly monotonic generation_id on EVERY load & same-name reload (Alpha_v1 -> Alpha_v2).
        assigned_gen = next_generation_id_++;
    }

    // Build & upload immutable GPU snapshot OUTSIDE the directory mutex so concurrent slot pins
    // and running GPU batches never block during H2D upload.
    auto snap = AdapterSnapshot::create_from_working_copy(adapter_id, adapter_name, assigned_gen, working_copy, out_error);
    if (!snap) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        auto old_it = live_name_to_gen_.find(adapter_name);
        if (old_it != live_name_to_gen_.end()) {
            // Drop bank's live-directory ownership of superseded generation;
            // any in-flight SlotPin holding std::shared_ptr<const AdapterSnapshot> keeps it alive safely!
            live_snapshots_by_gen_.erase(old_it->second);
        }
        live_name_to_gen_[adapter_name] = assigned_gen;
        live_snapshots_by_gen_[assigned_gen] = std::move(snap);
        unloaded_names_.erase(adapter_name);
    }

    out_generation_id = assigned_gen;
    return true;
}

bool ImmutableAdapterBank::unload_adapter(
    const std::string& adapter_name,
    UnloadPolicy policy,
    uint64_t& out_unloaded_generation,
    std::string& out_error) {
    if (adapter_name.empty() || adapter_name == "BASE") {
        out_error = "ERR cannot_unload_base";
        return false;
    }
    std::shared_ptr<const AdapterSnapshot> dropped;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = live_name_to_gen_.find(adapter_name);
        if (it == live_name_to_gen_.end()) {
            out_error = unloaded_names_.count(adapter_name) ? "ERR adapter_unloaded" : "ERR adapter_not_loaded";
            return false;
        }
        const uint64_t gen = it->second;
        out_unloaded_generation = gen;
        live_name_to_gen_.erase(it);
        auto sit = live_snapshots_by_gen_.find(gen);
        if (sit != live_snapshots_by_gen_.end()) {
            dropped = std::move(sit->second);
            live_snapshots_by_gen_.erase(sit);
        }
        unloaded_names_.insert(adapter_name);
        unloaded_gens_.insert(gen);
        if (policy == UnloadPolicy::AbortPinned && dropped) {
            dropped->mark_revoked();
        }
    }
    // Note: if DrainPinned and any SlotPin still holds a copy of `dropped`, GPU VRAM stays alive
    // until those pins release; if no pins hold it, `dropped` frees VRAM right here outside mu_.
    return true;
}

bool ImmutableAdapterBank::pin_slot(
    int32_t slot_id,
    const std::string& req_id,
    const std::string& npc_session_id,
    const std::string& adapter_name,
    SlotPin& out_pin,
    std::string& out_error) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) {
        out_error = "ERR invalid_slot_id";
        return false;
    }
    if (adapter_name.empty() || adapter_name == "BASE") {
        std::lock_guard<std::mutex> lock(mu_);
        out_pin.slot_id = slot_id;
        out_pin.req_id = req_id;
        out_pin.npc_session_id = npc_session_id;
        out_pin.adapter_name = "BASE";
        out_pin.adapter_id = 0;
        out_pin.generation_id = 0;
        out_pin.snapshot = base_snapshot_;
        ++active_pin_count_;
        return true;
    }

    std::lock_guard<std::mutex> lock(mu_);
    auto it = live_name_to_gen_.find(adapter_name);
    if (it == live_name_to_gen_.end()) {
        // Explicit fail-closed error: NEVER silently fall back to BASE!
        out_error = unloaded_names_.count(adapter_name) ? "ERR adapter_unloaded" : "ERR adapter_not_loaded";
        out_pin = SlotPin{};
        return false;
    }
    auto sit = live_snapshots_by_gen_.find(it->second);
    if (sit == live_snapshots_by_gen_.end() || !sit->second || sit->second->is_revoked()) {
        out_error = "ERR adapter_unloaded";
        out_pin = SlotPin{};
        return false;
    }

    const auto& snap = sit->second;
    out_pin.slot_id = slot_id;
    out_pin.req_id = req_id;
    out_pin.npc_session_id = npc_session_id;
    out_pin.adapter_name = snap->adapter_name();
    out_pin.adapter_id = snap->adapter_id();
    out_pin.generation_id = snap->generation_id();
    out_pin.snapshot = snap;
    ++active_pin_count_;
    return true;
}

bool ImmutableAdapterBank::pin_slot_by_generation(
    int32_t slot_id,
    const std::string& req_id,
    const std::string& npc_session_id,
    uint64_t generation_id,
    SlotPin& out_pin,
    std::string& out_error) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) {
        out_error = "ERR invalid_slot_id";
        return false;
    }
    if (generation_id == 0) {
        return pin_slot(slot_id, req_id, npc_session_id, "BASE", out_pin, out_error);
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto sit = live_snapshots_by_gen_.find(generation_id);
    if (sit == live_snapshots_by_gen_.end() || !sit->second || sit->second->is_revoked()) {
        out_error = unloaded_gens_.count(generation_id) ? "ERR adapter_unloaded" : "ERR adapter_not_loaded";
        out_pin = SlotPin{};
        return false;
    }
    const auto& snap = sit->second;
    out_pin.slot_id = slot_id;
    out_pin.req_id = req_id;
    out_pin.npc_session_id = npc_session_id;
    out_pin.adapter_name = snap->adapter_name();
    out_pin.adapter_id = snap->adapter_id();
    out_pin.generation_id = snap->generation_id();
    out_pin.snapshot = snap;
    ++active_pin_count_;
    return true;
}

void ImmutableAdapterBank::unpin_slot(SlotPin& pin) {
    std::shared_ptr<const AdapterSnapshot> to_release;
    if (pin.snapshot) {
        to_release = std::move(pin.snapshot);
        std::lock_guard<std::mutex> lock(mu_);
        if (active_pin_count_ > 0) {
            --active_pin_count_;
        }
    }
    pin = SlotPin{};
    // `to_release` destructs here outside mu_, freeing GPU VRAM if this was the last pin.
}

bool ImmutableAdapterBank::verify_slot_pin(const SlotPin& pin, std::string& out_error) const {
    if (!pin.snapshot) {
        out_error = "ERR slot_not_pinned";
        return false;
    }
    if (pin.snapshot->is_revoked()) {
        out_error = "ERR adapter_unloaded";
        return false;
    }
    return true;
}

bool ImmutableAdapterBank::resolve_live_generation(
    const std::string& adapter_name,
    uint64_t& out_generation_id,
    std::string& out_error) const {
    if (adapter_name.empty() || adapter_name == "BASE") {
        out_generation_id = 0;
        return true;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = live_name_to_gen_.find(adapter_name);
    if (it == live_name_to_gen_.end()) {
        out_error = unloaded_names_.count(adapter_name) ? "ERR adapter_unloaded" : "ERR adapter_not_loaded";
        return false;
    }
    out_generation_id = it->second;
    return true;
}

BankStats ImmutableAdapterBank::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    BankStats s;
    s.live_directory_entries = live_name_to_gen_.size();
    s.next_generation_id = next_generation_id_;
    s.live_non_base_snapshots = AdapterSnapshot::live_non_base_instances();
    s.total_active_pins = active_pin_count_;
    for (const auto& kv : live_snapshots_by_gen_) {
        if (kv.second) {
            s.total_resident_vram_bytes += kv.second->vram_bytes();
        }
    }
    return s;
}

}  // namespace basalt::models::qwen4exp::lora::l3
