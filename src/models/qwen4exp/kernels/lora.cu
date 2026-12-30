#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_qv_fp32_bridge.cuh"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace basalt::models::qwen4exp::lora {

// Graphs capture only fixed device addresses. Rank, scale, and per-slot VRAM snapshot pointers are read on replay.
struct Slot {
    float* a;
    float* b;
    float scale;
    int rank;
};

namespace {
constexpr int kLayers = 40, kInterval = 4, kQsaTargets = 4, kTargets = (int) Target::SharedDown + 1;
constexpr int kGdnBegin = kLayers / kInterval * kQsaTargets;
constexpr int kSharedBegin = kGdnBegin + kLayers - kLayers / kInterval;
constexpr int kSlots = kSharedBegin + kLayers;
constexpr int kRank = 128, kRows = 256, kThreads = 128;
constexpr int kHidden = kA3b.embd, kAttention = kA3b.value(), kKv = 2 * 256;

struct Descriptors {
    Slot ordinary[kSlots];
    RoutedSlot routed[kLayers];
};
static_assert(kLayers == RoutedTable::layers && offsetof(Descriptors, routed) == kSlots * sizeof(Slot));
constexpr size_t kZBytes = (size_t) kTargets * kRows * kRank * sizeof(float);
constexpr size_t kRegoOverhead = sizeof(Descriptors) + kZBytes;
constexpr size_t kL3DeviceMetaOverhead =
    kZBytes +
    (size_t) Device::kMaxBatchSlots * sizeof(DeviceSlotTable) +
    (size_t) Device::kMaxBatchRows * sizeof(int32_t) +
    (size_t) Device::kMaxBatchRows * sizeof(float) +
    (size_t) Device::kMaxBatchRows * sizeof(uint8_t) +
    sizeof(int32_t) +
    sizeof(BatchGpuExecStats);

r1::ProjectionKind to_projection_kind(Target t) {
    switch (t) {
        case Target::Q: return r1::ProjectionKind::QSA_Q;
        case Target::K: return r1::ProjectionKind::QSA_K;
        case Target::V: return r1::ProjectionKind::QSA_V;
        case Target::O: return r1::ProjectionKind::QSA_O;
        case Target::GdnOut: return r1::ProjectionKind::GDN_OUT;
        case Target::SharedDown: return r1::ProjectionKind::SHEXP_DOWN;
        case Target::ExpertDown: return r1::ProjectionKind::ROUTED_DOWN;
        default: return r1::ProjectionKind::COUNT;
    }
}

bool is_qv_target(Target t) {
    return t == Target::Q || t == Target::V;
}

constexpr size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Immutable direct-VRAM snapshot attached to ImmutableAdapterSnapshot::device_handle.
struct DeviceSnapshot {
    void* d_block = nullptr;
    const Slot* d_ordinary = nullptr;
    const RoutedSlot* d_routed = nullptr;
    int device = -1;
    int ordinary_ranks[kSlots] = {};
    int routed_ranks[kLayers] = {};
};

int slot_of(int64_t layer, Target target) {
    if (layer < 0 || layer >= kLayers) return -1;
    const bool qsa = layer % kInterval == kInterval - 1;
    if (target == Target::SharedDown) return kSharedBegin + (int) layer;
    if (target == Target::GdnOut) return qsa ? -1 : kGdnBegin + (int) (layer - layer / kInterval);
    if (!qsa || (unsigned) target >= kQsaTargets) return -1;
    return (int) (layer / kInterval) * kQsaTargets + (int) target;
}
int inputs(Target t) {
    if (t == Target::SharedDown) return kA3b.ff;
    return t == Target::O || t == Target::GdnOut ? kAttention : kHidden;
}
int outputs(Target t) {
    if (t == Target::Q) return 2 * kAttention;
    return t == Target::K || t == Target::V ? kKv : kHidden;
}

bool check(cudaError_t status, const char* op, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("Qwen4 LoRA: ") + op + ": " + cudaGetErrorString(status);
    return false;
}

__device__ __forceinline__ float warp_sum(float val) {
    for (int d = 16; d; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
    return val;
}

// One block per row and rank. The reduction order is independent of the window and row number.
template <class X>
__device__ void shrink(const Slot& slot, const X* x, float* z, int in, int r, int row, int t) {
    if (r >= slot.rank || !slot.a || slot.scale == 0.0f) return;
    const float* a = slot.a + (size_t) r * in;
    x += (size_t) row * in;
    float sum = 0;
    for (int i = t; i < in; i += kThreads) {
        float xi;
        if constexpr (std::is_same_v<X, float>) xi = x[i];
        else xi = __half2float(__ushort_as_half(x[i]));
        sum = fmaf(a[i], xi, sum);
    }
    sum = warp_sum(sum);
    __shared__ float partial[kThreads / 32];
    if ((t & 31) == 0) partial[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = warp_sum(t < kThreads / 32 ? partial[t] : 0.0f);
        if (t == 0) z[(size_t) row * kRank + r] = sum;
    }
}

template <class X>
__global__ void shrink_kernel(const Slot* slot, const X* x, float* z, int in, float scale_mult) {
    if (scale_mult == 0.0f) return;
    shrink(*slot, x, z, in, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

// A warp owns a whole output. No atomics, no writes at all on a base, zero-scale, or untargeted projection.
template <class Y>
__device__ void expand(const Slot& slot, float eff_scale, const float* z, Y* y, int out, int col, int row, int lane) {
    if (slot.rank <= 0 || !slot.b || eff_scale == 0.0f || col >= out) return;
    const float* b = slot.b + (size_t) col * slot.rank;
    float sum = 0;
    for (int i = lane; i < slot.rank; i += 32) sum = fmaf(b[i], z[(size_t) row * kRank + i], sum);
    sum = warp_sum(sum);
    if (lane != 0) return;
    Y& v = y[(size_t) row * out + col];
    if constexpr (std::is_same_v<Y, float>) v = fmaf(eff_scale, sum, v);
    else {
        const float base = __bfloat162float(__ushort_as_bfloat16(v));
        v = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(eff_scale, sum, base)));
    }
}

template <class Y>
__global__ void expand_kernel(const Slot* slot, const float* z, Y* y, int out, float scale_mult) {
    const float eff = slot->scale * scale_mult;
    expand(*slot, eff, z, y, out, ((int) blockIdx.x * kThreads + (int) threadIdx.x) / 32, (int) blockIdx.y,
           (int) threadIdx.x & 31);
}

// H02 + 0005 + (C8): True same-physical-batch heterogeneous & phased multi-LoRA shrink kernel
// (zero CUDA Graph recapture). Per-row effective scale `d_row_scale[batch_row]` = runtime_scale * phase_scale(pos).
// Writes real GPU-confirmed generation_id, scale bits, phase id, and nonzero row op counters into BatchGpuExecStats
// strictly when `d_exec_stats != nullptr` (0006 trace gate).
template <class X>
__global__ void batched_shrink_kernel(const Slot* legacy_slots, int slot_idx,
                                      const int32_t* d_batch_mode, const int32_t* d_row_slot_id,
                                      const float* d_row_scale, const uint8_t* d_row_phase,
                                      const DeviceSlotTable* d_slot_tables, BatchGpuExecStats* d_exec_stats,
                                      int max_slots, int max_rows, int row_base,
                                      const X* x, float* z, int in) {
    const int local_row = (int) blockIdx.y;
    const int r = (int) blockIdx.x;
    if (d_exec_stats && r == 0 && local_row == 0 && threadIdx.x == 0) {
        atomicAdd(&d_exec_stats->ordinary_kernel_launches, 1u);
    }
    if (d_batch_mode && *d_batch_mode != 0) {
        const int batch_row = row_base + local_row;
        if (batch_row < 0 || batch_row >= max_rows) return;
        const int s = d_row_slot_id[batch_row];
        if (s < 0 || s >= max_slots) return;
        const DeviceSlotTable& st = d_slot_tables[s];
        if (st.revoked != 0) {
            if (d_exec_stats && r == 0 && threadIdx.x == 0) {
                atomicAdd(&d_exec_stats->gpu_revoked_traps, 1u);
            }
            return;
        }
        const float rsc = d_row_scale ? d_row_scale[batch_row] : st.runtime_scale;
        const uint32_t rph = d_row_phase ? static_cast<uint32_t>(d_row_phase[batch_row]) : 2u;
        if (d_exec_stats && r == 0 && threadIdx.x == 0) {
            d_exec_stats->per_slot_executed_scale_bits[s] = __float_as_uint(rsc);
            d_exec_stats->per_slot_executed_phase[s] = rph + 1u;  // 0=none, 1=input, 2=think, 3=action
        }
        if (!st.ordinary || rsc == 0.0f) return;
        const Slot& sl = st.ordinary[slot_idx];
        if (r >= sl.rank || !sl.a || !sl.b || sl.scale == 0.0f) return;
        if (d_exec_stats && r == 0 && threadIdx.x == 0) {
            atomicAdd(&d_exec_stats->ordinary_nonzero_row_ops, 1u);
            atomicAdd(&d_exec_stats->per_slot_ordinary_ops[s], 1u);
            d_exec_stats->per_slot_executed_gen[s] = st.generation;
        }
        shrink(sl, x, z, in, r, local_row, (int) threadIdx.x);
        return;
    }
    // Legacy solo mode: legacy_slots[slot_idx].scale already includes runtime_scale_.
    shrink(legacy_slots[slot_idx], x, z, in, r, local_row, (int) threadIdx.x);
}

// H02 + (C8): True same-physical-batch heterogeneous & phased multi-LoRA expand kernel
// (zero writes to y for BASE / padding / 0-scale / 0-phase / revoked rows).
template <class Y>
__global__ void batched_expand_kernel(const Slot* legacy_slots, int slot_idx,
                                      const int32_t* d_batch_mode, const int32_t* d_row_slot_id,
                                      const float* d_row_scale,
                                      const DeviceSlotTable* d_slot_tables,
                                      int max_slots, int max_rows, int row_base,
                                      const float* z, Y* y, int out) {
    const int local_row = (int) blockIdx.y;
    const int col = ((int) blockIdx.x * kThreads + (int) threadIdx.x) / 32;
    const int lane = (int) threadIdx.x & 31;
    if (d_batch_mode && *d_batch_mode != 0) {
        const int batch_row = row_base + local_row;
        if (batch_row < 0 || batch_row >= max_rows) return;
        const int s = d_row_slot_id[batch_row];
        if (s < 0 || s >= max_slots) return;
        const DeviceSlotTable& st = d_slot_tables[s];
        if (st.revoked != 0 || !st.ordinary) return;
        const float rsc = d_row_scale ? d_row_scale[batch_row] : st.runtime_scale;
        if (rsc == 0.0f) return;
        const Slot& sl = st.ordinary[slot_idx];
        const float eff = sl.scale * rsc;
        expand(sl, eff, z, y, out, col, local_row, lane);
        return;
    }
    // Legacy solo mode: legacy_slots[slot_idx].scale already includes runtime_scale_.
    const Slot& sl = legacy_slots[slot_idx];
    expand(sl, sl.scale, z, y, out, col, local_row, lane);
}
}  // namespace

size_t Device::bytes(const Adapter& adapter) {
    size_t n = 0;
    for (const auto& p : adapter.projections)
        if ((unsigned) p.target < kTargets) n += (p.a.size() + p.b.size()) * sizeof(float);
    return n;
}

size_t Device::routed_bytes(const Adapter& adapter) {
    size_t n = 0;
    for (const auto& p : adapter.projections)
        if (p.target == Target::ExpertDown) n += (p.a.size() + p.b.size()) * sizeof(float);
    return n;
}

size_t Device::max_bytes() {
    size_t n = 0;
    for (Target t : {Target::Q, Target::K, Target::V, Target::O}) n += inputs(t) + outputs(t);
    return n * kRank * (kLayers / kInterval) * sizeof(float);
}

size_t Device::overhead() {
    return kRegoOverhead + r1::QvBridgeDevice::fixed_vram_bytes() + kL3DeviceMetaOverhead;
}

Device::~Device() {
    delete qv_bridge_;
    qv_bridge_ = nullptr;
    if (d_exec_stats_) cudaFree(d_exec_stats_);
    if (d_z_prefill_) cudaFree(d_z_prefill_);
    if (d_slot_tables_) cudaFree(d_slot_tables_);
    if (d_row_slot_id_) cudaFree(d_row_slot_id_);
    if (d_row_scale_) cudaFree(d_row_scale_);
    if (d_row_phase_) cudaFree(d_row_phase_);
    if (d_batch_mode_) cudaFree(d_batch_mode_);
    if (h_exec_stats_) cudaFreeHost(h_exec_stats_);
    if (h_slot_tables_) cudaFreeHost(h_slot_tables_);
    if (h_row_slot_id_) cudaFreeHost(h_row_slot_id_);
    if (h_row_scale_) cudaFreeHost(h_row_scale_);
    if (h_row_phase_) cudaFreeHost(h_row_phase_);
    if (h_batch_mode_) cudaFreeHost(h_batch_mode_);
    if (slots_) cudaFree(slots_);
    if (mapped_host_) cudaFreeHost(mapped_host_);
}

const RoutedSlot* Device::routed_slot(int64_t layer) const {
    if (!slots_ || layer < 0 || layer >= kLayers) return nullptr;
    return reinterpret_cast<const RoutedSlot*>(slots_ + kSlots) + layer;
}

BatchedRoutedView Device::batched_routed_view(int64_t layer) const {
    BatchedRoutedView v;
    v.row_slot_id = d_row_slot_id_;
    v.row_scale = d_row_scale_;
    v.row_phase = d_row_phase_;
    v.slot_tables = d_slot_tables_;
    v.batch_mode = d_batch_mode_;
    v.exec_stats = exec_stats_enabled_ ? d_exec_stats_ : nullptr;
    v.layer = (int) layer;
    v.max_slots = kMaxBatchSlots;
    v.max_rows = kMaxBatchRows;
    return v;
}

bool Device::reserve_routed(std::string& err) {
    if (mapped_host_) return true;
    int current = -1, can_map = 0;
    if (!check(cudaGetDevice(&current), "device", err)) return false;
    if (!slots_ || current != device_) {
        err = "Qwen4 LoRA: reserving mapped factors on the wrong device or before initialization";
        return false;
    }
    if (!check(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device_), "mapped host support", err))
        return false;
    if (!can_map) {
        err = "Qwen4 LoRA: routed experts require mapped host memory";
        return false;
    }
    float* host = nullptr;
    float* alias = nullptr;
    if (!check(cudaHostAlloc(&host, kRoutedBytes, cudaHostAllocMapped), "reserve mapped expert factors", err) ||
        !check(cudaHostGetDevicePointer(&alias, host, 0), "map expert factors", err)) {
        if (host) cudaFreeHost(host);
        (void) cudaGetLastError();
        return false;
    }
    mapped_host_ = host;
    mapped_device_ = alias;
    return true;
}

bool Device::release_routed(std::string& err) {
    if (!mapped_host_) return true;
    if (!check(cudaFreeHost(mapped_host_), "release mapped expert factors", err)) return false;
    mapped_host_ = mapped_device_ = nullptr;
    return true;
}

bool Device::init(core::ModelGeometry& g, std::string& err, size_t reserve_bytes) {
    static_assert(sizeof ranks_ / sizeof *ranks_ == kSlots);
    if (slots_ || qv_bridge_ || g.lora) {
        err = "Qwen4 LoRA: already initialized";
        return false;
    }
    if (g.n_layers != kLayers || g.qsa_interval != kInterval || g.n_embd != kHidden ||
        g.n_head != kA3b.heads || g.head_dim != 256 || g.n_head_kv != 2 || g.idx_key_dim != kA3b.idx_dim ||
        g.hc_lr != kA3b.lr || g.ssm_state_size != 128 || g.ssm_v_heads != kA3b.gdn_v ||
        g.ssm_value_dim != kAttention || g.n_ff != kA3b.ff || g.n_expert != 256) {
        err = "Qwen4 LoRA: expected Qwen4-35B-A3B geometry";
        return false;
    }
    capacity_ = reserve_bytes ? std::min(reserve_bytes, max_bytes()) : max_bytes();
    auto rollback_init = [&]() {
        delete qv_bridge_; qv_bridge_ = nullptr;
        if (d_exec_stats_) { cudaFree(d_exec_stats_); d_exec_stats_ = nullptr; }
        if (d_z_prefill_) { cudaFree(d_z_prefill_); d_z_prefill_ = nullptr; }
        if (d_slot_tables_) { cudaFree(d_slot_tables_); d_slot_tables_ = nullptr; }
        if (d_row_slot_id_) { cudaFree(d_row_slot_id_); d_row_slot_id_ = nullptr; }
        if (d_row_scale_) { cudaFree(d_row_scale_); d_row_scale_ = nullptr; }
        if (d_row_phase_) { cudaFree(d_row_phase_); d_row_phase_ = nullptr; }
        if (d_batch_mode_) { cudaFree(d_batch_mode_); d_batch_mode_ = nullptr; }
        if (h_exec_stats_) { cudaFreeHost(h_exec_stats_); h_exec_stats_ = nullptr; }
        if (h_slot_tables_) { cudaFreeHost(h_slot_tables_); h_slot_tables_ = nullptr; }
        if (h_row_slot_id_) { cudaFreeHost(h_row_slot_id_); h_row_slot_id_ = nullptr; }
        if (h_row_scale_) { cudaFreeHost(h_row_scale_); h_row_scale_ = nullptr; }
        if (h_row_phase_) { cudaFreeHost(h_row_phase_); h_row_phase_ = nullptr; }
        if (h_batch_mode_) { cudaFreeHost(h_batch_mode_); h_batch_mode_ = nullptr; }
        if (slots_) { cudaFree(slots_); slots_ = nullptr; }
    };
    if (!check(cudaGetDevice(&device_), "device", err) ||
        !check(cudaMalloc(&slots_, kRegoOverhead + capacity_), "reserve", err) ||
        // Commit the entire arena before the expert cache reads free VRAM, even on a demand-paged device.
        !check(cudaMemset(slots_, 0, kRegoOverhead + capacity_), "initialize reserve", err) ||
        !check(cudaMalloc(&d_z_prefill_, kZBytes), "alloc prefill scratch", err) ||
        !check(cudaMemset(d_z_prefill_, 0, kZBytes), "zero prefill scratch", err) ||
        !check(cudaMalloc(&d_slot_tables_, (size_t) kMaxBatchSlots * sizeof(DeviceSlotTable)), "alloc slot tables", err) ||
        !check(cudaMemset(d_slot_tables_, 0, (size_t) kMaxBatchSlots * sizeof(DeviceSlotTable)), "zero slot tables", err) ||
        !check(cudaMalloc(&d_row_slot_id_, (size_t) kMaxBatchRows * sizeof(int32_t)), "alloc row slot ids", err) ||
        !check(cudaMemset(d_row_slot_id_, 0xff, (size_t) kMaxBatchRows * sizeof(int32_t)), "zero row slot ids", err) ||
        !check(cudaMalloc(&d_row_scale_, (size_t) kMaxBatchRows * sizeof(float)), "alloc row scales", err) ||
        !check(cudaMemset(d_row_scale_, 0, (size_t) kMaxBatchRows * sizeof(float)), "zero row scales", err) ||
        !check(cudaMalloc(&d_row_phase_, (size_t) kMaxBatchRows * sizeof(uint8_t)), "alloc row phases", err) ||
        !check(cudaMemset(d_row_phase_, 0xff, (size_t) kMaxBatchRows * sizeof(uint8_t)), "zero row phases", err) ||
        !check(cudaMalloc(&d_batch_mode_, sizeof(int32_t)), "alloc batch mode", err) ||
        !check(cudaMemset(d_batch_mode_, 0, sizeof(int32_t)), "zero batch mode", err) ||
        !check(cudaMalloc(&d_exec_stats_, sizeof(BatchGpuExecStats)), "alloc exec stats", err) ||
        !check(cudaMemset(d_exec_stats_, 0, sizeof(BatchGpuExecStats)), "zero exec stats", err) ||
        !check(cudaHostAlloc(&h_slot_tables_, (size_t) kMaxBatchSlots * sizeof(DeviceSlotTable), cudaHostAllocDefault),
               "alloc pinned slot tables", err) ||
        !check(cudaHostAlloc(&h_row_slot_id_, (size_t) kMaxBatchRows * sizeof(int32_t), cudaHostAllocDefault),
               "alloc pinned row slot ids", err) ||
        !check(cudaHostAlloc(&h_row_scale_, (size_t) kMaxBatchRows * sizeof(float), cudaHostAllocDefault),
               "alloc pinned row scales", err) ||
        !check(cudaHostAlloc(&h_row_phase_, (size_t) kMaxBatchRows * sizeof(uint8_t), cudaHostAllocDefault),
               "alloc pinned row phases", err) ||
        !check(cudaHostAlloc(&h_batch_mode_, sizeof(int32_t), cudaHostAllocDefault), "alloc pinned batch mode", err) ||
        !check(cudaHostAlloc(&h_exec_stats_, sizeof(BatchGpuExecStats), cudaHostAllocDefault),
               "alloc pinned exec stats", err)) {
        rollback_init();
        return false;
    }
    std::memset(h_slot_tables_, 0, (size_t) kMaxBatchSlots * sizeof(DeviceSlotTable));
    std::fill_n(h_row_slot_id_, kMaxBatchRows, -1);
    std::fill_n(h_row_scale_, kMaxBatchRows, 0.0f);
    std::fill_n(h_row_phase_, kMaxBatchRows, static_cast<uint8_t>(255u));
    *h_batch_mode_ = 0;
    std::memset(h_exec_stats_, 0, sizeof(BatchGpuExecStats));
    runtime_scale_ = 1.0f;
    batch_mode_active_ = false;
    concurrent_mode_enabled_ = false;
    exec_stats_enabled_ = false;
    qv_bridge_ = new r1::QvBridgeDevice();
    if (!qv_bridge_->init(device_, err) || !bind(nullptr, err)) {
        rollback_init();
        return false;
    }
    // Reset bind_seq after initial empty-table setup so runtime bind_seq starts cleanly at 0.
    legacy_global_bind_seq_.store(0, std::memory_order_release);
    g.lora = this;
    return true;
}

bool Device::materialize_snapshot(const Adapter& adapter, DeviceSnapshotHandle& out, std::string& err) const {
    if (!slots_ || device_ < 0) {
        err = "Qwen4 LoRA: device not initialized";
        return false;
    }
    if (adapter.projections.empty()) {
        err = "Qwen4 LoRA: empty adapter";
        return false;
    }
    int prev_dev = -1;
    if (!check(cudaGetDevice(&prev_dev), "query device", err)) return false;
    const bool switched = (prev_dev != device_);
    if (switched && !check(cudaSetDevice(device_), "set device", err)) return false;
    struct RestoreDev {
        int prev;
        bool active;
        ~RestoreDev() { if (active) (void) cudaSetDevice(prev); }
    } restore_dev{prev_dev, switched};

    Descriptors table{};
    size_t factor_floats = 0;
    int ord_ranks[kSlots] = {};
    int rtd_ranks[kLayers] = {};
    for (const auto& p : adapter.projections) {
        if (p.target == Target::ExpertDown) {
            if (p.layer < 0 || p.layer >= kLayers || rtd_ranks[p.layer] ||
                p.rank < 1 || p.rank > kRank || !(p.scale > 0) || !std::isfinite(p.scale) ||
                p.in != kA3b.ff || p.out != kHidden ||
                p.a.size() != (size_t) RoutedTable::experts * p.rank * p.in ||
                p.b.size() != (size_t) RoutedTable::experts * p.rank * p.out) {
                err = "Qwen4 LoRA: invalid or duplicate routed projection on layer " + std::to_string(p.layer);
                return false;
            }
            rtd_ranks[p.layer] = p.rank;
            factor_floats += p.a.size() + p.b.size();
            continue;
        }
        const int i = slot_of(p.layer, p.target);
        if (i < 0 || ord_ranks[i] || p.rank < 1 || p.rank > kRank || !(p.scale > 0) || !std::isfinite(p.scale) ||
            p.in != inputs(p.target) || p.out != outputs(p.target) ||
            p.a.size() != (size_t) p.rank * p.in || p.b.size() != (size_t) p.rank * p.out) {
            err = "Qwen4 LoRA: invalid or duplicate projection on layer " + std::to_string(p.layer);
            return false;
        }
        ord_ranks[i] = p.rank;
        factor_floats += p.a.size() + p.b.size();
    }

    const size_t desc_bytes = align256(sizeof(Descriptors));
    const size_t total_bytes = desc_bytes + factor_floats * sizeof(float);
    void* d_block = nullptr;
    if (!check(cudaMalloc(&d_block, total_bytes), "alloc VRAM snapshot", err)) return false;

    auto cleanup = [&]() {
        if (d_block) cudaFree(d_block);
        d_block = nullptr;
    };

    float* d_cur = reinterpret_cast<float*>(reinterpret_cast<char*>(d_block) + desc_bytes);
    std::vector<float> b_transposed;
    for (const auto& p : adapter.projections) {
        if (p.target == Target::ExpertDown) {
            float* d_a = d_cur;
            float* d_b = d_cur + p.a.size();
            b_transposed.resize(p.b.size());
            transpose_routed_b(p.b.data(), b_transposed.data(), p.rank, RoutedTable::experts);
            if (!check(cudaMemcpy(d_a, p.a.data(), p.a.size() * sizeof(float), cudaMemcpyHostToDevice),
                       "upload VRAM routed A", err) ||
                !check(cudaMemcpy(d_b, b_transposed.data(), b_transposed.size() * sizeof(float),
                                  cudaMemcpyHostToDevice), "upload VRAM routed B", err)) {
                cleanup();
                return false;
            }
            table.routed[p.layer] = RoutedSlot{d_a, d_b, p.scale, p.rank};
            d_cur += p.a.size() + p.b.size();
        } else {
            const int i = slot_of(p.layer, p.target);
            float* d_a = d_cur;
            float* d_b = d_cur + p.a.size();
            if (!check(cudaMemcpy(d_a, p.a.data(), p.a.size() * sizeof(float), cudaMemcpyHostToDevice),
                       "upload VRAM ordinary A", err) ||
                !check(cudaMemcpy(d_b, p.b.data(), p.b.size() * sizeof(float), cudaMemcpyHostToDevice),
                       "upload VRAM ordinary B", err)) {
                cleanup();
                return false;
            }
            table.ordinary[i] = Slot{d_a, d_b, p.scale, p.rank};
            d_cur += p.a.size() + p.b.size();
        }
    }

    if (!check(cudaMemcpy(d_block, &table, sizeof(table), cudaMemcpyHostToDevice),
               "upload VRAM snapshot descriptors", err)) {
        cleanup();
        return false;
    }

    auto* snap = new DeviceSnapshot{};
    snap->d_block = d_block;
    snap->d_ordinary = reinterpret_cast<const Slot*>(d_block);
    snap->d_routed = reinterpret_cast<const RoutedSlot*>(reinterpret_cast<const Slot*>(d_block) + kSlots);
    snap->device = device_;
    std::memcpy(snap->ordinary_ranks, ord_ranks, sizeof(ord_ranks));
    std::memcpy(snap->routed_ranks, rtd_ranks, sizeof(rtd_ranks));

    out.reset();
    out.ptr = snap;
    out.vram_bytes = total_bytes;
    out.deleter = [](void* p) {
        auto* s = static_cast<DeviceSnapshot*>(p);
        if (!s) return;
        int cur = -1;
        const bool need_switch = (cudaGetDevice(&cur) == cudaSuccess && cur != s->device && s->device >= 0);
        if (need_switch) (void) cudaSetDevice(s->device);
        if (s->d_block) (void) cudaFree(s->d_block);
        if (need_switch) (void) cudaSetDevice(cur);
        delete s;
    };
    return true;
}

bool Device::stage_batch_rows(const int32_t* row_slot_ids, const int64_t* row_positions, int rows,
                              const SlotAdapterPin* slot_pins, int num_slots, std::string& err) {
    if (!ready_ || !h_slot_tables_ || !h_row_slot_id_ || !h_row_scale_ || !h_row_phase_ || !h_batch_mode_) {
        err = "Qwen4 LoRA: batch staging tables not initialized";
        return false;
    }
    if (rows < 0 || rows > kMaxBatchRows || num_slots < 0 || num_slots > kMaxBatchSlots) {
        err = "Qwen4 LoRA: batch dimensions out of range";
        return false;
    }
    std::memset(h_slot_tables_, 0, (size_t) kMaxBatchSlots * sizeof(DeviceSlotTable));
    std::fill_n(active_max_rank_, kSlots, 0);
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        h_slot_tables_[s].runtime_scale = runtime_scale_;
        h_slot_tables_[s].revoked = 0;
    }

    bool slot_seen[kMaxBatchSlots] = {};
    bool slot_any_nonzero_scale[kMaxBatchSlots] = {};
    const DeviceSnapshot* slot_ds[kMaxBatchSlots] = {};
    for (int r = 0; r < rows; ++r) {
        const int32_t s = row_slot_ids ? row_slot_ids[r] : -1;
        h_row_slot_id_[r] = s;
        if (s < 0) {
            h_row_scale_[r] = 0.0f;
            h_row_phase_[r] = static_cast<uint8_t>(255u);
            continue;  // padding row in bucketed batch window
        }
        if (s >= num_slots || !slot_pins) {
            err = "ERR invalid_slot_id";
            return false;
        }
        const SlotAdapterPin& pin = slot_pins[s];
        if (!slot_seen[s]) {
            slot_seen[s] = true;
            if (!pin.valid() || pin.revoked()) {
                // Fail closed on AbortPinned revocation: NEVER silently fall back to BASE!
                h_slot_tables_[s].revoked = 1;
                err = "ERR adapter_unloaded";
                return false;
            }
            const auto& snap = *pin.snapshot;
            if (snap.is_base) {
                h_slot_tables_[s] = DeviceSlotTable{nullptr, nullptr, 0, runtime_scale_, 0};
            } else {
                const auto* ds = static_cast<const DeviceSnapshot*>(snap.device_handle.ptr);
                if (!ds || !ds->d_ordinary) {
                    err = "ERR adapter_device_snapshot_missing";
                    return false;
                }
                h_slot_tables_[s] = DeviceSlotTable{ds->d_ordinary, ds->d_routed, pin.generation_id, runtime_scale_, 0};
                slot_ds[s] = ds;
            }
        }
        // (C8): per-row phase scale = global runtime_scale * phase_scale(pos).
        // When pin.phase_cfg.enabled == false (default / C8-B / legacy), phase_scale == 1.0f -> 100% bit-identical.
        const int64_t pos = row_positions ? row_positions[r] : 0;
        const basalt::core::LoraPhaseId ph = basalt::core::phase_id_at_pos(pin.phase_cfg, pos);
        const float eff_scale = basalt::core::effective_phase_row_scale(runtime_scale_, pin.phase_cfg, pos);
        h_row_scale_[r] = eff_scale;
        h_row_phase_[r] = static_cast<uint8_t>(ph);
        if (eff_scale != 0.0f) slot_any_nonzero_scale[s] = true;
    }
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        if (!slot_any_nonzero_scale[s] || !slot_ds[s]) continue;
        for (int i = 0; i < kSlots; ++i) {
            if (slot_ds[s]->ordinary_ranks[i] > active_max_rank_[i]) {
                active_max_rank_[i] = slot_ds[s]->ordinary_ranks[i];
            }
        }
    }
    for (int r = rows; r < kMaxBatchRows; ++r) {
        h_row_slot_id_[r] = -1;
        h_row_scale_[r] = 0.0f;
        h_row_phase_[r] = static_cast<uint8_t>(255u);
    }
    *h_batch_mode_ = 1;
    batch_mode_active_ = true;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

bool Device::reset_exec_stats(void* stream, std::string& err) const {
    if (!exec_stats_enabled_) return true;
    if (!d_exec_stats_) {
        err = "Qwen4 LoRA: exec stats not initialized";
        return false;
    }
    return check(cudaMemsetAsync(d_exec_stats_, 0, sizeof(BatchGpuExecStats), static_cast<cudaStream_t>(stream)),
                 "zero exec stats", err);
}

bool Device::record_stage_copies(int rows, void* stream, std::string& err) const {
    if (!d_batch_mode_ || !h_batch_mode_ || !d_row_slot_id_ || !h_row_slot_id_ ||
        !d_row_scale_ || !h_row_scale_ || !d_row_phase_ || !h_row_phase_ ||
        !d_slot_tables_ || !h_slot_tables_ || (exec_stats_enabled_ && !d_exec_stats_)) {
        err = "Qwen4 LoRA: batch staging tables not initialized";
        return false;
    }
    const int n = std::clamp(rows, 0, kMaxBatchRows);
    const auto cs = static_cast<cudaStream_t>(stream);
    if (exec_stats_enabled_ &&
        !check(cudaMemsetAsync(d_exec_stats_, 0, sizeof(BatchGpuExecStats), cs), "zero exec stats", err))
        return false;
    if (!check(cudaMemcpyAsync(d_batch_mode_, h_batch_mode_, sizeof(int32_t), cudaMemcpyHostToDevice, cs),
               "stage batch_mode", err) ||
        !check(cudaMemcpyAsync(d_slot_tables_, h_slot_tables_, (size_t) kMaxBatchSlots * sizeof(DeviceSlotTable),
                               cudaMemcpyHostToDevice, cs), "stage slot_tables", err))
        return false;
    if (n > 0 &&
        (!check(cudaMemcpyAsync(d_row_slot_id_, h_row_slot_id_, (size_t) n * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cs), "stage row_slot_id", err) ||
         !check(cudaMemcpyAsync(d_row_scale_, h_row_scale_, (size_t) n * sizeof(float),
                                cudaMemcpyHostToDevice, cs), "stage row_scale", err) ||
         !check(cudaMemcpyAsync(d_row_phase_, h_row_phase_, (size_t) n * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, cs), "stage row_phase", err)))
        return false;
    return true;
}

bool Device::readback_exec_stats(BatchGpuExecStats& out, void* stream, bool sync_stream, std::string& err) const {
    out = {};
    if (!exec_stats_enabled_) {
        err = "Qwen4 LoRA: exec stats disabled";
        return false;
    }
    if (!d_exec_stats_ || !h_exec_stats_) {
        err = "Qwen4 LoRA: exec stats not initialized";
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    if (!check(cudaMemcpyAsync(h_exec_stats_, d_exec_stats_, sizeof(BatchGpuExecStats), cudaMemcpyDeviceToHost, cs),
               "readback exec stats", err))
        return false;
    if (sync_stream && !check(cudaStreamSynchronize(cs), "sync exec stats", err))
        return false;
    out = *h_exec_stats_;
    return true;
}

bool Device::bind(const Adapter* adapter, std::string& err) {
    // Non-hardcoded runtime detector: record every invocation of legacy global mutable binding.
    legacy_global_bind_seq_.fetch_add(1, std::memory_order_acq_rel);
    int current = -1;
    if (!check(cudaGetDevice(&current), "device", err)) return false;
    if (!slots_ || !qv_bridge_ || current != device_) {
        err = "Qwen4 LoRA: binding on the wrong device or before initialization";
        return false;
    }
    Descriptors table{};
    RoutedTable host{};
    float next_entry_scales[kSlots] = {};
    float* next_ord_a[kSlots] = {};
    float* next_ord_b[kSlots] = {};
    float next_routed_entry_scales[kLayers] = {};
    const float* next_rtd_dev_a[kLayers] = {};
    const float* next_rtd_dev_b[kLayers] = {};
    bool seen_qv[r1::kQvSlotCount] = {};
    struct FactorUpload {
        const Projection* proj;
        float* d_a;
        float* d_b;
    };
    std::vector<FactorUpload> ordinary_uploads;
    std::vector<r1::QvProjectionBinding> qv_bindings;
    auto* at = reinterpret_cast<float*>(reinterpret_cast<char*>(slots_) + kRegoOverhead);
    if (adapter) {
        if (adapter->projections.empty() || bytes(*adapter) > capacity_) {
            err = "Qwen4 LoRA: empty adapter or adapter exceeds the reserved memory";
            return false;
        }
        const size_t routed = routed_bytes(*adapter);
        if (routed > kRoutedBytes) {
            err = "Qwen4 LoRA: expert factors exceed the mapped host window";
            return false;
        }
        for (const auto& p : adapter->projections) {
            if (p.target == Target::ExpertDown) {
                if (p.layer < 0 || p.layer >= kLayers || table.routed[p.layer].rank ||
                    p.rank < 1 || p.rank > kRank || !(p.scale > 0) || !std::isfinite(p.scale) ||
                    p.in != kA3b.ff || p.out != kHidden ||
                    p.a.size() != (size_t) RoutedTable::experts * p.rank * p.in ||
                    p.b.size() != (size_t) RoutedTable::experts * p.rank * p.out) {
                    err = "Qwen4 LoRA: invalid or duplicate routed projection on layer " + std::to_string(p.layer);
                    return false;
                }
                table.routed[p.layer].rank = p.rank;
                continue;
            }
            const int i = slot_of(p.layer, p.target);
            if (i < 0 || p.rank < 1 || p.rank > kRank || !(p.scale > 0) || !std::isfinite(p.scale) ||
                p.in != inputs(p.target) || p.out != outputs(p.target) ||
                p.a.size() != (size_t) p.rank * p.in || p.b.size() != (size_t) p.rank * p.out) {
                err = "Qwen4 LoRA: invalid or duplicate projection on layer " + std::to_string(p.layer);
                return false;
            }
            float* const d_a = at;
            float* const d_b = at + p.a.size();
            if (is_qv_target(p.target)) {
                const r1::ProjectionKind kind = to_projection_kind(p.target);
                const int32_t qv_idx = r1::QvBridgeDevice::qv_slot_index(p.layer, kind);
                if (qv_idx < 0 || qv_idx >= r1::kQvSlotCount || seen_qv[qv_idx]) {
                    err = "Qwen4 LoRA: invalid or duplicate Q/V projection on layer " + std::to_string(p.layer);
                    return false;
                }
                seen_qv[qv_idx] = true;
                // Keep table.ordinary[i] zeroed so ReGo shrink/expand can NEVER touch Q or V in solo mode.
                r1::QvProjectionBinding qb{};
                qb.desc.adapter_generation = generation_;
                qb.desc.layer = p.layer;
                qb.desc.kind = kind;
                qb.desc.in_dim = p.in;
                qb.desc.out_dim = p.out;
                qb.desc.scale.alpha = static_cast<float>(static_cast<double>(p.scale) * static_cast<double>(p.rank));
                qb.desc.scale.rank = p.rank;
                qb.desc.scale.runtime_multiplier = 1.0f;
                qb.desc.scale.mode = r1::ScaleMode::StandardAlphaOverR;
                qb.desc.layout = r1::TensorLayout::RowMajor_A_RankIn_B_OutRank;
                qb.desc.gdn_order = r1::GdnChannelOrder::NotApplicable;
                qb.d_a = d_a;
                qb.d_b = d_b;
                qv_bindings.push_back(qb);
            } else {
                if (table.ordinary[i].rank) {
                    err = "Qwen4 LoRA: invalid or duplicate projection on layer " + std::to_string(p.layer);
                    return false;
                }
                table.ordinary[i] = {d_a, d_b, p.scale * runtime_scale_, p.rank};
                next_entry_scales[i] = p.scale;
                next_ord_a[i] = d_a;
                next_ord_b[i] = d_b;
            }
            ordinary_uploads.push_back({&p, d_a, d_b});
            at += p.a.size() + p.b.size();
        }
        if (routed && !reserve_routed(err)) return false;
    }

    ready_ = false;
    if (!check(cudaDeviceSynchronize(), "join before switch", err)) return false;
    if (adapter) {
        size_t offset = 0;
        for (const auto& p : adapter->projections) {
            if (p.target != Target::ExpertDown) continue;
            float* a = mapped_host_ + offset;
            float* b = a + p.a.size();
            std::memcpy(a, p.a.data(), p.a.size() * sizeof(float));
            transpose_routed_b(p.b.data(), b, p.rank, RoutedTable::experts);
            const float eff_scale = p.scale * runtime_scale_;
            host.slots[p.layer] = {a, b, eff_scale, p.rank};
            table.routed[p.layer] = {mapped_device_ + offset, mapped_device_ + offset + p.a.size(), eff_scale, p.rank};
            next_routed_entry_scales[p.layer] = p.scale;
            next_rtd_dev_a[p.layer] = mapped_device_ + offset;
            next_rtd_dev_b[p.layer] = mapped_device_ + offset + p.a.size();
            offset += p.a.size() + p.b.size();
        }
        for (const auto& u : ordinary_uploads) {
            if (!check(cudaMemcpy(u.d_a, u.proj->a.data(), u.proj->a.size() * sizeof(float),
                                  cudaMemcpyHostToDevice), "upload A", err) ||
                !check(cudaMemcpy(u.d_b, u.proj->b.data(), u.proj->b.size() * sizeof(float),
                                  cudaMemcpyHostToDevice), "upload B", err))
                return false;
        }
    }
    if (h_batch_mode_) *h_batch_mode_ = 0;
    batch_mode_active_ = false;
    if (d_batch_mode_ && !check(cudaMemset(d_batch_mode_, 0, sizeof(int32_t)), "reset batch mode", err)) return false;
    if (!qv_bridge_->bind_table(qv_bindings.empty() ? nullptr : qv_bindings.data(), qv_bindings.size(),
                                adapter ? generation_ : 0ull, runtime_scale_, err) ||
        !check(cudaMemcpy(slots_, &table, sizeof table, cudaMemcpyHostToDevice), "publish table", err) ||
        !check(cudaDeviceSynchronize(), "join after switch", err))
        return false;
    for (int i = 0; i < kSlots; ++i) {
        ranks_[i] = table.ordinary[i].rank;
        entry_scales_[i] = next_entry_scales[i];
        ord_a_[i] = next_ord_a[i];
        ord_b_[i] = next_ord_b[i];
    }
    for (int l = 0; l < kLayers; ++l) {
        routed_entry_scales_[l] = next_routed_entry_scales[l];
        rtd_dev_a_[l] = next_rtd_dev_a[l];
        rtd_dev_b_[l] = next_rtd_dev_b[l];
    }
    routed_host_ = host;
    ready_ = true;
    return true;
}

bool Device::set_runtime_scale(float scale, std::string& err) {
    if (!ready_ || !slots_ || !qv_bridge_) {
        err = "Qwen4 LoRA: set_runtime_scale called before initialization";
        return false;
    }
    if (!std::isfinite(scale)) {
        err = "Qwen4 LoRA: runtime scale must be finite";
        return false;
    }
    int current = -1;
    if (!check(cudaGetDevice(&current), "device", err)) return false;
    if (current != device_) {
        err = "Qwen4 LoRA: set_runtime_scale on the wrong device";
        return false;
    }
    if (!qv_bridge_->set_runtime_scale(scale, err)) return false;
    Descriptors next{};
    RoutedTable next_host = routed_host_;
    for (int i = 0; i < kSlots; ++i) {
        if (ranks_[i] > 0) next.ordinary[i] = {ord_a_[i], ord_b_[i], entry_scales_[i] * scale, ranks_[i]};
    }
    for (int l = 0; l < kLayers; ++l) {
        if (next_host.slots[l].rank > 0) {
            const float eff = routed_entry_scales_[l] * scale;
            next_host.slots[l].scale = eff;
            next.routed[l] = {rtd_dev_a_[l], rtd_dev_b_[l], eff, next_host.slots[l].rank};
        }
    }
    if (!check(cudaDeviceSynchronize(), "join before scale update", err) ||
        !check(cudaMemcpy(slots_, &next, sizeof next, cudaMemcpyHostToDevice), "publish scale table", err) ||
        !check(cudaDeviceSynchronize(), "join after scale update", err))
        return false;
    if (h_slot_tables_) {
        for (int s = 0; s < kMaxBatchSlots; ++s) {
            h_slot_tables_[s].runtime_scale = scale;
        }
    }
    routed_host_ = next_host;
    runtime_scale_ = scale;
    return true;
}

bool Device::bind_live_device_slots(const std::vector<LiveDeviceSlot>& live, std::string& err) {
    legacy_global_bind_seq_.fetch_add(1, std::memory_order_acq_rel);
    int current = -1;
    if (!check(cudaGetDevice(&current), "device", err)) return false;
    if (!slots_ || !qv_bridge_ || current != device_) {
        err = "Qwen4 LoRA: live binding on the wrong device or before initialization";
        return false;
    }
    Descriptors table{};
    RoutedTable host{};
    float next_entry_scales[kSlots] = {};
    float* next_ord_a[kSlots] = {};
    float* next_ord_b[kSlots] = {};
    float next_routed_entry_scales[kLayers] = {};
    const float* next_rtd_dev_a[kLayers] = {};
    const float* next_rtd_dev_b[kLayers] = {};
    std::vector<r1::QvProjectionBinding> qv_bindings;
    const uint64_t next_gen = live.empty() ? 0ull : (generation_ + 1ull);
    for (const auto& s : live) {
        if (s.rank < 1 || s.rank > kRank || !std::isfinite(s.scale) || !s.a || !s.b) {
            err = "Qwen4 LoRA: invalid live device slot on layer " + std::to_string(s.layer);
            return false;
        }
        if (s.target == Target::ExpertDown) {
            if (s.layer < 0 || s.layer >= kLayers || table.routed[s.layer].rank) {
                err = "Qwen4 LoRA: invalid or duplicate live routed slot on layer " + std::to_string(s.layer);
                return false;
            }
            if (s.scale != 0.0f) {
                table.routed[s.layer] = {s.a, s.b, s.scale, s.rank};
                next_routed_entry_scales[s.layer] = s.scale;
                next_rtd_dev_a[s.layer] = s.a;
                next_rtd_dev_b[s.layer] = s.b;
            }
            continue;
        }
        const int i = slot_of(s.layer, s.target);
        if (i < 0) {
            err = "Qwen4 LoRA: invalid live ordinary slot on layer " + std::to_string(s.layer);
            return false;
        }
        if (s.target == Target::Q || s.target == Target::V) {
            // Single-delta ownership with L1 QvBridgeDevice: route Q/V ONLY to qv_bridge_, keep ordinary rank=0!
            if (s.scale != 0.0f) {
                r1::QvProjectionBinding qb{};
                qb.desc.adapter_generation = next_gen;
                qb.desc.layer = static_cast<int32_t>(s.layer);
                qb.desc.kind = (s.target == Target::Q) ? r1::ProjectionKind::QSA_Q : r1::ProjectionKind::QSA_V;
                qb.desc.in_dim = inputs(s.target);
                qb.desc.out_dim = outputs(s.target);
                qb.desc.scale.rank = s.rank;
                qb.desc.scale.alpha = std::abs(s.scale) * static_cast<float>(s.rank);
                qb.desc.scale.runtime_multiplier = (s.scale < 0.0f) ? -1.0f : 1.0f;
                qb.desc.scale.mode = r1::ScaleMode::StandardAlphaOverR;
                qb.desc.layout = r1::TensorLayout::RowMajor_A_RankIn_B_OutRank;
                qb.desc.gdn_order = r1::GdnChannelOrder::NotApplicable;
                qb.d_a = s.a;
                qb.d_b = s.b;
                qv_bindings.push_back(qb);
            }
            table.ordinary[i] = {nullptr, nullptr, 0.0f, 0};
            continue;
        }
        if (table.ordinary[i].rank) {
            err = "Qwen4 LoRA: duplicate live ordinary slot on layer " + std::to_string(s.layer);
            return false;
        }
        if (s.scale != 0.0f) {
            table.ordinary[i] = {s.a, s.b, s.scale, s.rank};
            next_entry_scales[i] = s.scale;
            next_ord_a[i] = const_cast<float*>(s.a);
            next_ord_b[i] = const_cast<float*>(s.b);
        }
    }
    ready_ = false;
    if (h_batch_mode_) *h_batch_mode_ = 0;
    batch_mode_active_ = false;
    if (!check(cudaDeviceSynchronize(), "join before live bind", err)) return false;
    if (d_batch_mode_ && !check(cudaMemset(d_batch_mode_, 0, sizeof(int32_t)), "reset batch mode", err)) return false;
    if (!qv_bridge_->bind_table(qv_bindings.empty() ? nullptr : qv_bindings.data(), qv_bindings.size(),
                                next_gen, 1.0f, err)) return false;
    if (!check(cudaMemcpy(slots_, &table, sizeof table, cudaMemcpyHostToDevice), "publish live table", err) ||
        !check(cudaDeviceSynchronize(), "join after live bind", err)) return false;
    for (int i = 0; i < kSlots; ++i) {
        ranks_[i] = table.ordinary[i].rank;
        entry_scales_[i] = next_entry_scales[i];
        ord_a_[i] = next_ord_a[i];
        ord_b_[i] = next_ord_b[i];
    }
    for (int l = 0; l < kLayers; ++l) {
        routed_entry_scales_[l] = next_routed_entry_scales[l];
        rtd_dev_a_[l] = next_rtd_dev_a[l];
        rtd_dev_b_[l] = next_rtd_dev_b[l];
    }
    routed_host_ = host;
    generation_ = next_gen;
    runtime_scale_ = 1.0f;
    ready_ = true;
    return true;
}

bool Device::may_add(int64_t layer, Target target, void* stream) const {
    if (is_qv_target(target) && !concurrent_mode_enabled_ && !batch_mode_active_) {
        return ready_ && qv_bridge_ &&
               qv_bridge_->may_add(static_cast<int32_t>(layer), to_projection_kind(target), stream);
    }
    const int i = slot_of(layer, target);
    if (!ready_ || i < 0) return true;
    cudaStreamCaptureStatus capture{};
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        return true;
    }
    if (runtime_scale_ == 0.0f) return false;
    if (batch_mode_active_ || concurrent_mode_enabled_) return active_max_rank_[i] != 0;
    return ranks_[i] != 0;
}

bool Device::may_add_snapshot(const ImmutableAdapterSnapshot* snap, int64_t layer, Target target, void* stream,
                              float phase_scale) const {
    if (!snap) return may_add(layer, target, stream);
    const int i = slot_of(layer, target);
    if (!ready_ || i < 0 || snap->is_base || runtime_scale_ == 0.0f || phase_scale == 0.0f) return false;
    const auto* ds = static_cast<const DeviceSnapshot*>(snap->device_handle.ptr);
    return ds != nullptr && ds->ordinary_ranks[i] > 0;
}

const RoutedSlot* Device::routed_slot_for_snapshot(const ImmutableAdapterSnapshot* snap, int64_t layer,
                                                   float phase_scale) const {
    if (!snap) return routed_active(layer) ? routed_slot(layer) : nullptr;
    if (!ready_ || layer < 0 || layer >= kLayers || snap->is_base || runtime_scale_ == 0.0f || phase_scale == 0.0f) {
        return nullptr;
    }
    const auto* ds = static_cast<const DeviceSnapshot*>(snap->device_handle.ptr);
    if (!ds || !ds->d_routed || ds->routed_ranks[layer] <= 0) return nullptr;
    return ds->d_routed + layer;
}

template <class X, class Y>
bool Device::add_snapshot(const ImmutableAdapterSnapshot* snap, int64_t layer, Target target, const X* x, Y* y,
                          int64_t rows, void* stream, std::string& err, float phase_scale) const {
    if (!snap) return add(layer, target, x, y, rows, stream, err, 0);
    const int i = slot_of(layer, target);
    if (!ready_ || i < 0 || !x || !y || rows <= 0) {
        err = "Qwen4 LoRA: invalid snapshot projection or incomplete binding";
        return false;
    }
    if (snap->is_revoked()) {
        err = "ERR adapter_unloaded";
        return false;
    }
    r1::ProjectionDeltaGuard* active_guard = guard_.is_pass_active() ? &guard_ : nullptr;
    // Mutually-exclusive snapshot prefill path (qv_bridge_ is never invoked here):
    // claim under each projection's canonical owner while keeping strict per-(layer, kind) atomic bitmask dedup.
    const r1::DeltaOrigin claim_origin =
        is_qv_target(target) ? r1::DeltaOrigin::QsaQvFp32Bridge : r1::DeltaOrigin::RegoOrdinaryKernel;
    if (active_guard &&
        !active_guard->try_claim(static_cast<int32_t>(layer), to_projection_kind(target), claim_origin, err)) {
        return false;
    }
    const float eff_scale = runtime_scale_ * phase_scale;
    if (snap->is_base || eff_scale == 0.0f) return true;
    const auto* ds = static_cast<const DeviceSnapshot*>(snap->device_handle.ptr);
    if (!ds || !ds->d_ordinary) {
        err = "ERR adapter_device_snapshot_missing";
        return false;
    }
    const int rank = ds->ordinary_ranks[i];
    if (!rank) return true;
    const auto cs = static_cast<cudaStream_t>(stream);
    const int in = inputs(target), out = outputs(target);
    // Dedicated prefill rank scratch (strictly disjoint from decode z_ so prefill & decode never alias).
    float* z = d_z_prefill_ + (int) target * kRows * kRank;
    for (int64_t start = 0; start < rows; start += kRows) {
        const int n = (int) std::min<int64_t>(rows - start, kRows);
        shrink_kernel<<<dim3(rank, n), kThreads, 0, cs>>>(ds->d_ordinary + i, x + start * in, z, in, eff_scale);
        if (!check(cudaGetLastError(), "snapshot shrink", err)) return false;
        expand_kernel<<<dim3((out * 32 + kThreads - 1) / kThreads, n), kThreads, 0, cs>>>(
            ds->d_ordinary + i, z, y + start * out, out, eff_scale);
        if (!check(cudaGetLastError(), "snapshot expand", err)) return false;
    }
    return true;
}

template <class X, class Y>
bool Device::add(int64_t layer, Target target, const X* x, Y* y, int64_t rows, void* stream, std::string& err,
                 int row_offset) const {
    if (!ready_ || !x || !y || rows <= 0) {
        err = "Qwen4 LoRA: invalid projection or incomplete binding";
        return false;
    }
    r1::ProjectionDeltaGuard* active_guard = guard_.is_pass_active() ? &guard_ : nullptr;
    // Strict single-delta ownership:
    // - Legacy/Training solo mode (!concurrent_mode_enabled_ && !batch_mode_active_): Q/V go ONLY through L1 qv_bridge_.
    // - C4 Concurrent mode (concurrent_mode_enabled_ || batch_mode_active_): ALL 6 targets go ONLY through 2D batched kernel.
    if (is_qv_target(target) && !concurrent_mode_enabled_ && !batch_mode_active_) {
        if (!qv_bridge_) {
            err = "Qwen4 LoRA: Q/V bridge is not initialized";
            return false;
        }
        const r1::ProjectionKind kind = to_projection_kind(target);
        if constexpr (std::is_same_v<X, float> && std::is_same_v<Y, float>) {
            return qv_bridge_->add_f32_f32(static_cast<int32_t>(layer), kind, x, y, rows, stream, active_guard, err);
        } else if constexpr (std::is_same_v<X, uint16_t> && std::is_same_v<Y, float>) {
            return qv_bridge_->add_f16_f32(static_cast<int32_t>(layer), kind, x, y, rows, stream, active_guard, err);
        } else {
            return qv_bridge_->add_f16_bf16(static_cast<int32_t>(layer), kind, x, y, rows, stream, active_guard, err);
        }
    }
    const int i = slot_of(layer, target);
    if (i < 0) {
        err = "Qwen4 LoRA: invalid projection or incomplete binding";
        return false;
    }
    // Mutually-exclusive concurrent/batched path (Q/V reaches here ONLY when concurrent_mode_enabled_ || batch_mode_active_,
    // where qv_bridge_ was explicitly bypassed above). Claim under canonical owner so strict_owner_ passes while
    // per-(layer, kind) atomic single-claim enforcement still blocks any duplicate delta application!
    // Multi-chunk SharedDown (row_offset > 0) is part of the same layer's chunked SharedDown pass and claims only at row_offset == 0.
    const r1::DeltaOrigin claim_origin =
        is_qv_target(target) ? r1::DeltaOrigin::QsaQvFp32Bridge : r1::DeltaOrigin::RegoOrdinaryKernel;
    const bool skip_chunk_claim = (target == Target::SharedDown && row_offset > 0);
    if (active_guard && !skip_chunk_claim &&
        !active_guard->try_claim(static_cast<int32_t>(layer), to_projection_kind(target), claim_origin, err)) {
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture{};
    if (!check(cudaStreamIsCapturing(cs, &capture), "query capture", err)) return false;
    const bool capturing = (capture != cudaStreamCaptureStatusNone);
    const bool use_batched = capturing || batch_mode_active_ || concurrent_mode_enabled_;
    const int rank = capturing
        ? kRank
        : (runtime_scale_ == 0.0f ? 0 : ((batch_mode_active_ || concurrent_mode_enabled_) ? active_max_rank_[i] : ranks_[i]));
    if (!rank) return true;
    const int in = inputs(target), out = outputs(target);
    auto* z = reinterpret_cast<float*>(reinterpret_cast<char*>(slots_) + sizeof(Descriptors)) +
              (int) target * kRows * kRank;
    for (int64_t start = 0; start < rows; start += kRows) {
        const int n = (int) std::min<int64_t>(rows - start, kRows);
        const int rbase = row_offset + (int) start;
        if (use_batched) {
            batched_shrink_kernel<<<dim3(rank, n), kThreads, 0, cs>>>(
                slots_, i, d_batch_mode_, d_row_slot_id_, d_row_scale_, d_row_phase_, d_slot_tables_,
                exec_stats_enabled_ ? d_exec_stats_ : nullptr,
                kMaxBatchSlots, kMaxBatchRows, rbase, x + start * in, z, in);
            if (!check(cudaGetLastError(), "batched shrink", err)) return false;
            batched_expand_kernel<<<dim3((out * 32 + kThreads - 1) / kThreads, n), kThreads, 0, cs>>>(
                slots_, i, d_batch_mode_, d_row_slot_id_, d_row_scale_, d_slot_tables_,
                kMaxBatchSlots, kMaxBatchRows, rbase, z, y + start * out, out);
            if (!check(cudaGetLastError(), "batched expand", err)) return false;
        } else {
            // Legacy eager solo mode: slots_[i].scale already holds p.scale * runtime_scale_.
            shrink_kernel<<<dim3(rank, n), kThreads, 0, cs>>>(slots_ + i, x + start * in, z, in, 1.0f);
            if (!check(cudaGetLastError(), "shrink", err)) return false;
            expand_kernel<<<dim3((out * 32 + kThreads - 1) / kThreads, n), kThreads, 0, cs>>>(
                slots_ + i, z, y + start * out, out, 1.0f);
            if (!check(cudaGetLastError(), "expand", err)) return false;
        }
    }
    return true;
}

template bool Device::add(int64_t, Target, const float*, float*, int64_t, void*, std::string&, int) const;
template bool Device::add(int64_t, Target, const uint16_t*, float*, int64_t, void*, std::string&, int) const;
template bool Device::add(int64_t, Target, const uint16_t*, uint16_t*, int64_t, void*, std::string&, int) const;

template bool Device::add_snapshot(const ImmutableAdapterSnapshot*, int64_t, Target, const float*, float*, int64_t, void*, std::string&, float) const;
template bool Device::add_snapshot(const ImmutableAdapterSnapshot*, int64_t, Target, const uint16_t*, float*, int64_t, void*, std::string&, float) const;
template bool Device::add_snapshot(const ImmutableAdapterSnapshot*, int64_t, Target, const uint16_t*, uint16_t*, int64_t, void*, std::string&, float) const;

}  // namespace basalt::models::qwen4exp::lora
