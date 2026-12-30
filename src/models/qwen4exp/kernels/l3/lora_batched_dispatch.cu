#include "lora_batched_dispatch.cuh"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace basalt::models::qwen4exp::lora::l3 {
namespace {

bool check_cuda_op(cudaError_t err, const char* op, std::string& out_err) {
    if (err == cudaSuccess) {
        return true;
    }
    out_err = std::string("ERR cuda_error ") + op + ": " + cudaGetErrorString(err);
    return false;
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20u) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

__device__ __forceinline__ float load_as_f32(const float* p, std::size_t idx) {
    return p[idx];
}

__device__ __forceinline__ float load_as_f32(const __half* p, std::size_t idx) {
    return __half2float(p[idx]);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// Fused Per-Row Indexed Multi-LoRA Kernels (CUDA Graph Safe, Zero Recapture)
// ============================================================================
// Deterministic reduction guarantee:
// For any row `t`, thread `tid` visits `k = tid, tid+128, ...` in identical order to T=1 single-request,
// warp-reduces each of the 4 warps, and thread 0 sums warp_sum[0..3] in fixed order.
// Therefore mixed-batch outputs are BIT-FOR-BIT identical (max_abs_err == 0.0) to T=1 reference!
template <typename XType>
__global__ void batched_shrink_kernel(
    const XType* __restrict__ x,
    float* __restrict__ z_target,
    const int32_t* __restrict__ row_slot_id,
    const AdapterSlotBinding* __restrict__ slot_bindings,
    uint32_t* __restrict__ revoked_trap,
    int32_t max_slots,
    int32_t ord_slot_idx,
    int32_t in_dim) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t slot = row_slot_id[row];
    if (slot < 0 || slot >= max_slots) {
        return;  // Padding row: leave untouched.
    }

    const AdapterSlotBinding bind = slot_bindings[slot];
    if ((bind.flags & kBindingRevoked) != 0u) {
        if (tid == 0 && r == 0 && revoked_trap != nullptr) {
            atomicOr(revoked_trap, 1u);
        }
        return;
    }
    if ((bind.flags & kBindingActive) == 0u || bind.generation_id == 0ull || bind.ordinary_table == nullptr) {
        return;  // BASE row: zero LoRA delta.
    }

    const DeviceSlotDesc desc = bind.ordinary_table[ord_slot_idx];
    if (r >= desc.rank || desc.rank <= 0 || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const float* a_row = desc.a + static_cast<std::size_t>(r) * static_cast<std::size_t>(in_dim);
    const std::size_t x_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);

    float acc = 0.0f;
    for (int32_t k = tid; k < in_dim; k += 128) {
        acc = fmaf(a_row[k], load_as_f32(x, x_base + static_cast<std::size_t>(k)), acc);
    }

    acc = warp_reduce_sum(acc);

    __shared__ float warp_sums[4];
    const int32_t lane = tid & 31;
    const int32_t warp_id = tid >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
        z_target[static_cast<std::size_t>(row) * static_cast<std::size_t>(kMaxRank) + static_cast<std::size_t>(r)] =
            total;
    }
}

__global__ void batched_expand_kernel(
    const float* __restrict__ z_target,
    float* __restrict__ y,
    const int32_t* __restrict__ row_slot_id,
    const AdapterSlotBinding* __restrict__ slot_bindings,
    uint32_t* __restrict__ revoked_trap,
    int32_t max_slots,
    int32_t ord_slot_idx,
    int32_t out_dim) {
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t col = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (col >= out_dim) {
        return;
    }

    const int32_t slot = row_slot_id[row];
    if (slot < 0 || slot >= max_slots) {
        return;  // Padding row: zero writes to y.
    }

    const AdapterSlotBinding bind = slot_bindings[slot];
    if ((bind.flags & kBindingRevoked) != 0u) {
        if (lane == 0 && col == 0 && revoked_trap != nullptr) {
            atomicOr(revoked_trap, 1u);
        }
        return;
    }
    if ((bind.flags & kBindingActive) == 0u || bind.generation_id == 0ull || bind.ordinary_table == nullptr) {
        return;  // BASE row: zero writes to y (bit-exact preservation including -0.0f).
    }

    const DeviceSlotDesc desc = bind.ordinary_table[ord_slot_idx];
    if (desc.rank <= 0 || desc.a == nullptr || desc.b == nullptr) {
        return;
    }

    const float* b_row = desc.b + static_cast<std::size_t>(col) * static_cast<std::size_t>(desc.rank);
    const float* z_row = z_target + static_cast<std::size_t>(row) * static_cast<std::size_t>(kMaxRank);

    float acc = 0.0f;
    for (int32_t r = lane; r < desc.rank; r += 32) {
        acc = fmaf(b_row[r], z_row[r], acc);
    }
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        const std::size_t y_idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(out_dim) +
                                  static_cast<std::size_t>(col);
        y[y_idx] = fmaf(desc.scale, acc, y[y_idx]);
    }
}

// ============================================================================
// Grouped-By-Generation Gather/Scatter Kernels (Eager Multi-LoRA Path)
// ============================================================================
__global__ void grouped_shrink_fp32_kernel(
    const float* __restrict__ x,
    float* __restrict__ z_target,
    const int32_t* __restrict__ group_rows,
    const DeviceSlotDesc* __restrict__ ordinary_table,
    int32_t ord_slot_idx,
    int32_t in_dim) {
    const DeviceSlotDesc desc = ordinary_table[ord_slot_idx];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= desc.rank || desc.rank <= 0 || desc.a == nullptr || desc.b == nullptr) {
        return;
    }
    const int32_t row = group_rows[blockIdx.y];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const float* a_row = desc.a + static_cast<std::size_t>(r) * static_cast<std::size_t>(in_dim);
    const float* x_row = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);

    float acc = 0.0f;
    for (int32_t k = tid; k < in_dim; k += 128) {
        acc = fmaf(a_row[k], x_row[k], acc);
    }
    acc = warp_reduce_sum(acc);

    __shared__ float warp_sums[4];
    const int32_t lane = tid & 31;
    const int32_t warp_id = tid >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
        z_target[static_cast<std::size_t>(row) * static_cast<std::size_t>(kMaxRank) + static_cast<std::size_t>(r)] =
            total;
    }
}

__global__ void grouped_expand_fp32_kernel(
    const float* __restrict__ z_target,
    float* __restrict__ y,
    const int32_t* __restrict__ group_rows,
    const DeviceSlotDesc* __restrict__ ordinary_table,
    int32_t ord_slot_idx,
    int32_t out_dim) {
    const DeviceSlotDesc desc = ordinary_table[ord_slot_idx];
    if (desc.rank <= 0 || desc.a == nullptr || desc.b == nullptr) {
        return;
    }
    const int32_t col = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (col >= out_dim) {
        return;
    }
    const int32_t row = group_rows[blockIdx.y];

    const float* b_row = desc.b + static_cast<std::size_t>(col) * static_cast<std::size_t>(desc.rank);
    const float* z_row = z_target + static_cast<std::size_t>(row) * static_cast<std::size_t>(kMaxRank);

    float acc = 0.0f;
    for (int32_t r = lane; r < desc.rank; r += 32) {
        acc = fmaf(b_row[r], z_row[r], acc);
    }
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        const std::size_t y_idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(out_dim) +
                                  static_cast<std::size_t>(col);
        y[y_idx] = fmaf(desc.scale, acc, y[y_idx]);
    }
}

// ============================================================================
// Mixed-Adapter Routed MoE ExpertDown Kernel (Block-Private Shared Scratch)
// ============================================================================
// One thread block (128 threads = 4 warps) per (token, expert) dispatch entry.
// Resolves each entry's adapter via entry_row_idx[e] -> row_slot_id[row] -> slot_bindings[slot].
// Uses block-private __shared__ float z_shared[kMaxRank] -> ZERO global scratch aliasing!
__global__ void batched_routed_tiles_fp32_kernel(
    const float* __restrict__ x_entries,
    float* __restrict__ y_entries,
    const int32_t* __restrict__ entry_row_idx,
    const int32_t* __restrict__ entry_expert_id,
    const int32_t* __restrict__ row_slot_id,
    const AdapterSlotBinding* __restrict__ slot_bindings,
    uint32_t* __restrict__ revoked_trap,
    int32_t max_slots,
    int32_t layer,
    int32_t in_dim,
    int32_t out_dim) {
    const int32_t entry = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp_id = tid >> 5;

    const int32_t row = entry_row_idx[entry];
    if (row < 0) {
        return;
    }
    const int32_t slot = row_slot_id[row];
    if (slot < 0 || slot >= max_slots) {
        return;
    }

    const AdapterSlotBinding bind = slot_bindings[slot];
    if ((bind.flags & kBindingRevoked) != 0u) {
        if (tid == 0 && revoked_trap != nullptr) {
            atomicOr(revoked_trap, 1u);
        }
        return;
    }
    if ((bind.flags & kBindingActive) == 0u || bind.generation_id == 0ull || bind.routed_table == nullptr) {
        return;  // BASE row: untouched.
    }

    const DeviceRoutedSlotDesc rdesc = bind.routed_table[layer];
    if (rdesc.rank <= 0 || rdesc.a == nullptr || rdesc.b == nullptr) {
        return;
    }

    const int32_t eid = entry_expert_id[entry];
    if (eid < 0 || eid >= kExperts) {
        return;
    }
    const int32_t dense_e = (rdesc.expert_to_dense != nullptr) ? rdesc.expert_to_dense[eid] : eid;
    if (dense_e < 0 || dense_e >= rdesc.dense_experts) {
        return;  // Expert has no LoRA delta in this adapter.
    }

    const std::size_t a_stride = static_cast<std::size_t>(rdesc.rank) * static_cast<std::size_t>(in_dim);
    const std::size_t b_stride = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(rdesc.rank);
    const float* a_e = rdesc.a + static_cast<std::size_t>(dense_e) * a_stride;
    const float* b_e = rdesc.b + static_cast<std::size_t>(dense_e) * b_stride;
    const float* x_e = x_entries + static_cast<std::size_t>(entry) * static_cast<std::size_t>(in_dim);
    float* y_e = y_entries + static_cast<std::size_t>(entry) * static_cast<std::size_t>(out_dim);

    __shared__ float z_shared[kMaxRank];

    // Shrink: 4 warps compute distinct rank channels in parallel.
    for (int32_t r = warp_id; r < rdesc.rank; r += 4) {
        const float* a_row = a_e + static_cast<std::size_t>(r) * static_cast<std::size_t>(in_dim);
        float acc = 0.0f;
        for (int32_t k = lane; k < in_dim; k += 32) {
            acc = fmaf(a_row[k], x_e[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            z_shared[r] = acc;
        }
    }
    __syncthreads();

    // Expand: 128 threads cover output columns with deterministic rank reduction.
    for (int32_t col = tid; col < out_dim; col += 128) {
        const float* b_row = b_e + static_cast<std::size_t>(col) * static_cast<std::size_t>(rdesc.rank);
        float acc = 0.0f;
        for (int32_t r = 0; r < rdesc.rank; ++r) {
            acc = fmaf(b_row[r], z_shared[r], acc);
        }
        y_e[col] = fmaf(rdesc.scale, acc, y_e[col]);
    }
}

}  // namespace

std::string BatchExecutionTelemetry::to_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"batch_id\":" << batch_id << ","
        << "\"step_seq\":" << step_seq << ","
        << "\"total_rows\":" << total_rows << ","
        << "\"active_rows\":" << active_rows << ","
        << "\"distinct_adapters_in_batch\":" << distinct_adapters_in_batch << ","
        << "\"distinct_non_base_adapters_in_batch\":" << distinct_non_base_adapters_in_batch << ","
        << "\"kernel_dispatch_us\":" << kernel_dispatch_us << ","
        << "\"active_slots\":[";
    for (std::size_t i = 0; i < active_slots.size(); ++i) {
        const auto& s = active_slots[i];
        if (i > 0) oss << ",";
        oss << "{"
            << "\"slot_id\":" << s.slot_id << ","
            << "\"req_id\":\"" << json_escape(s.req_id) << "\","
            << "\"npc_session_id\":\"" << json_escape(s.npc_session_id) << "\","
            << "\"adapter_name\":\"" << json_escape(s.adapter_name) << "\","
            << "\"adapter_id\":" << s.adapter_id << ","
            << "\"generation_id\":" << s.generation_id << ","
            << "\"row_offset\":" << s.row_offset << ","
            << "\"row_count\":" << s.row_count
            << "}";
    }
    oss << "]}";
    return oss.str();
}

std::vector<CpuRoutedJobGroup> partition_cpu_routed_jobs(
    int layer,
    const std::vector<CpuRoutedEntry>& entries,
    const std::vector<int32_t>& row_slot_ids,
    const std::vector<SlotPin>& slot_pins) {
    std::map<int32_t, const SlotPin*> pin_by_slot;
    for (const auto& p : slot_pins) {
        if (p.valid() && p.slot_id >= 0) {
            pin_by_slot[p.slot_id] = &p;
        }
    }

    // Key by (expert_id, generation_id) so distinct adapters routing to the same CPU expert
    // are strictly separated into distinct jobs with their own immutable HostRoutedExpertView.
    using Key = std::pair<int32_t, uint64_t>;
    std::map<Key, CpuRoutedJobGroup> grouped;

    for (const auto& e : entries) {
        if (e.row_idx < 0 || static_cast<std::size_t>(e.row_idx) >= row_slot_ids.size()) {
            continue;
        }
        const int32_t slot = row_slot_ids[static_cast<std::size_t>(e.row_idx)];
        if (slot < 0) {
            continue;
        }
        auto pit = pin_by_slot.find(slot);
        if (pit == pin_by_slot.end()) {
            continue;
        }
        const SlotPin* pin = pit->second;
        const Key key{e.expert_id, pin->generation_id};
        auto& job = grouped[key];
        if (job.entry_indices.empty()) {
            job.expert_id = e.expert_id;
            job.adapter_id = pin->adapter_id;
            job.generation_id = pin->generation_id;
            if (pin->snapshot && !pin->snapshot->is_base()) {
                job.expert_delta = pin->snapshot->host_routed_expert(layer, e.expert_id);
            }
        }
        job.entry_indices.push_back(e.entry_idx);
    }

    std::vector<CpuRoutedJobGroup> out;
    out.reserve(grouped.size());
    for (auto& kv : grouped) {
        out.push_back(std::move(kv.second));
    }
    return out;
}

BatchedLoraDispatcher::BatchedLoraDispatcher(int32_t max_rows, int32_t max_slots)
    : max_rows_(max_rows), max_slots_(max_slots) {}

BatchedLoraDispatcher::~BatchedLoraDispatcher() {
    if (d_z_) cudaFree(d_z_);
    if (d_row_slot_id_) cudaFree(d_row_slot_id_);
    if (d_slot_bindings_) cudaFree(d_slot_bindings_);
    if (d_grouped_rows_) cudaFree(d_grouped_rows_);
    if (d_revoked_trap_) cudaFree(d_revoked_trap_);
    if (h_row_slot_id_) cudaFreeHost(h_row_slot_id_);
    if (h_slot_bindings_) cudaFreeHost(h_slot_bindings_);
    if (h_grouped_rows_) cudaFreeHost(h_grouped_rows_);
}

bool BatchedLoraDispatcher::init(std::string& out_error) {
    if (initialized_) {
        return true;
    }
    if (max_rows_ <= 0 || max_slots_ <= 0 || max_slots_ > kMaxBatchSlots) {
        out_error = "ERR invalid_dispatcher_capacity";
        return false;
    }

    const std::size_t z_bytes = static_cast<std::size_t>(kNumOrdinaryTargets) *
                                static_cast<std::size_t>(max_rows_) *
                                static_cast<std::size_t>(kMaxRank) * sizeof(float);
    const std::size_t row_bytes = static_cast<std::size_t>(max_rows_) * sizeof(int32_t);
    const std::size_t bind_bytes = static_cast<std::size_t>(max_slots_) * sizeof(AdapterSlotBinding);

    if (!check_cuda_op(cudaMalloc(&d_z_, z_bytes), "cudaMalloc(d_z)", out_error) ||
        !check_cuda_op(cudaMalloc(&d_row_slot_id_, row_bytes), "cudaMalloc(d_row_slot_id)", out_error) ||
        !check_cuda_op(cudaMalloc(&d_slot_bindings_, bind_bytes), "cudaMalloc(d_slot_bindings)", out_error) ||
        !check_cuda_op(cudaMalloc(&d_grouped_rows_, row_bytes), "cudaMalloc(d_grouped_rows)", out_error) ||
        !check_cuda_op(cudaMalloc(&d_revoked_trap_, sizeof(uint32_t)), "cudaMalloc(d_revoked_trap)", out_error) ||
        !check_cuda_op(cudaMemset(d_revoked_trap_, 0, sizeof(uint32_t)), "cudaMemset(d_revoked_trap)", out_error) ||
        !check_cuda_op(cudaHostAlloc(&h_row_slot_id_, row_bytes, cudaHostAllocDefault), "cudaHostAlloc(h_row_slot_id)", out_error) ||
        !check_cuda_op(cudaHostAlloc(&h_slot_bindings_, bind_bytes, cudaHostAllocDefault), "cudaHostAlloc(h_slot_bindings)", out_error) ||
        !check_cuda_op(cudaHostAlloc(&h_grouped_rows_, row_bytes, cudaHostAllocDefault), "cudaHostAlloc(h_grouped_rows)", out_error)) {
        return false;
    }

    for (int32_t i = 0; i < max_rows_; ++i) {
        h_row_slot_id_[i] = -1;
        h_grouped_rows_[i] = -1;
    }
    for (int32_t s = 0; s < max_slots_; ++s) {
        h_slot_bindings_[s] = AdapterSlotBinding{};
    }

    workspace_vram_bytes_ = z_bytes + row_bytes * 2 + bind_bytes + sizeof(uint32_t);
    initialized_ = true;
    return true;
}

bool BatchedLoraDispatcher::stage_batch(
    const ImmutableAdapterBank& bank,
    uint64_t batch_id,
    uint64_t step_seq,
    const std::vector<int32_t>& row_slot_ids,
    const std::vector<SlotPin>& slot_pins,
    BatchExecutionTelemetry& out_telemetry,
    std::string& out_error) {
    if (!initialized_) {
        out_error = "ERR dispatcher_not_initialized";
        return false;
    }
    const int32_t rows = static_cast<int32_t>(row_slot_ids.size());
    if (rows <= 0 || rows > max_rows_) {
        out_error = "ERR invalid_batch_rows";
        return false;
    }

    // Reset all slot bindings to inactive before staging this step.
    for (int32_t s = 0; s < max_slots_; ++s) {
        h_slot_bindings_[s] = AdapterSlotBinding{};
    }

    std::map<int32_t, const SlotPin*> pin_by_slot;
    for (const auto& pin : slot_pins) {
        if (pin.slot_id < 0 || pin.slot_id >= max_slots_) {
            out_error = "ERR pin_slot_id_out_of_range";
            return false;
        }
        if (pin_by_slot.count(pin.slot_id)) {
            out_error = "ERR duplicate_slot_pin";
            return false;
        }
        pin_by_slot[pin.slot_id] = &pin;
    }

    // Verify every slot referenced by any row in this physical batch (fail closed on revocation!).
    std::map<int32_t, std::pair<int32_t, int32_t>> slot_row_stats;  // slot_id -> (first_row, count)
    int32_t active_rows = 0;
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t slot = row_slot_ids[static_cast<std::size_t>(r)];
        if (slot < 0) {
            h_row_slot_id_[r] = -1;
            continue;
        }
        if (slot >= max_slots_) {
            out_error = "ERR row_slot_id_out_of_range";
            return false;
        }
        auto pit = pin_by_slot.find(slot);
        if (pit == pin_by_slot.end()) {
            out_error = "ERR unpinned_active_slot";
            return false;
        }
        const SlotPin& pin = *pit->second;
        if (!bank.verify_slot_pin(pin, out_error)) {
            // Mark binding revoked too so even a buggy caller cannot silently fall back to BASE.
            h_slot_bindings_[slot].flags = kBindingRevoked;
            return false;
        }

        h_row_slot_id_[r] = slot;
        ++active_rows;
        auto it = slot_row_stats.find(slot);
        if (it == slot_row_stats.end()) {
            slot_row_stats[slot] = {r, 1};
        } else {
            it->second.second += 1;
        }
    }

    // Populate device-copyable AdapterSlotBinding table & sanitized BatchExecutionTelemetry.
    out_telemetry = BatchExecutionTelemetry{};
    out_telemetry.batch_id = batch_id;
    out_telemetry.step_seq = step_seq;
    out_telemetry.total_rows = rows;
    out_telemetry.active_rows = active_rows;

    std::set<std::pair<uint32_t, uint64_t>> distinct_all;
    std::set<uint64_t> distinct_non_base;

    for (const auto& kv : slot_row_stats) {
        const int32_t slot = kv.first;
        const SlotPin& pin = *pin_by_slot[slot];
        const auto& snap = pin.snapshot;

        AdapterSlotBinding b;
        b.ordinary_table = snap->is_base() ? nullptr : snap->device_ordinary_table();
        b.routed_table = snap->is_base() ? nullptr : snap->device_routed_table();
        b.generation_id = snap->generation_id();
        b.adapter_id = snap->adapter_id();
        b.flags = kBindingActive;
        h_slot_bindings_[slot] = b;

        distinct_all.insert({snap->adapter_id(), snap->generation_id()});
        if (!snap->is_base() && snap->generation_id() > 0) {
            distinct_non_base.insert(snap->generation_id());
        }

        ActiveSlotTelemetry st;
        st.slot_id = slot;
        st.req_id = pin.req_id;
        st.npc_session_id = pin.npc_session_id;
        st.adapter_name = snap->adapter_name();
        st.adapter_id = snap->adapter_id();
        st.generation_id = snap->generation_id();
        st.row_offset = kv.second.first;
        st.row_count = kv.second.second;
        out_telemetry.active_slots.push_back(std::move(st));
    }

    out_telemetry.distinct_adapters_in_batch = static_cast<int32_t>(distinct_all.size());
    out_telemetry.distinct_non_base_adapters_in_batch = static_cast<int32_t>(distinct_non_base.size());
    last_staged_rows_ = rows;
    return true;
}

bool BatchedLoraDispatcher::record_stage_copies(int32_t rows, cudaStream_t stream, std::string& out_error) {
    if (!initialized_ || rows <= 0 || rows > max_rows_) {
        out_error = "ERR invalid_record_stage_copies_args";
        return false;
    }
    if (!check_cuda_op(
            cudaMemcpyAsync(d_row_slot_id_, h_row_slot_id_, static_cast<std::size_t>(rows) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(d_row_slot_id)", out_error)) {
        return false;
    }
    if (!check_cuda_op(
            cudaMemcpyAsync(d_slot_bindings_, h_slot_bindings_,
                            static_cast<std::size_t>(max_slots_) * sizeof(AdapterSlotBinding),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(d_slot_bindings)", out_error)) {
        return false;
    }
    return true;
}

bool BatchedLoraDispatcher::add_ordinary_fp32(
    int layer,
    OrdinaryTarget target,
    const float* d_x,
    float* d_y,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t max_rank_hint,
    cudaStream_t stream,
    std::string& out_error) {
    if (!initialized_ || rows <= 0 || rows > max_rows_ || in_dim <= 0 || out_dim <= 0) {
        out_error = "ERR invalid_add_ordinary_fp32_args";
        return false;
    }
    const int32_t ord_slot = ordinary_slot_index(layer, target);
    if (ord_slot < 0) {
        out_error = "ERR invalid_layer_target_pair";
        return false;
    }

    // Disjoint per-target scratch slice so concurrent Q/K/V/O/GdnOut/SharedDown streams NEVER alias!
    float* z_target = d_z_ + static_cast<std::size_t>(target) *
                                 static_cast<std::size_t>(max_rows_) *
                                 static_cast<std::size_t>(kMaxRank);

    const int32_t launch_rank = (max_rank_hint > 0 && max_rank_hint <= kMaxRank) ? max_rank_hint : kMaxRank;
    const dim3 shrink_grid(static_cast<unsigned int>(launch_rank), static_cast<unsigned int>(rows));
    batched_shrink_kernel<float><<<shrink_grid, 128, 0, stream>>>(
        d_x, z_target, d_row_slot_id_, d_slot_bindings_, d_revoked_trap_, max_slots_, ord_slot, in_dim);

    const unsigned int expand_bx = static_cast<unsigned int>((static_cast<int64_t>(out_dim) * 32 + 127) / 128);
    const dim3 expand_grid(expand_bx, static_cast<unsigned int>(rows));
    batched_expand_kernel<<<expand_grid, 128, 0, stream>>>(
        z_target, d_y, d_row_slot_id_, d_slot_bindings_, d_revoked_trap_, max_slots_, ord_slot, out_dim);

    return check_cuda_op(cudaGetLastError(), "add_ordinary_fp32", out_error);
}

bool BatchedLoraDispatcher::add_ordinary_fp16_to_fp32(
    int layer,
    OrdinaryTarget target,
    const __half* d_x,
    float* d_y,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t max_rank_hint,
    cudaStream_t stream,
    std::string& out_error) {
    if (!initialized_ || rows <= 0 || rows > max_rows_ || in_dim <= 0 || out_dim <= 0) {
        out_error = "ERR invalid_add_ordinary_fp16_args";
        return false;
    }
    const int32_t ord_slot = ordinary_slot_index(layer, target);
    if (ord_slot < 0) {
        out_error = "ERR invalid_layer_target_pair";
        return false;
    }

    float* z_target = d_z_ + static_cast<std::size_t>(target) *
                                 static_cast<std::size_t>(max_rows_) *
                                 static_cast<std::size_t>(kMaxRank);

    const int32_t launch_rank = (max_rank_hint > 0 && max_rank_hint <= kMaxRank) ? max_rank_hint : kMaxRank;
    const dim3 shrink_grid(static_cast<unsigned int>(launch_rank), static_cast<unsigned int>(rows));
    batched_shrink_kernel<__half><<<shrink_grid, 128, 0, stream>>>(
        d_x, z_target, d_row_slot_id_, d_slot_bindings_, d_revoked_trap_, max_slots_, ord_slot, in_dim);

    const unsigned int expand_bx = static_cast<unsigned int>((static_cast<int64_t>(out_dim) * 32 + 127) / 128);
    const dim3 expand_grid(expand_bx, static_cast<unsigned int>(rows));
    batched_expand_kernel<<<expand_grid, 128, 0, stream>>>(
        z_target, d_y, d_row_slot_id_, d_slot_bindings_, d_revoked_trap_, max_slots_, ord_slot, out_dim);

    return check_cuda_op(cudaGetLastError(), "add_ordinary_fp16_to_fp32", out_error);
}

bool BatchedLoraDispatcher::add_ordinary_grouped_fp32(
    int layer,
    OrdinaryTarget target,
    const float* d_x,
    float* d_y,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    cudaStream_t stream,
    std::string& out_error) {
    if (!initialized_ || rows <= 0 || rows > max_rows_ || rows > last_staged_rows_) {
        out_error = "ERR invalid_grouped_args";
        return false;
    }
    const int32_t ord_slot = ordinary_slot_index(layer, target);
    if (ord_slot < 0) {
        out_error = "ERR invalid_layer_target_pair";
        return false;
    }

    // Group non-base rows by generation_id -> compact row list per distinct active snapshot.
    struct GroupInfo {
        const DeviceSlotDesc* table = nullptr;
        std::vector<int32_t> row_indices;
    };
    std::map<uint64_t, GroupInfo> groups;
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t slot = h_row_slot_id_[r];
        if (slot < 0 || slot >= max_slots_) {
            continue;
        }
        const AdapterSlotBinding& b = h_slot_bindings_[slot];
        if ((b.flags & kBindingRevoked) != 0u) {
            out_error = "ERR adapter_unloaded";
            return false;
        }
        if ((b.flags & kBindingActive) == 0u || b.generation_id == 0ull || b.ordinary_table == nullptr) {
            continue;  // BASE row: untouched.
        }
        auto& g = groups[b.generation_id];
        g.table = b.ordinary_table;
        g.row_indices.push_back(r);
    }

    if (groups.empty()) {
        return true;  // Pure BASE batch: zero LoRA launches needed.
    }

    // Pack all grouped row indices into a single contiguous H2D transfer.
    int32_t cursor = 0;
    std::vector<std::tuple<const DeviceSlotDesc*, int32_t, int32_t>> launches;
    launches.reserve(groups.size());
    for (const auto& kv : groups) {
        const int32_t start = cursor;
        for (int32_t r : kv.second.row_indices) {
            h_grouped_rows_[cursor++] = r;
        }
        launches.emplace_back(kv.second.table, start, static_cast<int32_t>(kv.second.row_indices.size()));
    }

    if (!check_cuda_op(
            cudaMemcpyAsync(d_grouped_rows_, h_grouped_rows_, static_cast<std::size_t>(cursor) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(d_grouped_rows)", out_error)) {
        return false;
    }

    float* z_target = d_z_ + static_cast<std::size_t>(target) *
                                 static_cast<std::size_t>(max_rows_) *
                                 static_cast<std::size_t>(kMaxRank);
    const unsigned int expand_bx = static_cast<unsigned int>((static_cast<int64_t>(out_dim) * 32 + 127) / 128);

    for (const auto& item : launches) {
        const DeviceSlotDesc* table = std::get<0>(item);
        const int32_t offset = std::get<1>(item);
        const int32_t count = std::get<2>(item);
        const dim3 shrink_grid(static_cast<unsigned int>(kMaxRank), static_cast<unsigned int>(count));
        grouped_shrink_fp32_kernel<<<shrink_grid, 128, 0, stream>>>(
            d_x, z_target, d_grouped_rows_ + offset, table, ord_slot, in_dim);

        const dim3 expand_grid(expand_bx, static_cast<unsigned int>(count));
        grouped_expand_fp32_kernel<<<expand_grid, 128, 0, stream>>>(
            z_target, d_y, d_grouped_rows_ + offset, table, ord_slot, out_dim);
    }

    return check_cuda_op(cudaGetLastError(), "add_ordinary_grouped_fp32", out_error);
}

bool BatchedLoraDispatcher::add_routed_tiles_fp32(
    int layer,
    const float* d_x_entries,
    float* d_y_entries,
    const int32_t* d_entry_row_idx,
    const int32_t* d_entry_expert_id,
    int32_t num_entries,
    int32_t in_dim,
    int32_t out_dim,
    cudaStream_t stream,
    std::string& out_error) {
    if (!initialized_ || layer < 0 || layer >= kLayers || num_entries <= 0 || in_dim <= 0 || out_dim <= 0) {
        out_error = "ERR invalid_add_routed_tiles_args";
        return false;
    }
    batched_routed_tiles_fp32_kernel<<<static_cast<unsigned int>(num_entries), 128, 0, stream>>>(
        d_x_entries,
        d_y_entries,
        d_entry_row_idx,
        d_entry_expert_id,
        d_row_slot_id_,
        d_slot_bindings_,
        d_revoked_trap_,
        max_slots_,
        layer,
        in_dim,
        out_dim);
    return check_cuda_op(cudaGetLastError(), "add_routed_tiles_fp32", out_error);
}

bool BatchedLoraDispatcher::read_and_clear_revoked_trap(
    uint32_t& out_trap_bits,
    cudaStream_t stream,
    std::string& out_error) {
    if (!initialized_) {
        out_error = "ERR dispatcher_not_initialized";
        return false;
    }
    uint32_t val = 0;
    if (!check_cuda_op(
            cudaMemcpyAsync(&val, d_revoked_trap_, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync(d_revoked_trap)", out_error) ||
        !check_cuda_op(cudaStreamSynchronize(stream), "cudaStreamSynchronize(trap)", out_error) ||
        !check_cuda_op(
            cudaMemsetAsync(d_revoked_trap_, 0, sizeof(uint32_t), stream),
            "cudaMemsetAsync(d_revoked_trap)", out_error)) {
        return false;
    }
    out_trap_bits = val;
    return true;
}

}  // namespace basalt::models::qwen4exp::lora::l3
