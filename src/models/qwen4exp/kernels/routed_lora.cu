#include "basalt/models/qwen4exp/kernels/routed_lora.hpp"

#include "basalt/kernels/expert_rows.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

namespace basalt::models::qwen4exp::lora {
namespace {
constexpr int kThreads = 256, kMaxRank = 128;
constexpr int kIn = kA3b.ff, kOut = kA3b.embd;

__device__ __forceinline__ float read(float x) { return x; }
__device__ __forceinline__ float read(__half x) { return __half2float(x); }
__device__ __forceinline__ float read(__nv_bfloat16 x) { return __bfloat162float(x); }

// One CTA owns an unweighted token/expert pair with block-private __shared__ z scratch.
// The existing combine, not this kernel, applies the router weight. Zero cross-slot aliasing.
template<bool Packed, class X, class Y>
__device__ __forceinline__ void add_row(const RoutedSlot& slot, int expert, const X* h, Y* y,
                                        float down_scale, int tid) {
    __shared__ float z[kMaxRank];
    const int rank = slot.rank;
    if (rank <= 0 || !slot.a || !slot.b || slot.scale == 0.0f) return;
    const int lane = tid & 31;
    const float* a = slot.a + (size_t) expert * rank * kIn;
    for (int r = tid / 32; r < rank; r += kThreads / 32) {
        float dot = 0;
        for (int i = lane; i < kIn; i += 32) {
            const int pos = Packed ? kernels::xt::xh_pos(i) : i;
            dot = fmaf(a[r * kIn + i], read(h[pos]), dot);
        }
        for (int j = 16; j; j >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, j);
        if (!lane) z[r] = dot / down_scale;
    }
    __syncthreads();
    const float* b = slot.b + (size_t) expert * rank * kOut;
    for (int j = tid; j < kOut; j += kThreads) {
        float sum = 0;
        for (int r = 0; r < rank; ++r) sum = fmaf(b[(size_t) r * kOut + j], z[r], sum);
        const float result = fmaf(slot.scale, sum, read(y[j]));
        if constexpr (std::is_same_v<Y, float>) y[j] = result;
        else y[j] = __float2bfloat16_rn(result);
    }
}

template<class X>
__global__ void tile_rows(const RoutedSlot* slot, RoutedTiles p, const X* h, float* down) {
    // Capture even when the layer has no adapter. Replays fetch the per-row immutable snapshot
    // and current verifier plan without recapturing the CUDA Graph.
    const int entry = (int) blockIdx.x;
    if (p.batched.exec_stats && entry == 0 && threadIdx.x == 0) {
        atomicAdd(&p.batched.exec_stats->routed_kernel_launches, 1u);
    }
    int dst, id;
    if (!p.resolve(entry, dst, id)) return;
    if (p.batched.batch_mode && *p.batched.batch_mode != 0) {
        if (!p.tok || !p.batched.row_slot_id || !p.batched.slot_tables) return;
        const int tok_row = p.tok[entry];
        if (tok_row < 0 || tok_row >= p.batched.max_rows) return;
        const int s = p.batched.row_slot_id[tok_row];
        if (s < 0 || s >= p.batched.max_slots) return;
        const DeviceSlotTable& st = p.batched.slot_tables[s];
        if (st.revoked != 0) {
            if (p.batched.exec_stats && threadIdx.x == 0) {
                atomicAdd(&p.batched.exec_stats->gpu_revoked_traps, 1u);
            }
            return;
        }
        const float rsc = p.batched.row_scale ? p.batched.row_scale[tok_row] : st.runtime_scale;
        const uint32_t rph = p.batched.row_phase ? static_cast<uint32_t>(p.batched.row_phase[tok_row]) : 2u;
        if (p.batched.exec_stats && threadIdx.x == 0) {
            p.batched.exec_stats->per_slot_executed_scale_bits[s] = __float_as_uint(rsc);
            p.batched.exec_stats->per_slot_executed_phase[s] = rph + 1u;  // 0=none, 1=input, 2=think, 3=action
        }
        if (!st.routed || rsc == 0.0f) return;
        RoutedSlot rsl = st.routed[p.batched.layer];
        rsl.scale *= rsc;
        if (rsl.rank <= 0 || !rsl.a || !rsl.b || rsl.scale == 0.0f) return;
        if (p.batched.exec_stats && threadIdx.x == 0) {
            atomicAdd(&p.batched.exec_stats->routed_nonzero_entry_ops, 1u);
            atomicAdd(&p.batched.exec_stats->per_slot_routed_ops[s], 1u);
            p.batched.exec_stats->per_slot_executed_gen[s] = st.generation;
        }
        add_row<true>(rsl, id, h + (size_t) entry * kIn, down + (size_t) dst * kOut, 1.f, threadIdx.x);
        return;
    }
    // Legacy solo mode: slot->scale already includes runtime_scale_.
    if (!slot || slot->rank <= 0 || !slot->a || !slot->b || slot->scale == 0.0f) return;
    add_row<true>(*slot, id, h + (size_t) entry * kIn, down + (size_t) dst * kOut, 1.f, threadIdx.x);
}

template<class X, class Y>
__global__ void prompt_rows(const RoutedSlot* slot, const __grid_constant__ RoutedPrompt p, const X* h, Y* down) {
    const int q = (int) blockIdx.y;
    const int first = p.bounds ? p.bounds[q] : 0;
    const int last = p.bounds ? p.bounds[q + 1] : p.rows;
    RoutedSlot eff_slot = *slot;
    eff_slot.scale *= p.scale_mult;
    if (!eff_slot.rank || eff_slot.scale == 0.0f || first + (int) blockIdx.x >= last) return;
    const float scale = p.down_scale[q] ? *p.down_scale[q] : 1.f;
    if (!isfinite(scale) || scale == 0.f) {
        if (!threadIdx.x) atomicExch(p.bad_scale, 1);
        return;
    }
    for (int row = first + (int) blockIdx.x; row < last; row += gridDim.x) {
        add_row<false>(eff_slot, p.expert[q], h + (size_t) (row - p.h_start) * kIn,
                       down + (size_t) row * kOut, scale, threadIdx.x);
        __syncthreads();  // every warp finished reading z before the next row
    }
}

bool launched(std::string& err) {
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    err = std::string("routed LoRA: ") + cudaGetErrorString(status);
    return false;
}

}  // namespace

bool add_routed_tiles(const RoutedSlot* slot, const RoutedTiles& p, const uint16_t* h, float* down,
                      void* stream, std::string& err) {
    if ((!slot && !p.batched.batch_mode) || !h || !down || !p.start || !p.groups || !p.dst || !p.ids || p.pairs < 1) {
        err = "routed LoRA: invalid verifier plan";
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    if (p.bf16) tile_rows<<<p.pairs, kThreads, 0, cs>>>(slot, p, reinterpret_cast<const __nv_bfloat16*>(h), down);
    else tile_rows<<<p.pairs, kThreads, 0, cs>>>(slot, p, reinterpret_cast<const __half*>(h), down);
    return launched(err);
}

bool add_routed_prompt(const RoutedSlot* slot, const RoutedPrompt& p, const void* h, void* down,
                       PromptRows kind, void* stream, std::string& err) {
    if (!slot || !h || !down || p.n < 1 || p.n > RoutedPrompt::limit || p.rows <= 0 ||
        p.h_start < 0 || (!p.bounds && (p.n != 1 || p.h_start != 0))) {
        err = "routed LoRA: invalid prompt plan";
        return false;
    }
    for (int i = 0; i < p.n; ++i) {
        if ((unsigned) p.expert[i] >= RoutedTable::experts || (p.down_scale[i] && !p.bad_scale)) {
            err = "routed LoRA: invalid prompt expert or missing scale check";
            return false;
        }
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(std::min(256, (p.rows - 1) / p.n + 1), p.n);
    switch (kind) {
        case PromptRows::F32:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const float*>(h), static_cast<float*>(down));
            break;
        case PromptRows::F16:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const __half*>(h), static_cast<float*>(down));
            break;
        case PromptRows::BF16:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const __nv_bfloat16*>(h), static_cast<float*>(down));
            break;
        case PromptRows::BF16ToBF16:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const __nv_bfloat16*>(h),
                                                    static_cast<__nv_bfloat16*>(down));
            break;
        default:
            err = "routed LoRA: unknown prompt row format";
            return false;
    }
    return launched(err);
}

}  // namespace basalt::models::qwen4exp::lora
