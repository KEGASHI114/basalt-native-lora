// c6_train_driver.hpp
// (C8) Isolated Training Driver Overlay (100% backward-compatible with C6).
//
// Supports all 5 trained C8 arms (C8-B, C8-C, C8-D, C8-E, C8-F) + legacy C6 mode:
//   - Causal 3-phase LoRA mounting schedule `phase_scales = [s_in, s_think, s_act]`
//   - Exact FP64 full-248,320-vocab loss & dense head_i8 backward for:
//       * C8-D: L2 - log(P(A)+P(B))  (== full-vocab CE, dL/dz_v = P(v) - 1[v==y])
//       * C8-E: L2 + 0.1 * KL(P0||P) (clean-BASE same-prefix in-RAM replay, dKL/dz_v = P(v) - P0(v))
//   - Decoupled `init_seed` (`3407`/`3408`/`3409`) with logged `init_weight_sha256`
//   - ZERO thinking text / thinking token IDs persisted anywhere.
#pragma once

#include <string>

namespace basalt::models::qwen4exp::generate {
struct Context;
}

namespace basalt::models::qwen4exp::train {

// Runs C8 (`mode == "c8_train"` / `"c8_zero_update_probe"`) or C6
// (`mode == "c6_train"` / `"c6_zero_update_probe"` / `"c6_m1_boundary_probe"`).
// Returns process exit code (0 on success, non-zero on fail-closed error).
int run_c6_train_driver(basalt::models::qwen4exp::generate::Context& context,
                        const std::string& cfg_path);

}  // namespace basalt::models::qwen4exp::train
