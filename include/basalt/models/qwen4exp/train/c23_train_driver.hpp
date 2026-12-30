// c23_train_driver.hpp
// Real 35B C0/C1/C2/C3 Training & Verification Driver Entrypoint.
#pragma once

namespace basalt::models::qwen4exp::generate {
struct Context;
}

namespace basalt::models::qwen4exp::train {

// Runs the real 35B C0/C1/C2/C3 verification & training workflow configured by
// `--lora-train-c23 <cfg.json>` on the loaded Qwen4-35B-A3B-MXFP8 engine.
// Returns process exit code (0 on success, non-zero on failure).
int run_c23_train_driver(basalt::models::qwen4exp::generate::Context& context);

}  // namespace basalt::models::qwen4exp::train
