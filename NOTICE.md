# Source and license notices

## Upstream projects

The native sources are derived from [ReGo2552/basalt-qwen4-lora at 96a0e4a](https://github.com/ReGo2552/basalt-qwen4-lora/tree/96a0e4a3591e121f5bcdd8a5f885ed25341b18b7). That fork credits [Jesús Gulfo's Basalt at 7e8de8d](https://github.com/jesdga95/basalt/tree/7e8de8d2789489b3d27710851edc809abe1d0547). Basalt supplies the native inference engine. The ReGo fork already implemented runtime PEFT loading and unloading, routed expert adapters, and generation-isolated in-memory prefix caching.

The [MIT license](LICENSE) retains the original copyright notice for Jesús Gulfo. [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) reproduces the upstream dependency notices. Keep those files and the notices in the relevant source files when redistributing the software. Individual components retain their respective terms.

## Changes in this distribution

The Qwen4-35B-A3B extensions include a native training path through the quantized model, analytical backward kernels, FP32 AdamW, checkpoint and PEFT export, batched per-slot adapter selection, phase-dependent scaling and cache scoping. The main extensions are in `src/models/qwen4exp/train/`, `include/basalt/models/qwen4exp/train/` and the associated LoRA, kernel, prefill, decode and serving sources. Existing checkpoint and wire-format identifiers are retained for compatibility.

This source distribution selects the native build, its flag generator and LoRA checks. The build uses a local CUDA minimum version and registers the selected tests from `cmake/lora_checks.cmake`. The flag generator adapts the upstream table reader for standalone native use. The upstream Python HTTP service and release automation are outside this distribution.

Adapter handling also draws on the FP32 Q/V projection work in [Basalt PR #3919](https://github.com/jesdga95/basalt/pull/3919) and the GDN permutation logic referenced in [Basalt PR #3620](https://github.com/jesdga95/basalt/pull/3620). See the [adapter descriptor header](include/basalt/models/qwen4exp/lora/unified_lora_desc.hpp) for implementation details.

## Runtime assets

[`data/profiles/qwen4exp-40x256.prof`](https://github.com/ReGo2552/basalt-qwen4-lora/blob/96a0e4a3591e121f5bcdd8a5f885ed25341b18b7/data/profiles/qwen4exp-40x256.prof) is the unmodified expert placement profile supplied by the ReGo fork. The runtime uses it to decide which experts to place in GPU memory. The file is 81,940 bytes with SHA-256 `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b`.

Model packs, adapter weights and the CUDA toolkit are obtained separately and remain subject to their own licenses.
