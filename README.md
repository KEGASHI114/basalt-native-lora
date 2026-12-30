# Basalt Native LoRA

[简体中文](README.zh-CN.md) · [Two-step example](examples/README.md) · [Source and credits](NOTICE.md)

An **experimental, unofficial C++/CUDA fork** for training small LoRA adapters on a frozen **Qwen4-35B-A3B MXFP8 Basalt pack**. It adds a native training path and lets the inference engine vary adapter strength across the prompt, reasoning and answer phases.

A useful first experiment is to leave the adapter off while the model reads and reasons, then turn it on when the model reaches its answer. The included example trains on four synthetic strings and checks whether the exported adapter can be loaded in a fresh process.

## Try the CPU checks first

From the checkout root on Linux with GCC 13 or newer, run these two small tests without a GPU, CUDA toolkit, Python environment or model.

```bash
mkdir -p build/cpu
g++ -std=c++20 -O2 -Iinclude -Iinclude/basalt/models/qwen4exp/train \
  checks/test_c8_training.cpp -o build/cpu/training
g++ -std=c++20 -O2 -Iinclude -Isrc/program/serve \
  tests/program/c8_phased_serve_test.cpp -o build/cpu/phases
./build/cpu/training && ./build/cpu/phases
```

These tests check loss derivatives, phase transitions and cache isolation. They exercise the CPU logic only.

## Build the native engine

The following Linux configuration targets a single SM 120 NVIDIA GPU. Use CMake 3.24+, Ninja, GCC 13+, a compatible CUDA 13 toolkit with cuBLAS, and Python 3.12+ for the test suite. The build leaves the upstream Python service disabled.

```bash
cmake -S . -B build/native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=qwen4exp -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON
cmake --build build/native -j 2
ctest --test-dir build/native -L cpu --output-on-failure
# Run separately with a compatible GPU available.
ctest --test-dir build/native -L gpu --output-on-failure
```

The training path expects all experts to fit on the GPU with additional room for the KV cache and training buffers. The reference pack alone is about 62 GB on disk. A successful compile does not establish that the model will fit.

## Train and reload a toy adapter

Follow the [walkthrough](examples/README.md) to generate inputs, check the model, run two optimizer steps, verify the export and use `LORA LOAD` / `LORA UNLOAD` in a fresh process. The entry point is `--lora-train-c23 <config.json>` with `mode=c8_train`. The C8 names identify presets in this fork.

**Check the actual model file before running.** This trainer targets the following SHA-256 pinned in [lora_checkpoint.hpp](include/basalt/models/qwen4exp/train/lora_checkpoint.hpp). Matching a filename or copying the digest into metadata is insufficient.

```text
70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6
```

You supply the model separately. The repository contains engine source, an upstream expert placement table, checks and synthetic examples. It ships no model weights, trained adapters, experiment datasets or benchmark results.

## How the example works

| Stage | What happens |
| --- | --- |
| Generate | The frozen model generates its own prefix. In the `C8-C` preset the adapter scales are `0, 0, 1`. On sampling `</think>`, the engine switches to the answer scale before consuming that token. It keeps the existing prefix state. |
| Learn | At the first answer position the trainer compares the model's A and B logits. It treats the prefix as fixed, backpropagates through the final layers and updates the rank-8 LoRA matrices using FP32 AdamW. A missing decision boundary is recorded as a skip. |
| Export | The default seven projections on layers 37 and 39 yield fourteen A/B tensors. The checkpoint, PEFT-style export and provenance metadata belong together. The native GDN layout matters when importing an adapter. |
| Serve | Each request can select an adapter and phase schedule. Cache scoping keeps incompatible adapter generations and schedules apart. Loading an adapter registers it. Applying it requires a request that selects it. |

The objective covers **one decision token**. It does not supervise the whole response or guarantee a valid ending. A changed logit or a successful load demonstrates a mechanical effect only. Other model packs, arbitrary PEFT adapters and other GPU architectures need their own validation.

## Source map

- [Training driver](src/models/qwen4exp/train/c6_train_driver.cpp) and [backward pass](src/models/qwen4exp/train/basalt_lora_train_step.cpp)
- [Loss presets](include/basalt/models/qwen4exp/train/c8_loss_and_phase.hpp) and [phase timing](include/basalt/core/lora_phase_schedule.hpp)
- [Checkpoint export](src/models/qwen4exp/train/lora_checkpoint.cpp), [PEFT reader](src/models/qwen4exp/lora/peft.cpp) and [cache isolation](include/basalt/core/lora_cache_scope.hpp)
- [CPU and GPU test targets](cmake/lora_checks.cmake)

## Attribution

Based on [Jesús Gulfo's Basalt](https://github.com/jesdga95/basalt) via [ReGo2552's LoRA fork](https://github.com/ReGo2552/basalt-qwen4-lora/tree/96a0e4a3591e121f5bcdd8a5f885ed25341b18b7). ReGo's fork already supported runtime adapter loading, unloading and generation-aware caching. This distribution adds the native trainer, phase controls and associated serving and verification changes. Development and packaging used AI assistance from Codex and Gemini.

[MIT license](LICENSE) · [Third-party terms](THIRD_PARTY_LICENSES) · [Provenance](NOTICE.md)
