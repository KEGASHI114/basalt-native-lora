# Basalt Native LoRA

[English](README.md) · [两步训练示例](examples/README.md) · [代码来源与许可](NOTICE.md)

这是一个实验性的 **Basalt 非官方 C++/CUDA 分支**，面向 **Qwen4-35B-A3B MXFP8**。它在冻结的量化模型上训练 LoRA 小型适配器，也支持在模型读取输入、思考和回答时分别设置适配器强度。

例如，可以让模型在读取和思考时保持原有行为，在准备回答时才打开适配器。仓库提供了一个合成示例，用四个字符串演示如何训练两步、导出适配器，再让另一个进程加载它。

## 先在 CPU 跑两个检查

在仓库根目录执行以下 Linux 命令。只需 GCC 13 或更新版本，无需 GPU、CUDA、Python 环境或模型文件。

```bash
mkdir -p build/cpu
g++ -std=c++20 -O2 -Iinclude -Iinclude/basalt/models/qwen4exp/train \
  checks/test_c8_training.cpp -o build/cpu/training
g++ -std=c++20 -O2 -Iinclude -Isrc/program/serve \
  tests/program/c8_phased_serve_test.cpp -o build/cpu/phases
./build/cpu/training && ./build/cpu/phases
```

这两项检查覆盖损失函数的导数、阶段切换和缓存隔离。GPU 上的数值和真实模型的行为需要另行验证。

## 编译引擎

下列 Linux 配置针对一张计算能力为 12.0 的 NVIDIA 显卡。需要 CMake 3.24 以上、Ninja、GCC 13 以上、包含 cuBLAS 的兼容 CUDA 13 工具包，以及供测试使用的 Python 3.12 以上版本。此版本只打包原生引擎。

```bash
cmake -S . -B build/native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=qwen4exp -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON
cmake --build build/native -j 2
ctest --test-dir build/native -L cpu --output-on-failure
# 有兼容且空闲的 GPU 时另行运行
ctest --test-dir build/native -L gpu --output-on-failure
```

训练需要让所有专家常驻显存，并给 KV 缓存和训练缓冲区留出空间。仅参考模型文件在磁盘上就约占 62 GB。编译成功后仍需核实显存是否够用。

## 训练和重新挂载

按[示例步骤](examples/README.md)生成输入、核对模型、执行两次更新并检查导出文件，再用新进程执行 `LORA LOAD` 和 `LORA UNLOAD`。训练入口为 `--lora-train-c23 <config.json>`，配置使用 `mode=c8_train`。C8 系列名称代表本分支的预设。

**必须核对模型文件本身的 SHA-256。** 当前训练器在 [lora_checkpoint.hpp](include/basalt/models/qwen4exp/train/lora_checkpoint.hpp) 中固定了下面这个版本。仅凭文件名或配置里的摘要不能确认模型一致。

```text
70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6
```

请自行准备匹配的模型。仓库提供引擎源码、上游专家排序表、测试及合成示例，不包含模型权重、已训练的适配器、实验数据集或评测结果。

## 示例在做什么

| 阶段 | 实际行为 |
| --- | --- |
| 生成 | 在 `C8-C` 预设中，读取、思考、回答的强度分别为 `0, 0, 1`。模型自然生成 `</think>` 后，引擎在把该标记送回模型前切到回答阶段，保留已有的上下文状态。 |
| 更新 | 训练器在第一个回答位置比较 A 和 B 的分数，固定前缀状态，从末端几层反向传播，用 FP32 AdamW 更新秩为 8 的 LoRA 矩阵。没有到达回答位置的样本会被记为跳过。 |
| 导出 | 默认对第 37、39 层的七个投影训练十四个 A/B 张量。需要保留检查点、PEFT 风格的导出文件及来源信息。跨引擎加载时要核对 GDN 的排列方式。 |
| 推理 | 每个请求可选择适配器和强度配置。引擎会区分不同适配器版本和阶段配置的缓存。加载只完成注册，生成请求还需要选中该适配器。 |

这一示例的监督目标只有**第一个决策词元**，不覆盖整段回答，也不保证模型正确结束输出。分数变化或挂载成功只能证明对应的工程环节生效。其他模型文件、外部 PEFT 适配器和不同架构的 GPU 都需要单独验证。

## 源码导航

- [训练入口](src/models/qwen4exp/train/c6_train_driver.cpp) 和 [反向传播](src/models/qwen4exp/train/basalt_lora_train_step.cpp)
- [损失函数](include/basalt/models/qwen4exp/train/c8_loss_and_phase.hpp) 和 [阶段切换](include/basalt/core/lora_phase_schedule.hpp)
- [检查点导出](src/models/qwen4exp/train/lora_checkpoint.cpp)、[PEFT 加载](src/models/qwen4exp/lora/peft.cpp) 和 [缓存隔离](include/basalt/core/lora_cache_scope.hpp)
- [CPU 与 GPU 测试清单](cmake/lora_checks.cmake)

## 致谢与许可

本项目基于 Jesús Gulfo 的 [Basalt](https://github.com/jesdga95/basalt) 及 [ReGo2552 的 LoRA 分支](https://github.com/ReGo2552/basalt-qwen4-lora/tree/96a0e4a3591e121f5bcdd8a5f885ed25341b18b7)。ReGo 分支已实现运行时加载、卸载和按适配器版本区分缓存。本分支扩展了原生训练、分阶段控制以及相关的推理服务与验证逻辑。开发和整理过程中使用了 Codex 和 Gemini 辅助。

[MIT 许可证](LICENSE) · [第三方许可](THIRD_PARTY_LICENSES) · [来源说明](NOTICE.md)
