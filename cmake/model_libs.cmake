# cmake/model_libs.cmake - the model registry, every model's libraries and their tests, and the composition root that registers them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/flag_table.cpp src/model/rope_flags.cpp src/model/kv_formats.cpp src/model/memory_plan.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

if(BASALT_MODEL_QWEN4EXP)
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/load/dense_i8.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/lora/peft.cpp
  src/models/qwen4exp/lora/bank.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/memory_plan.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/train/c23_train_driver.cpp
  src/models/qwen4exp/train/c6_train_driver.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/kv_pool_floor.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/session.cpp
  src/models/qwen4exp/serve/slots.cpp
  src/models/qwen4exp/serve/prompt_read.cpp
  src/models/qwen4exp/serve/serve.cpp
  src/models/qwen4exp/serve/solo.cpp
  src/models/qwen4exp/serve/vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/engine_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
find_program(_qwen4exp_cuobjdump NAMES cuobjdump
  HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH NO_CACHE)
if(_qwen4exp_cuobjdump)
  # qwen4exp and the shared CUDA archives it links into basalt. The linked-binary test checks coverage.
  set(_qwen4exp_kernel_archives
    core kernels kernels_tile window_gemm fp8_tma mmq
    prefill_i8 prefill_q8 prefill_fp4 prefill_mxfp8 vision_cuda
    model_qwen4exp_kernels model_qwen4exp_lora_kernels model_qwen4exp_train_kernels model_qwen4exp_hc_fp8_mix
    model_qwen4exp_prefill model_qwen4exp_moe_fused)
  set(_qwen4exp_stack_inputs)
  foreach(_archive IN LISTS _qwen4exp_kernel_archives)
    list(APPEND _qwen4exp_stack_inputs "$<TARGET_FILE:${_archive}>")
  endforeach()
  set(_qwen4exp_stack_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/qwen4exp/$<CONFIG>")
  set(_qwen4exp_stack_header "${_qwen4exp_stack_dir}/qwen4exp_kernel_stack.hpp")
  set(_qwen4exp_stack_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_kernel_stack.cmake")
  add_custom_command(OUTPUT "${_qwen4exp_stack_header}"
    COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=${_qwen4exp_cuobjdump}"
      "-DINPUTS=${_qwen4exp_stack_inputs}" "-DOUTPUT=${_qwen4exp_stack_header}" -P "${_qwen4exp_stack_script}"
    DEPENDS ${_qwen4exp_kernel_archives} "${_qwen4exp_stack_script}" "${_qwen4exp_cuobjdump}"
    COMMENT "Measuring qwen4exp kernel stack sizes"
    VERBATIM)
  target_sources(model_qwen4exp PRIVATE "${_qwen4exp_stack_header}")
  target_include_directories(model_qwen4exp PRIVATE "${_qwen4exp_stack_dir}")
  target_compile_definitions(model_qwen4exp PRIVATE BASALT_QWEN4EXP_HAS_KERNEL_STACK)
endif()
endif()

if(BASALT_MODEL_HY4FLASH)
add_library(hy4flash_kernels STATIC src/models/hy4flash/kernels/mla.cu src/models/hy4flash/kernels/ops.cu
  src/models/hy4flash/kernels/indexer.cu)
target_include_directories(hy4flash_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hy4flash_kernels PUBLIC prefill_q8 ${_gpu_runtime_target})
add_library(model_hy4flash STATIC src/models/hy4flash/adapter.cpp src/models/hy4flash/pretok_hy4.cpp src/models/hy4flash/pack.cpp
  src/models/hy4flash/model.cpp src/models/hy4flash/memory_plan.cpp src/models/hy4flash/session.cpp src/models/hy4flash/session_attention.cpp src/models/hy4flash/session_batch.cpp src/models/hy4flash/session_bufs.cpp
  src/models/hy4flash/session_decode.cpp src/models/hy4flash/session_engram.cpp src/models/hy4flash/session_moe.cpp src/models/hy4flash/session_moe_prompt.cpp src/models/hy4flash/session_ops.cpp
  src/models/hy4flash/session_prompt.cpp src/models/hy4flash/session_ring.cpp src/models/hy4flash/session_run.cpp src/models/hy4flash/session_state.cpp
  src/models/hy4flash/vision.cpp src/models/hy4flash/vision_encoder.cpp)
target_include_directories(model_hy4flash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_hy4flash PUBLIC model tokenizer hy4flash_kernels expert_tier tiers window_gemm mmq prefill_fp4 prefill_q8 peer_share session_core kernels core vision_cuda ${_gpu_runtime_target})
# the DFly2 drafter (src/models/hy4flash/dfly*)
add_library(hy4flash_dfly_kernels STATIC src/models/hy4flash/dfly_kernels.cu)
target_include_directories(hy4flash_dfly_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hy4flash_dfly_kernels PUBLIC ${_gpu_runtime_target})
target_sources(model_hy4flash PRIVATE src/models/hy4flash/dfly.cpp src/models/hy4flash/dfly_meta.cpp)
target_link_libraries(model_hy4flash PUBLIC hy4flash_dfly_kernels)
endif()

if(BASALT_MODEL_GEMMA4)
add_library(gemma4_kernels STATIC src/models/gemma4/kernels/attn.cu src/models/gemma4/kernels/attn_mma.cu
  src/models/gemma4/kernels/glue.cu)
target_include_directories(gemma4_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gemma4_kernels PUBLIC ${_gpu_runtime_target})
add_library(model_gemma4 STATIC src/models/gemma4/adapter.cpp src/models/gemma4/pack.cpp src/models/gemma4/model.cpp
  src/models/gemma4/prompt.cpp src/models/gemma4/session.cpp src/models/gemma4/session_decode.cpp src/models/gemma4/session_forward.cpp
  src/models/gemma4/session_prompt.cpp src/models/gemma4/session_state.cpp src/models/gemma4/vision.cpp src/models/gemma4/vision_encoder.cpp
  src/models/gemma4/experts.cpp)
target_include_directories(model_gemma4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_gemma4 PUBLIC model engine_session gemma4_kernels expert_tier tiers session_core kernels kernels_cpu window_gemm prefill_fp8 prefill_fp4 prefill_mxfp8 core
  vision_cuda ${_gpu_runtime_target})
endif()

if(BASALT_MODEL_ERNIE55)
  include(src/models/ernie55/ernie55.cmake)
endif()

if(BASALT_MODEL_INKLING2)
add_library(inkling2_kernels STATIC src/models/inkling2/kernels/ops.cu src/models/inkling2/kernels/attn.cu
  src/models/inkling2/kernels/glue.cu src/models/inkling2/kernels/dspark.cu src/models/inkling2/kernels/dflash2.cu
  src/models/inkling2/kernels/attn_prompt.cu src/models/inkling2/kernels/prompt_ops.cu)
target_include_directories(inkling2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# the routed experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(inkling2_experts STATIC src/models/inkling2/kernels/experts.cu)
set_target_properties(inkling2_experts PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(inkling2_experts PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(inkling2_experts PUBLIC ${_gpu_runtime_target})
target_link_libraries(inkling2_kernels PUBLIC inkling2_experts ${_gpu_runtime_target})
add_library(model_inkling2 STATIC src/models/inkling2/adapter.cpp src/models/inkling2/pretok_inkling2.cpp
  src/models/inkling2/pack.cpp src/models/inkling2/model.cpp src/models/inkling2/model_experts.cpp src/models/inkling2/memory_plan.cpp src/models/inkling2/model_loans.cpp src/models/inkling2/session.cpp src/models/inkling2/session_decode.cpp src/models/inkling2/session_forward.cpp src/models/inkling2/session_prompt.cpp src/models/inkling2/session_state.cpp src/models/inkling2/walk.cpp
  src/models/inkling2/prompt.cpp src/models/inkling2/prompt_layer.cpp src/models/inkling2/vision.cpp src/models/inkling2/vision_encoder.cpp
  src/models/inkling2/dspark.cpp src/models/inkling2/dspark_batch.cpp src/models/inkling2/dspark_hook.cpp src/models/inkling2/dflash2.cpp src/models/inkling2/dflash2_hook.cpp src/models/inkling2/draft_vocab.cpp src/models/inkling2/spill.cpp
  src/models/inkling2/cpu_experts.cpp)
target_include_directories(model_inkling2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_inkling2 PUBLIC model tokenizer engine_session inkling2_kernels tiers session_core kernels kernels_cpu window_gemm mmq prefill_fp4 prefill_mxfp8 prefill_q8 core vision_cuda ${_gpu_runtime_target})
endif()

if(BASALT_MODEL_DEEPSEEK41)
add_library(model_deepseek41 STATIC src/models/deepseek41/adapter.cpp src/models/deepseek41/tokenizer/pretok_joyai.cpp src/models/deepseek41/pack.cpp
  src/models/deepseek41/model.cpp src/models/deepseek41/memory_plan.cpp src/models/deepseek41/session.cpp src/models/deepseek41/session_batch.cpp src/models/deepseek41/session_decode.cpp src/models/deepseek41/session_prompt.cpp
  src/models/deepseek41/session_state.cpp src/models/deepseek41/session_step.cpp src/models/deepseek41/layer_ops.cpp
  src/models/deepseek41/ops_kernels.cpp src/models/deepseek41/ops_kernels_attn.cpp src/models/deepseek41/ops_kernels_routed.cpp src/models/deepseek41/prompt_host.cpp src/models/deepseek41/ops.cu
  src/models/deepseek41/prefill.cpp src/models/deepseek41/prefill_ffn.cpp src/models/deepseek41/prefill_ffn_ahead.cpp src/models/deepseek41/prefill_ffn_stq.cpp src/models/deepseek41/stq_peer_prefill.cpp src/models/deepseek41/prefill_ffn.cu src/models/deepseek41/attn_batch.cpp src/models/deepseek41/attn_dense.cu
  src/models/deepseek41/dspark.cpp src/models/deepseek41/dspark_load.cpp src/models/deepseek41/dspark_run.cpp src/models/deepseek41/dspark_kernels.cu)
target_include_directories(model_deepseek41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_deepseek41 PUBLIC model tokenizer serve_shared deepseek41_kernels deepseek41_attn deepseek41_vision expert_tier tiers mmq peer_share session_core kernels core ${_gpu_runtime_target})
endif()

if(BASALT_MODEL_QWEN35 OR BASALT_MODEL_QWEN35MOE)
# The shared dense stack (hybrid GDN / gated attention layers, dense FFN) and the model built on it; qwen35 is its
# only model, so the stack is built with it
add_library(dense STATIC src/dense/model.cpp src/dense/model_planes.cpp src/dense/forward.cpp
  src/dense/forward_batch.cpp src/dense/forward_chunk.cpp src/dense/forward_draft.cpp src/dense/session.cpp
  src/dense/session_decode.cpp src/dense/session_draft.cpp src/dense/session_prompt.cpp src/dense/session_state.cpp
  src/dense/stage.cpp src/dense/stage_chain.cpp src/dense/stage_prompt_split.cpp)
target_include_directories(dense PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(dense PUBLIC model session_core kernels window_gemm mmq prefill_fp4 prefill_fp8 core warnings ${_gpu_runtime_target})
add_library(model_qwen35 STATIC src/models/qwen35/adapter.cpp src/models/qwen35/loaded.cpp)
target_include_directories(model_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_qwen35 PUBLIC model tokenizer dense core ${_gpu_runtime_target})
endif()

if(BASALT_MODEL_GLM5NEXT)
# GLM-5.3-Flash (glm5next): the model directory, ported bottom-up. The registry answers the architecture: the adapter
# validates and describes the file and loads it into a GlmModel; the experts are resident, so the model runs on one card.
add_library(model_glm5next STATIC src/models/glm5next/adapter.cpp src/models/glm5next/pack.cpp
                                  src/models/glm5next/model.cpp src/models/glm5next/cache.cpp
                                  src/models/glm5next/cache_buf.cpp
                                  src/models/glm5next/session.cpp
                                  src/models/glm5next/prompt_moe.cpp
                                  src/models/glm5next/forward.cpp
                                  src/models/glm5next/forward_attn.cpp
                                  src/models/glm5next/forward_mlp.cpp
                                  src/models/glm5next/forward_proj.cpp
                                  src/models/glm5next/kernels/kda.cu
                                  src/models/glm5next/kernels/kda_front.cu src/models/glm5next/kernels/kda_norm.cu
                                  src/models/glm5next/kernels/kpool.cu src/models/glm5next/kernels/idx_score.cu
                                  src/models/glm5next/kernels/idx_select.cu src/models/glm5next/kernels/mla_sparse.cu
                                  src/models/glm5next/kernels/cell_expand.cu
                                  src/models/glm5next/kernels/head_transpose.cu
                                  src/models/glm5next/kernels/expert_sum.cu)
target_include_directories(model_glm5next PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_glm5next PUBLIC model tokenizer core kernels expert_tier ${_gpu_runtime_target} warnings)
endif()

if(BASALT_MODEL_QWEN35MOE)
# qwen35moe: the dense stack's routed-expert layers, registered from the qwen35 library (one adapter, two architecture ids)
add_library(model_qwen35moe INTERFACE)
target_link_libraries(model_qwen35moe INTERFACE model_qwen35)
endif()

# The composition root links the built models and sees their ids (BASALT_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC engine_session)   # registry_table.cpp registers with the model registry
foreach(_m IN LISTS BASALT_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC BASALT_MODEL_${_up}=1)
endforeach()

if(BASALT_MODEL_DEEPSEEK41)
# DeepSeek-V4.1 kernels and their tests (own file)
include(src/models/deepseek41/kernels/kernels.cmake)
include(src/models/deepseek41/vision/vision.cmake)
endif()
