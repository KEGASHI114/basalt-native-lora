# cmake/core_libs.cmake - the planner, the GPU runtime (core), the shared kernels, the expert tiers and the engine tests beside them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(basalt-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/ram_table.cpp src/core/vmm.cpp src/core/kv_reservoir.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

add_executable(basalt-device src/models/qwen4exp/plan/device_main.cpp)
target_link_libraries(basalt-device PRIVATE core)
basalt_ship_to_bin(basalt-device)   # basalt-bench measures host-to-device speed through it; an unpacked release needs it beside the bench

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(basalt-load PRIVATE core kernels)
basalt_embed_manifest(basalt-load)
endif()

# Peer-tier compilation: the expert-window decode kernels, the peer prefill mmq/iota kernels and the
# small utility kernels that run on the peer card additionally compile for sm_89 (Ada) or sm_86/sm_80 (Ampere),
# so a non-Blackwell card can serve as the expert tier. Both options may be on at once. Must be set
# BEFORE the targets that compile these files are defined.
set(BASALT_PEER_ARCH_FLAGS "")
if(PEER_ADA)
  add_compile_definitions(BASALT_PEER_ADA=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_89,code=sm_89")
endif()
if(PEER_AMPERE)
  add_compile_definitions(BASALT_PEER_AMPERE=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")
endif()
if(BASALT_PEER_ARCH_FLAGS)
  set_source_files_properties(
    src/models/qwen4exp/kernels/dec_moe.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu
    src/models/qwen4exp/kernels/dec_moe_vram.cu
    src/models/qwen4exp/kernels/pk_moe.cu
    src/prefill/moe_mmq.cu
    src/prefill/mmq/mmq_host.cu
    src/prefill/mmq/quantize.cu
    src/prefill/mmq/instances/mmq_q2_0.cu
    src/prefill/mmq/instances/mmq_iq1_s.cu
    src/prefill/mmq/instances/mmq_iq1_m.cu
    src/prefill/mmq/instances/mmq_iq2_xxs.cu
    src/prefill/mmq/instances/mmq_iq2_xs.cu
    src/prefill/mmq/instances/mmq_iq2_s.cu
    src/prefill/mmq/instances/mmq_iq3_xxs.cu
    src/prefill/mmq/instances/mmq_iq3_s.cu
    src/prefill/mmq/instances/mmq_iq4_nl.cu
    src/prefill/mmq/instances/mmq_mxfp4.cu
    src/prefill/mmq/instances/mmq_nvfp4.cu
    src/prefill/mmq/instances/mmq_iq4_xs.cu
    src/prefill/mmq/instances/mmq_q8_0.cu
    src/prefill/mmq/instances/mmq_q5_0.cu
    src/prefill/mmq/instances/mmq_q5_1.cu
    src/prefill/mmq/instances/mmq_q2_k.cu
    src/prefill/mmq/instances/mmq_q3_k.cu
    src/prefill/mmq/instances/mmq_q4_k.cu
    src/prefill/mmq/instances/mmq_q5_k.cu
    src/prefill/mmq/instances/mmq_q6_k.cu
    src/prefill/mmq/instances/mmq_nvfp4.cu   # NVFP4 experts on the peer (integer per-16-scale dot, no FP4 tensor cores)
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/exl3_kernels.cu
    src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/wait_abort.cu
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/elementwise.cu
    src/models/deepseek41/prefill_ffn.cu   # swiglu_split_clamped: the activation of DeepSeek's peer prompt share
    src/models/hy4flash/kernels/ops.cu     # swiglu_split_clamped: the activation of Hy4-flash's peer prompt share
    PROPERTIES COMPILE_OPTIONS "${BASALT_PEER_ARCH_FLAGS}")
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_wide_q80.cu
                        src/kernels/cuda/native_mmvq_wide_kquant.cu
                        src/kernels/cuda/q6k_vhead.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/gqa_attn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/mhc.cu
                        src/kernels/cuda/mhc_plain.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/exl3_kernels.cu
                        src/ngram/ple_reader.cpp)
# the dense stack's decode-window experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(kernels_tile STATIC src/kernels/cuda/moe_tile.cu src/kernels/cuda/head_topk.cu src/kernels/cuda/q8_mma.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
# the session core: what every model's session answers the same way (a head row's requests)
add_library(session_core STATIC src/core/head_draws.cpp)
target_include_directories(session_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(session_core PUBLIC kernels core warnings ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
endif()
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu
    src/kernels/cuda/native_mmvq_wide_q80.cu
    src/kernels/cuda/native_mmvq_wide_kquant.cu
    src/kernels/cuda/native_bf16.cu
    src/kernels/cuda/q6k_vhead.cu
    src/kernels/cuda/q80_screen.cu
    src/models/qwen4exp/kernels/native_gr_norm.cu
    src/models/qwen4exp/kernels/native_moe.cu
    src/models/qwen4exp/kernels/native_gdn.cu
    src/models/qwen4exp/kernels/native_gr_postops.cu
    src/models/qwen4exp/kernels/native_router.cu
    src/models/qwen4exp/kernels/native_gdn_preprocess.cu
    src/models/qwen4exp/kernels/native_qsa.cu
    src/models/qwen4exp/kernels/native_rope.cu
    src/models/qwen4exp/kernels/native_ple_postops.cu
    src/models/qwen4exp/kernels/native_qsa_indexer.cu
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# The peer serves its share of the LM head: with two cards the head is split by vocabulary
# (src/models/qwen4exp/decode/verify/head_split.cpp) whenever the peer bandwidth earns a share - in the
# expert-tier mechanism too, not only a layer split - so these kernels need the peer architecture as
# well.  APPEND, and after the block above: COMPILE_OPTIONS is a single property, and a second
# set_source_files_properties on the same source replaces whatever the first one set.
if(BASALT_PEER_ARCH_FLAGS)
  set_property(SOURCE
      src/models/qwen4exp/kernels/q5k_head.cu
      src/models/qwen4exp/kernels/q80_vhead.cu
      src/models/qwen4exp/kernels/cvec.cu
      src/kernels/cuda/native_mmvq.cu
      APPEND PROPERTY COMPILE_OPTIONS ${BASALT_PEER_ARCH_FLAGS})
endif()

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_source_complement.cpp src/core/expert_source_homes.cpp src/core/arena_expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/peer_experts_run.cpp src/core/conversation_store.cpp src/core/conversation_store_format.cpp src/core/conversation_store_load.cpp src/core/conversation_store_write.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
# the routed-expert tier: slots, per-layer LRU, RAM tier with CPU compute, file reads, second cards
add_library(expert_tier STATIC src/core/expert_tier.cpp src/core/expert_tier_lookup.cpp src/core/expert_tier_plan.cpp
  src/core/expert_tier_ram.cpp src/core/tier_reports.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_tier PUBLIC model tiers peer_share mmq core kernels kernels_cpu platform ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()
if(BASALT_MODEL_QWEN4EXP)
endif()
