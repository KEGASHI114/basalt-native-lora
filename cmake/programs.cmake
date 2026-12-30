# cmake/programs.cmake - the programs: the engine (basalt), its server and session libraries, the grammar and tokenizer, basalt-bench and the image encoder sidecar.
# Included from the top-level CMakeLists.txt at its place in the order.

# `basalt` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/serve/batch_round.cpp
            src/program/serve/slot_window.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/session_engine.cpp
            src/program/serve/session_park.cpp
            src/program/serve/session_pool.cpp
            src/program/serve/session_request.cpp
            src/program/serve/session_request_read.cpp
            src/program/serve/session_swap.cpp
            src/program/serve/session_write.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder ${_gpu_runtime_target})

add_executable(basalt src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/serve.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
basalt_ship_to_bin(basalt)
target_include_directories(basalt PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
basalt_embed_manifest(basalt)
include(${CMAKE_CURRENT_LIST_DIR}/doctor.cmake)   # `basalt doctor`
# `basalt serve` runs the Python server from the directory above bin/; the engine reads its expert profiles from data/profiles

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/basalt_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the report logic, used by basalt-bench
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform model_file kernels_cpu Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/grammar_mask.cpp src/program/grammar/grammar_parse.cpp
            src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/schema_convert_rules.cpp
            src/program/grammar/schema_convert_pattern.cpp src/program/grammar/schema_convert_visit.cpp
            src/program/grammar/guard.cpp src/program/script_guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_glm4.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
# basalt-bench starts the engine, so it waits for it (add_dependencies below). Its sources are
# an object library, which does not wait: on a clean build they compile beside the engine's, not after its link.
add_library(basalt_bench_objects OBJECT src/program/bench_main.cpp src/program/bench_options.cpp src/program/bench_report.cpp
            src/program/bench_sessions.cpp src/program/quality_suite.cpp)
add_executable(basalt-bench)
target_link_libraries(basalt-bench PRIVATE basalt_bench_objects)
basalt_ship_to_bin(basalt-bench)
# the image encoder sidecar, bin/basalt-vision (its own project, built with this one)
add_subdirectory(tools/vision)
if(BASALT_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp PUBLIC vision_cuda)
endif()
target_link_libraries(serve_shared PUBLIC vision_core)
if(BASALT_MODEL_QWEN35 OR BASALT_MODEL_QWEN35MOE)
  target_link_libraries(dense PUBLIC vision_cuda)
endif()
add_dependencies(basalt-bench basalt basalt-device)
add_dependencies(basalt_bench_objects git_stamp)
add_dependencies(serve_shared git_stamp)   # the engine's INFO commit=
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_include_directories(basalt_bench_objects PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt_bench_objects PUBLIC engine_session platform warnings ${CMAKE_DL_LIBS})
basalt_embed_manifest(basalt-bench)
target_compile_definitions(basalt_bench_objects PRIVATE
  BASALT_BENCH_ENGINE="$<TARGET_FILE:basalt>"
  BASALT_BENCH_DEVICE="$<TARGET_FILE:basalt-device>"
  BASALT_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  BASALT_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  BASALT_BENCH_BUILD_TYPE="$<CONFIG>"
  BASALT_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")
