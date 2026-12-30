# src/models/ernie55/ernie55.cmake - ERNIE-5.5-Flash model library, CUDA kernels, and unit tests.
# Included from CMakeLists.txt under `if(BASALT_MODEL_ERNIE55)`.

add_library(ernie55_kernels STATIC
    src/models/ernie55/kernels/ops.cu
    src/models/ernie55/kernels/hca.cu
    src/models/ernie55/kernels/mla_dsa.cu
    src/models/ernie55/kernels/dspark.cu
    src/models/ernie55/kernels/q8x.cu
)
target_include_directories(ernie55_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ernie55_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_ernie55 STATIC
    src/models/ernie55/adapter.cpp
    src/models/ernie55/pack.cpp
    src/models/ernie55/dspark.cpp
    src/models/ernie55/dspark_draft.cpp
    src/models/ernie55/model.cpp
    src/models/ernie55/memory_plan.cpp
    src/models/ernie55/session.cpp
    src/models/ernie55/session_decode.cpp
    src/models/ernie55/session_forward.cpp
    src/models/ernie55/session_moe.cpp
    src/models/ernie55/session_moe_prompt.cpp
    src/models/ernie55/session_prompt.cpp
    src/models/ernie55/session_ring.cpp
    src/models/ernie55/session_state.cpp
    src/models/ernie55/tokenizer/pretok_ernie55.cpp
)
target_include_directories(model_ernie55
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer
)
target_link_libraries(model_ernie55 PUBLIC
    model
    tokenizer
    engine_session
    ernie55_kernels
    expert_tier
    tiers
    kernels
    kernels_cpu
    mmq
    core
    cublas_library
    ${_gpu_runtime_target}
)
