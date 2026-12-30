# DeepSeek-V4.1 attention, compute side: the query path, sparse MQA with the sink, the grouped output.
add_library(deepseek41_attn STATIC
  src/models/deepseek41/kernels/attn_mqa.cu
  src/models/deepseek41/kernels/q_path.cu
  src/models/deepseek41/kernels/attn_out.cu
  src/models/deepseek41/kernels/attn_out_grouped.cu
  src/models/deepseek41/kernels/prefill_attn.cu)
target_include_directories(deepseek41_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deepseek41_attn PUBLIC kernels ${_gpu_runtime_target})
