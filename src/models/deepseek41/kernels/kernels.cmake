# DeepSeek-V4.1 kernels: kernel library. Included from the top-level CMakeLists.txt.
add_library(deepseek41_kernels STATIC
  src/models/deepseek41/kernels/engram.cu
  src/models/deepseek41/kernels/attn_index.cu
  src/models/deepseek41/kernels/engram_hash.cpp)
target_include_directories(deepseek41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deepseek41_kernels PUBLIC kernels ${_gpu_runtime_target})
set_target_properties(deepseek41_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})

include(${CMAKE_CURRENT_SOURCE_DIR}/src/models/deepseek41/kernels/attn.cmake)
