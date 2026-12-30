# cmake/artifact_tools.cmake - the GGUF reader and dequantizer programs (basalt-gguf, basalt-dequant) and the host tests beside them.
# Included from the top-level CMakeLists.txt at its place in the order.

add_executable(basalt-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(basalt-gguf PRIVATE artifact models)
basalt_embed_manifest(basalt-gguf)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
basalt_embed_manifest(basalt-dequant)
# this file is nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)
