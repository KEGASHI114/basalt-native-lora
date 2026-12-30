# cmake/doctor.cmake - `basalt doctor` (src/program/cli/doctor*.cpp), the checks `basalt serve` also runs first, and its
# tests. Included after the `basalt` target is made.
target_sources(basalt PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_run.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/config_check.cpp)
target_link_libraries(basalt PRIVATE cublas_library)
