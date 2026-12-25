add_executable(test_topology host.cpp)
target_link_libraries(test_topology PRIVATE fastllm::host Threads::Threads)
add_test(NAME host.auto COMMAND test_topology)

add_executable(test_portable host.cpp ../src/host.cpp)
target_include_directories(test_portable PRIVATE ../include)
target_compile_features(test_portable PRIVATE cxx_std_17)
target_compile_definitions(test_portable PRIVATE FLRT_PORTABLE_HOST)
target_link_libraries(test_portable PRIVATE Threads::Threads)
add_test(NAME host.portable COMMAND test_portable 1)

if(FLRT_TEST_SM)
    foreach(op IN ITEMS router topk lru)
        add_executable(test_${op} ${op}.cu)
        set_target_properties(test_${op} PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES "${FLRT_TEST_SM}-real")
        target_link_libraries(test_${op} PRIVATE fastllm::host)
        target_compile_definitions(test_${op} PRIVATE FLRT_TEST_SM=${FLRT_TEST_SM})
        add_test(NAME cuda.${op} COMMAND test_${op})
        set_tests_properties(cuda.${op} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    fastllm_runtime_kernels(test_topk topk)
endif()

add_executable(test_positioned_io file.cpp)
target_link_libraries(test_positioned_io PRIVATE fastllm::host Threads::Threads)
add_test(NAME io.concurrent COMMAND test_positioned_io weights.test.bin)
add_executable(test_statistics draft.cpp)
target_link_libraries(test_statistics PRIVATE fastllm::headers)
add_test(NAME draft.statistics COMMAND test_statistics)

add_executable(test_hub hub.cpp)
target_link_libraries(test_hub PRIVATE fastllm::headers Threads::Threads)
add_test(NAME hub.metrics COMMAND test_hub)

add_executable(test_pages pages.cpp)
target_link_libraries(test_pages PRIVATE fastllm::host)
add_test(NAME kv.exchange COMMAND test_pages)

add_executable(test_memory_budget memory_budget.cpp)
target_link_libraries(test_memory_budget PRIVATE fastllm::host)
add_test(NAME memory.budget COMMAND test_memory_budget)

add_test(NAME acceptance.offline COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/acceptance.cmake")

add_executable(test_paths paths.cpp)
target_link_libraries(test_paths PRIVATE fastllm::host Threads::Threads)
add_test(NAME paths.accounting COMMAND "${CMAKE_COMMAND}" "-DTEST=$<TARGET_FILE:test_paths>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/paths.cmake")
