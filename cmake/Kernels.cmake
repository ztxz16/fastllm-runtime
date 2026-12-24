# Compile kernels with the calling engine's SM list, flags and stream policy.
# Keep one translation unit per family so a change does not rebuild the rest.
function(fastllm_runtime_kernels target)
    foreach(op IN LISTS ARGN)
        if(NOT op MATCHES "^(block16|kv_sparse|topk)$")
            message(FATAL_ERROR "Unknown fastllm-runtime kernel family: ${op}")
        endif()
        target_sources("${target}" PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cuda/${op}.cu")
    endforeach()
endfunction()

# One list drives the C++ interposer and every matching --wrap flag.
# Only attach this to a Linux executable's dedicated object library.
function(fastllm_runtime_guard target)
    target_link_libraries(${target} PUBLIC CUDA::cudart CUDA::cuda_driver PRIVATE fastllm::host)
    set(list_file "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/allocations.inc")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${list_file}")
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    file(STRINGS "${list_file}" guarded REGEX "^BLOCK_")
    foreach(call IN LISTS guarded)
        string(REGEX REPLACE "^[^(]*[(]([^,]+),.*" "\\1" symbol "${call}")
        target_link_options(${target} INTERFACE -Wl,--wrap=${symbol})
    endforeach()
    target_link_options(${target} INTERFACE -Wl,-z,now)
endfunction()
