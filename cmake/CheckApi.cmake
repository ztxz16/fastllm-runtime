# Fail at configure time if a partial checkout or an incomplete SDK is used.
function(fastllm_runtime_check_api root)
    foreach(header IN ITEMS host.h adaptive_draft.h draft_stats.h
            hub/fastllm_hub_v1.h hub/launch_v1.h hub/launch_cli.h)
        if(NOT EXISTS "${root}/fastllm_runtime/${header}")
            message(FATAL_ERROR "Incomplete FastLLM Runtime at ${root}: missing ${header}")
        endif()
    endforeach()
endfunction()
