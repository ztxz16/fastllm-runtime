cmake_minimum_required(VERSION 3.24)
# One take per standalone probe. Never attach CUPTI to a sealed model.
function(collect_trace runner stem)
    set(args ${ARGN})
    foreach(ext csv sqlite nsys-rep)
        file(REMOVE "${stem}.${ext}")
    endforeach()
    execute_process(COMMAND "${NSYS}" profile --trace=cuda --cuda-graph-trace=node
        --sample=none --cpuctxsw=none --force-overwrite=true "--output=${stem}"
        "${runner}" ${args} RESULT_VARIABLE rc TIMEOUT 240
        OUTPUT_FILE "${stem}.log" ERROR_FILE "${stem}.err")
    if(rc STREQUAL "0" AND EXISTS "${stem}.nsys-rep")
        execute_process(COMMAND "${NSYS}" stats --report cuda_gpu_kern_sum --format csv
            --force-export=true "${stem}.nsys-rep" RESULT_VARIABLE rc TIMEOUT 240
            OUTPUT_FILE "${stem}.csv" ERROR_FILE "${stem}.stats.err")
    endif()
    if(rc STREQUAL "0" AND NOT EXISTS "${stem}.csv")
        set(rc "missing trace output")
    endif()
    set(trace_rc "${rc}" PARENT_SCOPE)
endfunction()
