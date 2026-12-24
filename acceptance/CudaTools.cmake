# Match the compiler in this build tree. A newer global cuobjdump may have
# dropped the target (e.g. CUDA 13 cannot inspect sm_70 with -arch).
function(find_cuobjdump tree)
    if(NOT CUOBJDUMP)
        file(STRINGS "${tree}/CMakeCache.txt" compiler REGEX "^CMAKE_CUDA_COMPILER:[^=]*=")
        string(REGEX REPLACE "^[^=]*=" "" compiler "${compiler}")
        get_filename_component(bin "${compiler}" DIRECTORY)
        find_program(tool cuobjdump HINTS "${bin}" "$ENV{CUDA_PATH}/bin"
            PATHS "/usr/local/cuda/bin" NO_CACHE REQUIRED)
        set(CUOBJDUMP "${tool}" PARENT_SCOPE)
    endif()
endfunction()
