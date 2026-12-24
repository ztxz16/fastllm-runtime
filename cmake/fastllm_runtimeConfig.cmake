include(CMakeFindDependencyMacro)
find_dependency(Threads)
include("${CMAKE_CURRENT_LIST_DIR}/flrtTargets.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/cmake/Kernels.cmake")
