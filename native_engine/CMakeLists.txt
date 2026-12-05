cmake_minimum_required(VERSION 3.25)

option(CROWDSAFE_BUILD_PYBIND "Build the pybind11 Python extension module" ON)
option(CROWDSAFE_BUILD_TESTS "Build native_engine CTest suite" ON)

# CUDA must be enabled before project() so CMAKE_CUDA_ARCHITECTURES is honored.
set(CMAKE_CUDA_ARCHITECTURES 89)
project(crowdsafe_native LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenMP REQUIRED)

# ---- Engine A: Sequential CPU ----
add_library(cs_cpu STATIC
    cpu/sequential_engine.cpp
)
target_include_directories(cs_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# ---- Engine B: OpenMP CPU ----
add_library(cs_openmp STATIC
    openmp/openmp_engine.cpp
)
target_include_directories(cs_openmp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cs_openmp PUBLIC OpenMP::OpenMP_CXX)

# ---- Engine C: Native CUDA GPU ----
add_library(cs_cuda STATIC
    cuda/cuda_engine.cu
    cuda/kernels/init_kernels.cu
    cuda/kernels/grid_kernels.cu
    cuda/kernels/force_kernels.cu
    cuda/kernels/exit_kernels.cu
    cuda/kernels/density_kernels.cu
)
target_include_directories(cs_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(cs_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
target_compile_options(cs_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

# ---- CTest suite ----
if(CROWDSAFE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

add_subdirectory(benchmarks)

# ---- pybind11 Python extension ----
if(CROWDSAFE_BUILD_PYBIND)
    add_subdirectory(bindings)
endif()
