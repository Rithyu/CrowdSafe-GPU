if(NOT DEFINED Python3_EXECUTABLE)
    set(Python3_EXECUTABLE "${CMAKE_SOURCE_DIR}/../.venv/Scripts/python.exe")
endif()
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(crowdsafe_native bindings.cpp)
target_link_libraries(crowdsafe_native PRIVATE cs_cpu cs_openmp cs_cuda)
set_target_properties(crowdsafe_native PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Drop the built extension module where the backend's Python process can import it.
set_target_properties(crowdsafe_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../backend/core/_native"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../backend/core/_native"
)
