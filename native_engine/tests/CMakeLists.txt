add_executable(native_tests test_main.cpp)
target_link_libraries(native_tests PRIVATE cs_cpu cs_openmp cs_cuda)
set_target_properties(native_tests PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_test(NAME native_tests COMMAND native_tests)
