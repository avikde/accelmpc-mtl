add_executable(test_banded_chol test_banded_chol.cpp)
target_link_libraries(test_banded_chol PRIVATE accelmpc::accelmpc)
add_test(NAME banded_chol COMMAND test_banded_chol)

add_executable(test_solver test_solver.cpp)
target_link_libraries(test_solver PRIVATE accelmpc::accelmpc)
add_test(NAME solver COMMAND test_solver)
