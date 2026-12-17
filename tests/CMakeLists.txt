add_executable(test_offline_cache test_offline_cache.cpp)
target_link_libraries(test_offline_cache PRIVATE accelmpc::accelmpc)
add_test(NAME offline_cache COMMAND test_offline_cache)

add_executable(test_solver test_solver.cpp)
target_link_libraries(test_solver PRIVATE accelmpc::accelmpc)
add_test(NAME solver COMMAND test_solver)
