_carbon_benchmark_add(carbon_benchmark_cg_experiments cg_experiments.cu)
target_link_libraries(carbon_benchmark_cg_experiments PRIVATE carbon::carbon
                      carbon::third_party::clipp carbon_benchmark_common)
