
cmake_minimum_required(VERSION 3.18)

project(THU_04 VERSION 0.1.0 LANGUAGES CXX CUDA)

add_executable(THU_04 main.cu)

set_target_properties(THU_04 PROPERTIES
    CUDA_ARCHITECTURES 86
)
