cmake_minimum_required(VERSION 3.20)
project(gqc_md VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(gqc-md
  src/main.cu
)

target_include_directories(gqc-md PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

# Keep strict IEEE-754 FP64 arithmetic in the MD integrator (no --use_fast_math)
# so NVE energy conservation matches LAMMPS to machine precision.
target_compile_options(gqc-md PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)

target_link_libraries(gqc-md PRIVATE
  CUDA::cudart
  ${CMAKE_DL_LIBS}
)
