cmake_minimum_required(VERSION 3.20)
project(generativemd VERSION 0.2.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

find_program(GMD_CCACHE_PROGRAM ccache)
if(GMD_CCACHE_PROGRAM)
  if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${GMD_CCACHE_PROGRAM}")
  endif()
  if(NOT DEFINED CMAKE_CUDA_COMPILER_LAUNCHER)
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${GMD_CCACHE_PROGRAM}")
  endif()
endif()

option(GMD_ENABLE_MPI "Enable native MPI multi-node distributed backend when MPI is available" ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED)
if(GMD_ENABLE_MPI)
  find_package(MPI QUIET COMPONENTS CXX)
endif()

# Shared GPU + Multi-Core OpenMP + Multi-GPU / Multi-Node DD core library (`libgmd_core.so`).
set(GMD_INTERNAL_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/engine"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/parallel"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sampling"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/io"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli"
)

add_library(gmd_core SHARED
  src/engine/gmd_engine.cu
  src/parallel/gmd_dd_engine.cu
  src/parallel/gmd_dist_dd.cu
)

set_target_properties(gmd_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  OUTPUT_NAME "gmd_core"
)

target_include_directories(gmd_core PUBLIC ${GMD_INTERNAL_INCLUDE_DIRS})

# Keep strict IEEE-754 FP64 arithmetic in the MD integrator (no --use_fast_math)
# so NVE energy conservation matches analytical mechanics to machine precision.
target_compile_options(gmd_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fopenmp>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-fopenmp>
)

target_link_libraries(gmd_core PUBLIC
  CUDA::cudart
  CUDA::cufft
  OpenMP::OpenMP_CXX
  ${CMAKE_DL_LIBS}
)
if(GMD_ENABLE_MPI AND MPI_CXX_FOUND)
  target_compile_definitions(gmd_core PUBLIC GMD_HAS_MPI=1)
  target_link_libraries(gmd_core PUBLIC MPI::MPI_CXX)
endif()

# Standalone HPC executable (`gmd`), compiling the core directly
# so a single binary runs across single-node & multi-node supercomputers (MPI + zero-dep TCP).
add_executable(gmd
  src/cli/main.cu
  src/engine/gmd_engine.cu
  src/parallel/gmd_dd_engine.cu
  src/parallel/gmd_dist_dd.cu
)

target_include_directories(gmd PRIVATE ${GMD_INTERNAL_INCLUDE_DIRS})

target_compile_options(gmd PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fopenmp>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-fopenmp>
)

target_link_libraries(gmd PRIVATE
  CUDA::cudart
  CUDA::cufft
  OpenMP::OpenMP_CXX
  ${CMAKE_DL_LIBS}
)
if(GMD_ENABLE_MPI AND MPI_CXX_FOUND)
  target_compile_definitions(gmd PRIVATE GMD_HAS_MPI=1)
  target_link_libraries(gmd PRIVATE MPI::MPI_CXX)
endif()
