cmake_minimum_required(VERSION 3.20)
project(generativemd VERSION 0.2.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(GMD_ENABLE_CUDA "Build CUDA GPU backend when CUDA toolkit is available" ON)
option(GMD_ENABLE_HIP "Build AMD ROCm HIP GPU backend when HIP toolkit is available" OFF)
option(GMD_ENABLE_MPI "Enable native MPI multi-node distributed backend when MPI is available" ON)

find_program(GMD_COMPILER_CACHE_PROGRAM NAMES sccache ccache)
if(GMD_COMPILER_CACHE_PROGRAM)
  if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${GMD_COMPILER_CACHE_PROGRAM}")
  endif()
endif()

set(GMD_HAS_CUDA OFF)
set(GMD_HAS_HIP OFF)
if(GMD_ENABLE_HIP)
  include(CheckLanguage)
  check_language(HIP)
  if(CMAKE_HIP_COMPILER)
    find_package(hip QUIET)
    if(hip_FOUND)
      set(CMAKE_HIP_STANDARD 17)
      set(CMAKE_HIP_STANDARD_REQUIRED ON)
      if(GMD_COMPILER_CACHE_PROGRAM AND NOT DEFINED CMAKE_HIP_COMPILER_LAUNCHER)
        set(CMAKE_HIP_COMPILER_LAUNCHER "${GMD_COMPILER_CACHE_PROGRAM}")
      endif()
      enable_language(HIP)
      set(GMD_HAS_HIP ON)
      message(STATUS "GenerativeMD: AMD ROCm HIP backend ENABLED (compiler=${CMAKE_HIP_COMPILER})")
    else()
      message(FATAL_ERROR "GenerativeMD: GMD_ENABLE_HIP=ON but hip CMake package not found.")
    endif()
  else()
    message(FATAL_ERROR "GenerativeMD: GMD_ENABLE_HIP=ON but HIP compiler (hipcc) not found.")
  endif()
elseif(GMD_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
      if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
          set(CMAKE_CUDA_ARCHITECTURES "80-real;86-real;89-real;90-real;120-real;120-virtual")
        else()
          set(CMAKE_CUDA_ARCHITECTURES "70-real;80-real;86-real;89-real;90-real;90-virtual")
        endif()
      endif()
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
      if(GMD_COMPILER_CACHE_PROGRAM AND NOT DEFINED CMAKE_CUDA_COMPILER_LAUNCHER)
        set(CMAKE_CUDA_COMPILER_LAUNCHER "${GMD_COMPILER_CACHE_PROGRAM}")
      endif()
      enable_language(CUDA)
      set(GMD_HAS_CUDA ON)
      message(STATUS "GenerativeMD: CUDA backend ENABLED (Toolkit ${CUDAToolkit_VERSION}, archs=${CMAKE_CUDA_ARCHITECTURES})")
    else()
      message(STATUS "GenerativeMD: CUDAToolkit not found; building CPU-only OpenMP backend")
    endif()
  else()
    message(STATUS "GenerativeMD: CUDA compiler not found; building CPU-only OpenMP backend")
  endif()
else()
  message(STATUS "GenerativeMD: CUDA backend DISABLED (GMD_ENABLE_CUDA=OFF); building CPU-only OpenMP backend")
endif()

find_package(OpenMP REQUIRED)
if(GMD_HAS_CUDA)
  find_package(Threads REQUIRED)
  # Link static CUDA runtime so a single universal wheel loads cleanly on CPU-only Linux hosts
  # with zero DT_NEEDED dependency on libcudart.so (cuFFT is loaded lazily via dlopen for GPU PME).
  if(TARGET CUDA::cudart_static)
    set(GMD_CUDART_LIBS CUDA::cudart_static Threads::Threads)
    if(UNIX AND NOT APPLE)
      list(APPEND GMD_CUDART_LIBS rt)
    endif()
  else()
    set(GMD_CUDART_LIBS CUDA::cudart)
  endif()
endif()
if(GMD_ENABLE_MPI)
  find_package(MPI QUIET COMPONENTS CXX)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(GMD_CODEGEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/compile_kernels.py")

# Fail fast at configure time if `generative-compiler` is missing or lacks required modules.
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${GMD_CODEGEN_SCRIPT}" --check-compiler
  RESULT_VARIABLE GMD_COMPILER_CHECK_RC
  OUTPUT_VARIABLE GMD_COMPILER_CHECK_OUT
  ERROR_VARIABLE GMD_COMPILER_CHECK_ERR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_STRIP_TRAILING_WHITESPACE
)
if(NOT GMD_COMPILER_CHECK_RC EQUAL 0)
  message(FATAL_ERROR
    "GenerativeMD requires a compatible `generative-compiler` at build time.\n"
    "${GMD_COMPILER_CHECK_ERR}"
  )
endif()
message(STATUS "${GMD_COMPILER_CHECK_OUT}")

set(GMD_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GMD_GEN_HEADERS)
set(GMD_GEN_DEVICE_SOURCES)
if(NOT DEFINED GMD_CODEGEN_DEVICE_TARGET OR GMD_CODEGEN_DEVICE_TARGET STREQUAL "")
  set(GMD_CODEGEN_DEVICE_TARGET "dual_gpu")
endif()

# Fine-grained per-spec codegen rules so editing one specification only regenerates
# its own headers + device TU and allows parallel build-time code generation.
function(gmd_add_codegen_group TARGET_NAME)
  cmake_parse_arguments(CG "" "" "OUTPUTS;DEVICE_OUTPUTS;SPEC_DEPENDS" ${ARGN})
  add_custom_command(
    OUTPUT ${CG_OUTPUTS} ${CG_DEVICE_OUTPUTS}
    COMMAND "${Python3_EXECUTABLE}" "${GMD_CODEGEN_SCRIPT}"
            --out-dir "${GMD_GEN_DIR}" --target "${TARGET_NAME}"
            --device-target "${GMD_CODEGEN_DEVICE_TARGET}"
    DEPENDS "${GMD_CODEGEN_SCRIPT}" ${CG_SPEC_DEPENDS}
    COMMENT "Generating TensorIR CUDA/HIP/C++17 header+device group '${TARGET_NAME}' (${GMD_CODEGEN_DEVICE_TARGET}) via generative-compiler"
    VERBATIM
  )
  set(GMD_GEN_HEADERS ${GMD_GEN_HEADERS} ${CG_OUTPUTS} PARENT_SCOPE)
  set(GMD_GEN_DEVICE_SOURCES ${GMD_GEN_DEVICE_SOURCES} ${CG_DEVICE_OUTPUTS} PARENT_SCOPE)
endfunction()

gmd_add_codegen_group(indexed
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_indexed_kernels.cuh"
    "${GMD_GEN_DIR}/gmd_pme_excl.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_indexed_kernels_device.cu"
    "${GMD_GEN_DIR}/gmd_pme_excl_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/topology_specs.py"
)
gmd_add_codegen_group(particle_mesh
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_particle_mesh.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_particle_mesh_device.cu"
)
gmd_add_codegen_group(constraints
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_constraints.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_constraints_device.cu"
)
gmd_add_codegen_group(loops
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_fused_loops.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_fused_loops_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/integrator_specs.py"
)
gmd_add_codegen_group(pairs
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_spatial_pairs.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_spatial_pairs_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/pair_specs.py"
)
gmd_add_codegen_group(frames
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_frame_pullback.cuh"
    "${GMD_GEN_DIR}/gmd_periodic_spline2d.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_frame_pullback_device.cu"
    "${GMD_GEN_DIR}/gmd_periodic_spline2d_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/frame_specs.py"
)
gmd_add_codegen_group(dense_fourier
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_dense_fourier.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_dense_fourier_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/qmmm_specs.py"
)
gmd_add_codegen_group(lowir_ops
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_ops.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_ops_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/low_ir_helpers.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/tier1_specs.py"
)
gmd_add_codegen_group(lowir_aux
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_aux.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_aux_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/low_ir_helpers.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/aux_md_specs.py"
)
gmd_add_codegen_group(lowir_spatial
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_spatial.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_spatial_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/low_ir_helpers.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/spatial_nlist_specs.py"
)
gmd_add_codegen_group(lowir_cluster_nb
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_cluster_nb.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_cluster_nb_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/low_ir_helpers.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/cluster_nb_specs.py"
)
gmd_add_codegen_group(lowir_water_nb
  OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_water_nb.cuh"
  DEVICE_OUTPUTS
    "${GMD_GEN_DIR}/gmd_lowir_water_nb_device.cu"
  SPEC_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/low_ir_helpers.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativemd/_codegen/water_nb_specs.py"
)
add_custom_target(gmd_codegen DEPENDS ${GMD_GEN_HEADERS} ${GMD_GEN_DEVICE_SOURCES})

set(GMD_INTERNAL_INCLUDE_DIRS
  "${GMD_GEN_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/engine"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/parallel"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sampling"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/io"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli"
)

# 100% pure C++17 host engine, parallel DD, I/O, TOML, PIMD, enhanced sampling, and QM/MM
# translation units — NEVER compiled by nvcc/hipcc.
set(GMD_CORE_CXX_SOURCES
  src/engine/gmd_engine_core.cpp
  src/engine/gmd_md_loop.cpp
  src/engine/gmd_nemd_cv.cpp
  src/engine/gmd_qmmm_batch.cpp
  src/engine/gmd_engine_c_api.cpp
  src/engine/gmd_qmmm.cpp
  src/engine/gmd_toml_runner.cpp
  src/parallel/gmd_comm.cpp
  src/parallel/gmd_dd_engine.cpp
  src/parallel/gmd_dist_dd.cpp
  src/io/gmd_formats.cpp
  src/sampling/gmd_enhanced.cpp
  src/sampling/gmd_pimd.cpp
)

# Device-only translation units compiled once by nvcc (CUDA) or hipcc (ROCm HIP):
#   - src/runtime/gmd_device_primitives.cu: CUB / hipCUB scan & radix sort
#   - ${GMD_GEN_DEVICE_SOURCES}: compiler-generated GPU kernels & launchers
set(GMD_CORE_DEVICE_SOURCES)
if(GMD_HAS_CUDA OR GMD_HAS_HIP)
  set(GMD_CORE_DEVICE_SOURCES
    src/runtime/gmd_device_primitives.cu
    ${GMD_GEN_DEVICE_SOURCES}
  )
  if(GMD_HAS_HIP)
    set_source_files_properties(${GMD_CORE_DEVICE_SOURCES} PROPERTIES LANGUAGE HIP)
  endif()
endif()

set(GMD_CORE_SOURCES
  ${GMD_CORE_CXX_SOURCES}
  ${GMD_CORE_DEVICE_SOURCES}
)

# Shared GPU + Multi-Core OpenMP + Multi-GPU / Multi-Node DD core library (`libgmd_core.so`).
add_library(gmd_core SHARED ${GMD_CORE_SOURCES})
add_dependencies(gmd_core gmd_codegen)

set_target_properties(gmd_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  OUTPUT_NAME "gmd_core"
)

target_include_directories(gmd_core PUBLIC ${GMD_INTERNAL_INCLUDE_DIRS})

# Keep strict IEEE-754 FP64 arithmetic in the MD integrator (no --use_fast_math)
# so NVE energy conservation matches analytical mechanics to machine precision.
target_compile_options(gmd_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fopenmp>
)
target_link_libraries(gmd_core PUBLIC
  OpenMP::OpenMP_CXX
  ${CMAKE_DL_LIBS}
)
if(GMD_HAS_CUDA)
  target_compile_definitions(gmd_core PUBLIC GMD_HAS_GPU=1 GMD_HAS_CUDA=1)
  target_include_directories(gmd_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_options(gmd_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-fopenmp>
  )
  target_link_libraries(gmd_core PUBLIC
    ${GMD_CUDART_LIBS}
  )
elseif(GMD_HAS_HIP)
  target_compile_definitions(gmd_core PUBLIC GMD_HAS_GPU=1 GMD_HAS_HIP=1)
  target_compile_options(gmd_core PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -fopenmp>
  )
  target_link_libraries(gmd_core PUBLIC
    hip::host
  )
endif()
if(GMD_ENABLE_MPI AND MPI_CXX_FOUND)
  target_compile_definitions(gmd_core PUBLIC GMD_HAS_MPI=1)
  target_link_libraries(gmd_core PUBLIC MPI::MPI_CXX)
endif()

# Standalone HPC executable (`gmd`), linked against `gmd_core` so the multi-arch
# GPU fatbin is compiled and stored only once (~2x faster build & ~2x smaller wheel).
add_executable(gmd
  src/cli/main.cpp
)

target_include_directories(gmd PRIVATE ${GMD_INTERNAL_INCLUDE_DIRS})

target_compile_options(gmd PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fopenmp>
)
target_link_libraries(gmd PRIVATE gmd_core)
if(APPLE)
  set_target_properties(gmd PROPERTIES
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path"
  )
elseif(UNIX)
  set_target_properties(gmd PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
  )
endif()

# Install rules for scikit-build-core wheels (Python package + PATH scripts) and standalone CMake.
if(DEFINED SKBUILD)
  install(TARGETS gmd_core gmd
    LIBRARY DESTINATION generativemd/core
    RUNTIME DESTINATION generativemd/core
  )
else()
  include(GNUInstallDirs)
  install(TARGETS gmd_core
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
  install(TARGETS gmd
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
endif()
