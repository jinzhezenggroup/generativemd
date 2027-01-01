cmake_minimum_required(VERSION 3.20)
project(generativemd VERSION 0.2.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(GMD_ENABLE_CUDA "Build CUDA GPU backend when CUDA toolkit is available" ON)
option(GMD_ENABLE_MPI "Enable native MPI multi-node distributed backend when MPI is available" ON)
set(GMD_REGEN_AMBER_KERNELS "AUTO" CACHE STRING
  "Regenerate Mode A AMBER/GROMACS CUDA headers from generative-compiler at build time (AUTO|ON|OFF)")
set_property(CACHE GMD_REGEN_AMBER_KERNELS PROPERTY STRINGS AUTO ON OFF)

find_program(GMD_CCACHE_PROGRAM ccache)
if(GMD_CCACHE_PROGRAM)
  if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${GMD_CCACHE_PROGRAM}")
  endif()
endif()

set(GMD_HAS_CUDA OFF)
if(GMD_ENABLE_CUDA)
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
      if(GMD_CCACHE_PROGRAM AND NOT DEFINED CMAKE_CUDA_COMPILER_LAUNCHER)
        set(CMAKE_CUDA_COMPILER_LAUNCHER "${GMD_CCACHE_PROGRAM}")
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

# Mode A build-time AOT CUDA codegen via `generative-compiler` (zero runtime JIT latency).
# When `generative_compiler.mlip.amber_codegen` is available and CUDA is enabled,
# regenerate `generated/gmd_gen_*.cuh` (bonded, ewald_rat44, water_nb, cluster_nb,
# csr_nb, pme, constraints) into the build tree and prepend `${CMAKE_CURRENT_BINARY_DIR}`
# ahead of `src/engine` so `<generated/...>` resolves to freshly generated headers;
# otherwise fall back cleanly to the checked-in compiler-generated headers in
# `src/engine/generated/`.
set(GMD_AMBER_CODEGEN_ACTIVE OFF)
set(GMD_AMBER_GEN_INCLUDE_DIR "")
if(GMD_HAS_CUDA AND NOT GMD_REGEN_AMBER_KERNELS STREQUAL "OFF")
  find_package(Python3 COMPONENTS Interpreter QUIET)
  set(_GMD_AMBER_CODEGEN_OK FALSE)
  if(Python3_Interpreter_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import generative_compiler.mlip.amber_codegen"
      RESULT_VARIABLE _GMD_AMBER_CODEGEN_RC
      OUTPUT_QUIET
      ERROR_QUIET
    )
    if(_GMD_AMBER_CODEGEN_RC EQUAL 0)
      set(_GMD_AMBER_CODEGEN_OK TRUE)
    endif()
  endif()
  if(_GMD_AMBER_CODEGEN_OK)
    set(GMD_AMBER_GEN_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/regenerate_amber_kernels.py"
              --out-dir "${GMD_AMBER_GEN_OUT_DIR}"
      RESULT_VARIABLE _GMD_AMBER_GEN_RC
    )
    if(NOT _GMD_AMBER_GEN_RC EQUAL 0)
      message(FATAL_ERROR "GenerativeMD: Mode A AMBER CUDA header generation failed (rc=${_GMD_AMBER_GEN_RC})")
    endif()
    add_custom_target(gmd_regen_amber_kernels
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/regenerate_amber_kernels.py"
              --out-dir "${GMD_AMBER_GEN_OUT_DIR}"
      COMMENT "Refreshing Mode A AMBER/GROMACS CUDA headers via generative-compiler"
      VERBATIM
    )
    set(GMD_AMBER_CODEGEN_ACTIVE ON)
    set(GMD_AMBER_GEN_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    message(STATUS "GenerativeMD: Mode A AMBER CUDA codegen ENABLED via generative-compiler -> ${GMD_AMBER_GEN_OUT_DIR}")
  elseif(GMD_REGEN_AMBER_KERNELS STREQUAL "ON")
    message(FATAL_ERROR
      "GenerativeMD: GMD_REGEN_AMBER_KERNELS=ON requested, but Python3 could not import "
      "`generative_compiler.mlip.amber_codegen`. Install a matching generative-compiler or pass -DGMD_REGEN_AMBER_KERNELS=OFF.")
  else()
    message(STATUS "GenerativeMD: generative_compiler.mlip.amber_codegen not found; using checked-in headers in src/engine/generated/")
  endif()
endif()

set(GMD_INTERNAL_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/engine"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/parallel"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sampling"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/io"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli"
)
if(GMD_AMBER_CODEGEN_ACTIVE)
  list(PREPEND GMD_INTERNAL_INCLUDE_DIRS "${GMD_AMBER_GEN_INCLUDE_DIR}")
endif()

set(GMD_CORE_SOURCES
  src/engine/gmd_engine.cu
  src/parallel/gmd_dd_engine.cu
  src/parallel/gmd_dist_dd.cu
)

if(NOT GMD_HAS_CUDA)
  # Compile all .cu translation units as standard C++17 when CUDA is disabled or unavailable.
  set_source_files_properties(
    ${GMD_CORE_SOURCES}
    src/cli/main.cu
    PROPERTIES LANGUAGE CXX
  )
endif()

# Shared GPU + Multi-Core OpenMP + Multi-GPU / Multi-Node DD core library (`libgmd_core.so`).
add_library(gmd_core SHARED ${GMD_CORE_SOURCES})

set_target_properties(gmd_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  OUTPUT_NAME "gmd_core"
)

target_include_directories(gmd_core PUBLIC ${GMD_INTERNAL_INCLUDE_DIRS})
if(GMD_AMBER_CODEGEN_ACTIVE)
  add_dependencies(gmd_core gmd_regen_amber_kernels)
  target_compile_definitions(gmd_core PRIVATE GMD_AMBER_CODEGEN_BUILD_TIME=1)
endif()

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
  target_compile_definitions(gmd_core PUBLIC GMD_HAS_CUDA=1)
  target_include_directories(gmd_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_options(gmd_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-fopenmp>
  )
  target_link_libraries(gmd_core PUBLIC
    ${GMD_CUDART_LIBS}
  )
endif()
if(GMD_ENABLE_MPI AND MPI_CXX_FOUND)
  target_compile_definitions(gmd_core PUBLIC GMD_HAS_MPI=1)
  target_link_libraries(gmd_core PUBLIC MPI::MPI_CXX)
endif()

# Standalone HPC executable (`gmd`), linked against `gmd_core` so the multi-arch
# CUDA fatbin is compiled and stored only once (~2x faster build & ~2x smaller wheel).
set_source_files_properties(src/cli/main.cu PROPERTIES LANGUAGE CXX)
add_executable(gmd
  src/cli/main.cu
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
