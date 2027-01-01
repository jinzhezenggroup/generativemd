"""Build-time kernel generation specs invoking ``generative-compiler`` TensorIR backends.

This package intentionally avoids importing ``generativemd.core`` so CMake can
run ``python -m generativemd._codegen.compile_kernels`` before ``libgmd_core.so``
is compiled.
"""
