"""Pytest configuration and automatic capability-based marker enforcement."""

from __future__ import annotations

import pytest
from _capabilities import (
    has_core_lib,
    has_cuda_gpu,
    has_cuda_gpu_and_compiler,
    has_generative_compiler,
    has_mpirun,
)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip tests whose declared capability markers are unavailable in this environment."""
    del config
    marker_checks = {
        "core_lib": (has_core_lib, "Requires built libgmd_core.so"),
        "gpu": (
            has_cuda_gpu,
            "Requires CUDA-enabled libgmd_core.so and a visible CUDA GPU",
        ),
        "cuda_compiler": (
            has_cuda_gpu_and_compiler,
            "Requires a visible CUDA GPU, nvcc, and generative-compiler",
        ),
        "compiler": (has_generative_compiler, "Requires generative-compiler"),
        "mpi": (has_mpirun, "Requires MPI-enabled libgmd_core.so and mpirun"),
    }
    skip_marks: dict[str, pytest.MarkDecorator] = {}
    for item in items:
        for mark_name, (check_fn, reason) in marker_checks.items():
            if mark_name in item.keywords and not check_fn():
                if mark_name not in skip_marks:
                    skip_marks[mark_name] = pytest.mark.skip(reason=reason)
                item.add_marker(skip_marks[mark_name])
