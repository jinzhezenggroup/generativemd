"""Declarative TensorIR radial specifications for QM/MM Ewald and APCE kernels."""

from __future__ import annotations

from generative_compiler.tensor.dense_fourier_pair import (
    DenseCrossPairSpec,
    FourierGramSpec,
)
from generative_compiler.tensor.ir import divide, erf, input_tensor, multiply
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec


def _erf_over_r_program() -> Program:
    """Build scalar TensorIR program for the screened radial kernel ``erf(param * r) / r``."""
    r = input_tensor(
        "r", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    param = input_tensor("param", TensorSpec((), dtype="float64", role="input"))
    return Program({"value": divide(erf(multiply(param, r)), r)})


def all_dense_fourier_specs() -> tuple[FourierGramSpec, ...]:
    """Return Fourier Gram and gradient kernel specifications for periodic QM/MM."""
    return (
        FourierGramSpec(
            name="qmmm_ewald",
            radial_program=_erf_over_r_program(),
            gram_block_threads=128,
            grad_block_threads=256,
        ),
    )


def all_dense_cross_pair_specs() -> tuple[DenseCrossPairSpec, ...]:
    """Return dense cross-set radial potential and gradient specs for APCE QM/MM."""
    return (
        DenseCrossPairSpec(
            name="qmmm_apce",
            radial_program=_erf_over_r_program(),
            reduce_block_threads=256,
        ),
    )
