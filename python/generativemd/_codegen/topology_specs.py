"""Declarative TensorIR definitions for GenerativeMD classical bonded force fields.

All chemistry-specific functional forms live here in ``generativemd`` and are
lowered by ``generative_compiler.tensor.indexed_kernel`` via symbolic reverse-mode
AD, dead-zero branch pruning, CSE, FMA contraction, Sethi-Ullman register
scheduling, and CUDA hardware ``sincos``/``sincosf`` fusion.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

from generative_compiler.tensor.indexed_kernel import IndexedStencilSpec
from generative_compiler.tensor.ir import (
    Node,
    add,
    atan2,
    compare,
    constant,
    cos,
    divide,
    erf,
    input_tensor,
    multiply,
    sin,
    where,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

_SCALAR_IN = TensorSpec((), dtype="float64", role="input")
_SCALAR_DIFF = TensorSpec((), dtype="float64", role="input", differentiable=True)
_SCALAR_CONST = TensorSpec((), dtype="float64", role="constant")


def _in(name: str, *, diff: bool = False) -> Node:
    return input_tensor(name, _SCALAR_DIFF if diff else _SCALAR_IN)


def _c(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction.from_float(float(val))
    return constant(frac, _SCALAR_CONST)


def harmonic_bond_spec() -> IndexedStencilSpec:
    """Harmonic 2-body stretch: ``E = 0.5 * k * (r - r0)^2``."""
    r, k, r0 = _in("r", diff=True), _in("k"), _in("r0")
    dr = add(r, r0, coefficients=(1, -1))
    val = multiply(multiply(_c(Fraction(1, 2)), k), multiply(dr, dr))
    return IndexedStencilSpec(
        name="harmonic_bond",
        geometry="pair_distance",
        param_names=("k", "r0"),
        objective_program=Program({"value": val}),
        grad_sign=-1,
    )


def quartic_bond_spec() -> IndexedStencilSpec:
    """Class-II (COMPASS/PCFF) quartic stretch: ``E = k2*dr^2 + k3*dr^3 + k4*dr^4``."""
    r = _in("r", diff=True)
    r0, k2, k3, k4 = _in("r0"), _in("k2"), _in("k3"), _in("k4")
    dr = add(r, r0, coefficients=(1, -1))
    dr2 = multiply(dr, dr)
    poly = add(k2, multiply(dr, add(k3, multiply(k4, dr))))
    return IndexedStencilSpec(
        name="quartic_bond",
        geometry="pair_distance",
        param_names=("r0", "k2", "k3", "k4"),
        objective_program=Program({"value": multiply(dr2, poly)}),
        grad_sign=-1,
    )


def harmonic_angle_spec() -> IndexedStencilSpec:
    """Harmonic 3-body angle bend: ``E = 0.5 * k * (theta - theta0)^2``."""
    theta, k, theta0 = _in("theta", diff=True), _in("k"), _in("theta0")
    dtheta = add(theta, theta0, coefficients=(1, -1))
    val = multiply(multiply(_c(Fraction(1, 2)), k), multiply(dtheta, dtheta))
    return IndexedStencilSpec(
        name="harmonic_angle",
        geometry="triplet_bend",
        param_names=("k", "theta0"),
        objective_program=Program({"value": val}),
        grad_sign=-1,
    )


def bond_angle_cross_spec() -> IndexedStencilSpec:
    """Class-II stretch-bend cross: ``E = (k1*(r1-r10) + k2*(r2-r20)) * (theta-theta0)``."""
    r1, r2, theta = _in("r1", diff=True), _in("r2", diff=True), _in("theta", diff=True)
    r10, r20, theta0, k1, k2 = (
        _in("r10"),
        _in("r20"),
        _in("theta0"),
        _in("k1"),
        _in("k2"),
    )
    s_rad = add(
        multiply(k1, add(r1, r10, coefficients=(1, -1))),
        multiply(k2, add(r2, r20, coefficients=(1, -1))),
    )
    dtheta = add(theta, theta0, coefficients=(1, -1))
    return IndexedStencilSpec(
        name="bond_angle_cross",
        geometry="triplet_bend",
        param_names=("r10", "r20", "theta0", "k1", "k2"),
        objective_program=Program({"value": multiply(s_rad, dtheta)}),
        grad_sign=-1,
    )


def periodic_dihedral_spec() -> IndexedStencilSpec:
    """AMBER/CHARMM periodic torsion: ``E = k * (1 + cos(n * phi - phase))``."""
    phi, k, n, phase = _in("phi", diff=True), _in("k"), _in("n"), _in("phase")
    arg = add(multiply(n, phi), phase, coefficients=(1, -1))
    val = multiply(k, add(_c(1), cos(arg)))
    return IndexedStencilSpec(
        name="periodic_dihedral",
        geometry="quad_twist",
        param_names=("k", "n", "phase"),
        objective_program=Program({"value": val}),
        grad_sign=-1,
    )


def harmonic_improper_spec() -> IndexedStencilSpec:
    """CHARMM wrapped harmonic improper: ``E = 0.5 * k * wrap(phi - psi0)^2``."""
    phi, k, psi0 = _in("phi", diff=True), _in("k"), _in("psi0")
    raw = add(phi, psi0, coefficients=(1, -1))
    dpsi = atan2(sin(raw), cos(raw))
    val = multiply(multiply(_c(Fraction(1, 2)), k), multiply(dpsi, dpsi))
    return IndexedStencilSpec(
        name="harmonic_improper",
        geometry="quad_twist",
        param_names=("k", "psi0"),
        objective_program=Program({"value": val}),
        grad_sign=-1,
    )


def pairs14_12_6_spec() -> IndexedStencilSpec:
    """Scaled 1-4 Lennard-Jones 12-6 + Coulomb: ``4*eps*((sig/r)^12 - (sig/r)^6) + qq_scale*q0*q1/r``."""
    r = _in("r", diff=True)
    sig, eps, qq_scale = _in("sig"), _in("eps"), _in("qq_scale")
    q0, q1 = _in("q_0"), _in("q_1")
    sr = divide(sig, r)
    sr2 = multiply(sr, sr)
    sr6 = multiply(multiply(sr2, sr2), sr2)
    sr12 = multiply(sr6, sr6)
    e_lj = multiply(multiply(_c(4), eps), add(sr12, sr6, coefficients=(1, -1)))
    e_coul = divide(multiply(qq_scale, multiply(q0, q1)), r)
    return IndexedStencilSpec(
        name="pairs14_12_6",
        geometry="pair_distance",
        param_names=("sig", "eps", "qq_scale"),
        vertex_attr_names=("q",),
        objective_program=Program({"value": add(e_lj, e_coul)}),
        grad_sign=-1,
    )


def pairs14_9_6_spec() -> IndexedStencilSpec:
    """Scaled 1-4 Class-II LJ 9-6 + Coulomb: ``eps*(2*(sig/r)^9 - 3*(sig/r)^6) + qq_scale*q0*q1/r``."""
    r = _in("r", diff=True)
    sig, eps, qq_scale = _in("sig"), _in("eps"), _in("qq_scale")
    q0, q1 = _in("q_0"), _in("q_1")
    sr = divide(sig, r)
    sr3 = multiply(multiply(sr, sr), sr)
    sr6 = multiply(sr3, sr3)
    sr9 = multiply(sr6, sr3)
    e_lj = multiply(eps, add(sr9, sr6, coefficients=(2, -3)))
    e_coul = divide(multiply(qq_scale, multiply(q0, q1)), r)
    return IndexedStencilSpec(
        name="pairs14_9_6",
        geometry="pair_distance",
        param_names=("sig", "eps", "qq_scale"),
        vertex_attr_names=("q",),
        objective_program=Program({"value": add(e_lj, e_coul)}),
        grad_sign=-1,
    )


def pme_excl_erf_spec() -> IndexedStencilSpec:
    """PME excluded-pair reciprocal Gaussian subtraction: ``-k_coul * q0 * q1 * erf(beta * r) / r``.

    Uses a cancellation-free 5-term Taylor series for ``beta * r < 0.15`` (e.g.
    TIP4P O-M virtual sites) so both value and symbolic AD gradient remain
    accurate to full FP32/FP64 precision with zero division by ``r^3``.
    """
    r = _in("r", diff=True)
    q0, q1 = _in("q_0"), _in("q_1")
    beta, k_coul = _in("beta"), _in("k_coul")
    qq = multiply(k_coul, multiply(q0, q1))
    br = multiply(beta, r)
    br2 = multiply(br, br)
    two_over_sqrt_pi = _c(2.0 / math.sqrt(math.pi))
    poly_e = add(
        _c(1),
        multiply(
            br2,
            add(
                _c(Fraction(-1, 3)),
                multiply(
                    br2,
                    add(
                        _c(Fraction(1, 10)),
                        multiply(
                            br2,
                            add(
                                _c(Fraction(-1, 42)),
                                multiply(br2, _c(Fraction(1, 216))),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    val_small = multiply(
        _c(-1), multiply(qq, multiply(two_over_sqrt_pi, multiply(beta, poly_e)))
    )
    val_large = multiply(_c(-1), divide(multiply(qq, erf(br)), r))
    val = where(compare("less", br, _c(0.15)), val_small, val_large)
    return IndexedStencilSpec(
        name="pme_excl_erf",
        geometry="pair_distance",
        param_names=(),
        vertex_attr_names=("q",),
        uniform_names=("beta", "k_coul"),
        objective_program=Program({"value": val}),
        grad_sign=-1,
    )


def all_bonded_stencil_specs() -> Sequence[IndexedStencilSpec]:
    """Return all 8 classical bonded & 1-4 TensorIR specs compiled into ``libgmd_core.so``."""
    return (
        harmonic_bond_spec(),
        harmonic_angle_spec(),
        periodic_dihedral_spec(),
        harmonic_improper_spec(),
        quartic_bond_spec(),
        bond_angle_cross_spec(),
        pairs14_12_6_spec(),
        pairs14_9_6_spec(),
    )


def all_pme_excl_stencil_specs() -> Sequence[IndexedStencilSpec]:
    """Return PME excluded-pair erf subtraction stencil compiled in all 3 precisions."""
    return (pme_excl_erf_spec(),)
