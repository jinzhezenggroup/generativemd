"""Declarative TensorIR definitions for GenerativeMD classical bonded force fields.

All chemistry-specific functional forms live here in ``generativemd`` and are
lowered by ``generative_compiler.tensor.indexed_kernel`` via symbolic reverse-mode
AD, dead-zero branch pruning, CSE, FMA contraction, Sethi-Ullman register
scheduling, and CUDA hardware ``sincos``/``sincosf`` fusion.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

from generative_compiler.tensor.indexed_kernel import IndexedStencilSpec
from generative_compiler.tensor.ir import (
    Node,
    add,
    atan2,
    constant,
    cos,
    input_tensor,
    multiply,
    sin,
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
    frac = val if isinstance(val, Fraction) else Fraction(str(val))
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


def all_bonded_stencil_specs() -> Sequence[IndexedStencilSpec]:
    """Return all 6 classical bonded TensorIR specs compiled into ``libgmd_core.so``."""
    return (
        harmonic_bond_spec(),
        harmonic_angle_spec(),
        periodic_dihedral_spec(),
        harmonic_improper_spec(),
        quartic_bond_spec(),
        bond_angle_cross_spec(),
    )
