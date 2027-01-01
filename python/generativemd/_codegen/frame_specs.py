"""Declarative TensorIR specs for GenerativeMD virtual sites and 2D CMAP splines.

All MD-specific reconstruction geometry (2-body colinear, 3-body DMFF unit-bisector,
3-body TIP4P/OPC affine M-site) and 2D backbone spline naming live here in
``generativemd`` and are compiled by pure-mathematical ``generative_compiler.tensor``
modules (``frame_pullback`` and ``periodic_spline_2d``) at CMake build time.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

from generative_compiler.tensor.frame_pullback import (
    FrameModeSpec,
    FramePullbackSpec,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    compare,
    constant,
    input_tensor,
    multiply,
    power,
    sqrt,
    where,
)
from generative_compiler.tensor.periodic_spline_2d import TwistSpline2DSpec
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

_S_IN = TensorSpec((), dtype="float64", role="input")
_S_CONST = TensorSpec((), dtype="float64", role="constant")


def _in(name: str) -> Node:
    return input_tensor(name, _S_IN)


def _c(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction(str(val))
    return constant(frac, _S_CONST)


def _safe_inv_norm(x: Node, y: Node, z: Node) -> Node:
    r2 = add(add(multiply(x, x), multiply(y, y)), multiply(z, z))
    eps = _c(Fraction(1, 10**30))
    r2_safe = where(compare("greater", r2, eps), r2, eps)
    return power(sqrt(r2_safe), -1)


def all_frame_pullback_specs() -> Sequence[FramePullbackSpec]:
    """Return virtual-site placement and exact symbolic-AD force pullback specs."""
    neg1 = _c(-1)
    u1x, u1y, u1z = _in("u1_x"), _in("u1_y"), _in("u1_z")
    u2x, u2y, u2z = _in("u2_x"), _in("u2_y"), _in("u2_z")
    w1, w2 = _in("w1"), _in("w2")

    # Mode 1: 2-body colinear along (r_p0 - r_p1) at fixed distance w1
    ux, uy, uz = multiply(neg1, u1x), multiply(neg1, u1y), multiply(neg1, u1z)
    s1 = multiply(w1, _safe_inv_norm(ux, uy, uz))
    mode_colinear = FrameModeSpec(
        mode_id=1,
        name="colinear_2",
        num_parents=2,
        offset_program=Program(
            {"dx": multiply(s1, ux), "dy": multiply(s1, uy), "dz": multiply(s1, uz)}
        ),
        affine_covariant=False,
    )

    # Mode 2: 3-body unit-bisector along norm(norm(p0-p1) + norm(p0-p2)) at distance w1
    ir1 = _safe_inv_norm(u1x, u1y, u1z)
    ir2 = _safe_inv_norm(u2x, u2y, u2z)
    bx = multiply(neg1, add(multiply(u1x, ir1), multiply(u2x, ir2)))
    by = multiply(neg1, add(multiply(u1y, ir1), multiply(u2y, ir2)))
    bz = multiply(neg1, add(multiply(u1z, ir1), multiply(u2z, ir2)))
    s2 = multiply(w1, _safe_inv_norm(bx, by, bz))
    mode_bisector = FrameModeSpec(
        mode_id=2,
        name="bisector_3",
        num_parents=3,
        offset_program=Program(
            {"dx": multiply(s2, bx), "dy": multiply(s2, by), "dz": multiply(s2, bz)}
        ),
        affine_covariant=False,
    )

    # Mode 3 (default): 3-body affine linear site (TIP4P / OPC M-site)
    mode_affine = FrameModeSpec(
        mode_id=3,
        name="affine_3",
        num_parents=3,
        offset_program=Program(
            {
                "dx": add(multiply(w1, u1x), multiply(w2, u2x)),
                "dy": add(multiply(w1, u1y), multiply(w2, u2y)),
                "dz": add(multiply(w1, u1z), multiply(w2, u2z)),
            }
        ),
        affine_covariant=True,
        is_default=True,
    )

    return (
        FramePullbackSpec(
            name="virtual_sites",
            modes=(mode_colinear, mode_bisector, mode_affine),
            block_threads=128,
        ),
    )


def all_periodic_spline_2d_specs() -> Sequence[TwistSpline2DSpec]:
    """Return 2D periodic bicubic Catmull-Rom torsion-torsion CMAP spline specs."""
    return (TwistSpline2DSpec(name="cmap_spline", block_threads=128),)
