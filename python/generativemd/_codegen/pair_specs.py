"""Declarative TensorIR radial pair-interaction laws for GenerativeMD.

All MD-specific pairwise physics (Lennard-Jones 12-6, Class-II 9-6, dispersion
LRC vs shifted-force, PME erfc(alpha*r)/r vs DSF Coulomb, and zero-SMEM [4/4]
pole-cancelled Ewald force-tail surrogates) live here in ``generativemd`` and
are compiled by ``generative_compiler.tensor.spatial_tile_pair`` into:

- 8x8 1x1 symmetric ring-shift CUDA cluster kernels (``Tile8x8PairSpec``),
- 8x8 3x3 rigid 3-site water-water CUDA kernels (``Tile8x8Block3x3Spec``),
- 8x8 1x3 solute-water CUDA kernels (``Tile8x8Block1x3Spec``), and
- cooperative sub-warp CUDA (FP64 + SPFP) & host C++17 CSR kernels
  (``CsrPairSpec``).
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from generative_compiler.tensor.ir import (
    Node,
    add,
    constant,
    erfc,
    input_tensor,
    multiply,
    power,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.spatial_tile_pair import (
    CsrPairSpec,
    RadialLawSpec,
    SpatialPairSpec,
    Tile8x8Block1x3Spec,
    Tile8x8Block3x3Spec,
    Tile8x8PairSpec,
)
from generative_compiler.tensor.types import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

_S_DIFF = TensorSpec((), dtype="float64", role="input", differentiable=True)
_S_IN = TensorSpec((), dtype="float64", role="input")
_S_CONST = TensorSpec((), dtype="float64", role="constant")

LjForm = Literal["lj12", "lj9"]
CoulMode = Literal["pme", "dsf"]
DispMode = Literal["lrc", "sf"]


def _r_in() -> Node:
    return input_tensor("r", _S_DIFF)


def _in(name: str) -> Node:
    return input_tensor(name, _S_IN)


def _c(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction(str(val))
    return constant(frac, _S_CONST)


def _build_lj_energy(
    r: Node, *, lj_form: LjForm, disp_mode: DispMode, sf_uniform: bool = False
) -> Node:
    """Build scalar short-range dispersion/repulsion energy U_lj(r)."""
    inv_r = power(r, -1)
    inv_r2 = multiply(inv_r, inv_r)
    inv_r6 = multiply(inv_r2, multiply(inv_r2, inv_r2))
    if lj_form == "lj12":
        rep = multiply(_in("tab1"), multiply(inv_r6, inv_r6))
    else:
        inv_r3 = multiply(inv_r2, inv_r)
        rep = multiply(_in("tab1"), multiply(inv_r6, inv_r3))
    att = multiply(_in("tab0"), inv_r6)
    u = add(add(rep, att, coefficients=(1, -1)), _in("tab2"), coefficients=(1, -1))
    if disp_mode == "sf":
        dr_rc = add(r, _in("rcut"), coefficients=(1, -1))
        sf_term = multiply(dr_rc, _in("tab3"))
        if sf_uniform:
            sf_term = multiply(_in("sf_flag"), sf_term)
        u = add(u, sf_term)
    return u


def _build_lj_fast_g_over_r(*, lj_form: LjForm, disp_mode: DispMode) -> Node:
    """Build fast FP32 -(dU_lj/dr)/r expression in terms of ``inv_r``."""
    inv_r = _in("inv_r")
    inv_r2 = multiply(inv_r, inv_r)
    inv_r6 = multiply(inv_r2, multiply(inv_r2, inv_r2))
    if lj_form == "lj12":
        term = add(
            multiply(multiply(_c(12), _in("tab1")), inv_r6),
            multiply(_c(6), _in("tab0")),
            coefficients=(1, -1),
        )
        g = multiply(multiply(inv_r2, inv_r6), term)
    else:
        inv_r3 = multiply(inv_r2, inv_r)
        term = add(
            multiply(multiply(_c(9), _in("tab1")), inv_r3),
            multiply(_c(6), _in("tab0")),
            coefficients=(1, -1),
        )
        g = multiply(multiply(inv_r2, inv_r6), term)
    if disp_mode == "sf":
        g = add(g, multiply(_in("tab3"), inv_r), coefficients=(1, -1))
    return g


def _build_coul_energy(r: Node, *, coul_mode: CoulMode) -> Node:
    """Build screened electrostatic energy U_coul(r)."""
    inv_r = power(r, -1)
    screened = multiply(erfc(multiply(_in("alpha"), r)), inv_r)
    if coul_mode == "dsf":
        dr_rc = add(r, _in("rcut"), coefficients=(1, -1))
        screened = add(
            add(screened, _in("A_rc"), coefficients=(1, -1)),
            multiply(dr_rc, _in("B_rc")),
        )
    return multiply(_in("w_prod"), screened)


def _build_coul_fast_g_over_r(*, coul_mode: CoulMode) -> Node:
    """Build pole-cancelled fast FP32 -(dU_coul/dr)/r using ``rat_val``."""
    inv_r = _in("inv_r")
    inv_r3 = multiply(inv_r, multiply(inv_r, inv_r))
    core = add(inv_r3, _in("rat_val"))
    if coul_mode == "dsf":
        core = add(core, multiply(_in("B_rc"), inv_r), coefficients=(1, -1))
    return multiply(_in("w_prod"), core)


def _make_full_law(
    name: str, *, lj_form: LjForm, coul_mode: CoulMode, disp_mode: DispMode
) -> RadialLawSpec:
    """Combined short-range LJ + screened Coulomb law with fast [4/4] surrogate."""
    r = _r_in()
    u = add(
        _build_lj_energy(r, lj_form=lj_form, disp_mode=disp_mode),
        _build_coul_energy(r, coul_mode=coul_mode),
    )
    g_fast = add(
        _build_lj_fast_g_over_r(lj_form=lj_form, disp_mode=disp_mode),
        _build_coul_fast_g_over_r(coul_mode=coul_mode),
    )
    uniforms = ("rcut", "alpha", "A_rc", "B_rc")
    return RadialLawSpec(
        name=name,
        energy_program=Program({"value": u}),
        uniform_names=uniforms,
        fast_grad_program=Program({"g_over_r": g_fast}),
    )


def _make_coul_only_law(name: str, *, coul_mode: CoulMode) -> RadialLawSpec:
    """Pure screened Coulomb law (for H-O / H-H cross sites with zero LJ)."""
    r = _r_in()
    u = _build_coul_energy(r, coul_mode=coul_mode)
    g_fast = _build_coul_fast_g_over_r(coul_mode=coul_mode)
    uniforms = ("rcut", "alpha", "A_rc", "B_rc")
    return RadialLawSpec(
        name=name,
        energy_program=Program({"value": u}),
        uniform_names=uniforms,
        fast_grad_program=Program({"g_over_r": g_fast}),
    )


def _make_csr_law(name: str, *, lj_form: LjForm) -> RadialLawSpec:
    """Unified CSR law covering PME/DSF (via A_rc, B_rc) and LRC/SF (via sf_flag)."""
    r = _r_in()
    u = add(
        _build_lj_energy(r, lj_form=lj_form, disp_mode="sf", sf_uniform=True),
        _build_coul_energy(r, coul_mode="dsf"),
    )
    return RadialLawSpec(
        name=name,
        energy_program=Program({"value": u}),
        uniform_names=("rcut", "alpha", "A_rc", "B_rc", "sf_flag"),
    )


def all_spatial_pair_specs() -> Sequence[SpatialPairSpec]:
    """Return all build-time tiled (1x1, 3x3, 1x3) & CSR nonbonded kernel specs."""
    specs: list[SpatialPairSpec] = []
    splits = (1, 2, 4, 8)
    ev_modes = (0, 1, 2)

    # 1. Generic 8x8 1x1 cluster-pair SPFP kernels (LJ 12-6 & 9-6 x PME/DSF x LRC/SF)
    for lj_form in ("lj12", "lj9"):
        for coul_mode in ("pme", "dsf"):
            for disp_mode in ("lrc", "sf"):
                tag = f"{lj_form}_{coul_mode}_{disp_mode}"
                specs.append(
                    Tile8x8PairSpec(
                        name=f"nb_1x1_{tag}",
                        law=_make_full_law(
                            f"law_{tag}",
                            lj_form=lj_form,
                            coul_mode=coul_mode,
                            disp_mode=disp_mode,
                        ),
                        splits=splits,
                        ev_modes=ev_modes,
                    )
                )

    # 2. Rigid 3-site water-water (3x3) and solute-water (1x3) 8x8 SPFP kernels
    for coul_mode in ("pme", "dsf"):
        cross_law = _make_coul_only_law(f"law_coul_{coul_mode}", coul_mode=coul_mode)
        for disp_mode in ("lrc", "sf"):
            tag = f"{coul_mode}_{disp_mode}"
            anc_law = _make_full_law(
                f"law_lj12_{tag}",
                lj_form="lj12",
                coul_mode=coul_mode,
                disp_mode=disp_mode,
            )
            specs.append(
                Tile8x8Block3x3Spec(
                    name=f"nb_3x3_{tag}",
                    anchor_law=anc_law,
                    cross_law=cross_law,
                    splits=splits,
                    ev_modes=ev_modes,
                )
            )
            specs.append(
                Tile8x8Block1x3Spec(
                    name=f"nb_1x3_{tag}",
                    anchor_law=anc_law,
                    cross_law=cross_law,
                    splits=splits,
                    ev_modes=ev_modes,
                )
            )

    # 3. CSR bulk nonbonded kernels (CUDA FP64 + SPFP + host C++17 FP64)
    for lj_form in ("lj12", "lj9"):
        specs.append(
            CsrPairSpec(
                name=f"nb_csr_{lj_form}",
                law=_make_csr_law(f"law_csr_{lj_form}", lj_form=lj_form),
                sub_warp=8,
                precisions=("fp64", "fp32_accum_fp64"),
            )
        )

    return tuple(specs)
