"""Declarative TensorIR stage definitions for GenerativeMD per-atom integrators.

All MD-specific equations (Velocity Verlet, Langevin Ornstein-Uhlenbeck,
kinetic energy / kinetic stress tensor reductions, velocity scaling, affine
cell scaling, and deferred FP32 force-buffer merges) live here in
``generativemd`` and are fused by ``generative_compiler.tensor.fused_loop``
into single-pass CUDA and C++17 kernels.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

from generative_compiler.tensor.fused_loop import (
    BufferBinding,
    CounterRngSpec,
    FusedLoopSpec,
    LoopStageSpec,
    ReductionSpec,
    ScalarBinding,
    fuse_loop_stages,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    constant,
    input_tensor,
    multiply,
    power,
    sqrt,
)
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


def _stage_merge_two_f32() -> LoopStageSpec:
    """Merge two deferred FP32 force accumulators into FP64 ``f``."""
    outs = {
        f"f_{c}": add(add(_in(f"f_{c}"), _in(f"f_a_{c}")), _in(f"f_b_{c}"))
        for c in range(3)
    }
    return LoopStageSpec(
        name="merge_two_f32",
        program=Program(outs),
        buffers=(
            BufferBinding("f_a", dtype="float32", components=3, access="readonly"),
            BufferBinding("f_b", dtype="float32", components=3, access="readonly"),
            BufferBinding("f", dtype="float64", components=3, access="readwrite"),
        ),
    )


def _stage_verlet_half2() -> LoopStageSpec:
    """Velocity-Verlet second half-step: ``v += (half_dt_ftm2v * inv_mass) * f``."""
    dtfm = multiply(_in("half_dt_ftm2v"), _in("inv_mass"))
    outs = {
        f"v_{c}": add(_in(f"v_{c}"), multiply(dtfm, _in(f"f_{c}"))) for c in range(3)
    }
    return LoopStageSpec(
        name="verlet_half2",
        program=Program(outs),
        buffers=(
            BufferBinding(
                "inv_mass",
                dtype="float64",
                components=1,
                access="readonly",
                use_ldg=True,
            ),
            BufferBinding("f", dtype="float64", components=3, access="readonly"),
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(ScalarBinding("half_dt_ftm2v", dtype="float64"),),
    )


def _stage_langevin_ou(*, fast_fp32: bool = True) -> LoopStageSpec:
    """Ornstein-Uhlenbeck Langevin velocity kick driven by stateless counter PRNG."""
    sigma = multiply(_in("c2_base"), power(_in("inv_mass"), Fraction(1, 2)))
    outs = {
        f"v_{c}": add(
            multiply(_in("c1"), _in(f"v_{c}")), multiply(sigma, _in(f"rng_g{c}"))
        )
        for c in range(3)
    }
    return LoopStageSpec(
        name="langevin_ou",
        program=Program(outs),
        buffers=(
            BufferBinding(
                "inv_mass",
                dtype="float64",
                components=1,
                access="readonly",
                use_ldg=True,
            ),
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(
            ScalarBinding("c1", dtype="float64"),
            ScalarBinding("c2_base", dtype="float64"),
        ),
        rng=CounterRngSpec(
            seed_scalar="rng_seed",
            counter_ptr="d_rng_step",
            num_normals=3,
            fast_fp32=fast_fp32,
        ),
    )


def _stage_kinetic_energy() -> LoopStageSpec:
    """Scalar kinetic energy reduction: ``sum_i 0.5 * k_mvv2e * m_i * |v_i|^2``."""
    v0, v1, v2 = _in("v_0"), _in("v_1"), _in("v_2")
    v2_norm = add(add(multiply(v0, v0), multiply(v1, v1)), multiply(v2, v2))
    ke_i = multiply(
        multiply(_c(Fraction(1, 2)), multiply(_in("k_mvv2e"), _in("mass"))), v2_norm
    )
    return LoopStageSpec(
        name="kinetic_energy",
        program=Program({"ke_i": ke_i}),
        buffers=(
            BufferBinding("mass", dtype="float64", components=1, access="readonly"),
            BufferBinding("v", dtype="float64", components=3, access="readonly"),
        ),
        scalars=(ScalarBinding("k_mvv2e", dtype="float64"),),
        reductions=(ReductionSpec("d_ke_out", kind="sum", input_vars=("ke_i",)),),
    )


def _stage_kinetic_tensor6() -> LoopStageSpec:
    """6-component kinetic tensor: ``sum_i k_mvv2e * m_i * (v_a * v_b)``."""
    ms = multiply(_in("k_mvv2e"), _in("mass"))
    v0, v1, v2 = _in("v_0"), _in("v_1"), _in("v_2")
    return LoopStageSpec(
        name="kinetic_tensor6",
        program=Program(
            {
                "k0": multiply(ms, multiply(v0, v0)),
                "k1": multiply(ms, multiply(v1, v1)),
                "k2": multiply(ms, multiply(v2, v2)),
                "k3": multiply(ms, multiply(v0, v1)),
                "k4": multiply(ms, multiply(v0, v2)),
                "k5": multiply(ms, multiply(v1, v2)),
            }
        ),
        buffers=(
            BufferBinding("mass", dtype="float64", components=1, access="readonly"),
            BufferBinding("v", dtype="float64", components=3, access="readonly"),
        ),
        scalars=(ScalarBinding("k_mvv2e", dtype="float64"),),
        reductions=(
            ReductionSpec(
                "d_ke6_out",
                kind="sum",
                input_vars=("k0", "k1", "k2", "k3", "k4", "k5"),
            ),
        ),
    )


def _spec_verlet_half1() -> FusedLoopSpec:
    """Velocity-Verlet first half-step + optional ``x_prev`` save + skin check + ``d_ke_zero``."""
    dtfm = multiply(_in("half_dt_ftm2v"), _in("inv_mass"))
    outs: dict[str, Node] = {}
    d2_terms: list[Node] = []
    for c in range(3):
        x0 = _in(f"x_{c}")
        v_new = add(_in(f"v_{c}"), multiply(dtfm, _in(f"f_{c}")))
        x_new = add(x0, multiply(_in("dt_ps"), v_new))
        dx = add(x_new, _in(f"x_hold_{c}"), coefficients=(1, -1))
        d2_terms.append(multiply(dx, dx))
        outs[f"x_prev_{c}"] = x0
        outs[f"v_{c}"] = v_new
        outs[f"x_{c}"] = x_new
    d2 = add(add(d2_terms[0], d2_terms[1]), d2_terms[2])
    outs["skin_exceeded"] = add(d2, _in("half_skin_sq"), coefficients=(1, -1))
    stage = LoopStageSpec(
        name="verlet_half1",
        program=Program(outs),
        buffers=(
            BufferBinding("inv_mass", dtype="float64", components=1, access="readonly"),
            BufferBinding("f", dtype="float64", components=3, access="readonly"),
            BufferBinding(
                "x_hold",
                dtype="float64",
                components=3,
                access="readonly",
                optional=True,
            ),
            BufferBinding("x", dtype="float64", components=3, access="readwrite"),
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
            BufferBinding(
                "x_prev",
                dtype="float64",
                components=3,
                access="writeonly",
                optional=True,
            ),
        ),
        scalars=(
            ScalarBinding("dt_ps", dtype="float64"),
            ScalarBinding("half_dt_ftm2v", dtype="float64"),
            ScalarBinding("half_skin_sq", dtype="float64", device_override=True),
        ),
        reductions=(
            ReductionSpec(
                "d_need_rebuild", kind="flag_nonzero", input_vars=("skin_exceeded",)
            ),
        ),
        zero_on_tid0=("d_ke_zero",),
    )
    return fuse_loop_stages("verlet_half1", (stage,))


def _spec_scale_velocities() -> FusedLoopSpec:
    """Uniform velocity scaling ``v *= alpha`` with optional device ``d_alpha`` override."""
    outs = {f"v_{c}": multiply(_in("alpha"), _in(f"v_{c}")) for c in range(3)}
    stage = LoopStageSpec(
        name="scale_velocities",
        program=Program(outs),
        buffers=(
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(ScalarBinding("alpha", dtype="float64", device_override=True),),
    )
    return fuse_loop_stages("scale_velocities", (stage,))


def _spec_affine_scale_cell() -> FusedLoopSpec:
    """Upper-triangular C-rescale barostat position & inverse-transpose velocity scaling."""
    rx = add(_in("x_0"), _in("lox"), coefficients=(1, -1))
    ry = add(_in("x_1"), _in("loy"), coefficients=(1, -1))
    rz = add(_in("x_2"), _in("loz"), coefficients=(1, -1))
    xn = add(
        _in("lox"),
        add(
            add(multiply(_in("m00"), rx), multiply(_in("m01"), ry)),
            multiply(_in("m02"), rz),
        ),
    )
    yn = add(_in("loy"), add(multiply(_in("m11"), ry), multiply(_in("m12"), rz)))
    zn = add(_in("loz"), multiply(_in("m22"), rz))

    vx, vy, vz = _in("v_0"), _in("v_1"), _in("v_2")
    vxn = multiply(_in("im00"), vx)
    vyn = add(multiply(_in("im10"), vx), multiply(_in("im11"), vy))
    vzn = add(
        add(multiply(_in("im20"), vx), multiply(_in("im21"), vy)),
        multiply(_in("im22"), vz),
    )
    stage = LoopStageSpec(
        name="affine_scale_cell",
        program=Program(
            {"x_0": xn, "x_1": yn, "x_2": zn, "v_0": vxn, "v_1": vyn, "v_2": vzn}
        ),
        buffers=(
            BufferBinding("x", dtype="float64", components=3, access="readwrite"),
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(
            ScalarBinding("lox"),
            ScalarBinding("loy"),
            ScalarBinding("loz"),
            ScalarBinding("m00"),
            ScalarBinding("m11"),
            ScalarBinding("m22"),
            ScalarBinding("m01"),
            ScalarBinding("m02"),
            ScalarBinding("m12"),
            ScalarBinding("im00"),
            ScalarBinding("im11"),
            ScalarBinding("im22"),
            ScalarBinding("im10"),
            ScalarBinding("im20"),
            ScalarBinding("im21"),
        ),
    )
    return fuse_loop_stages("affine_scale_cell", (stage,))


def _spec_fire_metrics() -> FusedLoopSpec:
    """FIRE minimizer metrics: ``P = sum(v.f)``, ``v2 = sum(|v|^2)``, ``f2 = sum(|f|^2)``, ``fmax = max(|f_i|)``."""
    v0, v1, v2 = _in("v_0"), _in("v_1"), _in("v_2")
    f0, f1, f2 = _in("f_0"), _in("f_1"), _in("f_2")
    p_i = add(add(multiply(v0, f0), multiply(v1, f1)), multiply(v2, f2))
    v2_i = add(add(multiply(v0, v0), multiply(v1, v1)), multiply(v2, v2))
    f2_i = add(add(multiply(f0, f0), multiply(f1, f1)), multiply(f2, f2))
    fmax_i = sqrt(f2_i)
    stage = LoopStageSpec(
        name="fire_metrics",
        program=Program({"p_i": p_i, "v2_i": v2_i, "f2_i": f2_i, "fmax_i": fmax_i}),
        buffers=(
            BufferBinding("v", dtype="float64", components=3, access="readonly"),
            BufferBinding("f", dtype="float64", components=3, access="readonly"),
        ),
        reductions=(
            ReductionSpec("d_p_out", kind="sum", input_vars=("p_i",)),
            ReductionSpec("d_v2_out", kind="sum", input_vars=("v2_i",)),
            ReductionSpec("d_f2_out", kind="sum", input_vars=("f2_i",)),
            ReductionSpec("d_fmax_out", kind="max_pos", input_vars=("fmax_i",)),
        ),
    )
    return fuse_loop_stages("fire_metrics", (stage,))


def _spec_fire_kick_unit_mass() -> FusedLoopSpec:
    """FIRE unit-mass half-kick: ``v += half_dt_accel * f``."""
    outs = {
        f"v_{c}": add(_in(f"v_{c}"), multiply(_in("half_dt_accel"), _in(f"f_{c}")))
        for c in range(3)
    }
    stage = LoopStageSpec(
        name="fire_kick_unit_mass",
        program=Program(outs),
        buffers=(
            BufferBinding("f", dtype="float64", components=3, access="readonly"),
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(ScalarBinding("half_dt_accel", dtype="float64"),),
    )
    return fuse_loop_stages("fire_kick_unit_mass", (stage,))


def _spec_scale_add_forces() -> FusedLoopSpec:
    """Accumulate scaled force array: ``dst_f += scale * src_f``."""
    outs = {
        f"dst_f_{c}": add(
            _in(f"dst_f_{c}"), multiply(_in("scale"), _in(f"src_f_{c}"))
        )
        for c in range(3)
    }
    stage = LoopStageSpec(
        name="scale_add_forces",
        program=Program(outs),
        buffers=(
            BufferBinding("src_f", dtype="float64", components=3, access="readonly"),
            BufferBinding("dst_f", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(ScalarBinding("scale", dtype="float64"),),
    )
    return fuse_loop_stages("scale_add_forces", (stage,))


def all_integrator_loop_specs() -> Sequence[FusedLoopSpec]:
    """Return all fused MD integrator/thermostat/barostat/kinetic/FIRE loop specs."""
    return (
        _spec_verlet_half1(),
        fuse_loop_stages("verlet_half2", (_stage_verlet_half2(),)),
        fuse_loop_stages(
            "verlet_half2_merge_two_f32",
            (_stage_merge_two_f32(), _stage_verlet_half2()),
        ),
        fuse_loop_stages(
            "verlet_half2_langevin_dev",
            (_stage_verlet_half2(), _stage_langevin_ou(fast_fp32=True)),
        ),
        # NEW 3-stage fusion: deferred SPFP PME force merge + Verlet half2 + Langevin OU!
        fuse_loop_stages(
            "verlet_half2_merge_two_f32_langevin_dev",
            (
                _stage_merge_two_f32(),
                _stage_verlet_half2(),
                _stage_langevin_ou(fast_fp32=True),
            ),
        ),
        # NEW 2/3-stage fusions: [deferred force merge +] Verlet half2 + kinetic energy!
        fuse_loop_stages(
            "verlet_half2_ke",
            (_stage_verlet_half2(), _stage_kinetic_energy()),
        ),
        fuse_loop_stages(
            "verlet_half2_merge_two_f32_ke",
            (_stage_merge_two_f32(), _stage_verlet_half2(), _stage_kinetic_energy()),
        ),
        fuse_loop_stages("kinetic_energy", (_stage_kinetic_energy(),)),
        fuse_loop_stages("kinetic_tensor6", (_stage_kinetic_tensor6(),)),
        fuse_loop_stages("langevin", (_stage_langevin_ou(fast_fp32=False),)),
        _spec_scale_velocities(),
        _spec_affine_scale_cell(),
        _spec_fire_metrics(),
        _spec_fire_kick_unit_mass(),
        _spec_scale_add_forces(),
    )
