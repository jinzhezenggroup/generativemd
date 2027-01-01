"""Pass 1: Singularity-Cancelling Hardware-Aware Surrogate Lowering.

Automatically decomposes radial physical kernels with an origin pole of the form

    F(r) = c0 / r^p + Psi(r^2)

(e.g., Ewald direct-space force factor ``g(alpha*r) / r^3 = 1/r^3 - alpha^3 * Phi(alpha^2 * r^2)``,
screened Yukawa ``exp(-kappa*r) * (1 + kappa*r) / r^3``, or screened charge-dipole
interactions) into:

1. The exact analytic singular pole ``c0 * (inv_r)^p`` evaluated from the single
   ``rsqrtf(r2)`` already computed for pair distances; and
2. A smooth singularity-cancelled residual ``Psi(s)`` in ``s = r^2`` (or ``r`` when
   a non-analytic cusp at ``r = 0`` cannot be bounded away by ``r_min > 0``).

A GPU microarchitecture cost model (:func:`select_surrogate_strategy`) then selects
between:
- ``"r2_smem_hermite"``: ``r^2``-indexed SMEM C^1 cubic Hermite table (zero
  ``r = r2 * inv_r``, zero ``__expf``, zero ``__frcp_rn``, ILP-overlapped with
  ``rsqrtf(r2)``, keeps register pressure low for 100% SM occupancy);
- ``"r2_rational_reg"``: zero-SMEM pole-free minimax rational ``P(s) / Q(s)`` in
  ``s = r^2`` (chosen when SMEM budget is tight or occupancy would drop);
- ``"r_smem_hermite"``: ``r``-indexed SMEM C^1 cubic Hermite fallback when ``Psi``
  is non-analytic in ``r^2`` at ``r_min == 0``.

Both a TensorIR :class:`~generative_compiler.tensor.program.Program` (using
``cubic_spline_1d`` on ``r^2``) and a drop-in CUDA ``__device__`` evaluator are
emitted with certified target-dtype error bounds.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    cubic_spline_1d,
    divide,
    input_tensor,
    multiply,
    reduce_sum,
    sqrt,
)

from .optimizations import (
    CertifiedHermiteTable,
    CertifiedRationalApprox,
    fit_certified_hermite_1d_table,
    fit_certified_rational_1d,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from generative_compiler.tensor.ir import Node

SurrogateStrategy = typing.Literal[
    "r2_smem_hermite", "r2_rational_reg", "r_smem_hermite"
]


@dataclass(frozen=True)
class SingularityAnalysis:
    """Result of Laurent pole extraction and ``r^2``-smoothness certification."""

    pole_order: int
    pole_coeff: float
    r_min: float
    r_max: float
    s_min: float
    s_max: float
    is_r2_smooth: bool
    estimated_r2_curvature_ratio: float


@dataclass(frozen=True)
class SurrogateStrategyDecision:
    """Hardware-aware lowering strategy selected by the GPU microarchitecture model."""

    strategy: SurrogateStrategy
    target_arch: str
    predicted_occupancy: float
    smem_bytes: int
    reg_delta: int
    extra_sfu_ops: int
    rationale: str


@dataclass(frozen=True)
class CertifiedSingularitySurrogate:
    """Complete certified surrogate lowering artifact (TensorIR + CUDA emitter)."""

    analysis: SingularityAnalysis
    decision: SurrogateStrategyDecision
    dtype: str
    max_reconstructed_error: float
    error_metric: str
    hermite_table: CertifiedHermiteTable | None = None
    rational_approx: CertifiedRationalApprox | None = None

    def evaluate_numpy(self, r: np.ndarray) -> np.ndarray:
        """Evaluate the lowered surrogate in target storage precision on distances ``r``."""
        r_arr = np.asarray(r, dtype=np.float64)
        np_dt = np.dtype(self.dtype)
        r2 = (r_arr * r_arr).astype(np_dt)
        inv_r = (np_dt.type(1.0) / np.sqrt(np.maximum(r2, np_dt.type(1e-30)))).astype(
            np_dt
        )
        pole = np.zeros_like(inv_r, dtype=np_dt)
        if self.analysis.pole_order > 0 and self.analysis.pole_coeff != 0.0:
            pole = np_dt.type(self.analysis.pole_coeff) * (
                inv_r**self.analysis.pole_order
            )

        if self.decision.strategy in ("r2_smem_hermite", "r_smem_hermite"):
            assert self.hermite_table is not None
            tab = self.hermite_table
            coord = (
                r2
                if self.decision.strategy == "r2_smem_hermite"
                else r_arr.astype(np_dt)
            )
            n_int = tab.coeffs.shape[0]
            u = np.clip(
                (coord - np_dt.type(tab.x_min)) * np_dt.type(tab.inv_step),
                np_dt.type(0.0),
                np_dt.type(float(n_int)),
            )
            idx = np.clip(np.floor(u).astype(np.int64), 0, n_int - 1)
            dt = (u - idx.astype(np_dt)).astype(np_dt)
            c = tab.coeffs[idx]
            corr = c[:, 0] + dt * (c[:, 1] + dt * (c[:, 2] + dt * c[:, 3]))
            return (pole + corr).astype(np.float64)

        assert self.rational_approx is not None
        rat = self.rational_approx
        pv = np.zeros_like(r2, dtype=np_dt)
        for c in rat.p_coeffs[::-1]:
            pv = pv * r2 + c
        qv = np.zeros_like(r2, dtype=np_dt)
        if len(rat.q_coeffs) > 0:
            for c in rat.q_coeffs[::-1]:
                qv = qv * r2 + c
            qv = qv * r2 + np_dt.type(1.0)
        else:
            qv = np.ones_like(r2, dtype=np_dt)
        corr = (pv / qv).astype(np_dt)
        return (pole + corr).astype(np.float64)

    def emit_cuda_device_fn(self, fn_name: str = "eval_surrogate_fp32") -> str:
        """Emit a drop-in CUDA ``__device__ __forceinline__`` function for this surrogate."""
        p = self.analysis.pole_order
        c0 = self.analysis.pole_coeff

        def _pole_expr() -> str:
            if p == 0 or c0 == 0.0:
                return "0.0f"
            if p == 1:
                base = "inv_r"
            elif p == 2:
                base = "inv_r2"
            elif p == 3:
                base = "(inv_r * inv_r2)"
            elif p == 4:
                base = "(inv_r2 * inv_r2)"
            elif p == 5:
                base = "(inv_r2 * inv_r2 * inv_r)"
            elif p == 6:
                base = "(inv_r2 * inv_r2 * inv_r2)"
            else:
                base = f"powf(inv_r, {float(p):.1f}f)"
            return base if abs(c0 - 1.0) <= 1e-12 else f"({c0:.9e}f * {base})"

        pole_str = _pole_expr()
        if self.decision.strategy == "r2_smem_hermite":
            assert self.hermite_table is not None
            n_int = self.hermite_table.coeffs.shape[0]
            x_min = self.hermite_table.x_min
            offset_expr = f"(r2 - {x_min:.9e}f)" if abs(x_min) > 1e-12 else "r2"
            return (
                f"// Singularity-cancelled r^2-indexed SMEM C^1 Hermite surrogate "
                f"(pole={c0:.6g}/r^{p}, N={n_int}, max_err={self.max_reconstructed_error:.3e})\n"
                f"__device__ __forceinline__ float {fn_name}(\n"
                f"    const float4* __restrict__ s_tab, float r2, float inv_r, float inv_r2, float inv_dr2) {{\n"
                f"  const float rf = fminf(fmaxf({offset_expr} * inv_dr2, 0.0f), {float(n_int):.1f}f);\n"
                f"  const int idx = min({n_int - 1}, static_cast<int>(rf));\n"
                f"  const float dt = rf - static_cast<float>(idx);\n"
                f"  const float4 c = s_tab[idx];\n"
                f"  const float corr = fmaf(dt, fmaf(dt, fmaf(dt, c.w, c.z), c.y), c.x);\n"
                f"  return {pole_str} + corr;\n"
                f"}}\n"
            )

        if self.decision.strategy == "r_smem_hermite":
            assert self.hermite_table is not None
            n_int = self.hermite_table.coeffs.shape[0]
            x_min = self.hermite_table.x_min
            offset_expr = f"(r - {x_min:.9e}f)" if abs(x_min) > 1e-12 else "r"
            return (
                f"// Singularity-cancelled r-indexed SMEM C^1 Hermite surrogate "
                f"(pole={c0:.6g}/r^{p}, N={n_int}, max_err={self.max_reconstructed_error:.3e})\n"
                f"__device__ __forceinline__ float {fn_name}(\n"
                f"    const float4* __restrict__ s_tab, float r2, float inv_r, float inv_r2, float inv_dr) {{\n"
                f"  const float r = r2 * inv_r;\n"
                f"  const float rf = fminf(fmaxf({offset_expr} * inv_dr, 0.0f), {float(n_int):.1f}f);\n"
                f"  const int idx = min({n_int - 1}, static_cast<int>(rf));\n"
                f"  const float dt = rf - static_cast<float>(idx);\n"
                f"  const float4 c = s_tab[idx];\n"
                f"  const float corr = fmaf(dt, fmaf(dt, fmaf(dt, c.w, c.z), c.y), c.x);\n"
                f"  return {pole_str} + corr;\n"
                f"}}\n"
            )

        assert self.rational_approx is not None
        rat = self.rational_approx

        def _horner(coeffs: np.ndarray, var: str, add_one: bool = False) -> str:
            if len(coeffs) == 0:
                return "1.0f" if add_one else "0.0f"
            expr = f"{float(coeffs[-1]):.9e}f"
            for val in coeffs[-2::-1]:
                expr = f"fmaf({var}, {expr}, {float(val):.9e}f)"
            if add_one:
                expr = f"fmaf({var}, {expr}, 1.0f)"
            return expr

        p_expr = _horner(rat.p_coeffs, "r2", add_one=False)
        q_expr = _horner(rat.q_coeffs, "r2", add_one=True)
        return (
            f"// Zero-SMEM singularity-cancelled rational P(r^2)/Q(r^2) surrogate "
            f"(pole={c0:.6g}/r^{p}, max_err={self.max_reconstructed_error:.3e})\n"
            f"__device__ __forceinline__ float {fn_name}(\n"
            f"    float r2, float inv_r, float inv_r2) {{\n"
            f"  const float p = {p_expr};\n"
            f"  const float q = {q_expr};\n"
            f"  const float corr = p * __frcp_rn(q);\n"
            f"  return {pole_str} + corr;\n"
            f"}}\n"
        )

    def emit_cuda_rational_struct_and_eval(
        self,
        struct_name: str = "RationalSurrogate",
        fn_name: str = "eval_surrogate_rat_fp32",
    ) -> str:
        """Emit a zero-SMEM normalized-domain ``t = r^2 / s_max`` struct and CUDA evaluator.

        Normalizing ``r^2`` to ``t in [0, 1]`` keeps Horner coefficients ``O(1)`` in FP32
        (avoiding subnormal/overflow loss on high-degree powers of ``r^2``) and uses
        ``__fdividef(num, den)`` for minimal register pressure and zero SMEM bank conflicts.
        """
        if self.rational_approx is None:
            raise ValueError(
                "emit_cuda_rational_struct_and_eval requires strategy='r2_rational_reg'"
            )
        rat = self.rational_approx
        s_scale = max(abs(float(rat.x_min)), abs(float(rat.x_max)), 1.0)
        inv_s_scale = 1.0 / s_scale
        p_norm = np.array(
            [float(rat.p_coeffs[k]) * (s_scale**k) for k in range(len(rat.p_coeffs))],
            dtype=np.float32,
        )
        q_norm = np.array(
            [
                float(rat.q_coeffs[j]) * (s_scale ** (j + 1))
                for j in range(len(rat.q_coeffs))
            ],
            dtype=np.float32,
        )
        deg_p = len(p_norm) - 1
        deg_q = len(q_norm)
        p_fields = ", ".join(f"p{k}" for k in range(deg_p + 1))
        q_fields = ", ".join(f"q{j + 1}" for j in range(deg_q))
        p_init = ", ".join(f"{float(v):.9e}f" for v in p_norm)
        q_init = ", ".join(f"{float(v):.9e}f" for v in q_norm)

        p_horner = f"c.p{deg_p}"
        for k in range(deg_p - 1, -1, -1):
            p_horner = f"fmaf(t, {p_horner}, c.p{k})"
        if deg_q > 0:
            q_horner = f"c.q{deg_q}"
            for j in range(deg_q - 1, 0, -1):
                q_horner = f"fmaf(t, {q_horner}, c.q{j})"
            q_horner = f"fmaf(t, {q_horner}, 1.0f)"
        else:
            q_horner = "1.0f"

        pole_str = "0.0f"
        p = self.analysis.pole_order
        c0 = self.analysis.pole_coeff
        if p > 0 and c0 != 0.0:
            if p == 1:
                base = "inv_r"
            elif p == 2:
                base = "inv_r2"
            elif p == 3:
                base = "(inv_r * inv_r2)"
            elif p == 4:
                base = "(inv_r2 * inv_r2)"
            else:
                base = f"powf(inv_r, {float(p):.1f}f)"
            pole_str = base if abs(c0 - 1.0) <= 1e-12 else f"({c0:.9e}f * {base})"

        q_decl = f"  float {q_fields};\n" if deg_q > 0 else ""
        q_init_line = f"      {q_init},\n" if deg_q > 0 else ""
        return (
            f"// Zero-SMEM normalized-domain [{deg_p}/{deg_q}] minimax rational surrogate "
            f"(pole={c0:.6g}/r^{p}, max_err={self.max_reconstructed_error:.3e})\n"
            f"struct {struct_name} {{\n"
            f"  float inv_s_scale;\n"
            f"  float {p_fields};\n"
            f"{q_decl}"
            f"}};\n"
            f"static inline {struct_name} make_default_{struct_name}() {{\n"
            f"  return {struct_name}{{\n"
            f"      {inv_s_scale:.9e}f,\n"
            f"      {p_init},\n"
            f"{q_init_line}"
            f"  }};\n"
            f"}}\n"
            f"__device__ __forceinline__ float {fn_name}(\n"
            f"    const {struct_name}& c, float r2, float inv_r, float inv_r2) {{\n"
            f"  const float t = r2 * c.inv_s_scale;\n"
            f"  const float num = {p_horner};\n"
            f"  const float den = {q_horner};\n"
            f"  const float corr = __fdividef(num, den);\n"
            f"  return {pole_str} + corr;\n"
            f"}}\n"
        )

    def build_tensorir_program(
        self,
        *,
        n_edges: int = 16,
        coeffs_input_name: str = "surrogate_coeffs",
    ) -> tuple[Program, dict[str, np.ndarray]]:
        """Build an executable TensorIR ``Program`` implementing this surrogate on ``edge_vec (E, 3)``.

        Returns ``(program, weight_feeds)`` ready for TensorIR execution, AD, or
        ``compile_dynamic_program``.
        """
        e_idx = Index("e", IndexSpace("edges", "matrix", n_edges))
        d_idx = Index("d", IndexSpace("xyz", "matrix", 3))
        edge_vec = input_tensor(
            "edge_vec",
            TensorSpec(
                (e_idx, d_idx), dtype=self.dtype, role="parameter", differentiable=True
            ),
        )

        def _const_e(val: float) -> Node:
            # Use exact binary Fraction(float(val)) so tiny rational coefficients
            # (e.g. ~1e-13) and guard epsilons (1e-24) are never truncated to 0.
            c0 = constant(
                (Fraction(float(val)),),
                TensorSpec((), dtype=self.dtype, role="constant"),
            )
            return broadcast(c0, (e_idx,), axes=())

        def _inv_r_pow(inv_r_node: Node, order: int) -> Node:
            acc = inv_r_node
            for _ in range(order - 1):
                acc = multiply(acc, inv_r_node)
            return acc

        r2 = reduce_sum(multiply(edge_vec, edge_vec), axes=(1,))
        r_safe = sqrt(add(r2, _const_e(1e-24)))
        inv_r = divide(_const_e(1.0), r_safe)

        if self.hermite_table is None:
            assert self.rational_approx is not None
            rat = self.rational_approx
            pv = _const_e(float(rat.p_coeffs[-1]))
            for c in rat.p_coeffs[-2::-1]:
                pv = add(multiply(pv, r2), _const_e(float(c)))
            if len(rat.q_coeffs) > 0:
                qv = _const_e(float(rat.q_coeffs[-1]))
                for c in rat.q_coeffs[-2::-1]:
                    qv = add(multiply(qv, r2), _const_e(float(c)))
                qv = add(multiply(qv, r2), _const_e(1.0))
                corr = divide(pv, qv)
            else:
                corr = pv
            out = corr
            if self.analysis.pole_order > 0 and self.analysis.pole_coeff != 0.0:
                pole = multiply(
                    _const_e(self.analysis.pole_coeff),
                    _inv_r_pow(inv_r, self.analysis.pole_order),
                )
                out = add(pole, corr)
            return Program({"surrogate": out}), {}

        tab = self.hermite_table
        n_int = tab.coeffs.shape[0]
        m_idx = Index("m", IndexSpace("spline_intervals", "matrix", n_int))
        w_idx = Index("w", IndexSpace("spline_width", "matrix", 1))
        c_idx = Index("c", IndexSpace("spline_poly", "matrix", 4))
        coeffs_in = input_tensor(
            coeffs_input_name,
            TensorSpec((m_idx, w_idx, c_idx), dtype=self.dtype, role="input"),
        )
        coord = r2 if self.decision.strategy == "r2_smem_hermite" else r_safe
        lower_frac = Fraction(float(tab.x_min))
        inv_step_frac = Fraction(float(tab.inv_step))
        corr_2d = cubic_spline_1d(coord, coeffs_in, lower_frac, inv_step_frac, deriv=0)
        corr = reduce_sum(corr_2d, axes=(1,))
        out = corr
        if self.analysis.pole_order > 0 and self.analysis.pole_coeff != 0.0:
            pole = multiply(
                _const_e(self.analysis.pole_coeff),
                _inv_r_pow(inv_r, self.analysis.pole_order),
            )
            out = add(pole, corr)
        return (
            Program({"surrogate": out}),
            {coeffs_input_name: np.ascontiguousarray(tab.coeffs[:, None, :])},
        )


def analyze_radial_singularity(
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    r_min: float = 0.0,
    r_max: float = 9.0,
    pole_order: int | None = None,
    pole_coeff: float | None = None,
) -> SingularityAnalysis:
    """Detect origin singularity ``c0 / r^p`` and test smoothness of ``Psi(r^2)``.

    When ``pole_order`` or ``pole_coeff`` are omitted, probes small ``r`` to
    identify the nearest integer pole order ``p in {0, 1, 2, 3, 4, 6}`` and
    extracts ``c0 = lim_{r->0+} r^p F(r)`` via Richardson extrapolation.
    """
    if not (math.isfinite(r_min) and math.isfinite(r_max) and r_max > r_min >= 0.0):
        raise ValueError(f"Require finite r_max > r_min >= 0, got [{r_min}, {r_max}]")

    if pole_order is not None and int(pole_order) < 0:
        raise ValueError(f"pole_order must be >= 0, got {pole_order}")

    if pole_order is None or pole_coeff is None:
        if r_min > 0.0:
            r_probe = r_min + 1e-4 * (r_max - r_min)
            r_probe2 = min(r_max, r_min + 2.0 * (r_probe - r_min))
            if r_probe2 <= r_probe:
                r_probe2 = 0.5 * (r_min + r_max)
            ratio_r = r_probe2 / r_probe
        else:
            r_probe = min(0.1 * r_max, max(1e-3, 1e-4 * r_max))
            r_probe2 = 2.0 * r_probe
            ratio_r = 2.0
        r_pts = np.array([r_probe, r_probe2], dtype=np.float64)
        vals = np.asarray(fn(r_pts), dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("fn returned non-finite values during singularity probing")
        if pole_order is None:
            if abs(vals[0]) > 1e-12 and abs(vals[1]) > 1e-12 and ratio_r > 1.0:
                raw_p = math.log(abs(vals[0] / vals[1])) / math.log(ratio_r)
                if raw_p < 0.5:
                    pole_order = 0
                else:
                    candidates = (1, 2, 3, 4, 5, 6)
                    pole_order = min(candidates, key=lambda cand: abs(raw_p - cand))
            else:
                pole_order = 0
        if pole_coeff is None:
            if pole_order == 0:
                pole_coeff = 0.0
            else:
                # Richardson extrapolation on r^p * F(r) using (r_probe, r_probe2).
                g1 = vals[0] * (r_probe**pole_order)
                g2 = vals[1] * (r_probe2**pole_order)
                # Prefer clean 1.0 when within 1e-4 (standard unscaled Coulomb/Ewald pole).
                est = 2.0 * g1 - g2 if abs(g1 - g2) < 0.05 * max(1.0, abs(g1)) else g1
                pole_coeff = 1.0 if abs(est - 1.0) < 1e-4 else float(est)

    assert pole_order is not None and pole_coeff is not None
    p = int(pole_order)
    c0 = float(pole_coeff)
    s_min = float(r_min * r_min)
    s_max = float(r_max * r_max)

    def _psi_s(s_arr: np.ndarray) -> np.ndarray:
        r_a = np.sqrt(np.maximum(s_arr, 1e-30))
        fv = np.asarray(fn(r_a), dtype=np.float64)
        if p > 0 and c0 != 0.0:
            fv = fv - c0 / (r_a**p)
        return fv

    # Test smoothness of Psi(s) near the left boundary of [s_min, s_max] by comparing
    # the first-step second difference vs the interior typical second difference.
    # Functions with an odd power of r (e.g. exp(-kappa*r) at r_min == 0 -> sqrt(s) cusp)
    # exhibit diverging |d^2 Psi / ds^2| as s -> 0, whereas entire Psi(s) (like Ewald Phi(s))
    # or any smooth function bounded away from 0 (r_min > 0) has O(1) curvature ratio.
    ds_small = max((s_max - s_min) * 1e-4, 1e-6)
    s_edge = np.array(
        [s_min + 0.5 * ds_small, s_min + 1.5 * ds_small, s_min + 2.5 * ds_small],
        dtype=np.float64,
    )
    s_mid = np.linspace(
        s_min + 0.2 * (s_max - s_min),
        s_min + 0.8 * (s_max - s_min),
        17,
        dtype=np.float64,
    )
    d2_edge = abs(
        float(_psi_s(s_edge)[2] - 2.0 * _psi_s(s_edge)[1] + _psi_s(s_edge)[0])
    ) / (ds_small * ds_small)
    psi_mid = _psi_s(s_mid)
    ds_mid = float(s_mid[1] - s_mid[0])
    d2_mid = float(np.max(np.abs(np.diff(psi_mid, n=2)))) / max(ds_mid * ds_mid, 1e-30)
    curv_ratio = float(d2_edge / max(d2_mid, 1e-9))
    is_r2_smooth = curv_ratio < 50.0

    return SingularityAnalysis(
        pole_order=p,
        pole_coeff=c0,
        r_min=float(r_min),
        r_max=float(r_max),
        s_min=s_min,
        s_max=s_max,
        is_r2_smooth=is_r2_smooth,
        estimated_r2_curvature_ratio=curv_ratio,
    )


def select_surrogate_strategy(
    analysis: SingularityAnalysis,
    *,
    target: str | CudaTargetInfo = "sm_120",
    live_regs_per_thread: int = 56,
    existing_smem_bytes: int = 0,
    threads_per_block: int = 128,
    n_intervals: int = 256,
    prefer_zero_smem: bool = False,
    bank_conflict_aware: bool = False,
) -> SurrogateStrategyDecision:
    """Select optimal GPU surrogate strategy using SM occupancy and SFU/SMEM cost modeling.

    When ``bank_conflict_aware=True`` (recommended for random-``r^2`` warp lookups inside
    nonbonded pair loops on Ampere/Hopper/Blackwell ``sm_80+``), accounts for 4-way
    ``LDS.128`` (``float4``) SMEM bank conflicts and the low register footprint (``+2`` regs)
    of a normalized-domain ``[4/4]`` Horner + ``__fdividef`` rational evaluator, preferring
    ``"r2_rational_reg"`` whenever it matches or exceeds SMEM-table occupancy.
    """
    tinfo = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    max_threads_sm = int(tinfo.maximum_threads_per_sm)
    max_blocks_sm = int(tinfo.maximum_blocks_per_sm)
    max_smem_sm = int(tinfo.shared_memory_per_sm)
    reg_file_sm = int(tinfo.registers_per_sm)

    def _occ(regs: int, smem_blk: int) -> float:
        if smem_blk > max_smem_sm:
            return 0.0
        r_aligned = ((max(regs, 16) + 7) // 8) * 8
        blks_reg = reg_file_sm // max(r_aligned * threads_per_block, 1)
        blks_thr = min(max_blocks_sm, max_threads_sm // max(threads_per_block, 1))
        blks_smem = max_smem_sm // smem_blk if smem_blk > 0 else blks_thr
        active_blks = min(blks_reg, blks_thr, blks_smem)
        if active_blks <= 0:
            return 0.0
        return min(1.0, (active_blks * threads_per_block) / float(max_threads_sm))

    tab_smem = int(n_intervals) * 16  # float4 per interval
    occ_smem = _occ(live_regs_per_thread + 2, existing_smem_bytes + tab_smem)
    rat_reg_delta = 2 if bank_conflict_aware else 8
    occ_rat = _occ(live_regs_per_thread + rat_reg_delta, existing_smem_bytes)

    if not analysis.is_r2_smooth:
        return SurrogateStrategyDecision(
            strategy="r_smem_hermite",
            target_arch=tinfo.architecture,
            predicted_occupancy=occ_smem,
            smem_bytes=tab_smem,
            reg_delta=3,
            extra_sfu_ops=0,
            rationale=(
                f"Residual Psi(r^2) has cusp at r=0 (curvature ratio "
                f"{analysis.estimated_r2_curvature_ratio:.1f}); using r-indexed SMEM Hermite."
            ),
        )

    if (
        prefer_zero_smem
        or (occ_rat > occ_smem + 1e-3)
        or (bank_conflict_aware and occ_rat + 1e-3 >= occ_smem)
    ):
        return SurrogateStrategyDecision(
            strategy="r2_rational_reg",
            target_arch=tinfo.architecture,
            predicted_occupancy=occ_rat,
            smem_bytes=0,
            reg_delta=rat_reg_delta,
            extra_sfu_ops=1,
            rationale=(
                f"Zero-SMEM rational P(r^2)/Q(r^2) selected on {tinfo.architecture} "
                f"(occ_rat={occ_rat:.2f} vs occ_smem={occ_smem:.2f}, "
                f"existing_smem={existing_smem_bytes}B, bank_conflict_aware={bank_conflict_aware})."
            ),
        )

    return SurrogateStrategyDecision(
        strategy="r2_smem_hermite",
        target_arch=tinfo.architecture,
        predicted_occupancy=occ_smem,
        smem_bytes=tab_smem,
        reg_delta=2,
        extra_sfu_ops=0,
        rationale=(
            f"r^2-indexed SMEM Hermite ({tab_smem}B) selected on {tinfo.architecture}: "
            f"preserves occupancy={occ_smem:.2f} (vs rational {occ_rat:.2f}), "
            "0 extra SFUs, hides rsqrtf(r2) latency via concurrent LDS.128 + Horner."
        ),
    )


def lower_singularity_surrogate(
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    deriv_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    psi_r2_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    psi_r2_deriv_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    r_min: float = 0.0,
    r_max: float = 9.0,
    pole_order: int | None = None,
    pole_coeff: float | None = None,
    target: str | CudaTargetInfo = "sm_120",
    live_regs_per_thread: int = 56,
    existing_smem_bytes: int = 0,
    threads_per_block: int = 128,
    n_intervals: int = 256,
    deg_p: int = 5,
    deg_q: int = 5,
    dtype: str = "float32",
    max_error_tol: float | None = None,
    prefer_zero_smem: bool = False,
    bank_conflict_aware: bool = False,
    strategy_override: SurrogateStrategy | None = None,
) -> CertifiedSingularitySurrogate:
    """Automatically analyze, select strategy, fit, and certify a singularity-cancelled surrogate.

    Args:
        fn: Target radial kernel ``F(r)`` mapping ``(K,)`` float64 array to ``(K,)``.
        deriv_fn: Optional exact ``dF/dr``. When omitted, computed via 4th-order centered FD.
        psi_r2_fn: Optional exact analytic residual ``Psi(s) = F(sqrt(s)) - c0 * s^(-p/2)``
            (eliminates numerical cancellation at ``s -> 0`` when available, e.g. Maclaurin series).
        psi_r2_deriv_fn: Optional exact ``dPsi/ds`` matching ``psi_r2_fn``.
        r_min: Minimum physical pair distance (``>= 0.0``).
        r_max: Cutoff distance (``> r_min``).
        pole_order: Optional explicit Laurent pole order ``p`` (auto-detected if omitted).
        pole_coeff: Optional explicit pole residue ``c0`` (auto-detected if omitted).
        target: Target CUDA architecture or :class:`CudaTargetInfo`.
        live_regs_per_thread: Estimated caller kernel register count before surrogate.
        existing_smem_bytes: Caller kernel SMEM usage per block before surrogate.
        threads_per_block: Caller kernel block size.
        n_intervals: Table intervals for SMEM Hermite strategies (default 256 -> 4 KB).
        deg_p: Numerator degree for ``r2_rational_reg``.
        deg_q: Denominator degree for ``r2_rational_reg``.
        dtype: Storage precision (``"float32"`` or ``"float64"``).
        max_error_tol: Optional certified upper bound on weighted reconstruction error
            ``max |r^p * (F_hat(r) - F(r))|`` (or unweighted when ``p == 0``).
        prefer_zero_smem: Force consideration of zero-SMEM rational lowering.
        strategy_override: Optional explicit strategy override for benchmarking/A-B tests.
    """
    analysis = analyze_radial_singularity(
        fn, r_min=r_min, r_max=r_max, pole_order=pole_order, pole_coeff=pole_coeff
    )
    decision = select_surrogate_strategy(
        analysis,
        target=target,
        live_regs_per_thread=live_regs_per_thread,
        existing_smem_bytes=existing_smem_bytes,
        threads_per_block=threads_per_block,
        n_intervals=n_intervals,
        prefer_zero_smem=prefer_zero_smem,
        bank_conflict_aware=bank_conflict_aware,
    )
    if strategy_override is not None:
        reg_d = (
            8
            if strategy_override == "r2_rational_reg"
            else (3 if strategy_override == "r_smem_hermite" else 2)
        )
        decision = SurrogateStrategyDecision(
            strategy=strategy_override,
            target_arch=decision.target_arch,
            predicted_occupancy=decision.predicted_occupancy,
            smem_bytes=0
            if strategy_override == "r2_rational_reg"
            else n_intervals * 16,
            reg_delta=reg_d,
            extra_sfu_ops=1 if strategy_override == "r2_rational_reg" else 0,
            rationale=f"Explicit strategy_override={strategy_override!r}.",
        )

    p = analysis.pole_order
    c0 = analysis.pole_coeff

    def _default_psi_r(r_arr: np.ndarray) -> np.ndarray:
        r_safe = np.maximum(r_arr, 1e-6)
        fv = np.asarray(fn(r_safe), dtype=np.float64)
        if p > 0 and c0 != 0.0:
            fv = fv - c0 / (r_safe**p)
        return fv

    def _default_dpsi_dr(r_arr: np.ndarray) -> np.ndarray:
        r_safe = np.maximum(r_arr, 1e-5)
        if deriv_fn is not None:
            dfv = np.asarray(deriv_fn(r_safe), dtype=np.float64)
            if p > 0 and c0 != 0.0:
                dfv = dfv + (p * c0) / (r_safe ** (p + 1))
            return dfv
        h = np.maximum(1e-5 * r_safe, 1e-6)
        return (
            -_default_psi_r(r_safe + 2.0 * h)
            + 8.0 * _default_psi_r(r_safe + h)
            - 8.0 * _default_psi_r(np.maximum(r_safe - h, 1e-7))
            + _default_psi_r(np.maximum(r_safe - 2.0 * h, 1e-7))
        ) / (12.0 * h)

    def _psi_s(s_arr: np.ndarray) -> np.ndarray:
        if psi_r2_fn is not None:
            return np.asarray(psi_r2_fn(s_arr), dtype=np.float64)
        # Smooth quadratic extrapolation at s == 0 to avoid 0/0 cancellation.
        s_clamped = np.maximum(s_arr, 1e-5)
        res = _default_psi_r(np.sqrt(s_clamped))
        near0 = s_arr < 1e-5
        if np.any(near0):
            s1, s2 = 1e-4, 2e-4
            v1 = float(_default_psi_r(np.array([math.sqrt(s1)]))[0])
            v2 = float(_default_psi_r(np.array([math.sqrt(s2)]))[0])
            slope = (v2 - v1) / (s2 - s1)
            res[near0] = v1 + slope * (s_arr[near0] - s1)
        return res

    def _dpsi_ds(s_arr: np.ndarray) -> np.ndarray:
        if psi_r2_deriv_fn is not None:
            return np.asarray(psi_r2_deriv_fn(s_arr), dtype=np.float64)
        h = np.maximum(1e-5 * np.maximum(s_arr, 1.0), 1e-6)
        # Use forward difference at s near 0 to stay in s >= 0.
        out = np.empty_like(s_arr, dtype=np.float64)
        left = s_arr < 2.0 * h
        if np.any(left):
            sl = s_arr[left]
            hl = h[left]
            out[left] = (
                -3.0 * _psi_s(sl) + 4.0 * _psi_s(sl + hl) - _psi_s(sl + 2.0 * hl)
            ) / (2.0 * hl)
        if np.any(~left):
            sm = s_arr[~left]
            hm = h[~left]
            out[~left] = (
                -_psi_s(sm + 2.0 * hm)
                + 8.0 * _psi_s(sm + hm)
                - 8.0 * _psi_s(sm - hm)
                + _psi_s(sm - 2.0 * hm)
            ) / (12.0 * hm)
        return out

    hermite_tab: CertifiedHermiteTable | None = None
    rat_approx: CertifiedRationalApprox | None = None
    if decision.strategy == "r2_smem_hermite":
        s_pad = analysis.s_max + 0.05 * max(1.0, analysis.s_max - analysis.s_min)
        hermite_tab = fit_certified_hermite_1d_table(
            _psi_s,
            _dpsi_ds,
            x_min=analysis.s_min,
            x_max=s_pad,
            n_intervals=n_intervals,
            dtype=dtype,
        )
    elif decision.strategy == "r_smem_hermite":
        r_pad = analysis.r_max + 0.02 * max(1.0, analysis.r_max - analysis.r_min)
        hermite_tab = fit_certified_hermite_1d_table(
            _default_psi_r,
            _default_dpsi_dr,
            x_min=analysis.r_min,
            x_max=r_pad,
            n_intervals=n_intervals,
            dtype=dtype,
        )
    else:
        weight_s = (lambda s: np.maximum(s, 0.0) ** (0.5 * p)) if p > 0 else None
        rat_approx = fit_certified_rational_1d(
            _psi_s,
            x_min=analysis.s_min,
            x_max=analysis.s_max,
            deg_p=deg_p,
            deg_q=deg_q,
            weight_fn=weight_s,
            dtype=dtype,
        )

    surr = CertifiedSingularitySurrogate(
        analysis=analysis,
        decision=decision,
        dtype=dtype,
        max_reconstructed_error=0.0,
        error_metric=f"max|r^{p} * (F_hat - F)|" if p > 0 else "max|F_hat - F|",
        hermite_table=hermite_tab,
        rational_approx=rat_approx,
    )

    # End-to-end reconstruction certification across dense r grid in target dtype.
    r_lo = max(analysis.r_min, 1e-2 * analysis.r_max)
    r_cert = np.linspace(r_lo, analysis.r_max, 4096, dtype=np.float64)
    f_ref = np.asarray(fn(r_cert), dtype=np.float64)
    f_hat = surr.evaluate_numpy(r_cert)
    scale = (r_cert**p) if p > 0 else np.ones_like(r_cert)
    err = float(np.max(np.abs(f_hat - f_ref) * scale))
    if not math.isfinite(err):
        raise ValueError(
            "Non-finite error during singularity surrogate reconstruction check"
        )
    if max_error_tol is not None and err > max_error_tol:
        raise ValueError(
            f"Singularity surrogate error {err:.3e} ({surr.error_metric}) > tol {max_error_tol:.3e}"
        )

    return CertifiedSingularitySurrogate(
        analysis=analysis,
        decision=decision,
        dtype=dtype,
        max_reconstructed_error=err,
        error_metric=surr.error_metric,
        hermite_table=hermite_tab,
        rational_approx=rat_approx,
    )


__all__ = [
    "CertifiedSingularitySurrogate",
    "SingularityAnalysis",
    "SurrogateStrategy",
    "SurrogateStrategyDecision",
    "analyze_radial_singularity",
    "lower_singularity_surrogate",
    "select_surrogate_strategy",
]
