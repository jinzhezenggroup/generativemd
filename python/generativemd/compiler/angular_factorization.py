"""Pass 5: Automatic ``O(N * d^2) -> O(E)`` Algebraic 3-Body Angular Factorization.

Transforms naive ``O(N * d^2)`` triplet bond-angle double sums of the form

    E_i^(3) = 0.5 * sum_{j in N(i)} sum_{k in N(i), k != j} w(r_ij) * w(r_ik) * f(u_ij . u_ik)

(e.g., Stillinger-Weber ``lambda * eps * (cos_theta - c0)^2``, Tersoff/Brenner
angular polynomials, or Vashishta ``(cos_theta - c0)^2 / (1 + C * (cos_theta - c0)^2)``)
into exact ``O(E)`` linear edge-scatter + node self-contraction TensorIR programs
using the real spherical-harmonic / Legendre addition theorem:

    f(u_ij . u_ik) = sum_{l=0..L} a_l * P_l(u_ij . u_ik)
                   = sum_{l=0..L} a_l * sum_{m=-l..l} Y_{lm}(u_ij) * Y_{lm}(u_ik)
    => E_i^(3) = 0.5 * sum_{l,m} a_l * (sum_j w_ij Y_{lm}(u_ij))^2
                 - 0.5 * f(1) * sum_j w_ij^2

The emitted ``O(E)`` program uses the 2-channel ``[w^2, w]`` C^1 cubic Hermite
``BilinearSplineScatter`` representation, so CUDA compilation automatically
activates ``bss_inline_edge_fused = True`` (zero ``E``-axis HBM buffers, including
Wide-M SMEM accumulation up to ``M <= 256``).
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .optimizations import fit_certified_hermite_1d_table
from .spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from generative_compiler.tensor import Node, Program

    from .array_api_trace import SymbolicArray, TracedMlipProgram


@dataclass(frozen=True)
class TripletAngularMatch:
    """Detected ``O(N * d^2)`` bilinear triplet-angle contraction in a TensorIR program."""

    unit_vec_node: Node  # (N, d, 3) neighbor unit vectors u_ij
    cos_matrix_node: Node  # (N, d, d) cosine matrix u_ij . u_ik
    radial_weight_node: Node  # (N, d) separable radial envelope w_ij
    n_atoms: int
    max_deg: int


@dataclass(frozen=True)
class AngularFactorizationResult:
    """Certified ``O(N * d^2) -> O(E)`` factorized 3-body TensorIR program."""

    traced: TracedMlipProgram
    spec: MlipModelSpec
    lmax: int
    n_basis_channels: int  # (lmax + 1)^2 + 1 (includes self-term channel)
    legendre_coeffs: np.ndarray
    max_angular_approx_error: float
    n_spline_intervals: int
    complexity_reduction_note: str


def detect_o_nd2_triplet_angular(program: Program) -> TripletAngularMatch | None:
    """Detect an ``O(N * d^2)`` triplet cosine contraction ``einsum('ijd,ikd->ijk', u, u)``."""
    nodes = list(program.live_nodes)
    cos_node: Node | None = None
    u_node: Node | None = None

    for nd in nodes:
        if nd.op == "einsum" and len(nd.inputs) == 2 and nd.inputs[0] == nd.inputs[1]:
            inp = nd.inputs[0]
            labels = tuple(
                tuple(int(x) for x in lbl) for lbl in nd.attrs.get("labels", ())
            )
            out_lbl = tuple(int(x) for x in nd.attrs.get("output", ()))
            coef = nd.attrs.get("coefficient", (1, 1))
            if (
                len(inp.spec.shape) == 3
                and int(inp.spec.shape[2]) == 3
                and len(nd.spec.shape) == 3
                and int(nd.spec.shape[0]) == int(inp.spec.shape[0])
                and int(nd.spec.shape[1]) == int(inp.spec.shape[1])
                and int(nd.spec.shape[2]) == int(inp.spec.shape[1])
                and coef == (1, 1)
                and len(labels) == 2
                and labels[0][0] == labels[1][0] == out_lbl[0]
                and labels[0][2] == labels[1][2]
                and labels[0][1] != labels[1][1]
                and set(out_lbl[1:]) == {labels[0][1], labels[1][1]}
                and labels[0][2] not in out_lbl
            ):
                u_node = inp
                cos_node = nd
                break
        # Also detect reduce_sum(multiply(broadcast(u, (N,d,d,3)), broadcast(u, (N,d,d,3))), axes=(3,))
        if (
            nd.op == "reduce"
            and nd.attrs.get("operation", "sum") == "sum"
            and tuple(int(ax) for ax in nd.attrs.get("axes", ())) == (3,)
            and len(nd.spec.shape) == 3
            and int(nd.spec.shape[1]) == int(nd.spec.shape[2])
            and nd.inputs
            and nd.inputs[0].op == "multiply"
            and len(nd.inputs[0].inputs) == 2
        ):
            m0, m1 = nd.inputs[0].inputs
            ax0 = tuple(int(ax) for ax in m0.attrs.get("axes", ()))
            ax1 = tuple(int(ax) for ax in m1.attrs.get("axes", ()))
            if (
                m0.op == "broadcast"
                and m1.op == "broadcast"
                and m0.inputs
                and m1.inputs
                and m0.inputs[0] == m1.inputs[0]
                and len(m0.inputs[0].spec.shape) == 3
                and int(m0.inputs[0].spec.shape[2]) == 3
                and {ax0, ax1} == {(0, 1, 3), (0, 2, 3)}
            ):
                u_node = m0.inputs[0]
                cos_node = nd
                break

    if cos_node is None or u_node is None:
        return None

    n_atoms, max_deg = int(u_node.spec.shape[0]), int(u_node.spec.shape[1])
    # Require a separable radial weight tensor w_ij (N, d) broadcast onto BOTH (0, 1) and (0, 2).
    w_node: Node | None = None
    bcast_axes_by_src: dict[Node, set[tuple[int, ...]]] = {}
    for nd in nodes:
        if (
            nd.op == "broadcast"
            and nd.spec.shape == (n_atoms, max_deg, max_deg)
            and nd.inputs
        ):
            src = nd.inputs[0]
            if src.spec.shape == (n_atoms, max_deg):
                bcast_axes_by_src.setdefault(src, set()).add(
                    tuple(int(ax) for ax in nd.attrs.get("axes", ()))
                )
    for src, ax_set in bcast_axes_by_src.items():
        if (0, 1) in ax_set and (0, 2) in ax_set:
            w_node = src
            break
    if w_node is None:
        return None

    return TripletAngularMatch(
        unit_vec_node=u_node,
        cos_matrix_node=cos_node,
        radial_weight_node=w_node,
        n_atoms=n_atoms,
        max_deg=max_deg,
    )


def _legendre_expansion(
    ang_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_lmax: int = 12,
    tol: float = 1e-6,
) -> tuple[int, np.ndarray, float]:
    """Compute minimal Legendre expansion degree ``lmax`` certifying ``|f - sum a_l P_l| <= tol``."""
    n_quad = max(64, 4 * max_lmax + 16)
    x_q, w_q = np.polynomial.legendre.leggauss(n_quad)
    f_q = np.asarray(ang_fn(x_q), dtype=np.float64)

    P_q = np.zeros((max_lmax + 1, n_quad), dtype=np.float64)
    P_q[0] = 1.0
    if max_lmax >= 1:
        P_q[1] = x_q
    for l in range(2, max_lmax + 1):
        P_q[l] = ((2 * l - 1) * x_q * P_q[l - 1] - (l - 1) * P_q[l - 2]) / l

    coeffs_all = np.array(
        [
            0.5 * (2 * l + 1) * float(np.sum(w_q * f_q * P_q[l]))
            for l in range(max_lmax + 1)
        ],
        dtype=np.float64,
    )

    # Dense certification grid on [-1, 1]
    x_cert = np.linspace(-1.0, 1.0, 1025, dtype=np.float64)
    f_cert = np.asarray(ang_fn(x_cert), dtype=np.float64)
    P_c = np.zeros((max_lmax + 1, len(x_cert)), dtype=np.float64)
    P_c[0] = 1.0
    if max_lmax >= 1:
        P_c[1] = x_cert
    for l in range(2, max_lmax + 1):
        P_c[l] = ((2 * l - 1) * x_cert * P_c[l - 1] - (l - 1) * P_c[l - 2]) / l

    best_l = 0
    best_err = float("inf")
    pred = np.zeros_like(x_cert)
    for l in range(max_lmax + 1):
        pred = pred + coeffs_all[l] * P_c[l]
        err = float(np.max(np.abs(pred - f_cert)))
        if err < best_err:
            best_l = l
            best_err = err
        if err <= tol:
            best_l = l
            best_err = err
            break
    if best_err > tol:
        raise ValueError(
            f"Legendre expansion up to max_lmax={max_lmax} did not meet angular_tol={tol:.3e} "
            f"(best error={best_err:.3e} at lmax={best_l})"
        )
    return best_l, coeffs_all[: best_l + 1], best_err


def _real_sph_harm_basis_symbolic(
    tr: typing.Any,
    ux: SymbolicArray,
    uy: SymbolicArray,
    uz: SymbolicArray,
    lmax: int,
) -> list[SymbolicArray]:
    """Build addition-theorem normalized real spherical harmonics ``Y_{lm}(u)`` for ``0 <= l <= lmax``.

    Satisfies ``sum_{m=-l..l} Y_{lm}(u) * Y_{lm}(v) == P_l(u . v)`` identically!
    Uses Condon-Shortley-free associated Legendre recurrence with Schmidt semi-normalization
    ``sqrt(2 * (l-m)! / (l+m)!)`` for ``m > 0`` and ``1`` for ``m == 0``.
    """
    one = ux * 0.0 + 1.0
    basis: list[SymbolicArray] = [one]  # l = 0, m = 0
    if lmax == 0:
        return basis

    # Build real solid-harmonic cosine/sine azimuthal factors C_m, S_m via Chebyshev recurrence:
    # C_0 = 1, S_0 = 0; C_1 = ux, S_1 = uy; C_m = ux*C_{m-1} - uy*S_{m-1}, S_m = ux*S_{m-1} + uy*C_{m-1}.
    c_m: list[SymbolicArray] = [one, ux]
    s_m: list[SymbolicArray] = [ux * 0.0, uy]
    for m in range(2, lmax + 1):
        c_m.append(ux * c_m[m - 1] - uy * s_m[m - 1])
        s_m.append(ux * s_m[m - 1] + uy * c_m[m - 1])

    # Build unnormalized associated Legendre polynomials Q_l^m(uz) = P_l^m(uz) / (1 - uz^2)^(m/2)
    # so that Q_l^m(uz) * C_m(ux, uy) is a pure polynomial in (ux, uy, uz) with ZERO singularities!
    # Recurrence:
    #   Q_0^0 = 1
    #   Q_m^m = (2m - 1) * Q_{m-1}^{m-1}   (constant!)
    #   Q_{m+1}^m = (2m + 1) * uz * Q_m^m
    #   (l - m) * Q_l^m = (2l - 1) * uz * Q_{l-1}^m - (l + m - 1) * Q_{l-2}^m
    q_tab: dict[tuple[int, int], SymbolicArray] = {(0, 0): one}
    q_diag = 1.0
    for m in range(1, lmax + 1):
        q_diag *= float(2 * m - 1)
        q_tab[(m, m)] = one * q_diag
    for m in range(lmax + 1):
        if m + 1 <= lmax:
            q_tab[(m + 1, m)] = float(2 * m + 1) * uz * q_tab[(m, m)]
        for l in range(m + 2, lmax + 1):
            a_coef = float(2 * l - 1) / float(l - m)
            b_coef = float(l + m - 1) / float(l - m)
            q_tab[(l, m)] = a_coef * uz * q_tab[(l - 1, m)] - b_coef * q_tab[(l - 2, m)]

    for l in range(1, lmax + 1):
        basis.append(q_tab[(l, 0)])  # m = 0 (already Schmidt-normalized: norm = 1)
        for m in range(1, l + 1):
            norm = math.sqrt(2.0 * math.factorial(l - m) / math.factorial(l + m))
            qlm = q_tab[(l, m)]
            basis.append((norm * qlm) * c_m[m])
            basis.append((norm * qlm) * s_m[m])
    return basis


def factorize_triplet_angular_to_o_e(
    radial_w_fn: Callable[[np.ndarray], np.ndarray],
    ang_fn: Callable[[np.ndarray], np.ndarray],
    *,
    rcut: float,
    radial_dw_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    prefactor: float = 1.0,
    species: typing.Sequence[str] = ("Si",),
    architecture: str = "factorized-3b-o-e",
    max_lmax: int = 12,
    angular_tol: float = 1e-6,
    n_spline_intervals: int = 256,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 11,
    trace_n_edges: int = 37,
) -> AngularFactorizationResult:
    """Factorize an ``O(N * d^2)`` triplet potential into an ``O(E)`` zero-HBM BSS program.

    Evaluates:
        ``E_i = 0.5 * prefactor * sum_{j != k} w(r_ij) * w(r_ik) * ang_fn(u_ij . u_ik)``
    in strict ``O(E)`` time and ``O(N * M)`` memory via addition-theorem spherical
    harmonics + 2-channel ``[w^2, w]`` C^1 cubic Hermite ``BilinearSplineScatter``.
    """
    if not (math.isfinite(rcut) and float(rcut) > 0.0):
        raise ValueError(f"rcut must be finite and > 0, got {rcut}")
    if int(max_lmax) < 0:
        raise ValueError(f"max_lmax must be >= 0, got {max_lmax}")
    if int(n_spline_intervals) < 1:
        raise ValueError(f"n_spline_intervals must be >= 1, got {n_spline_intervals}")

    lmax, a_l, ang_err = _legendre_expansion(ang_fn, max_lmax=max_lmax, tol=angular_tol)
    c_sh = (lmax + 1) * (lmax + 1)
    if c_sh + 1 > 256:
        raise ValueError(
            f"lmax={lmax} requires {c_sh + 1} basis channels (> 256 wide-M BSS limit)"
        )

    # Fit 2-channel [w(r)^2, w(r)] C^1 cubic Hermite spline table on [0, rcut + pad].
    r_pad = float(rcut) * 1.02
    n_int = int(n_spline_intervals)

    def _w_and_dw(r_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.asarray(radial_w_fn(r_arr), dtype=np.float64)
        if radial_dw_fn is not None:
            dw = np.asarray(radial_dw_fn(r_arr), dtype=np.float64)
        else:
            h = max(1e-5 * float(rcut), 1e-6)
            w_p = np.asarray(
                radial_w_fn(np.minimum(r_arr + h, r_pad)), dtype=np.float64
            )
            w_m = np.asarray(radial_w_fn(np.maximum(r_arr - h, 0.0)), dtype=np.float64)
            dw = (w_p - w_m) / np.maximum(
                np.minimum(r_arr + h, r_pad) - np.maximum(r_arr - h, 0.0), 1e-12
            )
        return w, dw

    def _fn_2ch(r_arr: np.ndarray) -> np.ndarray:
        w, _ = _w_and_dw(r_arr)
        return np.stack([w * w, w], axis=-1)

    def _dfn_2ch(r_arr: np.ndarray) -> np.ndarray:
        w, dw = _w_and_dw(r_arr)
        return np.stack([2.0 * w * dw, dw], axis=-1)

    tab = fit_certified_hermite_1d_table(
        _fn_2ch,
        _dfn_2ch,
        x_min=0.0,
        x_max=r_pad,
        n_intervals=n_int,
        dtype=edge_dtype,
    )
    inv_step_frac = Fraction(float(tab.inv_step))

    cw_np = np.concatenate(
        [np.full(2 * l + 1, a_l[l], dtype=np.float64) for l in range(lmax + 1)]
    ).astype(np.dtype(edge_dtype))
    # Exact self-term of the truncated Legendre expansion sum_{l=0..L} a_l P_l(1) = sum(a_l),
    # guaranteeing identically zero 3-body energy & forces on an isolated 2-atom dimer!
    f_self = float(np.sum(a_l))
    half_pref = 0.5 * float(prefactor)
    l_map_np = np.array([0] + [1] * c_sh, dtype=np.int64)

    def energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-24)
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        one = ux * 0.0 + 1.0

        rad_e = tr.cubic_spline_1d(
            r, tr.asarray(tab.coeffs, dtype=dt), lower=0, inv_step=inv_step_frac
        )  # (E, 2): [w^2, w]
        sh_cols = _real_sph_harm_basis_symbolic(tr, ux, uy, uz, lmax)
        basis_e = tr.stack([one, *sh_cols], axis=-1)  # (E, 1 + c_sh)

        rad_m = tr.take(
            tr.reshape(rad_e, (g.n_edges, 2, 1)),
            tr.asarray(l_map_np, dtype="int64"),
            axis=1,
        )
        payload_e = rad_m * tr.reshape(basis_e, (g.n_edges, c_sh + 1, 1))
        acc_n = tr.scatter_add(
            tr.zeros((g.n_atoms, c_sh + 1, 1), dtype=dt), g.dst_idx, payload_e, axis=0
        )[:, :, 0]
        self_i = acc_n[:, 0]
        m_i = acc_n[:, 1 : 1 + c_sh]
        cw_t = tr.asarray(cw_np, dtype=dt)
        atom_e = half_pref * (
            tr.sum((m_i * m_i) * cw_t[None, :], axis=-1) - f_self * self_i
        )
        return tr.sum(atom_e), atom_e

    traced, spec = trace_edge_mlip(
        energy_fn,
        rcut=float(rcut),
        species=species,
        architecture=architecture,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
    return AngularFactorizationResult(
        traced=traced,
        spec=spec,
        lmax=lmax,
        n_basis_channels=c_sh + 1,
        legendre_coeffs=a_l,
        max_angular_approx_error=ang_err,
        n_spline_intervals=n_int,
        complexity_reduction_note=(
            f"Reduced O(N*d^2) triplet double-sum to O(E) spherical-harmonic BSS "
            f"(lmax={lmax}, M={c_sh + 1} channels, angular err={ang_err:.2e})."
        ),
    )


__all__ = [
    "AngularFactorizationResult",
    "TripletAngularMatch",
    "detect_o_nd2_triplet_angular",
    "factorize_triplet_angular_to_o_e",
]
