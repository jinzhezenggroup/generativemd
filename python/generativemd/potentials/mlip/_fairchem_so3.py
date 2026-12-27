"""Shared pure Array-API SO(3) / SO(2) / Wigner-D / Equivariant-Norm primitives for Meta FAIRChem MLIPs.

Used by:
- ``esen.py`` (Meta FAIRChem eSEN / ``eSCNMDBackbone`` + ``MLP_EFS_Head`` / ``Linear_Energy_Head``)
- ``uma.py`` (Meta FAIRChem UMA / ``eSCNMDMoeBackbone`` with Mixture-of-Linear-Experts ``MOLE``)
- ``eqv2.py`` (Meta FAIRChem EquiformerV2 / ``EquiformerV2Backbone`` + ``EqV2ScalarHead``)

Implements exact singularity-free two-chart quaternion Wigner-D rotations
matching ``fairchem.core.models.uma.common.quaternion`` and ``e3nn.o3.wigner_D``
to machine precision (``~1e-15`` in float64) with zero external coefficient
files, plus exact ``CoefficientMapping``, ``SO2_Convolution`` (dense and MoLE),
``SO3_Linear``, ``EquivariantLayerNorm*`` / ``EquivariantRMSNorm*``,
``GateActivation``, ``S2Activation``, ``SeparableS2Activation``, and ``RadialMLP``.
"""

from __future__ import annotations

import functools
import math
import typing

import numpy as np

# Two-chart quaternion blend region matching fairchem quaternion_utils.py
_BLEND_START = -0.9
_BLEND_WIDTH = 1.8


# ---------------------------------------------------------------------------
# Smooth elementary activations (overflow-free, float32/float64-safe)
# ---------------------------------------------------------------------------


def silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth SiLU via algebraic tanh identity."""
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def sigmoid(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth sigmoid via algebraic tanh identity."""
    return 0.5 * (1.0 + tr.tanh(0.5 * x))


def smooth_leaky_relu(tr: typing.Any, x: typing.Any, alpha: float = 0.2) -> typing.Any:
    """Exact ``fairchem`` ``SmoothLeakyReLU(negative_slope=alpha)``."""
    return ((1.0 + alpha) * 0.5) * x + ((1.0 - alpha) * 0.5) * x * tr.tanh(0.5 * x)


# ---------------------------------------------------------------------------
# Pure-NumPy exact Wigner-D polynomial builder (l = 0..lmax, zero external files)
# ---------------------------------------------------------------------------


def _monomials(deg: int) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for a in range(deg + 1):
        for b in range(deg + 1 - a):
            for c in range(deg + 1 - a - b):
                out.append((a, b, c, deg - a - b - c))
    return out


def _poly_mul(
    p1: dict[tuple[int, int, int, int], complex],
    p2: dict[tuple[int, int, int, int], complex],
) -> dict[tuple[int, int, int, int], complex]:
    res: dict[tuple[int, int, int, int], complex] = {}
    for k1, v1 in p1.items():
        if v1 == 0:
            continue
        for k2, v2 in p2.items():
            if v2 == 0:
                continue
            k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2], k1[3] + k2[3])
            res[k] = res.get(k, 0j) + v1 * v2
    return res


def _poly_pow(
    p: dict[tuple[int, int, int, int], complex], n: int
) -> dict[tuple[int, int, int, int], complex]:
    res: dict[tuple[int, int, int, int], complex] = {(0, 0, 0, 0): 1.0 + 0j}
    base = p
    k = n
    while k > 0:
        if k & 1:
            res = _poly_mul(res, base)
        base = _poly_mul(base, base)
        k >>= 1
    return res


def _build_u_e3nn(ell: int) -> np.ndarray:
    """Exact unitary complex->real SH transformation matching fairchem & e3nn."""
    size = 2 * ell + 1
    s2 = 1.0 / math.sqrt(2.0)
    U = np.zeros((size, size), dtype=np.complex128)
    for m in range(-ell, ell + 1):
        row = m + ell
        if m > 0:
            U[row, m + ell] = ((-1) ** m) * s2
            U[row, -m + ell] = s2
        elif m == 0:
            U[row, ell] = 1.0
        else:
            am = -m
            U[row, -am + ell] = 1j * s2
            U[row, am + ell] = -((-1) ** am) * 1j * s2

    # Compose with cyclic axis permutation q_P = (0.5, 0.5, 0.5, 0.5) so the
    # real basis aligns with e3nn's Y-axis quantization (matching Jd / Euler convention).
    fact = [math.factorial(k) for k in range(2 * ell + 1)]
    Ra = 0.5 + 0.5j
    Rb = 0.5 + 0.5j
    D_P = np.zeros((size, size), dtype=np.complex128)
    for ip, mp in enumerate(range(-ell, ell + 1)):
        for im, m in enumerate(range(-ell, ell + 1)):
            pref = math.sqrt(
                fact[ell + mp] * fact[ell - mp] * fact[ell + m] * fact[ell - m]
            )
            acc = 0j
            for rho in range(max(0, mp - m), min(ell + mp, ell - m) + 1):
                denom = (
                    fact[rho]
                    * fact[ell + mp - rho]
                    * fact[ell - m - rho]
                    * fact[m - mp + rho]
                )
                acc += (
                    ((-1) ** rho)
                    * pref
                    / denom
                    * (Ra ** (ell + mp - rho))
                    * (Ra.conjugate() ** (ell - m - rho))
                    * (Rb ** (m - mp + rho))
                    * (Rb.conjugate() ** rho)
                )
            D_P[ip, im] = acc
    return U @ D_P


@functools.lru_cache(maxsize=16)
def build_wigner_poly_coeffs(
    ell: int,
) -> tuple[tuple[tuple[int, int, int, int], ...], np.ndarray]:
    """Build exact polynomial coefficients ``(monomials, C_T)`` for real Wigner-D of degree ``ell``.

    ``C_T`` has shape ``(n_monomials, (2*ell+1)^2)`` in ``float64`` such that
    ``(M(q) @ C_T).reshape(E, 2*ell+1, 2*ell+1)`` equals ``wigner_D(ell, q)``
    matching ``fairchem.core.models.uma.common.quaternion`` to ``~1e-15``.
    """
    Ra = {(1, 0, 0, 0): 1.0 + 0j, (0, 0, 0, 1): 1j}
    Rac = {(1, 0, 0, 0): 1.0 + 0j, (0, 0, 0, 1): -1j}
    Rb = {(0, 0, 1, 0): 1.0 + 0j, (0, 1, 0, 0): 1j}
    Rbc = {(0, 0, 1, 0): 1.0 + 0j, (0, 1, 0, 0): -1j}

    fact = [math.factorial(k) for k in range(2 * ell + 1)]
    monos = _monomials(2 * ell)
    m_to_idx = {m: i for i, m in enumerate(monos)}
    dim = 2 * ell + 1

    D_c = np.zeros((dim, dim, len(monos)), dtype=np.complex128)
    for ip, mp in enumerate(range(-ell, ell + 1)):
        for im, m in enumerate(range(-ell, ell + 1)):
            pref = math.sqrt(
                fact[ell + mp] * fact[ell - mp] * fact[ell + m] * fact[ell - m]
            )
            poly: dict[tuple[int, int, int, int], complex] = {}
            for rho in range(max(0, mp - m), min(ell + mp, ell - m) + 1):
                denom = (
                    fact[rho]
                    * fact[ell + mp - rho]
                    * fact[ell - m - rho]
                    * fact[m - mp + rho]
                )
                c_k = ((-1) ** rho) * pref / denom
                t = _poly_mul(
                    _poly_pow(Ra, ell + mp - rho), _poly_pow(Rac, ell - m - rho)
                )
                t = _poly_mul(t, _poly_pow(Rb, m - mp + rho))
                t = _poly_mul(t, _poly_pow(Rbc, rho))
                for mono, val in t.items():
                    poly[mono] = poly.get(mono, 0j) + c_k * val
            for mono, val in poly.items():
                D_c[ip, im, m_to_idx[mono]] = val

    U = _build_u_e3nn(ell)
    D_r = np.einsum("ij,jkm,lk->ilm", U, D_c, U.conj()).real
    # Return C_T of shape (n_monomials, dim*dim) for M @ C_T
    C_T = np.ascontiguousarray(D_r.reshape(dim * dim, len(monos)).T)
    return tuple(monos), C_T


def _stack_list(tr: typing.Any, cols: list[typing.Any], axis: int = -1) -> typing.Any:
    """Stack arbitrary number of arrays along ``axis`` without hitting >32-arg stack limits."""
    if len(cols) <= 32:
        return tr.stack(cols, axis=axis)
    chunks = [tr.stack(cols[k : k + 32], axis=axis) for k in range(0, len(cols), 32)]
    return tr.concat(chunks, axis=axis)


def quaternion_edge_to_y_stable(
    tr: typing.Any, u: typing.Any, *, dt: str
) -> typing.Any:
    """Singularity-free two-chart quaternion mapping unit edge vector ``u`` -> ``+Y``."""
    ex = u[:, 0]
    ey = u[:, 1]
    ez = u[:, 2]
    zero = ex * 0.0
    eps = float(np.finfo(np.float64 if dt == "float64" else np.float32).eps)

    # Chart 1: singular at ey = -1
    q1 = tr.stack([1.0 + ey, -ez, zero, ex], axis=-1)
    q1_norm = tr.sqrt(tr.maximum(tr.sum(q1 * q1, axis=-1, keepdims=True), eps))
    q1 = q1 / q1_norm

    # Chart 2: singular at ey = +1
    q2 = tr.stack([-ez, 1.0 - ey, ex, zero], axis=-1)
    q2_norm = tr.sqrt(tr.maximum(tr.sum(q2 * q2, axis=-1, keepdims=True), eps))
    q2 = q2 / q2_norm

    # C-infinity smooth step on ey in [-0.9, 0.9]
    t = tr.clip((ey - _BLEND_START) / _BLEND_WIDTH, 0.0, 1.0)
    denom = tr.maximum(t * (1.0 - t), eps)
    t_s = sigmoid(tr, (2.0 * t - 1.0) / denom)
    t_s = tr.where(t < eps, tr.asarray(0.0, dtype=dt), t_s)
    t_s = tr.where(t > (1.0 - eps), tr.asarray(1.0, dtype=dt), t_s)

    # NLERP(q2, q1, t_s)
    dot = tr.sum(q2 * q1, axis=-1, keepdims=True)
    q2_aligned = tr.where(dot < 0.0, -q2, q2)
    q_blend = (1.0 - t_s[:, None]) * q2_aligned + t_s[:, None] * q1
    q_norm = tr.sqrt(tr.maximum(tr.sum(q_blend * q_blend, axis=-1, keepdims=True), eps))
    return q_blend / q_norm


def compute_wigner_blocks_from_unit_vec(
    tr: typing.Any,
    u: typing.Any,
    lmax: int,
    *,
    dt: str,
) -> list[typing.Any]:
    """Compute exact real Wigner-D blocks ``[D_0, D_1, ..., D_lmax]`` from unit edge vectors ``u``."""
    np_dt = np.float64 if dt == "float64" else np.float32
    q = quaternion_edge_to_y_stable(tr, u, dt=dt)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    one = w * 0.0 + 1.0

    blocks: list[typing.Any] = [tr.reshape(one, (u.shape[0], 1, 1))]
    if lmax >= 1:
        x2, y2, z2 = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        r0 = tr.stack(
            [1.0 - 2.0 * (y2 + z2), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1
        )
        r1 = tr.stack(
            [2.0 * (xy + wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz - wx)], axis=-1
        )
        r2 = tr.stack(
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (x2 + y2)], axis=-1
        )
        blocks.append(tr.stack([r0, r1, r2], axis=-2))

    if lmax >= 2:
        max_pow = 2 * lmax

        def _pows(var: typing.Any) -> list[typing.Any]:
            p = [one, var]
            for i in range(2, max_pow + 1):
                p.append(p[i // 2] * p[(i + 1) // 2])
            return p

        pw, px, py, pz = _pows(w), _pows(x), _pows(y), _pows(z)
        for ell in range(2, lmax + 1):
            monos, C_T = build_wigner_poly_coeffs(ell)
            M = _stack_list(
                tr, [pw[a] * px[b] * py[c] * pz[d] for a, b, c, d in monos], axis=-1
            )
            D_flat = tr.matmul(M, tr.asarray(C_T.astype(np_dt), dtype=dt))
            dim = 2 * ell + 1
            blocks.append(tr.reshape(D_flat, (u.shape[0], dim, dim)))

    return blocks


def assemble_wigner_m_major(
    tr: typing.Any,
    blocks: list[typing.Any],
    lmax: int,
    mmax: int,
    *,
    dt: str,
    rescale_inv: bool = False,
) -> tuple[typing.Any, typing.Any]:
    """Assemble ``(wigner_M_L, wigner_inv_L_M)`` in M-major order matching ``CoefficientMapping``.

    - ``wigner_M_L`` has shape ``(E, M_size, (lmax+1)^2)``: rotates L-major node
      features into the edge frame AND permutes into M-major order in ONE matmul.
    - ``wigner_inv_L_M`` has shape ``(E, (lmax+1)^2, M_size)``: rotates M-major
      edge messages back to the global L-major frame in ONE matmul.
    - When ``rescale_inv=True`` (EquiformerV2 with ``mmax < lmax``), applies
      ``sqrt((2*l+1) / (2*mmax+1))`` to ``l > mmax`` columns of ``wigner_inv``.
    """
    n_edges = blocks[0].shape[0]
    L_size = (lmax + 1) ** 2
    zero_row = blocks[0][:, 0, 0] * 0.0

    # Build L-major rows for each (l, m) selected in M-major order!
    # M-major order (exact match to CoefficientMapping.to_m):
    #   m=0: l=0..lmax (m_complex=0)
    #   for m=1..mmax:
    #     real (+m): l=m..lmax (m_complex=+m)
    #     imag (-m): l=m..lmax (m_complex=-m)
    w_rows: list[typing.Any] = []
    winv_cols: list[typing.Any] = []

    def _emit_row(ell: int, m_signed: int) -> None:
        blk = blocks[ell]  # (E, 2*ell+1, 2*ell+1)
        row_idx = m_signed + ell
        row_seg = blk[:, row_idx, :]  # (E, 2*ell+1)
        left_pad = ell * ell
        right_pad = L_size - (ell + 1) ** 2
        parts = []
        if left_pad > 0:
            parts.append(tr.broadcast_to(zero_row[:, None], (n_edges, left_pad)))
        parts.append(row_seg)
        if right_pad > 0:
            parts.append(tr.broadcast_to(zero_row[:, None], (n_edges, right_pad)))
        full_row = parts[0] if len(parts) == 1 else tr.concat(parts, axis=-1)
        w_rows.append(full_row)
        if rescale_inv and ell > mmax:
            scale = math.sqrt(float(2 * ell + 1) / float(2 * mmax + 1))
            winv_cols.append(full_row * scale)
        else:
            winv_cols.append(full_row)

    for ell in range(lmax + 1):
        _emit_row(ell, 0)
    for m in range(1, mmax + 1):
        for ell in range(m, lmax + 1):
            _emit_row(ell, m)
        for ell in range(m, lmax + 1):
            _emit_row(ell, -m)

    wigner_m_l = _stack_list(tr, w_rows, axis=1)  # (E, M, L)
    wigner_inv_l_m = _stack_list(tr, winv_cols, axis=2)  # (E, L, M)
    return wigner_m_l, wigner_inv_l_m


def m_major_sizes(lmax: int, mmax: int) -> tuple[list[int], list[int]]:
    """Return ``(m_size, m_split_sizes)`` matching ``CoefficientMapping``."""
    m_size = [lmax + 1 - m for m in range(mmax + 1)]
    m_split_sizes = [m_size[0]] + [2 * s for s in m_size[1:]]
    return m_size, m_split_sizes


def coefficient_mapping_perm(lmax: int, mmax: int) -> np.ndarray:
    """Return permutation ``order`` of length ``M_size`` mapping L-major reduced indices to M-major."""
    l_harm = []
    m_comp = []
    for ell in range(lmax + 1):
        mm = min(mmax, ell)
        for m in range(-mm, mm + 1):
            l_harm.append(ell)
            m_comp.append(m)
    order: list[int] = []
    for m in range(mmax + 1):
        for idx, (ell, mc) in enumerate(zip(l_harm, m_comp)):
            if mc == m:
                order.append(idx)
        if m != 0:
            for idx, (ell, mc) in enumerate(zip(l_harm, m_comp)):
                if mc == -m:
                    order.append(idx)
    return np.array(order, dtype=np.int64)


# ---------------------------------------------------------------------------
# Radial basis, envelope, LayerNorm, and RadialMLP
# ---------------------------------------------------------------------------


def polynomial_envelope(
    tr: typing.Any, d_scaled: typing.Any, exponent: int = 5, *, dt: str
) -> typing.Any:
    """Exact ``fairchem.core.models.uma.nn.radial.PolynomialEnvelope``."""
    p = float(exponent)
    a = -(p + 1.0) * (p + 2.0) * 0.5
    b = p * (p + 2.0)
    c = -p * (p + 1.0) * 0.5
    dp = d_scaled
    for _ in range(exponent - 1):
        dp = dp * d_scaled
    env_val = 1.0 + dp * (a + d_scaled * (b + c * d_scaled))
    return tr.where(d_scaled < 1.0, env_val, tr.asarray(0.0, dtype=dt))


def gaussian_smearing(
    tr: typing.Any,
    dist: typing.Any,
    offset: np.ndarray,
    coeff: float,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Exact ``GaussianSmearing``: ``exp(coeff * (dist[:, None] - offset[None, :])**2)``."""
    dr = dist[:, None] - tr.asarray(offset.astype(np_dt), dtype=dt)[None, :]
    return tr.exp(float(coeff) * (dr * dr))


def layer_norm_1d(
    tr: typing.Any,
    x: typing.Any,
    weight: np.ndarray | None,
    bias: np.ndarray | None,
    *,
    eps: float = 1e-5,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Exact PyTorch ``nn.LayerNorm`` over the last axis."""
    mean = tr.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = tr.mean(xc * xc, axis=-1, keepdims=True)
    out = xc / tr.sqrt(var + float(eps))
    if weight is not None:
        out = out * tr.asarray(weight.astype(np_dt), dtype=dt)
    if bias is not None:
        out = out + tr.asarray(bias.astype(np_dt), dtype=dt)
    return out


def extract_radial_mlp(rad_mlp: typing.Any) -> list[dict[str, typing.Any]]:
    """Extract PyTorch ``RadialMLP`` / ``RadialFunction`` into pure-NumPy layer specs."""
    from torch import nn

    seq = rad_mlp.net if hasattr(rad_mlp, "net") else rad_mlp
    ops: list[dict[str, typing.Any]] = []
    for mod in seq:
        if isinstance(mod, nn.Linear):
            ops.append(
                {
                    "kind": "linear",
                    "w_t": np.ascontiguousarray(
                        mod.weight.detach().cpu().numpy().T.astype(np.float64)
                    ),
                    "b": (
                        np.ascontiguousarray(
                            mod.bias.detach().cpu().numpy().astype(np.float64)
                        )
                        if mod.bias is not None
                        else None
                    ),
                }
            )
        elif isinstance(mod, nn.LayerNorm):
            ops.append(
                {
                    "kind": "layernorm",
                    "w": (
                        np.ascontiguousarray(
                            mod.weight.detach().cpu().numpy().astype(np.float64)
                        )
                        if mod.weight is not None
                        else None
                    ),
                    "b": (
                        np.ascontiguousarray(
                            mod.bias.detach().cpu().numpy().astype(np.float64)
                        )
                        if mod.bias is not None
                        else None
                    ),
                    "eps": float(mod.eps),
                }
            )
        elif isinstance(mod, nn.SiLU):
            ops.append({"kind": "silu"})
        else:
            raise TypeError(f"Unsupported layer inside RadialMLP: {type(mod).__name__}")
    return ops


def eval_radial_mlp(
    tr: typing.Any,
    x: typing.Any,
    ops: list[dict[str, typing.Any]],
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    h = x
    for op in ops:
        k = op["kind"]
        if k == "linear":
            h = tr.matmul(h, tr.asarray(op["w_t"].astype(np_dt), dtype=dt))
            if op["b"] is not None:
                h = h + tr.asarray(op["b"].astype(np_dt), dtype=dt)
        elif k == "layernorm":
            h = layer_norm_1d(
                tr, h, op["w"], op["b"], eps=op["eps"], np_dt=np_dt, dt=dt
            )
        elif k == "silu":
            h = silu(tr, h)
        else:
            raise ValueError(f"Unknown RadialMLP op: {k!r}")
    return h


# ---------------------------------------------------------------------------
# Equivariant Normalization Layers (exact match to fairchem layer_norm.py)
# ---------------------------------------------------------------------------


def extract_equivariant_norm(norm_mod: typing.Any) -> dict[str, typing.Any]:
    """Extract any FAIRChem equivariant norm module into a pure-NumPy spec."""
    cls = type(norm_mod).__name__
    spec: dict[str, typing.Any] = {
        "class": cls,
        "lmax": int(norm_mod.lmax),
        "num_channels": int(norm_mod.num_channels),
        "eps": float(norm_mod.eps),
        "affine": bool(norm_mod.affine),
        "normalization": str(norm_mod.normalization),
    }
    if norm_mod.affine and getattr(norm_mod, "affine_weight", None) is not None:
        spec["affine_weight"] = np.ascontiguousarray(
            norm_mod.affine_weight.detach().cpu().numpy().astype(np.float64)
        )
    else:
        spec["affine_weight"] = None
    if norm_mod.affine and getattr(norm_mod, "affine_bias", None) is not None:
        spec["affine_bias"] = np.ascontiguousarray(
            norm_mod.affine_bias.detach().cpu().numpy().astype(np.float64)
        )
    else:
        spec["affine_bias"] = None

    if cls == "EquivariantRMSNormArraySphericalHarmonicsV2":
        spec["centering"] = bool(norm_mod.centering)
        spec["std_balance_degrees"] = bool(norm_mod.std_balance_degrees)
    elif cls == "EquivariantLayerNormArraySphericalHarmonics":
        spec["std_balance_degrees"] = bool(norm_mod.std_balance_degrees)
        spec["norm_l0_w"] = (
            np.ascontiguousarray(
                norm_mod.norm_l0.weight.detach().cpu().numpy().astype(np.float64)
            )
            if norm_mod.norm_l0.weight is not None
            else None
        )
        spec["norm_l0_b"] = (
            np.ascontiguousarray(
                norm_mod.norm_l0.bias.detach().cpu().numpy().astype(np.float64)
            )
            if norm_mod.norm_l0.bias is not None
            else None
        )
    return spec


def eval_equivariant_norm(
    tr: typing.Any,
    x: typing.Any,
    spec: dict[str, typing.Any],
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Apply an exact FAIRChem equivariant normalization layer to ``x`` ``(N, (lmax+1)^2, C)``."""
    cls = spec["class"]
    lmax = spec["lmax"]
    eps = spec["eps"]
    norm_mode = spec["normalization"]
    affine = spec["affine"]
    aw = spec["affine_weight"]
    ab = spec["affine_bias"]

    if cls == "EquivariantRMSNormArraySphericalHarmonicsV2":
        feat = x
        if spec["centering"]:
            f0 = feat[:, 0:1, :]
            f0 = f0 - tr.mean(f0, axis=2, keepdims=True)
            if lmax > 0:
                feat = tr.concat([f0, feat[:, 1:, :]], axis=1)
            else:
                feat = f0

        f_sq = feat * feat
        if norm_mode == "norm":
            fn = tr.sum(f_sq, axis=1, keepdims=True)
        elif spec["std_balance_degrees"]:
            bw = np.zeros(((lmax + 1) ** 2,), dtype=np.float64)
            for lval in range(lmax + 1):
                s = lval * lval
                length = 2 * lval + 1
                bw[s : s + length] = 1.0 / (float(length) * float(lmax + 1))
            fn = tr.sum(
                f_sq * tr.asarray(bw.astype(np_dt), dtype=dt)[None, :, None],
                axis=1,
                keepdims=True,
            )
        else:
            fn = tr.mean(f_sq, axis=1, keepdims=True)

        fn = 1.0 / tr.sqrt(tr.mean(fn, axis=2, keepdims=True) + eps)

        if affine and aw is not None:
            expand_idx = [lval for lval in range(lmax + 1) for _ in range(2 * lval + 1)]
            w_exp = np.ascontiguousarray(aw[expand_idx])  # ((lmax+1)^2, C)
            fn = fn * tr.asarray(w_exp.astype(np_dt), dtype=dt)[None, :, :]

        out = feat * fn
        if affine and spec["centering"] and ab is not None:
            o0 = out[:, 0:1, :] + tr.asarray(ab.astype(np_dt), dtype=dt)[None, None, :]
            if lmax > 0:
                out = tr.concat([o0, out[:, 1:, :]], axis=1)
            else:
                out = o0
        return out

    if cls == "EquivariantLayerNormArray":
        parts = []
        for lval in range(lmax + 1):
            s = lval * lval
            e = (lval + 1) ** 2
            f = x[:, s:e, :]
            if lval == 0:
                f = f - tr.mean(f, axis=2, keepdims=True)
            f_sq = f * f
            fn = (
                tr.sum(f_sq, axis=1, keepdims=True)
                if norm_mode == "norm"
                else tr.mean(f_sq, axis=1, keepdims=True)
            )
            fn = 1.0 / tr.sqrt(tr.mean(fn, axis=2, keepdims=True) + eps)
            if affine and aw is not None:
                fn = fn * tr.asarray(aw[lval].astype(np_dt), dtype=dt)[None, None, :]
            f = f * fn
            if affine and lval == 0 and ab is not None:
                f = f + tr.asarray(ab.astype(np_dt), dtype=dt)[None, None, :]
            parts.append(f)
        return parts[0] if len(parts) == 1 else tr.concat(parts, axis=1)

    if cls == "EquivariantLayerNormArraySphericalHarmonics":
        parts = [
            layer_norm_1d(
                tr,
                x[:, 0:1, :],
                spec["norm_l0_w"],
                spec["norm_l0_b"],
                eps=eps,
                np_dt=np_dt,
                dt=dt,
            )
        ]
        if lmax > 0:
            f_hi = x[:, 1:, :]
            f_sq = f_hi * f_hi
            if norm_mode == "norm":
                fn = tr.sum(f_sq, axis=1, keepdims=True)
            elif spec["std_balance_degrees"]:
                bw = np.zeros(((lmax + 1) ** 2 - 1,), dtype=np.float64)
                for lval in range(1, lmax + 1):
                    s = lval * lval - 1
                    length = 2 * lval + 1
                    bw[s : s + length] = 1.0 / (float(length) * float(lmax))
                fn = tr.sum(
                    f_sq * tr.asarray(bw.astype(np_dt), dtype=dt)[None, :, None],
                    axis=1,
                    keepdims=True,
                )
            else:
                fn = tr.mean(f_sq, axis=1, keepdims=True)
            fn = 1.0 / tr.sqrt(tr.mean(fn, axis=2, keepdims=True) + eps)
            for lval in range(1, lmax + 1):
                s = lval * lval
                e = (lval + 1) ** 2
                f = x[:, s:e, :]
                scale = fn
                if affine and aw is not None:
                    scale = (
                        scale
                        * tr.asarray(aw[lval - 1].astype(np_dt), dtype=dt)[
                            None, None, :
                        ]
                    )
                parts.append(f * scale)
        return parts[0] if len(parts) == 1 else tr.concat(parts, axis=1)

    if cls == "EquivariantRMSNormArraySphericalHarmonics":
        f_sq = x * x
        fn = (
            tr.sum(f_sq, axis=1, keepdims=True)
            if norm_mode == "norm"
            else tr.mean(f_sq, axis=1, keepdims=True)
        )
        fn = 1.0 / tr.sqrt(tr.mean(fn, axis=2, keepdims=True) + eps)
        if affine and aw is not None:
            expand_idx = [lval for lval in range(lmax + 1) for _ in range(2 * lval + 1)]
            w_exp = np.ascontiguousarray(aw[expand_idx])
            fn = fn * tr.asarray(w_exp.astype(np_dt), dtype=dt)[None, :, :]
        return x * fn

    raise ValueError(f"Unsupported FAIRChem equivariant norm class: {cls!r}")


# ---------------------------------------------------------------------------
# Linear / MOLE weight extraction & evaluation
# ---------------------------------------------------------------------------


def extract_linear_or_mole(mod: typing.Any) -> dict[str, typing.Any]:
    """Extract either a standard ``nn.Linear`` or a FAIRChem ``MOLE`` expert linear layer."""
    if hasattr(mod, "weights") and hasattr(mod, "num_experts"):
        # MOLE layer: weights shape (K, out, in) -> transpose to (K, in, out)
        w = mod.weights.detach().cpu().numpy().astype(np.float64)
        w_t = np.ascontiguousarray(np.transpose(w, (0, 2, 1)))
        b = (
            np.ascontiguousarray(mod.bias.detach().cpu().numpy().astype(np.float64))
            if getattr(mod, "bias", None) is not None
            else None
        )
        return {"is_mole": True, "w_t": w_t, "b": b}
    w_t = np.ascontiguousarray(mod.weight.detach().cpu().numpy().T.astype(np.float64))
    b = (
        np.ascontiguousarray(mod.bias.detach().cpu().numpy().astype(np.float64))
        if getattr(mod, "bias", None) is not None
        else None
    )
    return {"is_mole": False, "w_t": w_t, "b": b}


def eval_linear_or_mole(
    tr: typing.Any,
    x: typing.Any,
    spec: dict[str, typing.Any],
    mole_pi: typing.Any | None,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Evaluate a dense ``nn.Linear`` or a ``MOLE`` expert blend ``W_eff = sum_k pi[k] * W_k``."""
    if spec["is_mole"]:
        assert mole_pi is not None, (
            "MOLE layer requires expert mixing coefficients mole_pi"
        )
        w_bank = tr.asarray(spec["w_t"].astype(np_dt), dtype=dt)  # (K, in, out)
        w_eff = tr.sum(mole_pi[:, None, None] * w_bank, axis=0)  # (in, out)
    else:
        w_eff = tr.asarray(spec["w_t"].astype(np_dt), dtype=dt)  # (in, out)
    out = tr.matmul(x, w_eff)
    if spec["b"] is not None:
        out = out + tr.asarray(spec["b"].astype(np_dt), dtype=dt)
    return out


# ---------------------------------------------------------------------------
# SO(2) Convolution & SO(3) Linear
# ---------------------------------------------------------------------------


def extract_so2_conv(conv: typing.Any) -> dict[str, typing.Any]:
    """Extract an ``SO2_Convolution`` (with optional ``RadialMLP`` and ``MOLE`` layers)."""
    lmax = int(conv.lmax) if hasattr(conv, "lmax") else int(max(conv.lmax_list))
    mmax = int(conv.mmax) if hasattr(conv, "mmax") else int(max(conv.mmax_list))
    m_size, m_split_sizes = m_major_sizes(lmax, mmax)
    fc_m0 = extract_linear_or_mole(conv.fc_m0)
    so2_m = [extract_linear_or_mole(mod.fc) for mod in conv.so2_m_conv]
    rad_ops = (
        extract_radial_mlp(conv.rad_func)
        if getattr(conv, "rad_func", None) is not None
        else None
    )
    in_m0 = int(fc_m0["w_t"].shape[-2])
    edge_split_sizes = [in_m0] + [int(m_spec["w_t"].shape[-2]) for m_spec in so2_m]
    return {
        "lmax": lmax,
        "mmax": mmax,
        "sphere_channels": int(conv.sphere_channels),
        "m_output_channels": int(conv.m_output_channels),
        "extra_m0_output_channels": (
            int(conv.extra_m0_output_channels)
            if getattr(conv, "extra_m0_output_channels", None) is not None
            else None
        ),
        "m_size": m_size,
        "m_split_sizes": m_split_sizes,
        "edge_split_sizes": edge_split_sizes,
        "fc_m0": fc_m0,
        "so2_m": so2_m,
        "rad_ops": rad_ops,
    }


def eval_so2_conv_m_major(
    tr: typing.Any,
    x_m: typing.Any,
    x_edge: typing.Any | None,
    spec: dict[str, typing.Any],
    mole_pi: typing.Any | None,
    *,
    np_dt: typing.Any,
    dt: str,
) -> tuple[typing.Any, typing.Any | None]:
    """Evaluate ``SO2_Convolution`` on M-major tensor ``x_m`` ``(E, M_size, C_in)``.

    Returns ``(out_m_major, x_0_extra_or_None)``.
    """
    n_edges = x_m.shape[0]
    m_out = spec["m_output_channels"]
    m_splits = spec["m_split_sizes"]
    e_splits = spec["edge_split_sizes"]

    rad = None
    if spec["rad_ops"] is not None:
        assert x_edge is not None
        rad = eval_radial_mlp(tr, x_edge, spec["rad_ops"], np_dt=np_dt, dt=dt)

    # m = 0
    s0 = m_splits[0]
    x_0 = tr.reshape(x_m[:, 0:s0, :], (n_edges, e_splits[0]))
    if rad is not None:
        x_0 = x_0 * rad[:, 0 : e_splits[0]]
    x_0 = eval_linear_or_mole(tr, x_0, spec["fc_m0"], mole_pi, np_dt=np_dt, dt=dt)

    extra_c = spec["extra_m0_output_channels"]
    x_0_extra = None
    if extra_c is not None:
        x_0_extra = x_0[:, 0:extra_c]
        x_0 = x_0[:, extra_c:]
    out_parts = [tr.reshape(x_0, (n_edges, s0, m_out))]

    # m = 1..mmax
    m_off = s0
    r_off = e_splits[0]
    for m_idx, fc_m in enumerate(spec["so2_m"]):
        sm_tot = m_splits[m_idx + 1]  # 2 * num_l
        num_l = sm_tot // 2
        in_c = e_splits[m_idx + 1]
        xm = tr.reshape(x_m[:, m_off : m_off + sm_tot, :], (n_edges, 2, in_c))
        if rad is not None:
            xm = xm * rad[:, r_off : r_off + in_c][:, None, :]
        # Apply linear / MOLE to (E, 2, in_c) -> (E, 2, 2 * out_half)
        out_half = num_l * m_out
        ym = eval_linear_or_mole(
            tr,
            tr.reshape(xm, (n_edges * 2, in_c)),
            fc_m,
            mole_pi,
            np_dt=np_dt,
            dt=dt,
        )
        ym = tr.reshape(ym, (n_edges, 2, 2, out_half))
        # Exact SO(2) complex multiply:
        #   x_r_0 = ym[:, 0, 0, :], x_i_0 = ym[:, 0, 1, :]
        #   x_r_1 = ym[:, 1, 0, :], x_i_1 = ym[:, 1, 1, :]
        #   out_r = x_r_0 - x_i_1,  out_i = x_r_1 + x_i_0
        out_r = ym[:, 0, 0, :] - ym[:, 1, 1, :]
        out_i = ym[:, 1, 0, :] + ym[:, 0, 1, :]
        out_parts.append(tr.reshape(out_r, (n_edges, num_l, m_out)))
        out_parts.append(tr.reshape(out_i, (n_edges, num_l, m_out)))
        m_off += sm_tot
        r_off += in_c

    out_m = out_parts[0] if len(out_parts) == 1 else tr.concat(out_parts, axis=1)
    return out_m, x_0_extra


def extract_so3_linear(lin: typing.Any) -> dict[str, typing.Any]:
    """Extract ``SO3_Linear`` or ``SO3_LinearV2`` weights ``(lmax+1, in, out)`` and ``bias``."""
    w = lin.weight.detach().cpu().numpy().astype(np.float64)  # (lmax+1, out, in)
    w_t = np.ascontiguousarray(np.transpose(w, (0, 2, 1)))  # (lmax+1, in, out)
    b = (
        np.ascontiguousarray(lin.bias.detach().cpu().numpy().astype(np.float64))
        if getattr(lin, "bias", None) is not None
        else None
    )
    return {"lmax": int(lin.lmax), "w_t": w_t, "b": b}


def eval_so3_linear(
    tr: typing.Any,
    x: typing.Any,
    spec: dict[str, typing.Any],
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Apply ``SO3_Linear`` / ``SO3_LinearV2`` to L-major ``x`` ``(N, (lmax+1)^2, C_in)``."""
    lmax = spec["lmax"]
    w_t = spec["w_t"]
    parts = []
    for ell in range(lmax + 1):
        s = ell * ell
        e = (ell + 1) ** 2
        xl = x[:, s:e, :]  # (N, 2*ell+1, C_in)
        yl = tr.matmul(xl, tr.asarray(w_t[ell].astype(np_dt), dtype=dt))
        if ell == 0 and spec["b"] is not None:
            yl = yl + tr.asarray(spec["b"].astype(np_dt), dtype=dt)[None, None, :]
        parts.append(yl)
    return parts[0] if len(parts) == 1 else tr.concat(parts, axis=1)


# ---------------------------------------------------------------------------
# GateActivation & S2 / SeparableS2 Activation
# ---------------------------------------------------------------------------


def gate_activation_m_major(
    tr: typing.Any,
    gating_scalars: typing.Any,
    x_m: typing.Any,
    lmax: int,
    mmax: int,
    num_channels: int,
    *,
    m_prime: bool = True,
) -> typing.Any:
    """Exact ``GateActivation`` for both M-major (``m_prime=True``) and L-major (``m_prime=False``)."""
    n_rows = x_m.shape[0]
    gates = tr.reshape(sigmoid(tr, gating_scalars), (n_rows, lmax, num_channels))
    s0 = silu(tr, x_m[:, 0:1, :])

    if m_prime:
        # M-major:
        #   m=0: idx 0 is l=0, idx 1..lmax are l=1..lmax (gate indices 0..lmax-1)
        #   m>=1: two blocks (real, imag) each of l=m..lmax (gate indices m-1..lmax-1)
        parts = [s0]
        if lmax >= 1:
            parts.append(x_m[:, 1 : lmax + 1, :] * gates)
        off = lmax + 1
        for m in range(1, mmax + 1):
            cnt = lmax - m + 1
            g_m = gates[:, m - 1 : lmax, :]
            parts.append(x_m[:, off : off + cnt, :] * g_m)
            parts.append(x_m[:, off + cnt : off + 2 * cnt, :] * g_m)
            off += 2 * cnt
        return tr.concat(parts, axis=1)

    # L-major: for l = 1..lmax, slice of length min(2*l+1, 2*mmax+1) gets gate[:, l-1:l, :]
    parts = [s0]
    off = 1
    for ell in range(1, lmax + 1):
        cnt = min(2 * ell + 1, 2 * mmax + 1)
        parts.append(x_m[:, off : off + cnt, :] * gates[:, ell - 1 : ell, :])
        off += cnt
    return tr.concat(parts, axis=1)


def s2_activation(
    tr: typing.Any,
    x: typing.Any,
    to_grid_2d: np.ndarray,
    from_grid_2d: np.ndarray,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Exact ``S2Activation`` / ``S2Activation_M``: ``from_grid @ silu(to_grid @ x)``."""
    # x: (B, K, C), to_grid_2d: (G, K), from_grid_2d: (K, G)
    x_perm = tr.permute_dims(x, (0, 2, 1))  # (B, C, K)
    # (B, C, K) @ (K, G) -> (B, C, G)
    x_grid = silu(
        tr, tr.matmul(x_perm, tr.asarray(to_grid_2d.T.astype(np_dt), dtype=dt))
    )
    # (B, C, G) @ (G, K) -> (B, C, K) -> (B, K, C)
    out = tr.matmul(x_grid, tr.asarray(from_grid_2d.T.astype(np_dt), dtype=dt))
    return tr.permute_dims(out, (0, 2, 1))


def separable_s2_activation(
    tr: typing.Any,
    input_scalars: typing.Any,
    x: typing.Any,
    to_grid_2d: np.ndarray,
    from_grid_2d: np.ndarray,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Exact ``SeparableS2Activation`` / ``SeparableS2Activation_M``."""
    out_s = tr.reshape(silu(tr, input_scalars), (x.shape[0], 1, x.shape[2]))
    out_t = s2_activation(tr, x, to_grid_2d, from_grid_2d, np_dt=np_dt, dt=dt)
    if x.shape[1] > 1:
        return tr.concat([out_s, out_t[:, 1:, :]], axis=1)
    return out_s


def extract_so3_grid_mats(
    so3_grid: typing.Any, *, to_m: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Extract flattened 2D ``(to_grid_2d, from_grid_2d)`` matrices ``(G, K)`` and ``(K, G)``."""
    tg = (
        so3_grid.get_to_grid_mat(None).detach().cpu().numpy().astype(np.float64)
    )  # (lat, lon, K)
    fg = (
        so3_grid.get_from_grid_mat(None).detach().cpu().numpy().astype(np.float64)
    )  # (lat, lon, K)
    g_size = tg.shape[0] * tg.shape[1]
    k_size = tg.shape[2]
    tg_2d = tg.reshape(g_size, k_size)  # (G, K)
    fg_2d = fg.reshape(g_size, k_size).T  # (K, G)
    if to_m is not None:
        # Transform from L-major to M-major:
        #   to_grid_m[g, j] = sum_i to_m[j, i] * to_grid[g, i] = (tg_2d @ to_m.T)
        #   from_grid_m[j, g] = sum_i to_m[j, i] * from_grid[i, g] = (to_m @ fg_2d)
        tg_2d = tg_2d @ to_m.T
        fg_2d = to_m @ fg_2d
    return np.ascontiguousarray(tg_2d), np.ascontiguousarray(fg_2d)


# ---------------------------------------------------------------------------
# Sequential MLP helpers (GridAtomwise, Energy Head, Routing MLP)
# ---------------------------------------------------------------------------


def extract_sequential_mlp(seq: typing.Any) -> list[dict[str, typing.Any]]:
    """Extract a PyTorch ``nn.Sequential`` of Linear / SiLU / LayerNorm into pure-NumPy specs."""
    from torch import nn

    if isinstance(seq, nn.Linear):
        return [
            {
                "kind": "linear",
                "w_t": np.ascontiguousarray(
                    seq.weight.detach().cpu().numpy().T.astype(np.float64)
                ),
                "b": (
                    np.ascontiguousarray(
                        seq.bias.detach().cpu().numpy().astype(np.float64)
                    )
                    if seq.bias is not None
                    else None
                ),
            }
        ]
    return extract_radial_mlp(seq)


def eval_sequential_mlp(
    tr: typing.Any,
    x: typing.Any,
    ops: list[dict[str, typing.Any]],
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    return eval_radial_mlp(tr, x, ops, np_dt=np_dt, dt=dt)


# ---------------------------------------------------------------------------
# Checkpoint loading & task normalizer/reference extraction helpers
# ---------------------------------------------------------------------------


def unwrap_fairchem_checkpoint(
    source: typing.Any,
    *,
    frontend: str,
    hf_repo: str,
    use_ema: bool = True,
) -> tuple[typing.Any, typing.Any | None, str]:
    """Load a FAIRChem ``.pt``/``.ckpt`` file or unwrap a live PyTorch model / calculator.

    Returns ``(model, checkpoint_or_None, label)``.
    """
    from pathlib import Path

    # Already a live PyTorch module or FAIRChemCalculator / MLIPPredictUnit
    if hasattr(source, "predictor") and hasattr(source.predictor, "model"):
        return source.predictor.model, None, f"{frontend} (FAIRChemCalculator)"
    if hasattr(source, "model") and hasattr(source.model, "backbone"):
        return source.model, None, f"{frontend} (PredictUnit)"
    if hasattr(source, "backbone") and hasattr(source, "output_heads"):
        return source, None, f"{frontend} (HydraModel)"
    if isinstance(source, tuple) and len(source) == 2 and hasattr(source[0], "blocks"):
        return source, None, f"{frontend} (backbone+head)"
    if hasattr(source, "blocks") and hasattr(source, "sphere_embedding"):
        return source, None, f"{frontend} (backbone)"

    p = Path(str(source).strip())
    if not p.is_file():
        raise FileNotFoundError(
            f"FAIRChem '{frontend}' checkpoint file not found: '{p}'. "
            f"Official Meta FAIR checkpoints are hosted on Hugging Face ({hf_repo}, "
            "requires `huggingface-cli login` and access approval). Download the `.pt` "
            "checkpoint locally and pass its path, or pass a live `fairchem.core` model."
        )

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"Loading '{frontend}' PyTorch checkpoint '{p}' requires 'torch' and 'fairchem-core' "
            "(pip install torch fairchem-core)."
        ) from exc

    raw = torch.load(str(p), map_location="cpu", weights_only=False)

    # Case 1: Official fairchem-core v2 MLIPInferenceCheckpoint
    if hasattr(raw, "model_config") and hasattr(raw, "model_state_dict"):
        try:
            from fairchem.core.units.mlip_unit.utils import load_inference_model
        except ImportError as exc:
            raise ImportError(
                f"Loading FAIRChem MLIPInferenceCheckpoint '{p}' requires 'fairchem-core' "
                "(pip install fairchem-core)."
            ) from exc
        ema_ok = bool(use_ema and getattr(raw, "ema_state_dict", None))
        model, ckpt = load_inference_model(
            str(p),
            use_ema=ema_ok,
            return_checkpoint=True,
            preloaded_checkpoint=raw,
        )
        # Unwrap AveragedModel if use_ema=True
        if hasattr(model, "module"):
            model = model.module
        model.eval()
        return model, ckpt, p.name

    # Case 2: Raw dict saved with torch.save({"model": ..., ...}) or {"config": ..., "state_dict": ...}
    if isinstance(raw, dict):
        if "model" in raw and hasattr(raw["model"], "parameters"):
            m = raw["model"]
            m.eval()
            return m, raw, p.name
        if "backbone" in raw and "head" in raw:
            raw["backbone"].eval()
            raw["head"].eval()
            return (raw["backbone"], raw["head"]), raw, p.name
        if "model_config" in raw and (
            "ema_state_dict" in raw or "model_state_dict" in raw
        ):
            try:
                import hydra
                from fairchem.core.common.utils import load_state_dict
            except ImportError as exc:
                raise ImportError(
                    f"Loading FAIRChem checkpoint dict '{p}' requires 'fairchem-core' and 'hydra-core'."
                ) from exc
            model = hydra.utils.instantiate(raw["model_config"])
            sd = (
                raw.get("ema_state_dict")
                if use_ema and raw.get("ema_state_dict")
                else raw["model_state_dict"]
            )
            load_state_dict(model, sd, strict=False)
            model.eval()
            return model, raw, p.name

    # Case 3: Direct pickled nn.Module
    if hasattr(raw, "parameters"):
        raw.eval()
        return raw, None, p.name

    raise ValueError(
        f"Unrecognized FAIRChem '{frontend}' checkpoint structure in '{p}' "
        f"(type {type(raw).__name__}). Expected a fairchem MLIPInferenceCheckpoint, "
        "HydraModel, or (backbone, head) checkpoint."
    )


def extract_task_energy_scaling(
    checkpoint: typing.Any | None,
    *,
    task_name: str | None = None,
    dataset_name: str | None = None,
    z_arr: np.ndarray,
) -> tuple[float, float, np.ndarray | None]:
    """Extract ``(norm_mean, norm_std, elem_ref_per_species)`` from a FAIRChem checkpoint's tasks."""
    if checkpoint is None:
        return 0.0, 1.0, None
    tasks_cfg = getattr(checkpoint, "tasks_config", None)
    if tasks_cfg is None and isinstance(checkpoint, dict):
        tasks_cfg = checkpoint.get("tasks_config")
    if not tasks_cfg:
        return 0.0, 1.0, None

    try:
        import hydra
    except ImportError:
        return 0.0, 1.0, None

    tasks = [hydra.utils.instantiate(tc) for tc in tasks_cfg]
    energy_tasks = [t for t in tasks if getattr(t, "property", None) == "energy"]
    if not energy_tasks:
        return 0.0, 1.0, None

    chosen = energy_tasks[0]
    for t in energy_tasks:
        t_datasets = list(getattr(t, "datasets", []) or [])
        if task_name is not None and (t.name == task_name or task_name in t_datasets):
            chosen = t
            break
        if dataset_name is not None and dataset_name in t_datasets:
            chosen = t
            break

    norm_mean = 0.0
    norm_std = 1.0
    normalizer = getattr(chosen, "normalizer", None)
    if normalizer is not None:
        norm_mean = float(normalizer.mean.detach().cpu().item())
        norm_std = float(normalizer.rmsd.detach().cpu().item())

    elem_ref = None
    er = getattr(chosen, "element_references", None)
    if er is not None and hasattr(er, "element_references"):
        full_ref = (
            er.element_references.detach().cpu().numpy().astype(np.float64).reshape(-1)
        )
        elem_ref = np.ascontiguousarray(full_ref[z_arr])

    return norm_mean, norm_std, elem_ref


# ---------------------------------------------------------------------------
# Shared eSEN / UMA (eSCNMDBackbone & eSCNMDMoeBackbone) extractor + tracer
# ---------------------------------------------------------------------------


def _find_energy_head(model: typing.Any, head_name: str | None = None) -> typing.Any:
    """Locate the scalar energy head on a FAIRChem HydraModel or ``(backbone, head)`` pair."""
    if isinstance(model, tuple) and len(model) == 2:
        return model[1]
    heads = getattr(model, "output_heads", None)
    if heads is None:
        raise ValueError(
            "FAIRChem model has no 'output_heads'. Pass a HydraModel, MLIPInferenceCheckpoint, "
            "or a (backbone, energy_head) tuple."
        )
    if head_name is not None:
        if head_name in heads:
            return heads[head_name]
        raise ValueError(
            f"Requested head '{head_name}' not found in model.output_heads={list(heads.keys())}."
        )
    # Prefer energy / efs heads
    for k, h in heads.items():
        if hasattr(h, "energy_block") and ("energy" in k.lower() or "efs" in k.lower()):
            return h
    for h in heads.values():
        if hasattr(h, "energy_block"):
            return h
    raise ValueError(
        f"No energy head with 'energy_block' found in model.output_heads={list(heads.keys())}."
    )


def extract_escn_ir(
    source: typing.Any,
    *,
    frontend: str,
    hf_repo: str,
    species: typing.Sequence[str] | None = None,
    charge: int = 0,
    spin: int | None = None,
    dataset: str | None = None,
    head_name: str | None = None,
    use_ema: bool = True,
) -> dict[str, typing.Any]:
    """Extract a real FAIRChem ``eSCNMDBackbone`` (eSEN) or ``eSCNMDMoeBackbone`` (UMA) into pure NumPy."""
    import ase.data
    import torch

    model, ckpt, label = unwrap_fairchem_checkpoint(
        source, frontend=frontend, hf_repo=hf_repo, use_ema=use_ema
    )
    if isinstance(model, tuple):
        backbone, head = model
    else:
        backbone = model.backbone
        head = _find_energy_head(model, head_name=head_name)

    backbone.eval()
    head.eval()

    max_num_elements = int(backbone.max_num_elements)
    if species is None:
        max_z = min(max_num_elements - 1, len(ase.data.chemical_symbols) - 1)
        active_species = tuple(ase.data.chemical_symbols[1 : max_z + 1])
    else:
        active_species = tuple(species)
    z_arr = np.array(
        [ase.data.atomic_numbers[s] for s in active_species], dtype=np.int64
    )
    if int(z_arr.max()) >= max_num_elements:
        raise ValueError(
            f"Requested species atomic number {int(z_arr.max())} >= max_num_elements={max_num_elements}."
        )

    lmax = int(backbone.lmax)
    mmax = int(backbone.mmax)
    sphere_channels = int(backbone.sphere_channels)
    hidden_channels = int(backbone.hidden_channels)
    cutoff = float(backbone.cutoff)

    # Resolve dataset & default spin (OMOL uses spin=1 by default, others 0)
    use_dataset_emb = bool(backbone.use_dataset_embedding)
    chosen_dataset = dataset
    if use_dataset_emb:
        dm = dict(backbone.dataset_mapping)
        if chosen_dataset is None:
            chosen_dataset = next(iter(dm.keys()))
        elif chosen_dataset not in dm:
            raise ValueError(
                f"Dataset '{chosen_dataset}' not in backbone.dataset_mapping={sorted(dm.keys())}."
            )
    resolved_spin = (
        (1 if chosen_dataset == "omol" else 0) if spin is None else int(spin)
    )

    # Compute exact constant csd_mixed_emb vector (C,) in float64
    with torch.no_grad():
        dev = next(backbone.parameters()).device
        chg_t = torch.tensor([int(charge)], dtype=torch.long, device=dev)
        spn_t = torch.tensor([resolved_spin], dtype=torch.long, device=dev)
        ds_arg = [chosen_dataset] if use_dataset_emb else None
        csd_vec = (
            backbone.csd_embedding(chg_t, spn_t, ds_arg)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
            .reshape(-1)
        )

    # Extract MoLE routing metadata if this is an eSCNMDMoeBackbone (UMA)
    num_experts = int(getattr(backbone, "num_experts", 0))
    mole_spec: dict[str, typing.Any] | None = None
    if num_experts > 0:
        use_comp = bool(getattr(backbone, "use_composition_embedding", False))
        comp_table = None
        if use_comp and getattr(backbone, "composition_embedding", None) is not None:
            comp_full = (
                backbone.composition_embedding.weight.detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            comp_table = np.ascontiguousarray(comp_full[z_arr])
        norm_fn = getattr(backbone, "mole_expert_coefficient_norm", None)
        norm_name = getattr(norm_fn, "__name__", "_softmax")
        norm_mode = "pnorm" if "pnorm" in norm_name else "softmax"
        mole_spec = {
            "num_experts": num_experts,
            "use_composition_embedding": use_comp,
            "comp_table": comp_table,
            "routing_mlp": extract_sequential_mlp(backbone.routing_mlp),
            "norm_mode": norm_mode,
            "comp_break_extensivity": getattr(backbone, "model_id", None)
            == "UMA-S-1.2",
        }

    # Distance basis & envelope
    dist_offset = np.ascontiguousarray(
        backbone.distance_expansion.offset.detach().cpu().numpy().astype(np.float64)
    )
    dist_coeff = float(backbone.distance_expansion.coeff)
    env_exponent = round(float(backbone.envelope.p))

    # Atom & edge embeddings sliced to active species
    sphere_emb = np.ascontiguousarray(
        backbone.sphere_embedding.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float64)[z_arr]
    )
    source_emb = np.ascontiguousarray(
        backbone.source_embedding.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float64)[z_arr]
    )
    target_emb = np.ascontiguousarray(
        backbone.target_embedding.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float64)[z_arr]
    )

    # EdgeDegreeEmbedding
    ede = backbone.edge_degree_embedding
    ede_spec = {
        "rad_ops": extract_radial_mlp(ede.rad_func),
        "m0": int(ede.m_0_num_coefficients),
        "rescale_factor": float(ede.rescale_factor),
    }

    # SO3_Grid matrices
    to_m = backbone.mappingReduced.to_m.detach().cpu().numpy().astype(np.float64)
    to_grid_lmax, from_grid_lmax = extract_so3_grid_mats(backbone.SO3_grid["lmax_lmax"])
    to_grid_m, from_grid_m = extract_so3_grid_mats(
        backbone.SO3_grid["lmax_mmax"], to_m=to_m
    )

    # Message-passing blocks
    blocks_spec: list[dict[str, typing.Any]] = []
    for blk in backbone.blocks:
        ew = blk.edge_wise
        aw = blk.atom_wise
        aw_cls = type(aw).__name__
        if aw_cls == "SpectralAtomwise":
            aw_spec: dict[str, typing.Any] = {
                "kind": "spectral",
                "scalar_mlp": extract_sequential_mlp(aw.scalar_mlp),
                "so3_linear_1": extract_so3_linear(aw.so3_linear_1),
                "so3_linear_2": extract_so3_linear(aw.so3_linear_2),
            }
        elif aw_cls == "GridAtomwise":
            aw_spec = {
                "kind": "grid",
                "grid_mlp": extract_sequential_mlp(aw.grid_mlp),
            }
        else:
            raise ValueError(f"Unsupported eSCNMD atom_wise module: {aw_cls!r}")

        blocks_spec.append(
            {
                "norm_1": extract_equivariant_norm(blk.norm_1),
                "act_type": str(ew.act_type),
                "so2_conv_1": extract_so2_conv(ew.so2_conv_1),
                "so2_conv_2": extract_so2_conv(ew.so2_conv_2),
                "norm_2": extract_equivariant_norm(blk.norm_2),
                "atom_wise": aw_spec,
            }
        )

    final_norm = extract_equivariant_norm(backbone.norm)
    energy_ops = extract_sequential_mlp(head.energy_block)
    head_reduce = str(getattr(head, "reduce", "sum"))

    # Optional task normalizer & element references from checkpoint
    norm_mean, norm_std, elem_ref = extract_task_energy_scaling(
        ckpt, task_name=chosen_dataset, dataset_name=chosen_dataset, z_arr=z_arr
    )

    return {
        "label": label,
        "species": active_species,
        "cutoff": cutoff,
        "lmax": lmax,
        "mmax": mmax,
        "sphere_channels": sphere_channels,
        "hidden_channels": hidden_channels,
        "csd_vec": np.ascontiguousarray(csd_vec),
        "mole": mole_spec,
        "dist_offset": dist_offset,
        "dist_coeff": dist_coeff,
        "env_exponent": env_exponent,
        "sphere_emb": sphere_emb,
        "source_emb": source_emb,
        "target_emb": target_emb,
        "ede": ede_spec,
        "to_grid_lmax": to_grid_lmax,
        "from_grid_lmax": from_grid_lmax,
        "to_grid_m": to_grid_m,
        "from_grid_m": from_grid_m,
        "blocks": blocks_spec,
        "final_norm": final_norm,
        "energy_ops": energy_ops,
        "head_reduce": head_reduce,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "elem_ref": elem_ref,
        "charge": int(charge),
        "spin": resolved_spin,
        "charge_ch": (
            int(backbone.charge_channel_start),
            int(backbone.charge_channel_end),
        ),
        "spin_ch": (int(backbone.spin_channel_start), int(backbone.spin_channel_end)),
    }


def trace_escn_ir(
    ir: dict[str, typing.Any],
    *,
    architecture: str,
    training_level_prefix: str,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[typing.Any, typing.Any]:
    """Trace an extracted eSEN / UMA IR into a dynamic ``(N, E)`` TensorIR program."""
    from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip

    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    lmax = ir["lmax"]
    mmax = ir["mmax"]
    L_size = (lmax + 1) ** 2
    C = ir["sphere_channels"]
    H = ir["hidden_channels"]
    cutoff = float(ir["cutoff"])

    def _balance_channels(
        tr: typing.Any,
        x: typing.Any,
        start_idx: int,
        end_idx: int,
        target_val: float,
    ) -> typing.Any:
        if end_idx <= start_idx:
            return x
        l0 = x[:, 0, :]  # (N, C)
        ch_slice = l0[:, start_idx:end_idx]
        mean_ch = tr.mean(ch_slice, axis=0, keepdims=True)
        # sum(ch) = target -> ch - (sum - target)/N = ch - mean + target/N
        corrected = ch_slice - mean_ch + (target_val / float(x.shape[0]))
        parts = []
        if start_idx > 0:
            parts.append(l0[:, :start_idx])
        parts.append(corrected)
        if end_idx < C:
            parts.append(l0[:, end_idx:])
        new_l0 = tr.concat(parts, axis=-1)[:, None, :]
        if L_size > 1:
            return tr.concat([new_l0, x[:, 1:, :]], axis=1)
        return new_l0

    def energy_fn(g: EdgeGraphInputs):
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype

        csd_vec = tr.asarray(ir["csd_vec"].astype(np_dt), dtype=dt)  # (C,)

        # Optional MoLE routing (UMA)
        mole_pi = None
        if ir["mole"] is not None:
            ms = ir["mole"]
            if ms["use_composition_embedding"]:
                comp_by_atom = tr.take(
                    tr.asarray(ms["comp_table"].astype(np_dt), dtype=dt),
                    g.dst_type,
                    axis=0,
                )
                if ms["comp_break_extensivity"]:
                    comp = tr.sum(comp_by_atom, axis=0) / (float(g.n_atoms) + 1.0)
                else:
                    comp = tr.mean(comp_by_atom, axis=0)
                router_in = tr.concat([comp, csd_vec], axis=-1)[None, :]
            else:
                router_in = csd_vec[None, :]
            raw_logits = eval_sequential_mlp(
                tr, router_in, ms["routing_mlp"], np_dt=np_dt, dt=dt
            )[0]  # (K,)
            if ms["norm_mode"] == "pnorm":
                a = tr.abs(raw_logits) + 2.0
                mole_pi = a / tr.sum(a)
            else:
                shifted = raw_logits - tr.mean(raw_logits)
                ex = tr.exp(shifted)
                mole_pi = ex / tr.sum(ex) + 0.005

        # Geometry & Wigner-D rotations
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-24))
        u = g.edge_vec / r[:, None]

        w_blocks = compute_wigner_blocks_from_unit_vec(tr, u, lmax, dt=dt)
        wigner, wigner_inv = assemble_wigner_m_major(
            tr, w_blocks, lmax, mmax, dt=dt, rescale_inv=False
        )
        env = polynomial_envelope(tr, r / cutoff, exponent=ir["env_exponent"], dt=dt)
        wigner_inv_env = wigner_inv * env[:, None, None]

        # Invariant edge features
        dist_emb = gaussian_smearing(
            tr, r, ir["dist_offset"], ir["dist_coeff"], np_dt=np_dt, dt=dt
        )
        src_emb = tr.take(
            tr.asarray(ir["source_emb"].astype(np_dt), dtype=dt), g.src_type_e, axis=0
        )
        dst_emb = tr.take(
            tr.asarray(ir["target_emb"].astype(np_dt), dtype=dt), g.dst_type_e, axis=0
        )
        x_edge = tr.concat([dist_emb, src_emb, dst_emb], axis=-1)

        # Initial node embeddings
        x0 = tr.take(
            tr.asarray(ir["sphere_emb"].astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        x0 = x0 + csd_vec[None, :]
        if L_size > 1:
            x = tr.concat(
                [x0[:, None, :], tr.zeros((g.n_atoms, L_size - 1, C), dtype=dt)],
                axis=1,
            )
        else:
            x = x0[:, None, :]

        # EdgeDegreeEmbedding
        ede = ir["ede"]
        m0 = ede["m0"]
        rad_ede = tr.reshape(
            eval_radial_mlp(tr, x_edge, ede["rad_ops"], np_dt=np_dt, dt=dt),
            (g.n_edges, m0, C),
        )
        ede_msg = tr.matmul(wigner_inv_env[:, :, :m0], rad_ede) * (
            1.0 / ede["rescale_factor"]
        )
        ede_agg = tr.reshape(
            tr.scatter_add(
                tr.zeros((g.n_atoms, L_size * C), dtype=dt),
                g.dst_idx,
                tr.reshape(ede_msg, (g.n_edges, L_size * C)),
                axis=0,
            ),
            (g.n_atoms, L_size, C),
        )
        x = x + ede_agg

        # Message-passing blocks
        chg_s, chg_e = ir["charge_ch"]
        spn_s, spn_e = ir["spin_ch"]
        for blk in ir["blocks"]:
            x_res = x
            x = eval_equivariant_norm(tr, x, blk["norm_1"], np_dt=np_dt, dt=dt)
            # Add sys_node_embedding to l=0 after norm_1 (exact match to eSCNMD_Block.forward)
            x_l0 = x[:, 0:1, :] + csd_vec[None, None, :]
            x = tr.concat([x_l0, x[:, 1:, :]], axis=1) if L_size > 1 else x_l0

            # Edgewise SO(2) convolution
            x_src = tr.take(x, g.src_idx, axis=0)
            x_dst = tr.take(x, g.dst_idx, axis=0)
            x_cat = tr.concat([x_src, x_dst], axis=2)  # (E, L, 2C)
            x_rot = tr.matmul(wigner, x_cat)  # (E, M, 2C)

            x_msg, x_0_gating = eval_so2_conv_m_major(
                tr, x_rot, x_edge, blk["so2_conv_1"], mole_pi, np_dt=np_dt, dt=dt
            )
            if blk["act_type"] == "gate":
                x_msg = gate_activation_m_major(
                    tr, x_0_gating, x_msg, lmax, mmax, H, m_prime=True
                )
            elif blk["act_type"] == "s2":
                x_msg = separable_s2_activation(
                    tr,
                    x_0_gating,
                    x_msg,
                    ir["to_grid_m"],
                    ir["from_grid_m"],
                    np_dt=np_dt,
                    dt=dt,
                )
            else:
                raise ValueError(f"Unsupported eSCNMD act_type: {blk['act_type']!r}")

            x_msg, _ = eval_so2_conv_m_major(
                tr, x_msg, None, blk["so2_conv_2"], mole_pi, np_dt=np_dt, dt=dt
            )
            x_back = tr.matmul(wigner_inv_env, x_msg)
            x_agg = tr.reshape(
                tr.scatter_add(
                    tr.zeros((g.n_atoms, L_size * C), dtype=dt),
                    g.dst_idx,
                    tr.reshape(x_back, (g.n_edges, L_size * C)),
                    axis=0,
                ),
                (g.n_atoms, L_size, C),
            )
            x = x_res + x_agg

            # Atomwise FFN
            x_res = x
            x = eval_equivariant_norm(tr, x, blk["norm_2"], np_dt=np_dt, dt=dt)
            aw = blk["atom_wise"]
            if aw["kind"] == "spectral":
                gating = eval_sequential_mlp(
                    tr, x[:, 0:1, :], aw["scalar_mlp"], np_dt=np_dt, dt=dt
                )
                xh = eval_so3_linear(tr, x, aw["so3_linear_1"], np_dt=np_dt, dt=dt)
                xh = gate_activation_m_major(
                    tr, gating, xh, lmax, lmax, H, m_prime=False
                )
                x = eval_so3_linear(tr, xh, aw["so3_linear_2"], np_dt=np_dt, dt=dt)
            else:
                # GridAtomwise: project to S2 grid, apply point-wise MLP, project back
                tg_T = tr.asarray(
                    ir["to_grid_lmax"].T.astype(np_dt), dtype=dt
                )  # (L, G)
                fg_T = tr.asarray(
                    ir["from_grid_lmax"].T.astype(np_dt), dtype=dt
                )  # (G, L)
                x_g = tr.permute_dims(
                    tr.matmul(tr.permute_dims(x, (0, 2, 1)), tg_T), (0, 2, 1)
                )  # (N, G, C)
                x_g = eval_sequential_mlp(tr, x_g, aw["grid_mlp"], np_dt=np_dt, dt=dt)
                x = tr.permute_dims(
                    tr.matmul(tr.permute_dims(x_g, (0, 2, 1)), fg_T), (0, 2, 1)
                )  # (N, L, C)
            x = x_res + x

            if chg_e > chg_s:
                x = _balance_channels(tr, x, chg_s, chg_e, float(ir["charge"]))
            if spn_e > spn_s:
                x = _balance_channels(tr, x, spn_s, spn_e, float(ir["spin"]) - 1.0)

        # Final norm + energy head
        x = eval_equivariant_norm(tr, x, ir["final_norm"], np_dt=np_dt, dt=dt)
        scalar = x[:, 0, :]
        atom_e = tr.reshape(
            eval_sequential_mlp(tr, scalar, ir["energy_ops"], np_dt=np_dt, dt=dt),
            (g.n_atoms,),
        )
        if ir["head_reduce"] == "mean":
            atom_e = atom_e * (1.0 / float(g.n_atoms))
        if ir["norm_std"] != 1.0:
            atom_e = atom_e * float(ir["norm_std"])
        if ir["norm_mean"] != 0.0:
            atom_e = atom_e + (float(ir["norm_mean"]) / float(g.n_atoms))
        if ir["elem_ref"] is not None:
            atom_e = atom_e + tr.take(
                tr.asarray(ir["elem_ref"].astype(np_dt), dtype=dt), g.dst_type, axis=0
            )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=cutoff,
        species=ir["species"],
        architecture=architecture,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=f"{training_level_prefix} ({ir['label']})",
    )
