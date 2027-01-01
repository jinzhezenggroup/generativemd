"""Zero-TensorFlow direct bridge for frozen DeePMD-kit TensorFlow ``.pb`` models (v0.12–v3.x).

Parses frozen TensorFlow ``GraphDef`` (``.pb``) files directly via
:mod:`generative_compiler.tf_graphdef` — requiring neither ``tensorflow`` nor
``google.protobuf`` — and lowers them into dynamic ``(N, M)`` TensorIR via
:func:`generative_compiler.mlip.spec.trace_dense_nlist_mlip`.

Supported DeePMD-kit TF model versions and architectures:

- **Mixed-type descriptors** (v2.1.5+–v3.x): ``se_atten`` / ``dpa1``,
  ``se_atten_v2`` (including models blocked by upstream ``dp convert-backend``),
  both uncompressed and compressed (``TabulateFusionSeAtten``).
- **Per-type descriptors** (v0.12, v1.0–v1.3, v2.0–v3.x): ``se_e2_a``
  (``DescrptNorot`` / ``DescrptSeA`` / ``ProdEnvMatA``), ``se_e2_r``
  (``DescrptSeR`` / ``ProdEnvMatR``), and ``se_e3`` (``se_t``), both
  uncompressed and compressed (``TabulateFusion`` / ``TabulateFusionSeA`` /
  ``TabulateFusionSeR`` / ``TabulateFusionSeT``).
  Per-type ``Slice(natoms[2 + t]) -> branch_t -> ConcatV2(axis=1)`` subgraphs
  are rewritten during lowering into uniform ``N``-atom evaluation followed by
  ``local_atype`` masked selection, lifting the TF sorted-atom requirement so
  any dynamic ``(N, M)`` system with arbitrary species ordering runs natively.
- **Short-range ZBL / pair-table hybrids**: ``SoftMinSwitch`` + ``PairTab``.
- **Activations**: all standard TF activations plus DeePMD ``Gelu`` /
  ``GeluCustom``.
"""

from __future__ import annotations

import importlib
import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from generative_compiler.mlip.spec import (
    DenseNlistInputs,
    MlipModelSpec,
    trace_dense_nlist_mlip,
)

if typing.TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.mlip.array_api_trace import (
        ArrayApiTracer,
        TracedMlipProgram,
    )

    # `generative_compiler.tf_graphdef` is an optional newer-compiler submodule
    # loaded dynamically in `_require_tf_graphdef`.
    TfGraphDef: typing.TypeAlias = typing.Any
    TfGraphDefLowerer: typing.TypeAlias = typing.Any
    TfNodeDef: typing.TypeAlias = typing.Any


def _require_tf_graphdef(path: Path) -> typing.Any:
    """Import ``generative_compiler.tf_graphdef`` with an actionable upgrade error."""
    try:
        tf_gd = importlib.import_module("generative_compiler.tf_graphdef")
    except ImportError as exc:
        dp_out = path.with_suffix(".dp")
        raise RuntimeError(
            f"Direct loading of TensorFlow frozen graph {path} (.pb) requires a newer "
            "generative-compiler with `generative_compiler.tf_graphdef`.\n"
            "  - Upgrade generative-compiler: `pip install -U generative-compiler` "
            "(zero TensorFlow dependency required), OR\n"
            f"  - For compatible legacy models, convert first via `dp convert-backend {path} {dp_out}`."
        ) from exc
    return tf_gd


# Descriptor op aliases across DeePMD-kit TF versions (v0.12 -> v3.x).
_ENV_MAT_MIX_OPS = frozenset({"ProdEnvMatAMix"})
_ENV_MAT_A_OPS = frozenset({"ProdEnvMatA", "DescrptSeA", "DescrptNorot"})
_ENV_MAT_R_OPS = frozenset({"ProdEnvMatR", "DescrptSeR"})
_ALL_ENV_MAT_OPS = _ENV_MAT_MIX_OPS | _ENV_MAT_A_OPS | _ENV_MAT_R_OPS
_TABULATE_OPS = frozenset(
    {
        "TabulateFusionSeAtten",
        "TabulateFusionSeA",
        "TabulateFusion",
        "TabulateFusionSeR",
        "TabulateFusionSeT",
    }
)
_SUPPORTED_PLACEHOLDERS = frozenset(
    {"t_coord", "t_type", "t_natoms", "t_box", "t_mesh", "t_fparam", "t_aparam"}
)


@dataclass(frozen=True)
class _MaskedIntInfo:
    """Tracks symbolic neighbor-index tensors whose padded slots carry a sentinel value.

    ``DenseNlistInputs.nlist`` stores ``0`` in padded slots alongside a boolean
    ``nlist_mask``, whereas TensorFlow DeePMD ops emit ``ntypes`` for masked
    neighbor types (``ProdEnvMatAMix``) and ``-1`` for masked neighbor indices
    (``ProdEnvMatA``). Propagating this metadata into ``Gather`` / ``GatherV2``
    / ``OneHot`` lets us select the exact padding row via ``tr.where`` without
    requiring arbitrary ``int64`` ``where`` or ``int64 + const`` in TensorIR.
    """

    valid_idx: typing.Any
    valid_offset: int
    pad_idx: int
    mask: typing.Any
    pair_other: typing.Any = None
    pair_stride: int = 0
    pair_is_j: bool = True


def _decode_str_tensor(arr: np.ndarray | None) -> str:
    if arr is None or arr.size == 0:
        return ""
    val = arr.reshape(()).item()
    return val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)


def _compute_smooth_weight(
    tr: ArrayApiTracer,
    r: typing.Any,
    rmin: float,
    rmax: float,
) -> typing.Any:
    """Quintic C2 switching function ``1 - 10 u^3 + 15 u^4 - 6 u^5``."""
    u: typing.Any = tr.clip((r - rmin) / (rmax - rmin), 0.0, 1.0)
    u2 = u * u
    return u2 * u * (-6.0 * u2 + 15.0 * u - 10.0) + 1.0


def _locate_high_tail_row(
    lower: float,
    upper: float,
    max_val: float,
    stride0: float,
    stride1: float,
    *,
    n0: int | None = None,
) -> int:
    """Match ``deepmd::locate_high_tail_xx`` in ``source/lib/src/tabulate.cc``."""
    boundary_xx = float(np.nextafter(np.float64(max_val), np.float64(lower)))
    first_stride = round((upper - lower) / stride0) if n0 is None else int(n0)
    upper_eff = lower + first_stride * stride0
    if boundary_xx < upper_eff or stride1 <= 0.0:
        return max(0, int((boundary_xx - lower) / stride0))
    return first_stride + max(0, int((boundary_xx - upper_eff) / stride1))


def _locate_high_tail_row_se_t(
    lower: float,
    upper: float,
    min_val: float,
    max_val: float,
    stride0: float,
    stride1: float,
    *,
    n_neg: int | None = None,
    n_mid: int | None = None,
) -> int:
    """Match ``deepmd::locate_high_tail_xx_se_t`` in ``source/lib/src/tabulate.cc``."""
    boundary_xx = float(np.nextafter(np.float64(max_val), np.float64(min_val)))
    nn = round((lower - min_val) / stride1) if n_neg is None else int(n_neg)
    nm = round((upper - lower) / stride0) if n_mid is None else int(n_mid)
    lower_eff = min_val + nn * stride1
    upper_eff = lower_eff + nm * stride0
    if boundary_xx >= upper_eff and stride1 > 0.0:
        return nn + nm + max(0, int((boundary_xx - upper_eff) / stride1))
    if boundary_xx >= lower_eff and nm > 0:
        return nn + max(0, int((boundary_xx - lower_eff) / stride0))
    return max(0, int((boundary_xx - min_val) / stride1))


def _eval_poly5_np(coeffs: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 5th-order polynomial value and 1st derivative in NumPy for boundary extrapolation."""
    a0, a1, a2, a3, a4, a5 = (coeffs[..., k] for k in range(6))
    val = a0 + (a1 + (a2 + (a3 + (a4 + a5 * dx) * dx) * dx) * dx) * dx
    grad = a1 + (2.0 * a2 + (3.0 * a3 + (4.0 * a4 + 5.0 * a5 * dx) * dx) * dx) * dx
    return val, grad


def _eval_uniform_quintic_via_cubic_spline(
    tr: ArrayApiTracer,
    x_flat: typing.Any,
    coeffs_5: np.ndarray,
    *,
    lower: float,
    stride: float,
    dtype: str,
) -> typing.Any:
    """Exact uniform piecewise-quintic evaluation using ``cubic_spline_1d``.

    For each interval of width ``h = stride`` with local coordinate
    ``t = (x - x_k) / h in [0, 1]``:

        p(dx) = sum_{k=0}^5 a_k * (h * t)^k
              = (b0 + b1*t + b2*t^2 + b3*t^3) + t^2 * (b4*t^2 + b5*t^3)

    where ``b_k = a_k * h^k``. Evaluating ``t`` via a 1-channel identity spline
    ``[0, 1, 0, 0]`` and ``p_lo``, ``p_hi`` via ``cubic_spline_1d`` yields both
    exact values and exact reverse-mode AD derivatives on CPU, CUDA, WASM, and
    WebGPU without adding any IR primitive.
    """
    m_rows, width, _ = coeffs_5.shape
    np_dt = np.float64 if dtype == "float64" else np.float32
    powers = np.asarray([stride**k for k in range(6)], dtype=np.float64)
    scaled = coeffs_5.astype(np.float64, copy=False) * powers[None, None, :]

    c_lo = np.ascontiguousarray(scaled[:, :, 0:4], dtype=np_dt)
    c_hi = np.zeros((m_rows, width, 4), dtype=np_dt)
    c_hi[:, :, 2] = scaled[:, :, 4].astype(np_dt)
    c_hi[:, :, 3] = scaled[:, :, 5].astype(np_dt)
    c_t = np.zeros((m_rows, 1, 4), dtype=np_dt)
    c_t[:, 0, 1] = np_dt(1.0)

    lo_frac = Fraction(float(lower))
    inv_step_frac = Fraction(1.0 / float(stride))

    t_val = tr.cubic_spline_1d(
        x_flat,
        tr.asarray(c_t, dtype=dtype),
        lower=lo_frac,
        inv_step=inv_step_frac,
        deriv=0,
    )
    p_lo = tr.cubic_spline_1d(
        x_flat,
        tr.asarray(c_lo, dtype=dtype),
        lower=lo_frac,
        inv_step=inv_step_frac,
        deriv=0,
    )
    p_hi = tr.cubic_spline_1d(
        x_flat,
        tr.asarray(c_hi, dtype=dtype),
        lower=lo_frac,
        inv_step=inv_step_frac,
        deriv=0,
    )
    return p_lo + (t_val * t_val) * p_hi


def _eval_two_region_quintic_table(
    lowerer: TfGraphDefLowerer,
    x_flat: typing.Any,
    table_np: np.ndarray,
    table_info: np.ndarray,
    last_layer_size: int,
    dtype: str,
) -> typing.Any:
    """Evaluate DeePMD's standard two-stride quintic table (SeA / SeAtten / SeR)."""
    tr = lowerer.tracer
    lower = float(table_info[0])
    upper = float(table_info[1])
    max_val = float(table_info[2])
    stride0 = float(table_info[3])
    stride1 = float(table_info[4])

    n_rows = int(table_np.shape[0])
    if n_rows <= 0:
        raise ValueError("TabulateFusion quintic table must have at least 1 row.")
    coeffs = table_np.reshape(n_rows, last_layer_size, 6)
    # Round interval counts to avoid binary-float truncation (e.g. 1.14 / 0.01 = 113.99999999999999)
    # and match the region switch boundary to the sliced table extent.
    n0 = max(0, min(round((upper - lower) / stride0), n_rows))
    upper_eff = lower + n0 * stride0
    n1 = n_rows - n0
    high_row = max(
        0,
        min(
            _locate_high_tail_row(lower, upper_eff, max_val, stride0, stride1, n0=n0),
            n_rows - 1,
        ),
    )
    x_col = tr.reshape(x_flat, (x_flat.shape[0], 1))

    if n0 > 0 and n1 > 0:
        fine_val = _eval_uniform_quintic_via_cubic_spline(
            tr, x_flat, coeffs[:n0], lower=lower, stride=stride0, dtype=dtype
        )
        coarse_val = _eval_uniform_quintic_via_cubic_spline(
            tr, x_flat, coeffs[n0:], lower=upper_eff, stride=stride1, dtype=dtype
        )
        in_range = tr.where(x_col < upper_eff, fine_val, coarse_val)
    elif n0 > 0:
        in_range = _eval_uniform_quintic_via_cubic_spline(
            tr, x_flat, coeffs[:n0], lower=lower, stride=stride0, dtype=dtype
        )
    else:
        in_range = _eval_uniform_quintic_via_cubic_spline(
            tr, x_flat, coeffs, lower=upper_eff, stride=stride1, dtype=dtype
        )

    low_val_np, low_grad_np = _eval_poly5_np(coeffs[0], 0.0)
    low_extrap = lowerer.as_symbolic(
        low_val_np.reshape(1, last_layer_size), dtype=dtype
    ) + lowerer.as_symbolic(low_grad_np.reshape(1, last_layer_size), dtype=dtype) * (
        x_col - lower
    )

    if n1 > 0 and high_row >= n0:
        dx_high = max_val - ((high_row - n0) * stride1 + upper_eff)
    else:
        dx_high = max_val - (high_row * stride0 + lower)
    hi_val_np, hi_grad_np = _eval_poly5_np(coeffs[high_row], dx_high)
    hi_extrap = lowerer.as_symbolic(
        hi_val_np.reshape(1, last_layer_size), dtype=dtype
    ) + lowerer.as_symbolic(hi_grad_np.reshape(1, last_layer_size), dtype=dtype) * (
        x_col - max_val
    )

    return tr.where(
        x_col < lower,
        low_extrap,
        tr.where(x_col < max_val, in_range, hi_extrap),
    )


def _eval_three_region_quintic_table_se_t(
    lowerer: TfGraphDefLowerer,
    x_flat: typing.Any,
    table_np: np.ndarray,
    table_info: np.ndarray,
    last_layer_size: int,
    dtype: str,
) -> typing.Any:
    """Evaluate DeePMD's symmetric three-region quintic table for ``TabulateFusionSeT``."""
    tr = lowerer.tracer
    lower = float(table_info[0])
    upper = float(table_info[1])
    max_val = float(table_info[2])
    min_val = -max_val
    stride0 = float(table_info[3])
    stride1 = float(table_info[4])

    n_rows = int(table_np.shape[0])
    if n_rows <= 0:
        raise ValueError("TabulateFusionSeT quintic table must have at least 1 row.")
    coeffs = table_np.reshape(n_rows, last_layer_size, 6)
    n_neg = max(0, min(round((lower - min_val) / stride1), n_rows))
    n_mid = max(0, min(round((upper - lower) / stride0), n_rows - n_neg))
    n_pos_start = n_neg + n_mid
    n_pos = n_rows - n_pos_start
    lower_eff = min_val + n_neg * stride1
    upper_eff = lower_eff + n_mid * stride0
    high_row = max(
        0,
        min(
            _locate_high_tail_row_se_t(
                lower,
                upper,
                min_val,
                max_val,
                stride0,
                stride1,
                n_neg=n_neg,
                n_mid=n_mid,
            ),
            n_rows - 1,
        ),
    )
    x_col = tr.reshape(x_flat, (x_flat.shape[0], 1))

    cur: typing.Any = None
    if n_mid > 0:
        cur = _eval_uniform_quintic_via_cubic_spline(
            tr,
            x_flat,
            coeffs[n_neg:n_pos_start],
            lower=lower_eff,
            stride=stride0,
            dtype=dtype,
        )
    if n_neg > 0:
        neg_val = _eval_uniform_quintic_via_cubic_spline(
            tr, x_flat, coeffs[:n_neg], lower=min_val, stride=stride1, dtype=dtype
        )
        cur = neg_val if cur is None else tr.where(x_col < lower_eff, neg_val, cur)
    if n_pos > 0:
        pos_val = _eval_uniform_quintic_via_cubic_spline(
            tr,
            x_flat,
            coeffs[n_pos_start:],
            lower=upper_eff,
            stride=stride1,
            dtype=dtype,
        )
        cur = pos_val if cur is None else tr.where(x_col < upper_eff, cur, pos_val)

    low_val_np, low_grad_np = _eval_poly5_np(coeffs[0], 0.0)
    low_extrap = lowerer.as_symbolic(
        low_val_np.reshape(1, last_layer_size), dtype=dtype
    ) + lowerer.as_symbolic(low_grad_np.reshape(1, last_layer_size), dtype=dtype) * (
        x_col - min_val
    )

    if n_pos > 0 and high_row >= n_pos_start:
        dx_high = max_val - ((high_row - n_pos_start) * stride1 + upper_eff)
    elif n_mid > 0 and high_row >= n_neg:
        dx_high = max_val - ((high_row - n_neg) * stride0 + lower_eff)
    else:
        dx_high = max_val - (high_row * stride1 + min_val)
    hi_val_np, hi_grad_np = _eval_poly5_np(coeffs[high_row], dx_high)
    hi_extrap = lowerer.as_symbolic(
        hi_val_np.reshape(1, last_layer_size), dtype=dtype
    ) + lowerer.as_symbolic(hi_grad_np.reshape(1, last_layer_size), dtype=dtype) * (
        x_col - max_val
    )

    return tr.where(
        x_col < min_val,
        low_extrap,
        tr.where(x_col < max_val, cur, hi_extrap),
    )


def _slice_axis(arr: typing.Any, axis: int, sl: slice) -> typing.Any:
    idx = [slice(None)] * len(arr.shape)
    idx[axis] = sl
    return arr[tuple(idx)]


def _is_static_int_scalar(val: typing.Any) -> bool:
    if isinstance(val, (int, np.integer)):
        return True
    return bool(
        isinstance(val, np.ndarray)
        and val.size == 1
        and np.issubdtype(val.dtype, np.integer)
    )


def _static_int_scalar(val: typing.Any) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    return int(np.asarray(val).reshape(()).item())


def _resolve_reshape_shape_local(
    raw: tuple[int, ...], total_size: int
) -> tuple[int, ...]:
    neg_idx = -1
    known = 1
    for i, d in enumerate(raw):
        if d == -1:
            neg_idx = i
        else:
            known *= d
    if neg_idx >= 0:
        out = list(raw)
        out[neg_idx] = total_size // known
        return tuple(out)
    return raw


def _make_per_type_lowerer_cls(tf_gd: typing.Any) -> type[typing.Any]:
    """Construct the per-type ``TfGraphDefLowerer`` subclass bound to ``tf_gd``."""
    parse_tensor_name = tf_gd.parse_tensor_name

    class _DeepmdPerTypeGraphLowerer(tf_gd.TfGraphDefLowerer):
        """``TfGraphDefLowerer`` subclass for DeePMD TF graphs (v0.12–v3.x).

        Handles four DeePMD-specific graph patterns during dynamic ``(N, M)``
        lowering:

        1. **Per-type atom slicing & recombination** (``se_e2_a``, ``se_e2_r``,
           ``se_e3`` across v0.12–v3.x): intercepts ``StridedSlice(t_natoms, 2 + t)``,
           optional ``Mul(natoms[2 + t], stride)`` (v0.12 2D flattened layout),
           ``Slice(x, ..., [-1, natoms[2 + t] * stride, ...])`` (preserving slices
           on all non-atom axes), and ``ConcatV2(..., axis=1)`` into uniform
           ``N``-atom evaluation followed by ``local_atype`` masked selection.
        2. **Masked neighbor-index sentinel padding**: ``ProdEnvMatAMix`` emits
           ``ntypes`` for padded neighbor slots (indexing row ``ntypes`` of
           ``TypeEmbedNet(padding=True)`` or ``(i, ntypes)`` of two-side tables),
           and ``ProdEnvMatA`` emits ``-1`` (used as ``nlist + 1`` in
           ``se_e2_a`` with ``type_embedding``). Tracks masked index provenance
           through shape/affine ops and lowers ``Gather`` / ``GatherV2`` /
           ``OneHot`` via ``tr.where(mask, valid_out, pad_out)``.
        3. **Dynamic ``fparam`` tiling**: rewrites ``Tile(fparam, [1, natoms])``
           on ``(1, F)`` into a dynamic zero-anchored broadcast + reshape so
           ``numb_fparam > 1`` works for arbitrary runtime ``N``.
        4. **``embed_atom_type`` reconstruction**: rewrites
           ``ConcatV2([Tile([t], [natoms[2 + t]]) ...], axis=0)`` into
           ``local_atype`` so ``se_e2_a`` with ``type_embedding`` and
           ``type_one_side=False`` works on unsorted dynamic ``N`` systems.
        """

        def __init__(
            self,
            *args: typing.Any,
            n_atoms: int,
            ntypes: int,
            loc_atype: typing.Any,
            nlist_mask: typing.Any,
            sym_zero_n: typing.Any,
            **kwargs: typing.Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self._n_atoms = int(n_atoms)
            self._ntypes = int(ntypes)
            self._loc_atype = loc_atype
            self._nlist_mask = nlist_mask
            self._sym_zero_n = sym_zero_n
            self._natoms_aliases: set[str] = {"t_natoms"}
            self._nloc_nodes: set[str] = set()
            # node_name -> (species_t, stride_factor)
            self._type_count_node: dict[str, tuple[int, int]] = {}
            # pack_node_name -> (axis, species_t, stride_factor)
            self._pack_type_count_axis: dict[str, tuple[int, int, int]] = {}
            # pack_node_name -> axis carrying natoms[0]
            self._pack_nloc_axis: dict[str, int] = {}
            # Tile([t], [natoms[2 + t]]) -> species_t
            self._type_tile_node: dict[str, int] = {}
            self._branch_type: dict[str, int] = {}
            self._masked_int_info: dict[tuple[str, int], _MaskedIntInfo] = {}

        def _node_branch_tag(self, tensor_spec: str) -> int | None:
            nm, _ = parse_tensor_name(tensor_spec)
            return self._branch_type.get(nm)

        def _get_masked_info(self, tensor_spec: str) -> _MaskedIntInfo | None:
            nm, idx = parse_tensor_name(tensor_spec)
            return self._masked_int_info.get((nm, idx))

        def register_masked_int(
            self,
            node_name: str,
            out_idx: int,
            *,
            valid_idx: typing.Any,
            pad_idx: int,
            mask: typing.Any,
        ) -> None:
            """Record sentinel-padded neighbor indices produced by custom DeePMD ops."""
            self._masked_int_info[(node_name, out_idx)] = _MaskedIntInfo(
                valid_idx=valid_idx,
                valid_offset=0,
                pad_idx=pad_idx,
                mask=mask,
            )

        def _lower_masked_gather(
            self,
            params: typing.Any,
            info: _MaskedIntInfo,
            axis: int,
        ) -> typing.Any:
            tr = self.tracer
            p_sym = self.as_symbolic(params)
            ax = axis if axis >= 0 else axis + p_sym.ndim
            valid_idx = info.valid_idx
            valid_ndim = len(valid_idx.shape)

            if info.pair_other is not None and info.pair_stride > 0:
                valid_out = tr.take(p_sym, valid_idx, axis=ax)
                stride = info.pair_stride
                dim_ax = int(p_sym.shape[ax])
                if dim_ax % stride == 0:
                    hi_dim = dim_ax // stride
                    pad_limit = stride if info.pair_is_j else hi_dim
                    if 0 <= info.pad_idx < pad_limit:
                        p_2d = tr.reshape(
                            p_sym,
                            p_sym.shape[:ax] + (hi_dim, stride) + p_sym.shape[ax + 1 :],
                        )
                        if info.pair_is_j:
                            p_pad = tr.reshape(
                                _slice_axis(
                                    p_2d, ax + 1, slice(info.pad_idx, info.pad_idx + 1)
                                ),
                                p_sym.shape[:ax] + (hi_dim,) + p_sym.shape[ax + 1 :],
                            )
                        else:
                            p_pad = tr.reshape(
                                _slice_axis(
                                    p_2d, ax, slice(info.pad_idx, info.pad_idx + 1)
                                ),
                                p_sym.shape[:ax] + (stride,) + p_sym.shape[ax + 1 :],
                            )
                        pad_out = tr.take(p_pad, info.pair_other, axis=ax)
                    else:
                        pad_out = tr.zeros_like(valid_out)
                else:
                    pad_out = tr.zeros_like(valid_out)
            else:
                if info.valid_offset > 0:
                    p_valid = _slice_axis(p_sym, ax, slice(info.valid_offset, None))
                else:
                    p_valid = p_sym
                valid_out = tr.take(p_valid, valid_idx, axis=ax)
                dim_ax = int(p_sym.shape[ax])
                if 0 <= info.pad_idx < dim_ax:
                    pad_slice = _slice_axis(
                        p_sym, ax, slice(info.pad_idx, info.pad_idx + 1)
                    )
                    pad_out = tr.reshape(
                        pad_slice,
                        p_sym.shape[:ax] + (1,) * valid_ndim + p_sym.shape[ax + 1 :],
                    )
                else:
                    pad_out = tr.zeros_like(valid_out)

            mask_b = tr.reshape(
                info.mask,
                (1,) * ax + tuple(info.mask.shape) + (1,) * (p_sym.ndim - ax - 1),
            )
            return tr.where(mask_b, valid_out, pad_out)

        def _lower_node(self, node: TfNodeDef, invals: list[typing.Any]) -> typing.Any:
            op = node.op
            # Normalize bare NumPy scalars (e.g. np.int32 returned by static
            # elementwise ops) to 0-d ndarrays so downstream Pack/Reshape/Slice
            # stay on the static NumPy folding path rather than wrapping into
            # _SymbolicIntStack.
            if any(isinstance(v, np.generic) for v in invals):
                invals = [
                    np.asarray(v) if isinstance(v, np.generic) else v for v in invals
                ]

            # 1. Detect scalar StridedSlice(t_natoms, [0]) and [2 + t].
            if op == "StridedSlice" and node.inputs:
                src_name, _ = parse_tensor_name(node.inputs[0])
                if (
                    src_name in self._natoms_aliases
                    and node.attr_i("shrink_axis_mask", 0) == 1
                ):
                    begin = np.asarray(invals[1]).ravel()
                    if begin.size == 1:
                        idx = int(begin[0])
                        if idx == 0:
                            self._nloc_nodes.add(node.name)
                            return np.asarray(self._n_atoms, dtype=np.int32)
                        if 2 <= idx < 2 + self._ntypes:
                            t = idx - 2
                            self._type_count_node[node.name] = (t, 1)
                            return np.asarray(self._n_atoms, dtype=np.int32)

            # Propagate tags through view/identity/cast ops.
            if (
                op
                in ("Identity", "Cast", "StopGradient", "PreventGradient", "Snapshot")
                and node.inputs
            ):
                src_name, _ = parse_tensor_name(node.inputs[0])
                if src_name in self._natoms_aliases:
                    self._natoms_aliases.add(node.name)
                if src_name in self._nloc_nodes:
                    self._nloc_nodes.add(node.name)
                if src_name in self._type_count_node:
                    self._type_count_node[node.name] = self._type_count_node[src_name]
                if src_name in self._pack_type_count_axis:
                    self._pack_type_count_axis[node.name] = self._pack_type_count_axis[
                        src_name
                    ]
                if src_name in self._pack_nloc_axis:
                    self._pack_nloc_axis[node.name] = self._pack_nloc_axis[src_name]
                if src_name in self._type_tile_node:
                    self._type_tile_node[node.name] = self._type_tile_node[src_name]
                m_info = self._get_masked_info(node.inputs[0])
                if m_info is not None:
                    res = super()._lower_node(node, invals)
                    self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                        valid_idx=res,
                        valid_offset=m_info.valid_offset,
                        pad_idx=m_info.pad_idx,
                        mask=m_info.mask,
                        pair_other=m_info.pair_other,
                        pair_stride=m_info.pair_stride,
                        pair_is_j=m_info.pair_is_j,
                    )
                    return res

            # Propagate Mul(natoms[2 + t], static_k) for v0.12 2D flattened slicing and aparam.
            if op == "Mul" and len(node.inputs) == 2:
                s0, _ = parse_tensor_name(node.inputs[0])
                s1, _ = parse_tensor_name(node.inputs[1])
                if s0 in self._type_count_node and _is_static_int_scalar(invals[1]):
                    t, fac = self._type_count_node[s0]
                    k = _static_int_scalar(invals[1])
                    if k > 0:
                        self._type_count_node[node.name] = (t, fac * k)
                        return np.asarray(self._n_atoms * fac * k, dtype=np.int32)
                elif s1 in self._type_count_node and _is_static_int_scalar(invals[0]):
                    t, fac = self._type_count_node[s1]
                    k = _static_int_scalar(invals[0])
                    if k > 0:
                        self._type_count_node[node.name] = (t, fac * k)
                        return np.asarray(self._n_atoms * fac * k, dtype=np.int32)

                # Propagate masked_int * static_stride (for swapped two-side pair indices).
                m0 = self._get_masked_info(node.inputs[0])
                m1 = self._get_masked_info(node.inputs[1])
                if (
                    m0 is not None
                    and m0.pair_stride == 0
                    and m0.valid_offset == 0
                    and _is_static_int_scalar(invals[1])
                ):
                    stride = _static_int_scalar(invals[1])
                    if stride > 0:
                        res = super()._lower_node(node, invals)
                        self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                            valid_idx=res,
                            valid_offset=0,
                            pad_idx=m0.pad_idx,
                            mask=m0.mask,
                            pair_other=None,
                            pair_stride=stride,
                            pair_is_j=False,
                        )
                        return res
                if (
                    m1 is not None
                    and m1.pair_stride == 0
                    and m1.valid_offset == 0
                    and _is_static_int_scalar(invals[0])
                ):
                    stride = _static_int_scalar(invals[0])
                    if stride > 0:
                        res = super()._lower_node(node, invals)
                        self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                            valid_idx=res,
                            valid_offset=0,
                            pad_idx=m1.pad_idx,
                            mask=m1.mask,
                            pair_other=None,
                            pair_stride=stride,
                            pair_is_j=False,
                        )
                        return res

            # Propagate masked_int + const (e.g. nlist + 1) and masked_int + (atype_i * stride).
            if op in ("Add", "AddV2") and len(node.inputs) == 2:
                m0 = self._get_masked_info(node.inputs[0])
                m1 = self._get_masked_info(node.inputs[1])
                for m_info, other_val in ((m0, invals[1]), (m1, invals[0])):
                    if m_info is None:
                        continue
                    # Case A: masked_idx + static_int (e.g., nlist + 1 -> valid_offset=1, pad_idx=0).
                    if m_info.pair_stride == 0 and _is_static_int_scalar(other_val):
                        c = _static_int_scalar(other_val)
                        self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                            valid_idx=m_info.valid_idx,
                            valid_offset=m_info.valid_offset + c,
                            pad_idx=m_info.pad_idx + c,
                            mask=m_info.mask,
                        )
                        return m_info.valid_idx
                    # Case B: (atype_i * stride) + nei_type.
                    if (
                        m_info.pair_stride == 0
                        and m_info.valid_offset == 0
                        and hasattr(other_val, "i_idx")
                        and getattr(other_val, "j_idx", None) is None
                        and hasattr(other_val, "stride")
                    ):
                        res = super()._lower_node(node, invals)
                        self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                            valid_idx=res,
                            valid_offset=0,
                            pad_idx=m_info.pad_idx,
                            mask=m_info.mask,
                            pair_other=other_val.i_idx,
                            pair_stride=int(other_val.stride),
                            pair_is_j=True,
                        )
                        return res
                    # Case C: (nei_type * stride) + atype_i.
                    if (
                        m_info.pair_stride > 0
                        and m_info.pair_other is None
                        and not m_info.pair_is_j
                        and hasattr(other_val, "dtype")
                        and getattr(other_val, "dtype", None) == "int64"
                    ):
                        res = super()._lower_node(node, invals)
                        self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                            valid_idx=res,
                            valid_offset=0,
                            pad_idx=m_info.pad_idx,
                            mask=m_info.mask,
                            pair_other=other_val,
                            pair_stride=m_info.pair_stride,
                            pair_is_j=False,
                        )
                        return res

            # Propagate masked_int through Reshape / ExpandDims / Squeeze.
            if op in ("Reshape", "ExpandDims", "Squeeze") and node.inputs:
                m_info = self._get_masked_info(node.inputs[0])
                if m_info is not None:
                    tr = self.tracer
                    if op == "Reshape":
                        raw_shp = tuple(
                            int(v) for v in np.asarray(invals[1]).ravel().tolist()
                        )
                        cur_size = int(
                            math.prod(int(d) for d in m_info.valid_idx.shape)
                        )
                        tgt_shp = _resolve_reshape_shape_local(raw_shp, cur_size)
                        new_valid = tr.reshape(m_info.valid_idx, tgt_shp)
                        new_mask = tr.reshape(m_info.mask, tgt_shp)
                        new_other = m_info.pair_other
                        if new_other is not None:
                            other_size = int(math.prod(int(d) for d in new_other.shape))
                            if other_size == cur_size:
                                new_other = tr.reshape(new_other, tgt_shp)
                            elif other_size * self._n_atoms == cur_size or len(
                                new_other.shape
                            ) == len(m_info.mask.shape):
                                # Broadcast singleton dims of pair_other to match mask before reshape.
                                reps = tuple(
                                    int(ms) // int(os_)
                                    for ms, os_ in zip(
                                        m_info.mask.shape, new_other.shape, strict=True
                                    )
                                )
                                new_other = tr.reshape(
                                    tr.tile(new_other, reps), tgt_shp
                                )
                    elif op == "ExpandDims":
                        ax = _static_int_scalar(invals[1])
                        new_valid = tr.expand_dims(m_info.valid_idx, axis=ax)
                        new_mask = tr.expand_dims(m_info.mask, axis=ax)
                        new_other = (
                            tr.expand_dims(m_info.pair_other, axis=ax)
                            if m_info.pair_other is not None
                            else None
                        )
                    else:
                        sq = tuple(int(a) for a in node.attr_list("squeeze_dims"))
                        new_valid = super()._lower_node(node, invals)
                        new_mask = tr.reshape(m_info.mask, tuple(new_valid.shape))
                        new_other = (
                            tr.reshape(m_info.pair_other, tuple(new_valid.shape))
                            if m_info.pair_other is not None
                            and math.prod(int(d) for d in m_info.pair_other.shape)
                            == math.prod(int(d) for d in new_valid.shape)
                            else m_info.pair_other
                        )
                        _ = sq
                    self._masked_int_info[(node.name, 0)] = _MaskedIntInfo(
                        valid_idx=new_valid,
                        valid_offset=m_info.valid_offset,
                        pad_idx=m_info.pad_idx,
                        mask=new_mask,
                        pair_other=new_other,
                        pair_stride=m_info.pair_stride,
                        pair_is_j=m_info.pair_is_j,
                    )
                    return new_valid

            # Exact boolean comparisons against masked sentinel values (e.g. nlist >= 0, nei_type == ntypes).
            if (
                op in ("GreaterEqual", "Less", "Equal", "NotEqual")
                and len(node.inputs) == 2
            ):
                m0 = self._get_masked_info(node.inputs[0])
                m1 = self._get_masked_info(node.inputs[1])
                if (
                    m0 is not None
                    and m0.pair_stride == 0
                    and _is_static_int_scalar(invals[1])
                ):
                    c = _static_int_scalar(invals[1])
                    if (
                        op == "GreaterEqual"
                        and c == 0
                        and m0.pad_idx < 0
                        and m0.valid_offset >= 0
                    ):
                        return m0.mask
                    if (
                        op == "Less"
                        and c == 0
                        and m0.pad_idx < 0
                        and m0.valid_offset >= 0
                    ):
                        return self.tracer.logical_not(m0.mask)
                    if op == "Equal" and c == m0.pad_idx and m0.pad_idx >= self._ntypes:
                        return self.tracer.logical_not(m0.mask)
                    if (
                        op == "NotEqual"
                        and c == m0.pad_idx
                        and m0.pad_idx >= self._ntypes
                    ):
                        return m0.mask
                elif (
                    m1 is not None
                    and m1.pair_stride == 0
                    and _is_static_int_scalar(invals[0])
                ):
                    c = _static_int_scalar(invals[0])
                    if op == "Equal" and c == m1.pad_idx and m1.pad_idx >= self._ntypes:
                        return self.tracer.logical_not(m1.mask)
                    if (
                        op == "NotEqual"
                        and c == m1.pad_idx
                        and m1.pad_idx >= self._ntypes
                    ):
                        return m1.mask

            # Propagate masked_int or unwrap all-zero int64 branches in Select / SelectV2
            # (e.g. EnerModel's tf.where(atype >= 0, atype, zeros_like(atype))).
            if op in ("Select", "SelectV2") and len(invals) == 3:

                def _is_zero_int64_val(v: typing.Any) -> bool:
                    if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.integer):
                        return bool(np.all(v == 0))
                    if getattr(v, "dtype", None) != "int64" or not hasattr(v, "node"):
                        return False
                    nd = v.node
                    if nd.op == "fill":
                        attrs = dict(getattr(nd, "attributes", ()))
                        return attrs.get("value") in (0, 0.0, "0")
                    return False

                if getattr(invals[1], "dtype", None) == "int64" and _is_zero_int64_val(
                    invals[2]
                ):
                    invals = [invals[0], invals[1], np.asarray(0, dtype=np.int64)]
                elif getattr(
                    invals[2], "dtype", None
                ) == "int64" and _is_zero_int64_val(invals[1]):
                    invals = [
                        self.tracer.logical_not(
                            self.as_symbolic(invals[0], dtype="bool")
                        ),
                        invals[2],
                        np.asarray(0, dtype=np.int64),
                    ]

            # Lower Gather / GatherV2 with masked neighbor-index sentinel padding.
            if op in ("Gather", "GatherV2") and len(node.inputs) >= 2:
                m_info = self._get_masked_info(node.inputs[1])
                if m_info is not None:
                    if node.attr_i("batch_dims", 0) != 0:
                        raise NotImplementedError(
                            f"Masked {op} with batch_dims={node.attr_i('batch_dims', 0)} is unsupported"
                        )
                    axis = (
                        _static_int_scalar(invals[2])
                        if op == "GatherV2" and len(invals) >= 3
                        else 0
                    )
                    return self._lower_masked_gather(invals[0], m_info, axis)

            # Lower OneHot with masked neighbor-index sentinel padding.
            if op == "OneHot" and len(node.inputs) >= 4:
                m_info = self._get_masked_info(node.inputs[0])
                if (
                    m_info is not None
                    and m_info.pair_stride == 0
                    and m_info.valid_offset == 0
                ):
                    valid_oh = super()._lower_node(node, invals)
                    depth = _static_int_scalar(invals[1])
                    axis = node.attr_i("axis", -1)
                    norm_ax = axis if axis >= 0 else axis + valid_oh.ndim
                    on_v = float(np.asarray(invals[2]).reshape(()).item())
                    off_v = float(np.asarray(invals[3]).reshape(()).item())
                    np_dt = np.float64 if valid_oh.dtype == "float64" else np.float32
                    pad_oh = np.full((depth,), off_v, dtype=np_dt)
                    if 0 <= m_info.pad_idx < depth:
                        pad_oh[m_info.pad_idx] = on_v
                    pad_shp = [1] * valid_oh.ndim
                    pad_shp[norm_ax] = depth
                    pad_sym = self.as_symbolic(
                        pad_oh.reshape(pad_shp), dtype=valid_oh.dtype
                    )
                    mask_b = self.tracer.expand_dims(m_info.mask, axis=norm_ax)
                    return self.tracer.where(mask_b, valid_oh, pad_sym)

            # Track Pack nodes carrying natoms[2 + t] * factor or natoms[0].
            if op == "Pack":
                for pos, raw_inp in enumerate(node.inputs):
                    src_name, _ = parse_tensor_name(raw_inp)
                    if src_name in self._type_count_node:
                        t, fac = self._type_count_node[src_name]
                        self._pack_type_count_axis[node.name] = (pos, t, fac)
                        break
                    if src_name in self._nloc_nodes:
                        self._pack_nloc_axis[node.name] = pos

            # Dynamic fparam Tile(x, [1, N]) and embed_atom_type Tile([t], [natoms[2 + t]]).
            if op == "Tile" and len(node.inputs) == 2:
                reps_src, _ = parse_tensor_name(node.inputs[1])
                reps = tuple(int(v) for v in np.asarray(invals[1]).ravel().tolist())
                # embed_atom_type: Tile([t], [natoms[2 + t]])
                if (
                    reps_src in self._pack_type_count_axis
                    and self._pack_type_count_axis[reps_src][0] == 0
                    and self._pack_type_count_axis[reps_src][2] == 1
                    and isinstance(invals[0], np.ndarray)
                    and invals[0].size == 1
                    and np.issubdtype(invals[0].dtype, np.integer)
                ):
                    t_tag = self._pack_type_count_axis[reps_src][1]
                    if int(invals[0].reshape(()).item()) == t_tag:
                        self._type_tile_node[node.name] = t_tag
                # fparam: Tile((1, F), [1, N]) -> dynamic zero-anchored broadcast + reshape.
                is_nloc_tile_ax1 = self._pack_nloc_axis.get(reps_src) == 1 or (
                    reps_src in self._pack_type_count_axis
                    and self._pack_type_count_axis[reps_src][0] == 1
                    and self._pack_type_count_axis[reps_src][2] == 1
                )
                x0 = invals[0]
                if (
                    is_nloc_tile_ax1
                    and len(reps) == 2
                    and reps == (1, self._n_atoms)
                    and len(x0.shape) == 2
                    and int(x0.shape[0]) == 1
                ):
                    tr = self.tracer
                    x_sym = self.as_symbolic(x0)
                    f_dim = int(x_sym.shape[1])
                    z_n = tr.reshape(
                        tr.astype(self._sym_zero_n, x_sym.dtype), (1, self._n_atoms, 1)
                    )
                    bcast = tr.reshape(x_sym, (1, 1, f_dim)) + z_n
                    return tr.reshape(bcast, (1, self._n_atoms * f_dim))

            # 2. Rewrite per-type Slice(x, [..., start_t*k, ...], [..., natoms[2 + t]*k, ...])
            #    while faithfully preserving slices on every non-atom axis.
            if op == "Slice" and len(node.inputs) >= 3:
                size_src, _ = parse_tensor_name(node.inputs[2])
                if size_src in self._pack_type_count_axis:
                    slice_axis, t, factor = self._pack_type_count_axis[size_src]
                    x = invals[0]
                    if (
                        slice_axis == 1
                        and len(x.shape) >= 2
                        and int(x.shape[1]) == self._n_atoms * factor
                    ):
                        begin = tuple(
                            int(v) for v in np.asarray(invals[1]).ravel().tolist()
                        )
                        size = tuple(
                            int(v) for v in np.asarray(invals[2]).ravel().tolist()
                        )
                        slices: list[slice] = []
                        all_full = True
                        for ax_k, (b, sz, dim) in enumerate(
                            zip(begin, size, x.shape, strict=True)
                        ):
                            if ax_k == 1:
                                slices.append(slice(None))
                            else:
                                end = int(dim) if sz == -1 else b + sz
                                if b == 0 and end == int(dim):
                                    slices.append(slice(None))
                                else:
                                    all_full = False
                                    slices.append(slice(b, end))
                        self._branch_type[node.name] = t
                        return x if all_full else x[tuple(slices)]

            # 3. Rewrite embed_atom_type ConcatV2([Tile([0], n0), ...], axis=0) -> loc_atype,
            #    and per-type ConcatV2([branch_0, ..., branch_{T-1}], axis=1) -> atype selection.
            if op in ("ConcatV2", "Concat") and self._ntypes >= 1:
                if op == "ConcatV2":
                    val_specs = node.inputs[:-1]
                    val_objs = invals[:-1]
                    axis = int(np.asarray(invals[-1]).item())
                else:
                    axis = int(np.asarray(invals[0]).item())
                    val_specs = node.inputs[1:]
                    val_objs = invals[1:]

                # 3a. embed_atom_type pattern on axis 0.
                tile_tags = [
                    self._type_tile_node.get(parse_tensor_name(s)[0]) for s in val_specs
                ]
                if (
                    axis == 0
                    and len(val_objs) == self._ntypes
                    and tile_tags == list(range(self._ntypes))
                ):
                    return self.tracer.reshape(self._loc_atype, (self._n_atoms,))

                # 3b. Per-type descriptor/fitting branch merge on axis 1.
                tags = [self._node_branch_tag(s) for s in val_specs]
                if (
                    len(val_objs) == self._ntypes
                    and all(tag is not None for tag in tags)
                    and tags == list(range(self._ntypes))
                ):
                    syms = [self.as_symbolic(v) for v in val_objs]
                    norm_ax = axis if axis >= 0 else axis + syms[0].ndim
                    if norm_ax == 1 and (
                        syms[0].shape[1] == self._n_atoms
                        or (
                            syms[0].ndim == 2
                            and int(syms[0].shape[1]) % self._n_atoms == 0
                        )
                    ):
                        if self._ntypes == 1:
                            return syms[0]
                        tr = self.tracer
                        dt = syms[0].dtype
                        np_dt = np.float64 if dt == "float64" else np.float32
                        eye = tr.asarray(np.eye(self._ntypes, dtype=np_dt), dtype=dt)
                        loc_t = tr.reshape(self._loc_atype, (self._n_atoms,))
                        flattened_2d = (
                            syms[0].ndim == 2 and int(syms[0].shape[1]) != self._n_atoms
                        )
                        if flattened_2d:
                            stride = int(syms[0].shape[1]) // self._n_atoms
                            work = [
                                tr.reshape(s, (int(s.shape[0]), self._n_atoms, stride))
                                for s in syms
                            ]
                        else:
                            work = syms
                        tail_ndim = work[0].ndim - 2
                        oh = tr.reshape(
                            tr.take(eye, loc_t, axis=0),
                            (1, self._n_atoms, self._ntypes) + (1,) * tail_ndim,
                        )
                        stacked = tr.stack(work, axis=2)
                        merged = tr.sum(stacked * oh, axis=2)
                        if flattened_2d:
                            return tr.reshape(
                                merged, (int(syms[0].shape[0]), int(syms[0].shape[1]))
                            )
                        return merged

            res = super()._lower_node(node, invals)

            in_tags = {
                tag
                for raw_inp in node.inputs
                if (tag := self._node_branch_tag(raw_inp)) is not None
            }
            if len(in_tags) == 1:
                self._branch_type[node.name] = next(iter(in_tags))
            return res

    return _DeepmdPerTypeGraphLowerer


def _make_deepmd_pb_custom_handlers(
    d: DenseNlistInputs,
    *,
    ext_atype: typing.Any,
    loc_atype: typing.Any,
    ntypes: int,
    rcut: float,
) -> dict[
    str, typing.Callable[[TfGraphDefLowerer, TfNodeDef, list[typing.Any]], typing.Any]
]:
    """Build TensorIR lowering handlers for DeePMD-kit's forward-energy TF custom ops."""
    tr = d.tracer
    dt = d.extended_coord.dtype
    nloc = d.n_atoms
    nnei = d.nsel

    def _compute_env_mat_common(
        lowerer: TfGraphDefLowerer,
        node: TfNodeDef,
        invals: list[typing.Any],
        *,
        radial_only: bool,
        mixed_types: bool,
    ) -> list[typing.Any]:
        # Inputs: [coord, atype, natoms, box, mesh, t_avg, t_std]
        t_avg = np.asarray(invals[5], dtype=np.float64)
        t_std = np.asarray(invals[6], dtype=np.float64)
        rc = float(
            node.attr_f("rcut")
            if "rcut" in node.attrs and node.attr_f("rcut") > 0.0
            else node.attr_f("rcut_r", rcut)
        )
        rs = float(
            node.attr_f("rcut_smth")
            if "rcut_smth" in node.attrs
            else node.attr_f("rcut_r_smth", 0.5)
        )

        coord_m = tr.reshape(d.extended_coord, (d.n_all, 3))
        nlist_flat = tr.reshape(d.nlist, (nloc * nnei,))
        coord_r = tr.reshape(tr.take(coord_m, nlist_flat, axis=0), (1, nloc, nnei, 3))
        coord_l = tr.reshape(d.extended_coord[:, :nloc, :], (1, nloc, 1, 3))
        diff = coord_r - coord_l

        mask = d.nlist_mask  # (1, nloc, nnei) bool
        mask_f = tr.astype(mask, dt)
        mask_f4: typing.Any = tr.expand_dims(mask_f, axis=-1)

        r2 = tr.sum(tr.square(diff), axis=-1, keepdims=True)
        r = tr.sqrt(r2 + (1.0 - mask_f4))
        sw = _compute_smooth_weight(tr, r, rs, rc) * mask_f4

        inv_r = sw / r
        if radial_only:
            env_mat = inv_r  # (1, nloc, nnei, 1)
            ch = 1
        else:
            inv_r2 = inv_r / r
            env_mat = tr.concat([inv_r, diff * inv_r2], axis=-1)  # (1, nloc, nnei, 4)
            ch = 4

        avg_sym = lowerer.as_symbolic(t_avg.reshape(-1, nnei, ch), dtype=dt)
        std_sym = lowerer.as_symbolic(t_std.reshape(-1, nnei, ch), dtype=dt)
        loc_t = tr.reshape(loc_atype, (nloc,))
        avg_l = tr.reshape(tr.take(avg_sym, loc_t, axis=0), (1, nloc, nnei, ch))
        std_l = tr.reshape(tr.take(std_sym, loc_t, axis=0), (1, nloc, nnei, ch))
        descrpt = tr.reshape((env_mat - avg_l) / std_l, (1, nloc, nnei * ch))

        rij = tr.reshape(diff * mask_f4, (1, nloc, nnei * 3))
        register_masked = getattr(lowerer, "register_masked_int", None)
        if mixed_types:
            ext_t = tr.reshape(ext_atype, (d.n_all,))
            nei_type = tr.reshape(tr.take(ext_t, nlist_flat, axis=0), (1, nloc, nnei))
            if register_masked is not None:
                register_masked(
                    node.name,
                    4,
                    valid_idx=nei_type,
                    pad_idx=ntypes,
                    mask=mask,
                )
            return [descrpt, None, rij, d.nlist, nei_type, mask]
        if register_masked is not None:
            register_masked(
                node.name,
                3,
                valid_idx=d.nlist,
                pad_idx=-1,
                mask=mask,
            )
        return [descrpt, None, rij, d.nlist]

    def _prod_env_mat_a_mix(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> list[typing.Any]:
        return _compute_env_mat_common(
            lowerer, node, invals, radial_only=False, mixed_types=True
        )

    def _prod_env_mat_a(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> list[typing.Any]:
        return _compute_env_mat_common(
            lowerer, node, invals, radial_only=False, mixed_types=False
        )

    def _prod_env_mat_r(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> list[typing.Any]:
        return _compute_env_mat_common(
            lowerer, node, invals, radial_only=True, mixed_types=False
        )

    def _tabulate_fusion_se_a_or_atten(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> typing.Any:
        # Inputs: [table, table_info, em_x, em, (optional) two_embed]
        table_np = np.asarray(invals[0], dtype=np.float64)
        table_info = np.asarray(invals[1], dtype=np.float64).ravel()
        em_x = lowerer.as_symbolic(invals[2], dtype=dt)  # (nloc, nnei)
        em = lowerer.as_symbolic(invals[3], dtype=dt)  # (nloc, nnei, 4)
        two_embed = (
            lowerer.as_symbolic(invals[4], dtype=dt)
            if len(invals) >= 5 and invals[4] is not None
            else None
        )
        last_layer_size = int(node.attr_i("last_layer_size"))
        n_em = int(em.shape[0])
        n_nb = int(em.shape[1])
        x_flat = tr.reshape(em_x, (n_em * n_nb,))
        var_flat = _eval_two_region_quintic_table(
            lowerer, x_flat, table_np, table_info, last_layer_size, dt
        )
        var = tr.reshape(var_flat, (n_em, n_nb, last_layer_size))
        if two_embed is not None:
            te = tr.reshape(two_embed, (n_em, n_nb, last_layer_size))
            var = var * te + var
        # Contract (n_em, 4, n_nb) @ (n_em, n_nb, M) -> (n_em, 4, M)
        return tr.matmul(tr.permute_dims(em, (0, 2, 1)), var)

    def _tabulate_fusion_se_r(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> typing.Any:
        # Inputs: [table, table_info, em] -> (nloc, nnei, last_layer_size)
        table_np = np.asarray(invals[0], dtype=np.float64)
        table_info = np.asarray(invals[1], dtype=np.float64).ravel()
        em = lowerer.as_symbolic(invals[2], dtype=dt)  # (nloc, nnei)
        last_layer_size = int(node.attr_i("last_layer_size"))
        n_em = int(em.shape[0])
        n_nb = int(em.shape[1])
        x_flat = tr.reshape(em, (n_em * n_nb,))
        var_flat = _eval_two_region_quintic_table(
            lowerer, x_flat, table_np, table_info, last_layer_size, dt
        )
        return tr.reshape(var_flat, (n_em, n_nb, last_layer_size))

    def _tabulate_fusion_se_t(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> typing.Any:
        # Inputs: [table, table_info, em_x, em] -> (nloc, last_layer_size)
        table_np = np.asarray(invals[0], dtype=np.float64)
        table_info = np.asarray(invals[1], dtype=np.float64).ravel()
        em_x = lowerer.as_symbolic(invals[2], dtype=dt)
        em = lowerer.as_symbolic(invals[3], dtype=dt)  # (nloc, nnei_i, nnei_j)
        last_layer_size = int(node.attr_i("last_layer_size"))
        n_em = int(em.shape[0])
        n_pair = int(math.prod(int(s) for s in em.shape[1:]))
        x_flat = tr.reshape(em_x, (n_em * n_pair,))
        var_flat = _eval_three_region_quintic_table_se_t(
            lowerer, x_flat, table_np, table_info, last_layer_size, dt
        )
        var = tr.reshape(var_flat, (n_em, n_pair, last_layer_size))
        ll = tr.reshape(em_x, (n_em, n_pair, 1))
        return tr.sum(var * ll, axis=1)

    def _soft_min_switch(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> list[typing.Any]:
        rij = lowerer.as_symbolic(invals[1], dtype=dt)
        alpha = float(node.attr_f("alpha"))
        rmin = float(node.attr_f("rmin"))
        rmax = float(node.attr_f("rmax"))

        dr = tr.reshape(rij, (1, nloc, nnei, 3))
        mask_f = tr.astype(d.nlist_mask, dt)
        r2 = tr.sum(tr.square(dr), axis=-1)
        rr = tr.sqrt(r2 + (1.0 - mask_f))
        # Shift by stop_gradient(min_valid_r) so exp(-(r - r_min)/alpha) stays
        # accurate in float32 even when r / alpha > 80 without altering derivatives.
        r_min_sg = tr.stop_gradient(
            tr.min(
                tr.where(d.nlist_mask, rr, tr.full_like(rr, 1e9)),
                axis=-1,
                keepdims=True,
            )
        )
        lo = -80.0 if dt == "float32" else -700.0
        ee = tr.exp(tr.clip(-(rr - r_min_sg) / alpha, lo, 0.0)) * mask_f
        aa = tr.sum(ee, axis=-1)
        bb = tr.sum(rr * ee, axis=-1)
        has_nbr = aa > 0.0
        smin = bb / tr.where(has_nbr, aa, tr.ones_like(aa))
        sw_val = tr.where(
            has_nbr, _compute_smooth_weight(tr, smin, rmin, rmax), tr.zeros_like(aa)
        )
        return [sw_val, None]

    def _pair_tab(
        lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[typing.Any]
    ) -> list[typing.Any]:
        tab_info = np.asarray(invals[0], dtype=np.float64).ravel()
        tab_data = np.asarray(invals[1], dtype=np.float64).ravel()
        rij = lowerer.as_symbolic(invals[3], dtype=dt)

        rmin = float(tab_info[0])
        hh = float(tab_info[1])
        nspline = round(float(tab_info[2]))
        nt_tab = round(float(tab_info[3])) if tab_info.size >= 4 else ntypes

        raw = tab_data.reshape(nt_tab, nt_tab, nspline, 4)[..., ::-1]
        coeffs = np.ascontiguousarray(
            raw.reshape(nt_tab * nt_tab, nspline, 4).transpose(1, 0, 2)
        )
        np_dt = np.float64 if dt == "float64" else np.float32
        tbl = tr.asarray(coeffs.astype(np_dt, copy=False), dtype=dt)

        dr = tr.reshape(rij, (1, nloc, nnei, 3))
        mask_f = tr.astype(d.nlist_mask, dt)
        r2 = tr.sum(tr.square(dr), axis=-1)
        rr = tr.sqrt(r2 + (1.0 - mask_f))
        rr_flat = tr.reshape(rr, (nloc * nnei,))
        all_e = tr.cubic_spline_1d(
            rr_flat,
            tbl,
            lower=Fraction(rmin),
            inv_step=Fraction(1.0 / hh),
            deriv=0,
        )
        all_e = tr.reshape(all_e, (1, nloc, nnei, nt_tab, nt_tab))
        eye_sym = tr.asarray(np.eye(nt_tab, dtype=np_dt), dtype=dt)
        loc_t = tr.reshape(loc_atype, (1, nloc))
        ext_t = tr.reshape(ext_atype, (d.n_all,))
        nlist_flat = tr.reshape(d.nlist, (nloc * nnei,))
        j_type = tr.reshape(tr.take(ext_t, nlist_flat, axis=0), (1, nloc, nnei))
        i_oh = tr.take(eye_sym, loc_t, axis=0)[:, :, None, :]
        j_oh = tr.take(eye_sym, j_type, axis=0)
        ener = tr.sum(tr.sum(all_e * j_oh[:, :, :, None, :], axis=-1) * i_oh, axis=-1)
        r_upper = rmin + nspline * hh
        ener = tr.where(rr < r_upper, ener, tr.zeros_like(ener))
        ener = tr.where(d.nlist_mask, ener, tr.zeros_like(ener))
        atom_ener = 0.5 * tr.sum(ener, axis=-1)
        return [atom_ener, None, None]

    return {
        "ProdEnvMatAMix": _prod_env_mat_a_mix,
        "ProdEnvMatA": _prod_env_mat_a,
        "DescrptSeA": _prod_env_mat_a,
        "DescrptNorot": _prod_env_mat_a,
        "ProdEnvMatR": _prod_env_mat_r,
        "DescrptSeR": _prod_env_mat_r,
        "TabulateFusionSeAtten": _tabulate_fusion_se_a_or_atten,
        "TabulateFusionSeA": _tabulate_fusion_se_a_or_atten,
        "TabulateFusion": _tabulate_fusion_se_a_or_atten,
        "TabulateFusionSeR": _tabulate_fusion_se_r,
        "TabulateFusionSeT": _tabulate_fusion_se_t,
        "SoftMinSwitch": _soft_min_switch,
        "PairTab": _pair_tab,
    }


def _find_output_names(graph: TfGraphDef) -> tuple[str, str]:
    """Locate total-energy and atomic-energy output names across v0.12–v3.x graphs."""
    by_name = graph.node_map()
    if "o_energy" in by_name and "o_atom_energy" in by_name:
        return "o_energy", "o_atom_energy"
    if "energy_test" in by_name and "atom_energy_test" in by_name:
        # DeePMD-kit v0.12 frozen graph naming convention.
        return "energy_test", "atom_energy_test"
    raise ValueError(
        "Frozen TensorFlow .pb graph does not contain DeePMD output nodes "
        "('o_energy'/'o_atom_energy' or v0.12 'energy_test'/'atom_energy_test')."
    )


def _extract_sel_from_env_node(env_node: TfNodeDef, *, is_radial: bool) -> list[int]:
    keys = ("sel", "sel_r", "sel_a") if is_radial else ("sel_a", "sel", "sel_r")
    for key in keys:
        vals = [int(v) for v in env_node.attr_list(key)]
        if vals and any(s > 0 for s in vals):
            return vals
    raise ValueError(
        f"Environment-matrix node {env_node.name!r} ({env_node.op}) has empty sel/sel_a/sel_r."
    )


def load_and_trace_deepmd_tf_pb(
    path: Path,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    fparam: typing.Sequence[float] | np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    trace_n_atoms: int = 17,
    trace_n_all: int | None = None,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace any frozen DeePMD-kit TensorFlow ``.pb`` (v0.12–v3.x) directly into dynamic TensorIR.

    Requires neither ``tensorflow`` nor ``google.protobuf``: parses the frozen
    ``GraphDef`` with :mod:`generative_compiler.tf_graphdef`, lowers the forward
    energy subgraph via :func:`trace_dense_nlist_mlip`, and derives exact
    conservative forces and virials via TensorIR symbolic reverse-mode AD.
    """
    tf_gd = _require_tf_graphdef(path)
    try:
        graph = tf_gd.load_graph_def(path)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Failed to parse TensorFlow frozen graph {path} (.pb): {exc}"
        ) from exc
    nodes = graph.node_map()
    e_out_name, ae_out_name = _find_output_names(graph)

    # Extract species type_map (supporting v0.12–v3.x naming and missing tmap).
    tmap_node = nodes.get("model_attr/tmap") or nodes.get("tmap")
    tmap_str = (
        _decode_str_tensor(tmap_node.attr_tensor("value"))
        if tmap_node is not None
        else ""
    )
    full_type_map = tuple(tmap_str.split()) if tmap_str.strip() else ()
    if not full_type_map:
        nt_node = nodes.get("descrpt_attr/ntypes") or nodes.get("t_ntypes")
        nt_val = (
            int(nt_node.attr_tensor("value").item())
            if nt_node is not None and nt_node.attr_tensor("value") is not None
            else 0
        )
        if species is not None and (nt_val == 0 or len(species) == nt_val):
            full_type_map = tuple(str(s) for s in species)
        elif nt_val > 0:
            full_type_map = tuple(f"T{i}" for i in range(nt_val))
        else:
            raise ValueError(
                f"Frozen DeePMD .pb {path} is missing 'model_attr/tmap' and "
                "'descrpt_attr/ntypes' ('t_ntypes'); pass species=[...] explicitly."
            )
    ntypes = len(full_type_map)

    try:
        pruned = graph.prune_to_outputs([e_out_name, ae_out_name])
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Frozen TensorFlow .pb {path} has an invalid graph structure: {exc}"
        ) from exc
    pruned_ops = {n.op for n in pruned}
    env_nodes = [n for n in pruned if n.op in _ALL_ENV_MAT_OPS]
    if not env_nodes:
        raise ValueError(
            f"Frozen TensorFlow .pb {path} does not contain a supported DeePMD "
            f"environment-matrix op ({sorted(_ALL_ENV_MAT_OPS)}); "
            f"found ops: {sorted(pruned_ops)}"
        )
    if len(env_nodes) > 1:
        raise ValueError(
            f"Frozen TensorFlow .pb {path} contains {len(env_nodes)} environment-matrix "
            "descriptors (multi-descriptor hybrid TF .pb); convert via "
            f"`dp convert-backend {path.name} {path.stem}.dp`."
        )
    env_node = env_nodes[0]
    mixed_types = env_node.op in _ENV_MAT_MIX_OPS
    is_radial = env_node.op in _ENV_MAT_R_OPS
    sel_list = _extract_sel_from_env_node(env_node, is_radial=is_radial)

    rcut = float(env_node.attr_f("rcut", 0.0) or env_node.attr_f("rcut_r", 0.0))
    if rcut <= 0.0:
        rcut_node = nodes.get("descrpt_attr/rcut") or nodes.get("t_rcut")
        if rcut_node is not None and rcut_node.attr_tensor("value") is not None:
            rcut = float(rcut_node.attr_tensor("value").item())
    if rcut <= 0.0:
        raise ValueError(f"Could not determine positive rcut from frozen .pb {path}")

    # Preflight check: verify every placeholder and op in the energy subgraph is supported up front.
    known_custom_ops = {
        op_name: (lambda *_a: None)
        for op_name in (*_ALL_ENV_MAT_OPS, *_TABULATE_OPS, "SoftMinSwitch", "PairTab")
    }
    placeholder_names = {n.name for n in pruned if n.op == "Placeholder"}
    unknown_phs = sorted(placeholder_names - _SUPPORTED_PLACEHOLDERS)
    if unknown_phs:
        raise ValueError(
            f"Frozen TensorFlow .pb {path} requires unsupported placeholder input(s) "
            f"{unknown_phs}; supported DeePMD placeholders are "
            f"{sorted(_SUPPORTED_PLACEHOLDERS - {'t_aparam'})}."
        )
    missing = tf_gd.inspect_unsupported_ops(
        graph,
        [e_out_name, ae_out_name],
        input_names=placeholder_names,
        custom_op_handlers=known_custom_ops,
    )
    if missing:
        detail = ", ".join(
            f"{op} ({len(names)}x, e.g. {names[0]!r})"
            for op, names in sorted(missing.items())
        )
        raise ValueError(
            f"Frozen TensorFlow .pb {path} uses unsupported custom op(s) in its "
            f"energy subgraph: {detail}. If supported by upstream deepmd-kit, "
            f"convert via `dp convert-backend {path.name} {path.stem}.dp`."
        )

    # Resolve optional species subset mapping (per-type dense-nlist requires full order).
    sel_idx: np.ndarray | None = None
    if species is not None:
        active_species = tuple(str(s) for s in species)
        tmap_index = {sym: idx for idx, sym in enumerate(full_type_map)}
        missing_sp = [s for s in active_species if s not in tmap_index]
        if missing_sp:
            raise ValueError(
                f"Requested species {missing_sp!r} not in .pb type_map {full_type_map!r}"
            )
        idx_arr = np.asarray([tmap_index[s] for s in active_species], dtype=np.int64)
        if len(idx_arr) != len(full_type_map) or not np.array_equal(
            idx_arr, np.arange(len(full_type_map))
        ):
            if not mixed_types:
                raise ValueError(
                    f"Per-type frozen .pb {path} requires full species order "
                    f"{full_type_map!r}, got {active_species!r}"
                )
            sel_idx = idx_arr
    else:
        active_species = full_type_map

    # Detect architecture tag for reporting.
    is_compressed = bool(pruned_ops & _TABULATE_OPS)
    if mixed_types:
        base_arch = "deepmd-tf-se_atten"
    elif is_radial:
        base_arch = "deepmd-tf-se_e2_r"
    elif "TabulateFusionSeT" in pruned_ops:
        base_arch = "deepmd-tf-se_e3"
    else:
        base_arch = "deepmd-tf-se_e2_a"
    arch = f"{base_arch}-compressed" if is_compressed else base_arch

    # Guard trace_n_atoms / trace_n_all against aliasing with static model dimensions.
    nsel_total = sum(sel_list)
    forbidden_dims = {ntypes, ntypes + 1, nsel_total}
    eff_trace_n_atoms = int(trace_n_atoms)
    if eff_trace_n_atoms in forbidden_dims:
        for cand in (
            19,
            23,
            29,
            31,
            37,
            41,
            43,
            47,
            53,
            59,
            61,
            67,
            71,
            73,
            79,
            83,
            89,
            97,
        ):
            if cand not in forbidden_dims:
                eff_trace_n_atoms = cand
                break
    n_all_eff = int(trace_n_all) if trace_n_all is not None else eff_trace_n_atoms + 6
    if trace_n_all is None and n_all_eff in (forbidden_dims | {eff_trace_n_atoms}):
        for delta in range(7, 64):
            cand = eff_trace_n_atoms + delta
            if cand not in (forbidden_dims | {eff_trace_n_atoms}):
                n_all_eff = cand
                break

    needs_fparam = "t_fparam" in placeholder_names
    needs_aparam = "t_aparam" in placeholder_names
    if needs_fparam and fparam is None:
        raise ValueError(
            f"Frozen .pb {path} requires frame parameters ('t_fparam'); pass fparam=..."
        )
    if needs_aparam:
        raise ValueError(
            f"Frozen .pb {path} requires dynamic per-atom parameters ('t_aparam'), "
            "which cannot be baked as a static trace-time constant for dynamic-N "
            "compilation. Convert via `dp convert-backend` if supported."
        )
    _ = aparam

    def _dense_energy_fn(d: DenseNlistInputs) -> tuple[typing.Any, typing.Any]:
        tr = d.tracer
        if sel_idx is not None:
            sel_t = tr.asarray(sel_idx, dtype="int64")
            ext_t_mapped = tr.take(sel_t, d.extended_atype, axis=0)
            loc_t_mapped = tr.take(sel_t, d.local_atype, axis=0)
        else:
            ext_t_mapped = d.extended_atype
            loc_t_mapped = d.local_atype

        natoms_vec = np.zeros(ntypes + 2, dtype=np.int32)
        natoms_vec[0] = d.n_atoms
        natoms_vec[1] = d.n_all
        natoms_vec[2] = d.n_atoms  # sum(natoms[2:]) == nloc

        handlers = _make_deepmd_pb_custom_handlers(
            d,
            ext_atype=ext_t_mapped,
            loc_atype=loc_t_mapped,
            ntypes=ntypes,
            rcut=rcut,
        )
        sym_zero_n = tr.zeros_like(d.extended_coord[0, : d.n_atoms, 0])
        per_type_lowerer_cls = _make_per_type_lowerer_cls(tf_gd)
        lowerer = per_type_lowerer_cls(
            graph,
            tr,
            n_atoms=d.n_atoms,
            ntypes=ntypes,
            loc_atype=loc_t_mapped,
            nlist_mask=d.nlist_mask,
            sym_zero_n=sym_zero_n,
            default_float_dtype=edge_dtype,
            float_dtype_override=edge_dtype,
            custom_op_handlers=handlers,
            sym_zero_anchors=(sym_zero_n,),
        )
        feed_inputs: dict[str, typing.Any] = {
            "t_coord": tr.reshape(d.extended_coord, (d.n_all * 3,)),
            "t_type": tr.reshape(ext_t_mapped, (d.n_all,)),
            "t_natoms": natoms_vec,
            "t_box": np.zeros(9, dtype=np.float64),
            "t_mesh": np.zeros(6, dtype=np.int32),
        }
        if needs_fparam and fparam is not None:
            fp_arr = np.asarray(fparam, dtype=np.dtype(edge_dtype)).reshape(1, -1)
            feed_inputs["t_fparam"] = tr.asarray(fp_arr, dtype=edge_dtype)

        o_energy, o_atom_energy = lowerer.run(
            inputs=feed_inputs,
            output_names=[e_out_name, ae_out_name],
        )
        atom_e = tr.reshape(o_atom_energy, (d.n_atoms,))
        tot_e = tr.reshape(o_energy, ())
        return tot_e, atom_e

    return trace_dense_nlist_mlip(
        _dense_energy_fn,
        rcut=rcut,
        species=active_species,
        sel=sel_list,
        mixed_types=mixed_types,
        architecture=arch,
        trace_n_atoms=eff_trace_n_atoms,
        trace_n_all=n_all_eff,
        edge_dtype=edge_dtype,
        training_level="DeePMD TensorFlow .pb",
    )
