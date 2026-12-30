"""Zero-hardcode universal DeePMD-kit Array-API frontend for GenerativeMD (``frontend="deepmd"``).

Provides a **single universal interface** (:func:`load_and_trace_deepmd`) that
directly traces ``deepmd.dpmodel``'s own pure Array-API forward passes into
dynamic TensorIR — with **zero** per-architecture math re-implementation:

  - **Graph-native models** (``am.uses_graph_lower() == True``: ``se_atten`` /
    ``dpa1``, ``se_atten_v2``, ``dpa2``, ``dpa4`` / ``sezm``, ``dpa4c``, and
    any future graph-native ``deepmd-kit`` architecture): directly traces
    ``am.forward_common_atomic_graph(graph, atype, ...)`` onto dynamic
    ``(N, E)`` or ``(N, E, P)`` edge graphs. Static type-embedding / FiLM
    subgraphs are folded and pure 1D radial trunks are automatically tabulated
    into ``cubic_spline_1d`` by the model-agnostic TensorIR compiler.
  - **Dense neighbor-list models** (``am.uses_graph_lower() == False``:
    ``se_e2_a``, ``se_e2_r``, ``se_e3``, ``se_e3_tebd``, ``dpa3``, ``hybrid``,
    ``pairtab``, ``zbl``, ``linear``, and any future ``deepmd-kit`` plugin):
    directly traces ``am.forward_common_atomic(extended_coord, extended_atype,
    nlist, mapping=mapping, ...)`` onto dynamic ``(N, M)`` dense-``nlist``
    TensorIR with exact conservative forces ``F = -dE/dx`` and exact periodic
    virials ``W_ab = sum_k x_{k,a} * F_{k,b}``.
  - **All checkpoint formats**: live ``deepmd.dpmodel`` instances, serialized
    ``dict``s, ``.dp`` / ``.json`` / ``.yaml`` / ``.jax``, ``pt_expt`` ``.pt2``
    archives (via embedded ``model/extra/model.json``), frozen TorchScript
    ``.pth``, and PyTorch single-task / multi-task ``.pt`` checkpoints.

.. warning::
   **DeePMD-kit backend compatibility (TensorFlow ``.pb`` / ``se_atten_v2``):**
   ``GenerativeMD`` traces ``deepmd.dpmodel`` (``deepmd-kit >= 3.2``). When
   training new models for ``GenerativeMD``, always use the **PyTorch
   (``dp --pt``)** or **JAX (``dp --jax``)** backend (producing ``.pt``,
   ``.pth``, ``.pt2``, ``.dp``, or ``.jax`` checkpoints).

   Legacy TensorFlow frozen graphs (``.pb``) are not loaded directly:

   - Compatible legacy TF architectures (``se_e2_a``, ``se_e2_r``, ``se_e3``,
     ``dpa2``, ``dpa3``) can be converted first with
     ``dp convert-backend model.pb model.dp``.
   - **Do NOT train ``se_atten_v2`` (or ``se_atten`` with
     ``smooth_type_embedding=True``) on the TensorFlow (``dp --tf``) backend**:
     upstream ``deepmd-kit`` permanently blocks ``dp convert-backend`` for TF
     ``se_atten_v2`` (``RuntimeError: The implementation for
     smooth_type_embedding is inconsistent with other backends``) due to an
     irreconcilable mathematical discrepancy between TF and
     ``dpmodel``/PyTorch/JAX, so such ``.pb`` models cannot be converted or
     used in ``GenerativeMD`` without retraining on ``dp --pt`` or ``dp --jax``.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import pickle
import sys
import typing
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import (
    _TRACE_PATCH_LOCK,
    ArrayApiTracer,
    TracedMlipProgram,
)
from generative_compiler.mlip.spec import (
    DenseNlistInputs,
    EdgeGraphInputs,
    MlipModelSpec,
    trace_dense_nlist_mlip,
    trace_edge_mlip,
)

if typing.TYPE_CHECKING:
    from generative_compiler.array_api.array import SymbolicArray


# ============================================================================
# 1. Thin Array-API Compatibility Shims for deepmd.dpmodel (Zero Model Math)
# ============================================================================
def _collect_linear_models(am: typing.Any) -> list[typing.Any]:
    """Collect any ``LinearEnergyAtomicModel`` (incl. ZBL) instances in ``am``."""
    found: list[typing.Any] = []
    if hasattr(am, "mapping_list") and hasattr(am, "models"):
        found.append(am)
        for sub in am.models:
            found.extend(_collect_linear_models(sub))
    return found


def _find_charge_spin_descriptor(am: typing.Any) -> typing.Any | None:
    if hasattr(am, "models") and isinstance(am.models, (list, tuple)):
        for m in am.models:
            found = _find_charge_spin_descriptor(m)
            if found is not None:
                return found
        return None
    desc = getattr(am, "descriptor", None)
    if desc is None:
        return None
    if getattr(desc, "charge_spin_embedding", None) is not None:
        return desc
    if hasattr(desc, "descrpt_list"):
        for c in desc.descrpt_list:
            if getattr(c, "charge_spin_embedding", None) is not None:
                return c
    return None


def _stable_tracer_sigmoid(tracer: ArrayApiTracer, x: SymbolicArray) -> SymbolicArray:
    """Overflow-free FP32 sigmoid via compact [-80, 80] clamp so AD stays NaN-free and minimal."""
    x_safe = tracer.clip(x, -80.0, 80.0)
    return tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.negative(x_safe))))


def _make_stable_silut(
    tracer: ArrayApiTracer, activation_function: str
) -> typing.Callable[[object], object]:
    """Build a numerically stable ``silut:<threshold>`` activation matching DeePMD-kit."""
    threshold = (
        float(activation_function.split(":")[-1]) if ":" in activation_function else 3.0
    )
    sig_t = float(1.0 / (1.0 + np.exp(-threshold)))
    slope = float(sig_t + threshold * sig_t * (1.0 - sig_t))
    const = float(threshold * sig_t)

    def _fn(x: object) -> object:
        v = tracer._as_vibe(x)
        return tracer.where(
            v < threshold,
            tracer.multiply(v, _stable_tracer_sigmoid(tracer, v)),
            tracer.add(
                tracer.tanh(tracer.multiply(slope, tracer.subtract(v, threshold))),
                const,
            ),
        )

    return _fn


def _precompute_isolated_atom_energy_baseline(am: typing.Any) -> np.ndarray | None:
    """Precompute per-type isolated-atom fitting baseline in pure NumPy before tracing.

    Descriptors such as DPA4C retain non-zero center-type / coordination-floor
    features when a node has zero edges, so ``DPAtomicModel`` exposes
    ``_apply_exact_isolated_atom_energy_baseline`` using
    ``descriptor.isolated_atom_descriptors(1)``. Evaluating that tiny static
    ``[ntypes]`` table in NumPy before installing tracer patches keeps the
    traced TensorIR graph both namespace-clean and zero-overhead.
    """
    fitting_net = getattr(am, "fitting_net", None)
    descriptor = getattr(am, "descriptor", None)
    atom_ener = getattr(fitting_net, "atom_ener", None)
    isolated_builder = getattr(descriptor, "isolated_atom_descriptors", None)
    if (
        fitting_net is None
        or atom_ener is None
        or not any(value is not None for value in atom_ener)
        or isolated_builder is None
    ):
        return None
    isolated_batch = np.asarray(isolated_builder(1))
    isolated_table = isolated_batch[0]
    nt = len(atom_ener)
    isolated_atype = np.arange(nt, dtype=np.int64)
    if hasattr(fitting_net, "call_graph"):
        isolated_ret = fitting_net.call_graph(
            isolated_table,
            isolated_atype,
            gr=None,
            g2=None,
            h2=None,
            fparam=None,
            aparam=None,
        )
        baseline_by_type = np.asarray(isolated_ret["energy"], dtype=np.float64)
    else:
        isolated_ret = fitting_net(
            isolated_batch,
            isolated_atype.reshape(1, -1),
            gr=None,
            g2=None,
            h2=None,
            fparam=None,
            aparam=None,
        )
        baseline_by_type = np.asarray(isolated_ret["energy"][0], dtype=np.float64)
    active = np.asarray([value is not None for value in atom_ener], dtype=bool)
    baseline_by_type = np.where(active[:, None], baseline_by_type.reshape(nt, -1), 0.0)
    return np.ascontiguousarray(baseline_by_type)


@contextlib.contextmanager
def _patch_deepmd_trace_helpers(
    tr: ArrayApiTracer,
    am: typing.Any,
    *,
    pair_q: SymbolicArray | None = None,
    pair_k: SymbolicArray | None = None,
    charge_idx: SymbolicArray | None = None,
    spin_idx: SymbolicArray | None = None,
    isolated_baseline: np.ndarray | None = None,
) -> typing.Iterator[None]:
    """Temporarily bridge non-Array-API Python/NumPy idioms in ``deepmd.dpmodel``.

    Contains zero descriptor or fitting equations: only maps scatter/softmax/
    activation/index-table helpers to ``ArrayApiTracer`` primitives so unmodified
    ``deepmd.dpmodel`` code traces directly into TensorIR.
    """

    dp_act = importlib.import_module("deepmd.dpmodel.utils.network")
    dp_bam = importlib.import_module("deepmd.dpmodel.atomic_model.base_atomic_model")

    orig_get_act = getattr(dp_act, "get_activation_fn", None)

    def _xp_add_at(
        arr: typing.Any, indices: typing.Any, values: typing.Any
    ) -> typing.Any:
        return tr.scatter_add(arr, indices, values)

    def _xp_maximum_at(
        arr: typing.Any, indices: typing.Any, values: typing.Any
    ) -> typing.Any:
        # Used solely for shift-invariant softmax max-stabilization; stop_gradient
        # keeps reverse-mode AD exact without differentiating through scatter_max.
        return tr.stop_gradient(tr.scatter_max(arr, indices, values))

    def _xp_sig(x: typing.Any) -> typing.Any:
        return _stable_tracer_sigmoid(tr, x)

    def _get_act_fn(activation_function: str) -> typing.Any:
        low = str(activation_function).strip().lower()
        if low.startswith(("silut", "custom_silu")):
            return _make_stable_silut(tr, low)
        if low == "sigmoid":
            return _xp_sig
        if low == "silu":
            return lambda x: x * _xp_sig(x)
        if low == "softplus":
            return lambda x: tr.maximum(x, 0.0) + tr.log1p(tr.exp(-tr.abs(x)))
        assert orig_get_act is not None
        return orig_get_act(activation_function)

    def _remap_atype_to_padding(atype: typing.Any, _ntypes: int) -> typing.Any:
        # All atoms in traced edge graphs / dense nlists carry valid species IDs.
        return atype

    def _center_edge_pairs(
        dst: typing.Any,
        edge_mask: typing.Any,
        n_total: int,
        *,
        include_self: bool = True,
        ordered: bool = True,
        static_nnei: int | None = None,
    ) -> tuple[typing.Any, typing.Any, typing.Any]:
        del dst, n_total, include_self, ordered, static_nnei
        if pair_q is None or pair_k is None:
            raise RuntimeError(
                "center_edge_pairs called without edge-pair inputs (pair_q, pair_k)"
            )
        if edge_mask is None:
            pm = tr.ones((pair_q.shape[0],), dtype="bool")
        else:
            pm = tr.logical_and(
                tr.take(edge_mask, pair_q, axis=0),
                tr.take(edge_mask, pair_k, axis=0),
            )
        return pair_q, pair_k, pm

    def _segment_softmax(
        logits: typing.Any,
        segment_ids: typing.Any,
        num_segments: int,
        mask: typing.Any | None = None,
        phantom_count: typing.Any | None = None,
        phantom_logit: float = 0.0,
        slot_weight: typing.Any | None = None,
    ) -> typing.Any:
        del slot_weight
        dt = logits.dtype
        neg_big = tr.full(
            logits.shape, -1.0e9 if dt == "float32" else -1.0e30, dtype=dt
        )
        if mask is not None:
            mask_b = (
                tr.reshape(mask, (mask.shape[0],) + (1,) * (logits.ndim - 1))
                if mask.ndim < logits.ndim
                else mask
            )
            masked = tr.where(mask_b, logits, neg_big)
        else:
            mask_b = None
            masked = logits
        init_max = tr.full(
            (num_segments, *logits.shape[1:]),
            -1.0e9 if dt == "float32" else -1.0e30,
            dtype=dt,
        )
        seg_max = tr.scatter_max(init_max, segment_ids, masked)
        if phantom_count is not None:
            pc = tr.astype(
                tr.reshape(
                    phantom_count,
                    (num_segments,) + (1,) * (logits.ndim - 1),
                ),
                dt,
            )
            pc_pos = tr.maximum(pc, tr.zeros_like(pc))
            ph_val = tr.full(seg_max.shape, float(phantom_logit), dtype=dt)
            seg_max = tr.where(pc_pos > 0.0, tr.maximum(seg_max, ph_val), seg_max)
        # Softmax is shift-invariant; stop_gradient on the stabilizing max avoids
        # differentiating through scatter_max while preserving exact gradients.
        seg_max_sg = tr.stop_gradient(seg_max)
        shifted = masked - tr.take(seg_max_sg, segment_ids, axis=0)
        ex = tr.exp(tr.clip(shifted, -80.0, 0.0))
        if mask_b is not None:
            ex = tr.where(mask_b, ex, tr.zeros_like(ex))
        denom = tr.scatter_add(
            tr.zeros((num_segments, *logits.shape[1:]), dtype=dt), segment_ids, ex
        )
        if phantom_count is not None:
            ph_term = pc_pos * tr.exp(
                tr.clip(
                    tr.full(seg_max_sg.shape, float(phantom_logit), dtype=dt)
                    - seg_max_sg,
                    -80.0,
                    0.0,
                )
            )
            denom = denom + ph_term
        denom_safe = tr.where(denom > 0.0, denom, tr.ones_like(denom))
        return ex / tr.take(denom_safe, segment_ids, axis=0)

    def _apply_out_stat(
        self: typing.Any, ret: dict[str, typing.Any], atype: typing.Any
    ) -> dict[str, typing.Any]:
        out_bias, _out_std = self._fetch_out_stat(self.bias_keys)
        for kk in self.bias_keys:
            if kk not in ret or out_bias.get(kk) is None:
                continue
            val = ret[kk]
            b_np = np.asarray(out_bias[kk], dtype=np.dtype(val.dtype))
            # out_bias[kk] has shape (1, ntypes, *out_shape) or (ntypes, *out_shape).
            if b_np.ndim > 1 and b_np.shape[0] == 1:
                b_np = b_np[0]
            tail = val.shape[atype.ndim :]
            b_sym = tr.asarray(b_np.reshape((-1, *tail)), dtype=val.dtype)
            ret[kk] = val + tr.take(b_sym, atype, axis=0)
        return ret

    def _pair_tabulated_inter(
        self: typing.Any,
        nlist: typing.Any,
        i_type: typing.Any,
        j_type: typing.Any,
        rr: typing.Any,
    ) -> typing.Any:
        # Lower PairTabAtomicModel's cubic-spline table directly to TensorIR cubic_spline_1d.
        nframes, nloc, nnei = nlist.shape
        rmin = float(self.tab_info[0])
        hh = float(self.tab_info[1])
        nspline = round(float(self.tab_info[2]))
        raw_tab = np.asarray(self.tab_data[...], dtype=np.float64)[..., ::-1]
        nt = int(raw_tab.shape[0])
        coeffs = np.ascontiguousarray(
            raw_tab.reshape(nt * nt, nspline, 4).transpose(1, 0, 2)
        )
        dt = rr.dtype
        tbl = tr.asarray(coeffs.astype(np.dtype(dt), copy=False), dtype=dt)
        rr_flat = tr.reshape(rr, (nframes * nloc * nnei,))
        all_e = tr.cubic_spline_1d(
            rr_flat,
            tbl,
            lower=Fraction(rmin).limit_denominator(10_000_000),
            inv_step=Fraction(1.0 / hh).limit_denominator(10_000_000),
            deriv=0,
        )
        all_e = tr.reshape(all_e, (nframes, nloc, nnei, nt, nt))
        eye_sym = tr.asarray(np.eye(nt, dtype=np.dtype(dt)), dtype=dt)
        i_oh = tr.take(eye_sym, i_type, axis=0)[:, :, None, :]
        j_oh = tr.take(eye_sym, j_type, axis=0)
        ener = tr.sum(tr.sum(all_e * j_oh[:, :, :, None, :], axis=-1) * i_oh, axis=-1)
        r_upper = min(float(self.rcut), rmin + nspline * hh)
        ener = tr.where(rr < r_upper, ener, tr.zeros_like(ener))
        return tr.where(nlist != -1, ener, tr.zeros_like(ener))

    def _build_type_exclude_mask(
        self: typing.Any, nlist: typing.Any, atype_ext: typing.Any
    ) -> typing.Any:
        if len(self.exclude_types) == 0:
            return tr.ones(nlist.shape, dtype="float32")
        nf, nloc, nnei = nlist.shape
        nt = int(self.ntypes)
        tm_np = np.asarray(self.type_mask, dtype=np.float32).reshape(nt + 1, nt + 1)[
            :nt, :nt
        ]
        tm_sym = tr.asarray(np.ascontiguousarray(tm_np), dtype="float32")
        eye_sym = tr.asarray(np.eye(nt, dtype=np.float32), dtype="float32")
        ti = atype_ext[:, :nloc]
        nlist_safe = tr.where(nlist != -1, nlist, 0)
        tj = tr.reshape(
            tr.take(
                tr.reshape(atype_ext, (atype_ext.shape[1],)),
                tr.reshape(nlist_safe, (-1,)),
                axis=0,
            ),
            (nf, nloc, nnei),
        )
        ti_oh = tr.take(eye_sym, ti, axis=0)[:, :, None, :]
        row_j = tr.take(tm_sym, tj, axis=0)
        allowed = tr.sum(row_j * ti_oh, axis=-1)
        return tr.where(nlist != -1, allowed, tr.zeros_like(allowed))

    def _build_edge_exclude_mask(
        self: typing.Any, edge_index: typing.Any, atype: typing.Any
    ) -> typing.Any:
        """Pure-floating one-hot pair exclusion for graph-native DPRc models (e.g. DPA4C).

        Avoids int64 index arithmetic (``ti * (nt + 1) + tj``) so TensorIR keeps
        type controls cleanly separated from floating-point mask arithmetic.
        """
        if len(self.exclude_types) == 0:
            return tr.ones((edge_index.shape[1],), dtype="bool")
        nt = int(self.ntypes)
        tm_np = np.asarray(self.type_mask, dtype=np.float32).reshape(nt + 1, nt + 1)[
            :nt, :nt
        ]
        tm_sym = tr.asarray(np.ascontiguousarray(tm_np), dtype="float32")
        eye_sym = tr.asarray(np.eye(nt, dtype=np.float32), dtype="float32")
        src = edge_index[0]
        dst = edge_index[1]
        t_src = tr.take(atype, src, axis=0)
        t_dst = tr.take(atype, dst, axis=0)
        row_src = tr.take(tm_sym, t_src, axis=0)
        dst_oh = tr.take(eye_sym, t_dst, axis=0)
        allowed = tr.sum(row_src * dst_oh, axis=-1)
        return allowed > 0.5

    # Avoid data-dependent Python int(xp.sum(atype_loc == ti)) ONLY when SeA has type_one_side=False.
    orig_sea_call = None
    dp_sea = sys.modules.get("deepmd.dpmodel.descriptor.se_e2_a")
    if dp_sea is not None and hasattr(dp_sea, "DescrptSeA"):
        orig_sea_call = dp_sea.DescrptSeA.call

        def _sea_block_call(
            self: typing.Any,
            coord_ext: typing.Any,
            atype_ext: typing.Any,
            nlist: typing.Any,
            mapping: typing.Any = None,
            fparam: typing.Any = None,
            **extra_kwargs: typing.Any,
        ) -> typing.Any:
            if self.type_one_side or getattr(self, "compress", False):
                return orig_sea_call(
                    self, coord_ext, atype_ext, nlist, mapping, fparam, **extra_kwargs
                )
            rr, _diff, ww = self.env_mat.call(
                coord_ext, atype_ext, nlist, self.davg[...], self.dstd[...]
            )
            nf, nloc, nnei, _ = rr.shape
            sec = self.sel_cumsum
            ng = self.neuron[-1]
            nfnl = nf * nloc
            exclude_mask = self.emask.build_type_exclude_mask(nlist, atype_ext)
            exclude_mask = tr.astype(exclude_mask, "bool")
            exclude_mask = tr.reshape(exclude_mask, (nfnl, nnei))
            rr = tr.astype(tr.reshape(rr, (nfnl, nnei, 4)), self.dstd.dtype)
            atype_loc = tr.reshape(atype_ext[:, :nloc], (nfnl,))
            gr = tr.zeros((nfnl, ng, 4), dtype=rr.dtype)
            for ti in range(self.ntypes):
                ti_mask = tr.astype(atype_loc == ti, rr.dtype)[:, None, None]
                gr_ti = tr.zeros((nfnl, ng, 4), dtype=rr.dtype)
                for tt in range(self.ntypes):
                    mm = exclude_mask[:, sec[tt] : sec[tt + 1]]
                    rr_t = rr[:, sec[tt] : sec[tt + 1], :] * tr.astype(
                        mm[:, :, None], rr.dtype
                    )
                    gg = self.cal_g(rr_t[..., 0:1], (ti, tt))
                    gr_ti = gr_ti + tr.sum(
                        gg[:, :, :, None] * rr_t[:, :, None, :], axis=1
                    )
                gr = gr + gr_ti * ti_mask
            gr = tr.reshape(gr, (nf, nloc, ng, 4)) / self.nnei
            gr1 = gr[:, :, : self.axis_neuron, :]
            grrg = tr.reshape(
                tr.sum(gr[:, :, :, None, :] * gr1[:, :, None, :, :], axis=4),
                (nf, nloc, ng * self.axis_neuron),
            )
            return grrg, gr[..., 1:], None, None, ww

    func_overrides: dict[str, typing.Any] = {
        "xp_add_at": _xp_add_at,
        "xp_maximum_at": _xp_maximum_at,
        "xp_sig": _xp_sig,
        "xp_sigmoid": _xp_sig,
        "get_activation_fn": _get_act_fn,
        "remap_atype_to_padding": _remap_atype_to_padding,
        "segment_softmax": _segment_softmax,
    }
    if pair_q is not None and pair_k is not None:
        func_overrides["center_edge_pairs"] = _center_edge_pairs

    saved_attrs: list[tuple[typing.Any, str, typing.Any]] = []

    def _set_patch(obj: typing.Any, attr: str, val: typing.Any) -> None:
        saved_attrs.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, val)

    with _TRACE_PATCH_LOCK:
        try:
            for mod_name, mod in list(sys.modules.items()):
                if mod is None or not mod_name.startswith("deepmd.dpmodel"):
                    continue
                for fname, fn_impl in func_overrides.items():
                    if hasattr(mod, fname):
                        _set_patch(mod, fname, fn_impl)

            _set_patch(dp_bam.BaseAtomicModel, "apply_out_stat", _apply_out_stat)

            dp_dpam = sys.modules.get("deepmd.dpmodel.atomic_model.dp_atomic_model")
            if (
                isolated_baseline is not None
                and dp_dpam is not None
                and hasattr(dp_dpam, "DPAtomicModel")
                and hasattr(
                    dp_dpam.DPAtomicModel, "_apply_exact_isolated_atom_energy_baseline"
                )
            ):

                def _apply_iso_baseline(
                    self: typing.Any,
                    ret: dict[str, typing.Any],
                    atype: typing.Any,
                    fparam: typing.Any,
                    aparam: typing.Any,
                    *,
                    graph: bool,
                ) -> dict[str, typing.Any]:
                    del self, graph
                    if "energy" not in ret or fparam is not None or aparam is not None:
                        return ret
                    val = ret["energy"]
                    b_sym = tr.asarray(
                        isolated_baseline.astype(np.dtype(val.dtype), copy=False),
                        dtype=val.dtype,
                    )
                    flat_atype = tr.reshape(atype, (-1,))
                    sub = tr.reshape(tr.take(b_sym, flat_atype, axis=0), val.shape)
                    ret["energy"] = val - sub
                    return ret

                _set_patch(
                    dp_dpam.DPAtomicModel,
                    "_apply_exact_isolated_atom_energy_baseline",
                    _apply_iso_baseline,
                )

            dp_pt = sys.modules.get("deepmd.dpmodel.atomic_model.pairtab_atomic_model")
            if dp_pt is not None and hasattr(dp_pt, "PairTabAtomicModel"):
                _set_patch(
                    dp_pt.PairTabAtomicModel,
                    "_pair_tabulated_inter",
                    _pair_tabulated_inter,
                )

            dp_em = sys.modules.get("deepmd.dpmodel.utils.exclude_mask")
            if dp_em is not None and hasattr(dp_em, "PairExcludeMask"):
                _set_patch(
                    dp_em.PairExcludeMask,
                    "build_type_exclude_mask",
                    _build_type_exclude_mask,
                )
                if hasattr(dp_em.PairExcludeMask, "build_edge_exclude_mask"):
                    _set_patch(
                        dp_em.PairExcludeMask,
                        "build_edge_exclude_mask",
                        _build_edge_exclude_mask,
                    )

            if orig_sea_call is not None and dp_sea is not None:
                _set_patch(dp_sea.DescrptSeA, "call", _sea_block_call)

            for lin_m in _collect_linear_models(am):
                _set_patch(
                    lin_m,
                    "mapping_list",
                    [
                        tr.asarray(np.asarray(m, dtype=np.int64), dtype="int64")
                        for m in lin_m.mapping_list
                    ],
                )

            if charge_idx is not None and spin_idx is not None:
                d4_emb = sys.modules.get("deepmd.dpmodel.descriptor.dpa4_nn.embedding")
                if d4_emb is not None and hasattr(d4_emb, "ChargeSpinEmbedding"):

                    def _cs_call(
                        self: typing.Any,
                        charge_spin: typing.Any,
                        n_nodes: int,
                        dtype: typing.Any = None,
                    ) -> typing.Any:
                        del charge_spin
                        c_emb = tr.take(
                            tr.asarray(
                                self.charge_embedding.adam_type_embedding,
                                dtype=dtype or "float32",
                            ),
                            charge_idx,
                            axis=0,
                        )
                        s_emb = tr.take(
                            tr.asarray(
                                self.spin_embedding.adam_type_embedding,
                                dtype=dtype or "float32",
                            ),
                            spin_idx,
                            axis=0,
                        )
                        combined = tr.reshape(c_emb + s_emb, (1, -1))
                        return tr.broadcast_to(combined, (n_nodes, combined.shape[-1]))

                    _set_patch(d4_emb.ChargeSpinEmbedding, "call", _cs_call)

            yield
        finally:
            for obj, attr, old_val in reversed(saved_attrs):
                setattr(obj, attr, old_val)


# ============================================================================
# 2. Universal Two-Path Tracer (Graph-Native OR Dense-nlist, Zero Hardcoding)
# ============================================================================
def _infer_architecture_name(dp_model: typing.Any) -> str:
    am = dp_model.atomic_model if hasattr(dp_model, "atomic_model") else dp_model
    am_cls = type(am).__name__
    if am_cls == "PairTabAtomicModel":
        return "deepmd_pairtab"
    if am_cls == "DPZBLLinearEnergyAtomicModel":
        return "deepmd_zbl"
    if am_cls == "LinearEnergyAtomicModel":
        return "deepmd_linear"
    desc = getattr(am, "descriptor", None)
    if desc is None:
        return f"deepmd_{am_cls.lower()}"
    mapping = {
        "DescrptSeA": "deepmd_se_e2_a",
        "DescrptSeR": "deepmd_se_e2_r",
        "DescrptSeT": "deepmd_se_e3",
        "DescrptSeTTebd": "deepmd_se_e3_tebd",
        "DescrptDPA1": "deepmd_dpa1",
        "DescrptDPA2": "deepmd_dpa2",
        "DescrptDPA3": "deepmd_dpa3",
        "DescrptDPA4": "dpa4",
        "DescrptDPA4C": "dpa4c",
        "DescrptHybrid": "deepmd_hybrid",
    }
    return mapping.get(type(desc).__name__, f"deepmd_{type(desc).__name__.lower()}")


def _trace_dpmodel_universal(
    dp_model: typing.Any,
    *,
    species: typing.Sequence[str] | None,
    edge_dtype: str,
    tabulate_radial: bool,
    spline_step: float,
    charge_spin: tuple[float, float] | None,
    fparam: typing.Sequence[float] | np.ndarray | None,
    aparam: np.ndarray | None,
    trace_n_atoms: int,
    trace_n_all: int | None,
    trace_n_edges: int,
    trace_n_pairs: int,
    training_level: str = "",
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ANY ``deepmd.dpmodel`` instance via its official Array-API entry point."""
    am = dp_model.atomic_model if hasattr(dp_model, "atomic_model") else dp_model
    if hasattr(am, "fold_vacuum_reference"):
        am.fold_vacuum_reference()
    iso_baseline = (
        _precompute_isolated_atom_energy_baseline(am)
        if fparam is None and aparam is None
        else None
    )

    arch = _infer_architecture_name(dp_model)
    full_type_map = tuple(str(s) for s in am.get_type_map())
    # Prevent symbolic-shape aliasing between dynamic atom count `N` and static
    # padded type tables of length `ntypes` or `ntypes + 1` (e.g. 16-type DPRc).
    nt_full = len(full_type_map)
    if trace_n_atoms in (nt_full, nt_full + 1):
        for cand in (19, 23, 31, 41, 43, 47):
            if cand not in (nt_full, nt_full + 1, trace_n_edges, trace_n_pairs):
                trace_n_atoms = cand
                break
    rcut = float(am.get_rcut())
    if species is not None:
        active_species = tuple(str(s) for s in species)
        sel_idx = np.array(
            [full_type_map.index(s) for s in active_species], dtype=np.int64
        )
    else:
        active_species = full_type_map
        sel_idx = None

    cs_desc = _find_charge_spin_descriptor(am)
    if cs_desc is not None:
        d4_emb = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.embedding")
        cs_vals = (
            charge_spin
            if charge_spin is not None
            else (
                tuple(float(v) for v in cs_desc.default_chg_spin)
                if getattr(cs_desc, "default_chg_spin", None) is not None
                else (0.0, 1.0)
            )
        )
        chg_bin = round(cs_vals[0]) + int(d4_emb.CHARGE_OFFSET)
        spin_bin = round(cs_vals[1])
    else:
        chg_bin = 0
        spin_bin = 0

    uses_graph = bool(
        hasattr(am, "uses_graph_lower")
        and am.uses_graph_lower()
        and hasattr(am, "forward_common_atomic_graph")
    )

    if uses_graph:
        NeighborGraph = importlib.import_module(
            "deepmd.dpmodel.utils.neighbor_graph"
        ).NeighborGraph

        def _graph_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
            tr = g.tracer
            assert g.src_idx is not None
            if sel_idx is not None:
                sel_t = tr.asarray(sel_idx, dtype="int64")
                atype_n = tr.take(sel_t, g.dst_type, axis=0)
            else:
                atype_n = g.dst_type
            charge_idx_c = (
                tr.asarray(np.array([chg_bin], dtype=np.int64), dtype="int64")
                if cs_desc is not None
                else None
            )
            spin_idx_c = (
                tr.asarray(np.array([spin_bin], dtype=np.int64), dtype="int64")
                if cs_desc is not None
                else None
            )
            fp_sym = (
                tr.asarray(
                    np.asarray(fparam, dtype=np.dtype(edge_dtype)).reshape(1, -1),
                    dtype=edge_dtype,
                )
                if fparam is not None
                else None
            )
            ap_sym = (
                tr.asarray(
                    np.asarray(aparam, dtype=np.dtype(edge_dtype)), dtype=edge_dtype
                )
                if aparam is not None
                else None
            )
            edge_index = tr.stack((g.src_idx, g.dst_idx), axis=0)
            with _patch_deepmd_trace_helpers(
                tr,
                am,
                pair_q=g.pair_q,
                pair_k=g.pair_k,
                charge_idx=charge_idx_c,
                spin_idx=spin_idx_c,
                isolated_baseline=iso_baseline,
            ):
                # Model-level pair_exclude_types (e.g., DPRc MM-MM pair exclusion)
                # is applied at graph-build time in DeePMD-kit rather than inside
                # forward_common_atomic_graph, so fold it into ng.edge_mask here.
                pair_excl = getattr(am, "pair_excl", None)
                if pair_excl is not None and len(getattr(pair_excl, "exclude_types", ())) > 0:
                    edge_mask = pair_excl.build_edge_exclude_mask(edge_index, atype_n)
                else:
                    edge_mask = tr.ones((g.n_edges,), dtype="bool")
                ng = NeighborGraph(
                    n_node=np.array([g.n_atoms], dtype=np.int64),
                    edge_index=edge_index,
                    edge_vec=g.edge_vec,
                    edge_mask=edge_mask,
                    n_local=np.array([g.n_atoms], dtype=np.int64),
                )
                ret = am.forward_common_atomic_graph(
                    ng,
                    atype_n,
                    fparam=fp_sym,
                    aparam=ap_sym,
                    charge_spin=charge_spin if cs_desc is not None else None,
                )
            atom_energy = tr.reshape(ret["energy"], (g.n_atoms,))
            total_energy = tr.sum(atom_energy, axis=0)
            return total_energy, atom_energy

        return trace_edge_mlip(
            _graph_energy_fn,
            rcut=rcut,
            species=active_species,
            architecture=arch,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            trace_n_pairs=trace_n_pairs,
            edge_dtype=edge_dtype,
            include_src_idx=True,
            include_edge_pairs=True,
            training_level=training_level,
            auto_tabulate_radial_rcut=rcut if tabulate_radial else None,
            auto_tabulate_spline_step=spline_step,
        )

    # Universal dense-nlist path: covers se_e2_a, se_e2_r, se_e3, se_e3_tebd,
    # dpa3, hybrid, pairtab, zbl, linear, and any future deepmd-kit model.
    raw_sel = am.get_sel()
    sel_list = [int(raw_sel)] if isinstance(raw_sel, int) else [int(s) for s in raw_sel]
    mixed_types = bool(am.mixed_types()) if hasattr(am, "mixed_types") else False
    if (
        sel_idx is not None
        and not mixed_types
        and (
            len(sel_idx) != len(full_type_map)
            or not np.array_equal(sel_idx, np.arange(len(full_type_map)))
        )
    ):
        raise ValueError(
            f"Per-type dense-nlist model {arch!r} requires full species order "
            f"{full_type_map!r}, got {active_species!r}"
        )
    n_all_eff = int(trace_n_all) if trace_n_all is not None else int(trace_n_atoms) + 6

    def _dense_energy_fn(d: DenseNlistInputs) -> tuple[typing.Any, typing.Any]:
        tr = d.tracer
        if sel_idx is not None:
            sel_t = tr.asarray(sel_idx, dtype="int64")
            ext_atype = tr.take(sel_t, d.extended_atype, axis=0)
        else:
            ext_atype = d.extended_atype
        charge_idx_c = (
            tr.asarray(np.array([chg_bin], dtype=np.int64), dtype="int64")
            if cs_desc is not None
            else None
        )
        spin_idx_c = (
            tr.asarray(np.array([spin_bin], dtype=np.int64), dtype="int64")
            if cs_desc is not None
            else None
        )
        fp_sym = (
            tr.asarray(
                np.asarray(fparam, dtype=np.dtype(edge_dtype)).reshape(1, -1),
                dtype=edge_dtype,
            )
            if fparam is not None
            else None
        )
        ap_sym = (
            tr.asarray(np.asarray(aparam, dtype=np.dtype(edge_dtype)), dtype=edge_dtype)
            if aparam is not None
            else None
        )
        with _patch_deepmd_trace_helpers(
            tr,
            am,
            charge_idx=charge_idx_c,
            spin_idx=spin_idx_c,
        ):
            ret = am.forward_common_atomic(
                d.extended_coord,
                ext_atype,
                d.nlist,
                mapping=d.mapping,
                fparam=fp_sym,
                aparam=ap_sym,
                charge_spin=charge_spin if cs_desc is not None else None,
            )
        atom_energy = tr.reshape(ret["energy"], (d.n_atoms,))
        total_energy = tr.sum(atom_energy, axis=0)
        return total_energy, atom_energy

    return trace_dense_nlist_mlip(
        _dense_energy_fn,
        rcut=rcut,
        species=active_species,
        sel=sel_list,
        mixed_types=mixed_types,
        architecture=arch,
        trace_n_atoms=trace_n_atoms,
        trace_n_all=n_all_eff,
        edge_dtype=edge_dtype,
        training_level=training_level,
    )


# ============================================================================
# 3. Checkpoint / Serialization Loaders (dpmodel / .dp / .json / .pth / .pt)
# ============================================================================
def _resolve_shared_refs(
    obj: typing.Any, shared_dict: dict[str, typing.Any]
) -> typing.Any:
    """Recursively resolve string references to ``shared_dict`` in multi-task configs."""
    if isinstance(obj, str) and obj in shared_dict:
        return copy.deepcopy(shared_dict[obj])
    if isinstance(obj, dict):
        return {k: _resolve_shared_refs(v, shared_dict) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_shared_refs(v, shared_dict) for v in obj]
    return obj


def _select_multitask_head(model_dict: dict[str, typing.Any], head: str | None) -> str:
    if head is not None:
        if head not in model_dict:
            raise KeyError(
                f"Multi-task head {head!r} not found in checkpoint; "
                f"available heads: {sorted(model_dict)}"
            )
        return head
    if len(model_dict) == 1:
        return next(iter(model_dict))
    for preferred in ("Default", "Omat24", "MP_traj_v024_alldata_mixu", "OMol25"):
        if preferred in model_dict:
            return preferred
    return min(model_dict)


def _coerce_dpmodel_variables(obj: typing.Any) -> typing.Any:
    """Convert JSON-decoded leaves inside ``@variables`` dicts back to NumPy arrays."""
    if isinstance(obj, dict):
        if obj.get("@class") == "np.ndarray" and "value" in obj:
            dtype = obj.get("dtype")
            return np.asarray(obj["value"], dtype=dtype if dtype else None)
        out: dict[str, typing.Any] = {}
        for k, v in obj.items():
            if k == "@variables" and isinstance(v, dict):
                out[k] = {
                    vk: (
                        np.asarray(vv["value"], dtype=vv.get("dtype") or None)
                        if isinstance(vv, dict)
                        and vv.get("@class") == "np.ndarray"
                        and "value" in vv
                        else (np.asarray(vv) if isinstance(vv, list) else vv)
                    )
                    for vk, vv in v.items()
                }
            else:
                out[k] = _coerce_dpmodel_variables(v)
        return out
    if isinstance(obj, list):
        return [_coerce_dpmodel_variables(item) for item in obj]
    return obj


def _deserialize_dpmodel_dict(model_dict: dict[str, typing.Any]) -> typing.Any:
    """Deserialize any ``deepmd.dpmodel`` model or atomic-model dict."""
    dp_base_model = importlib.import_module("deepmd.dpmodel.model.base_model").BaseModel
    dp_base_am = importlib.import_module(
        "deepmd.dpmodel.atomic_model.base_atomic_model"
    ).BaseAtomicModel

    raw = (
        model_dict["model"]
        if "model" in model_dict and isinstance(model_dict["model"], dict)
        else model_dict
    )
    data = _coerce_dpmodel_variables(copy.deepcopy(raw))
    if "atomic_model" in data and "@class" not in data:
        am = data["atomic_model"]
        desc_type = str(am.get("descriptor", {}).get("type", "")).lower()
        if desc_type in ("dpa4", "sezm"):
            vars_clean = {
                k: v
                for k, v in am.get("@variables", {}).items()
                if k in ("bias_atom_e", "out_bias", "out_std")
            }
            dm4 = importlib.import_module("deepmd.dpmodel.model.dpa4_model")
            return dm4.DPA4EnergyModel.deserialize(
                {
                    "@class": "Model",
                    "type": "standard",
                    "type_map": am["type_map"],
                    "descriptor": am["descriptor"],
                    "fitting": am["fitting"],
                    "atom_exclude_types": am.get("atom_exclude_types", []),
                    "pair_exclude_types": am.get("pair_exclude_types", []),
                    "rcond": am.get("rcond", None),
                    "preset_out_bias": am.get("preset_out_bias", None),
                    "@variables": vars_clean,
                    "@version": 2,
                }
            )
        data = am

    try:
        return dp_base_model.deserialize(data)
    except (KeyError, RuntimeError, TypeError, ValueError):
        am_type = data.get("type")
        if am_type is not None:
            return dp_base_am.get_class_by_type(am_type).deserialize(data)
        return dp_base_am.deserialize(data)


def _load_pt2_embedded_dpmodel(path: Path) -> dict[str, typing.Any] | None:
    """Return embedded ``model/extra/model.json`` from a DeePMD ``pt_expt`` ``.pt2`` archive."""
    if not zipfile.is_zipfile(path):
        return None
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "model/extra/model.json" in zf.namelist():
                return json.loads(zf.read("model/extra/model.json").decode("utf-8"))
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError):
        return None
    return None


def _is_torchscript_archive(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return any(
                name.endswith(("/code/__torch__.py", "constants.pkl"))
                for name in zf.namelist()
            )
    except zipfile.BadZipFile:
        return False


def load_and_trace_deepmd(
    source: str | Path | dict[str, typing.Any] | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    head: str | None = None,
    edge_dtype: str = "float32",
    tabulate_radial: bool = True,
    spline_step: float = 0.01,
    differentiate_wrt: str = "edge_vec",
    charge_spin: tuple[float, float] | None = None,
    fparam: typing.Sequence[float] | np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    trust_checkpoint: bool = False,
    trace_n_atoms: int = 17,
    trace_n_all: int | None = None,
    trace_n_edges: int = 29,
    trace_n_pairs: int = 37,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Auto-detect and trace **any** DeePMD-kit model directly through ``deepmd.dpmodel``.

    Contains zero hardcoded model equations: traces ``forward_common_atomic_graph``
    for graph-native models (DPA1/SE-Atten, DPA2, DPA4, DPA4C, ...) and
    ``forward_common_atomic`` for dense-``nlist`` models (SE-A, SE-R, SE-T,
    SE-T-Tebd, DPA3, Hybrid, PairTab, ZBL, Linear, and future plugins).
    """
    del differentiate_wrt

    def _trace(
        dp_model: typing.Any, level: str
    ) -> tuple[TracedMlipProgram, MlipModelSpec]:
        return _trace_dpmodel_universal(
            dp_model,
            species=species,
            edge_dtype=edge_dtype,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            charge_spin=charge_spin,
            fparam=fparam,
            aparam=aparam,
            trace_n_atoms=trace_n_atoms,
            trace_n_all=trace_n_all,
            trace_n_edges=trace_n_edges,
            trace_n_pairs=trace_n_pairs,
            training_level=level,
        )

    # 0. Live deepmd.dpmodel BaseModel / BaseAtomicModel instance.
    if not isinstance(source, (str, Path, dict)) and (
        hasattr(source, "atomic_model") or hasattr(source, "get_type_map")
    ):
        return _trace(source, "DeePMD dpmodel")

    # 1. In-memory serialized dpmodel dict.
    if isinstance(source, dict):
        return _trace(_deserialize_dpmodel_dict(source), "DeePMD")

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"DeePMD checkpoint not found: {path}")
    suf = path.suffix.lower()

    # 1b. Legacy TensorFlow frozen graphs (.pb) cannot be loaded directly via torch.load.
    # Provide an actionable conversion hint and warn about the upstream TF se_atten_v2 block.
    if suf == ".pb" and not path.is_dir():
        dp_out = path.with_suffix(".dp")
        raise ValueError(
            f"TensorFlow frozen graph {path} (.pb) cannot be loaded directly by "
            "GenerativeMD's deepmd.dpmodel frontend.\n"
            "  - For compatible legacy TensorFlow architectures (se_e2_a, se_e2_r, "
            "se_e3, dpa2, dpa3), first convert to a backend-agnostic .dp checkpoint:\n"
            f"      dp convert-backend {path} {dp_out}\n"
            f"    and then pass '{dp_out}' to gmd.potential(..., frontend='deepmd').\n"
            "  - NOTE: Models trained with TensorFlow (dp --tf) using 'se_atten_v2' "
            "(or 'se_atten' with smooth_type_embedding=True) CANNOT be converted across "
            "backends due to a permanent upstream deepmd-kit mathematical incompatibility "
            "('The implementation for smooth_type_embedding is inconsistent with other "
            "backends'). Train new models for GenerativeMD with the PyTorch (dp --pt) "
            "or JAX (dp --jax) backend instead."
        )

    # 2. Serialized dpmodel (.dp / .json / .yaml / .jax).
    if path.is_dir() or suf in (".dp", ".json", ".yaml", ".yml", ".jax"):
        if path.is_dir() or suf == ".jax":
            flax_nnx: typing.Any = importlib.import_module("flax.nnx")
            if not hasattr(flax_nnx.Variable, "set_value"):
                flax_nnx.Variable.set_value = lambda self, v: setattr(self, "value", v)
            raw = importlib.import_module(
                "deepmd.jax.utils.serialization"
            ).serialize_from_file(str(path))
        elif suf == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = importlib.import_module(
                "deepmd.dpmodel.utils.serialization"
            ).load_dp_model(str(path))
        return _trace(_deserialize_dpmodel_dict(raw), "DeePMD")

    # 2b. DeePMD pt_expt AOTInductor archive (.pt2) with embedded dpmodel JSON.
    if suf == ".pt2":
        raw_pt2 = _load_pt2_embedded_dpmodel(path)
        if raw_pt2 is None:
            raise ValueError(
                f"DeePMD .pt2 archive {path} does not contain model/extra/model.json"
            )
        return _trace(_deserialize_dpmodel_dict(raw_pt2), "DeePMD pt_expt")

    # 3. Frozen TorchScript archive (.pth) via official deepmd.pt serializer.
    if _is_torchscript_archive(path):
        raw_ts = importlib.import_module(
            "deepmd.pt.utils.serialization"
        ).serialize_from_file(str(path))
        return _trace(_deserialize_dpmodel_dict(raw_ts), "DeePMD TorchScript")

    # 4. PyTorch state-dict checkpoint (.pt / .pth): single-task or multi-task.
    torch = importlib.import_module("torch")
    try:
        ckpt = torch.load(
            str(path), map_location="cpu", weights_only=not trust_checkpoint
        )
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not trust_checkpoint:
            raise RuntimeError(
                f"Restricted checkpoint loading (weights_only=True) failed for {path}. "
                "If this trusted checkpoint uses legacy pickle globals (e.g. multi-task "
                "DPA-4.5 configs), pass trust_checkpoint=True."
            ) from exc
        raise

    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Unrecognized DeePMD checkpoint layout in {path}")

    state_dict = ckpt["model"]
    raw_params = state_dict.get("_extra_state", {}).get("model_params")
    if not isinstance(raw_params, dict):
        raise TypeError(
            f"Checkpoint {path} is missing dict model._extra_state.model_params"
        )

    if "model_dict" in raw_params:
        branch = _select_multitask_head(raw_params["model_dict"], head)
        shared_dict = raw_params.get("shared_dict", {})
        head_params = _resolve_shared_refs(
            raw_params["model_dict"][branch], shared_dict
        )
        prefix = f"model.{branch}."
        training_level = f"DeePMD multi-task ({branch})"
    else:
        head_params = copy.deepcopy(raw_params)
        prefix = "model.Default."
        training_level = "DeePMD"

    clean_sd = {
        k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)
    }
    if not clean_sd:
        raise RuntimeError(f"No state_dict keys found with prefix {prefix!r} in {path}")

    desc_type = str(head_params.get("descriptor", {}).get("type", "")).lower()
    m_pt = None
    if desc_type in ("dpa4c",) or "model_dict" in raw_params:
        try:
            importlib.import_module("deepmd.pt_expt")
            m_pt = importlib.import_module("deepmd.pt_expt.model").get_model(
                head_params
            )
        except (ImportError, KeyError, TypeError, ValueError, RuntimeError):
            m_pt = None
    if m_pt is None:
        m_pt = importlib.import_module("deepmd.pt.model.model").get_model(head_params)

    missing, unexpected = m_pt.load_state_dict(clean_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"DeePMD state_dict mismatch ({prefix}): missing={missing}, unexpected={unexpected}"
        )
    m_pt.eval()
    return _trace(_deserialize_dpmodel_dict(m_pt.serialize()), training_level)
