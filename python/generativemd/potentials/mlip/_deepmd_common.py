"""Shared helpers for DeePMD universal Array-API and frozen TF ``.pb`` frontends."""

from __future__ import annotations

import typing
from fractions import Fraction

import numpy as np

if typing.TYPE_CHECKING:
    from generativemd.compiler.array_api_trace import ArrayApiTracer

# fmt: off
_TRACE_DIM_PRIMES: tuple[int, ...] = (
    19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)
# fmt: on


def resolve_species_mapping(
    full_type_map: tuple[str, ...],
    species: typing.Sequence[str] | None,
    *,
    require_full_order: bool,
    model_label: str,
) -> tuple[tuple[str, ...], np.ndarray | None]:
    """Validate optional ``species`` subset/order against ``full_type_map``."""
    if species is None:
        return full_type_map, None
    active_species = tuple(str(s) for s in species)
    tmap_index = {sym: idx for idx, sym in enumerate(full_type_map)}
    missing_sp = [s for s in active_species if s not in tmap_index]
    if missing_sp:
        raise ValueError(
            f"Requested species {missing_sp!r} not in {model_label} type_map {full_type_map!r}"
        )
    idx_arr = np.asarray([tmap_index[s] for s in active_species], dtype=np.int64)
    if len(idx_arr) == len(full_type_map) and np.array_equal(
        idx_arr, np.arange(len(full_type_map))
    ):
        return active_species, None
    if require_full_order:
        raise ValueError(
            f"Per-type {model_label} requires full species order "
            f"{full_type_map!r}, got {active_species!r}"
        )
    return active_species, idx_arr


def select_unaliased_trace_dims(
    trace_n_atoms: int,
    trace_n_all: int | None,
    *,
    forbidden_atoms: set[int],
    extra_forbidden_candidates: set[int] | None = None,
) -> tuple[int, int]:
    """Pick ``(eff_n_atoms, eff_n_all)`` that avoid aliasing static model table dimensions."""
    eff_n_atoms = int(trace_n_atoms)
    avoid = forbidden_atoms | (extra_forbidden_candidates or set())
    if eff_n_atoms in forbidden_atoms:
        eff_n_atoms = next(
            (c for c in _TRACE_DIM_PRIMES if c not in avoid), eff_n_atoms
        )
    if trace_n_all is not None:
        return eff_n_atoms, int(trace_n_all)
    avoid_all = forbidden_atoms | {eff_n_atoms}
    eff_n_all = eff_n_atoms + 6
    if eff_n_all in avoid_all:
        eff_n_all = next(
            (eff_n_atoms + d for d in range(7, 64) if eff_n_atoms + d not in avoid_all),
            eff_n_all,
        )
    return eff_n_atoms, eff_n_all


def eval_pairtab_cubic_spline(
    tr: ArrayApiTracer,
    tab_data_4: np.ndarray,
    *,
    rmin: float,
    hh: float,
    nspline: int,
    r_upper: float,
    rr: typing.Any,
    i_type: typing.Any,
    j_type: typing.Any,
    valid_mask: typing.Any,
    limit_denom: int | None = None,
) -> typing.Any:
    """Evaluate DeePMD PairTab cubic splines directly via TensorIR ``cubic_spline_1d``."""
    raw = np.asarray(tab_data_4, dtype=np.float64)[..., ::-1]
    nt = int(raw.shape[0])
    coeffs = np.ascontiguousarray(raw.reshape(nt * nt, nspline, 4).transpose(1, 0, 2))
    dt = rr.dtype
    np_dt = np.dtype(dt)
    tbl = tr.asarray(coeffs.astype(np_dt, copy=False), dtype=dt)
    nframes, nloc, nnei = rr.shape
    lower, inv_step = Fraction(rmin), Fraction(1.0 / hh)
    if limit_denom is not None:
        lower, inv_step = (
            lower.limit_denominator(limit_denom),
            inv_step.limit_denominator(limit_denom),
        )
    all_e = tr.reshape(
        tr.cubic_spline_1d(
            tr.reshape(rr, (nframes * nloc * nnei,)),
            tbl,
            lower=lower,
            inv_step=inv_step,
            deriv=0,
        ),
        (nframes, nloc, nnei, nt, nt),
    )
    eye_sym = tr.asarray(np.eye(nt, dtype=np_dt), dtype=dt)
    i_oh = tr.take(eye_sym, i_type, axis=0)[:, :, None, :]
    j_oh = tr.take(eye_sym, j_type, axis=0)
    ener = tr.sum(tr.sum(all_e * j_oh[:, :, :, None, :], axis=-1) * i_oh, axis=-1)
    ener = tr.where(rr < r_upper, ener, tr.zeros_like(ener))
    return tr.where(valid_mask, ener, tr.zeros_like(ener))
