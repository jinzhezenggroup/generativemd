"""Universal Post-Processing Pipeline & Observable Registry (`generativemd.analysis`).

Designed around three composable abstractions:
  1. `TrajectoryView` & `AtomSelector`: Unified, PBC-aware vectorized view over `list[System]`,
     `.extxyz` / `.dcd` files, or raw NumPy arrays, providing cached PBC-unwrapped coordinates,
     masses, charges, velocities, and composable atom selections (`species`, `indices`, `mask`).
  2. `@register_analyzer` Plugin Registry & `TrajectoryPipeline`: Open, extensible post-processing
     architecture (`available_analyzers()`, `analyze(traj, ["rdf", "msd", "sq", ...])`) allowing
     any built-in or user-defined observable to run uniformly in pipelines.
  3. Thirteen Built-In Physical Post-Processing Suites (`rdf`, `sq`, `adf`, `steinhardt`, `hbonds`,
     `rmsd`, `shape`, `density_profile`, `msd`, `vdos`, `ir_spectrum`, `viscosity`,
     `ionic_conductivity`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.system import System, _minimum_image_fn, read_trajectory_extxyz

THZ_TO_CM_INV = 33.356409519815204
ANG2_PS_TO_CM2_S = 1e-4
BOLTZ_EV = 8.617333262145179e-5
AMU_ANG_M3_TO_G_CM3 = 1.66053906660  # 1 amu / A^3 = 1.660539 g / cm^3
EPSILON0_E_V_ANG = 5.526349406e-3  # vacuum permittivity eps_0 in e / (V * Angstrom)
# Convert bar^2 ps Angstrom^3 / eV to mPa s via Pa^2 s m^3 / J = Pa s.
BAR2_PS_ANG3_EV_TO_MPAS = (1e5**2 * 1e-12 * 1e-30 * 1e3) / 1.602176634e-19
_AXIS_MAP = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}


def _f64_or(val: Any, default: np.ndarray) -> np.ndarray:
    return np.asarray(val, dtype=np.float64) if val is not None else default


# ============================================================================
# 1. Unified `TrajectoryView`, `AtomSelector`, & Extensible Analyzer Registry
# ============================================================================
@dataclass(frozen=True)
class AtomSelector:
    """Composable atom subset selector (`species`, `indices`, or boolean `mask`)."""

    species: str | Sequence[str] | None = None
    indices: Sequence[int] | np.ndarray | None = None
    mask: Sequence[bool] | np.ndarray | None = None

    def resolve(self, n_atoms: int, symbols: Sequence[str] | None = None) -> np.ndarray:
        sel = np.ones(n_atoms, dtype=bool)
        if self.species is not None:
            if symbols is None:
                raise ValueError(
                    "Trajectory lacks chemical symbols required by `AtomSelector(species=...)`"
                )
            sp = {self.species} if isinstance(self.species, str) else set(self.species)
            sel &= np.fromiter((s in sp for s in symbols), dtype=bool, count=n_atoms)
        if self.indices is not None:
            idx_mask = np.zeros(n_atoms, dtype=bool)
            idx_mask[np.asarray(self.indices, dtype=np.int32)] = True
            sel &= idx_mask
        if self.mask is not None:
            sel &= np.asarray(self.mask, dtype=bool).reshape(n_atoms)
        return np.where(sel)[0].astype(np.int32)


class TrajectoryView:
    """Vectorized, PBC-aware trajectory container shared across all post-processing analyzers."""

    def __init__(
        self,
        source: TrajectoryView | Sequence[System] | str | Path | np.ndarray,
        *,
        box: np.ndarray | Sequence[float] | None = None,
        dt_ps: float = 0.1,
        symbols: Sequence[str] | None = None,
        masses: Sequence[float] | np.ndarray | None = None,
        charges: Sequence[float] | np.ndarray | None = None,
        velocities: np.ndarray | None = None,
    ) -> None:
        if isinstance(source, TrajectoryView):
            self.coords, self.boxes, self.tilts = (
                source.coords,
                source.boxes,
                source.tilts,
            )
            self.pbc, self.dt_ps, self.symbols = (
                source.pbc,
                source.dt_ps,
                source.symbols,
            )
            self.masses, self.charges = source.masses, source.charges
            self.velocities = source.velocities
            self._unwrapped_cache: np.ndarray | None = source._unwrapped_cache
            return

        if isinstance(source, (str, Path)):
            source = read_trajectory_extxyz(source)

        def_syms: list[str] | None = None
        def_m: np.ndarray | None = None
        def_q: np.ndarray | None = None
        def_v: np.ndarray | None = None

        if (
            isinstance(source, Sequence)
            and len(source) > 0
            and isinstance(source[0], System)
        ):
            frames = list(source)
            f0 = frames[0]
            self.coords = np.stack([f.positions for f in frames], axis=0)
            self.boxes = np.stack([f.box for f in frames], axis=0)
            self.tilts = np.stack([f.tilt for f in frames], axis=0)
            self.pbc = np.asarray([f.pbc for f in frames], dtype=bool)
            def_syms = list(f0.symbols)
            def_m = f0.masses.copy() if f0.masses is not None else None
            if f0.topology is not None and f0.topology.charges.size == f0.n_atoms:
                def_q = f0.topology.charges.copy()
            if all(f.velocities is not None for f in frames):
                def_v = np.stack(
                    [f.velocities for f in frames if f.velocities is not None], axis=0
                )
        else:
            arr = np.asarray(source, dtype=np.float64)
            arr = arr[None, :, :] if arr.ndim == 2 else arr
            if box is None:
                raise ValueError(
                    "`box` must be provided when wrapping raw coordinate arrays"
                )
            bx = np.asarray(box, dtype=np.float64)
            self.coords = arr
            self.boxes = (
                np.broadcast_to(bx.reshape(1, 3), (arr.shape[0], 3)).copy()
                if bx.ndim == 1
                else bx
            )
            self.tilts = np.zeros((arr.shape[0], 3), dtype=np.float64)
            self.pbc = np.ones((arr.shape[0], 3), dtype=bool)

        n_at = int(self.coords.shape[1])
        self.symbols: list[str] | None = (
            list(symbols) if symbols is not None else def_syms
        )
        self.masses = _f64_or(masses, def_m if def_m is not None else np.ones(n_at))
        self.charges = _f64_or(charges, def_q if def_q is not None else np.zeros(n_at))
        self.velocities = (
            np.asarray(velocities, dtype=np.float64)
            if velocities is not None
            else def_v
        )
        self.dt_ps = float(dt_ps)
        self._unwrapped_cache = None

    @property
    def n_frames(self) -> int:
        return int(self.coords.shape[0])

    @property
    def n_atoms(self) -> int:
        return int(self.coords.shape[1])

    def select(
        self,
        *,
        species: str | Sequence[str] | None = None,
        indices: Sequence[int] | np.ndarray | None = None,
        mask: Sequence[bool] | np.ndarray | None = None,
    ) -> np.ndarray:
        return AtomSelector(species, indices, mask).resolve(self.n_atoms, self.symbols)

    def _mic(self, frame: int) -> Callable[[np.ndarray], np.ndarray]:
        return _minimum_image_fn(self.boxes[frame], self.tilts[frame], self.pbc[frame])

    @property
    def unwrapped_coords(self) -> np.ndarray:
        """Lazily computed & cached continuous PBC-unwrapped trajectory `(T, N, 3)`."""
        if self._unwrapped_cache is None:
            unw = np.empty_like(self.coords)
            unw[0] = self.coords[0]
            for f in range(1, self.n_frames):
                mic = _minimum_image_fn(
                    0.5 * (self.boxes[f] + self.boxes[f - 1]),
                    0.5 * (self.tilts[f] + self.tilts[f - 1]),
                    self.pbc[f] & self.pbc[f - 1],
                )
                unw[f] = unw[f - 1] + mic(self.coords[f] - self.coords[f - 1])
            self._unwrapped_cache = unw
        return self._unwrapped_cache


AnalyzerFn = Callable[..., Any]
_ANALYZER_REGISTRY: dict[str, AnalyzerFn] = {}


def register_analyzer(name: str) -> Callable[[AnalyzerFn], AnalyzerFn]:
    """Register a post-processing observable function in GenerativeMD's global analyzer registry."""
    key = name.strip().lower()

    def _decorator(fn: AnalyzerFn) -> AnalyzerFn:
        _ANALYZER_REGISTRY[key] = fn
        return fn

    return _decorator


def available_analyzers() -> tuple[str, ...]:
    """Return sorted names of all registered post-processing analyzers."""
    return tuple(sorted(_ANALYZER_REGISTRY))


class TrajectoryPipeline:
    """Execute multiple post-processing observables over a single shared `TrajectoryView`."""

    def __init__(
        self,
        steps: Sequence[str | tuple[str, Mapping[str, Any]]]
        | Mapping[str, Mapping[str, Any]],
    ) -> None:
        self.steps: list[str | tuple[str, Mapping[str, Any]]] = (
            list(steps.items()) if isinstance(steps, Mapping) else list(steps)
        )

    def run(
        self, traj: TrajectoryView | Sequence[System] | str | Path, **view_kwargs: Any
    ) -> dict[str, Any]:
        tv = (
            traj
            if isinstance(traj, TrajectoryView)
            else TrajectoryView(traj, **view_kwargs)
        )
        results: dict[str, Any] = {}
        for item in self.steps:
            name, kwargs = (
                (item, {}) if isinstance(item, str) else (item[0], dict(item[1]))
            )
            key = name.strip().lower()
            if key not in _ANALYZER_REGISTRY:
                raise KeyError(
                    f"Unknown analyzer {name!r}; registered analyzers: {available_analyzers()}"
                )
            label = kwargs.pop("label", key)
            results[label] = _ANALYZER_REGISTRY[key](tv, **kwargs)
        return results


def analyze(
    traj: TrajectoryView | Sequence[System] | str | Path,
    analyzers: Sequence[str | tuple[str, Mapping[str, Any]]]
    | Mapping[str, Mapping[str, Any]],
    **view_kwargs: Any,
) -> dict[str, Any]:
    """Convenience one-call post-processing pipeline runner."""
    return TrajectoryPipeline(analyzers).run(traj, **view_kwargs)


# ---------------------------------------------------------------------------
# Shared trajectory, binning, FFT autocorrelation, Green-Kubo & spectrum helpers
# ---------------------------------------------------------------------------
def _as_tv(
    frames_or_coords: TrajectoryView | Sequence[System] | np.ndarray,
    box: np.ndarray | Sequence[float] | None = None,
    *,
    dt_ps: float = 0.1,
    symbols: Sequence[str] | None = None,
    masses: np.ndarray | None = None,
    charges: np.ndarray | None = None,
) -> TrajectoryView:
    if isinstance(frames_or_coords, TrajectoryView):
        return frames_or_coords
    return TrajectoryView(
        frames_or_coords,
        box=box,
        dt_ps=dt_ps,
        symbols=symbols,
        masses=masses,
        charges=charges,
    )


def _axis_index(axis: int | str) -> int:
    return int(axis) if isinstance(axis, int) else _AXIS_MAP[axis.lower()]


def _bin_grid(lo: float, hi: float, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(lo, hi, n_bins + 1)
    return edges, 0.5 * (edges[:-1] + edges[1:])


def _selected_coords(
    frames_or_coords: TrajectoryView | Sequence[System] | np.ndarray,
    box: np.ndarray | Sequence[float] | None,
    *,
    species: str | Sequence[str] | None,
    indices: Sequence[int] | None,
    unwrap_pbc: bool,
) -> tuple[TrajectoryView, np.ndarray, np.ndarray]:
    tv = _as_tv(frames_or_coords, box)
    sel = tv.select(species=species, indices=indices)
    return tv, sel, (tv.unwrapped_coords if unwrap_pbc else tv.coords)[:, sel, :]


def _resolve_lag_frames(
    n_t: int, max_lag_frames: int | None, *, min_lag: int = 4
) -> int:
    return max(
        min_lag,
        min(n_t // 2, max_lag_frames) if max_lag_frames is not None else (n_t // 2),
    )


def _fft_acf_raw(series: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Unbiased zero-padded Wiener-Khinchin FFT autocorrelation along axis 0, preserving shape."""
    arr = np.asarray(series, dtype=np.float64)
    n_t = arr.shape[0]
    m_lag = n_t if max_lag is None else min(n_t, max(1, int(max_lag)))
    n_fft = 1 << (2 * n_t - 1).bit_length()
    fx = np.fft.rfft(arr.reshape(n_t, -1), n=n_fft, axis=0)
    acf = np.fft.irfft(fx * np.conj(fx), n=n_fft, axis=0)[:m_lag]
    norm = np.arange(n_t, n_t - m_lag, -1, dtype=np.float64)[:, None]
    return (acf / norm).reshape((m_lag, *arr.shape[1:]))


def _fft_autocorrelation_1d(
    series: np.ndarray, max_lag: int | None = None
) -> np.ndarray:
    """Exact unbiased FFT autocorrelation `C(m) = (1/(T-m)) sum_{k=0}^{T-1-m} x_k . x_{k+m}`."""
    raw = _fft_acf_raw(series, max_lag=max_lag)
    return raw if raw.ndim == 1 else np.sum(raw.reshape(raw.shape[0], -1), axis=1)


def _green_kubo_integrate(
    acf: np.ndarray, dt_ps: float, prefactor: float, plateau_frac: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(lags_ps, running_integral, plateau_mean)` for a Green-Kubo ACF along axis 0."""
    m_lag = acf.shape[0]
    cum = np.zeros_like(acf, dtype=np.float64)
    if m_lag > 1:
        cum[1:] = np.cumsum(0.5 * (acf[:-1] + acf[1:]) * dt_ps, axis=0)
    running = cum * prefactor
    i0 = max(1, int(m_lag * plateau_frac[0]))
    i1 = max(i0 + 1, int(m_lag * plateau_frac[1]))
    return (
        np.arange(m_lag, dtype=np.float64) * dt_ps,
        running,
        np.mean(running[i0:i1], axis=0),
    )


def _hann_cosine_spectrum(
    acf: np.ndarray, dt_ps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(freq_thz, real_fft_spectrum)` from Hann-windowed even extension of `acf`."""
    m_lag = acf.shape[0]
    hann = 0.5 * (
        1.0 + np.cos(math.pi * np.arange(m_lag, dtype=np.float64) / float(m_lag - 1))
    )
    win = acf * hann
    sym = np.concatenate([win, win[-2:0:-1]])
    return np.fft.rfftfreq(len(sym), d=dt_ps), np.real(np.fft.rfft(sym))


def _resolve_vel_inputs(
    source: TrajectoryView | list[System] | np.ndarray,
    dt_ps: float,
    *,
    masses: np.ndarray | None = None,
    charges: Sequence[float] | np.ndarray | None = None,
    require_charges: bool = False,
) -> tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None]:
    """Normalize velocities, `dt_ps`, optional masses and charges across input types."""
    if isinstance(source, (TrajectoryView, list)):
        tv = (
            source
            if isinstance(source, TrajectoryView)
            else TrajectoryView(source, dt_ps=dt_ps, masses=masses, charges=charges)
        )
        if tv.velocities is None:
            raise ValueError("Trajectory does not contain velocities")
        m_out = tv.masses if masses is None else np.asarray(masses, dtype=np.float64)
        q_out = tv.charges if charges is None else np.asarray(charges, dtype=np.float64)
        return tv.velocities, tv.dt_ps, m_out, q_out
    vel = np.asarray(source, dtype=np.float64)
    if require_charges and charges is None:
        raise ValueError("`charges` required when passing raw velocity array")
    m_out = None if masses is None else np.asarray(masses, dtype=np.float64)
    q_out = (
        None
        if charges is None
        else np.asarray(charges, dtype=np.float64).reshape(vel.shape[1])
    )
    return vel, float(dt_ps), m_out, q_out


# ============================================================================
# 2. Static Structure & Local Order Analyzers (RDF, S(q), ADF, Steinhardt, HBonds)
# ============================================================================
@dataclass(frozen=True)
class RDFResult:
    """Pair Radial Distribution Function `g(r)` and running coordination number `N(r)`."""

    r_ang: np.ndarray
    g_r: np.ndarray
    coordination_number: np.ndarray
    number_density_ang3: float = 0.0
    pair: tuple[str, str] | None = None


@register_analyzer("rdf")
def compute_rdf(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    symbols: list[str] | None = None,
    pair: tuple[str, str] | None = None,
    r_max: float | None = None,
    n_bins: int = 120,
) -> RDFResult:
    """Compute total or partial `g_ab(r)` and running coordination number `N_ab(r)`."""
    tv = _as_tv(frames_or_coords, box, symbols=symbols)
    n_frames, n_atoms, _ = tv.coords.shape
    half_box = float(0.5 * np.min(tv.boxes))
    rc = min(float(r_max), half_box) if r_max is not None else half_box
    edges, centers = _bin_grid(0.0, rc, n_bins)

    if pair is not None:
        if tv.symbols is None:
            raise ValueError("`symbols` required when `pair=(A, B)` is specified")
        idx_a, idx_b, same = (
            tv.select(species=pair[0]),
            tv.select(species=pair[1]),
            pair[0] == pair[1],
        )
    else:
        idx_a = idx_b = np.arange(n_atoms, dtype=np.int32)
        same = True

    n_a, n_b = len(idx_a), len(idx_b)
    if n_a == 0 or n_b == 0:
        raise ValueError(f"Empty atom selection for RDF pair={pair}")

    hist = np.zeros(n_bins, dtype=np.float64)
    chunk = max(1, 2_000_000 // max(1, n_b))
    for f in range(n_frames):
        mic, pa, pb = tv._mic(f), tv.coords[f, idx_a], tv.coords[f, idx_b]
        for start in range(0, n_a, chunk):
            sub_a = pa[start : start + chunk]
            r = np.linalg.norm(mic(pb[None, :, :] - sub_a[:, None, :]), axis=-1)
            r = (
                r[
                    np.arange(start, start + len(sub_a))[:, None]
                    != np.arange(n_b)[None, :]
                ]
                if same
                else r.reshape(-1)
            )
            hist += np.histogram(r[(r > 1e-12) & (r < rc)], bins=edges)[0]

    mean_vol = float(np.mean(np.prod(tv.boxes, axis=1)))
    rho_b = (float(n_b - 1) if (same and n_b > 1) else float(n_b)) / mean_vol
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    per_atom = hist / float(n_frames * n_a)
    return RDFResult(
        centers,
        per_atom / np.maximum(rho_b * shell_vol, 1e-30),
        np.cumsum(per_atom),
        float(n_atoms) / mean_vol,
        pair,
    )


@dataclass(frozen=True)
class StructureFactorResult:
    """Static Structure Factor `S(q)` for X-ray / Neutron diffraction analysis."""

    q_inv_ang: np.ndarray
    s_q: np.ndarray


@register_analyzer("sq")
def compute_static_structure_factor(
    frames_or_rdf: TrajectoryView | list[System] | np.ndarray | RDFResult,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    q_min: float = 0.4,
    q_max: float = 15.0,
    n_q: int = 200,
    lorch_window: bool = True,
    n_rdf_bins: int = 200,
) -> StructureFactorResult:
    """Compute isotropic Static Structure Factor `S(q) = 1 + (4*pi*rho/q) int r*(g(r)-1)*sin(q*r) dr`."""
    rdf = (
        frames_or_rdf
        if isinstance(frames_or_rdf, RDFResult)
        else compute_rdf(frames_or_rdf, box, n_bins=n_rdf_bins)
    )
    r = rdf.r_ang
    rc = float(r[-1] + 0.5 * (float(r[1] - r[0]) if r.size > 1 else 0.05))
    q = np.linspace(float(q_min), float(q_max), int(n_q))
    win = np.sinc(r / rc) if lorch_window else np.ones_like(r)
    integrand = (r * (rdf.g_r - 1.0) * win)[None, :] * np.sin(q[:, None] * r[None, :])
    s_q = 1.0 + (
        4.0 * math.pi * rdf.number_density_ang3 / np.maximum(q, 1e-12)
    ) * np.trapezoid(integrand, r, axis=1)
    return StructureFactorResult(q, s_q)


@dataclass(frozen=True)
class ADFResult:
    """Bond-Angle Distribution Function `P(theta)` in degrees and radians."""

    theta_deg: np.ndarray
    theta_rad: np.ndarray
    probability_per_deg: np.ndarray
    mean_angle_deg: float


@register_analyzer("adf")
def compute_adf(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    rcut_ang: float = 3.2,
    center_species: str | None = None,
    neighbor_species: str | None = None,
    n_bins: int = 90,
) -> ADFResult:
    """Compute Bond-Angle Distribution Function `P(theta)` within `r < rcut_ang`."""
    tv = _as_tv(frames_or_coords, box)
    idx_c = (
        tv.select(species=center_species) if center_species else np.arange(tv.n_atoms)
    )
    idx_n = (
        tv.select(species=neighbor_species)
        if neighbor_species
        else np.arange(tv.n_atoms)
    )
    edges, centers = _bin_grid(0.0, 180.0, n_bins)
    hist = np.zeros(n_bins, dtype=np.float64)
    ang_sum, ang_cnt = 0.0, 0

    for f in range(tv.n_frames):
        mic, pos = tv._mic(f), tv.coords[f]
        pn = pos[idx_n]
        for ic in idx_c:
            d = mic(pn - pos[ic][None, :])
            r = np.linalg.norm(d, axis=-1)
            mask = (r > 1e-8) & (r < rcut_ang)
            m = int(np.sum(mask))
            if m < 2:
                continue
            vecs = d[mask] / r[mask, None]
            angs = np.degrees(
                np.arccos(np.clip((vecs @ vecs.T)[np.triu_indices(m, k=1)], -1.0, 1.0))
            )
            hist += np.histogram(angs, bins=edges)[0]
            ang_sum += float(np.sum(angs))
            ang_cnt += int(angs.size)

    area = float(np.trapezoid(hist, centers))
    return ADFResult(
        centers,
        np.radians(centers),
        hist / area if area > 0.0 else hist,
        (ang_sum / ang_cnt) if ang_cnt else 0.0,
    )


def _associated_legendre_all_m(l_deg: int, x: np.ndarray) -> list[np.ndarray]:
    """Compute `[P_l^0(x), P_l^1(x), ..., P_l^l(x)]` (without Condon-Shortley sign; cancels in |q_lm|^2)."""
    x_c = np.clip(x, -1.0, 1.0)
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - x_c * x_c))
    out: list[np.ndarray] = []
    for m in range(l_deg + 1):
        pmm = np.ones_like(x_c)
        for k in range(m):
            pmm = pmm * (2 * k + 1) * somx2
        if l_deg == m:
            out.append(pmm)
            continue
        pmmp1 = x_c * (2 * m + 1) * pmm
        for ll in range(m + 2, l_deg + 1):
            pmm, pmmp1 = (
                pmmp1,
                ((2 * ll - 1) * x_c * pmmp1 - (ll + m - 1) * pmm) / float(ll - m),
            )
        out.append(pmmp1)
    return out


@dataclass(frozen=True)
class SteinhardtResult:
    """Steinhardt bond-orientational order parameters `Q_l` and Lechner-Dellago `Qbar_l`."""

    degrees: tuple[int, ...]
    ql_per_atom: dict[int, np.ndarray]  # l -> (T, N)
    qbar_l_per_atom: dict[
        int, np.ndarray
    ]  # l -> (T, N) neighbor-averaged Lechner-Dellago
    mean_ql: dict[int, float]
    mean_qbar_l: dict[int, float]


@register_analyzer("steinhardt")
def compute_steinhardt_ql(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    rcut_ang: float = 3.6,
    degrees: Sequence[int] = (4, 6),
) -> SteinhardtResult:
    """Compute Steinhardt `Q_l` (1983) and Lechner-Dellago averaged `Qbar_l` (2008) order parameters."""
    tv = _as_tv(frames_or_coords, box)
    ls = tuple(int(lv) for lv in degrees)
    n_f, n_at, _ = tv.coords.shape
    ql_out = {lv: np.zeros((n_f, n_at), dtype=np.float64) for lv in ls}
    qb_out = {lv: np.zeros((n_f, n_at), dtype=np.float64) for lv in ls}

    for f in range(n_f):
        pos = tv.coords[f]
        d = tv._mic(f)(pos[None, :, :] - pos[:, None, :])
        r = np.linalg.norm(d, axis=-1)
        nbr = (r > 1e-8) & (r < rcut_ang)
        n_nbr = np.sum(nbr, axis=1)
        ii, jj = np.where(nbr)
        vecs = d[ii, jj]
        cos_th, phi = (
            np.clip(vecs[:, 2] / r[ii, jj], -1.0, 1.0),
            np.arctan2(vecs[:, 1], vecs[:, 0]),
        )

        for lv in ls:
            plm = _associated_legendre_all_m(lv, cos_th)
            qlm = np.zeros((n_at, 2 * lv + 1), dtype=np.complex128)
            for m in range(lv + 1):
                c = math.sqrt(
                    ((2 * lv + 1) / (4.0 * math.pi))
                    * (math.factorial(lv - m) / math.factorial(lv + m))
                )
                ylm = c * plm[m] * np.exp(1j * m * phi)
                np.add.at(qlm[:, lv + m], ii, ylm)
                if m > 0:
                    np.add.at(qlm[:, lv - m], ii, ((-1) ** m) * np.conj(ylm))

            qlm_avg = np.where(
                n_nbr[:, None] > 0, qlm / np.maximum(n_nbr, 1)[:, None], 0.0
            )
            pref = 4.0 * math.pi / float(2 * lv + 1)
            ql_out[lv][f] = np.sqrt(pref * np.sum(np.abs(qlm_avg) ** 2, axis=1))
            qlm_bar = qlm_avg.copy()
            np.add.at(qlm_bar, ii, qlm_avg[jj])
            qlm_bar /= (1 + n_nbr)[:, None]
            qb_out[lv][f] = np.sqrt(pref * np.sum(np.abs(qlm_bar) ** 2, axis=1))

    return SteinhardtResult(
        ls,
        ql_out,
        qb_out,
        {lv: float(np.mean(ql_out[lv])) for lv in ls},
        {lv: float(np.mean(qb_out[lv])) for lv in ls},
    )


@dataclass(frozen=True)
class HydrogenBondResult:
    """Geometric `D-H...A` hydrogen-bond statistics and lifetime autocorrelation `C_HB(t)`."""

    counts_per_frame: np.ndarray
    mean_hbonds: float
    triplets_frame0: list[tuple[int, int, int]]  # (donor_idx, h_idx, acceptor_idx)
    lag_times_ps: np.ndarray
    lifetime_autocorr: np.ndarray


@register_analyzer("hbonds")
def compute_hydrogen_bonds(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    donor_species: Sequence[str] = ("O", "N", "F"),
    hydrogen_species: str = "H",
    acceptor_species: Sequence[str] = ("O", "N", "F", "Cl"),
    r_dh_cut_ang: float = 1.25,
    r_da_cut_ang: float = 3.50,
    angle_dha_min_deg: float = 150.0,
    dt_ps: float | None = None,
) -> HydrogenBondResult:
    """Identify `D-H...A` hydrogen bonds and compute intermittent H-bond correlation `C_HB(t)`."""
    tv = _as_tv(frames_or_coords, box, dt_ps=dt_ps if dt_ps is not None else 0.1)
    dt = tv.dt_ps if dt_ps is None else float(dt_ps)
    idx_d, idx_h, idx_a = (
        tv.select(species=donor_species),
        tv.select(species=hydrogen_species),
        tv.select(species=acceptor_species),
    )
    cos_max = math.cos(math.radians(angle_dha_min_deg))
    frame_sets: list[set[tuple[int, int, int]]] = []

    for f in range(tv.n_frames):
        mic, pos = tv._mic(f), tv.coords[f]
        hb_set: set[tuple[int, int, int]] = set()
        if idx_d.size and idx_h.size and idx_a.size:
            d_dh = mic(pos[idx_h][None, :, :] - pos[idx_d][:, None, :])
            r_dh = np.linalg.norm(d_dh, axis=-1)
            for di, hi in zip(
                *np.where((r_dh > 1e-6) & (r_dh <= r_dh_cut_ang)), strict=True
            ):
                id_at, ih_at = int(idx_d[di]), int(idx_h[hi])
                v_hd, r_hd = -d_dh[di, hi], float(r_dh[di, hi])
                r_da = np.linalg.norm(mic(pos[idx_a] - pos[id_at][None, :]), axis=-1)
                for ca in np.where((r_da > 1e-6) & (r_da <= r_da_cut_ang))[0]:
                    ia_at = int(idx_a[ca])
                    if ia_at in (id_at, ih_at):
                        continue
                    v_ha = mic(pos[ia_at] - pos[ih_at])
                    if (
                        float(np.dot(v_hd, v_ha))
                        / (r_hd * max(float(np.linalg.norm(v_ha)), 1e-12))
                        <= cos_max
                    ):
                        hb_set.add((id_at, ih_at, ia_at))
        frame_sets.append(hb_set)

    counts = np.array([len(s) for s in frame_sets], dtype=np.int32)
    m_lag = max(1, tv.n_frames // 2)
    c_hb = np.zeros(m_lag, dtype=np.float64)
    for m in range(m_lag):
        den = sum(len(s) for s in frame_sets[: tv.n_frames - m])
        if den > 0:
            c_hb[m] = sum(
                len(a & b) for a, b in zip(frame_sets, frame_sets[m:], strict=False)
            ) / float(den)
    return HydrogenBondResult(
        counts,
        float(np.mean(counts)),
        sorted(frame_sets[0]) if frame_sets else [],
        np.arange(m_lag, dtype=np.float64) * dt,
        c_hb,
    )


# ============================================================================
# 3. Structural Alignment, Shape & Interface Profile Analyzers
# ============================================================================
def _kabsch_align(
    coords_sub: np.ndarray, ref_sub: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return `(aligned_centered_M3, rmsd_ang)` mapping `coords_sub` onto `ref_sub`."""
    xc, yc = (
        coords_sub - np.mean(coords_sub, axis=0, keepdims=True),
        ref_sub - np.mean(ref_sub, axis=0, keepdims=True),
    )
    u, _, vt = np.linalg.svd(xc.T @ yc)
    aligned = xc @ (
        u @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0]) @ vt
    )
    diff = aligned - yc
    return aligned, math.sqrt(
        max(float(np.sum(diff * diff)) / max(1, xc.shape[0]), 0.0)
    )


@dataclass(frozen=True)
class RMSDResult:
    """Kabsch-aligned trajectory `RMSD(t)` and per-atom `RMSF` [Angstrom]."""

    rmsd_ang: np.ndarray
    rmsf_ang: np.ndarray
    atom_indices: np.ndarray


@register_analyzer("rmsd")
def compute_rmsd_rmsf(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    reference: System | np.ndarray | None = None,
    species: str | Sequence[str] | None = None,
    indices: Sequence[int] | None = None,
    unwrap_pbc: bool = True,
) -> RMSDResult:
    """Compute Kabsch-superposed `RMSD(t)` and per-atom `RMSF` around mean aligned structure."""
    tv, sel, src = _selected_coords(
        frames_or_coords, box, species=species, indices=indices, unwrap_pbc=unwrap_pbc
    )
    if reference is None:
        ref = src[0]
    elif isinstance(reference, System):
        ref = reference.positions[sel]
    else:
        raw = np.asarray(reference, dtype=np.float64)
        ref = raw[sel] if raw.shape[0] == tv.n_atoms else raw

    aligned = np.empty_like(src)
    rmsd_t = np.empty(tv.n_frames, dtype=np.float64)
    for f in range(tv.n_frames):
        aligned[f], rmsd_t[f] = _kabsch_align(src[f], ref)
    fluct = aligned - np.mean(aligned, axis=0, keepdims=True)
    return RMSDResult(
        rmsd_t, np.sqrt(np.mean(np.sum(fluct * fluct, axis=-1), axis=0)), sel
    )


@dataclass(frozen=True)
class ShapeGyrationResult:
    """Mass-weighted Radius of Gyration `R_g(t)` and gyration-tensor shape descriptors."""

    rg_ang: np.ndarray
    eigenvalues_ang2: np.ndarray  # (T, 3) sorted lambda_1 <= lambda_2 <= lambda_3
    asphericity_ang2: np.ndarray  # b = lambda_3 - 0.5*(lambda_1 + lambda_2)
    acylindricity_ang2: np.ndarray  # c = lambda_2 - lambda_1
    relative_anisotropy_kappa2: np.ndarray  # kappa^2 in [0, 1] (0=sphere, 1=rod)


@register_analyzer("shape")
def compute_shape_gyration(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    species: str | Sequence[str] | None = None,
    indices: Sequence[int] | None = None,
    unwrap_pbc: bool = True,
) -> ShapeGyrationResult:
    """Compute mass-weighted Radius of Gyration `R_g(t)`, asphericity, and shape anisotropy `kappa^2`."""
    tv, sel, src = _selected_coords(
        frames_or_coords, box, species=species, indices=indices, unwrap_pbc=unwrap_pbc
    )
    m = np.maximum(tv.masses[sel], 1e-12)
    mtot = float(np.sum(m))
    rel = src - np.sum(src * m[None, :, None], axis=1, keepdims=True) / mtot
    evals = np.sort(
        np.maximum(
            0.0, np.linalg.eigvalsh(np.einsum("tna,tnb,n->tab", rel, rel, m) / mtot)
        ),
        axis=1,
    )
    l1, l2, l3 = evals[:, 0], evals[:, 1], evals[:, 2]
    tr = np.maximum(l1 + l2 + l3, 1e-30)
    kappa2 = np.clip(1.5 * (l1 * l1 + l2 * l2 + l3 * l3) / (tr * tr) - 0.5, 0.0, 1.0)
    return ShapeGyrationResult(
        np.sqrt(np.sum(evals, axis=1)), evals, l3 - 0.5 * (l1 + l2), l2 - l1, kappa2
    )


@dataclass(frozen=True)
class DensityProfileResult:
    """Planar 1D density `rho(z)` [g/cm^3], charge density `rho_q(z)`, and Poisson `Phi(z)` [V]."""

    bin_centers_ang: np.ndarray
    number_density_ang3: np.ndarray
    mass_density_g_cm3: np.ndarray
    charge_density_e_ang3: np.ndarray
    electrostatic_potential_v: np.ndarray


@register_analyzer("density_profile")
def compute_density_profile(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    *,
    axis: int | str = "z",
    n_bins: int = 80,
    species: str | Sequence[str] | None = None,
) -> DensityProfileResult:
    """Compute planar 1D mass/number/charge density profiles & Poisson electrostatic potential `Phi(z)`."""
    tv = _as_tv(frames_or_coords, box)
    ax = _axis_index(axis)
    sel = tv.select(species=species)
    mean_l = float(np.mean(tv.boxes[:, ax]))
    edges, centers = _bin_grid(0.0, mean_l, n_bins)
    dz = mean_l / float(n_bins)

    num_h, mass_h, q_h = (np.zeros(n_bins, dtype=np.float64) for _ in range(3))
    m_sel, q_sel = tv.masses[sel], tv.charges[sel]
    for f in range(tv.n_frames):
        u = (tv.coords[f, sel, ax] % tv.boxes[f, ax]) * (mean_l / tv.boxes[f, ax])
        num_h += np.histogram(u, bins=edges)[0]
        mass_h += np.histogram(u, bins=edges, weights=m_sel)[0]
        q_h += np.histogram(u, bins=edges, weights=q_sel)[0]

    slab_vol = max(
        float(np.sum(tv.boxes[:, (ax + 1) % 3] * tv.boxes[:, (ax + 2) % 3])) * dz, 1e-30
    )
    q_dens = q_h / slab_vol
    e_field = np.cumsum(q_dens) * (dz / EPSILON0_E_V_ANG)
    e_field -= float(np.mean(e_field))
    phi_v = -np.cumsum(e_field) * dz
    phi_v -= phi_v[0]
    return DensityProfileResult(
        centers,
        num_h / slab_vol,
        (mass_h / slab_vol) * AMU_ANG_M3_TO_G_CM3,
        q_dens,
        phi_v,
    )


# ============================================================================
# 4. Dynamical Transport & Spectroscopy Analyzers (MSD, VDOS, IR, Viscosity, Conductivity)
# ============================================================================
@dataclass(frozen=True)
class DiffusionResult:
    """PBC-unwrapped Mean-Squared Displacement, diffusion `D`, and non-Gaussian `alpha_2(t)`."""

    times_ps: np.ndarray
    msd_ang2: np.ndarray
    msd_xyz_ang2: np.ndarray
    diffusion_ang2_ps: float
    diffusion_cm2_s: float
    species: str | None
    non_gaussian_alpha2: np.ndarray | None = None


@register_analyzer("msd")
def compute_msd_diffusion(
    frames_or_coords: TrajectoryView | list[System] | np.ndarray,
    box: np.ndarray | tuple[float, float, float] | None = None,
    dt_ps: float = 0.1,
    *,
    symbols: list[str] | None = None,
    species: str | None = None,
    fit_frac: tuple[float, float] = (0.10, 0.50),
) -> DiffusionResult:
    """Unwrap periodic jumps across frames and compute `MSD(t)`, `D`, and non-Gaussian `alpha_2(t)`."""
    tv = _as_tv(frames_or_coords, box, dt_ps=dt_ps, symbols=symbols)
    dt = (
        tv.dt_ps
        if isinstance(frames_or_coords, TrajectoryView) and dt_ps == 0.1
        else float(dt_ps)
    )
    n_t = tv.n_frames
    if n_t < 3:
        raise ValueError("MSD diffusion fit requires at least 3 trajectory frames")
    sel = tv.select(species=species)
    if sel.size == 0:
        raise ValueError(f"Species {species!r} not present in trajectory")

    unw = tv.unwrapped_coords.copy()
    unw -= np.mean(unw - unw[0:1], axis=1, keepdims=True)
    sub = unw[:, sel, :]

    # Vectorized 3-axis FFT MSD: MSD_a(m) = (S1_a(m) - 2*S2_a(m)) / ((T - m) * N_sel)
    d_sum = np.sum(sub * sub, axis=1)  # (T, 3)
    s1 = np.empty((n_t, 3), dtype=np.float64)
    s1[0] = 2.0 * np.sum(d_sum, axis=0)
    s1[1:] = s1[0] - np.cumsum(d_sum[:-1] + d_sum[:0:-1], axis=0)
    n_fft = 1 << (2 * n_t - 1).bit_length()
    fx = np.fft.rfft(sub, n=n_fft, axis=0)
    s2 = np.sum(np.fft.irfft(fx * np.conj(fx), n=n_fft, axis=0)[:n_t], axis=1)
    norm = np.arange(n_t, 0, -1, dtype=np.float64)[:, None] * float(sel.size)
    msd_xyz = np.maximum(0.0, (s1 - 2.0 * s2) / norm)
    msd_tot = np.sum(msd_xyz, axis=1)
    times = np.arange(n_t, dtype=np.float64) * dt

    alpha2 = np.zeros(n_t, dtype=np.float64)
    stride = max(1, n_t // 64)
    for m in range(1, n_t):
        r2 = np.sum((sub[m::stride] - sub[: n_t - m : stride]) ** 2, axis=-1)
        m2 = max(float(np.mean(r2)), 1e-30)
        alpha2[m] = (3.0 * float(np.mean(r2 * r2))) / (5.0 * m2 * m2) - 1.0

    i0 = max(1, int(n_t * fit_frac[0]))
    i1 = max(i0 + 2, min(n_t, int(n_t * fit_frac[1])))
    d_ang2_ps = max(
        0.0, float(np.polyfit(times[i0:i1], msd_tot[i0:i1], deg=1)[0]) / 6.0
    )
    return DiffusionResult(
        times,
        msd_tot,
        msd_xyz,
        d_ang2_ps,
        d_ang2_ps * ANG2_PS_TO_CM2_S,
        species,
        alpha2,
    )


@dataclass(frozen=True)
class VDOSResult:
    """Velocity Autocorrelation Function and Phonon Vibrational Density of States."""

    lag_times_ps: np.ndarray
    vacf_normalized: np.ndarray
    vacf_raw_ang2_ps2: np.ndarray
    diffusion_green_kubo_cm2_s: float
    freq_thz: np.ndarray
    freq_cm_inv: np.ndarray
    vdos_per_thz: np.ndarray


@register_analyzer("vdos")
def compute_vacf_vdos(
    velocities: TrajectoryView | np.ndarray | list[System],
    dt_ps: float = 0.005,
    *,
    masses: np.ndarray | None = None,
    max_lag_frames: int | None = None,
) -> VDOSResult:
    """Compute Velocity Autocorrelation Function `VACF(t)` and Phonon `VDOS(nu)` [THz]."""
    vel, dt_eff, m_arr, _ = _resolve_vel_inputs(velocities, dt_ps, masses=masses)
    if vel.ndim != 3 or vel.shape[2] != 3:
        raise ValueError(f"Expected velocities shape (T, N, 3), got {vel.shape}")
    n_t, n_atoms, _ = vel.shape
    m_lag = _resolve_lag_frames(n_t, max_lag_frames)
    w = np.ones(n_atoms, dtype=np.float64) if m_arr is None else m_arr
    w = w / np.mean(w)

    acf_comp = _fft_acf_raw(vel, max_lag=m_lag)
    vacf_raw = np.sum(acf_comp, axis=2).mean(axis=1)
    d_gk = max(0.0, float(np.trapezoid(vacf_raw, dx=dt_eff)) / 3.0)
    w_acf = np.sum(acf_comp * w[None, :, None], axis=(1, 2))
    vacf_norm = w_acf / max(float(w_acf[0]), 1e-30)

    freq_thz, raw_spec = _hann_cosine_spectrum(vacf_norm, dt_eff)
    spec = np.maximum(0.0, raw_spec)
    area = float(np.trapezoid(spec, freq_thz))
    vdos = (3.0 * float(n_atoms) * spec / area) if area > 1e-30 else spec
    return VDOSResult(
        np.arange(m_lag, dtype=np.float64) * dt_eff,
        vacf_norm,
        vacf_raw,
        d_gk * ANG2_PS_TO_CM2_S,
        freq_thz,
        freq_thz * THZ_TO_CM_INV,
        vdos,
    )


@dataclass(frozen=True)
class IRSpectrumResult:
    """Infrared Absorption Spectrum from total charge-current `<dM/dt(0) . dM/dt(t)>`."""

    lag_times_ps: np.ndarray
    current_acf: np.ndarray
    freq_thz: np.ndarray
    freq_cm_inv: np.ndarray
    intensity: np.ndarray


@register_analyzer("ir_spectrum")
def compute_ir_spectrum(
    traj_or_velocities: TrajectoryView | list[System] | np.ndarray,
    *,
    charges: Sequence[float] | np.ndarray | None = None,
    dt_ps: float = 0.002,
    max_lag_frames: int | None = None,
) -> IRSpectrumResult:
    """Compute PBC-safe IR absorption spectrum via dipole time-derivative `J(t) = sum_i q_i v_i(t)`."""
    vel, dt_eff, _, q = _resolve_vel_inputs(
        traj_or_velocities, dt_ps, charges=charges, require_charges=True
    )
    assert q is not None
    j_t = np.sum(vel * q[None, :, None], axis=1)
    m_lag = _resolve_lag_frames(j_t.shape[0], max_lag_frames)
    acf = _fft_autocorrelation_1d(j_t, max_lag=m_lag)
    freq_thz, raw_spec = _hann_cosine_spectrum(acf, dt_eff)
    return IRSpectrumResult(
        np.arange(m_lag, dtype=np.float64) * dt_eff,
        acf,
        freq_thz,
        freq_thz * THZ_TO_CM_INV,
        np.maximum(0.0, raw_spec * dt_eff),
    )


@dataclass(frozen=True)
class ViscosityResult:
    """Green-Kubo Shear Viscosity `eta(t)` [mPa*s / cP] from off-diagonal stress tensor."""

    lag_times_ps: np.ndarray
    stress_acf_bar2: np.ndarray
    running_viscosity_mpas: np.ndarray
    viscosity_mpas: float


@register_analyzer("viscosity")
def compute_shear_viscosity_green_kubo(
    press_offdiag_bar: np.ndarray,
    *,
    dt_ps: float,
    volume_ang3: float,
    temp_k: float,
    max_lag_frames: int | None = None,
) -> ViscosityResult:
    """Compute Green-Kubo shear viscosity `eta = (V / k_B T) int_0^t <P_ab(0) P_ab(tau)> dtau` [mPa*s].

    `press_offdiag_bar` has shape `(T, 3)` containing `(P_xy, P_xz, P_yz)` in bar (or `(T, 5)`
    including traceless diagonal shears `(P_xx-P_yy)/2`, `(P_yy-P_zz)/2`).
    """
    p_arr = np.asarray(press_offdiag_bar, dtype=np.float64)
    p_arr = p_arr[:, None] if p_arr.ndim == 1 else p_arr
    m_lag = _resolve_lag_frames(p_arr.shape[0], max_lag_frames)
    acf_avg = _fft_autocorrelation_1d(p_arr, max_lag=m_lag) / float(p_arr.shape[1])
    pref = (float(volume_ang3) / (BOLTZ_EV * float(temp_k))) * BAR2_PS_ANG3_EV_TO_MPAS
    lags, eta_t, eta_val = _green_kubo_integrate(
        acf_avg, float(dt_ps), pref, (0.4, 0.8)
    )
    return ViscosityResult(lags, acf_avg, eta_t, float(eta_val))


@dataclass(frozen=True)
class IonicConductivityResult:
    """Green-Kubo collective ionic conductivity `sigma_GK`, Nernst-Einstein `sigma_NE` [S/m], & Haven ratio."""

    conductivity_gk_s_m: float
    conductivity_nernst_einstein_s_m: float
    haven_ratio: float
    lag_times_ps: np.ndarray
    running_conductivity_gk_s_m: np.ndarray


@register_analyzer("ionic_conductivity")
def compute_ionic_conductivity(
    traj: TrajectoryView | list[System],
    *,
    temp_k: float,
    charges: Sequence[float] | np.ndarray | None = None,
    dt_ps: float | None = None,
    max_lag_frames: int | None = None,
) -> IonicConductivityResult:
    """Compute collective Green-Kubo & single-ion Nernst-Einstein ionic conductivity [S/m] + Haven ratio."""
    tv = (
        traj
        if isinstance(traj, TrajectoryView)
        else TrajectoryView(traj, dt_ps=dt_ps or 0.1, charges=charges)
    )
    if tv.velocities is None:
        raise ValueError("Ionic conductivity requires trajectory velocities")
    dt_eff = tv.dt_ps if dt_ps is None else float(dt_ps)
    q = tv.charges if charges is None else np.asarray(charges, dtype=np.float64)
    vol_ang3 = float(np.mean(np.prod(tv.boxes, axis=1)))
    # 1 e / (V * A * ps) = 1.602176634e-19 C / (V * 1e-10 m * 1e-12 s) = 1602.176634 S/m
    pref = 1602.176634 / (3.0 * vol_ang3 * BOLTZ_EV * float(temp_k))

    j_t = np.sum(tv.velocities * q[None, :, None], axis=1)
    m_lag = _resolve_lag_frames(j_t.shape[0], max_lag_frames)
    lags, sigma_gk_t, gk_mean = _green_kubo_integrate(
        _fft_autocorrelation_1d(j_t, max_lag=m_lag), dt_eff, pref, (0.3, 0.8)
    )
    sigma_gk = max(0.0, float(gk_mean))

    v_self_acf = np.sum(_fft_acf_raw(tv.velocities, max_lag=m_lag), axis=2)
    _, _, ne_mean = _green_kubo_integrate(
        v_self_acf @ (q * q), dt_eff, pref, (0.3, 0.8)
    )
    sigma_ne = max(0.0, float(ne_mean))
    return IonicConductivityResult(
        sigma_gk,
        sigma_ne,
        (sigma_gk / sigma_ne) if sigma_ne > 1e-15 else 0.0,
        lags,
        sigma_gk_t,
    )
