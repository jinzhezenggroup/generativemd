"""Universal Post-Processing Pipeline & Observable Registry (`generativemd.analysis`).

Designed around three composable abstractions:
  1. `TrajectoryView` & `AtomSelector`: Unified, PBC-aware vectorized view over `list[System]`,
     `.extxyz` / `.dcd` files, or raw NumPy arrays, providing cached PBC-unwrapped coordinates,
     masses, charges, velocities, and composable atom selections (`species`, `indices`, `mask`).
  2. `@register_analyzer` Plugin Registry & `TrajectoryPipeline`: Open, extensible post-processing
     architecture (`available_analyzers()`, `analyze(traj, ["rdf", "msd", "sq", ...])`) allowing
     any built-in or user-defined observable to run uniformly in pipelines.
  3. Thirteen Built-In Physical Post-Processing Suites:
       - `rdf` (`compute_rdf`): Partial `g_ab(r)` & running coordination `N_ab(r)`
       - `sq` (`compute_static_structure_factor`): X-ray / Neutron static structure factor `S(q)`
       - `adf` (`compute_adf`): Bond-angle distribution `P(theta)` within coordination shell
       - `steinhardt` (`compute_steinhardt_ql`): Rotational-invariant `Q_l` & averaged `Qbar_l`
       - `hbonds` (`compute_hydrogen_bonds`): `D-H...A` hydrogen-bond network & lifetime `C_HB(t)`
       - `rmsd` (`compute_rmsd_rmsf`): Kabsch-aligned `RMSD(t)` & per-atom `RMSF`
       - `shape` (`compute_shape_gyration`): `R_g(t)`, principal moments, asphericity & `kappa^2`
       - `density_profile` (`compute_density_profile`): Planar `rho(z)` [g/cm^3], `rho_q(z)` &
         1D Poisson electrostatic potential `Phi(z)` [V]
       - `msd` (`compute_msd_diffusion`): PBC-unwrapped `MSD(t)`, diffusion `D`, & non-Gaussian `alpha_2(t)`
       - `vdos` (`compute_vacf_vdos`): FFT `VACF(t)`, Green-Kubo `D`, & Phonon `VDOS(nu)`
       - `ir_spectrum` (`compute_ir_spectrum`): Charge-current dipole-derivative IR spectrum `I(nu)`
       - `viscosity` (`compute_shear_viscosity_green_kubo`): Green-Kubo shear viscosity `eta` [mPa*s]
       - `ionic_conductivity` (`compute_ionic_conductivity`): Green-Kubo `sigma_GK`, Nernst-Einstein
         `sigma_NE` [S/m], and Haven ratio `H_R`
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
            sp_set = (
                {self.species} if isinstance(self.species, str) else set(self.species)
            )
            sel &= np.array([s in sp_set for s in symbols], dtype=bool)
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
            self.coords = source.coords
            self.boxes = source.boxes
            self.tilts = source.tilts
            self.pbc = source.pbc
            self.dt_ps = source.dt_ps
            self.symbols = source.symbols
            self.masses = source.masses
            self.charges = source.charges
            self.velocities = source.velocities
            self._unwrapped_cache: np.ndarray | None = source._unwrapped_cache
            return

        if isinstance(source, (str, Path)):
            frames = read_trajectory_extxyz(source)
            source = frames

        if (
            isinstance(source, Sequence)
            and len(source) > 0
            and isinstance(source[0], System)
        ):
            frames_list = list(source)
            self.coords = np.stack([f.positions for f in frames_list], axis=0)
            self.boxes = np.stack([f.box for f in frames_list], axis=0)
            self.tilts = np.stack([f.tilt for f in frames_list], axis=0)
            self.pbc = np.asarray([f.pbc for f in frames_list], dtype=bool)
            f0 = frames_list[0]
            self.symbols: list[str] | None = (
                list(symbols) if symbols is not None else list(f0.symbols)
            )
            self.masses = (
                np.asarray(masses, dtype=np.float64)
                if masses is not None
                else (
                    f0.masses.copy() if f0.masses is not None else np.ones(f0.n_atoms)
                )
            )
            if charges is not None:
                self.charges = np.asarray(charges, dtype=np.float64)
            elif f0.topology is not None and f0.topology.charges.size == f0.n_atoms:
                self.charges = f0.topology.charges.copy()
            else:
                self.charges = np.zeros(f0.n_atoms, dtype=np.float64)
            if velocities is not None:
                self.velocities = np.asarray(velocities, dtype=np.float64)
            elif all(f.velocities is not None for f in frames_list):
                self.velocities = np.stack(
                    [f.velocities for f in frames_list if f.velocities is not None],
                    axis=0,
                )
            else:
                self.velocities = None
        else:
            arr = np.asarray(source, dtype=np.float64)
            if arr.ndim == 2:
                arr = arr[None, :, :]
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
            n_at = arr.shape[1]
            self.symbols = list(symbols) if symbols is not None else None
            self.masses = (
                np.asarray(masses, dtype=np.float64)
                if masses is not None
                else np.ones(n_at, dtype=np.float64)
            )
            self.charges = (
                np.asarray(charges, dtype=np.float64)
                if charges is not None
                else np.zeros(n_at, dtype=np.float64)
            )
            self.velocities = (
                np.asarray(velocities, dtype=np.float64)
                if velocities is not None
                else None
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
        return AtomSelector(species=species, indices=indices, mask=mask).resolve(
            self.n_atoms, self.symbols
        )

    def _mic(self, frame: int) -> Callable[[np.ndarray], np.ndarray]:
        return _minimum_image_fn(self.boxes[frame], self.tilts[frame], self.pbc[frame])

    @property
    def unwrapped_coords(self) -> np.ndarray:
        """Lazily computed & cached continuous PBC-unwrapped trajectory `(T, N, 3)`."""
        if self._unwrapped_cache is None:
            unw = np.empty_like(self.coords)
            unw[0] = self.coords[0]
            for f in range(1, self.n_frames):
                step_d = self.coords[f] - self.coords[f - 1]
                bx = 0.5 * (self.boxes[f] + self.boxes[f - 1])
                tilt = 0.5 * (self.tilts[f] + self.tilts[f - 1])
                mic = _minimum_image_fn(bx, tilt, self.pbc[f] & self.pbc[f - 1])
                unw[f] = unw[f - 1] + mic(step_d)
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
        if isinstance(steps, Mapping):
            self.steps: list[str | tuple[str, Mapping[str, Any]]] = [
                (k, v) for k, v in steps.items()
            ]
        else:
            self.steps = list(steps)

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
            if isinstance(item, str):
                name, kwargs = item, {}
            else:
                name, kwargs = item[0], dict(item[1])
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


def _fft_autocorrelation_1d(
    series: np.ndarray, max_lag: int | None = None
) -> np.ndarray:
    """Exact unbiased FFT autocorrelation `C(m) = (1/(T-m)) sum_{k=0}^{T-1-m} x_k . x_{k+m}`."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_t = arr.shape[0]
    m_lag = n_t if max_lag is None else min(n_t, max(1, int(max_lag)))
    n_fft = 1 << (2 * n_t - 1).bit_length()
    fx = np.fft.rfft(arr, n=n_fft, axis=0)
    acf = np.fft.irfft(fx * np.conj(fx), n=n_fft, axis=0)[:m_lag]
    norm = np.arange(n_t, n_t - m_lag, -1, dtype=np.float64)[:, None]
    return np.sum(acf / norm, axis=1)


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
    coords, boxes, syms = tv.coords, tv.boxes, tv.symbols
    n_frames, n_atoms, _ = coords.shape

    min_half_box = float(0.5 * np.min(boxes))
    rc = min(float(r_max), min_half_box) if r_max is not None else min_half_box
    edges = np.linspace(0.0, rc, n_bins + 1)
    r_centers = 0.5 * (edges[:-1] + edges[1:])

    if pair is not None:
        if syms is None:
            raise ValueError("`symbols` required when `pair=(A, B)` is specified")
        idx_a = np.array(
            [i for i, s in enumerate(syms) if s == pair[0]], dtype=np.int32
        )
        idx_b = np.array(
            [i for i, s in enumerate(syms) if s == pair[1]], dtype=np.int32
        )
        same_set = pair[0] == pair[1]
    else:
        idx_a = np.arange(n_atoms, dtype=np.int32)
        idx_b = idx_a
        same_set = True

    n_a, n_b = len(idx_a), len(idx_b)
    if n_a == 0 or n_b == 0:
        raise ValueError(f"Empty atom selection for RDF pair={pair}")

    hist = np.zeros(n_bins, dtype=np.float64)
    vol_sum = 0.0
    for f in range(n_frames):
        bx = boxes[f]
        mic = tv._mic(f)
        vol_sum += float(bx[0] * bx[1] * bx[2])
        pa = coords[f, idx_a]
        pb = coords[f, idx_b]
        chunk = max(1, 2_000_000 // max(1, n_b))
        for start in range(0, n_a, chunk):
            sub_a = pa[start : start + chunk]
            d = mic(pb[None, :, :] - sub_a[:, None, :])
            r = np.linalg.norm(d, axis=-1)
            if same_set:
                rows = np.arange(start, start + len(sub_a))[:, None]
                cols = np.arange(n_b)[None, :]
                r = r[rows != cols]
            else:
                r = r.reshape(-1)
            r = r[(r > 1e-12) & (r < rc)]
            h_f, _ = np.histogram(r, bins=edges)
            hist += h_f

    mean_vol = vol_sum / float(n_frames)
    rho_b = (float(n_b - 1) if (same_set and n_b > 1) else float(n_b)) / mean_vol
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g_r = (hist / (float(n_frames) * float(n_a))) / np.maximum(rho_b * shell_vol, 1e-30)
    coord_num = np.cumsum(hist / (float(n_frames) * float(n_a)))
    return RDFResult(
        r_ang=r_centers,
        g_r=g_r,
        coordination_number=coord_num,
        number_density_ang3=float(n_atoms) / mean_vol,
        pair=pair,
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
    dr = float(r[1] - r[0]) if r.size > 1 else 0.05
    rc = float(r[-1] + 0.5 * dr)
    rho = rdf.number_density_ang3
    q = np.linspace(float(q_min), float(q_max), int(n_q))

    win = (
        np.sinc(r / rc) if lorch_window else np.ones_like(r)
    )  # np.sinc(x) == sin(pi*x)/(pi*x)
    integrand_base = r * (rdf.g_r - 1.0) * win  # (B,)
    qr = q[:, None] * r[None, :]
    integral = np.trapezoid(integrand_base[None, :] * np.sin(qr), r, axis=1)
    s_q = 1.0 + (4.0 * math.pi * rho / np.maximum(q, 1e-12)) * integral
    return StructureFactorResult(q_inv_ang=q, s_q=s_q)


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

    edges_deg = np.linspace(0.0, 180.0, n_bins + 1)
    centers_deg = 0.5 * (edges_deg[:-1] + edges_deg[1:])
    hist = np.zeros(n_bins, dtype=np.float64)
    ang_sum = 0.0
    ang_cnt = 0

    for f in range(tv.n_frames):
        mic = tv._mic(f)
        pos = tv.coords[f]
        pn = pos[idx_n]
        for ic in idx_c:
            d = mic(pn - pos[ic][None, :])
            r = np.linalg.norm(d, axis=-1)
            mask = (r > 1e-8) & (r < rcut_ang)
            vecs = d[mask] / r[mask, None]
            m = vecs.shape[0]
            if m < 2:
                continue
            cos_mat = np.clip(vecs @ vecs.T, -1.0, 1.0)
            iu = np.triu_indices(m, k=1)
            angs = np.degrees(np.arccos(cos_mat[iu]))
            h_f, _ = np.histogram(angs, bins=edges_deg)
            hist += h_f
            ang_sum += float(np.sum(angs))
            ang_cnt += int(angs.size)

    area = float(np.trapezoid(hist, centers_deg))
    prob = hist / area if area > 0.0 else hist
    return ADFResult(
        theta_deg=centers_deg,
        theta_rad=np.radians(centers_deg),
        probability_per_deg=prob,
        mean_angle_deg=(ang_sum / ang_cnt) if ang_cnt > 0 else 0.0,
    )


def _associated_legendre_all_m(l_deg: int, x: np.ndarray) -> list[np.ndarray]:
    """Compute `[P_l^0(x), P_l^1(x), ..., P_l^l(x)]` (without Condon-Shortley sign; cancels in |q_lm|^2)."""
    x_c = np.clip(x, -1.0, 1.0)
    somx2 = np.sqrt(np.maximum(0.0, 1.0 - x_c * x_c))
    out: list[np.ndarray] = []
    for m in range(l_deg + 1):
        pmm = np.ones_like(x_c)
        if m > 0:
            fact = 1.0
            for _ in range(1, m + 1):
                pmm = pmm * fact * somx2
                fact += 2.0
        if l_deg == m:
            out.append(pmm)
        else:
            pmmp1 = x_c * (2 * m + 1) * pmm
            if l_deg == m + 1:
                out.append(pmmp1)
            else:
                pll = pmmp1
                for ll in range(m + 2, l_deg + 1):
                    pll = ((2 * ll - 1) * x_c * pmmp1 - (ll + m - 1) * pmm) / float(
                        ll - m
                    )
                    pmm = pmmp1
                    pmmp1 = pll
                out.append(pll)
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
    ls = tuple(int(l_val) for l_val in degrees)
    n_f, n_at, _ = tv.coords.shape
    ql_out = {lv: np.zeros((n_f, n_at), dtype=np.float64) for lv in ls}
    qb_out = {lv: np.zeros((n_f, n_at), dtype=np.float64) for lv in ls}

    for f in range(n_f):
        mic = tv._mic(f)
        pos = tv.coords[f]
        d = mic(pos[None, :, :] - pos[:, None, :])
        r = np.linalg.norm(d, axis=-1)
        nbr_mask = (r > 1e-8) & (r < rcut_ang)
        n_nbr = np.sum(nbr_mask, axis=1)  # (N,)

        ii, jj = np.where(nbr_mask)
        vecs = d[ii, jj]
        rij = r[ii, jj]
        cos_th = np.clip(vecs[:, 2] / rij, -1.0, 1.0)
        phi = np.arctan2(vecs[:, 1], vecs[:, 0])

        for lv in ls:
            plm_list = _associated_legendre_all_m(lv, cos_th)
            # q_{lm}(i) for m = -l .. +l stored as complex (N, 2*l + 1)
            qlm = np.zeros((n_at, 2 * lv + 1), dtype=np.complex128)
            for m in range(lv + 1):
                norm_c = math.sqrt(
                    ((2 * lv + 1) / (4.0 * math.pi))
                    * (math.factorial(lv - m) / math.factorial(lv + m))
                )
                ylm = norm_c * plm_list[m] * np.exp(1j * m * phi)
                np.add.at(qlm[:, lv + m], ii, ylm)
                if m > 0:
                    ylm_neg = ((-1) ** m) * np.conj(ylm)
                    np.add.at(qlm[:, lv - m], ii, ylm_neg)

            denom = np.maximum(n_nbr, 1)[:, None]
            qlm_avg = np.where(n_nbr[:, None] > 0, qlm / denom, 0.0)
            pref = 4.0 * math.pi / float(2 * lv + 1)
            ql_out[lv][f] = np.sqrt(pref * np.sum(np.abs(qlm_avg) ** 2, axis=1))

            # Lechner & Dellago (2008): average q_lm over atom i PLUS its first neighbor shell!
            qlm_bar = qlm_avg.copy()
            for i_at in range(n_at):
                nbrs = jj[ii == i_at]
                if nbrs.size > 0:
                    qlm_bar[i_at] = (
                        qlm_avg[i_at] + np.sum(qlm_avg[nbrs], axis=0)
                    ) / float(1 + nbrs.size)
            qb_out[lv][f] = np.sqrt(pref * np.sum(np.abs(qlm_bar) ** 2, axis=1))

    return SteinhardtResult(
        degrees=ls,
        ql_per_atom=ql_out,
        qbar_l_per_atom=qb_out,
        mean_ql={lv: float(np.mean(ql_out[lv])) for lv in ls},
        mean_qbar_l={lv: float(np.mean(qb_out[lv])) for lv in ls},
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
    idx_d = tv.select(species=donor_species)
    idx_h = tv.select(species=hydrogen_species)
    idx_a = tv.select(species=acceptor_species)

    cos_max = math.cos(
        math.radians(angle_dha_min_deg)
    )  # note angle >= 150 deg => cos(angle) <= cos(150) < 0
    counts = np.zeros(tv.n_frames, dtype=np.int32)
    frame_sets: list[set[tuple[int, int, int]]] = []

    for f in range(tv.n_frames):
        mic = tv._mic(f)
        pos = tv.coords[f]
        hb_set: set[tuple[int, int, int]] = set()
        if idx_d.size > 0 and idx_h.size > 0 and idx_a.size > 0:
            # Find covalent D-H pairs
            d_dh = mic(pos[idx_h][None, :, :] - pos[idx_d][:, None, :])
            r_dh = np.linalg.norm(d_dh, axis=-1)
            di_loc, hi_loc = np.where((r_dh > 1e-6) & (r_dh <= r_dh_cut_ang))

            for k_pair in range(di_loc.size):
                id_at = int(idx_d[di_loc[k_pair]])
                ih_at = int(idx_h[hi_loc[k_pair]])
                v_hd = -d_dh[di_loc[k_pair], hi_loc[k_pair]]  # H -> D vector
                r_hd_val = float(r_dh[di_loc[k_pair], hi_loc[k_pair]])

                # Candidate acceptors within r_da_cut_ang of D
                d_da = mic(pos[idx_a] - pos[id_at][None, :])
                r_da = np.linalg.norm(d_da, axis=-1)
                cand_a = np.where((r_da > 1e-6) & (r_da <= r_da_cut_ang))[0]
                for ca in cand_a:
                    ia_at = int(idx_a[ca])
                    if ia_at in (id_at, ih_at):
                        continue
                    v_ha = mic(pos[ia_at] - pos[ih_at])
                    r_ha = max(float(np.linalg.norm(v_ha)), 1e-12)
                    cos_dha = float(np.dot(v_hd, v_ha)) / (r_hd_val * r_ha)
                    if cos_dha <= cos_max:
                        hb_set.add((id_at, ih_at, ia_at))

        counts[f] = len(hb_set)
        frame_sets.append(hb_set)

    # Intermittent H-bond population autocorrelation C_HB(m) = < sum_b h_b(t) h_b(t+m) > / < sum_b h_b(t) >
    m_lag = max(1, tv.n_frames // 2)
    c_hb = np.zeros(m_lag, dtype=np.float64)
    for m in range(m_lag):
        num = 0.0
        den = 0.0
        for t0 in range(tv.n_frames - m):
            s0 = frame_sets[t0]
            den += float(len(s0))
            num += float(len(s0 & frame_sets[t0 + m]))
        c_hb[m] = (num / den) if den > 0.0 else 0.0

    return HydrogenBondResult(
        counts_per_frame=counts,
        mean_hbonds=float(np.mean(counts)),
        triplets_frame0=sorted(frame_sets[0]) if frame_sets else [],
        lag_times_ps=np.arange(m_lag, dtype=np.float64) * dt,
        lifetime_autocorr=c_hb,
    )


# ============================================================================
# 3. Structural Alignment, Shape & Interface Profile Analyzers
# ============================================================================
def _kabsch_align(
    coords_sub: np.ndarray, ref_sub: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return `(aligned_centered_M3, rmsd_ang)` mapping `coords_sub` onto `ref_sub`."""
    xc = coords_sub - np.mean(coords_sub, axis=0, keepdims=True)
    yc = ref_sub - np.mean(ref_sub, axis=0, keepdims=True)
    h_cov = xc.T @ yc
    u_svd, _, vt_svd = np.linalg.svd(h_cov)
    d_det = 1.0 if np.linalg.det(u_svd @ vt_svd) >= 0.0 else -1.0
    rot = u_svd @ np.diag([1.0, 1.0, d_det]) @ vt_svd
    # Map xc -> xc @ rot so it aligns with yc
    aligned = xc @ rot
    diff = aligned - yc
    rmsd = math.sqrt(max(float(np.sum(diff * diff)) / max(1, xc.shape[0]), 0.0))
    return aligned, rmsd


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
    tv = _as_tv(frames_or_coords, box)
    sel = tv.select(species=species, indices=indices)
    src = tv.unwrapped_coords[:, sel, :] if unwrap_pbc else tv.coords[:, sel, :]

    if reference is None:
        ref = src[0]
    elif isinstance(reference, System):
        ref = reference.positions[sel]
    else:
        raw = np.asarray(reference, dtype=np.float64)
        ref = raw[sel] if raw.shape[0] == tv.n_atoms else raw

    aligned_all = np.empty_like(src)
    rmsd_t = np.empty(tv.n_frames, dtype=np.float64)
    for f in range(tv.n_frames):
        aligned_all[f], rmsd_t[f] = _kabsch_align(src[f], ref)

    mean_pos = np.mean(aligned_all, axis=0, keepdims=True)
    fluct = aligned_all - mean_pos
    rmsf = np.sqrt(np.mean(np.sum(fluct * fluct, axis=-1), axis=0))
    return RMSDResult(rmsd_ang=rmsd_t, rmsf_ang=rmsf, atom_indices=sel)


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
    tv = _as_tv(frames_or_coords, box)
    sel = tv.select(species=species, indices=indices)
    src = tv.unwrapped_coords[:, sel, :] if unwrap_pbc else tv.coords[:, sel, :]
    m = np.maximum(tv.masses[sel], 1e-12)
    mtot = float(np.sum(m))

    n_f = tv.n_frames
    rg = np.empty(n_f, dtype=np.float64)
    evals = np.empty((n_f, 3), dtype=np.float64)
    for f in range(n_f):
        com = np.sum(src[f] * m[:, None], axis=0) / mtot
        rel = src[f] - com[None, :]
        gyr_mat = (rel.T * m[None, :]) @ rel / mtot
        w = np.sort(np.maximum(0.0, np.linalg.eigvalsh(gyr_mat)))
        evals[f] = w
        rg[f] = math.sqrt(float(np.sum(w)))

    l1, l2, l3 = evals[:, 0], evals[:, 1], evals[:, 2]
    tr = np.maximum(l1 + l2 + l3, 1e-30)
    b = l3 - 0.5 * (l1 + l2)
    c = l2 - l1
    kappa2 = 1.5 * (l1 * l1 + l2 * l2 + l3 * l3) / (tr * tr) - 0.5
    return ShapeGyrationResult(
        rg_ang=rg,
        eigenvalues_ang2=evals,
        asphericity_ang2=b,
        acylindricity_ang2=c,
        relative_anisotropy_kappa2=np.clip(kappa2, 0.0, 1.0),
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
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()] if isinstance(axis, str) else int(axis)
    ax1, ax2 = (ax + 1) % 3, (ax + 2) % 3
    sel = tv.select(species=species)

    mean_L = float(np.mean(tv.boxes[:, ax]))
    edges = np.linspace(0.0, mean_L, n_bins + 1)
    dz = mean_L / float(n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    num_hist = np.zeros(n_bins, dtype=np.float64)
    mass_hist = np.zeros(n_bins, dtype=np.float64)
    q_hist = np.zeros(n_bins, dtype=np.float64)
    area_sum = 0.0

    m_sel = tv.masses[sel]
    q_sel = tv.charges[sel]
    for f in range(tv.n_frames):
        bx = tv.boxes[f]
        area_sum += float(bx[ax1] * bx[ax2])
        u = (tv.coords[f, sel, ax] % bx[ax]) * (mean_L / bx[ax])
        num_hist += np.histogram(u, bins=edges)[0]
        mass_hist += np.histogram(u, bins=edges, weights=m_sel)[0]
        q_hist += np.histogram(u, bins=edges, weights=q_sel)[0]

    slab_vol = (area_sum / float(tv.n_frames)) * dz * float(tv.n_frames)
    n_dens = num_hist / max(slab_vol, 1e-30)
    m_dens = (mass_hist / max(slab_vol, 1e-30)) * AMU_ANG_M3_TO_G_CM3
    q_dens = q_hist / max(slab_vol, 1e-30)

    # 1D Poisson integration: d^2 Phi / dz^2 = -rho_q(z) / eps_0
    e_field = np.cumsum(q_dens) * (dz / EPSILON0_E_V_ANG)
    e_field -= float(np.mean(e_field))
    phi_v = -np.cumsum(e_field) * dz
    phi_v -= phi_v[0]
    return DensityProfileResult(
        bin_centers_ang=centers,
        number_density_ang3=n_dens,
        mass_density_g_cm3=m_dens,
        charge_density_e_ang3=q_dens,
        electrostatic_potential_v=phi_v,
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

    unwrapped = tv.unwrapped_coords.copy()
    unwrapped -= np.mean(unwrapped - unwrapped[0:1], axis=1, keepdims=True)
    sub = unwrapped[:, sel, :]

    msd_xyz = np.zeros((n_t, 3), dtype=np.float64)
    n_fft = 1 << (2 * n_t - 1).bit_length()
    norm = np.arange(n_t, 0, -1, dtype=np.float64)

    for ax in range(3):
        x_ax = sub[:, :, ax]
        d_sum = np.sum(x_ax * x_ax, axis=1)
        q = 2.0 * np.sum(d_sum)
        s1 = np.empty(n_t, dtype=np.float64)
        s1[0] = q
        for m in range(1, n_t):
            q -= d_sum[m - 1] + d_sum[n_t - m]
            s1[m] = q
        fx = np.fft.rfft(x_ax, n=n_fft, axis=0)
        s2 = np.sum(np.fft.irfft(fx * np.conj(fx), n=n_fft, axis=0)[:n_t], axis=1)
        msd_xyz[:, ax] = np.maximum(0.0, (s1 - 2.0 * s2) / (norm * float(sel.size)))

    msd_tot = np.sum(msd_xyz, axis=1)
    times = np.arange(n_t, dtype=np.float64) * dt

    # Non-Gaussian cage-dynamics parameter alpha_2(t) = 3 <dr^4> / (5 <dr^2>^2) - 1
    alpha2 = np.zeros(n_t, dtype=np.float64)
    stride = max(1, n_t // 64)
    for m in range(1, n_t):
        disp = sub[m::stride] - sub[: n_t - m : stride]
        r2_samp = np.sum(disp * disp, axis=-1)
        m2 = max(float(np.mean(r2_samp)), 1e-30)
        m4 = float(np.mean(r2_samp * r2_samp))
        alpha2[m] = (3.0 * m4) / (5.0 * m2 * m2) - 1.0

    i0 = max(1, int(n_t * fit_frac[0]))
    i1 = max(i0 + 2, min(n_t, int(n_t * fit_frac[1])))
    slope, _ = np.polyfit(times[i0:i1], msd_tot[i0:i1], deg=1)
    d_ang2_ps = max(0.0, float(slope) / 6.0)
    return DiffusionResult(
        times_ps=times,
        msd_ang2=msd_tot,
        msd_xyz_ang2=msd_xyz,
        diffusion_ang2_ps=d_ang2_ps,
        diffusion_cm2_s=d_ang2_ps * ANG2_PS_TO_CM2_S,
        species=species,
        non_gaussian_alpha2=alpha2,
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
    if isinstance(velocities, TrajectoryView):
        if velocities.velocities is None:
            raise ValueError("TrajectoryView does not contain velocities")
        vel = velocities.velocities
        dt_eff = velocities.dt_ps
        if masses is None:
            masses = velocities.masses
    elif isinstance(velocities, list):
        if not velocities or velocities[0].velocities is None:
            raise ValueError("Trajectory frames do not contain velocities")
        vel = np.stack(
            [f.velocities for f in velocities if f.velocities is not None], axis=0
        )
        dt_eff = float(dt_ps)
        if masses is None:
            masses = velocities[0].masses
    else:
        vel = np.asarray(velocities, dtype=np.float64)
        dt_eff = float(dt_ps)

    if vel.ndim != 3 or vel.shape[2] != 3:
        raise ValueError(f"Expected velocities shape (T, N, 3), got {vel.shape}")
    n_t, n_atoms, _ = vel.shape
    m_lag = min(n_t // 2, max_lag_frames) if max_lag_frames is not None else (n_t // 2)
    m_lag = max(4, m_lag)

    w = (
        np.ones(n_atoms, dtype=np.float64)
        if masses is None
        else np.asarray(masses, dtype=np.float64)
    )
    w = w / np.mean(w)

    n_fft = 1 << (2 * n_t - 1).bit_length()
    flat_v = vel.reshape(n_t, 3 * n_atoms)
    fv = np.fft.rfft(flat_v, n=n_fft, axis=0)
    acf_all = np.fft.irfft(fv * np.conj(fv), n=n_fft, axis=0)[:m_lag]
    norm = np.arange(n_t, n_t - m_lag, -1, dtype=np.float64)[:, None]
    acf_per_comp = acf_all / norm

    vacf_raw = np.sum(acf_per_comp.reshape(m_lag, n_atoms, 3), axis=2).mean(axis=1)
    d_gk_ang2_ps = max(0.0, float(np.trapezoid(vacf_raw, dx=dt_eff)) / 3.0)

    w_acf = np.sum(
        acf_per_comp.reshape(m_lag, n_atoms, 3) * w[None, :, None], axis=(1, 2)
    )
    vacf_norm = w_acf / max(float(w_acf[0]), 1e-30)

    lags = np.arange(m_lag, dtype=np.float64) * dt_eff
    hann = 0.5 * (
        1.0 + np.cos(math.pi * np.arange(m_lag, dtype=np.float64) / float(m_lag - 1))
    )
    win_vacf = vacf_norm * hann
    sym_signal = np.concatenate([win_vacf, win_vacf[-2:0:-1]])
    spec = np.maximum(0.0, np.real(np.fft.rfft(sym_signal)))
    freq_thz = np.fft.rfftfreq(len(sym_signal), d=dt_eff)
    area = float(np.trapezoid(spec, freq_thz))
    vdos = (3.0 * float(n_atoms) * spec / area) if area > 1e-30 else spec

    return VDOSResult(
        lag_times_ps=lags,
        vacf_normalized=vacf_norm,
        vacf_raw_ang2_ps2=vacf_raw,
        diffusion_green_kubo_cm2_s=d_gk_ang2_ps * ANG2_PS_TO_CM2_S,
        freq_thz=freq_thz,
        freq_cm_inv=freq_thz * THZ_TO_CM_INV,
        vdos_per_thz=vdos,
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
    if isinstance(traj_or_velocities, TrajectoryView):
        if traj_or_velocities.velocities is None:
            raise ValueError("IR spectrum requires velocities on TrajectoryView")
        vel = traj_or_velocities.velocities
        q = (
            traj_or_velocities.charges
            if charges is None
            else np.asarray(charges, dtype=np.float64)
        )
        dt_eff = traj_or_velocities.dt_ps
    elif isinstance(traj_or_velocities, list):
        tv = TrajectoryView(traj_or_velocities, dt_ps=dt_ps, charges=charges)
        if tv.velocities is None:
            raise ValueError("Trajectory frames lack velocities for IR spectrum")
        vel, q, dt_eff = tv.velocities, tv.charges, tv.dt_ps
    else:
        vel = np.asarray(traj_or_velocities, dtype=np.float64)
        if charges is None:
            raise ValueError(
                "`charges` required when passing raw velocity array to `compute_ir_spectrum`"
            )
        q = np.asarray(charges, dtype=np.float64).reshape(vel.shape[1])
        dt_eff = float(dt_ps)

    # Total dipole time derivative J(t) = dM/dt = sum_i q_i * v_i(t)  [e * A / ps]
    j_t = np.sum(vel * q[None, :, None], axis=1)  # (T, 3)
    n_t = j_t.shape[0]
    m_lag = max(
        4, min(n_t // 2, max_lag_frames) if max_lag_frames is not None else (n_t // 2)
    )
    acf = _fft_autocorrelation_1d(j_t, max_lag=m_lag)

    hann = 0.5 * (
        1.0 + np.cos(math.pi * np.arange(m_lag, dtype=np.float64) / float(m_lag - 1))
    )
    win_acf = acf * hann
    sym = np.concatenate([win_acf, win_acf[-2:0:-1]])
    spec = np.maximum(0.0, np.real(np.fft.rfft(sym)) * dt_eff)
    freq_thz = np.fft.rfftfreq(len(sym), d=dt_eff)
    return IRSpectrumResult(
        lag_times_ps=np.arange(m_lag, dtype=np.float64) * dt_eff,
        current_acf=acf,
        freq_thz=freq_thz,
        freq_cm_inv=freq_thz * THZ_TO_CM_INV,
        intensity=spec,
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
    if p_arr.ndim == 1:
        p_arr = p_arr[:, None]
    n_t, n_comp = p_arr.shape
    m_lag = max(
        4, min(n_t // 2, max_lag_frames) if max_lag_frames is not None else (n_t // 2)
    )
    acf_sum = _fft_autocorrelation_1d(p_arr, max_lag=m_lag)
    acf_avg = acf_sum / float(n_comp)

    lags = np.arange(m_lag, dtype=np.float64) * float(dt_ps)
    # Cumulative trapezoidal integral
    cum_int = np.zeros(m_lag, dtype=np.float64)
    if m_lag > 1:
        cum_int[1:] = np.cumsum(0.5 * (acf_avg[:-1] + acf_avg[1:]) * float(dt_ps))

    pref = (float(volume_ang3) / (BOLTZ_EV * float(temp_k))) * BAR2_PS_ANG3_EV_TO_MPAS
    eta_t = pref * cum_int
    # Plateau estimate over [0.4, 0.8] of lag window
    i0 = max(1, int(0.4 * m_lag))
    i1 = max(i0 + 1, int(0.8 * m_lag))
    eta_val = float(np.mean(eta_t[i0:i1]))
    return ViscosityResult(
        lag_times_ps=lags,
        stress_acf_bar2=acf_avg,
        running_viscosity_mpas=eta_t,
        viscosity_mpas=eta_val,
    )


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
    vol_ang3 = float(np.mean(tv.boxes[:, 0] * tv.boxes[:, 1] * tv.boxes[:, 2]))

    # Unit conversion:
    #   J(t) = sum_i q_i v_i(t) [e * A / ps]
    #   sigma = (1 / (3 * V * k_B * T)) * int_0^inf <J(0) . J(t)> dt
    #   [e^2 * A^2 / ps^2 * ps] / [A^3 * eV] = [e / (V * A * ps)]
    #   1 e / (V * A * ps) = 1.602176634e-19 C / (V * 1e-10 m * 1e-12 s) = 1602.176634 S/m!
    e_over_v_ang_ps_to_s_m = 1602.176634
    kbt_ev = BOLTZ_EV * float(temp_k)

    j_t = np.sum(tv.velocities * q[None, :, None], axis=1)  # (T, 3)
    n_t = j_t.shape[0]
    m_lag = max(
        4, min(n_t // 2, max_lag_frames) if max_lag_frames is not None else (n_t // 2)
    )
    acf_j = _fft_autocorrelation_1d(j_t, max_lag=m_lag)
    lags = np.arange(m_lag, dtype=np.float64) * dt_eff

    cum_int = np.zeros(m_lag, dtype=np.float64)
    if m_lag > 1:
        cum_int[1:] = np.cumsum(0.5 * (acf_j[:-1] + acf_j[1:]) * dt_eff)
    pref_gk = e_over_v_ang_ps_to_s_m / (3.0 * vol_ang3 * kbt_ev)
    sigma_gk_t = pref_gk * cum_int
    i0 = max(1, int(0.3 * m_lag))
    i1 = max(i0 + 1, int(0.8 * m_lag))
    sigma_gk = max(0.0, float(np.mean(sigma_gk_t[i0:i1])))

    # Single-ion Nernst-Einstein conductivity: sigma_NE = (1 / (V * k_B * T)) * sum_i q_i^2 * D_i
    # Using Green-Kubo single-particle <v_i(0).v_i(t)> weighted by q_i^2 on identical lag window!
    n_fft = 1 << (2 * n_t - 1).bit_length()
    flat_v = tv.velocities.reshape(n_t, 3 * tv.n_atoms)
    fv = np.fft.rfft(flat_v, n=n_fft, axis=0)
    acf_comp = np.fft.irfft(fv * np.conj(fv), n=n_fft, axis=0)[:m_lag]
    norm = np.arange(n_t, n_t - m_lag, -1, dtype=np.float64)[:, None]
    v_self_acf = np.sum(
        (acf_comp / norm).reshape(m_lag, tv.n_atoms, 3), axis=2
    )  # (m_lag, N)
    q2_vacf = v_self_acf @ (q * q)  # (m_lag,)
    cum_ne = np.zeros(m_lag, dtype=np.float64)
    if m_lag > 1:
        cum_ne[1:] = np.cumsum(0.5 * (q2_vacf[:-1] + q2_vacf[1:]) * dt_eff)
    sigma_ne_t = pref_gk * cum_ne
    sigma_ne = max(0.0, float(np.mean(sigma_ne_t[i0:i1])))
    haven = (sigma_gk / sigma_ne) if sigma_ne > 1e-15 else 0.0

    return IonicConductivityResult(
        conductivity_gk_s_m=sigma_gk,
        conductivity_nernst_einstein_s_m=sigma_ne,
        haven_ratio=haven,
        lag_times_ps=lags,
        running_conductivity_gk_s_m=sigma_gk_t,
    )
