"""Pure Array-API Grimme DFT-D3(BJ / zero + O(E) ATM) Dispersion Frontend (`dftd3`).

Implements Grimme's environment-dependent DFT-D3 dispersion correction
(Grimme et al., J. Chem. Phys. 132, 154104 (2010); J. Comput. Chem. 32, 1456 (2011))
purely in Python Array-API operations so it AOT-compiles via GenerativeQC's
TensorIR compiler into a standalone ~0.8 MB zero-dependency CUDA `.so` bundle
composable with any MLIP:

    pot = gmd.potential("mace.model") + gmd.potential("dftd3:pbe", species=["C", "H", "O"])

Features:
  - Dynamic fractional coordination numbers CN_A (k1 = 16, smooth C^2 outer cutoff)
  - Gaussian reference interpolation W_AB(CN_A, CN_B) -> C6_AB (k3 = 4) using
    GenerativeQC's verified 86-element `d3_production.bin` table when present,
    with a self-contained built-in table for H-Xe & key transition metals
  - Becke-Johnson rational damping (`damping="bj"`, default) and zero-damping (`damping="zero"`)
  - Optional O(E) moment-contracted Axilrod-Teller-Muto 3-body term (`include_atm=True`)
  - Built-in XC functional presets: `pbe`, `pbe0`, `b3lyp`, `rpbe`, `revpbe`,
    `r2scan`, `scan`, `wb97x`, `tpss`, `bp86`
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.resources
import json
import struct
import typing
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from ...core.system import Z_TO_SYMBOL as _Z_TO_SYMBOL
from .._basis import _real_sph_harm_basis, _stack_channels
from ..ff._spline import build_pair_hermite_spline

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

_SYM_TO_Z: dict[str, int] = {sym: z for z, sym in _Z_TO_SYMBOL.items() if z <= 86}

BOHR_TO_ANG = 0.529177210903
HARTREE_TO_EV = 27.211386245988
C6_AU_TO_EV_ANG6 = HARTREE_TO_EV * (
    BOHR_TO_ANG**6
)  # ~0.59681048 eV * A^6 / (Eh * a0^6)

# Scaled D3 covalent radii (in Bohr, already multiplied by 4/3 per Grimme 2010) and
# sqrt(0.5 * sqrt(Z) * <r^4>/<r^2>) `r4r2` factors (exact values matching dftd3/dftd4)
# for standalone fallback when GenerativeQC's d3_production.bin is not on disk.
_FALLBACK_RCOV_BOHR_Z1_86: tuple[float, ...] = (
    0.806283,
    1.159032,
    3.023562,
    2.368457,
    1.940119,
    1.889726,
    1.788941,
    1.587370,
    1.612566,
    1.688155,
    3.527489,
    3.149544,
    2.847187,
    2.620420,
    2.771598,
    2.570028,
    2.494438,
    2.418849,
    4.434557,
    3.880238,
    3.351114,
    3.073954,
    3.048758,
    2.771598,
    2.696009,
    2.620420,
    2.519635,
    2.494438,
    2.544831,
    2.746402,
    2.821991,
    2.746402,
    2.897580,
    2.771598,
    2.872384,
    2.947973,
    4.762110,
    4.207790,
    3.703863,
    3.502292,
    3.325918,
    3.124347,
    2.897580,
    2.847187,
    2.847187,
    2.721206,
    2.897580,
    3.099151,
    3.225133,
    3.174740,
    3.174740,
    3.099151,
    3.325918,
    3.300722,
    5.266037,
    4.434557,
    4.081808,
    3.703863,
    3.981023,
    3.955827,
    3.930630,
    3.905434,
    3.804649,
    3.829845,
    3.804649,
    3.779452,
    3.754256,
    3.754256,
    3.729060,
    3.855041,
    3.678667,
    3.451900,
    3.300722,
    3.099151,
    2.973169,
    2.922776,
    2.796795,
    2.821991,
    2.847187,
    3.325918,
    3.275525,
    3.275525,
    3.426703,
    3.300722,
    3.477096,
    3.577881,
)

_FALLBACK_R4R2_Z1_86: tuple[float, ...] = (
    2.007349,
    1.566371,
    5.019869,
    3.853790,
    3.644466,
    3.104928,
    2.711752,
    2.593617,
    2.388252,
    2.215225,
    6.585855,
    5.462960,
    5.652167,
    4.882849,
    4.297276,
    4.041089,
    3.729323,
    3.446773,
    7.977627,
    7.076239,
    6.608441,
    6.287914,
    6.077287,
    5.546431,
    5.804912,
    5.584156,
    5.413745,
    5.284972,
    5.225928,
    5.098171,
    6.121497,
    5.540837,
    5.066969,
    4.870051,
    4.590896,
    4.311763,
    9.554617,
    8.673961,
    7.972102,
    7.434399,
    6.587119,
    6.195362,
    6.015173,
    5.816234,
    5.657104,
    5.526407,
    5.442633,
    5.582854,
    7.020819,
    6.468155,
    5.980891,
    5.816866,
    5.533218,
    5.254770,
    11.022046,
    10.156795,
    9.351678,
    9.069261,
    8.972412,
    8.900928,
    8.859848,
    8.817368,
    8.793177,
    7.899696,
    8.805884,
    8.424392,
    8.542893,
    8.475834,
    8.450909,
    8.473394,
    7.835256,
    8.207028,
    7.705591,
    7.327560,
    7.038874,
    6.689787,
    6.054500,
    5.887520,
    5.706615,
    5.784507,
    7.797807,
    7.264439,
    6.781520,
    6.678832,
    6.390243,
    6.095280,
)

# Standalone homonuclear reference (CN_ref, C6_ii_au) anchors for Z=1..86; cross-species
# C6_ij^ref synthesized via Slater-Kirkwood combination when d3_production.bin is absent.
_FALLBACK_HOMO_REFS: dict[int, tuple[tuple[float, float], ...]] = {
    1: ((0.0, 6.50), (0.99, 3.13)),
    2: ((0.0, 1.46),),
    3: ((0.0, 1387.0), (0.95, 425.0), (3.8, 195.0)),
    5: ((0.0, 99.5), (1.96, 68.2), (2.95, 51.4), (3.92, 41.2)),
    6: ((0.0, 46.6), (1.0, 37.8), (1.98, 31.2), (2.97, 25.4), (3.96, 20.1)),
    7: ((0.0, 24.2), (1.0, 20.9), (1.98, 18.1), (2.96, 15.8)),
    8: ((0.0, 15.6), (0.99, 13.9), (1.98, 12.1)),
    9: ((0.0, 9.52), (0.98, 8.65)),
    10: ((0.0, 6.38),),
    11: ((0.0, 1556.0), (0.95, 520.0), (5.5, 240.0)),
    12: ((0.0, 627.0), (1.9, 380.0), (5.6, 210.0)),
    13: ((0.0, 528.0), (2.8, 340.0), (5.8, 235.0)),
    14: ((0.0, 305.0), (1.95, 245.0), (3.92, 192.0)),
    15: ((0.0, 185.0), (2.92, 142.0), (4.85, 115.0)),
    16: ((0.0, 134.0), (1.96, 112.0), (3.9, 92.0)),
    17: ((0.0, 94.6), (0.98, 84.5)),
    18: ((0.0, 64.3),),
    19: ((0.0, 3897.0), (0.95, 1120.0)),
    20: ((0.0, 2221.0), (1.9, 1150.0)),
    22: ((0.0, 1044.0), (5.8, 520.0)),
    26: ((0.0, 482.0), (7.5, 265.0)),
    28: ((0.0, 410.0), (8.5, 225.0)),
    29: ((0.0, 385.0), (8.5, 215.0)),
    30: ((0.0, 320.0), (3.9, 225.0)),
    35: ((0.0, 162.0), (0.98, 146.0)),
    36: ((0.0, 129.6),),
    47: ((0.0, 512.0), (8.5, 315.0)),
    53: ((0.0, 385.0), (0.98, 345.0)),
    54: ((0.0, 285.9),),
    74: ((0.0, 680.0), (7.5, 420.0)),
    78: ((0.0, 540.0), (8.5, 340.0)),
    79: ((0.0, 495.0), (8.5, 318.0)),
}


@dataclass(frozen=True)
class D3FunctionalParams:
    """DFT-D3 damping parameters (`a2` in Bohr for BJ; `sr6` stored in `a1`, `sr8=1` for zero)."""

    xc: str
    damping: str  # "bj" or "zero"
    s6: float
    s8: float
    a1: float  # BJ a1 (dimensionless) or Zero s_r6
    a2: float  # BJ a2 (Bohr) or Zero alpha_6 (=14.0)
    s9: float = 0.0
    rcut: float = 9.0
    r_cn_cut: float = 7.5
    switching: bool = True


D3_PRESETS: dict[str, D3FunctionalParams] = {
    "pbe": D3FunctionalParams("pbe", "bj", s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407),
    "pbe0": D3FunctionalParams("pbe0", "bj", s6=1.0, s8=1.2177, a1=0.4145, a2=4.8593),
    "b3lyp": D3FunctionalParams("b3lyp", "bj", s6=1.0, s8=1.9889, a1=0.3981, a2=4.4211),
    "rpbe": D3FunctionalParams("rpbe", "bj", s6=1.0, s8=0.8318, a1=0.1820, a2=4.0094),
    "revpbe": D3FunctionalParams(
        "revpbe", "bj", s6=1.0, s8=2.3550, a1=0.5238, a2=3.5016
    ),
    "r2scan": D3FunctionalParams(
        "r2scan", "bj", s6=1.0, s8=0.6019, a1=0.4948, a2=5.7308
    ),
    "scan": D3FunctionalParams("scan", "bj", s6=1.0, s8=0.0, a1=0.5380, a2=5.4200),
    "wb97x": D3FunctionalParams("wb97x", "bj", s6=1.0, s8=0.2641, a1=0.0, a2=5.4959),
    "tpss": D3FunctionalParams("tpss", "bj", s6=1.0, s8=1.9435, a1=0.4535, a2=4.4752),
    "bp86": D3FunctionalParams("bp86", "bj", s6=1.0, s8=3.2822, a1=0.3946, a2=4.8516),
    "pbe_zero": D3FunctionalParams(
        "pbe", "zero", s6=1.0, s8=0.7220, a1=1.2170, a2=14.0
    ),
    "pbe0_zero": D3FunctionalParams(
        "pbe0", "zero", s6=1.0, s8=1.2177, a1=1.2870, a2=14.0
    ),
    "b3lyp_zero": D3FunctionalParams(
        "b3lyp", "zero", s6=1.0, s8=1.7030, a1=1.2610, a2=14.0
    ),
    "rpbe_zero": D3FunctionalParams(
        "rpbe", "zero", s6=1.0, s8=0.5140, a1=0.8720, a2=14.0
    ),
    "revpbe_zero": D3FunctionalParams(
        "revpbe", "zero", s6=1.0, s8=1.0100, a1=0.9230, a2=14.0
    ),
    "tpss_zero": D3FunctionalParams(
        "tpss", "zero", s6=1.0, s8=1.1050, a1=1.1660, a2=14.0
    ),
    "bp86_zero": D3FunctionalParams(
        "bp86", "zero", s6=1.0, s8=1.6830, a1=1.1390, a2=14.0
    ),
}

# Verified Grimme D3 86-element binary table container (derived from simple-dftd3, LGPL-3.0).
_D3_PRODUCTION_SHA256 = (
    "19aed2b11b39a29f6e1c9a8cb442cb78ef3772488edc0c003e7640a5b198e945"
)
_D3_BIN_MAGIC = b"VQD3BIN1"
_D3_BIN_HEADER = struct.Struct("<8s40s32s32s7I")
_D3_BIN_ELEMENT = struct.Struct("<IB")
_D3_BIN_PAIR = struct.Struct("<IBB")


def _unpack_d3_production_bytes(
    raw: bytes, z_list: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Authenticate and unpack exact 86-element Grimme D3 reference tables from ``d3_production.bin``."""
    if len(raw) < _D3_BIN_HEADER.size:
        raise ValueError("Truncated d3_production.bin header")
    magic, _rev, _tbl, _rad, ne, npair, nref, nc6, nr4, nvdw, nrad = (
        _D3_BIN_HEADER.unpack_from(raw)
    )
    if magic != _D3_BIN_MAGIC:
        raise ValueError("Unsupported d3_production.bin magic header")
    if (ne, npair, nref, nc6, nr4, nvdw, nrad) != (86, 3741, 237, 28455, 86, 3741, 86):
        raise ValueError("Unexpected d3_production.bin table dimensions")
    if hashlib.sha256(raw).hexdigest() != _D3_PRODUCTION_SHA256:
        raise ValueError("d3_production.bin SHA-256 digest mismatch")

    off = _D3_BIN_HEADER.size
    elements: list[tuple[int, int]] = []
    for _ in range(ne):
        ref_off, ref_cnt = _D3_BIN_ELEMENT.unpack_from(raw, off)
        off += _D3_BIN_ELEMENT.size
        elements.append((ref_off, ref_cnt))
    pairs: list[tuple[int, int, int]] = []
    for _ in range(npair):
        c6_off, n1, n2 = _D3_BIN_PAIR.unpack_from(raw, off)
        off += _D3_BIN_PAIR.size
        pairs.append((c6_off, n1, n2))

    def _read_f64(count: int) -> tuple[float, ...]:
        nonlocal off
        vals = struct.unpack_from(f"<{count}d", raw, off)
        off += 8 * count
        return vals

    cn_all = _read_f64(nref)
    c6_all = _read_f64(nc6)
    r4r2_all = _read_f64(nr4)
    vdw_all = _read_f64(nvdw)
    rcov_all = _read_f64(nrad)
    if off != len(raw):
        raise ValueError("d3_production.bin contains unexpected trailing bytes")

    p = len(z_list)
    counts = [int(elements[z - 1][1]) for z in z_list]
    m_max = max(counts)

    rcov_ang = np.array(
        [rcov_all[z - 1] * BOHR_TO_ANG for z in z_list], dtype=np.float64
    )
    r4r2 = np.array([r4r2_all[z - 1] for z in z_list], dtype=np.float64)
    cn_ref = np.zeros((p, m_max), dtype=np.float64)
    ref_mask = np.zeros((p, m_max), dtype=np.float64)
    for ti, z in enumerate(z_list):
        ref_off, ref_cnt = elements[z - 1]
        for m in range(ref_cnt):
            cn_ref[ti, m] = cn_all[ref_off + m]
            ref_mask[ti, m] = 1.0

    c6_ref_ev = np.zeros((p, p, m_max, m_max), dtype=np.float64)
    vdw_r0_ang = np.zeros((p, p), dtype=np.float64)
    for i, zi in enumerate(z_list):
        for j, zj in enumerate(z_list):
            hi, lo = (zi - 1, zj - 1) if zi >= zj else (zj - 1, zi - 1)
            pair_idx = hi * (hi + 1) // 2 + lo
            c6_off, ni, nj = pairs[pair_idx]
            vdw_r0_ang[i, j] = vdw_all[pair_idx] * BOHR_TO_ANG
            blk = (
                np.array(c6_all[c6_off : c6_off + ni * nj], dtype=np.float64).reshape(
                    ni, nj
                )
                * C6_AU_TO_EV_ANG6
            )
            if zi >= zj:
                c6_ref_ev[i, j, :ni, :nj] = blk
            else:
                c6_ref_ev[i, j, :nj, :ni] = blk.T

    return rcov_ang, r4r2, cn_ref, ref_mask, c6_ref_ev, vdw_r0_ang


def _try_load_gqc_d3_tables(
    z_list: list[int],
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
):
    """Load exact 86-element Grimme D3 tables from bundled ``data/d3_production.bin`` (or external checkout)."""
    # 1. Bundled exact 86-element table shipped inside generativemd wheels/sdists.
    try:
        res = importlib.resources.files("generativemd.potentials.dispersion").joinpath(
            "data/d3_production.bin"
        )
        if res.is_file():
            return _unpack_d3_production_bytes(res.read_bytes(), z_list)
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        pass

    local_bin = Path(__file__).resolve().parent / "data" / "d3_production.bin"
    if local_bin.is_file():
        return _unpack_d3_production_bytes(local_bin.read_bytes(), z_list)

    # 2. Optional external GenerativeQC checkout fallback (d3_production.bin
    #    lives alongside generativeqc_compiler.common.d3_data).
    try:
        d3_mod = importlib.import_module("generativeqc_compiler.common.d3_data")
    except ImportError:
        return None

    d3_file = getattr(d3_mod, "__file__", None)
    if d3_file is None:
        return None
    mod_root = Path(d3_file).resolve().parents[3]
    bin_path = mod_root / "data" / "parameters" / "d3_production.bin"
    if not bin_path.is_file():
        return None
    return _unpack_d3_production_bytes(bin_path.read_bytes(), z_list)


def _build_d3_species_tables(
    species: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z_list: list[int] = []
    for s in species:
        if s not in _SYM_TO_Z:
            raise ValueError(f"Element {s!r} outside DFT-D3 Z=1..86 domain")
        z_list.append(_SYM_TO_Z[s])

    exact = _try_load_gqc_d3_tables(z_list)
    if exact is not None:
        return exact

    warnings.warn(
        "Exact 86-element Grimme D3 reference table (data/d3_production.bin) was not found; "
        "falling back to approximate _FALLBACK_HOMO_REFS and empirical R0 estimates, which can "
        "differ significantly from canonical dftd3 / LAMMPS dispersion/d3 parameters.",
        RuntimeWarning,
        stacklevel=2,
    )
    # Standalone self-contained fallback tables
    p = len(z_list)
    refs_per_t: list[tuple[tuple[float, float], ...]] = []
    for z in z_list:
        if z in _FALLBACK_HOMO_REFS:
            refs_per_t.append(_FALLBACK_HOMO_REFS[z])
        else:
            r4 = _FALLBACK_R4R2_Z1_86[z - 1]
            c6_est = 4.5 * (r4**2.3)
            refs_per_t.append(((0.0, c6_est), (3.0, 0.72 * c6_est)))
    m_max = max(len(r) for r in refs_per_t)

    rcov_ang = np.array(
        [_FALLBACK_RCOV_BOHR_Z1_86[z - 1] * BOHR_TO_ANG for z in z_list],
        dtype=np.float64,
    )
    r4r2 = np.array([_FALLBACK_R4R2_Z1_86[z - 1] for z in z_list], dtype=np.float64)
    cn_ref = np.zeros((p, m_max), dtype=np.float64)
    ref_mask = np.zeros((p, m_max), dtype=np.float64)
    homo_c6 = np.zeros((p, m_max), dtype=np.float64)
    for ti, rlist in enumerate(refs_per_t):
        for m, (cn_v, c6_v) in enumerate(rlist):
            cn_ref[ti, m] = cn_v
            homo_c6[ti, m] = c6_v
            ref_mask[ti, m] = 1.0

    c6_ref_ev = np.zeros((p, p, m_max, m_max), dtype=np.float64)
    vdw_r0_ang = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            vdw_r0_ang[i, j] = 0.90 * (rcov_ang[i] + rcov_ang[j])
            for mi in range(len(refs_per_t[i])):
                for mj in range(len(refs_per_t[j])):
                    ci, cj = homo_c6[i, mi], homo_c6[j, mj]
                    qi, qj = r4r2[i], r4r2[j]
                    c6_ij_au = (2.0 * ci * cj) / max(
                        (qj / qi) * ci + (qi / qj) * cj, 1e-12
                    )
                    c6_ref_ev[i, j, mi, mj] = c6_ij_au * C6_AU_TO_EV_ANG6

    return rcov_ang, r4r2, cn_ref, ref_mask, c6_ref_ev, vdw_r0_ang


def load_d3_params(
    source: str | Path | D3FunctionalParams = "pbe",
    *,
    damping: str | None = None,
    rcut: float | None = None,
    r_cn_cut: float | None = None,
    switching: bool | None = None,
    include_atm: bool = False,
) -> D3FunctionalParams:
    if isinstance(source, D3FunctionalParams):
        base = source
        is_preset_str = False
    else:
        key = str(source).strip().lower().replace("-", "_")
        if damping is not None and f"{key}_{damping.strip().lower()}" in D3_PRESETS:
            base = D3_PRESETS[f"{key}_{damping.strip().lower()}"]
            is_preset_str = True
        elif key in D3_PRESETS:
            base = D3_PRESETS[key]
            is_preset_str = True
        elif Path(source).is_file():
            data = json.loads(Path(source).read_text(encoding="utf-8"))
            base = D3FunctionalParams(**data)
            is_preset_str = False
        else:
            raise ValueError(
                f"Unknown DFT-D3 functional preset {source!r}; available: {sorted(D3_PRESETS)}"
            )

    dmp = (damping or base.damping).strip().lower()
    if dmp not in ("bj", "zero"):
        raise ValueError(
            f"Unsupported DFT-D3 damping mode {dmp!r}; expected 'bj' or 'zero'"
        )
    if is_preset_str and dmp != base.damping:
        alt_key = f"{base.xc}_{dmp}" if dmp == "zero" else base.xc
        if alt_key in D3_PRESETS and D3_PRESETS[alt_key].damping == dmp:
            base = D3_PRESETS[alt_key]
        else:
            raise ValueError(
                f"No built-in DFT-D3({dmp}) damping parameters for functional {base.xc!r}; "
                f"pass an explicit D3FunctionalParams or JSON parameter file."
            )
    s9_val = 1.0 if include_atm and base.s9 == 0.0 else base.s9
    rc_val = float(rcut) if rcut is not None else base.rcut
    if rc_val <= 0.0:
        raise ValueError(f"DFT-D3 rcut must be positive, got {rc_val}")
    if r_cn_cut is not None:
        rcn_val = float(r_cn_cut)
        if rcn_val <= 0.0 or rcn_val > rc_val:
            raise ValueError(
                f"DFT-D3 r_cn_cut ({rcn_val}) must satisfy 0 < r_cn_cut <= rcut ({rc_val})"
            )
    else:
        rcn_val = min(base.r_cn_cut, rc_val)
    sw_val = bool(base.switching) if switching is None else bool(switching)
    return D3FunctionalParams(
        xc=base.xc,
        damping=dmp,
        s6=base.s6,
        s8=base.s8,
        a1=base.a1,
        a2=base.a2,
        s9=s9_val,
        rcut=rc_val,
        r_cn_cut=rcn_val,
        switching=sw_val,
    )


def load_and_trace_dftd3(
    source: str | Path | D3FunctionalParams = "pbe",
    *,
    species: typing.Sequence[str] | None = None,
    damping: str | None = None,
    include_atm: bool = False,
    rcut: float | None = None,
    r_cn_cut: float | None = None,
    switching: bool | None = None,
    spline_step: float = 0.005,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace Grimme DFT-D3(BJ / zero + optional O(E) ATM) into dynamic `(N, E)` TensorIR."""
    params = load_d3_params(
        source,
        damping=damping,
        rcut=rcut,
        r_cn_cut=r_cn_cut,
        switching=switching,
        include_atm=include_atm,
    )
    sp = tuple(species) if species is not None else ("C", "H", "N", "O")
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    rcov_ang, r4r2, cn_ref, ref_mask, c6_ref_ev, vdw_r0_ang = _build_d3_species_tables(
        sp
    )
    p = len(sp)
    m_max = cn_ref.shape[1]

    # Precompute pair matrices (P, P):
    # Notice rcov_ang from d3_production.bin / _FALLBACK_RCOV_BOHR_Z1_86 already incorporates Grimme's 4/3 factor!
    rcov_sum_m = (rcov_ang[:, None] + rcov_ang[None, :]).astype(np_dt)
    qq_ang2_m = (3.0 * (r4r2[:, None] * r4r2[None, :]) * (BOHR_TO_ANG**2)).astype(np_dt)

    if params.damping == "bj":
        r0_bj_m = (params.a1 * np.sqrt(qq_ang2_m) + params.a2 * BOHR_TO_ANG).astype(
            np_dt
        )
    else:
        r0_bj_m = vdw_r0_ang.astype(np_dt)

    # Flatten (P, P, M, M) -> (P, P, M*M) for indexed_select on (dst_type_e, src_type_e)
    c6_flat_t = c6_ref_ev.reshape(p, p, m_max * m_max).astype(np_dt)
    cn_ref_t = cn_ref.astype(np_dt)
    ref_mask_t = ref_mask.astype(np_dt)

    rc = float(params.rcut)
    r_on = 0.82 * rc
    inv_sw = 1.0 / max(rc - r_on, 1e-8)
    rcn = float(params.r_cn_cut)
    rcn_on = 0.80 * rcn
    inv_cnsw = 1.0 / max(rcn - rcn_on, 1e-8)

    # Pre-tabulate pure 1D radial functions [f_cn(r), k_disp(r), (k_atm(r))] into a
    # single Hermite cubic spline so CN, BJ/zero C6+C8 damping, and C^2 switching
    # collapse into one spline lookup with <1e-10 eV accuracy.
    rcov_f64 = (rcov_ang[:, None] + rcov_ang[None, :]).astype(np.float64)
    qq_f64 = (3.0 * (r4r2[:, None] * r4r2[None, :]) * (BOHR_TO_ANG**2)).astype(
        np.float64
    )
    r0_f64 = (
        (params.a1 * np.sqrt(qq_f64) + params.a2 * BOHR_TO_ANG)
        if params.damping == "bj"
        else vdw_r0_ang.astype(np.float64)
    )
    n_spl_ch = 3 if params.s9 > 0.0 else 2

    def _d3_radial_curves(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
        r_s = np.maximum(r_pts, 1e-6)
        arg_cn = 16.0 * (rcov_f64[ti, tj] / r_s - 1.0)
        f_cn_raw = 0.5 * (1.0 + np.tanh(0.5 * arg_cn))
        if params.switching:
            u_cn = np.clip((r_pts - rcn_on) * inv_cnsw, 0.0, 1.0)
            sw_cn = np.where(r_pts < rcn, 1.0 - (u_cn * u_cn) * (3.0 - 2.0 * u_cn), 0.0)
            f_cn = f_cn_raw * sw_cn
        else:
            # Keep spline smooth across r_cn_cut; exact step mask applied in energy_fn.
            sw_cn = np.ones_like(r_pts)
            f_cn = f_cn_raw

        r2 = r_s * r_s
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        r0 = r0_f64[ti, tj]
        qq = qq_f64[ti, tj]
        if params.damping == "bj":
            r0_2 = r0 * r0
            r0_6 = r0_2 * r0_2 * r0_2
            r0_8 = r0_6 * r0_2
            k_raw = -(params.s6 / (r6 + r0_6) + params.s8 * qq / (r8 + r0_8))
        else:
            u6 = np.maximum(r_s / max(params.a1 * r0, 0.2), 0.15)
            u8 = np.maximum(r_s / max(r0, 0.2), 0.15)
            fd6 = 1.0 / (1.0 + 6.0 * (u6**-14))
            fd8 = 1.0 / (1.0 + 6.0 * (u8**-16))
            k_raw = -(
                params.s6 * fd6 / np.maximum(r6, 1e-6)
                + params.s8 * qq * fd8 / np.maximum(r8, 1e-8)
            )
        if params.switching:
            u_sw = np.clip((r_pts - r_on) * inv_sw, 0.0, 1.0)
            u_sw2 = u_sw * u_sw
            sw_cut = np.where(
                r_pts < rc,
                1.0 + (u_sw2 * u_sw) * (-10.0 + u_sw * (15.0 - 6.0 * u_sw)),
                0.0,
            )
            k_disp = 0.5 * k_raw * sw_cut
        else:
            k_disp = 0.5 * k_raw
        if params.s9 > 0.0:
            k_atm = sw_cn / (r_s * r2 + r0**3 + 1.0)
            return np.stack([f_cn, k_disp, k_atm], axis=-1)
        return np.stack([f_cn, k_disp], axis=-1)

    # When switching=False, extend the Hermite spline domain slightly past `rc` so
    # `build_pair_hermite_spline`'s outer zero-clamping cannot distort y or dy right below `rc`;
    # exact step cutoffs `r < rc` and `r < rcn` are enforced via `tr.where` in `energy_fn`.
    rc_spline = rc if params.switching else rc + max(0.05, 4.0 * float(spline_step))
    rad_spl_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
        _d3_radial_curves,
        species=sp,
        rcut=rc_spline,
        n_channels=n_spl_ch,
        edge_dtype=edge_dtype,
        spline_step=float(spline_step),
        r_core=0.35,
    )
    del rcov_sum_m, qq_ang2_m, r0_bj_m

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        r_pair = (
            tr.clip(r, 0.0, rc_spline)
            + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
            + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
        )
        rad_e = tr.cubic_spline_1d(
            r_pair,
            tr.asarray(rad_spl_np, dtype=dt),
            lower=0,
            inv_step=inv_step_exact,
        )  # (E, 2 or 3): [f_cn, k_disp, (k_atm)]

        # 1. Fractional coordination number CN_A (smoothly switched or exact unswitched step)
        f_cn_e = (
            rad_e[:, 0] if params.switching else tr.where(r < rcn, rad_e[:, 0], 0.0)
        )
        cn_atom = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, f_cn_e, axis=0
        )

        # 2. Per-atom normalized Gaussian reference weights w_A in R^{M_max} (k3 = 4.0)
        cn_ref_a = tr.take(tr.asarray(cn_ref_t, dtype=dt), g.dst_type, axis=0)
        mask_a = tr.take(tr.asarray(ref_mask_t, dtype=dt), g.dst_type, axis=0)
        dcn = cn_atom[:, None] - cn_ref_a
        l_raw = mask_a * tr.exp(-4.0 * (dcn * dcn))
        w_atom = l_raw / (tr.sum(l_raw, axis=-1)[:, None] + 1e-15)

        # 3. Dynamic environment-dependent C6_AB -> 2-body energy (C6 + C8 combined in k_disp!)
        w_i = tr.take(w_atom, g.dst_idx, axis=0)  # (E, M)
        w_j = tr.take(w_atom, g.src_idx, axis=0)  # (E, M)
        w_outer = tr.reshape(
            w_i[:, :, None] * w_j[:, None, :], (g.n_edges, m_max * m_max)
        )
        c6_tbl_e = tr.indexed_select(tr.asarray(c6_flat_t, dtype=dt), pidx)
        c6_e = tr.sum(c6_tbl_e * w_outer, axis=-1)
        k_disp_e = (
            rad_e[:, 1] if params.switching else tr.where(r < rc, rad_e[:, 1], 0.0)
        )
        e_edge = c6_e * k_disp_e

        # 4. Optional O(E) ATM 3-body repulsion packed with e_edge in ONE (N, 8) scatter_add!
        if params.s9 > 0.0:
            inv_r = 1.0 / r
            ux = g.edge_vec[:, 0] * inv_r
            uy = g.edge_vec[:, 1] * inv_r
            uz = g.edge_vec[:, 2] * inv_r
            k_atm_e = (
                rad_e[:, 2] if params.switching else tr.where(r < rcn, rad_e[:, 2], 0.0)
            )
            w_atm = tr.sqrt(tr.maximum(c6_e, 0.0)) * k_atm_e
            sh2 = _real_sph_harm_basis(tr, ux, uy, uz, 2)
            z2 = _stack_channels(tr, sh2[2]) * w_atm[:, None]
            packed = tr.concat(
                [e_edge[:, None], w_atm[:, None], (w_atm * w_atm)[:, None], z2],
                axis=-1,
            )  # (E, 8)
            acc_n = tr.scatter_add(
                tr.zeros((g.n_atoms, 8), dtype=dt), g.dst_idx, packed, axis=0
            )
            atom_e = acc_n[:, 0]
            m0 = acc_n[:, 1]
            self_sq = acc_n[:, 2]
            m2 = acc_n[:, 3:8]
            e_atm = (0.12 * params.s9) * (
                0.5 * (m0 * m0 - self_sq) - 0.25 * (tr.sum(m2 * m2, axis=-1) - self_sq)
            )
            atom_e = atom_e + e_atm
        else:
            atom_e = tr.scatter_add(
                tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_edge, axis=0
            )

        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rc,
        species=sp,
        architecture=f"dispersion-dftd3-{params.damping}",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
