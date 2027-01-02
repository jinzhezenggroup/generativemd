"""DMFF-Inspired Differentiable & Polarizable Physical Force-Field Suite (`generativemd.dmff`).

Implements traditional and differentiable physical force-field methods inspired by DMFF / OpenMM:
  1. `load_dmff_xml`: OpenMM / DMFF `<ForceField>` XML loader supporting `<AtomTypes>`,
     `<HarmonicBondForce>`, `<HarmonicAngleForce>`, `<PeriodicTorsionForce>`, `<NonbondedForce>`,
     `<LennardJonesForce>` with `<NBFixPair>` pair-specific overrides, and `<VirtualSite>`
     (2-body colinear, 3-body unit-bisector, and 3-body linear TIP4P sites).
  2. `solve_qeq`: Differentiable Charge Equilibration (QEq / EEQ) solver supporting BOTH
     Constant-Total-Charge (`Constant-Q`) and Constant-Potential Electrode (`Siepmann-Sprik CONP`)
     boundary conditions with exact Hellmann-Feynman conservative forces.
  3. `eval_thole_polarizable`: ADMP / AMOEBA Thole-damped self-consistent induced-dipole
     polarizable electrostatics with exact variational conservative forces (including 3rd-order
     Thole screening tensor derivatives).
  4. `ForceFieldOptimizer` / `fit_forcefield_parameters`: Differentiable force-field parameter
     fitting against reference QM/DFT energies and atomic forces.
"""

from __future__ import annotations

import importlib
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.system import (
    COMB_RULE_LORENTZ_BERTHELOT,
    KJ_MOL_TO_EV,
    VSITE_BISECTOR,
    VSITE_COLINEAR,
    VSITE_LINEAR3,
    System,
    Topology,
    _build_graph_exclusions,
    element_mass,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

COULOMB_EV_ANG = 14.39964547842567
TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_VSITE_KINDS: dict[str, tuple[int, tuple[str, ...]]] = {
    "colinear": (VSITE_COLINEAR, ("distance",)),
    "1": (VSITE_COLINEAR, ("distance",)),
    "bisector": (VSITE_BISECTOR, ("distance",)),
    "2": (VSITE_BISECTOR, ("distance",)),
    "linear3": (VSITE_LINEAR3, ("w1", "w2")),
    "average3": (VSITE_LINEAR3, ("w1", "w2")),
    "tip4p": (VSITE_LINEAR3, ("w1", "w2")),
    "3": (VSITE_LINEAR3, ("w1", "w2")),
}


def _mic_vectors(
    positions: np.ndarray,
    box: np.ndarray | Sequence[float] | None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
) -> np.ndarray:
    """Return pairwise minimum-image displacement matrix `d[i, j] = r_j - r_i` of shape `(N, N, 3)`."""
    pos = np.asarray(positions, dtype=np.float64)
    d = pos[None, :, :] - pos[:, None, :]
    if box is not None:
        bx = np.asarray(box, dtype=np.float64).reshape(3)
        for a in range(3):
            if pbc[a] and bx[a] > 0.0:
                d[:, :, a] -= bx[a] * np.round(d[:, :, a] / bx[a])
    return d


def _to_arr(rows: Sequence[Any], cols: int, dtype: Any) -> np.ndarray:
    return (
        np.array(rows, dtype=dtype)
        if rows
        else np.zeros((0, cols) if cols > 0 else 0, dtype=dtype)
    )


# ============================================================================
# 1. OpenMM / DMFF `<ForceField>` XML Loader (with NBFix & Virtual Sites)
# ============================================================================
def load_dmff_xml(
    xml_source: str | Path,
    *,
    symbols: Sequence[str],
    positions: np.ndarray,
    box: Sequence[float] | np.ndarray,
    atom_types: Sequence[str] | None = None,
    bonds: Sequence[tuple[int, int]] | None = None,
    vsites: Sequence[dict[str, Any]] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    nb_rcut_ang: float = 10.0,
    coul_method: str = "pme",
    pme_grid_spacing: float = 1.0,
    disp_lrc: bool = False,
    constraints: str = "none",
) -> System:
    """Load an OpenMM / DMFF `<ForceField>` XML file or XML string into a `gmd.System`."""
    src_str = str(xml_source)
    root = (
        ET.fromstring(src_str)
        if "<ForceField" in src_str
        else ET.parse(Path(xml_source)).getroot()
    )

    # 1. Parse <AtomTypes>
    type_to_class: dict[str, str] = {}
    type_to_mass: dict[str, float] = {}
    type_to_elem: dict[str, str] = {}
    for at in root.findall("./AtomTypes/Type"):
        tname = at.attrib["name"]
        type_to_class[tname] = at.attrib.get("class", tname)
        if "element" in at.attrib:
            type_to_elem[tname] = at.attrib["element"]
        if "mass" in at.attrib:
            type_to_mass[tname] = float(at.attrib["mass"])

    syms = [str(s) for s in symbols]
    n_atoms = len(syms)
    atypes = [str(t) for t in atom_types] if atom_types is not None else list(syms)
    if len(atypes) != n_atoms:
        raise ValueError("`atom_types` length must match `symbols`")
    aclasses = [type_to_class.get(t, t) for t in atypes]
    masses = np.array(
        [
            type_to_mass.get(
                atypes[i], element_mass(type_to_elem.get(atypes[i], syms[i]))
            )
            for i in range(n_atoms)
        ],
        dtype=np.float64,
    )

    def _match(st: str, sc: str, idx: int) -> bool:
        return atypes[idx] == st if st else (aclasses[idx] == sc if sc else True)

    def _match_seq(
        attrib: dict[str, str], idxs: Sequence[int], *, sym: bool = False
    ) -> bool:
        def _ok(seq: Sequence[int]) -> bool:
            return all(
                _match(attrib.get(f"type{m}", ""), attrib.get(f"class{m}", ""), idx)
                for m, idx in enumerate(seq, 1)
            )

        return _ok(idxs) or (sym and _ok(idxs[::-1]))

    # 2. Bonds, Angles, Periodic Torsions, CMAP
    bond_list = [(int(i), int(j)) for i, j in (bonds or ())]
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bond_list:
        adj[i].append(j)
        adj[j].append(i)

    def _iter_torsions() -> Iterator[tuple[int, int, int, int]]:
        for j, k in bond_list:
            for i in adj[j]:
                if i != k:
                    for l_at in adj[k]:
                        if l_at not in (j, i):
                            yield i, j, k, l_at

    bond_a: list[tuple[int, int]] = []
    bond_p: list[tuple[float, float]] = []
    if (hb := root.find("./HarmonicBondForce")) is not None and bond_list:
        bdefs = hb.findall("./Bond")
        for i, j in bond_list:
            for bd in bdefs:
                if _match_seq(bd.attrib, (i, j), sym=True):
                    bond_a.append((i, j))
                    bond_p.append(
                        (
                            float(bd.attrib["k"]) * KJ_MOL_TO_EV / 100.0,
                            float(bd.attrib["length"]) * 10.0,
                        )
                    )
                    break

    ang_a: list[tuple[int, int, int]] = []
    ang_p: list[tuple[float, float]] = []
    if (ha := root.find("./HarmonicAngleForce")) is not None and bond_list:
        adefs = ha.findall("./Angle")
        for j in range(n_atoms):
            nbrs = sorted(adj[j])
            for a_i, i in enumerate(nbrs):
                for k in nbrs[a_i + 1 :]:
                    for ad in adefs:
                        if _match_seq(ad.attrib, (i, j, k), sym=True):
                            ang_a.append((i, j, k))
                            ang_p.append(
                                (
                                    float(ad.attrib["k"]) * KJ_MOL_TO_EV,
                                    float(ad.attrib["angle"]),
                                )
                            )
                            break

    dih_a: list[tuple[int, int, int, int]] = []
    dih_p: list[tuple[float, float, float]] = []
    if (pt := root.find("./PeriodicTorsionForce")) is not None and bond_list:
        pdefs = pt.findall("./Proper")
        for i, j, k, l_at in _iter_torsions():
            for pd in pdefs:
                if _match_seq(pd.attrib, (i, j, k, l_at), sym=True):
                    for term in range(1, 7):
                        if f"k{term}" not in pd.attrib:
                            break
                        kv = float(pd.attrib[f"k{term}"]) * KJ_MOL_TO_EV
                        if abs(kv) > 0.0:
                            dih_a.append((i, j, k, l_at))
                            dih_p.append(
                                (
                                    kv,
                                    float(pd.attrib[f"periodicity{term}"]),
                                    float(pd.attrib[f"phase{term}"]),
                                )
                            )
                    break

    cmap_tabs: list[np.ndarray] = []
    cmap_a: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    if (cm := root.find("./CMAPTorsionForce")) is not None and bond_list:
        for mp in cm.findall("./Map"):
            vals = [float(v) * KJ_MOL_TO_EV for v in (mp.text or "").split()]
            if vals:
                dim = round(math.sqrt(len(vals)))
                if dim * dim != len(vals):
                    raise ValueError(
                        f"<CMAPTorsionForce><Map> length {len(vals)} is not square"
                    )
                cmap_tabs.append(np.array(vals, dtype=np.float64).reshape(dim, dim))
        tdefs = cm.findall("./Torsion")
        if cmap_tabs and tdefs:
            for i, j, k, l_at in _iter_torsions():
                for m_at in adj[l_at]:
                    if m_at in (k, j, i):
                        continue
                    for td in tdefs:
                        if _match_seq(td.attrib, (i, j, k, l_at, m_at)):
                            cmap_a.append(
                                (i, j, k, l_at, j, k, l_at, m_at, int(td.attrib["map"]))
                            )
                            break

    # 3. NonbondedForce + LennardJonesForce (<NBFixPair>)
    charges, sigma, epsilon = (np.zeros(n_atoms, dtype=np.float64) for _ in range(3))
    coul14, lj14, enable_nb = 0.8333333333333334, 0.5, False

    def _apply_atoms(node: ET.Element, *, with_charge: bool) -> None:
        for nd in node.findall("./Atom"):
            st, sc = nd.attrib.get("type", ""), nd.attrib.get("class", "")
            for idx in range(n_atoms):
                if _match(st, sc, idx):
                    if with_charge and "charge" in nd.attrib:
                        charges[idx] = float(nd.attrib["charge"])
                    if "sigma" in nd.attrib:
                        sigma[idx] = float(nd.attrib["sigma"]) * 10.0
                    if "epsilon" in nd.attrib:
                        epsilon[idx] = float(nd.attrib["epsilon"]) * KJ_MOL_TO_EV

    if (nb := root.find("./NonbondedForce")) is not None:
        enable_nb = True
        coul14 = float(nb.attrib.get("coulomb14scale", str(coul14)))
        lj14 = float(nb.attrib.get("lj14scale", str(lj14)))
        _apply_atoms(nb, with_charge=True)

    unique_types = sorted(set(atypes))
    t_to_id = {t: idx for idx, t in enumerate(unique_types)}
    atom_lj_types = np.zeros(0, dtype=np.int32)
    lj_sig_tab = np.zeros((0, 0), dtype=np.float64)
    lj_eps_tab = np.zeros((0, 0), dtype=np.float64)

    if (lj := root.find("./LennardJonesForce")) is not None:
        enable_nb = True
        lj14 = float(lj.attrib.get("lj14scale", str(lj14)))
        _apply_atoms(lj, with_charge=False)
        if nbfix := lj.findall("./NBFixPair"):
            nt = len(unique_types)
            atom_lj_types = np.array([t_to_id[t] for t in atypes], dtype=np.int32)
            t_sig, t_eps = (
                np.zeros(nt, dtype=np.float64),
                np.zeros(nt, dtype=np.float64),
            )
            for idx, t in enumerate(atypes):
                t_sig[t_to_id[t]], t_eps[t_to_id[t]] = sigma[idx], epsilon[idx]
            lj_sig_tab = 0.5 * (t_sig[:, None] + t_sig[None, :])
            lj_eps_tab = np.sqrt(t_eps[:, None] * t_eps[None, :])
            for nbf in nbfix:
                t1 = nbf.attrib.get("type1") or nbf.attrib.get("class1", "")
                t2 = nbf.attrib.get("type2") or nbf.attrib.get("class2", "")
                s_ov, e_ov = (
                    float(nbf.attrib["sigma"]) * 10.0,
                    float(nbf.attrib["epsilon"]) * KJ_MOL_TO_EV,
                )
                ids1 = [
                    t_to_id[t]
                    for t in unique_types
                    if t == t1 or type_to_class.get(t, t) == t1
                ]
                ids2 = [
                    t_to_id[t]
                    for t in unique_types
                    if t == t2 or type_to_class.get(t, t) == t2
                ]
                for i1 in ids1:
                    for i2 in ids2:
                        lj_sig_tab[i1, i2] = lj_sig_tab[i2, i1] = s_ov
                        lj_eps_tab[i1, i2] = lj_eps_tab[i2, i1] = e_ov

    # 4. Exclusions, 1-4 scaled pairs, and Virtual Sites
    excl_set: set[tuple[int, int]] = set()
    p14_map: dict[tuple[int, int], tuple[float, float]] = {}
    if bond_list:
        _build_graph_exclusions(
            0, n_atoms, 3, True, lj14, coul14, bond_list, excl_set, p14_map
        )

    vs_t: list[int] = []
    vs_a: list[tuple[int, int, int, int]] = []
    vs_p: list[tuple[float, float]] = []
    for vs in vsites or ():
        kind, iv, parents = (
            str(vs["type"]).lower(),
            int(vs["site"]),
            [int(x) for x in vs["parents"]],
        )
        if kind not in _VSITE_KINDS:
            raise ValueError(f"Unsupported virtual-site type: {kind!r}")
        masses[iv] = 0.0
        code, pkeys = _VSITE_KINDS[kind]
        vs_t.append(code)
        vs_a.append((iv, parents[0], parents[1], parents[2] if len(parents) > 2 else 0))
        vs_p.append(
            (float(vs[pkeys[0]]), float(vs[pkeys[1]]) if len(pkeys) > 1 else 0.0)
        )
        for p_idx in parents:
            pair = (min(iv, p_idx), max(iv, p_idx))
            excl_set.add(pair)
            p14_map.pop(pair, None)

    p14_keys = sorted(p14_map)
    topo = Topology(
        bond_atoms=_to_arr(bond_a, 2, np.int32),
        bond_params=_to_arr(bond_p, 2, np.float64),
        angle_atoms=_to_arr(ang_a, 3, np.int32),
        angle_params=_to_arr(ang_p, 2, np.float64),
        dihedral_atoms=_to_arr(dih_a, 4, np.int32),
        dihedral_params=_to_arr(dih_p, 3, np.float64),
        enable_nonbonded=enable_nb,
        nb_rcut_ang=float(nb_rcut_ang),
        coul_method=coul_method,
        pme_grid_spacing=float(pme_grid_spacing),
        disp_lrc=bool(disp_lrc),
        comb_rule=COMB_RULE_LORENTZ_BERTHELOT,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=_to_arr(sorted(excl_set), 2, np.int32),
        pairs14_atoms=_to_arr(p14_keys, 2, np.int32),
        pairs14_scales=_to_arr([p14_map[k] for k in p14_keys], 2, np.float64),
        atom_lj_types=atom_lj_types,
        lj_sigma_table=lj_sig_tab,
        lj_epsilon_table=lj_eps_tab,
        vsite_types=_to_arr(vs_t, 0, np.int32),
        vsite_atoms=_to_arr(vs_a, 4, np.int32),
        vsite_params=_to_arr(vs_p, 2, np.float64),
        cmap_atoms=_to_arr(cmap_a, 9, np.int32),
        cmap_tables=np.stack(cmap_tabs, axis=0)
        if cmap_tabs
        else np.zeros((0, 0, 0), dtype=np.float64),
    )
    sys = System(
        syms,
        np.asarray(positions, dtype=np.float64),
        np.asarray(box, dtype=np.float64),
        pbc=pbc,
        masses=masses,
        topology=topo,
    )
    if constraints and constraints.strip().lower() not in ("none", "false"):
        sys.apply_constraints(constraints)
    return sys


# ============================================================================
# 2. Differentiable QEq / EEQ & Constant-Potential Electrode Solver
# ============================================================================
@dataclass(frozen=True)
class QEqResult:
    """Equilibrated atomic charges, variational electrostatic energy, and conservative forces."""

    charges: np.ndarray  # (N,) equilibrated atomic partial charges [e]
    chemical_potential_ev: (
        float  # Global chemical potential mu [eV/e] (0 in pure CONP mode)
    )
    energy_ev: float  # Variational QEq electrostatic + electrode energy [eV]
    forces_ev_ang: np.ndarray  # (N, 3) exact analytical Hellmann-Feynman forces [eV/A]


def solve_qeq(
    positions: np.ndarray,
    chi_ev: Sequence[float] | np.ndarray,
    eta_ev: Sequence[float] | np.ndarray,
    gaussian_radii_ang: Sequence[float] | np.ndarray | None = None,
    *,
    box: Sequence[float] | np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    total_charge: float = 0.0,
    electrode_mask: Sequence[bool] | np.ndarray | None = None,
    electrode_potential_v: Sequence[float] | np.ndarray | float | None = None,
) -> QEqResult:
    """Solve Charge Equilibration (QEq / EEQ) in Constant-Q or Constant-Potential Electrode mode."""
    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    chi = np.asarray(chi_ev, dtype=np.float64).reshape(n)
    eta = np.asarray(eta_ev, dtype=np.float64).reshape(n)
    rad = (
        np.full(n, 0.80)
        if gaussian_radii_ang is None
        else np.asarray(gaussian_radii_ang, dtype=np.float64).reshape(n)
    )

    gamma = 1.0 / np.sqrt(2.0 * (rad[:, None] ** 2 + rad[None, :] ** 2))
    d_mat = _mic_vectors(pos, box, pbc)
    r_mat = np.linalg.norm(d_mat, axis=-1)

    erf_fn: Callable[[np.ndarray], np.ndarray]
    try:
        erf_fn = importlib.import_module("scipy.special").erf
    except ImportError:
        erf_fn = np.vectorize(math.erf, otypes=[np.float64])

    off = ~np.eye(n, dtype=bool)
    r_safe = np.where(off & (r_mat > 1e-10), r_mat, 1.0)
    gr = gamma * r_safe
    erf_gr = erf_fn(gr)
    j_mat = np.where(
        off,
        np.where(
            r_mat > 1e-10,
            COULOMB_EV_ANG * erf_gr / r_safe,
            COULOMB_EV_ANG * TWO_OVER_SQRT_PI * gamma,
        ),
        eta[:, None],
    )

    phi_ext = (
        np.broadcast_to(
            np.asarray(electrode_potential_v, dtype=np.float64), (n,)
        ).copy()
        if electrode_potential_v is not None
        else np.zeros(n, dtype=np.float64)
    )
    rhs_eff = -(chi - phi_ext)
    emask = (
        np.asarray(electrode_mask, dtype=bool).reshape(n)
        if electrode_mask is not None
        else None
    )

    if emask is not None and np.all(emask):
        q_opt, mu = np.linalg.solve(j_mat, rhs_eff), 0.0
    else:
        c_vec = (
            (~emask).astype(np.float64)
            if emask is not None
            else np.ones(n, dtype=np.float64)
        )
        kkt = np.zeros((n + 1, n + 1), dtype=np.float64)
        kkt[:n, :n] = j_mat
        kkt[:n, n] = kkt[n, :n] = c_vec
        sol = np.linalg.solve(kkt, np.append(rhs_eff, float(total_charge)))
        q_opt, mu = sol[:n], float(sol[n])

    energy = float(np.dot(chi - phi_ext, q_opt) + 0.5 * q_opt @ (j_mat @ q_opt))
    dj_r = np.where(
        off & (r_mat > 1e-10),
        COULOMB_EV_ANG
        * (TWO_OVER_SQRT_PI * gamma * r_safe * np.exp(-(gr * gr)) - erf_gr)
        / (r_safe**3),
        0.0,
    )
    forces = np.sum(
        ((q_opt[:, None] * q_opt[None, :]) * dj_r)[:, :, None] * d_mat, axis=1
    )
    return QEqResult(q_opt, mu, energy, forces)


# ============================================================================
# 3. ADMP / AMOEBA Thole-Damped Induced-Dipole Polarizable Electrostatics
# ============================================================================
@dataclass(frozen=True)
class TholePolarizableResult:
    """Self-consistent induced dipoles, permanent+polarization energy, and analytical forces."""

    induced_dipoles_e_ang: np.ndarray  # (N, 3) converged induced dipoles [e * Angstrom]
    perm_energy_ev: float  # Permanent charge-charge electrostatic energy [eV]
    pol_energy_ev: float  # Polarization induction energy -0.5 * mu . E0 [eV]
    total_energy_ev: float  # perm_energy_ev + pol_energy_ev [eV]
    forces_ev_ang: np.ndarray  # (N, 3) exact variational conservative forces [eV/A]


def eval_thole_polarizable(
    positions: np.ndarray,
    charges: Sequence[float] | np.ndarray,
    polarizabilities_ang3: Sequence[float] | np.ndarray,
    *,
    thole_a: float = 0.39,
    box: Sequence[float] | np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    excl_pairs: Sequence[tuple[int, int]] | np.ndarray | None = None,
) -> TholePolarizableResult:
    """Evaluate ADMP / AMOEBA Thole-damped self-consistent induced dipoles and exact forces."""
    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    q = np.asarray(charges, dtype=np.float64).reshape(n)
    alpha = np.asarray(polarizabilities_ang3, dtype=np.float64).reshape(n)
    excl = (
        {
            (min(int(i), int(j)), max(int(i), int(j)))
            for i, j in np.asarray(excl_pairs, dtype=np.int32).reshape(-1, 2)
            if i != j
        }
        if excl_pairs is not None
        else set()
    )
    d_mat = _mic_vectors(pos, box, pbc)

    pol_idx = [i for i in range(n) if alpha[i] > 1e-12]
    g2p = {ia: loc for loc, ia in enumerate(pol_idx)}
    e0 = np.zeros((n, 3), dtype=np.float64)
    t_mat = np.zeros((3 * len(pol_idx), 3 * len(pol_idx)), dtype=np.float64)
    for loc, ia in enumerate(pol_idx):
        t_mat[3 * loc : 3 * loc + 3, 3 * loc : 3 * loc + 3] = (
            COULOMB_EV_ANG / alpha[ia]
        ) * np.eye(3)

    u_perm = 0.0
    pairs: list[
        tuple[int, int, np.ndarray, float, float, float, float, float, float]
    ] = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in excl:
                continue
            d_vec = d_mat[i, j]
            r = math.sqrt(max(float(np.dot(d_vec, d_vec)), 1e-24))
            u_perm += COULOMB_EV_ANG * q[i] * q[j] / r
            aa = alpha[i] * alpha[j]
            if aa > 1e-24:
                s = thole_a * ((r / (aa ** (1.0 / 6.0))) ** 3)
                es = math.exp(-min(s, 700.0))
                fe, ft = 1.0 - es, 1.0 - (1.0 + s) * es
            else:
                s = es = 0.0
                fe = ft = 1.0
            b1, b2 = fe / (r**3), 3.0 * ft / (r**5)
            pairs.append((i, j, d_vec, r, s, es, ft, b1, b2))
            e0[i] -= COULOMB_EV_ANG * q[j] * b1 * d_vec
            e0[j] += COULOMB_EV_ANG * q[i] * b1 * d_vec
            if i in g2p and j in g2p:
                li, lj = g2p[i], g2p[j]
                t_ij = COULOMB_EV_ANG * (b1 * np.eye(3) - b2 * np.outer(d_vec, d_vec))
                t_mat[3 * li : 3 * li + 3, 3 * lj : 3 * lj + 3] = t_ij
                t_mat[3 * lj : 3 * lj + 3, 3 * li : 3 * li + 3] = t_ij

    mu = np.zeros((n, 3), dtype=np.float64)
    if pol_idx:
        mu_pol = np.linalg.solve(
            t_mat, np.concatenate([e0[ia] for ia in pol_idx])
        ).reshape(len(pol_idx), 3)
        mu[pol_idx] = mu_pol
    u_pol = -0.5 * float(np.sum(mu * e0))

    forces = np.zeros((n, 3), dtype=np.float64)
    for i, j, d_vec, r, s, es, ft, b1, b2 in pairs:
        b1p_r, b2p_r = -b2, (9.0 * s * s * es - 15.0 * ft) / (r**7)
        p_vec = COULOMB_EV_ANG * (q[j] * mu[i] - q[i] * mu[j])
        g_d = (
            -COULOMB_EV_ANG * q[i] * q[j] * d_vec / (r**3)
            + b1 * p_vec
            + float(np.dot(p_vec, d_vec)) * b1p_r * d_vec
        )
        if i in g2p and j in g2p:
            mui, muj = mu[i], mu[j]
            mi_d, mj_d = float(np.dot(mui, d_vec)), float(np.dot(muj, d_vec))
            g_d = g_d + COULOMB_EV_ANG * (
                float(np.dot(mui, muj)) * b1p_r * d_vec
                - b2 * (mj_d * mui + mi_d * muj)
                - (mi_d * mj_d) * b2p_r * d_vec
            )
        forces[j] -= g_d
        forces[i] += g_d

    return TholePolarizableResult(mu, u_perm, u_pol, u_perm + u_pol, forces)


# ============================================================================
# 4. Differentiable Force-Field Parameter Optimizer (DMFF-Style Energy+Force Fit)
# ============================================================================
@dataclass(frozen=True)
class ForceFieldFitResult:
    """Result of differentiable force-field parameter optimization against reference QM frames."""

    initial_params: np.ndarray
    optimized_params: np.ndarray
    initial_loss: float
    final_loss: float
    energy_rmse_ev: float
    force_rmse_ev_ang: float
    iterations: int
    converged: bool


class ForceFieldOptimizer:
    """Differentiable force-field parameter optimizer minimizing weighted Energy + Force MSE."""

    def __init__(
        self,
        evaluator_fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]],
        *,
        weight_energy: float = 1.0,
        weight_forces: float = 1.0,
        bounds: Sequence[tuple[float, float]] | None = None,
        fd_eps: float = 1e-6,
    ) -> None:
        self.evaluator_fn = evaluator_fn
        self.weight_energy, self.weight_forces, self.fd_eps = (
            float(weight_energy),
            float(weight_forces),
            float(fd_eps),
        )
        self.bounds = list(bounds) if bounds is not None else None

    def _clip(self, theta: np.ndarray) -> np.ndarray:
        if self.bounds is None:
            return theta.copy()
        b = np.asarray(self.bounds, dtype=np.float64)
        return np.clip(theta, b[:, 0], b[:, 1])

    def residual_vector(
        self,
        theta: np.ndarray,
        positions_list: Sequence[np.ndarray],
        ref_energies_ev: Sequence[float],
        ref_forces_list: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, float, float]:
        n_f = len(positions_list)
        we = math.sqrt(self.weight_energy / max(1, n_f))
        chunks: list[np.ndarray] = []
        e_sq = f_sq = 0.0
        f_cnt = 0
        for pos, e_ref, f_ref in zip(
            positions_list, ref_energies_ev, ref_forces_list, strict=True
        ):
            e_p, f_p = self.evaluator_fn(theta, pos)
            de, df = (
                e_p - float(e_ref),
                (f_p - np.asarray(f_ref, dtype=np.float64)).reshape(-1),
            )
            wf = math.sqrt(self.weight_forces / max(1, df.size * n_f))
            chunks.extend((np.array([we * de]), wf * df))
            e_sq += de * de
            f_sq += float(np.dot(df, df))
            f_cnt += df.size
        return (
            np.concatenate(chunks),
            math.sqrt(e_sq / max(1, n_f)),
            math.sqrt(f_sq / max(1, f_cnt)),
        )

    def fit(
        self,
        initial_params: Sequence[float] | np.ndarray,
        positions_list: Sequence[np.ndarray],
        ref_energies_ev: Sequence[float],
        ref_forces_list: Sequence[np.ndarray],
        *,
        max_iter: int = 80,
        tol: float = 1e-10,
    ) -> ForceFieldFitResult:
        """Fit force-field parameters via damped Levenberg-Marquardt Gauss-Newton."""
        theta0 = self._clip(np.asarray(initial_params, dtype=np.float64).reshape(-1))
        theta = theta0.copy()
        r_vec, e_rmse, f_rmse = self.residual_vector(
            theta, positions_list, ref_energies_ev, ref_forces_list
        )
        init_loss = cur_loss = 0.5 * float(np.dot(r_vec, r_vec))
        lam, converged, it_done = 1e-3, False, 0

        for it in range(1, max_iter + 1):
            it_done = it
            jac = np.empty((r_vec.size, theta.size), dtype=np.float64)
            for k in range(theta.size):
                h = self.fd_eps * max(1.0, abs(theta[k]))
                tp, tm = theta.copy(), theta.copy()
                tp[k] += h
                tm[k] -= h
                rp, _, _ = self.residual_vector(
                    tp, positions_list, ref_energies_ev, ref_forces_list
                )
                rm, _, _ = self.residual_vector(
                    tm, positions_list, ref_energies_ev, ref_forces_list
                )
                jac[:, k] = (rp - rm) / (2.0 * h)

            grad = jac.T @ r_vec
            if float(np.linalg.norm(grad, ord=np.inf)) <= tol:
                converged = True
                break

            jtj = jac.T @ jac
            diag = np.maximum(np.diag(jtj), 1e-8)
            accepted = False
            for _ in range(10):
                step = -np.linalg.solve(jtj + lam * np.diag(diag), grad)
                cand = self._clip(theta + step)
                rc, ec, fc = self.residual_vector(
                    cand, positions_list, ref_energies_ev, ref_forces_list
                )
                lc = 0.5 * float(np.dot(rc, rc))
                if lc < cur_loss:
                    rel = abs(cur_loss - lc) / max(1.0, cur_loss)
                    theta, r_vec, e_rmse, f_rmse, cur_loss = cand, rc, ec, fc, lc
                    lam, accepted = max(lam * 0.3, 1e-9), True
                    converged = rel <= tol or float(np.linalg.norm(step)) <= tol
                    break
                lam *= 5.0
            if converged or not accepted:
                break

        return ForceFieldFitResult(
            theta0, theta, init_loss, cur_loss, e_rmse, f_rmse, it_done, converged
        )
