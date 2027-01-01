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

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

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
    from collections.abc import Callable, Sequence

COULOMB_EV_ANG = 14.39964547842567
TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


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
    vsites: Sequence[dict[str, object]] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    nb_rcut_ang: float = 10.0,
    coul_method: str = "pme",
    pme_grid_spacing: float = 1.0,
    disp_lrc: bool = False,
    constraints: str = "none",
) -> System:
    """Load an OpenMM / DMFF `<ForceField>` XML file or XML string into a `gmd.System`."""
    src_str = str(xml_source)
    if "<ForceField" in src_str:
        root = ET.fromstring(src_str)
    else:
        root = ET.parse(Path(xml_source)).getroot()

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

    def _matches(spec_type: str, spec_class: str, idx: int) -> bool:
        if spec_type:
            return atypes[idx] == spec_type
        if spec_class:
            return aclasses[idx] == spec_class
        return True

    # 2. Bonds, Angles, Periodic Torsions
    bond_list = [(int(i), int(j)) for i, j in (bonds or ())]
    bond_atoms_out: list[tuple[int, int]] = []
    bond_params_out: list[tuple[float, float]] = []
    hb_node = root.find("./HarmonicBondForce")
    if hb_node is not None and bond_list:
        bdefs = hb_node.findall("./Bond")
        for i, j in bond_list:
            for bd in bdefs:
                t1, t2 = bd.attrib.get("type1", ""), bd.attrib.get("type2", "")
                c1, c2 = bd.attrib.get("class1", ""), bd.attrib.get("class2", "")
                if (_matches(t1, c1, i) and _matches(t2, c2, j)) or (
                    _matches(t1, c1, j) and _matches(t2, c2, i)
                ):
                    r0_ang = float(bd.attrib["length"]) * 10.0  # nm -> Angstrom
                    k_ev_ang2 = (
                        float(bd.attrib["k"]) * KJ_MOL_TO_EV / 100.0
                    )  # kJ/(mol*nm^2) -> eV/A^2
                    bond_atoms_out.append((i, j))
                    bond_params_out.append((k_ev_ang2, r0_ang))
                    break

    # Build adjacency graph for angles, torsions, and exclusions
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bond_list:
        adj[i].append(j)
        adj[j].append(i)

    angle_atoms_out: list[tuple[int, int, int]] = []
    angle_params_out: list[tuple[float, float]] = []
    ha_node = root.find("./HarmonicAngleForce")
    if ha_node is not None and bond_list:
        adefs = ha_node.findall("./Angle")
        for j in range(n_atoms):
            nbrs = sorted(adj[j])
            for a_idx in range(len(nbrs)):
                for b_idx in range(a_idx + 1, len(nbrs)):
                    i, k = nbrs[a_idx], nbrs[b_idx]
                    for ad in adefs:
                        t1, t2, t3 = (
                            ad.attrib.get("type1", ""),
                            ad.attrib.get("type2", ""),
                            ad.attrib.get("type3", ""),
                        )
                        c1, c2, c3 = (
                            ad.attrib.get("class1", ""),
                            ad.attrib.get("class2", ""),
                            ad.attrib.get("class3", ""),
                        )
                        if _matches(t2, c2, j) and (
                            (_matches(t1, c1, i) and _matches(t3, c3, k))
                            or (_matches(t1, c1, k) and _matches(t3, c3, i))
                        ):
                            th0 = float(ad.attrib["angle"])
                            k_th = float(ad.attrib["k"]) * KJ_MOL_TO_EV
                            angle_atoms_out.append((i, j, k))
                            angle_params_out.append((k_th, th0))
                            break

    dih_atoms_out: list[tuple[int, int, int, int]] = []
    dih_params_out: list[tuple[float, float, float]] = []
    pt_node = root.find("./PeriodicTorsionForce")
    if pt_node is not None and bond_list:
        pdefs = pt_node.findall("./Proper")
        for j, k in bond_list:
            for i in adj[j]:
                if i == k:
                    continue
                for l_at in adj[k]:
                    if l_at in (j, i):
                        continue
                    for pd in pdefs:
                        t1, t2, t3, t4 = (
                            pd.attrib.get(f"type{m}", "") for m in range(1, 5)
                        )
                        c1, c2, c3, c4 = (
                            pd.attrib.get(f"class{m}", "") for m in range(1, 5)
                        )
                        fwd = (
                            _matches(t1, c1, i)
                            and _matches(t2, c2, j)
                            and _matches(t3, c3, k)
                            and _matches(t4, c4, l_at)
                        )
                        rev = (
                            _matches(t1, c1, l_at)
                            and _matches(t2, c2, k)
                            and _matches(t3, c3, j)
                            and _matches(t4, c4, i)
                        )
                        if fwd or rev:
                            for term in range(1, 7):
                                if f"k{term}" not in pd.attrib:
                                    break
                                kv = float(pd.attrib[f"k{term}"]) * KJ_MOL_TO_EV
                                per = float(pd.attrib[f"periodicity{term}"])
                                ph = float(pd.attrib[f"phase{term}"])
                                if abs(kv) > 0.0:
                                    dih_atoms_out.append((i, j, k, l_at))
                                    dih_params_out.append((kv, per, ph))
                            break

    # Optional OpenMM / CHARMM <CMAPTorsionForce> (<Map> + <Torsion>)
    cmap_tables_list: list[np.ndarray] = []
    cmap_atoms_list: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    cmap_node = root.find("./CMAPTorsionForce")
    if cmap_node is not None and bond_list:
        for mp in cmap_node.findall("./Map"):
            vals = [float(v) * KJ_MOL_TO_EV for v in (mp.text or "").split()]
            if vals:
                dim = round(math.sqrt(len(vals)))
                if dim * dim != len(vals):
                    raise ValueError(
                        f"<CMAPTorsionForce><Map> length {len(vals)} is not square"
                    )
                # OpenMM stores phi fastest or psi fastest; reshape (dim, dim)
                cmap_tables_list.append(
                    np.array(vals, dtype=np.float64).reshape(dim, dim)
                )
        tdefs = cmap_node.findall("./Torsion")
        if cmap_tables_list and tdefs:
            # Match 5-atom backbone chains (i-j-k-l-m) -> phi=(i,j,k,l), psi=(j,k,l,m)
            for j, k in bond_list:
                for i in adj[j]:
                    if i == k:
                        continue
                    for l_at in adj[k]:
                        if l_at in (j, i):
                            continue
                        for m_at in adj[l_at]:
                            if m_at in (k, j, i):
                                continue
                            chain = (i, j, k, l_at, m_at)
                            for td in tdefs:
                                ts = [
                                    td.attrib.get(f"type{idx}", "")
                                    for idx in range(1, 6)
                                ]
                                cs = [
                                    td.attrib.get(f"class{idx}", "")
                                    for idx in range(1, 6)
                                ]
                                if all(
                                    _matches(ts[p], cs[p], chain[p]) for p in range(5)
                                ):
                                    mid = int(td.attrib["map"])
                                    cmap_atoms_list.append(
                                        (i, j, k, l_at, j, k, l_at, m_at, mid)
                                    )
                                    break

    # 3. NonbondedForce + LennardJonesForce (<NBFixPair>)
    charges = np.zeros(n_atoms, dtype=np.float64)
    sigma = np.zeros(n_atoms, dtype=np.float64)
    epsilon = np.zeros(n_atoms, dtype=np.float64)
    coul14 = 0.8333333333333334
    lj14 = 0.5
    enable_nb = False

    nb_node = root.find("./NonbondedForce")
    if nb_node is not None:
        enable_nb = True
        coul14 = float(nb_node.attrib.get("coulomb14scale", str(coul14)))
        lj14 = float(nb_node.attrib.get("lj14scale", str(lj14)))
        for nd in nb_node.findall("./Atom"):
            st, sc = nd.attrib.get("type", ""), nd.attrib.get("class", "")
            for idx in range(n_atoms):
                if _matches(st, sc, idx):
                    if "charge" in nd.attrib:
                        charges[idx] = float(nd.attrib["charge"])
                    if "sigma" in nd.attrib:
                        sigma[idx] = float(nd.attrib["sigma"]) * 10.0  # nm -> A
                    if "epsilon" in nd.attrib:
                        epsilon[idx] = float(nd.attrib["epsilon"]) * KJ_MOL_TO_EV

    lj_node = root.find("./LennardJonesForce")
    unique_types = sorted(set(atypes))
    t_to_id = {t: idx for idx, t in enumerate(unique_types)}
    atom_lj_types = np.zeros(0, dtype=np.int32)
    lj_sig_tab = np.zeros((0, 0), dtype=np.float64)
    lj_eps_tab = np.zeros((0, 0), dtype=np.float64)

    if lj_node is not None:
        enable_nb = True
        lj14 = float(lj_node.attrib.get("lj14scale", str(lj14)))
        for nd in lj_node.findall("./Atom"):
            st, sc = nd.attrib.get("type", ""), nd.attrib.get("class", "")
            for idx in range(n_atoms):
                if _matches(st, sc, idx):
                    sigma[idx] = float(nd.attrib["sigma"]) * 10.0
                    epsilon[idx] = float(nd.attrib["epsilon"]) * KJ_MOL_TO_EV

        nbfix_nodes = lj_node.findall("./NBFixPair")
        if nbfix_nodes:
            nt = len(unique_types)
            atom_lj_types = np.array([t_to_id[t] for t in atypes], dtype=np.int32)
            type_sig = np.zeros(nt, dtype=np.float64)
            type_eps = np.zeros(nt, dtype=np.float64)
            for idx, t in enumerate(atypes):
                tid = t_to_id[t]
                type_sig[tid] = sigma[idx]
                type_eps[tid] = epsilon[idx]
            lj_sig_tab = 0.5 * (type_sig[:, None] + type_sig[None, :])
            lj_eps_tab = np.sqrt(type_eps[:, None] * type_eps[None, :])

            for nbf in nbfix_nodes:
                t1 = nbf.attrib.get("type1") or nbf.attrib.get("class1", "")
                t2 = nbf.attrib.get("type2") or nbf.attrib.get("class2", "")
                sig_ov = float(nbf.attrib["sigma"]) * 10.0
                eps_ov = float(nbf.attrib["epsilon"]) * KJ_MOL_TO_EV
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
                        lj_sig_tab[i1, i2] = sig_ov
                        lj_sig_tab[i2, i1] = sig_ov
                        lj_eps_tab[i1, i2] = eps_ov
                        lj_eps_tab[i2, i1] = eps_ov

    # 4. Exclusions & 1-4 scaled pairs + Virtual Sites
    excl_set: set[tuple[int, int]] = set()
    p14_map: dict[tuple[int, int], tuple[float, float]] = {}
    if bond_list:
        _build_graph_exclusions(
            0, n_atoms, 3, True, lj14, coul14, bond_list, excl_set, p14_map
        )

    vsite_types_list: list[int] = []
    vsite_atoms_list: list[tuple[int, int, int, int]] = []
    vsite_params_list: list[tuple[float, float]] = []
    for vs in vsites or ():
        kind = str(vs["type"]).lower()
        iv = int(vs["site"])  # type: ignore[arg-type]
        parents = [int(x) for x in vs["parents"]]  # type: ignore[attr-defined]
        masses[iv] = 0.0
        if kind in ("colinear", "1"):
            vsite_types_list.append(VSITE_COLINEAR)
            vsite_atoms_list.append((iv, parents[0], parents[1], 0))
            vsite_params_list.append((float(vs["distance"]), 0.0))  # type: ignore[arg-type]
        elif kind in ("bisector", "2"):
            vsite_types_list.append(VSITE_BISECTOR)
            vsite_atoms_list.append((iv, parents[0], parents[1], parents[2]))
            vsite_params_list.append((float(vs["distance"]), 0.0))  # type: ignore[arg-type]
        elif kind in ("linear3", "average3", "tip4p", "3"):
            vsite_types_list.append(VSITE_LINEAR3)
            vsite_atoms_list.append((iv, parents[0], parents[1], parents[2]))
            vsite_params_list.append((float(vs["w1"]), float(vs["w2"])))  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unsupported virtual-site type: {kind!r}")
        # Exclude virtual site from interacting with its parent frame atoms
        for p_idx in parents:
            pair = (min(iv, p_idx), max(iv, p_idx))
            excl_set.add(pair)
            p14_map.pop(pair, None)

    excl_arr = (
        np.array(sorted(excl_set), dtype=np.int32)
        if excl_set
        else np.zeros((0, 2), dtype=np.int32)
    )
    p14_keys = sorted(p14_map.keys())
    p14_atoms_arr = (
        np.array(p14_keys, dtype=np.int32)
        if p14_keys
        else np.zeros((0, 2), dtype=np.int32)
    )
    p14_scales_arr = (
        np.array([p14_map[k] for k in p14_keys], dtype=np.float64)
        if p14_keys
        else np.zeros((0, 2), dtype=np.float64)
    )

    topo = Topology(
        bond_atoms=np.array(bond_atoms_out, dtype=np.int32)
        if bond_atoms_out
        else np.zeros((0, 2), dtype=np.int32),
        bond_params=np.array(bond_params_out, dtype=np.float64)
        if bond_params_out
        else np.zeros((0, 2), dtype=np.float64),
        angle_atoms=np.array(angle_atoms_out, dtype=np.int32)
        if angle_atoms_out
        else np.zeros((0, 3), dtype=np.int32),
        angle_params=np.array(angle_params_out, dtype=np.float64)
        if angle_params_out
        else np.zeros((0, 2), dtype=np.float64),
        dihedral_atoms=np.array(dih_atoms_out, dtype=np.int32)
        if dih_atoms_out
        else np.zeros((0, 4), dtype=np.int32),
        dihedral_params=np.array(dih_params_out, dtype=np.float64)
        if dih_params_out
        else np.zeros((0, 3), dtype=np.float64),
        enable_nonbonded=enable_nb,
        nb_rcut_ang=float(nb_rcut_ang),
        coul_method=coul_method,
        pme_grid_spacing=float(pme_grid_spacing),
        disp_lrc=bool(disp_lrc),
        comb_rule=COMB_RULE_LORENTZ_BERTHELOT,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=excl_arr,
        pairs14_atoms=p14_atoms_arr,
        pairs14_scales=p14_scales_arr,
        atom_lj_types=atom_lj_types,
        lj_sigma_table=lj_sig_tab,
        lj_epsilon_table=lj_eps_tab,
        vsite_types=np.array(vsite_types_list, dtype=np.int32)
        if vsite_types_list
        else np.zeros(0, dtype=np.int32),
        vsite_atoms=np.array(vsite_atoms_list, dtype=np.int32)
        if vsite_atoms_list
        else np.zeros((0, 4), dtype=np.int32),
        vsite_params=np.array(vsite_params_list, dtype=np.float64)
        if vsite_params_list
        else np.zeros((0, 2), dtype=np.float64),
        cmap_atoms=np.array(cmap_atoms_list, dtype=np.int32)
        if cmap_atoms_list
        else np.zeros((0, 9), dtype=np.int32),
        cmap_tables=np.stack(cmap_tables_list, axis=0)
        if cmap_tables_list
        else np.zeros((0, 0, 0), dtype=np.float64),
    )
    sys = System(
        symbols=syms,
        positions=np.asarray(positions, dtype=np.float64),
        box=np.asarray(box, dtype=np.float64),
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
    if gaussian_radii_ang is None:
        rad = np.full(n, 0.80, dtype=np.float64)
    else:
        rad = np.asarray(gaussian_radii_ang, dtype=np.float64).reshape(n)

    # Gaussian shielding parameter gamma_ij = 1 / sqrt(2 * (R_i^2 + R_j^2))
    gamma = 1.0 / np.sqrt(2.0 * (rad[:, None] ** 2 + rad[None, :] ** 2))
    d_mat = _mic_vectors(pos, box, pbc)  # d[i, j] = r_j - r_i
    r_mat = np.linalg.norm(d_mat, axis=-1)

    erf_fn: Callable[[np.ndarray], np.ndarray]
    try:
        from scipy.special import erf as _erf

        erf_fn = _erf
    except ImportError:
        erf_fn = np.vectorize(math.erf, otypes=[np.float64])

    off_diag = ~np.eye(n, dtype=bool)
    r_safe = np.where(off_diag & (r_mat > 1e-10), r_mat, 1.0)
    gr = gamma * r_safe
    erf_gr = erf_fn(gr)

    j_mat = np.where(
        off_diag,
        np.where(
            r_mat > 1e-10,
            COULOMB_EV_ANG * erf_gr / r_safe,
            COULOMB_EV_ANG * TWO_OVER_SQRT_PI * gamma,
        ),
        eta[:, None],
    )

    phi_ext = np.zeros(n, dtype=np.float64)
    if electrode_potential_v is not None:
        phi_ext = np.broadcast_to(
            np.asarray(electrode_potential_v, dtype=np.float64), (n,)
        ).copy()

    rhs_eff = -(chi - phi_ext)

    if electrode_mask is not None:
        emask = np.asarray(electrode_mask, dtype=bool).reshape(n)
        if np.all(emask):
            # Pure open-circuit / constant-potential electrode: H * q = -(chi - V_ext)
            q_opt = np.linalg.solve(j_mat, rhs_eff)
            mu = 0.0
        else:
            # Hybrid electrode + conserved-charge electrolyte: electrode atoms fluctuate freely at V_ext,
            # while non-electrode atoms satisfy sum_{i not in electrode} q_i = total_charge!
            c_vec = (~emask).astype(np.float64)
            kkt = np.zeros((n + 1, n + 1), dtype=np.float64)
            kkt[:n, :n] = j_mat
            kkt[:n, n] = c_vec
            kkt[n, :n] = c_vec
            rhs = np.empty(n + 1, dtype=np.float64)
            rhs[:n] = rhs_eff
            rhs[n] = float(total_charge)
            sol = np.linalg.solve(kkt, rhs)
            q_opt = sol[:n]
            mu = float(sol[n])
    else:
        # Standard Constant-Q QEq KKT linear system
        kkt = np.zeros((n + 1, n + 1), dtype=np.float64)
        kkt[:n, :n] = j_mat
        kkt[:n, n] = 1.0
        kkt[n, :n] = 1.0
        rhs = np.empty(n + 1, dtype=np.float64)
        rhs[:n] = rhs_eff
        rhs[n] = float(total_charge)
        sol = np.linalg.solve(kkt, rhs)
        q_opt = sol[:n]
        mu = float(sol[n])

    energy = float(np.dot(chi - phi_ext, q_opt) + 0.5 * q_opt @ (j_mat @ q_opt))

    # Exact Hellmann-Feynman conservative forces:
    # F_i = sum_{j != i} q_i * q_j * (1 / r_ij) * (dJ_ij / dr_ij) * (r_j - r_i)
    dj_dr_over_r = np.where(
        off_diag & (r_mat > 1e-10),
        COULOMB_EV_ANG
        * (TWO_OVER_SQRT_PI * gamma * r_safe * np.exp(-(gr * gr)) - erf_gr)
        / (r_safe**3),
        0.0,
    )
    qq_weight = (q_opt[:, None] * q_opt[None, :]) * dj_dr_over_r
    forces = np.sum(qq_weight[:, :, None] * d_mat, axis=1)

    return QEqResult(
        charges=q_opt,
        chemical_potential_ev=mu,
        energy_ev=energy,
        forces_ev_ang=forces,
    )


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

    excl_set: set[tuple[int, int]] = set()
    if excl_pairs is not None:
        for i, j in np.asarray(excl_pairs, dtype=np.int32).reshape(-1, 2):
            if i != j:
                excl_set.add((min(int(i), int(j)), max(int(i), int(j))))

    d_mat = _mic_vectors(pos, box, pbc)  # d[i, j] = r_j - r_i

    # Active polarizable sites (`alpha_i > 1e-12`)
    pol_idx = [i for i in range(n) if alpha[i] > 1e-12]
    n_pol = len(pol_idx)
    e0 = np.zeros((n, 3), dtype=np.float64)
    t_mat = np.zeros((3 * n_pol, 3 * n_pol), dtype=np.float64)
    for loc_a, ia in enumerate(pol_idx):
        inv_a = COULOMB_EV_ANG / alpha[ia]
        t_mat[3 * loc_a + 0, 3 * loc_a + 0] = inv_a
        t_mat[3 * loc_a + 1, 3 * loc_a + 1] = inv_a
        t_mat[3 * loc_a + 2, 3 * loc_a + 2] = inv_a
    global_to_pol = {ia: loc for loc, ia in enumerate(pol_idx)}

    u_perm = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in excl_set:
                continue
            d_vec = d_mat[i, j]  # r_j - r_i
            r2 = float(np.dot(d_vec, d_vec))
            r = math.sqrt(max(r2, 1e-24))
            u_perm += COULOMB_EV_ANG * q[i] * q[j] / r

            aa = alpha[i] * alpha[j]
            if aa > 1e-24:
                a_len = aa ** (1.0 / 6.0)
                u = r / a_len
                s = thole_a * (u**3)
                es = math.exp(-min(s, 700.0))
                fe = 1.0 - es
                ft = 1.0 - (1.0 + s) * es
            else:
                s = 0.0
                es = 0.0
                fe = 1.0
                ft = 1.0

            b1 = fe / (r**3)
            b2 = 3.0 * ft / (r**5)

            # Permanent field E0 at i from j (`r_i - r_j = -d_vec`) and at j from i (`+d_vec`)
            e0[i] += COULOMB_EV_ANG * q[j] * b1 * (-d_vec)
            e0[j] += COULOMB_EV_ANG * q[i] * b1 * d_vec

            if i in global_to_pol and j in global_to_pol:
                li = global_to_pol[i]
                lj = global_to_pol[j]
                t_ij = COULOMB_EV_ANG * (b1 * np.eye(3) - b2 * np.outer(d_vec, d_vec))
                t_mat[3 * li : 3 * li + 3, 3 * lj : 3 * lj + 3] = t_ij
                t_mat[3 * lj : 3 * lj + 3, 3 * li : 3 * li + 3] = t_ij

    mu = np.zeros((n, 3), dtype=np.float64)
    if n_pol > 0:
        rhs = np.concatenate([e0[ia] for ia in pol_idx])
        mu_pol = np.linalg.solve(t_mat, rhs).reshape(n_pol, 3)
        for loc, ia in enumerate(pol_idx):
            mu[ia] = mu_pol[loc]

    u_pol = -0.5 * float(np.sum(mu * e0))

    # Exact variational analytical forces F = -d(U_perm + U_var)/dr at fixed mu*
    forces = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in excl_set:
                continue
            d_vec = d_mat[i, j]  # r_j - r_i
            r2 = float(np.dot(d_vec, d_vec))
            r = math.sqrt(max(r2, 1e-24))

            # 1. Permanent charge-charge gradient du_qq / dd
            g_d = -COULOMB_EV_ANG * q[i] * q[j] * d_vec / (r**3)

            aa = alpha[i] * alpha[j]
            if aa > 1e-24:
                a_len = aa ** (1.0 / 6.0)
                u = r / a_len
                s = thole_a * (u**3)
                es = math.exp(-min(s, 700.0))
                fe = 1.0 - es
                ft = 1.0 - (1.0 + s) * es
            else:
                s = 0.0
                es = 0.0
                fe = 1.0
                ft = 1.0

            b1 = fe / (r**3)
            b2 = 3.0 * ft / (r**5)
            # B1'(r) / r = -B2(r); B2'(r) / r = (9 * s^2 * exp(-s) - 15 * ft) / r^7
            b1p_over_r = -b2
            b2p_over_r = (9.0 * (s * s) * es - 15.0 * ft) / (r**7)

            # 2. Charge-induced-dipole gradient du_qmu / dd
            p_vec = COULOMB_EV_ANG * (q[j] * mu[i] - q[i] * mu[j])
            g_d = g_d + b1 * p_vec + float(np.dot(p_vec, d_vec)) * b1p_over_r * d_vec

            # 3. Induced-dipole - induced-dipole gradient du_mumu / dd
            if i in global_to_pol and j in global_to_pol:
                mui = mu[i]
                muj = mu[j]
                mui_d = float(np.dot(mui, d_vec))
                muj_d = float(np.dot(muj, d_vec))
                mui_muj = float(np.dot(mui, muj))
                g_mumu = COULOMB_EV_ANG * (
                    mui_muj * b1p_over_r * d_vec
                    - b2 * (muj_d * mui + mui_d * muj)
                    - (mui_d * muj_d) * b2p_over_r * d_vec
                )
                g_d = g_d + g_mumu

            # Since d_vec = r_j - r_i: F_j -= du/dd, F_i += du/dd
            forces[j] -= g_d
            forces[i] += g_d

    return TholePolarizableResult(
        induced_dipoles_e_ang=mu,
        perm_energy_ev=u_perm,
        pol_energy_ev=u_pol,
        total_energy_ev=u_perm + u_pol,
        forces_ev_ang=forces,
    )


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
        self.weight_energy = float(weight_energy)
        self.weight_forces = float(weight_forces)
        self.bounds = list(bounds) if bounds is not None else None
        self.fd_eps = float(fd_eps)

    def _clip(self, theta: np.ndarray) -> np.ndarray:
        out = theta.copy()
        if self.bounds is not None:
            for k, (lo, hi) in enumerate(self.bounds):
                out[k] = min(max(out[k], lo), hi)
        return out

    def residual_vector(
        self,
        theta: np.ndarray,
        positions_list: Sequence[np.ndarray],
        ref_energies_ev: Sequence[float],
        ref_forces_list: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, float, float]:
        n_frames = len(positions_list)
        we = math.sqrt(self.weight_energy / max(1, n_frames))
        res_chunks: list[np.ndarray] = []
        e_sq = 0.0
        f_sq = 0.0
        f_cnt = 0
        for pos, e_ref, f_ref in zip(
            positions_list, ref_energies_ev, ref_forces_list, strict=True
        ):
            e_pred, f_pred = self.evaluator_fn(theta, pos)
            de = e_pred - float(e_ref)
            df = (f_pred - np.asarray(f_ref, dtype=np.float64)).reshape(-1)
            wf = math.sqrt(self.weight_forces / max(1, df.size * n_frames))
            res_chunks.append(np.array([we * de], dtype=np.float64))
            res_chunks.append(wf * df)
            e_sq += de * de
            f_sq += float(np.dot(df, df))
            f_cnt += df.size
        r_vec = np.concatenate(res_chunks)
        return (
            r_vec,
            math.sqrt(e_sq / max(1, n_frames)),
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
        p_dim = theta.size

        r_vec, e_rmse, f_rmse = self.residual_vector(
            theta, positions_list, ref_energies_ev, ref_forces_list
        )
        init_loss = 0.5 * float(np.dot(r_vec, r_vec))
        cur_loss = init_loss
        lam = 1e-3
        converged = False
        it_done = 0

        for it in range(1, max_iter + 1):
            it_done = it
            jac = np.empty((r_vec.size, p_dim), dtype=np.float64)
            for k in range(p_dim):
                h = self.fd_eps * max(1.0, abs(theta[k]))
                tp = theta.copy()
                tm = theta.copy()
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
                r_cand, e_cand, f_cand = self.residual_vector(
                    cand, positions_list, ref_energies_ev, ref_forces_list
                )
                loss_cand = 0.5 * float(np.dot(r_cand, r_cand))
                if loss_cand < cur_loss:
                    rel_imp = abs(cur_loss - loss_cand) / max(1.0, cur_loss)
                    theta = cand
                    r_vec = r_cand
                    e_rmse = e_cand
                    f_rmse = f_cand
                    cur_loss = loss_cand
                    lam = max(lam * 0.3, 1e-9)
                    accepted = True
                    if rel_imp <= tol or float(np.linalg.norm(step)) <= tol:
                        converged = True
                    break
                lam *= 5.0

            if converged or not accepted:
                break

        return ForceFieldFitResult(
            initial_params=theta0,
            optimized_params=theta,
            initial_loss=init_loss,
            final_loss=cur_loss,
            energy_rmse_ev=e_rmse,
            force_rmse_ev_ang=f_rmse,
            iterations=it_done,
            converged=converged,
        )
