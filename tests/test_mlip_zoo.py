"""Verify TensorIR tracing and exact finite-difference forces for all new MLIP frontends
in gqc-potentials: ANI-2x, NequIP, PaiNN, GRACE-2L, and eSEN.
"""

from __future__ import annotations

import numpy as np
from generativemd.potentials.mlip.allegro import load_and_trace_allegro
from generativemd.potentials.mlip.ani import load_and_trace_ani
from generativemd.potentials.mlip.eqv2 import load_and_trace_eqv2
from generativemd.potentials.mlip.esen import load_and_trace_esen
from generativemd.potentials.mlip.grace import load_and_trace_grace
from generativemd.potentials.mlip.mattersim import load_and_trace_mattersim
from generativemd.potentials.mlip.nequip import load_and_trace_nequip
from generativemd.potentials.mlip.painn import load_and_trace_painn
from generativemd.potentials.mlip.pet import load_and_trace_pet
from generativemd.potentials.mlip.uma import load_and_trace_uma
from generativeqc_compiler.tensor import execute


def _build_edges(pos: np.ndarray, types: np.ndarray, rcut: float):
    n = len(pos)
    ev, dst, src, dte, ste = [], [], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            if np.linalg.norm(d) < rcut:
                ev.append(d)
                dst.append(i)
                src.append(j)
                dte.append(types[i])
                ste.append(types[j])
    return (
        np.asarray(ev, dtype=np.float64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(src, dtype=np.int64),
        np.asarray(dte, dtype=np.int64),
        np.asarray(ste, dtype=np.int64),
    )


def _eval_traced(
    traced, pos: np.ndarray, types: np.ndarray, rcut: float, need_src: bool
):
    in_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    if "extended_coord" in in_names:
        n = len(pos)
        nsel = max(1, n - 1)
        nlist = np.zeros((n, nsel), dtype=np.int64)
        nmask = np.zeros((n, nsel), dtype=np.bool_)
        for i in range(n):
            cnt = 0
            for j in range(n):
                if i != j and np.linalg.norm(pos[j] - pos[i]) < rcut and cnt < nsel:
                    nlist[i, cnt] = j
                    nmask[i, cnt] = True
                    cnt += 1
        feeds = dict(traced.weight_feeds)
        feeds.update(
            {
                "extended_coord": pos.astype(np.float64),
                "extended_atype": types.astype(np.int64),
                "local_atype": types.astype(np.int64),
                "nlist": nlist.reshape(-1),
                "nlist_mask": nmask.reshape(-1),
                "mapping": np.arange(n, dtype=np.int64),
                "local_idx": np.arange(n, dtype=np.int64),
                "bar_energy": np.array(1.0, dtype=np.float64),
            }
        )
        feeds = {k: v for k, v in feeds.items() if k in in_names}
        res = execute(traced.program, feeds)
        out = res.outputs if hasattr(res, "outputs") else res
        e = float(np.asarray(out["energy"]).reshape(-1)[0])
        f = -np.asarray(out["coord_grad"], dtype=np.float64)
        return e, f

    ev, dst, src, dte, ste = _build_edges(pos, types, rcut)
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev,
            "dst_idx": dst,
            "dst_type": types.astype(np.int64),
            "dst_type_e": dte,
            "src_type_e": ste,
            "bar_energy": np.array(1.0, dtype=np.float64),
        }
    )
    if need_src:
        feeds["src_idx"] = src
    res = execute(traced.program, feeds)
    out = res.outputs if hasattr(res, "outputs") else res
    e = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    f = np.zeros_like(pos)
    np.add.at(f, dst, eg)
    np.add.at(f, src, -eg)
    return e, f


def _check_fd(
    label: str,
    loader,
    source: str,
    pos: np.ndarray,
    types: np.ndarray,
    species: tuple[str, ...],
    need_src: bool,
):
    # Pre-count edges to match trace extents (explicit opt-in for synthetic FD testing)
    _tr0, sp0 = loader(
        source, species=species, edge_dtype="float64", allow_random_weights=True
    )
    in_names0 = {nd.attrs["name"] for nd in _tr0.program.nodes if nd.op == "input"}
    if "extended_coord" in in_names0:
        traced, spec = loader(
            source,
            species=species,
            edge_dtype="float64",
            max_neighbors=max(1, len(pos) - 1),
            trace_n_atoms=len(pos),
            trace_n_all=len(pos),
            allow_random_weights=True,
        )
    else:
        n_e = len(_build_edges(pos, types, sp0.rcut)[1])
        traced, spec = loader(
            source,
            species=species,
            edge_dtype="float64",
            trace_n_atoms=len(pos),
            trace_n_edges=n_e,
            allow_random_weights=True,
        )
    e0, f_ad = _eval_traced(traced, pos, types, spec.rcut, need_src)
    eps = 1e-5
    f_fd = np.zeros_like(pos)
    for i in range(len(pos)):
        for c in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[i, c] += eps
            pm[i, c] -= eps
            ep, _ = _eval_traced(traced, pp, types, spec.rcut, need_src)
            em, _ = _eval_traced(traced, pm, types, spec.rcut, need_src)
            f_fd[i, c] = -(ep - em) / (2.0 * eps)
    rmse = float(np.sqrt(np.mean((f_ad - f_fd) ** 2)))
    fmax = float(np.max(np.abs(f_ad - f_fd)))
    print(
        f"[FD-CHECK] {label:16s}: E={e0:11.6f} eV | F_RMSE={rmse:.3e} | F_max_err={fmax:.3e} eV/A",
        flush=True,
    )
    assert fmax < 1e-5, f"{label} FD force mismatch: {fmax}"


def main() -> None:
    # 2 water molecules (6 atoms: O, H, H, O, H, H)
    pos = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.76, 0.59, 0.00],
            [-0.76, 0.59, 0.00],
            [2.85, 0.20, 0.15],
            [3.55, 0.72, -0.25],
            [2.10, 0.68, 0.52],
        ],
        dtype=np.float64,
    )
    types = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)
    sp = ("O", "H")

    _check_fd("ANI-2x", load_and_trace_ani, "ani2x", pos, types, sp, need_src=False)
    _check_fd(
        "NequIP (l=1)",
        load_and_trace_nequip,
        "nequip-l1",
        pos,
        types,
        sp,
        need_src=True,
    )
    _check_fd("PaiNN", load_and_trace_painn, "painn", pos, types, sp, need_src=True)
    _check_fd(
        "GRACE-2L", load_and_trace_grace, "grace-2l", pos, types, sp, need_src=True
    )
    _check_fd(
        "eSEN (l=0,1,2)", load_and_trace_esen, "esen", pos, types, sp, need_src=True
    )
    _check_fd(
        "UMA (MoLE)", load_and_trace_uma, "uma-s-1", pos, types, sp, need_src=True
    )
    _check_fd(
        "EquiformerV2", load_and_trace_eqv2, "eqv2-s", pos, types, sp, need_src=True
    )
    _check_fd(
        "MatterSim-1M",
        load_and_trace_mattersim,
        "mattersim-1m",
        pos,
        types,
        sp,
        need_src=True,
    )
    _check_fd(
        "PET-MAD / UPET", load_and_trace_pet, "pet-mad", pos, types, sp, need_src=True
    )
    _check_fd(
        "Allegro (l=2)",
        load_and_trace_allegro,
        "allegro-l2",
        pos,
        types,
        sp,
        need_src=False,
    )
    print(
        "\nALL 10 SOTA MLIP FRONTENDS (ANI, NequIP, PaiNN, GRACE, eSEN, UMA, eqV2, MatterSim, PET, Allegro) PASSED!"
    )


def test_mlip_zoo_frontends() -> None:
    main()


if __name__ == "__main__":
    main()
