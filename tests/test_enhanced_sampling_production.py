"""Production Enhanced-Sampling, OPES-Expanded, Biased REMD & PLUMED Verification Suite:
1. Lossless bit-for-bit `save()`/`load()` persistence (`.json` & `.npz`) and `freeze()`/`unfreeze()`
   across `WellTemperedMetadynamics`, `Metadynamics`, `OPES`, `OPESExpanded` (`OPESMultithermal` &
   `OPESMultiumbrella`), `ABF`, `GaMD`, `HarmonicRestraint`, `MovingRestraint`, `FlatBottomWall`,
   and `CompositeBias` (including C++ -> Python state sync and selective component freezing).
2. `CV.energy()` + `WellTemperedMetadynamics` (WTE) analytical force-scaling `(1 + dV/dU) * F_0`
   verified against central finite differences of `U(r) + V(U(r))`, plus algebraic & composite CVs.
3. Biased REMD (`run_replica_exchange_remd` & multi-process `run_distributed_remd`):
   - Exact generalized Metropolis cross-bias `Delta` formula & non-depositing cross-evaluation
   - Constant-temperature Umbrella Replica Exchange (`REUS`)
   - Full 2-stage `PTWTE-WTM` workflow (manual `WTE -> save -> load+freeze -> WTM` & `run_ptwte_wtm`)
   - `PT-OPES` and 2-process TCP distributed biased REMD
4. `OPESExpanded` / `OPESMultithermal` / `OPESMultiumbrella` / joint `multithermal_multiumbrella`:
   - Analytical CV gradients & force-scaling vs central finite differences
   - Iterative log-space `Delta F_k` convergence, `n_eff`, and exact canonical / multi-T reweighting
     on analytical 1D/2D model potentials
5. Optional zero-bloat `PlumedBias`:
   - Helpful `ImportError` / `FileNotFoundError` when PLUMED is absent
   - Real compiled C-ABI `libplumedKernel.so` shim verifying exact CODATA `Å<->nm`, `eV<->kJ/mol`,
     force & virial round-trips, `performCalcNoUpdate` freezing, `run_enhanced_md`, `CompositeBias`,
     and biased `run_replica_exchange_remd`
"""

from __future__ import annotations

import builtins
import math
import multiprocessing as mp
import shutil
import socket
import subprocess
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from generativemd.sampling import plumed as plumed_mod

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

BOLTZ_EV = 8.617333262145179e-5
EV_TO_KJ_MOL = plumed_mod.EV_TO_KJ_MOL
KJ_MOL_TO_EV = plumed_mod.KJ_MOL_TO_EV


def _has_core_lib() -> bool:
    from generativemd.core.simulation import _find_core_lib

    return _find_core_lib() is not None


def _make_diatomic(
    k_bond: float = 4.0, r0: float = 1.50, r_init: float = 1.55
) -> gmd.System:
    topo = gmd.Topology(
        bond_atoms=np.array([[0, 1]], dtype=np.int32),
        bond_params=np.array([[k_bond, r0]], dtype=np.float64),
        charges=np.array([+0.45, -0.45], dtype=np.float64),
    )
    return gmd.System(
        symbols=["C", "O"],
        positions=np.array(
            [[5.0, 5.0, 5.0], [5.0 + r_init, 5.0, 5.0]], dtype=np.float64
        ),
        box=(18.0, 18.0, 18.0),
        topology=topo,
    )


def _find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ============================================================================
# 1. Bias Persistence (save/load bit-for-bit) & Freezing (freeze/unfreeze)
# ============================================================================
@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_bias_save_load_bit_for_bit_and_freezing(tmp_path: Path) -> None:
    """Verify lossless bit-for-bit save/load (.json & .npz) and freeze/unfreeze across all biases."""
    sys_d = _make_diatomic(k_bond=3.5, r0=1.50, r_init=1.62)
    cv_r = gmd.CV.distance(0, 1)
    with gmd.Simulation(sys_d, "topology", device="cpu") as sim:
        u0, _, _ = sim.eval(compute_virial=False)

    # 1a. Native C++ runs sync state back onto Python objects and serialize bit-for-bit
    wtm = gmd.WellTemperedMetadynamics(
        cv_r, sigma=0.06, height_ev=0.015, bias_factor=8.0, pace_steps=20
    )
    res_wtm = gmd.run_enhanced_md(
        sys_d,
        "topology",
        wtm,
        steps=300,
        warmup_steps=50,
        temp=300.0,
        device="cpu",
        seed=11,
    )
    assert wtm.kernel_heights.size == res_wtm.kernel_heights.size >= 10
    assert np.array_equal(wtm.kernel_centers, res_wtm.kernel_centers)
    assert np.array_equal(wtm.kernel_heights, res_wtm.kernel_heights)

    opes = gmd.OPES(cv_r, sigma=0.06, barrier_ev=0.25, bias_factor=8.0, pace_steps=25)
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        opes,
        steps=300,
        warmup_steps=50,
        temp=300.0,
        device="cpu",
        seed=12,
    )
    assert opes.kernel_heights.size >= 10

    abf = gmd.ABF(cv_r, grid_min=1.25, grid_max=1.85, grid_bins=12, full_samples=20)
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        abf,
        steps=400,
        warmup_steps=50,
        temp=300.0,
        device="cpu",
        seed=13,
    )
    assert np.any(abf.abf_counts > 0)

    gamd = gmd.GaMD(search_steps=120, monitor_cvs=[cv_r])
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        gamd,
        steps=300,
        warmup_steps=150,
        temp=300.0,
        device="cpu",
        seed=14,
    )
    assert gamd.gamd_active and gamd.gamd_k > 0.0

    # 1b. OPESExpanded (Multithermal & Multiumbrella) + static biases + CompositeBias
    opes_mt = gmd.OPESMultithermal(
        temp_ref=300.0, temp_min=280.0, temp_max=500.0, n_steps=6, pace_steps=15
    )
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        opes_mt,
        steps=200,
        warmup_steps=40,
        temp=300.0,
        device="cpu",
        seed=15,
    )
    assert opes_mt.n_updates >= 10 and opes_mt.n_eff > 1.0

    opes_mu = gmd.OPESMultiumbrella(
        cv_r, centers=[1.40, 1.55, 1.70], sigma=0.08, temp_k=300.0, pace_steps=15
    )
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        opes_mu,
        steps=200,
        warmup_steps=40,
        temp=300.0,
        device="cpu",
        seed=16,
    )
    assert opes_mu.n_updates >= 10

    harm = gmd.HarmonicRestraint(cv_r, centers=1.52, k_spring=12.0)
    mov = gmd.MovingRestraint(
        cv_r, target_start=1.45, target_end=1.75, k_spring=10.0, frozen_fraction=0.4
    )
    wall = gmd.FlatBottomWall(cv_r, k_spring=30.0, lower=1.20, upper=2.00)
    comp = wtm + wall + harm

    # Round-trip EVERY bias through both `.json` and `.npz` and assert bit-for-bit evaluation parity
    all_biases = [
        ("wtm", wtm, ".json"),
        ("wtm_npz", wtm, ".npz"),
        ("opes", opes, ".json"),
        ("opes_mt", opes_mt, ".json"),
        ("opes_mu", opes_mu, ".npz"),
        ("abf", abf, ".json"),
        ("gamd", gamd, ".json"),
        ("harm", harm, ".json"),
        ("mov", mov, ".json"),
        ("wall", wall, ".json"),
        ("comp", comp, ".json"),
    ]
    for label, b_orig, ext in all_biases:
        ckpt = tmp_path / f"{label}{ext}"
        b_orig.save(ckpt)
        b_loaded = gmd.BiasPotential.load(ckpt)
        assert type(b_loaded) is type(b_orig), f"Type mismatch for {label}"

        ev_orig = b_orig.evaluate(sys_d, potential_energy_ev=u0, temp_k=300.0)
        ev_load = b_loaded.evaluate(sys_d, potential_energy_ev=u0, temp_k=300.0)
        assert ev_orig.bias_energy_ev == ev_load.bias_energy_ev, (
            f"Energy mismatch for {label}"
        )
        assert ev_orig.force_scale == ev_load.force_scale, (
            f"Force scale mismatch for {label}"
        )
        assert ev_orig.d_bias_d_u == ev_load.d_bias_d_u, f"dV/dU mismatch for {label}"
        assert np.array_equal(ev_orig.bias_forces_ev_ang, ev_load.bias_forces_ev_ang), (
            f"Forces mismatch for {label}"
        )

    # 1c. Freezing stops ALL deposits, unfreezing resumes deposition, selective CompositeBias works!
    wte = gmd.WellTemperedMetadynamics(
        gmd.CV.energy(), sigma=0.05, height_ev=0.012, bias_factor=8.0, pace_steps=20
    )
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        wte,
        steps=200,
        warmup_steps=30,
        temp=300.0,
        device="cpu",
        seed=21,
    )
    n_wte_stage1 = int(wte.kernel_heights.size)
    assert n_wte_stage1 == 10
    wte_path = wte.save(tmp_path / "wte_frozen.json")

    wte_loaded = gmd.BiasPotential.load(wte_path).freeze()
    assert isinstance(wte_loaded, gmd.WellTemperedMetadynamics)
    assert wte_loaded.frozen is True

    wtm_stage2 = gmd.WellTemperedMetadynamics(
        cv_r, sigma=0.06, height_ev=0.012, bias_factor=8.0, pace_steps=25
    )
    combo = wte_loaded + wtm_stage2
    assert combo.frozen is False
    assert combo[0].frozen is True and combo[1].frozen is False

    gmd.run_enhanced_md(
        sys_d,
        "topology",
        combo,
        steps=200,
        warmup_steps=20,
        temp=300.0,
        device="cpu",
        seed=22,
    )
    # Frozen WTE deposited ZERO new hills; active WTM deposited 8 new hills!
    assert wte_loaded.kernel_heights.size == n_wte_stage1
    assert np.array_equal(wte_loaded.kernel_heights, wte.kernel_heights)
    assert wtm_stage2.kernel_heights.size == 8

    # Recursive freeze/unfreeze on CompositeBias
    combo.freeze()
    assert combo.frozen is True and wtm_stage2.frozen is True
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        combo,
        steps=100,
        warmup_steps=0,
        temp=300.0,
        device="cpu",
        seed=23,
    )
    assert wtm_stage2.kernel_heights.size == 8  # still 8 while frozen!

    wtm_stage2.unfreeze()
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        wtm_stage2,
        steps=100,
        warmup_steps=0,
        temp=300.0,
        device="cpu",
        seed=24,
    )
    assert wtm_stage2.kernel_heights.size == 12  # resumed deposition!

    # Freezing also stops OPESExpanded updates bit-for-bit
    n_up_before = opes_mt.n_updates
    df_before = opes_mt.delta_f.copy()
    opes_mt.freeze()
    gmd.run_enhanced_md(
        sys_d,
        "topology",
        opes_mt,
        steps=100,
        warmup_steps=0,
        temp=300.0,
        device="cpu",
        seed=25,
    )
    assert opes_mt.n_updates == n_up_before
    assert np.array_equal(opes_mt.delta_f, df_before)


# ============================================================================
# 2. CV.energy() + WTE Analytical Force-Scaling vs Central Finite Differences
# ============================================================================
@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_cv_energy_wte_force_scaling_finite_difference_parity() -> None:
    """Verify exact `(1 + dV/dU) * F_0 + F_bias` vs central FD of `U(r) + V(r, U(r))`."""
    sys_d = _make_diatomic(k_bond=6.0, r0=1.50, r_init=1.72)
    cv_u = gmd.CV.energy()
    cv_r = gmd.CV.distance(0, 1)
    assert cv_u.is_energy and not cv_u.is_native_cpp

    # Populate WTE with realistic Gaussian hills around U(r)
    wte = gmd.WellTemperedMetadynamics(
        cv_u, sigma=0.12, height_ev=0.04, bias_factor=10.0
    )
    wte.kernel_centers = np.array([[0.05], [0.18], [0.31]], dtype=np.float64)
    wte.kernel_heights = np.array([0.035, 0.028, 0.021], dtype=np.float64)

    # Also test composite bias (WTE on U + Harmonic on r) and mixed algebraic CV (0.4*U + 0.7*r)
    mixed_cv = 0.4 * cv_u + 0.7 * cv_r - 0.15
    assert mixed_cv.is_energy and not mixed_cv.is_native_cpp
    mixed_bias = gmd.HarmonicRestraint(mixed_cv, centers=1.10, k_spring=8.0)
    composite = wte + gmd.HarmonicRestraint(cv_r, centers=1.45, k_spring=14.0)

    h = 1e-6
    with gmd.Simulation(sys_d, "topology", device="cpu") as sim:
        u0, f0, _ = sim.eval(compute_virial=False)
        for label, bias_obj in (
            ("wte", wte),
            ("composite_wte_harm", composite),
            ("mixed_cv", mixed_bias),
        ):
            ev = bias_obj.evaluate(sys_d, potential_energy_ev=u0, temp_k=300.0)
            f_eff_ana = ev.force_scale * f0 + ev.bias_forces_ev_ang
            for atom_i in range(sys_d.n_atoms):
                for ax in range(3):
                    sp = sys_d.copy()
                    sm = sys_d.copy()
                    sp.positions[atom_i, ax] += h
                    sm.positions[atom_i, ax] -= h
                    sim.positions = sp.positions
                    up, _, _ = sim.eval(compute_virial=False)
                    vp = bias_obj.potential(sp, potential_energy_ev=up, temp_k=300.0)
                    sim.positions = sm.positions
                    um, _, _ = sim.eval(compute_virial=False)
                    vm = bias_obj.potential(sm, potential_energy_ev=um, temp_k=300.0)
                    f_fd = -((up + vp) - (um + vm)) / (2.0 * h)
                    assert abs(f_eff_ana[atom_i, ax] - f_fd) < 2e-6, (
                        f"{label} force mismatch atom={atom_i} ax={ax}: "
                        f"ana={f_eff_ana[atom_i, ax]} vs fd={f_fd}"
                    )


# ============================================================================
# 3. Biased REMD: Exact Delta Formula, REUS, 2-Stage PTWTE-WTM, PT-OPES & Distributed
# ============================================================================
def test_remd_generalized_metropolis_delta_exact() -> None:
    """Verify exact Sugita-Okamoto / Bonomi-Parrinello generalized cross-bias Metropolis Delta."""
    beta_cold = 1.0 / (BOLTZ_EV * 300.0)
    beta_hot = 1.0 / (BOLTZ_EV * 450.0)

    # 1. Unbiased PT: swapping low-energy hot replica into cold slot is favorable (Delta < 0 => P_acc=1)
    d_fav = gmd.remd_metropolis_delta(beta_cold, beta_hot, u_i=1.0, u_j=0.2)
    d_unfav = gmd.remd_metropolis_delta(beta_cold, beta_hot, u_i=0.2, u_j=1.0)
    assert d_fav < 0.0 and math.isclose(d_fav, (beta_cold - beta_hot) * (0.2 - 1.0))
    assert d_unfav > 0.0 and math.isclose(d_unfav, -d_fav)

    # 2. Uniform-temperature REUS: drifted configurations swapping to matching windows => Delta < 0
    k = 20.0
    # Window i at 1.0, window j at 2.0; r_i at 1.85, r_j at 1.15
    vi_i = 0.5 * k * (1.85 - 1.0) ** 2
    vi_j = 0.5 * k * (1.15 - 1.0) ** 2
    vj_i = 0.5 * k * (1.85 - 2.0) ** 2
    vj_j = 0.5 * k * (1.15 - 2.0) ** 2
    d_reus = gmd.remd_metropolis_delta(
        beta_cold,
        beta_cold,
        u_i=0.5,
        u_j=0.9,
        vi_on_i=vi_i,
        vi_on_j=vi_j,
        vj_on_i=vj_i,
        vj_on_j=vj_j,
    )
    expected_reus = beta_cold * ((vi_j - vi_i) + (vj_i - vj_j))
    assert d_reus < 0.0 and math.isclose(d_reus, expected_reus, rel_tol=1e-12)

    # 3. Combined temperature + cross-bias detailed-balance ratio check: exp(-Delta) == P_new / P_old
    u_i, u_j = 0.42, 0.77
    vi_i, vi_j, vj_i, vj_j = 0.11, 0.25, 0.08, 0.19
    d_comb = gmd.remd_metropolis_delta(
        beta_cold,
        beta_hot,
        u_i,
        u_j,
        vi_on_i=vi_i,
        vi_on_j=vi_j,
        vj_on_i=vj_i,
        vj_on_j=vj_j,
    )
    log_p_old = -beta_cold * (u_i + vi_i) - beta_hot * (u_j + vj_j)
    log_p_new = -beta_cold * (u_j + vi_j) - beta_hot * (u_i + vj_i)
    assert math.isclose(-d_comb, log_p_new - log_p_old, rel_tol=1e-12)


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_biased_remd_reus_ptwte_wtm_and_pt_opes(tmp_path: Path) -> None:
    """Verify REUS (constant T), full 2-stage PTWTE-WTM, and PT-OPES end-to-end."""
    sys_d = _make_diatomic(k_bond=3.0, r0=1.50, r_init=1.52)
    cv_r = gmd.CV.distance(0, 1)

    # 1. Constant-temperature REUS (4 overlapping harmonic windows at T = 300 K)
    centers = [1.40, 1.50, 1.60, 1.70]
    reus_biases = [
        gmd.HarmonicRestraint(cv_r, centers=c, k_spring=12.0) for c in centers
    ]
    res_reus = gmd.run_replica_exchange_remd(
        sys_d,
        "topology",
        temperatures_k=300.0,
        biases=reus_biases,
        n_exchanges=20,
        steps_per_exchange=30,
        equil_steps=60,
        dt_fs=0.5,
        device="cpu",
        seed=301,
    )
    assert res_reus.exchange_mode == "reus"
    assert np.allclose(res_reus.temperatures_k, 300.0)
    assert res_reus.bias_energy_traces is not None
    assert res_reus.bias_energy_traces.shape == (4, 20)
    assert float(np.mean(res_reus.acceptance_rates)) > 0.10
    # Final windows stay ordered around their umbrella centers
    final_rs = [cv_r.evaluate(fr) for fr in res_reus.final_systems]
    assert final_rs[-1] > final_rs[0]

    # 2. Full 2-stage PTWTE-WTM via `run_ptwte_wtm` (WTE -> save -> load + freeze -> WTM)
    ptwte_res = gmd.run_ptwte_wtm(
        sys_d,
        "topology",
        cvs=cv_r,
        temperatures_k=[280.0, 360.0, 460.0],
        wte_sigma_ev=0.05,
        wte_height_ev=0.012,
        wte_bias_factor=8.0,
        wte_pace_steps=20,
        wte_exchanges=10,
        wte_steps_per_exchange=40,
        wtm_sigma=0.06,
        wtm_height_ev=0.012,
        wtm_bias_factor=8.0,
        wtm_pace_steps=20,
        wtm_exchanges=10,
        wtm_steps_per_exchange=40,
        equil_steps=40,
        checkpoint_dir=tmp_path / "ptwte_ckpt",
        device="cpu",
        seed=302,
    )
    assert len(ptwte_res.checkpoint_paths) == 3
    assert all(p.is_file() for p in ptwte_res.checkpoint_paths)
    # Stage 1 WTE deposited exactly (10 * 40) / 20 = 20 hills per replica,
    # and Stage 2 cross-evaluations + MD deposited ZERO extra hills into frozen WTE!
    for wte_b, wtm_b in zip(ptwte_res.wte_biases, ptwte_res.wtm_biases, strict=True):
        assert wte_b.frozen is True
        assert wte_b.kernel_heights.size == 20
        assert wtm_b.frozen is False
        assert wtm_b.kernel_heights.size == 20
    assert ptwte_res.stage2_wtm.exchange_mode == "biased_pt"
    assert np.all(np.isfinite(ptwte_res.stage2_wtm.acceptance_rates))

    # 3. PT-OPES: single template OPES bias automatically cloned per replica
    res_pt_opes = gmd.run_replica_exchange_remd(
        sys_d,
        "topology",
        temperatures_k=[300.0, 420.0],
        biases=gmd.OPES(cv_r, sigma=0.06, barrier_ev=0.20, pace_steps=20),
        n_exchanges=8,
        steps_per_exchange=40,
        equil_steps=30,
        device="cpu",
        seed=303,
    )
    assert len(res_pt_opes.biases) == 2
    assert res_pt_opes.biases[0] is not res_pt_opes.biases[1]
    assert isinstance(res_pt_opes.biases[0], gmd.OPES)
    assert res_pt_opes.biases[0].kernel_heights.size == 16


def _worker_distributed_biased_remd(rank: int, port: int, out_q: mp.Queue) -> None:
    sys_d = _make_diatomic(k_bond=3.0, r0=1.50, r_init=1.52)
    cv_r = gmd.CV.distance(0, 1)
    reus_biases = [
        gmd.HarmonicRestraint(cv_r, centers=c, k_spring=10.0)
        for c in (1.42, 1.54, 1.66)
    ]
    with gmd.DistributedContext.init(
        "tcp",
        rank=rank,
        world_size=2,
        local_rank=rank,
        master_addr="127.0.0.1",
        master_port=port,
    ) as ctx:
        res = gmd.run_replica_exchange_remd(
            sys_d,
            "topology",
            temperatures_k=300.0,
            biases=reus_biases,
            n_exchanges=10,
            steps_per_exchange=25,
            equil_steps=30,
            device="cpu",
            comm=ctx,
            seed=404,
        )
        out_q.put(
            (
                rank,
                res.exchange_mode,
                res.acceptance_rates.copy(),
                len(res.final_systems),
            )
        )


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_distributed_2proc_tcp_biased_reus_remd() -> None:
    """Verify multi-process TCP `run_distributed_remd` with per-replica biases (REUS)."""
    port = _find_free_tcp_port()
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = [
        mp_ctx.Process(target=_worker_distributed_biased_remd, args=(r, port, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    results = {
        rank: (mode, rates, n_sys)
        for rank, mode, rates, n_sys in (q.get(timeout=5) for _ in range(2))
    }
    assert results[0][0] == "reus" and results[1][0] == "reus"
    assert results[0][2] == 3 and results[1][2] == 3
    assert np.allclose(results[0][1], results[1][1])


# ============================================================================
# 4. OPES-Expanded: Analytical Gradients, Delta F_k Convergence & Reweighting
# ============================================================================
@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_opes_expanded_gradients_and_force_scaling_finite_difference() -> None:
    """Verify exact analytical dV/ds and (1 + dV/dU)*F_0 for Multithermal, Multiumbrella, and Joint."""
    sys_d = _make_diatomic(k_bond=5.0, r0=1.50, r_init=1.68)
    cv_r = gmd.CV.distance(0, 1)

    mt = gmd.OPESMultithermal(
        temp_ref=300.0,
        temp_min=260.0,
        temp_max=550.0,
        n_steps=5,
        initial_delta_f=[0.4, 0.1, 0.0, -0.2, -0.5],
    )
    mt._u_ref = 0.10

    mu = gmd.OPESMultiumbrella(
        cv_r,
        centers=[1.40, 1.55, 1.70, 1.85],
        sigma=0.09,
        temp_k=300.0,
        initial_delta_f=[0.2, 0.0, 0.35, 0.8],
    )

    joint = gmd.OPESExpanded.multithermal_multiumbrella(
        cv_r,
        centers=[1.45, 1.65, 1.85],
        sigma=0.10,
        temp_ref=300.0,
        temp_min=280.0,
        temp_max=480.0,
        n_temp_steps=3,
    )
    joint.delta_f = np.linspace(-0.3, 0.5, joint.n_states)
    joint._u_ref = 0.10
    joint._initialized = True

    combo_mt_mu = mt + mu

    h = 1e-6
    with gmd.Simulation(sys_d, "topology", device="cpu") as sim:
        u0, f0, _ = sim.eval(compute_virial=False)
        for label, bias_obj in (
            ("multithermal", mt),
            ("multiumbrella", mu),
            ("joint_mt_mu", joint),
            ("composite_mt_mu", combo_mt_mu),
        ):
            ev = bias_obj.evaluate(sys_d, potential_energy_ev=u0, temp_k=300.0)
            f_ana = ev.force_scale * f0 + ev.bias_forces_ev_ang
            for atom_i in range(sys_d.n_atoms):
                for ax in range(3):
                    sp = sys_d.copy()
                    sm = sys_d.copy()
                    sp.positions[atom_i, ax] += h
                    sm.positions[atom_i, ax] -= h
                    sim.positions = sp.positions
                    up, _, _ = sim.eval(compute_virial=False)
                    vp = bias_obj.potential(sp, potential_energy_ev=up, temp_k=300.0)
                    sim.positions = sm.positions
                    um, _, _ = sim.eval(compute_virial=False)
                    vm = bias_obj.potential(sm, potential_energy_ev=um, temp_k=300.0)
                    f_fd = -((up + vp) - (um + vm)) / (2.0 * h)
                    assert abs(f_ana[atom_i, ax] - f_fd) < 2e-6, (
                        f"OPESExpanded({label}) FD mismatch atom={atom_i} ax={ax}: "
                        f"ana={f_ana[atom_i, ax]} vs fd={f_fd}"
                    )


def test_opes_expanded_delta_f_convergence_and_canonical_reweighting() -> None:
    """Verify exact Delta F_k convergence & canonical/multi-T reweighting on 1D analytical models."""
    rng = np.random.default_rng(2026)

    # --- Model A: OPESMultithermal on 1D harmonic oscillator U(x) = 0.5 * k * x^2 ---
    # Exact partition function Z(T) = sqrt(2*pi*k_B*T / k) => Delta F_k = -ln(Z_k / Z_0) = -0.5 * ln(T_k / T_0)
    # Exact canonical mean potential energy: <U>_T = 0.5 * k_B * T.
    t_ref = 300.0
    temps = np.array([300.0, 400.0, 520.0, 650.0], dtype=np.float64)
    k_ho = 4.0
    beta_ref = 1.0 / (BOLTZ_EV * t_ref)
    mt = gmd.OPESMultithermal(
        temp_ref=t_ref, temp_min=300.0, temp_max=650.0, temperatures=temps, pace_steps=1
    )
    dummy_sys = gmd.System(
        symbols=["H"], positions=np.array([[0.0, 0.0, 0.0]]), box=(10.0, 10.0, 10.0)
    )

    # Overdamped Langevin / Metropolis-Hastings on U_eff(x) = U(x) + V_mt(U(x))
    x = 0.0
    u_cur = 0.5 * k_ho * x * x
    mt._u_ref = 0.0  # anchor u_ref = 0 so delta_f matches -ln(Z_k / Z_0) directly!
    u_samples: list[float] = []
    v_samples: list[float] = []
    n_steps = 12_000
    for st in range(1, n_steps + 1):
        ev_cur = mt.evaluate_step(
            step=st,
            in_prod=True,
            prod_step=st,
            total_prod_steps=n_steps,
            system=dummy_sys,
            potential_energy_ev=u_cur,
            unbiased_forces=None,
            temp_k=t_ref,
            allow_deposit=(st % 2 == 0),
        )
        x_prop = x + float(rng.normal(0.0, 0.14))
        u_prop = 0.5 * k_ho * x_prop * x_prop
        v_prop = mt.potential(dummy_sys, potential_energy_ev=u_prop, temp_k=t_ref)
        d_eff = beta_ref * ((u_prop + v_prop) - (u_cur + ev_cur.bias_energy_ev))
        if d_eff <= 0.0 or rng.random() < math.exp(max(-d_eff, -700.0)):
            x = x_prop
            u_cur = u_prop
            v_cur = v_prop
        else:
            v_cur = ev_cur.bias_energy_ev
        if st > 2000:
            u_samples.append(u_cur)
            v_samples.append(v_cur)

    df_exact = -0.5 * np.log(temps / t_ref)
    assert mt.n_eff > 500.0
    assert np.max(np.abs(mt.delta_f - df_exact)) < 0.08, (
        f"OPESMultithermal Delta F_k mismatch: {mt.delta_f} vs exact {df_exact}"
    )

    u_arr = np.array(u_samples, dtype=np.float64)
    v_arr = np.array(v_samples, dtype=np.float64)
    # Canonical reweighting at T_ref = 300 K and at T_target = 600 K
    w_300 = mt.reweighting_weights(v_arr, temp_k=300.0)
    w_600 = mt.reweight_to_temperature(u_arr, v_arr, target_temp_k=600.0)
    mean_u_300 = float(np.sum(w_300 * u_arr))
    mean_u_600 = float(np.sum(w_600 * u_arr))
    exact_u_300 = 0.5 * BOLTZ_EV * 300.0
    exact_u_600 = 0.5 * BOLTZ_EV * 600.0
    assert abs(mean_u_300 - exact_u_300) / exact_u_300 < 0.08
    assert abs(mean_u_600 - exact_u_600) / exact_u_600 < 0.08

    # --- Model B: OPESMultiumbrella on asymmetric 1D double-well U(s) ---
    # U(s) = E_b * (s^2 - 1)^2 + tilt * s  (wells near s = -1 and s = +1, barrier ~ 5 k_B T!)
    kbt = BOLTZ_EV * t_ref
    e_b = 5.0 * kbt
    tilt = 0.6 * kbt

    def u_dw(s: float) -> float:
        return e_b * ((s * s - 1.0) ** 2) + tilt * s

    # Exact canonical probability P(s > 0) / P(s < 0) and exact umbrella Delta F_k via quadrature
    s_grid = np.linspace(-2.2, 2.2, 4001)
    u_grid = e_b * (s_grid**2 - 1.0) ** 2 + tilt * s_grid
    p_exact = np.exp(-beta_ref * u_grid)
    z0_exact = float(np.sum(p_exact))
    df_wells_exact = -kbt * math.log(
        float(np.sum(p_exact[s_grid > 0])) / float(np.sum(p_exact[s_grid < 0]))
    )

    cv_x = gmd.CV.custom(
        lambda pos, _box: (
            float(pos[0, 0]),
            np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
        ),
        name="x_coord",
    )
    centers = np.linspace(-1.2, 1.2, 9)
    sigma_u = 0.25
    df_umbrella_exact = np.array(
        [
            -math.log(
                float(np.sum(p_exact * np.exp(-0.5 * ((s_grid - c) / sigma_u) ** 2)))
                / z0_exact
            )
            for c in centers
        ],
        dtype=np.float64,
    )
    mu = gmd.OPESMultiumbrella(
        cv_x, centers=centers, sigma=sigma_u, temp_k=t_ref, pace_steps=1
    )
    s_sys = gmd.System(
        symbols=["H"], positions=np.array([[-1.0, 0.0, 0.0]]), box=(10.0, 10.0, 10.0)
    )

    s_val = -1.0
    s_traj: list[float] = []
    v_traj: list[float] = []
    n_dw = 30_000
    for st in range(1, n_dw + 1):
        s_sys.positions[0, 0] = s_val
        ev_cur = mu.evaluate_step(
            step=st,
            in_prod=True,
            prod_step=st,
            total_prod_steps=n_dw,
            system=s_sys,
            potential_energy_ev=u_dw(s_val),
            unbiased_forces=None,
            temp_k=t_ref,
            allow_deposit=(st % 4 == 0),
        )
        s_prop = s_val + float(rng.normal(0.0, 0.30))
        s_sys.positions[0, 0] = s_prop
        v_prop = mu.potential(s_sys, potential_energy_ev=u_dw(s_prop), temp_k=t_ref)
        d_eff = beta_ref * (
            (u_dw(s_prop) + v_prop) - (u_dw(s_val) + ev_cur.bias_energy_ev)
        )
        if d_eff <= 0.0 or rng.random() < math.exp(max(-d_eff, -700.0)):
            s_val = s_prop
            v_now = v_prop
        else:
            v_now = ev_cur.bias_energy_ev
        if st > 6000:
            s_traj.append(s_val)
            v_traj.append(v_now)

    s_arr = np.array(s_traj, dtype=np.float64)
    v_arr_dw = np.array(v_traj, dtype=np.float64)
    # Must freely cross the 5 k_B T barrier many times and converge Delta F_k!
    assert np.sum(s_arr > 0.5) > 2000 and np.sum(s_arr < -0.5) > 2000
    assert np.max(np.abs(mu.delta_f - df_umbrella_exact)) < 0.25, (
        f"OPESMultiumbrella Delta F_k mismatch: {mu.delta_f} vs exact {df_umbrella_exact}"
    )
    w_dw = mu.reweighting_weights(v_arr_dw)
    df_wells_est = -kbt * math.log(
        float(np.sum(w_dw[s_arr > 0])) / float(np.sum(w_dw[s_arr < 0]))
    )
    assert abs(df_wells_est - df_wells_exact) < 0.006, (
        f"OPESMultiumbrella reweighted dF={df_wells_est:.4f} eV vs exact {df_wells_exact:.4f} eV"
    )


# ============================================================================
# 5. Optional Zero-Bloat PLUMED Binding (C-ABI Shim + Error Handling)
# ============================================================================
def test_plumed_missing_library_raises_helpful_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify clear FileNotFoundError / ImportError when PLUMED is absent."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        gmd.PlumedBias("UNITS LENGTH=nm\n", lib_path=tmp_path / "nonexistent_plumed.so")

    monkeypatch.setattr(plumed_mod, "_discover_plumed_library", lambda _p=None: None)
    real_import = builtins.__import__

    def _block_plumed(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "plumed":
            raise ImportError("mocked absent plumed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_plumed)
    with pytest.raises(ImportError, match="PLUMED_KERNEL"):
        gmd.PlumedBias("d: DISTANCE ATOMS=1,2\n")


_MOCK_PLUMED_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int natoms;
  int step;
  int calc_calls;
  int noupdate_calls;
  int init_called;
  double timestep_ps;
  double kbt_kj;
  double energy_kj;
  double bias_kj;
  double last_box00_nm;
  double last_mass0;
  double last_charge0;
  const double* pos_nm;
  double* forces_kj_nm;
  double* virial_kj;
  char input_buf[256];
} MockPlumed;

void* plumed_plumedmain_create(void) {
  MockPlumed* m = (MockPlumed*)calloc(1, sizeof(MockPlumed));
  return (void*)m;
}

void plumed_plumedmain_finalize(void* ptr) {
  free(ptr);
}

static void eval_harmonic_nm(MockPlumed* m) {
  /* Exact harmonic restraint in PLUMED native units (nm, kJ/mol):
   *   V = 0.5 * k_nm * (r_nm - r0_nm)^2
   *   k_nm = 5000.0 kJ/(mol * nm^2), r0_nm = 0.150 nm (= 1.50 Angstrom)
   */
  const double k_nm = 5000.0;
  const double r0_nm = 0.150;
  if (!m->pos_nm || m->natoms < 2) {
    m->bias_kj = 0.0;
    return;
  }
  double dx = m->pos_nm[3] - m->pos_nm[0];
  double dy = m->pos_nm[4] - m->pos_nm[1];
  double dz = m->pos_nm[5] - m->pos_nm[2];
  double r = sqrt(dx * dx + dy * dy + dz * dz);
  if (r < 1e-15) r = 1e-15;
  double dr = r - r0_nm;
  m->bias_kj = 0.5 * k_nm * dr * dr;
  double dv_dr = k_nm * dr;
  double fx = -dv_dr * (dx / r);
  double fy = -dv_dr * (dy / r);
  double fz = -dv_dr * (dz / r);
  if (m->forces_kj_nm) {
    m->forces_kj_nm[0] -= fx;
    m->forces_kj_nm[1] -= fy;
    m->forces_kj_nm[2] -= fz;
    m->forces_kj_nm[3] += fx;
    m->forces_kj_nm[4] += fy;
    m->forces_kj_nm[5] += fz;
  }
  if (m->virial_kj) {
    /* Virial contribution W_{ab} = dr_a * F_{1,b} in kJ/mol */
    m->virial_kj[0] += dx * fx;
    m->virial_kj[1] += dx * fy;
    m->virial_kj[2] += dx * fz;
    m->virial_kj[3] += dy * fx;
    m->virial_kj[4] += dy * fy;
    m->virial_kj[5] += dy * fz;
    m->virial_kj[6] += dz * fx;
    m->virial_kj[7] += dz * fy;
    m->virial_kj[8] += dz * fz;
  }
}

void plumed_plumedmain_cmd(void* ptr, const char* key, const void* val) {
  MockPlumed* m = (MockPlumed*)ptr;
  if (!m || !key) return;
  if (strcmp(key, "setNatoms") == 0) {
    m->natoms = *(const int32_t*)val;
  } else if (strcmp(key, "setStep") == 0) {
    m->step = *(const int32_t*)val;
  } else if (strcmp(key, "setTimestep") == 0) {
    m->timestep_ps = *(const double*)val;
  } else if (strcmp(key, "setKbT") == 0) {
    m->kbt_kj = *(const double*)val;
  } else if (strcmp(key, "setEnergy") == 0) {
    m->energy_kj = *(const double*)val;
  } else if (strcmp(key, "setBox") == 0) {
    m->last_box00_nm = ((const double*)val)[0];
  } else if (strcmp(key, "setMasses") == 0) {
    m->last_mass0 = ((const double*)val)[0];
  } else if (strcmp(key, "setCharges") == 0) {
    m->last_charge0 = ((const double*)val)[0];
  } else if (strcmp(key, "setPositions") == 0) {
    m->pos_nm = (const double*)val;
  } else if (strcmp(key, "setForces") == 0) {
    m->forces_kj_nm = (double*)val;
  } else if (strcmp(key, "setVirial") == 0) {
    m->virial_kj = (double*)val;
  } else if (strcmp(key, "readInputLines") == 0 && val) {
    strncpy(m->input_buf, (const char*)val, sizeof(m->input_buf) - 1);
  } else if (strcmp(key, "init") == 0) {
    m->init_called = 1;
  } else if (strcmp(key, "calc") == 0) {
    m->calc_calls += 1;
    eval_harmonic_nm(m);
  } else if (strcmp(key, "performCalcNoUpdate") == 0) {
    m->noupdate_calls += 1;
    eval_harmonic_nm(m);
  } else if (strcmp(key, "getBias") == 0) {
    *(double*)val = m->bias_kj;
  } else if (strcmp(key, "getMockStats") == 0) {
    double* out = (double*)val;
    out[0] = (double)m->calc_calls;
    out[1] = (double)m->noupdate_calls;
    out[2] = m->last_box00_nm;
    out[3] = m->energy_kj;
    out[4] = m->last_mass0;
    out[5] = m->last_charge0;
    out[6] = m->timestep_ps;
    out[7] = m->kbt_kj;
  }
}
"""


@pytest.mark.skipif(
    shutil.which("gcc") is None, reason="Requires gcc to compile C-ABI PLUMED shim"
)
def test_plumed_bias_c_abi_unit_conversions_and_integration(tmp_path: Path) -> None:
    """Verify PlumedBias exact Å<->nm, eV<->kJ/mol, force & virial round-trips and MD/REMD integration."""
    c_file = tmp_path / "mock_plumed.c"
    so_file = tmp_path / "libplumedKernel.so"
    c_file.write_text(_MOCK_PLUMED_C_SRC, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", str(c_file), "-o", str(so_file), "-lm"],
        check=True,
    )

    sys_d = _make_diatomic(k_bond=4.0, r0=1.50, r_init=1.80)
    # Tilt bond slightly along (x, y) to verify off-diagonal virial symmetry too!
    sys_d.positions[1] = sys_d.positions[0] + np.array(
        [1.44, 1.08, 0.0], dtype=np.float64
    )  # r = 1.80 A
    r_ang = 1.80
    r_nm = 0.180
    dr_nm = r_nm - 0.150  # 0.030 nm
    k_nm = 5000.0  # kJ / (mol * nm^2)
    u_in_ev = -2.35

    with gmd.PlumedBias(
        "d: DISTANCE ATOMS=1,2\nRESTRAINT ARG=d AT=0.15 KAPPA=5000\n",
        dt_fs=0.5,
        temp_k=300.0,
        log_file=tmp_path / "plumed.log",
        lib_path=so_file,
    ) as pb:
        # 1. Static evaluation uses `performCalcNoUpdate` (zero updates!)
        ev_static = pb.evaluate(
            sys_d, potential_energy_ev=u_in_ev, temp_k=300.0, step=7
        )
        stats = np.zeros(8, dtype=np.float64)
        pb.cmd("getMockStats", stats)
        assert stats[0] == 0.0 and stats[1] == 1.0  # 0 calc, 1 performCalcNoUpdate
        assert math.isclose(stats[2], 18.0 * 0.1, rel_tol=1e-12)  # box 18 A -> 1.8 nm
        assert math.isclose(
            stats[3], u_in_ev * EV_TO_KJ_MOL, rel_tol=1e-12
        )  # energy eV -> kJ/mol
        assert sys_d.masses is not None
        assert math.isclose(stats[4], float(sys_d.masses[0]), rel_tol=1e-12)  # mass amu
        assert math.isclose(stats[5], 0.45, rel_tol=1e-12)  # charge e
        assert math.isclose(stats[6], 0.0005, rel_tol=1e-12)  # dt 0.5 fs -> 0.0005 ps
        assert math.isclose(stats[7], BOLTZ_EV * 300.0 * EV_TO_KJ_MOL, rel_tol=1e-12)

        # 2. Exact energy, force, and virial round-trip verification
        expected_v_ev = (0.5 * k_nm * dr_nm * dr_nm) * KJ_MOL_TO_EV
        assert math.isclose(ev_static.bias_energy_ev, expected_v_ev, rel_tol=1e-12)

        u_vec = (sys_d.positions[1] - sys_d.positions[0]) / r_ang
        # Force on atom 1 in kJ/(mol*nm) = -k_nm * dr_nm * u_vec -> convert to eV/A via * (KJ_MOL_TO_EV * 0.1)
        expected_f1_ev_ang = (-k_nm * dr_nm * u_vec) * (KJ_MOL_TO_EV * 0.1)
        assert np.allclose(
            ev_static.bias_forces_ev_ang[1], expected_f1_ev_ang, rtol=1e-12, atol=1e-14
        )
        assert np.allclose(
            ev_static.bias_forces_ev_ang[0], -expected_f1_ev_ang, rtol=1e-12, atol=1e-14
        )

        # Verify analytical forces against central finite differences of PlumedBias.potential!
        h = 1e-6
        for ax in range(3):
            sp = sys_d.copy()
            sm = sys_d.copy()
            sp.positions[1, ax] += h
            sm.positions[1, ax] -= h
            vp = pb.potential(sp, potential_energy_ev=u_in_ev, temp_k=300.0)
            vm = pb.potential(sm, potential_energy_ev=u_in_ev, temp_k=300.0)
            f_fd = -(vp - vm) / (2.0 * h)
            assert abs(ev_static.bias_forces_ev_ang[1, ax] - f_fd) < 1e-7

        # Verify Voigt-6 virial conversion (`kJ/mol` -> `eV`): W_ab = dr_nm_a * f1_kj_nm_b * KJ_MOL_TO_EV
        assert ev_static.virial_ev is not None and ev_static.virial_ev.shape == (6,)
        dr_vec_nm = (sys_d.positions[1] - sys_d.positions[0]) * 0.1
        f1_kj_nm = -k_nm * dr_nm * u_vec
        w_3x3_ev = np.outer(dr_vec_nm, f1_kj_nm) * KJ_MOL_TO_EV
        expected_voigt = np.array(
            [
                w_3x3_ev[0, 0],
                w_3x3_ev[1, 1],
                w_3x3_ev[2, 2],
                w_3x3_ev[0, 1],
                w_3x3_ev[0, 2],
                w_3x3_ev[1, 2],
            ]
        )
        assert np.allclose(ev_static.virial_ev, expected_voigt, rtol=1e-12, atol=1e-14)

        # 3. End-to-end MD + CompositeBias + Biased REMD with PlumedBias
        if _has_core_lib():
            combo = pb + gmd.FlatBottomWall(
                gmd.CV.distance(0, 1), k_spring=20.0, lower=1.1, upper=2.2
            )
            res_md = gmd.run_enhanced_md(
                sys_d,
                "topology",
                combo,
                steps=80,
                warmup_steps=20,
                temp=300.0,
                device="cpu",
                seed=501,
            )
            assert res_md.bias_potential_ev.size > 0
            pb.cmd("getMockStats", stats)
            assert stats[0] >= 80.0  # active MD called `calc`!

            # Biased REMD clones PlumedBias cleanly per replica and cross-evaluates statically
            remd_pb = gmd.run_replica_exchange_remd(
                sys_d,
                "topology",
                temperatures_k=[300.0, 400.0],
                biases=pb,
                n_exchanges=5,
                steps_per_exchange=20,
                equil_steps=10,
                device="cpu",
                seed=502,
            )
            assert len(remd_pb.final_systems) == 2
            assert remd_pb.bias_energy_traces is not None
            for b_rep in remd_pb.biases:
                if isinstance(b_rep, gmd.PlumedBias):
                    b_rep.close()
