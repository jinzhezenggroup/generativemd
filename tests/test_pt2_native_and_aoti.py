"""Tests for native 3-tier ``.pt2`` / ``.pte`` loading and Pure AOTInductor C++17 adapter."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from generativemd.potentials.mlip._pt2_aoti import (
    _c_str,
    build_aoti_pt2_bundle,
    inspect_pt2_file,
)

if TYPE_CHECKING:
    from importlib.machinery import ModuleSpec


def _build_synthetic_aoti_pt2(
    out_path: Path,
    *,
    device: str = "cpu",
    mixed_types: bool = True,
    sel: list[int] | None = None,
    pair_exclude_types: list[list[int]] | None = None,
    embed_dpmodel_stub: bool = False,
) -> Path:
    """Export a tiny dense-nlist DeePMD-schema model via PyTorch AOTInductor into ``out_path``."""
    torch = pytest.importorskip("torch")
    resolved_sel = sel if sel is not None else ([16] if mixed_types else [8, 8])
    nnei = sum(resolved_sel)

    class MiniDensePairModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rcut = 5.0

        def forward(
            self,
            extended_coord: torch.Tensor,  # (1, nall, 3) float64
            extended_atype: torch.Tensor,  # (1, nall) int64
            nlist: torch.Tensor,  # (1, nloc, nnei) int64
            mapping: torch.Tensor,  # (1, nall) int64
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            del extended_atype, mapping
            nloc = nlist.shape[1]
            nall = extended_coord.shape[1]
            nnei_cur = nlist.shape[2]
            mask = nlist >= 0
            safe_idx = torch.clamp(nlist, min=0)
            flat_idx = safe_idx.reshape(1, nloc * nnei_cur, 1).expand(
                1, nloc * nnei_cur, 3
            )
            nbr_r = torch.gather(extended_coord, 1, flat_idx).reshape(
                1, nloc, nnei_cur, 3
            )
            cen_r = extended_coord[:, :nloc, :].unsqueeze(2)
            rij = nbr_r - cen_r
            r2 = (rij * rij).sum(dim=-1)
            r = torch.sqrt(r2 + 1e-12)
            u = torch.clamp(1.0 - r / self.rcut, min=0.0)
            m_f = mask.to(extended_coord.dtype)
            e_pair = 0.5 * (u * u * u) * m_f
            atom_e = e_pair.sum(dim=-1, keepdim=True)
            total_e = atom_e.sum(dim=1)
            coeff = (-1.5 / self.rcut) * (u * u) * m_f / r
            dE_drij = coeff.unsqueeze(-1) * rij
            f_cen = dE_drij.sum(dim=2)
            f_ext = torch.cat(
                [
                    f_cen,
                    torch.zeros(
                        (1, nall - nloc, 3),
                        dtype=extended_coord.dtype,
                        device=extended_coord.device,
                    ),
                ],
                dim=1,
            )
            f_ext = f_ext.scatter_add(
                1,
                flat_idx,
                (-dE_drij).reshape(1, nloc * nnei_cur, 3),
            )
            vir_pair = -rij.unsqueeze(-1) * dE_drij.unsqueeze(-2)
            vir_redu = vir_pair.sum(dim=(1, 2)).reshape(1, 1, 9)
            atom_vir = torch.zeros(
                (1, nall, 1, 9),
                dtype=extended_coord.dtype,
                device=extended_coord.device,
            )
            mask_out = torch.ones(
                (1, nloc), dtype=torch.int32, device=extended_coord.device
            )
            return (
                atom_e,
                mask_out,
                total_e,
                f_ext.unsqueeze(2),
                atom_vir,
                vir_redu,
            )

    mod = MiniDensePairModel().eval().to(device)
    c0 = torch.randn(1, 5, 3, dtype=torch.float64, device=device)
    a0 = torch.tensor([[0, 1, 1, 0, 1]], dtype=torch.int64, device=device)
    n0 = torch.full((1, 3, nnei), -1, dtype=torch.int64, device=device)
    n0[0, 0, 0] = 1
    n0[0, 1, 0] = 0
    m0 = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.int64, device=device)
    nloc_d = torch.export.Dim("nloc", min=2)
    nall_d = torch.export.Dim("nall", min=2)
    ep = torch.export.export(
        mod,
        (c0, a0, n0, m0),
        dynamic_shapes=({1: nall_d}, {1: nall_d}, {1: nloc_d}, {1: nall_d}),
    )
    meta: dict[str, object] = {
        "type_map": ["O", "H"],
        "rcut": 5.0,
        "sel": resolved_sel,
        "nnei": nnei,
        "mixed_types": mixed_types,
        "dim_fparam": 0,
        "dim_aparam": 0,
        "dim_chg_spin": 0,
        "has_default_fparam": False,
        "default_fparam": None,
        "has_default_chg_spin": False,
        "default_chg_spin": None,
        "is_spin": False,
        "has_message_passing": False,
        "output_keys": [
            "energy",
            "mask",
            "energy_redu",
            "energy_derv_r",
            "energy_derv_c",
            "energy_derv_c_redu",
        ],
    }
    if pair_exclude_types:
        meta["pair_exclude_types"] = pair_exclude_types
    raw_out = out_path.with_suffix(".raw.pt2")
    torch._inductor.aoti_compile_and_package(ep, package_path=str(raw_out))
    with zipfile.ZipFile(raw_out, "r") as zin, zipfile.ZipFile(out_path, "w") as zout:
        for name in zin.namelist():
            zout.writestr(name, zin.read(name))
        zout.writestr("model/extra/metadata.json", json.dumps(meta))
        if embed_dpmodel_stub:
            zout.writestr("model/extra/model.json", json.dumps({"model": {}}))
    raw_out.unlink(missing_ok=True)
    return out_path


def test_pt2_classification_security_and_error_guards(tmp_path: Path) -> None:
    # Verify C++ string literal encoder safely handles non-BMP Unicode & control chars
    lit = _c_str('path/with "quotes"\n😀')
    assert lit.startswith('"') and lit.endswith('"')
    assert "\\u" not in lit and "\n" not in lit

    # Untrusted AOTI_DEVICE_KEY path traversal must be rejected!
    evil_dev = tmp_path / "evil_dev.pt2"
    with zipfile.ZipFile(evil_dev, "w") as zf:
        zf.writestr("m/data/aotinductor/model/x.wrapper.so", b"\x7fELF")
        zf.writestr(
            "m/data/aotinductor/model/x.wrapper_metadata.json",
            json.dumps({"AOTI_DEVICE_KEY": "../../tmp/pwn"}),
        )
        zf.writestr(
            "m/extra/metadata.json",
            json.dumps(
                {
                    "type_map": ["O"],
                    "rcut": 5.0,
                    "sel": [4],
                    "output_keys": ["energy_redu", "energy_derv_r"],
                }
            ),
        )
    with pytest.raises(ValueError, match="Unsupported AOTI_DEVICE_KEY"):
        build_aoti_pt2_bundle(evil_dev, cache_dir=tmp_path)

    # Synthetic CUDA AOTI archive (no extra/model.json)
    cuda_aoti = tmp_path / "cuda_only.pt2"
    with zipfile.ZipFile(cuda_aoti, "w") as zf:
        zf.writestr("m/data/aotinductor/model/x.wrapper.so", b"\x7fELF")
        zf.writestr(
            "m/data/aotinductor/model/x.wrapper_metadata.json",
            json.dumps({"AOTI_DEVICE_KEY": "cuda"}),
        )
        zf.writestr(
            "m/extra/metadata.json",
            json.dumps(
                {
                    "type_map": ["O", "H"],
                    "rcut": 5.0,
                    "sel": [16],
                    "nnei": 16,
                    "mixed_types": True,
                    "output_keys": [
                        "energy",
                        "mask",
                        "energy_redu",
                        "energy_derv_r",
                        "energy_derv_c",
                        "energy_derv_c_redu",
                    ],
                }
            ),
        )

    info = inspect_pt2_file(cuda_aoti)
    assert info.kind == "aoti"
    assert info.aoti_device_key == "cuda"

    with pytest.raises(ValueError, match="compiled for CUDA"):
        build_aoti_pt2_bundle(cuda_aoti, target="cpu", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="universal"):
        build_aoti_pt2_bundle(cuda_aoti, target="both", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Unsupported compilation target"):
        build_aoti_pt2_bundle(cuda_aoti, target="typo", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="pure AOTInductor"):
        gmd.potential(cuda_aoti, backend="compiler", target="cpu", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Unsupported .pt2/.pte backend"):
        gmd.potential(cuda_aoti, backend="invalid", cache_dir=tmp_path)
    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        gmd.potential(
            cuda_aoti, backend="aoti", target="cuda", bogus_kw=1, cache_dir=tmp_path
        )

    # Unsupported non-dense lower_input_kind and dim_aparam > 0 fail cleanly
    canon_aoti = tmp_path / "canonical.pt2"
    with zipfile.ZipFile(canon_aoti, "w") as zf:
        zf.writestr("m/data/aotinductor/model/x.wrapper.so", b"\x7fELF")
        zf.writestr(
            "m/data/aotinductor/model/x.wrapper_metadata.json",
            json.dumps({"AOTI_DEVICE_KEY": "cpu"}),
        )
        zf.writestr(
            "m/extra/metadata.json",
            json.dumps(
                {
                    "type_map": ["O", "H"],
                    "rcut": 5.0,
                    "sel": [16],
                    "nnei": 16,
                    "lower_input_kind": "dpa_canonical",
                    "output_keys": ["energy_redu", "energy_derv_r"],
                }
            ),
        )
    with pytest.raises(NotImplementedError, match="dense-nlist"):
        build_aoti_pt2_bundle(canon_aoti, target="cpu", cache_dir=tmp_path)

    aparam_aoti = tmp_path / "aparam.pt2"
    with zipfile.ZipFile(aparam_aoti, "w") as zf:
        zf.writestr("m/data/aotinductor/model/x.wrapper.so", b"\x7fELF")
        zf.writestr(
            "m/data/aotinductor/model/x.wrapper_metadata.json",
            json.dumps({"AOTI_DEVICE_KEY": "cpu"}),
        )
        zf.writestr(
            "m/extra/metadata.json",
            json.dumps(
                {
                    "type_map": ["O", "H"],
                    "rcut": 5.0,
                    "sel": [16],
                    "nnei": 16,
                    "dim_aparam": 2,
                    "output_keys": ["energy_redu", "energy_derv_r"],
                }
            ),
        )
    with pytest.raises(NotImplementedError, match="dim_aparam"):
        build_aoti_pt2_bundle(aparam_aoti, target="cpu", cache_dir=tmp_path)

    # Unsafe ZIP traversal member must fail closed
    evil = tmp_path / "evil.pt2"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("m/data/aotinductor/model/x.wrapper.so", b"\x7fELF")
        zf.writestr("m/data/aotinductor/model/../../escape.so", b"bad")
        zf.writestr(
            "m/extra/metadata.json",
            json.dumps(
                {
                    "type_map": ["O"],
                    "rcut": 5.0,
                    "sel": [4],
                    "output_keys": ["energy_redu", "energy_derv_r"],
                }
            ),
        )
    with pytest.raises(ValueError, match="Unsafe traversal"):
        build_aoti_pt2_bundle(evil, target="cpu", cache_dir=tmp_path)

    # Zero-PyTorch import hygiene: inspect_pt2_file must never import torch!
    repo_py = str(Path(__file__).resolve().parents[1] / "python")
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from generativemd.potentials.mlip._pt2_aoti import inspect_pt2_file\n"
        f"info = inspect_pt2_file({str(cuda_aoti)!r})\n"
        "assert info.kind == 'aoti' and info.aoti_device_key == 'cuda'\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{repo_py}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_py
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Zero-torch inspect failed:\n{proc.stderr}"


def test_tier1_exported_program_pt2_pte_and_custom_op_cache_separation(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("generative_compiler.pt2_export")
    torch.manual_seed(11)

    class PairMLIP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(2, 4)
            self.fc1 = torch.nn.Linear(5, 8)
            self.fc2 = torch.nn.Linear(8, 1)

        def forward(
            self,
            edge_vec: torch.Tensor,
            dst_idx: torch.Tensor,
            src_idx: torch.Tensor,
            dst_type: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            r = torch.sqrt((edge_vec * edge_vec).sum(dim=-1, keepdim=True) + 1e-6)
            env = torch.clamp(1.0 - r / 5.0, min=0.0) ** 2
            feat = torch.cat(
                [r, self.emb(dst_type)[dst_idx] + self.emb(dst_type)[src_idx]], dim=-1
            )
            e_edge = self.fc2(torch.tanh(self.fc1(feat))).squeeze(-1) * env.squeeze(-1)
            atom_e = torch.zeros((dst_type.shape[0],), dtype=edge_vec.dtype).index_add(
                0, dst_idx, e_edge
            )
            return atom_e.sum(), atom_e

    mod = PairMLIP().eval().double()
    e_dim = torch.export.Dim("E", min=1)
    n_dim = torch.export.Dim("N", min=2)
    ep = torch.export.export(
        mod,
        (
            torch.randn(6, 3, dtype=torch.float64),
            torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
            torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.long),
            torch.tensor([0, 1, 1], dtype=torch.long),
        ),
        dynamic_shapes=({0: e_dim}, {0: e_dim}, {0: e_dim}, {0: n_dim}),
    )

    pos = np.array(
        [[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [0.76, 1.93, 1.0]], dtype=np.float64
    )
    sys_w = gmd.System(
        symbols=["O", "H", "H"],
        positions=pos,
        box=np.array([15.0, 15.0, 15.0], dtype=np.float64),
        pbc=(True, True, True),
    )

    for suffix in (".pt2", ".pte"):
        ep_path = tmp_path / f"pair mlip{suffix}"  # space tests tag sanitization!
        torch.export.save(
            ep,
            str(ep_path),
            extra_files={
                "metadata.json": json.dumps({"rcut": 5.0, "type_map": ["O", "H"]})
            },
        )
        assert inspect_pt2_file(ep_path).kind == "exported_program"
        with pytest.raises(ValueError, match="without a compiled AOTInductor"):
            gmd.potential(ep_path, backend="aoti", cache_dir=tmp_path)
        with pytest.raises(TypeError, match="Unexpected keyword argument"):
            gmd.potential(ep_path, target="cpu", bogus=123, cache_dir=tmp_path)

        pot = gmd.potential(ep_path, target="cpu", precision="fp64", cache_dir=tmp_path)
        sim = gmd.Simulation(sys_w, pot, device="cpu")
        e_gmd = sim.potential_energy
        f_gmd = sim.forces

        pos_t = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
        di = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        si = torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.long)
        dt = torch.tensor([0, 1, 1], dtype=torch.long)
        e_ref, _ = mod(pos_t[si] - pos_t[di], di, si, dt)
        e_ref.backward()
        assert pos_t.grad is not None
        f_ref = -pos_t.grad.numpy()

        assert abs(e_gmd - e_ref.item()) < 1e-10
        np.testing.assert_allclose(f_gmd, f_ref, rtol=1e-10, atol=1e-10)
        sim.run(3)
        assert np.isfinite(sim.potential_energy)

    # Verify custom_op_handlers fingerprint separation (no stale cache hit!)
    ep_pt2 = tmp_path / "pair mlip.pt2"
    pot_base = gmd.potential(ep_pt2, target="cpu", precision="fp64", cache_dir=tmp_path)
    pot_custom = gmd.potential(
        ep_pt2,
        target="cpu",
        precision="fp64",
        cache_dir=tmp_path,
        custom_op_handlers={
            "aten.tanh": lambda low, node, args, by_name: (
                low.as_symbolic(by_name["self"]) * 0.5
            )
        },
    )
    assert pot_custom.so_path != pot_base.so_path
    e_base = gmd.Simulation(sys_w, pot_base, device="cpu").potential_energy
    e_custom = gmd.Simulation(sys_w, pot_custom, device="cpu").potential_energy
    assert abs(e_custom - e_base) > 1e-4


def test_tier3_pure_aoti_pbc_ghosts_forces_virial_per_type_excl_and_tier2_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Mixed-types pure AOTI under tight periodic PBC (6.0 A < 2*rcut=10.0 A):
    #    verify energy, ALL 18 force components, AND virial stress against central FD!
    pt2_path = _build_synthetic_aoti_pt2(tmp_path / "mini_aoti.pt2", device="cpu")
    assert inspect_pt2_file(pt2_path).kind == "aoti"

    pot = gmd.potential(pt2_path, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="fixed type_map"):
        gmd.potential(pt2_path, species=["H", "O"], cache_dir=tmp_path)

    box = np.array([6.0, 6.0, 6.0], dtype=np.float64)
    pos = np.array(
        [
            [0.5, 0.5, 0.5],
            [1.46, 0.5, 0.5],
            [0.26, 1.43, 0.5],
            [3.5, 3.5, 3.5],
            [4.46, 3.5, 3.5],
            [3.26, 4.43, 3.5],
        ],
        dtype=np.float64,
    )
    syms = ["O", "H", "H", "O", "H", "H"]
    sim = gmd.Simulation(
        gmd.System(symbols=syms, positions=pos, box=box, pbc=(True, True, True)),
        pot,
        device="cpu",
    )
    e0 = sim.potential_energy
    f0 = sim.forces.copy()

    eps = 1e-6
    for i in range(len(pos)):
        for d in range(3):
            pp = pos.copy()
            pp[i, d] += eps
            pm = pos.copy()
            pm[i, d] -= eps
            ep_val = gmd.Simulation(
                gmd.System(symbols=syms, positions=pp, box=box, pbc=(True, True, True)),
                pot,
                device="cpu",
            ).potential_energy
            em_val = gmd.Simulation(
                gmd.System(symbols=syms, positions=pm, box=box, pbc=(True, True, True)),
                pot,
                device="cpu",
            ).potential_energy
            f_fd = -(ep_val - em_val) / (2.0 * eps)
            assert abs(f0[i, d] - f_fd) < 1e-7

    # Check isotropic pressure / virial via box strain: W_xx + W_yy + W_zz = -dE/d(ln L)
    # Using direct C ABI eval_host with zero-initialized unit scales (tests 0.0 -> 1.0 default!)
    # and nlocal == 0 graceful zero return!
    lib = ctypes.CDLL(str(pot.so_path))

    class HostView(ctypes.Structure):
        _fields_ = [
            ("nlocal", ctypes.c_int32),
            ("nall", ctypes.c_int32),
            ("inum", ctypes.c_int32),
            ("ilist", ctypes.c_void_p),
            ("numneigh", ctypes.c_void_p),
            ("firstneigh", ctypes.c_void_p),
            ("neigh_mask", ctypes.c_int32),
            ("x", ctypes.c_void_p),
            ("type", ctypes.c_void_p),
            ("ghost_owner", ctypes.c_void_p),
            ("coord_to_angstrom", ctypes.c_double),
            ("energy_from_ev", ctypes.c_double),
            ("force_from_ev_ang", ctypes.c_double),
            ("virial_from_ev", ctypes.c_double),
            ("compute_energy", ctypes.c_int32),
            ("compute_virial", ctypes.c_int32),
            ("newton_pair", ctypes.c_int32),
            ("total_charge", ctypes.c_double),
            ("spin_multiplicity", ctypes.c_double),
        ]

    lib.gqc_mlip_cuda_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gqc_mlip_cuda_eval_host.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(HostView),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gqc_mlip_cuda_destroy.argtypes = [ctypes.c_void_p]
    h = ctypes.c_void_p()
    assert lib.gqc_mlip_cuda_create(None, ctypes.byref(h)) == 0

    # nlocal == 0 returns 0 cleanly
    et0 = ctypes.c_double(99.0)
    v0 = (ctypes.c_double * 6)(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    hv_zero = HostView(nlocal=0, nall=0, inum=0)
    assert (
        lib.gqc_mlip_cuda_eval_host(
            h, ctypes.byref(hv_zero), None, None, ctypes.byref(et0), v0
        )
        == 0
    )
    assert et0.value == 0.0 and all(x == 0.0 for x in v0)

    # Non-periodic 3-atom water with zero-initialized unit scales -> tests 0.0->1.0 default AND virial FD!
    wpos = np.ascontiguousarray(pos[:3], dtype=np.float64)
    wtyp = np.array([0, 1, 1], dtype=np.int32)
    wown = np.array([0, 1, 2], dtype=np.int32)
    wil = np.array([0, 1, 2], dtype=np.int32)
    wnn = np.array([2, 2, 2], dtype=np.int32)
    rows = [
        np.array([1, 2], dtype=np.int32),
        np.array([0, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    ]
    fn_ptrs = (ctypes.c_void_p * 3)(*[r.ctypes.data for r in rows])

    def _eval_w(coords: np.ndarray) -> tuple[float, np.ndarray]:
        c_arr = np.ascontiguousarray(coords, dtype=np.float64)
        f_buf = np.zeros_like(c_arr)
        et = ctypes.c_double(0.0)
        vir = (ctypes.c_double * 6)()
        hv = HostView(
            nlocal=3,
            nall=3,
            inum=3,
            ilist=wil.ctypes.data,
            numneigh=wnn.ctypes.data,
            firstneigh=ctypes.addressof(fn_ptrs),
            x=c_arr.ctypes.data,
            type=wtyp.ctypes.data,
            ghost_owner=wown.ctypes.data,
            compute_energy=1,
            compute_virial=1,
            # Intentionally 0.0 to verify default -> 1.0!
        )
        assert (
            lib.gqc_mlip_cuda_eval_host(
                h, ctypes.byref(hv), f_buf.ctypes.data, None, ctypes.byref(et), vir
            )
            == 0
        )
        return et.value, np.array(list(vir), dtype=np.float64)

    _, vir6 = _eval_w(wpos)
    # Finite-difference diagonal virial W_aa = -dE/d(strain_aa)
    for a in range(3):
        sp = np.eye(3)
        sp[a, a] += eps
        sm = np.eye(3)
        sm[a, a] -= eps
        v_fd = -(_eval_w(wpos @ sp.T)[0] - _eval_w(wpos @ sm.T)[0]) / (2.0 * eps)
        assert abs(vir6[a] - v_fd) < 1e-7
    lib.gqc_mlip_cuda_destroy(h)

    sim.run(5)
    assert np.isfinite(sim.potential_energy) and abs(e0) > 0.0

    # 2. Per-type nlist (mixed_types=False, sel=[8, 8]) + pair_exclude_types=[[1, 1]] (exclude H-H)
    per_type_pt2 = _build_synthetic_aoti_pt2(
        tmp_path / "per_type_excl.pt2",
        device="cpu",
        mixed_types=False,
        sel=[8, 8],
        pair_exclude_types=[[1, 1]],
    )
    pot_pt = gmd.potential(per_type_pt2, cache_dir=tmp_path)
    # Pure H-H dimer must have ZERO energy due to pair_exclude_types=[[1, 1]]!
    hh_sys = gmd.System(
        symbols=["H", "H"],
        positions=np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float64),
        box=np.array([15.0, 15.0, 15.0], dtype=np.float64),
        pbc=(True, True, True),
    )
    assert abs(gmd.Simulation(hh_sys, pot_pt, device="cpu").potential_energy) < 1e-14

    # 3. Tier 2 automatic fallback to AOTI when deepmd-kit is absent!
    hybrid_pt2 = _build_synthetic_aoti_pt2(
        tmp_path / "hybrid_stub.pt2", device="cpu", embed_dpmodel_stub=True
    )
    assert inspect_pt2_file(hybrid_pt2).kind == "deepmd_pt2_hybrid"
    orig_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if name == "deepmd":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    pot_fb = gmd.potential(hybrid_pt2, cache_dir=tmp_path)
    e_fb = gmd.Simulation(
        gmd.System(symbols=syms, positions=pos, box=box, pbc=(True, True, True)),
        pot_fb,
        device="cpu",
    ).potential_energy
    assert abs(e_fb - e0) < 1e-12


@pytest.mark.parametrize(
    "fixture_name",
    ["deeppot_dpa1.pt2", "deeppot_dpa2.pt2"],
)
def test_tier3_real_deepmd_pt2_stripped_pure_aoti(
    tmp_path: Path, fixture_name: str
) -> None:
    """Verify real DeePMD DPA1 (non-MP) and DPA2 (message-passing) pure AOTI .pt2 files."""
    torch = pytest.importorskip("torch")
    fixture_dir_env = os.environ.get("GMD_DEEPMD_FIXTURE_DIR")
    if fixture_dir_env:
        src = Path(fixture_dir_env) / fixture_name
    else:
        src = (
            Path(__file__).resolve().parents[2]
            / "deepmd-kit"
            / "source"
            / "tests"
            / "infer"
            / fixture_name
        )
    if not src.is_file():
        pytest.skip(f"Local DeePMD test fixture not present: {src}")

    pure_pt2 = tmp_path / f"pure_{fixture_name}"
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(pure_pt2, "w") as zout:
        for name in zin.namelist():
            if name.endswith("extra/model.json"):
                continue
            zout.writestr(name, zin.read(name))

    pot = gmd.potential(pure_pt2, cache_dir=tmp_path)
    pos = np.array(
        [[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [0.76, 1.93, 1.0]], dtype=np.float64
    )
    sys_w = gmd.System(
        symbols=["O", "H", "H"],
        positions=pos,
        box=np.array([15.0, 15.0, 15.0], dtype=np.float64),
        pbc=(True, True, True),
    )
    sim = gmd.Simulation(sys_w, pot, device="cpu")
    e_gmd = sim.potential_energy
    f_gmd = sim.forces

    m_ref = torch._inductor.aoti_load_package(str(src))
    c_t = torch.tensor(pos.reshape(1, 3, 3), dtype=torch.float64)
    a_t = torch.tensor([[0, 1, 1]], dtype=torch.int64)
    n_t = torch.full((1, 3, 30), -1, dtype=torch.int64)
    n_t[0, 0, 0] = 1
    n_t[0, 0, 1] = 2
    n_t[0, 1, 0] = 0
    n_t[0, 1, 1] = 2
    n_t[0, 2, 0] = 0
    n_t[0, 2, 1] = 1
    mp_t = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    ref = m_ref(c_t, a_t, n_t, mp_t)
    e_ref = ref["energy_redu"].item()
    f_ref = ref["energy_derv_r"].reshape(3, 3).numpy()

    assert abs(e_gmd - e_ref) < 1e-12
    np.testing.assert_allclose(f_gmd, f_ref, rtol=1e-12, atol=1e-12)
    sim.run(3)
    assert np.isfinite(sim.potential_energy)
