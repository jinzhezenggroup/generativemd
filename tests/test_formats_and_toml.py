"""Unit tests for GenerativeMD 4-ecosystem I/O, C++ parser parity, TOML, and compat shims."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import generativemd as gmd
import numpy as np
import pytest


def test_backward_compat_gqc_potentials_shim() -> None:
    import importlib.util

    import gqc_potentials

    assert "sw" in gqc_potentials.__all__
    assert "reaxff" in gqc_potentials.__all__
    if importlib.util.find_spec("generativeqc") is not None:
        from gqc_potentials.sw import SW_PRESETS, load_and_trace_sw

        assert "si" in SW_PRESETS
        assert callable(load_and_trace_sw)


def test_extxyz_and_poscar_and_pdb_io(tmp_path: Path) -> None:
    # 1. Extended XYZ round-trip with velocities
    sys0 = gmd.System(
        symbols=["O", "H", "H"],
        positions=np.array([[1.0, 2.0, 3.0], [1.96, 2.0, 3.0], [0.76, 2.93, 3.0]]),
        box=(12.0, 13.0, 14.0),
        velocities=np.array([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.1], [0.2, 0.1, -0.2]]),
    )
    xyz_p = tmp_path / "model.xyz"
    sys0.write_extxyz(xyz_p)
    sys1 = gmd.load(xyz_p)
    assert sys1.symbols == ["O", "H", "H"]
    np.testing.assert_allclose(sys1.box, [12.0, 13.0, 14.0])
    np.testing.assert_allclose(sys1.positions, sys0.positions, atol=1e-8)
    assert sys1.velocities is not None
    np.testing.assert_allclose(sys1.velocities, sys0.velocities, atol=1e-8)

    # 2. VASP5 POSCAR (Direct fractional coordinates)
    poscar = tmp_path / "POSCAR"
    poscar.write_text(
        "Cubic SiC\n"
        "1.0\n"
        "4.36 0.0 0.0\n"
        "0.0 4.36 0.0\n"
        "0.0 0.0 4.36\n"
        "Si C\n"
        "1 1\n"
        "Direct\n"
        "0.0 0.0 0.0\n"
        "0.25 0.25 0.25\n",
        encoding="utf-8",
    )
    sys_p = gmd.load(poscar)
    assert sys_p.symbols == ["Si", "C"]
    np.testing.assert_allclose(sys_p.box, [4.36, 4.36, 4.36])
    np.testing.assert_allclose(sys_p.positions[1], [1.09, 1.09, 1.09])

    # 3. PDB with CRYST1
    pdb = tmp_path / "water.pdb"
    pdb.write_text(
        "CRYST1   15.000   15.000   15.000  90.00  90.00  90.00 P 1           1\n"
        "ATOM      1  OW  SOL     1       1.000   2.000   3.000  1.00  0.00           O\n"
        "ATOM      2  HW1 SOL     1       1.957   2.000   3.000  1.00  0.00           H\n"
        "END\n",
        encoding="utf-8",
    )
    sys_pdb = gmd.load(pdb)
    assert sys_pdb.symbols == ["O", "H"]
    assert sys_pdb.pbc == (True, True, True)
    np.testing.assert_allclose(sys_pdb.box, [15.0, 15.0, 15.0])


def _write_sample_gromacs(tmp_path: Path) -> tuple[Path, Path]:
    gro = tmp_path / "butane2.gro"
    top = tmp_path / "butane2.top"
    coords_nm = [
        (0.200, 0.200, 0.200),
        (0.353, 0.200, 0.200),
        (0.404, 0.345, 0.200),
        (0.557, 0.345, 0.230),
        (1.000, 1.000, 1.000),
        (1.153, 1.000, 1.000),
        (1.204, 1.145, 1.000),
        (1.357, 1.145, 1.030),
    ]
    gro_lines = ["Two united-atom butane chains", f"{len(coords_nm):5d}"]
    for idx, (x, y, z) in enumerate(coords_nm, 1):
        resnr = 1 if idx <= 4 else 2
        gro_lines.append(f"{resnr:5d}BUT  {'C' + str((idx - 1) % 4 + 1):>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    gro_lines.append("   2.50000   2.50000   2.50000")
    gro.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    top.write_text(
        "[ defaults ]\n"
        "1  2  yes  0.5  0.83333333\n\n"
        "[ atomtypes ]\n"
        "CT3  15.035  0.0  A  0.375  0.815\n"
        "CT2  14.027  0.0  A  0.395  0.382\n\n"
        "[ moleculetype ]\n"
        "BUT  3\n\n"
        "[ atoms ]\n"
        "1  CT3  1  BUT  C1  1  -0.12\n"
        "2  CT2  1  BUT  C2  1   0.12\n"
        "3  CT2  1  BUT  C3  1   0.12\n"
        "4  CT3  1  BUT  C4  1  -0.12\n\n"
        "[ bonds ]\n"
        "1  2  1  0.153  224262.4\n"
        "2  3  1  0.153  224262.4\n"
        "3  4  1  0.153  224262.4\n\n"
        "[ angles ]\n"
        "1  2  3  1  112.7  488.273\n"
        "2  3  4  1  112.7  488.273\n\n"
        "[ dihedrals ]\n"
        "1  2  3  4  1  0.0  6.6944  3\n\n"
        "[ molecules ]\n"
        "BUT  2\n",
        encoding="utf-8",
    )
    return gro, top


def _write_sample_amber(tmp_path: Path) -> tuple[Path, Path]:
    prmtop = tmp_path / "chain4.prmtop"
    inpcrd = tmp_path / "chain4.inpcrd"
    # 4-atom chain (1-2-3-4) with 1 bond type, 1 angle type, 1 proper dihedral (generating 1-4 pair 0-3).
    q_e = [-0.15, 0.15, 0.15, -0.15]
    q_amb = [q * 18.2223 for q in q_e]
    # sigma = 3.5 A, eps = 0.10 kcal/mol -> A = 4*eps*sig^12, B = 4*eps*sig^6
    sig, eps = 3.5, 0.10
    lj_a = 4.0 * eps * (sig**12)
    lj_b = 4.0 * eps * (sig**6)

    pointers = [0] * 32
    pointers[0] = 4  # NATOM
    pointers[1] = 1  # NTYPES
    pointers[2] = 0  # NBONH
    pointers[3] = 3  # MBONA
    pointers[4] = 0  # NTHETH
    pointers[5] = 2  # MTHETA
    pointers[6] = 0  # NPHIH
    pointers[7] = 1  # MPHIA

    prmtop.write_text(
        "%VERSION  VERSION_STAMP = V0001.000\n"
        "%FLAG POINTERS\n%FORMAT(10I8)\n"
        + " ".join(str(x) for x in pointers)
        + "\n%FLAG ATOM_NAME\n%FORMAT(20a4)\nC1  C2  C3  C4  \n"
        "%FLAG CHARGE\n%FORMAT(5E16.8)\n"
        + " ".join(f"{q:.10E}" for q in q_amb)
        + "\n%FLAG ATOMIC_NUMBER\n%FORMAT(10I8)\n6 6 6 6\n"
        "%FLAG MASS\n%FORMAT(5E16.8)\n12.011 12.011 12.011 12.011\n"
        "%FLAG ATOM_TYPE_INDEX\n%FORMAT(10I8)\n1 1 1 1\n"
        "%FLAG NUMBER_EXCLUDED_ATOMS\n%FORMAT(10I8)\n3 2 1 1\n"
        "%FLAG NONBONDED_PARM_INDEX\n%FORMAT(10I8)\n1\n"
        "%FLAG BOND_FORCE_CONSTANT\n%FORMAT(5E16.8)\n310.0\n"
        "%FLAG BOND_EQUIL_VALUE\n%FORMAT(5E16.8)\n1.526\n"
        "%FLAG ANGLE_FORCE_CONSTANT\n%FORMAT(5E16.8)\n63.0\n"
        "%FLAG ANGLE_EQUIL_VALUE\n%FORMAT(5E16.8)\n1.966986\n"
        "%FLAG DIHEDRAL_FORCE_CONSTANT\n%FORMAT(5E16.8)\n1.40\n"
        "%FLAG DIHEDRAL_PERIODICITY\n%FORMAT(5E16.8)\n3.0\n"
        "%FLAG DIHEDRAL_PHASE\n%FORMAT(5E16.8)\n0.0\n"
        "%FLAG SCEE_SCALE_FACTOR\n%FORMAT(5E16.8)\n1.2\n"
        "%FLAG SCNB_SCALE_FACTOR\n%FORMAT(5E16.8)\n2.0\n"
        f"%FLAG LENNARD_JONES_ACOEF\n%FORMAT(5E16.8)\n{lj_a:.10E}\n"
        f"%FLAG LENNARD_JONES_BCOEF\n%FORMAT(5E16.8)\n{lj_b:.10E}\n"
        "%FLAG BONDS_WITHOUT_HYDROGEN\n%FORMAT(10I8)\n0 3 1  3 6 1  6 9 1\n"
        "%FLAG ANGLES_WITHOUT_HYDROGEN\n%FORMAT(10I8)\n0 3 6 1  3 6 9 1\n"
        "%FLAG DIHEDRALS_WITHOUT_HYDROGEN\n%FORMAT(10I8)\n0 3 6 9 1\n"
        "%FLAG EXCLUDED_ATOMS_LIST\n%FORMAT(10I8)\n2 3 4  3 4  4  0\n",
        encoding="utf-8",
    )
    inpcrd.write_text(
        "4-atom test chain\n"
        "    4\n"
        "  2.0000000  2.0000000  2.0000000  3.5260000  2.0000000  2.0000000\n"
        "  4.0500000  3.4300000  2.0000000  5.5700000  3.4300000  2.3500000\n"
        " 24.0000000 24.0000000 24.0000000 90.0000000 90.0000000 90.0000000\n",
        encoding="utf-8",
    )
    return prmtop, inpcrd


def test_gromacs_and_amber_and_gpumd_importers(tmp_path: Path) -> None:
    gro, top = _write_sample_gromacs(tmp_path)
    sys_gmx = gmd.load(gro, topology=top)
    assert sys_gmx.n_atoms == 8
    np.testing.assert_allclose(sys_gmx.box, [25.0, 25.0, 25.0])
    assert sys_gmx.topology is not None
    assert sys_gmx.topology.n_bonds == 6
    assert sys_gmx.topology.n_angles == 4
    assert sys_gmx.topology.n_dihedrals == 2
    assert sys_gmx.topology.n_pairs14 == 2  # 1-4 pair (0,3) and (4,7)
    assert sys_gmx.topology.n_exclusions == 12  # 6 exclusions per 4-atom chain

    prmtop, inpcrd = _write_sample_amber(tmp_path)
    sys_amb = gmd.load(inpcrd, topology=prmtop)
    assert sys_amb.n_atoms == 4
    np.testing.assert_allclose(sys_amb.box, [24.0, 24.0, 24.0])
    assert sys_amb.topology is not None
    assert sys_amb.topology.n_bonds == 3
    assert sys_amb.topology.n_angles == 2
    assert sys_amb.topology.n_dihedrals == 1
    assert sys_amb.topology.n_pairs14 == 1
    np.testing.assert_allclose(sys_amb.topology.charges, [-0.15, 0.15, 0.15, -0.15], atol=1e-10)
    np.testing.assert_allclose(sys_amb.topology.sigma, [3.5, 3.5, 3.5, 3.5], atol=1e-8)
    np.testing.assert_allclose(sys_amb.topology.pairs14_scales[0], [0.5, 1.0 / 1.2], atol=1e-10)

    # GPUMD run.in -> gmd.toml converter
    run_in = tmp_path / "run.in"
    run_in.write_text(
        "potential nep.txt\n"
        "velocity 300\n"
        "time_step 1.0\n"
        "ensemble nvt_ber 300 300 100\n"
        "dump_thermo 50\n"
        "dump_exyz 200\n"
        "run 5000\n",
        encoding="utf-8",
    )
    toml_txt = gmd.convert_gpumd_run_in(run_in, compiled_bundle="nep_si.so")
    assert 'bundle = "nep_si.so"' in toml_txt
    assert 'ensemble = "nvt_csvr"' in toml_txt
    assert "steps = 5000" in toml_txt


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ host compiler not installed")
def test_cpp_header_parsers_match_python_importers(tmp_path: Path) -> None:
    """Compile and run a host C++17 check verifying gmd_toml.hpp & gmd_formats.hpp match Python."""
    repo_root = Path(__file__).resolve().parents[1]
    gro, top = _write_sample_gromacs(tmp_path)
    prmtop, inpcrd = _write_sample_amber(tmp_path)
    py_gmx = gmd.load(gro, topology=top)
    py_amb = gmd.load(inpcrd, topology=prmtop)

    toml_file = tmp_path / "sim.toml"
    toml_file.write_text(
        "[system]\n"
        f'file = "{gro}"\n'
        f'topology = "{top}"\n'
        "pbc = [true, true, true]\n\n"
        "[[stage]]\n"
        'name = "equil"\n'
        'ensemble = "nvt_csvr"\n'
        "steps = 10_000\n"
        'dump = { file = "out.dcd", every = 50 }\n',
        encoding="utf-8",
    )

    cpp_src = tmp_path / "check_io.cpp"
    cpp_src.write_text(
        '#include "gmd_formats.hpp"\n'
        '#include "gmd_toml.hpp"\n'
        "#include <cassert>\n"
        "#include <cmath>\n"
        "#include <iomanip>\n"
        "#include <iostream>\n"
        "int main(int argc, char** argv) {\n"
        "  assert(argc == 6);\n"
        "  std::cout << std::setprecision(17);\n"
        "  auto doc = gmd::parse_toml_file(argv[1]);\n"
        '  assert(doc.table_arrays["stage"].size() == 1);\n'
        '  assert(doc.table_arrays["stage"][0]["steps"].as_int() == 10000);\n'
        '  assert(doc.table_arrays["stage"][0]["dump"].tbl["every"].as_int() == 50);\n'
        "  auto g = gmd::read_gromacs(argv[2], argv[3]);\n"
        "  auto a = gmd::read_amber(argv[4], argv[5]);\n"
        '  std::cout << g.n_atoms << " " << g.bond_atoms.size()/2 << " " << g.pairs14_atoms.size()/2\n'
        '            << " " << g.bond_params[0] << " " << g.angle_params[0] << " " << g.dihedral_params[0]\n'
        '            << " " << a.n_atoms << " " << a.charges[0] << " " << a.sigma[0] << " " << a.epsilon[0]\n'
        '            << " " << a.bond_params[0] << " " << a.pairs14_scales[1] << "\\n";\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "check_io"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{repo_root / 'include'}",
            f"-I{repo_root / 'src'}",
            str(cpp_src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    out = subprocess.check_output(
        [str(exe), str(toml_file), str(gro), str(top), str(prmtop), str(inpcrd)],
        text=True,
    ).split()
    vals = [float(x) for x in out]
    assert int(vals[0]) == py_gmx.n_atoms
    assert int(vals[1]) == py_gmx.topology.n_bonds
    assert int(vals[2]) == py_gmx.topology.n_pairs14
    assert math.isclose(vals[3], py_gmx.topology.bond_params[0, 0], rel_tol=1e-12)
    assert math.isclose(vals[4], py_gmx.topology.angle_params[0, 0], rel_tol=1e-12)
    assert math.isclose(vals[5], py_gmx.topology.dihedral_params[0, 0], rel_tol=1e-12)
    assert int(vals[6]) == py_amb.n_atoms
    assert math.isclose(vals[7], py_amb.topology.charges[0], rel_tol=1e-12)
    assert math.isclose(vals[8], py_amb.topology.sigma[0], rel_tol=1e-12)
    assert math.isclose(vals[9], py_amb.topology.epsilon[0], rel_tol=1e-12)
    assert math.isclose(vals[10], py_amb.topology.bond_params[0, 0], rel_tol=1e-12)
    assert math.isclose(vals[11], py_amb.topology.pairs14_scales[0, 1], rel_tol=1e-12)
