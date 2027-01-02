"""Smoke tests verifying documentation integrity, TOML templates, and runnable examples."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
DOCS_DIR = REPO_ROOT / "docs"


def _load_example_module(filename: str) -> ModuleType:
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_core_lib() -> bool:
    from generativemd.core.simulation import _find_core_lib

    return _find_core_lib() is not None


def test_docs_toctree_targets_exist() -> None:
    """Every page referenced in docs/index.md and .readthedocs.yaml must exist on disk."""
    rtd_cfg = REPO_ROOT / ".readthedocs.yaml"
    assert rtd_cfg.is_file(), "Missing .readthedocs.yaml at repository root"
    rtd_text = rtd_cfg.read_text(encoding="utf-8")
    assert "version: 2" in rtd_text
    assert "configuration: docs/conf.py" in rtd_text
    assert "requirements: docs/requirements.txt" in rtd_text

    expected_pages = [
        "index.md",
        "getting-started/installation.md",
        "getting-started/quickstart.md",
        "getting-started/ecosystems.md",
        "guide/gqc-coupling.md",
        "guide/benchmarks.md",
        "guide/potentials.md",
        "guide/dmff-and-fep.md",
        "guide/thermal-and-mechanics.md",
        "guide/pimd.md",
        "guide/enhanced-sampling.md",
        "guide/post-processing.md",
        "guide/parallel-and-hpc.md",
        "reference/supported-methods.md",
        "reference/cli-and-toml.md",
        "reference/units-and-conventions.md",
        "reference/python-api.md",
        "zh/guide.md",
    ]
    for rel in expected_pages:
        page = DOCS_DIR / rel
        assert page.is_file(), f"Missing documentation file: {page}"
        assert page.stat().st_size > 200, (
            f"Documentation file unexpectedly empty: {page}"
        )


def test_example_toml_templates_valid_in_python_and_cpp17(tmp_path: Path) -> None:
    """Verify all examples/*.toml files parse cleanly in both tomllib and C++17 gmd_toml.hpp."""
    toml_files = sorted(EXAMPLES_DIR.glob("*.toml"))
    assert len(toml_files) >= 2

    for tf in toml_files:
        parsed = tomllib.loads(tf.read_text(encoding="utf-8"))
        assert "system" in parsed and "potential" in parsed and "stage" in parsed
        assert len(parsed["stage"]) >= 2

    if shutil.which("g++") is not None:
        cpp_src = tmp_path / "verify_example_toml.cpp"
        cpp_src.write_text(
            '#include "gmd_toml.hpp"\n'
            "#include <cassert>\n"
            "int main(int argc, char** argv) {\n"
            "  for (int i = 1; i < argc; ++i) {\n"
            "    auto doc = gmd::parse_toml_file(argv[i]);\n"
            '    assert(doc.tables.count("system") == 1);\n'
            '    assert(doc.tables.count("potential") == 1);\n'
            '    assert(doc.table_arrays["stage"].size() >= 2);\n'
            "  }\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        exe = tmp_path / "verify_example_toml"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'include'}",
                f"-I{REPO_ROOT / 'src' / 'io'}",
                str(cpp_src),
                "-o",
                str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe), *(str(p) for p in toml_files)], check=True)


def test_setup_gqc_compiler_links_pth_file(tmp_path: Path) -> None:
    """Verify setup_gqc_compiler validates layout and writes generativemd_gqc_compiler.pth."""
    from generativemd.core.compiler import setup_gqc_compiler

    fake_gqc = tmp_path / "fake_gqc"
    (fake_gqc / "python" / "generativeqc" / "mlip").mkdir(parents=True)
    (fake_gqc / "python" / "generative_compiler").mkdir(parents=True)
    fake_site = tmp_path / "site_packages"

    pth = setup_gqc_compiler(src_dir=fake_gqc, pth_dir=fake_site)
    assert pth == fake_site / "generativemd_gqc_compiler.pth"
    assert pth.read_text(encoding="utf-8").strip() == str(fake_gqc / "python")


def test_auto_generated_method_catalog_and_per_potential_docs(tmp_path: Path) -> None:
    """Verify AST & live registry catalog covers every potential/analyzer/CV/bias and per-potential docs."""
    from generativemd.catalog import (
        catalog_counts,
        discover_analyzers,
        discover_biases,
        discover_cvs,
        discover_potentials,
        generate_potential_docs,
        render_catalog_markdown,
        sync_readme_catalog,
    )
    from generativemd.potentials import POTENTIAL_MODULES

    pots = discover_potentials()
    assert {p.name for p in pots} == set(POTENTIAL_MODULES)
    assert len(pots) == 19
    by_name = {p.name: p for p in pots}
    # Live AST preset extraction checks
    assert "sio2_bks" in by_name["buckingham"].presets
    assert "airebo" in by_name["rebo"].presets
    assert "fe" in by_name["eam_fs"].presets
    assert "pbe" in by_name["dftd3"].presets
    assert "r2scan" in by_name["dftd4"].presets

    counts = catalog_counts()
    assert counts["n_potentials"] == 19
    assert counts["n_mlips"] == 2
    assert counts["n_forcefields"] == 15
    assert counts["n_dispersion"] == 2
    assert counts["n_analyzers"] == len(discover_analyzers()) >= 13
    assert counts["n_cvs"] == len(discover_cvs()) >= 8
    assert counts["n_biases"] == len(discover_biases()) >= 9

    md_zh = render_catalog_markdown("potentials", lang="zh")
    assert "`deepmd`" in md_zh and "`vashishta`" in md_zh

    generated = generate_potential_docs(tmp_path / "potentials")
    names = {p.name for p in generated}
    assert {"index.md", "torch_mlip.md", "jax_mlip.md"} <= names
    for mod_name in POTENTIAL_MODULES:
        assert f"{mod_name}.md" in names
    deepmd_doc = (tmp_path / "potentials" / "deepmd.md").read_text(encoding="utf-8")
    assert "load_and_trace_deepmd" in deepmd_doc
    lj_doc = (tmp_path / "potentials" / "lj.md").read_text(encoding="utf-8")
    assert '"ar"' in lj_doc
    assert sync_readme_catalog(REPO_ROOT / "README.md", check_only=True)


def test_auto_generated_kernels_c_api_cli_toml_and_python_api() -> None:
    """Verify live introspection for kernels, C ABI headers, CLI/TOML, and Python API modules."""
    from generativemd.catalog import (
        catalog_counts,
        discover_c_api,
        discover_compiled_kernel_groups,
        discover_cpp_cli_flags,
        discover_gpumd_keywords,
        discover_module_api_members,
        discover_py_cli,
        discover_toml_schema,
        render_catalog_markdown,
    )

    # 1. Compiled kernel codegen groups (all 12 groups across TensorIR & low_ir)
    groups = discover_compiled_kernel_groups()
    assert len(groups) == 12
    by_target = {g.target: g for g in groups}
    assert by_target["indexed"].ir_layer == "TensorIR"
    assert by_target["indexed"].kernel_count >= 9
    assert by_target["loops"].ir_layer == "TensorIR + low_ir"
    assert "Apple Metal" in by_target["loops"].hardware_targets
    assert "WGSL" in by_target["lowir_water_nb"].hardware_targets
    assert by_target["lowir_water_nb"].ir_layer == "low_ir"
    assert by_target["lowir_water_nb"].kernel_count >= 19

    md_kernels = render_catalog_markdown("kernels")
    for target in ("indexed", "loops", "pairs", "lowir_ops", "lowir_water_nb"):
        assert f"`{target}`" in md_kernels

    # 2. Public C ABI headers & exported functions
    c_headers = discover_c_api()
    header_names = {h.header for h in c_headers}
    assert {
        "gmd_c_api.h",
        "gmd_abi.h",
        "gmd_types.h",
        "gmd_engine_api.h",
        "gmd_parallel_api.h",
        "gmd_sampling_api.h",
    } <= header_names
    all_c_funcs = {fn.name for h in c_headers for fn in h.functions}
    assert {
        "gmd_api_version",
        "gmd_engine_create",
        "gmd_engine_run_stage",
        "gmd_comm_create",
        "gmd_pimd_run",
        "gmd_run_toml_file",
    } <= all_c_funcs

    md_c_api = render_catalog_markdown("c-api")
    assert "`gmd_engine_create`" in md_c_api
    assert "`generativemd/gmd_c_api.h`" in md_c_api

    # 3. CLI (`gmd` + `gmd-py`) & `gmd.toml` schema + GPUMD keywords
    py_cmds = {c.name for c in discover_py_cli()}
    assert {
        "setup-compiler",
        "compile",
        "run",
        "from-gpumd",
        "convert",
        "sync-docs",
    } <= py_cmds
    cpp_flags = {f for opt in discover_cpp_cli_flags() for f in opt.flags}
    assert {
        "--model",
        "--data",
        "--constraints",
        "--progress-every",
        "--pme",
    } <= cpp_flags
    toml_pairs = {(e.section, e.key) for e in discover_toml_schema()}
    assert ("[system]", "file") in toml_pairs
    assert ("[potential]", "constraints") in toml_pairs
    assert ("[execution]", "device") in toml_pairs
    assert ("[distributed]", "halo_layers") in toml_pairs
    assert ("[[stage]] (MD & Minimization)", "ensemble") in toml_pairs
    assert ("[[stage]] (thermal_nemd)", "temp_hot") in toml_pairs
    assert ("[[stage]] (pimd / rpmd / trpmd / cmd)", "n_beads") in toml_pairs
    assert {"potential", "ensemble", "minimize", "run"} <= set(
        discover_gpumd_keywords()
    )

    md_cli_toml = render_catalog_markdown("cli-toml")
    assert "`gmd-py compile`" in md_cli_toml
    assert "`--constraints`" in md_cli_toml
    assert "`[potential]`" in md_cli_toml

    # 4. Auto-introspected Python API member lists (no manual `:members:` drift)
    py_api_text = (DOCS_DIR / "reference" / "python-api.md").read_text(encoding="utf-8")
    assert "{gmd-automodule}" in py_api_text
    assert ":members:" not in py_api_text
    assert {"System", "Topology", "canonicalize_cell", "load"} <= set(
        discover_module_api_members("generativemd.core.system")
    )
    assert {"potential", "qmmm", "QMMMConfig", "PotentialBundle"} <= set(
        discover_module_api_members("generativemd.core.compiler")
    )
    assert {"Simulation", "ProgressEvent", "NVE", "CSVR", "NVT", "NPT"} <= set(
        discover_module_api_members("generativemd.core.simulation")
    )

    counts = catalog_counts()
    assert counts["n_kernel_groups"] == 12
    assert counts["n_compiled_kernels"] >= 100
    assert counts["n_c_headers"] >= 6
    assert counts["n_c_functions"] >= 60


def test_example_04_conp_qeq_and_alchemical_mbar_cpu() -> None:
    """Pure-Python QEq + Softcore FEP + MBAR example runs on any CI machine."""
    ex04 = _load_example_module("04_pimd_sampling_and_fep.py")
    qeq, mbar = ex04.demo_conp_qeq_and_alchemical_mbar()
    assert abs(float(qeq.charges[0] - qeq.charges[1])) > 0.1
    assert abs(float(qeq.charges[2] + qeq.charges[3])) < 1e-12
    assert mbar.converged


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_examples_01_and_04_end_to_end_cpu_md() -> None:
    """Execute Quickstart MD + Analyzer Pipeline and PIMD + WT-MetaD examples end-to-end."""
    ex01 = _load_example_module("01_quickstart_md_and_analysis.py")
    res = ex01.main(device="cpu", steps_prod=80)
    assert res["rdf"].g_r.size == 80
    assert res["mean_nearest_neighbor_dist"] > 2.5

    ex04 = _load_example_module("04_pimd_sampling_and_fep.py")
    pimd_res = ex04.demo_quantum_pimd()
    assert pimd_res.mean_potential_ev > 0.05  # quantum ZPE >> classical 0.0129 eV
    enh_res = ex04.demo_enhanced_sampling_metad()
    assert enh_res.cv_values.shape == (300, 2)


def test_default_precision_is_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default compilation precision must be IEEE fp32 across Python API, CLI, and generated docs."""
    import inspect

    import generativemd as gmd
    import generativemd.cli as cli_mod
    from generativemd.catalog import generate_potential_docs

    assert inspect.signature(gmd.potential).parameters["precision"].default == "fp32"
    assert (
        inspect.signature(gmd.torch_potential).parameters["precision"].default == "fp32"
    )
    assert (
        inspect.signature(gmd.jax_potential).parameters["precision"].default == "fp32"
    )

    captured: dict[str, object] = {}

    class _FakeBundle:
        so_path = Path("fake.so")
        weights_path = None
        so_paths = (Path("fake.so"),)
        weights_paths = (None,)

    def _fake_potential(target: str, **kwargs: object) -> _FakeBundle:
        captured["target"] = target
        captured.update(kwargs)
        return _FakeBundle()

    monkeypatch.setattr(cli_mod, "potential", _fake_potential)
    assert cli_mod.main(["compile", "DPA4C-Air.pt"]) == 0
    assert captured["precision"] == "fp32"

    generate_potential_docs(tmp_path / "potentials")
    deepmd_doc = (tmp_path / "potentials" / "deepmd.md").read_text(encoding="utf-8")
    assert 'precision="fp32"' in deepmd_doc
    assert 'precision = "fp32"' in deepmd_doc
    assert "fp16" not in deepmd_doc


def test_deepmd_pb_dispatch_without_deepmd_runtime(tmp_path: Path) -> None:
    """Verify .pb frontend inference, missing-file handling, and invalid .pb diagnostics without deepmd/torch."""
    from generativemd.core.compiler import _infer_frontend
    from generativemd.potentials.mlip.deepmd import load_and_trace_deepmd

    # Frontend auto-inference covers .pb, uppercase .PB, and .pt2.
    assert _infer_frontend("models/legacy.pb") == ("deepmd", "models/legacy.pb")
    assert _infer_frontend("models/LEGACY.PB") == ("deepmd", "models/LEGACY.PB")
    assert _infer_frontend("models/dpa4c.pt2") == ("deepmd", "models/dpa4c.pt2")

    # Missing .pb raises FileNotFoundError before extension dispatch.
    with pytest.raises(FileNotFoundError):
        load_and_trace_deepmd(tmp_path / "missing.pb")

    subdir = tmp_path / "nested"
    subdir.mkdir()
    for fname in ("legacy_tf_se_atten_v2.pb", "LEGACY_TF.PB"):
        pb_file = subdir / fname
        pb_file.write_bytes(b"not-a-pickle-or-zip")

        with pytest.raises((ValueError, RuntimeError)) as exc_info:
            load_and_trace_deepmd(pb_file)
        msg = str(exc_info.value)
        assert (
            "Failed to parse TensorFlow frozen graph" in msg
            or "does not contain DeePMD output nodes" in msg
            or "pip install -U generative-compiler" in msg
        )
