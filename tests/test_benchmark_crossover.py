"""CPU smoke and report-generation tests for scripts/benchmark_dd_crossover.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_bench_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "benchmark_dd_crossover", REPO_ROOT / "scripts" / "benchmark_dd_crossover.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_crossover_benchmark_cpu_smoke_and_report_regeneration(tmp_path: Path) -> None:
    """Verify end-to-end JSON capture, parity, crossover detection, and Markdown regeneration."""
    import subprocess
    import sys

    from generativemd.core.simulation import _find_core_lib

    if _find_core_lib() is None:
        pytest.skip("Requires built libgmd_core.so")

    script = REPO_ROOT / "scripts" / "benchmark_dd_crossover.py"
    json_out = tmp_path / "dd_bench.json"
    md_out = tmp_path / "dd_bench.md"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--workloads",
            "topology",
            "--device",
            "cpu",
            "--modes",
            "direct,brick1,brick2,slab2_phys",
            "--sizes",
            "16,32",
            "--steps",
            "10",
            "--warmup",
            "2",
            "--repeats",
            "2",
            "--output",
            str(json_out),
            "--markdown",
            str(md_out),
        ],
        check=True,
        timeout=60,
    )
    assert json_out.is_file() and md_out.is_file()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert "environment" in data and "git_commit" in data["environment"]
    wl = data["workloads"]["topology"]
    assert len(wl["sizes"]) == 2
    for sz_data in wl["sizes"].values():
        modes = sz_data["modes"]
        assert "direct" in modes and "brick1" in modes and "brick2" in modes
        assert "skipped_reason" in modes["slab2_phys"]
        for m in ("brick1", "brick2"):
            assert modes[m]["parity_vs_direct"]["pe_abs_diff_ev"] < 1e-10
            assert modes[m]["parity_vs_direct"]["force_max_abs_diff_ev_ang"] < 1e-10
            assert modes[m]["parity_vs_direct"]["virial_max_abs_diff_ev"] < 1e-10
            assert modes[m]["nve_drift_mev_per_atom_max"] < 1.0

    # Verify --from-json regenerates identical Markdown report without re-running simulations.
    md_regen = tmp_path / "dd_bench_regen.md"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--from-json",
            str(json_out),
            "--markdown",
            str(md_regen),
        ],
        check=True,
        timeout=30,
    )
    md_text = md_regen.read_text(encoding="utf-8")
    assert md_text == md_out.read_text(encoding="utf-8")
    assert "Crossover Summary" in md_text

    # Verify explicit "No crossover observed" reporting on synthetic non-crossing data.
    mod = _load_bench_module()
    synth = {
        "environment": data["environment"],
        "workloads": {
            "sw": {
                "sizes": {
                    "64": {
                        "modes": {
                            "direct": {
                                "steady_state_ms_per_step": {
                                    "median": 0.30,
                                    "iqr": 0.01,
                                },
                                "warm_non_rebuild_ms_per_step": {
                                    "median": 0.28,
                                    "iqr": 0.01,
                                },
                                "rebuild_migration_ms_per_rebuild": {
                                    "median": 0.50,
                                    "iqr": 0.02,
                                },
                            },
                            "slab2_same": {
                                "steady_state_ms_per_step": {
                                    "median": 0.47,
                                    "iqr": 0.02,
                                },
                                "warm_non_rebuild_ms_per_step": {
                                    "median": 0.45,
                                    "iqr": 0.02,
                                },
                                "rebuild_migration_ms_per_rebuild": {
                                    "median": 0.80,
                                    "iqr": 0.03,
                                },
                            },
                        }
                    }
                }
            }
        },
    }
    synth_md = mod.render_markdown_report(synth)
    assert "No crossover observed" in synth_md
