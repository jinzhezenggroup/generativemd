"""Tests for single-file universal (`target='both'` / `'universal'`) CPU+CUDA MLIP bundles."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import types
from pathlib import Path

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_core_lib


def _elf_needed_libs(so_path: Path) -> list[str]:
    readelf = shutil.which("readelf")
    if readelf:
        out = subprocess.check_output([readelf, "-d", str(so_path)], text=True)
        libs = []
        for line in out.splitlines():
            if "(NEEDED)" in line and "[" in line and "]" in line:
                libs.append(line.split("[", 1)[1].split("]", 1)[0])
        return libs
    out = subprocess.check_output(["ldd", str(so_path)], text=True)
    return [line.strip().split()[0] for line in out.splitlines() if line.strip()]


def _compile_cap_mock_so(tmp_path: Path, name: str, cap_expr: str) -> Path:
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler not available")
    inc_dir = Path(__file__).resolve().parents[1] / "include"
    src = tmp_path / f"{name}.cpp"
    so = tmp_path / f"{name}.so"
    src.write_text(
        f"""
#include <cstdint>
#include "generativeqc/c_api/mlip_cuda.h"
namespace {{
struct Ctx {{ int ok = 1; }};
static const char* kTypes[] = {{"Ar"}};
static const gqc_mlip_cuda_info_t kInfo = {{
    GQC_MLIP_CUDA_ABI_VERSION,
    {cap_expr},
    5.0,
    1,
    kTypes,
    "{name}",
    "{name}",
    "fp64",
    0,
    ""
}};
}}
extern "C" {{
const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) {{ return &kInfo; }}
int32_t gqc_mlip_cuda_create(const char*, gqc_mlip_cuda_handle_t* out) {{
  *out = reinterpret_cast<gqc_mlip_cuda_handle_t>(new Ctx());
  return 0;
}}
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t h) {{ delete reinterpret_cast<Ctx*>(h); }}
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
                                  double*, double*, double*, double*, void*) {{ return -2; }}
int32_t gqc_mlip_cuda_eval_device_async(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
                                        double*, double*, double*, int32_t, double*, void*) {{ return -2; }}
int32_t gqc_mlip_cuda_eval_host(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_host_view_t*,
                                double*, double*, double* h_etotal, double* h_virial6) {{
  if (h_etotal) *h_etotal = -1.25;
  if (h_virial6) {{ for (int c = 0; c < 6; ++c) h_virial6[c] = 0.0; }}
  return 0;
}}
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t) {{ return ""; }}
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{inc_dir}", str(src), "-o", str(so)],
        check=True,
    )
    return so


def test_target_both_and_universal_routing_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify target='both'/'universal' normalization, cache isolation, CLI flag, and routing."""
    from generativemd import cli
    from generativemd.core import compiler

    assert compiler._resolve_compile_target("both") == "both"
    assert compiler._resolve_compile_target("universal") == "both"
    monkeypatch.setenv("GMD_COMPILE_TARGET", "universal")
    assert compiler._resolve_compile_target(None) == "both"
    monkeypatch.delenv("GMD_COMPILE_TARGET", raising=False)

    # CLI accepts --target both and --target universal
    captured: dict[str, object] = {}

    def _fake_pot(spec, **kwargs):
        captured["spec"] = spec
        captured.update(kwargs)
        return gmd.PotentialBundle(so_paths=(tmp_path / "dummy.so",))

    monkeypatch.setattr(cli, "potential", _fake_pot)
    assert cli.main(["compile", "dftd3:pbe", "--precision", "fp64", "--target", "both"]) == 0
    assert captured["target"] == "both"
    assert cli.main(["compile", "dftd3:pbe", "--precision", "fp64", "--target", "universal"]) == 0
    assert captured["target"] == "universal"

    # Mock generative_compiler.mlip.universal_export and verify custom_potential routes cleanly
    calls: list[dict[str, object]] = []
    fake_univ = types.ModuleType("generative_compiler.mlip.universal_export")

    class _FakeArt:
        def __init__(self, so_path: Path):
            self.so_path = so_path
            self.weights_path = None

    def _fake_compile_univ(traced, spec, out_dir, **kwargs):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        so = out / f"{kwargs['model_id']}.so"
        so.write_bytes(b"ELF_MOCK_UNIVERSAL")
        calls.append(kwargs)
        return _FakeArt(so)

    fake_univ.compile_mlip_universal_bundle = _fake_compile_univ  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "generative_compiler.mlip.universal_export", fake_univ)
    monkeypatch.setattr(compiler, "_compiler_supports_fp64_cuda", lambda: True)

    def _pair_fn(r, xp):
        return 0.1 * r * r

    pb = gmd.custom_potential(
        _pair_fn,
        rcut=4.0,
        species=["Ar"],
        precision="fp64",
        target="universal",
        cuda_archs=("120",),
        cache_dir=tmp_path / "cache",
    )
    assert pb.so_path is not None and pb.so_path.is_file()
    assert "_both_" in str(pb.so_path.parent)
    assert len(calls) == 1
    assert calls[0]["precision_mode"] == "fp64"
    assert calls[0]["cuda_archs"] == ("120",)

    # Missing universal_export produces actionable ImportError
    monkeypatch.setitem(sys.modules, "generative_compiler.mlip.universal_export", None)
    with pytest.raises(ImportError, match="universal_export"):
        gmd.custom_potential(
            _pair_fn,
            rcut=4.0,
            species=["Ar"],
            precision="fp64",
            target="both",
            cuda_archs=("120",),
            cache_dir=tmp_path / "cache2",
        )


@pytest.mark.core_lib
def test_cpu_engine_accepts_native_cpu_universal_and_rejects_cuda_only(tmp_path: Path) -> None:
    """CpuEngine accepts universal .so (CAP_NATIVE_CPU) and rejects CUDA-only .so."""
    assert has_core_lib()
    s = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]], dtype=np.float64),
        box=(12.0, 12.0, 12.0),
        pbc=(True, True, True),
    )

    # 1. CUDA-only .so (DEVICE_EVAL | HOST_EVAL without NATIVE_CPU) rejected on device='cpu'
    cuda_only_so = _compile_cap_mock_so(
        tmp_path,
        "mock_cuda_only",
        "GQC_MLIP_CUDA_CAP_DEVICE_EVAL | GQC_MLIP_CUDA_CAP_HOST_EVAL | GQC_MLIP_CUDA_CAP_VIRIAL",
    )
    with pytest.raises(RuntimeError, match="compiled for CUDA only"):
        gmd.Simulation(
            s.copy(),
            gmd.PotentialBundle(so_paths=(cuda_only_so,), include_topology=False),
            device="cpu",
        )

    # 2. Universal .so (DEVICE_EVAL | HOST_EVAL | NATIVE_CPU) runs cleanly on device='cpu'
    univ_so = _compile_cap_mock_so(
        tmp_path,
        "mock_universal",
        "GQC_MLIP_CUDA_CAP_DEVICE_EVAL | GQC_MLIP_CUDA_CAP_HOST_EVAL | "
        "GQC_MLIP_CUDA_CAP_NATIVE_CPU | GQC_MLIP_CUDA_CAP_VIRIAL",
    )
    with gmd.Simulation(
        s.copy(),
        gmd.PotentialBundle(so_paths=(univ_so,), include_topology=False),
        device="cpu",
    ) as sim:
        e, f, _ = sim.eval()
        assert e == pytest.approx(-1.25)
        assert f.shape == (2, 3)


@pytest.mark.core_lib
@pytest.mark.skipif(
    importlib.util.find_spec("generative_compiler.mlip.universal_export") is None
    or shutil.which("nvcc") is None,
    reason="Requires generative-compiler with universal_export and nvcc",
)
def test_end_to_end_universal_dftd3_zero_cuda_deps_and_cpu_eval(tmp_path: Path) -> None:
    """Compile real target='both' FP64 DFT-D3(0), verify zero CUDA DT_NEEDED, and run on CpuEngine."""
    assert has_core_lib()
    pot = gmd.potential(
        "dftd3:pbe",
        species=["C", "H"],
        damping="zero",
        rcut=8.0,
        r_cn_cut=6.0,
        switching=False,
        precision="fp64",
        target="both",
        cuda_archs=("120",),
        cache_dir=tmp_path / "univ_cache",
    )
    assert pot.so_path is not None and pot.so_path.is_file()
    needed = _elf_needed_libs(pot.so_path)
    assert not any("cuda" in lib.lower() or "cublas" in lib.lower() for lib in needed), needed

    pos = np.array(
        [[4.0, 4.0, 4.0], [5.4, 4.1, 4.05], [7.2, 4.5, 4.2], [4.8, 5.7, 4.3]],
        dtype=np.float64,
    )
    sys_d3 = gmd.System(
        symbols=["C", "C", "H", "H"],
        positions=pos,
        box=(30.0, 30.0, 30.0),
        pbc=(False, False, False),
    )
    with gmd.Simulation(sys_d3, pot, device="cpu") as sim:
        e_cpu, f_cpu, _ = sim.eval()
        assert e_cpu < 0.0 and np.all(np.isfinite(f_cpu))
