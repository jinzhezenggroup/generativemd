"""Tests for single-file universal (`target='both'` / `'universal'`) CPU+CUDA MLIP bundles."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_core_lib, has_cuda_gpu

if TYPE_CHECKING:
    from typing import Any


def _has_universal_export() -> bool:
    try:
        return (
            importlib.util.find_spec("generative_compiler.mlip.universal_export")
            is not None
        )
    except ModuleNotFoundError:
        return False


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
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            str(src),
            "-o",
            str(so),
        ],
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

    def _fake_pot(spec: str, **kwargs: Any) -> gmd.PotentialBundle:
        captured["spec"] = spec
        captured.update(kwargs)
        return gmd.PotentialBundle(so_paths=(tmp_path / "dummy.so",))

    monkeypatch.setattr(cli, "potential", _fake_pot)
    assert (
        cli.main(["compile", "dftd3:pbe", "--precision", "fp64", "--target", "both"])
        == 0
    )
    assert captured["target"] == "both"
    assert (
        cli.main(
            ["compile", "dftd3:pbe", "--precision", "fp64", "--target", "universal"]
        )
        == 0
    )
    assert captured["target"] == "universal"

    # Mock generative_compiler.mlip.universal_export for both export_mlip_universal (potential)
    # and compile_mlip_universal_bundle (custom_potential).
    calls_bundle: list[dict[str, object]] = []
    calls_export: list[dict[str, object]] = []
    fake_univ = types.ModuleType("generative_compiler.mlip.universal_export")

    class _FakeArt:
        def __init__(self, so_path: Path) -> None:
            self.so_path = so_path
            self.weights_path = None

    def _fake_compile_univ(
        traced: Any, spec: Any, out_dir: str | Path, **kwargs: Any
    ) -> _FakeArt:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        so = out / f"{kwargs['model_id']}.so"
        so.write_bytes(b"ELF_MOCK_UNIVERSAL")
        calls_bundle.append(kwargs)
        return _FakeArt(so)

    def _fake_export_univ(source: Any, out_dir: str | Path, **kwargs: Any) -> _FakeArt:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        so = out / f"{kwargs['model_id']}.so"
        so.write_bytes(b"ELF_MOCK_UNIVERSAL_EXPORT")
        calls_export.append({"source": source, **kwargs})
        return _FakeArt(so)

    fake_univ.compile_mlip_universal_bundle = _fake_compile_univ  # type: ignore[attr-defined]
    fake_univ.export_mlip_universal = _fake_export_univ  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "generative_compiler.mlip.universal_export", fake_univ
    )
    monkeypatch.setattr(compiler, "_compiler_supports_fp64_cuda", lambda: True)

    # 1. Fail-fast when nvcc is missing (before creating cache out_dir)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    empty_cache = tmp_path / "no_nvcc_cache"
    with pytest.raises(FileNotFoundError, match="nvcc"):
        gmd.potential(
            "dftd3:pbe",
            species=["C", "H"],
            precision="fp64",
            target="both",
            cuda_archs=("80",),
            cache_dir=empty_cache,
        )
    assert not empty_cache.exists()

    # 2. With nvcc available, potential(..., target="both") routes to export_mlip_universal
    #    and a second call with target="universal" hits the exact same _both_ cache entry!
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/nvcc" if name == "nvcc" else None
    )
    pot_both = gmd.potential(
        "dftd3:pbe",
        species=["C", "H"],
        precision="fp64",
        target="both",
        cuda_archs=("80",),
        cache_dir=tmp_path / "pot_cache",
    )
    assert pot_both.so_path is not None and pot_both.so_path.is_file()
    assert "_both_" in str(pot_both.so_path.parent)
    assert len(calls_export) == 1
    assert calls_export[0]["precision_mode"] == "fp64"
    assert calls_export[0]["weight_storage_dtype"] == "float64"
    assert calls_export[0]["edge_dtype"] == "float64"
    assert calls_export[0]["species"] == ("C", "H")
    assert calls_export[0]["cuda_archs"] == ("80",)

    pot_univ_cached = gmd.potential(
        "dftd3:pbe",
        species=["C", "H"],
        precision="fp64",
        target="universal",
        cuda_archs=("80",),
        cache_dir=tmp_path / "pot_cache",
    )
    assert pot_univ_cached.so_path == pot_both.so_path
    assert len(calls_export) == 1

    # 3. Missing universal_export produces actionable ImportError on potential()
    monkeypatch.setitem(sys.modules, "generative_compiler.mlip.universal_export", None)
    with pytest.raises(ImportError, match="universal_export"):
        gmd.potential(
            "dftd3:pbe",
            species=["C", "H"],
            precision="fp64",
            target="both",
            cuda_archs=("80",),
            cache_dir=tmp_path / "pot_cache_missing",
        )

    # 4. custom_potential(..., target="universal") routes through _compile_or_load_cached_bundle
    if importlib.util.find_spec("generative_compiler") is not None:
        monkeypatch.setitem(
            sys.modules, "generative_compiler.mlip.universal_export", fake_univ
        )

        def _pair_fn(r: Any, xp: Any) -> Any:
            return 0.1 * r * r

        pb = gmd.custom_potential(
            _pair_fn,
            rcut=4.0,
            species=["Ar"],
            precision="fp64",
            target="universal",
            cuda_archs=("80",),
            cache_dir=tmp_path / "cache",
        )
        assert pb.so_path is not None and pb.so_path.is_file()
        assert "_both_" in str(pb.so_path.parent)
        assert len(calls_bundle) == 1
        assert calls_bundle[0]["precision_mode"] == "fp64"
        assert calls_bundle[0]["cuda_archs"] == ("80",)

        monkeypatch.setitem(
            sys.modules, "generative_compiler.mlip.universal_export", None
        )
        with pytest.raises(ImportError, match="universal_export"):
            gmd.custom_potential(
                _pair_fn,
                rcut=4.0,
                species=["Ar"],
                precision="fp64",
                target="both",
                cuda_archs=("80",),
                cache_dir=tmp_path / "cache2",
            )


@pytest.mark.core_lib
def test_cpu_engine_accepts_native_cpu_universal_and_rejects_cuda_only(
    tmp_path: Path,
) -> None:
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

    # 3. Mixed bundles under device="auto":
    #    [universal, cpu_only] -> dispatches to CpuEngine cleanly (-2.50 eV)
    #    [cuda_only, cpu_only] -> dispatches to CpuEngine and rejects cuda_only
    cpu_only_so = _compile_cap_mock_so(
        tmp_path,
        "mock_cpu_only",
        "GQC_MLIP_CUDA_CAP_HOST_EVAL | GQC_MLIP_CUDA_CAP_NATIVE_CPU | GQC_MLIP_CUDA_CAP_VIRIAL",
    )
    mixed_ok = gmd.PotentialBundle(
        so_paths=(univ_so, cpu_only_so), include_topology=False
    )
    with gmd.Simulation(s.copy(), mixed_ok, device="auto") as sim_mix:
        e_mix, _, _ = sim_mix.eval()
        assert e_mix == pytest.approx(-2.50)

    mixed_bad = gmd.PotentialBundle(
        so_paths=(cuda_only_so, cpu_only_so), include_topology=False
    )
    with pytest.raises(RuntimeError, match="compiled for CUDA only"):
        gmd.Simulation(s.copy(), mixed_bad, device="auto")


@pytest.mark.core_lib
@pytest.mark.skipif(
    not _has_universal_export() or shutil.which("nvcc") is None,
    reason="Requires generative-compiler with universal_export and nvcc",
)
def test_end_to_end_universal_dftd3_zero_cuda_deps_and_cpu_eval(tmp_path: Path) -> None:
    """Compile real target='both' FP64 DFT-D3(0), verify zero CUDA DT_NEEDED, and run on CPU (and GPU if available)."""
    assert has_core_lib()
    gpu_avail = has_cuda_gpu()
    pot_kwargs: dict[str, object] = {
        "species": ["C", "H"],
        "damping": "zero",
        "rcut": 8.0,
        "r_cn_cut": 6.0,
        "switching": False,
        "precision": "fp64",
        "target": "both",
        "cache_dir": tmp_path / "univ_cache",
    }
    if not gpu_avail:
        pot_kwargs["cuda_archs"] = ("80",)
    pot = gmd.potential("dftd3:pbe", **pot_kwargs)
    assert pot.so_path is not None and pot.so_path.is_file()
    needed = _elf_needed_libs(pot.so_path)
    assert not any(
        "cuda" in lib.lower() or "cublas" in lib.lower() for lib in needed
    ), needed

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
    with gmd.Simulation(sys_d3.copy(), pot, device="cpu") as sim:
        e_cpu, f_cpu, _ = sim.eval()
        assert e_cpu < 0.0 and np.all(np.isfinite(f_cpu))

    if gpu_avail:
        for dev in ("cuda", "auto"):
            with gmd.Simulation(sys_d3.copy(), pot, device=dev) as sim_g:
                e_g, f_g, _ = sim_g.eval()
                assert e_g == pytest.approx(e_cpu, rel=1e-11, abs=1e-12)
                np.testing.assert_allclose(f_g, f_cpu, rtol=1e-10, atol=1e-11)
