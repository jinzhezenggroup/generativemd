"""Tests for precision validation and end-to-end fp64 compilation plumbing (Issue #51)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import generativemd as gmd
import generativemd.cli as cli_mod
import generativemd.core.compiler as compiler_mod
import pytest

if TYPE_CHECKING:
    from typing import Any


def test_validate_precision_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported precision"):
        gmd.potential("si", frontend="sw", precision="int4")


def test_validate_precision_fp64_actionable_error_on_old_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compiler_mod, "_compiler_supports_fp64_cuda", lambda: False)
    with pytest.raises(ValueError) as exc_info:
        gmd.potential("si", frontend="sw", precision="fp64")
    msg = str(exc_info.value)
    assert "fp64" in msg
    assert "generative-compiler" in msg
    assert "fp32" in msg


def test_potential_fp64_forwards_float64_edge_and_weight_dtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    fake_so = tmp_path / "fake_fp64.so"
    fake_so.write_bytes(b"")

    def _fake_export(target: str, out_dir: str, **kwargs: object) -> SimpleNamespace:
        captured["target"] = target
        captured["out_dir"] = out_dir
        captured.update(kwargs)
        return SimpleNamespace(so_path=fake_so)

    monkeypatch.setattr(compiler_mod, "_compiler_supports_fp64_cuda", lambda: True)
    import generative_compiler.mlip.cuda_export as cuda_export_mod

    monkeypatch.setattr(cuda_export_mod, "export_mlip_cuda", _fake_export)

    bundle = gmd.potential(
        "si",
        frontend="sw",
        species=["Si"],
        precision="fp64",
        cache_dir=tmp_path,
        force_recompile=True,
    )
    assert bundle.so_path == fake_so.resolve()
    assert captured["precision_mode"] == "fp64"
    assert captured["edge_dtype"] == "float64"
    assert captured["weight_storage_dtype"] == "float64"


def test_cli_compile_accepts_fp64(monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert cli_mod.main(["compile", "model.dp", "--precision", "fp64"]) == 0
    assert captured["precision"] == "fp64"


def test_compiler_supports_fp64_cuda_probe_runs_cleanly() -> None:
    """Real unmocked capability probe must return bool or None without raising."""
    res = compiler_mod._compiler_supports_fp64_cuda()
    assert res in (True, False, None)


def test_custom_potential_validates_precision_eagerly_and_forwards_float64_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decorator-factory form rejects unknown precision eagerly, normalizes case/whitespace, and forwards float64 weights."""
    with pytest.raises(ValueError, match="Unsupported precision"):
        gmd.custom_potential(rcut=5.0, species=["Ar"], precision="bogus")

    # When generative-compiler is absent (probe returns None), _validate_precision does not falsely reject fp64.
    monkeypatch.setattr(compiler_mod, "_compiler_supports_fp64_cuda", lambda: None)
    assert compiler_mod._validate_precision(" FP64 ") == "fp64"

    captured: dict[str, object] = {}
    fake_so = tmp_path / "custom_fp64.so"
    fake_so.write_bytes(b"")

    def _fake_trace(*_args: object, **kwargs: object) -> tuple[object, object]:
        captured["trace_edge_dtype"] = kwargs.get("edge_dtype")
        return object(), object()

    def _fake_compile(*_args: object, **kwargs: object) -> SimpleNamespace:
        captured["compile_precision"] = kwargs.get("precision_mode")
        captured["compile_weight_dtype"] = kwargs.get("weight_storage_dtype")
        return SimpleNamespace(so_path=fake_so)

    monkeypatch.setattr(compiler_mod, "_compiler_supports_fp64_cuda", lambda: True)
    import generative_compiler.mlip.cuda_export as cuda_export_mod
    import generative_compiler.mlip.spec as spec_mod

    monkeypatch.setattr(spec_mod, "trace_edge_mlip", _fake_trace)
    monkeypatch.setattr(cuda_export_mod, "compile_mlip_cuda_bundle", _fake_compile)

    @gmd.custom_potential(
        rcut=5.0,
        species=["Ar"],
        precision=" FP64 ",
        cache_dir=tmp_path,
        force_recompile=True,
    )
    def soft_pair(r: Any, xp: Any) -> Any:
        return 0.1 * r * r

    assert soft_pair.so_path == fake_so.resolve()
    assert captured["trace_edge_dtype"] == "float64"
    assert captured["compile_precision"] == "fp64"
    assert captured["compile_weight_dtype"] == "float64"
