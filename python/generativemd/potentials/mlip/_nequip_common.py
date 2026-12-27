"""Shared pure-Array-API primitives and checkpoint loaders for NequIP and Allegro.

Both NequIP (``nequip``) and Allegro (``nequip-allegro``) share the ``nequip``
model-wrapper stack (``GraphModel`` -> ``RescaleOutput`` -> ``GradientOutput`` ->
``SequentialGraphNetwork``), ``e3nn.o3.SphericalHarmonics`` angular bases,
``PerSpeciesScaleShift`` / ``AtomwiseReduce`` energy rescaling, and
``nequip-deploy`` TorchScript ``.pth`` / training ``.ckpt`` checkpoint formats.

All runtime tracing functions in this module are 100% pure Array-API / NumPy so
pre-extracted ``.npz`` archives load and trace with zero PyTorch, ``e3nn``,
``nequip``, or ``allegro`` dependency.
"""

from __future__ import annotations

import math
import typing
import zipfile
from pathlib import Path

import numpy as np

# Metadata keys written into deployed TorchScript archives by `nequip-deploy`.
_NEQUIP_DEPLOY_META_KEYS: tuple[str, ...] = (
    "config",
    "nequip_version",
    "torch_version",
    "e3nn_version",
    "r_max",
    "n_species",
    "type_names",
    "default_dtype",
    "model_dtype",
)


def apply_activation(
    tr: typing.Any,
    x: typing.Any,
    act_name: str | None,
    cst: float = 1.0,
) -> typing.Any:
    """Apply an overflow-free Array-API activation with optional e3nn normalization.

    Supports ``None`` / ``"identity"``, ``"silu"``, ``"ssp"`` (ShiftedSoftPlus),
    ``"tanh"``, and ``"abs"``.
    """
    if act_name is None or act_name == "identity":
        y = x
    elif act_name == "silu":
        y = x * (0.5 * (1.0 + tr.tanh(0.5 * x)))
    elif act_name == "ssp":
        # Overflow-free softplus(x) - ln(2) = max(x, 0) + ln(1 + exp(-|x|)) - ln(2).
        y = tr.maximum(x, 0.0) + tr.log(1.0 + tr.exp(-tr.abs(x))) - math.log(2.0)
    elif act_name == "tanh":
        y = tr.tanh(x)
    elif act_name == "abs":
        y = tr.abs(x)
    else:
        raise ValueError(f"Unsupported NequIP/Allegro activation: {act_name!r}")
    if cst != 1.0:
        y = y * float(cst)
    return y


def apply_activation_np(
    x: np.ndarray,
    act_name: str | None,
    cst: float = 1.0,
) -> np.ndarray:
    """Pure-NumPy mirror of :func:`apply_activation` for extraction verification."""
    if act_name is None or act_name == "identity":
        y = x
    elif act_name == "silu":
        y = x * (0.5 * (1.0 + np.tanh(0.5 * x)))
    elif act_name == "ssp":
        y = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x))) - math.log(2.0)
    elif act_name == "tanh":
        y = np.tanh(x)
    elif act_name == "abs":
        y = np.abs(x)
    else:
        raise ValueError(f"Unsupported NequIP/Allegro activation: {act_name!r}")
    if cst != 1.0:
        y = y * float(cst)
    return y


def identify_e3nn_activation(act_obj: typing.Any) -> tuple[str | None, float]:
    """Identify ``(act_name, cst)`` from an ``e3nn`` / ``nequip`` activation callable.

    Handles ``e3nn.math.normalize2mom`` wrappers, raw PyTorch activations, and
    TorchScript-compiled ``nequip.nn.nonlinearities.ShiftedSoftPlus``.
    """
    if act_obj is None:
        return None, 1.0

    import torch

    cst = float(getattr(act_obj, "cst", 1.0))
    fn = getattr(act_obj, "f", act_obj)
    if fn is None:
        return None, cst

    if fn is torch.nn.functional.silu:
        return "silu", cst
    if fn is torch.tanh or fn is torch.nn.functional.tanh:
        return "tanh", cst
    if fn is torch.abs:
        return "abs", cst

    fname = str(getattr(fn, "__name__", "") or getattr(fn, "name", "") or "").lower()
    if "silu" in fname:
        return "silu", cst
    if "shiftedsoftplus" in fname or "ssp" in fname:
        return "ssp", cst
    if "tanh" in fname:
        return "tanh", cst
    if fname == "abs":
        return "abs", cst

    # Probe numerically on deterministic points so TorchScript / wrapped callables
    # are identified unambiguously without relying on object identity.
    probe = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float64)
    with torch.no_grad():
        y_probe = act_obj(probe).detach().cpu().numpy().astype(np.float64)
    x_np = probe.numpy()
    for cand in ("silu", "ssp", "tanh", "abs", "identity"):
        y_cand = apply_activation_np(x_np, cand, cst)
        if np.allclose(y_probe, y_cand, atol=1e-5, rtol=1e-5):
            return (None if cand == "identity" else cand), cst
    raise ValueError(f"Could not identify e3nn/nequip activation callable: {act_obj!r}")


def e3nn_spherical_harmonics(
    tr: typing.Any,
    vec: typing.Any,
    lmax: int,
    *,
    normalize: bool = True,
    normalization: str = "component",
    edge_dtype: str = "float32",
) -> dict[int, typing.Any]:
    """Exact pure-Array-API ``e3nn.o3.SphericalHarmonics`` for ``0 <= l <= 4``.

    Matches ``e3nn.o3.SphericalHarmonics`` to machine precision across ``x, y, z``
    axis ordering and ``normalization in {"component", "norm", "integral"}``.
    Returns ``{l: tensor of shape (E, 2*l + 1)}``.
    """
    if lmax < 0 or lmax > 4:
        raise ValueError(f"Supported spherical harmonics lmax is 0..4, got {lmax}")

    if normalize:
        # Clamp r^2 below 1e-24 so physical distances have zero additive epsilon bias.
        r2 = tr.sum(vec * vec, axis=-1, keepdims=True)
        inv_r = tr.divide(1.0, tr.sqrt(tr.maximum(r2, 1e-24)))
        u = vec * inv_r
    else:
        u = vec

    x = u[:, 0:1]
    y = u[:, 1:2]
    z = u[:, 2:3]

    # Anchor constant 1.0 to dynamic axis E via x * 0.0 + 1.0 (avoids 0**0 issues).
    sh_0_0 = x * 0.0 + 1.0
    out: dict[int, typing.Any] = {0: sh_0_0}

    if lmax >= 1:
        s3 = math.sqrt(3.0)
        sh_1_0 = s3 * x
        sh_1_1 = s3 * y
        sh_1_2 = s3 * z
        out[1] = tr.concat([sh_1_0, sh_1_1, sh_1_2], axis=-1)

    if lmax >= 2:
        x2 = x * x
        y2 = y * y
        z2 = z * z
        x2z2 = x2 + z2
        s15 = math.sqrt(15.0)
        s5 = math.sqrt(5.0)
        sh_2_0 = s15 * x * z
        sh_2_1 = s15 * x * y
        sh_2_2 = s5 * (y2 - 0.5 * x2z2)
        sh_2_3 = s15 * y * z
        sh_2_4 = (0.5 * s15) * (z2 - x2)
        out[2] = tr.concat([sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4], axis=-1)

    if lmax >= 3:
        s7 = math.sqrt(7.0)
        c30 = math.sqrt(42.0) / 6.0
        c32 = math.sqrt(168.0) / 8.0
        sh_3_0 = c30 * (sh_2_0 * z + sh_2_4 * x)
        sh_3_1 = s7 * sh_2_0 * y
        sh_3_2 = c32 * (4.0 * y2 - x2z2) * x
        sh_3_3 = (0.5 * s7) * y * (2.0 * y2 - 3.0 * x2z2)
        sh_3_4 = c32 * z * (4.0 * y2 - x2z2)
        sh_3_5 = s7 * sh_2_4 * y
        sh_3_6 = c30 * (sh_2_4 * z - sh_2_0 * x)
        out[3] = tr.concat(
            [sh_3_0, sh_3_1, sh_3_2, sh_3_3, sh_3_4, sh_3_5, sh_3_6], axis=-1
        )

    if lmax >= 4:
        s2 = math.sqrt(2.0)
        s6 = math.sqrt(6.0)
        s14 = math.sqrt(14.0)
        s21 = math.sqrt(21.0)
        s42 = math.sqrt(42.0)
        s70 = math.sqrt(70.0)
        s105 = math.sqrt(105.0)
        s210 = math.sqrt(210.0)
        sh_4_0 = (0.75 * s2) * (sh_3_0 * z + sh_3_6 * x)
        sh_4_1 = (
            0.75 * sh_3_0 * y + (0.375 * s6) * sh_3_1 * z + (0.375 * s6) * sh_3_5 * x
        )
        sh_4_2 = (
            (-3.0 / 56.0 * s14) * sh_3_0 * z
            + (3.0 / 14.0 * s21) * sh_3_1 * y
            + (3.0 / 56.0 * s210) * sh_3_2 * z
            + (3.0 / 56.0 * s210) * sh_3_4 * x
            + (3.0 / 56.0 * s14) * sh_3_6 * x
        )
        sh_4_3 = (
            (-3.0 / 56.0 * s42) * sh_3_1 * z
            + (3.0 / 28.0 * s105) * sh_3_2 * y
            + (3.0 / 28.0 * s70) * sh_3_3 * x
            + (3.0 / 56.0 * s42) * sh_3_5 * x
        )
        sh_4_4 = (
            (-3.0 / 28.0 * s42) * sh_3_2 * x
            + (3.0 / 7.0 * s7) * sh_3_3 * y
            + (-3.0 / 28.0 * s42) * sh_3_4 * z
        )
        sh_4_5 = (
            (-3.0 / 56.0 * s42) * sh_3_1 * x
            + (3.0 / 28.0 * s70) * sh_3_3 * z
            + (3.0 / 28.0 * s105) * sh_3_4 * y
            + (-3.0 / 56.0 * s42) * sh_3_5 * z
        )
        sh_4_6 = (
            (-3.0 / 56.0 * s14) * sh_3_0 * x
            + (-3.0 / 56.0 * s210) * sh_3_2 * x
            + (3.0 / 56.0 * s210) * sh_3_4 * z
            + (3.0 / 14.0 * s21) * sh_3_5 * y
            + (-3.0 / 56.0 * s14) * sh_3_6 * z
        )
        sh_4_7 = (
            (-0.375 * s6) * sh_3_1 * x + (0.375 * s6) * sh_3_5 * z + 0.75 * sh_3_6 * y
        )
        sh_4_8 = (0.75 * s2) * (-sh_3_0 * x + sh_3_6 * z)
        out[4] = tr.concat(
            [
                sh_4_0,
                sh_4_1,
                sh_4_2,
                sh_4_3,
                sh_4_4,
                sh_4_5,
                sh_4_6,
                sh_4_7,
                sh_4_8,
            ],
            axis=-1,
        )

    del edge_dtype
    if normalization == "component":
        return out
    if normalization == "norm":
        return {lv: val * (1.0 / math.sqrt(2.0 * lv + 1.0)) for lv, val in out.items()}
    if normalization == "integral":
        inv_s4pi = 1.0 / math.sqrt(4.0 * math.pi)
        return {lv: val * inv_s4pi for lv, val in out.items()}
    raise ValueError(
        f"Unsupported spherical harmonics normalization: {normalization!r}"
    )


def poly_cutoff(tr: typing.Any, x: typing.Any, p: float) -> typing.Any:
    """Exact NequIP/Allegro DimeNet polynomial cutoff envelope on ``x = r / r_max``."""
    p_f = float(p)
    # Clamp x <= 1.0 before pow to keep backward gradients finite outside r_max.
    xc = tr.where(x < 1.0, x, 1.0)
    pi = round(p_f)
    if abs(p_f - pi) < 1e-9 and pi in (2, 3, 4, 5, 6, 7, 8):
        xp = xc
        for _ in range(pi - 1):
            xp = xp * xc
    else:
        xp = tr.pow(xc, p_f)
    c0 = 0.5 * (p_f + 1.0) * (p_f + 2.0)
    c1 = p_f * (p_f + 2.0)
    c2 = 0.5 * p_f * (p_f + 1.0)
    out = 1.0 - c0 * xp + c1 * (xp * xc) - c2 * (xp * xc * xc)
    return tr.where(x < 1.0, out, 0.0)


def _parse_yaml_config(raw_yaml: str) -> dict[str, typing.Any]:
    """Parse a NequIP YAML config string, falling back cleanly for Python tags."""
    import yaml

    try:
        cfg = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        cfg = yaml.load(raw_yaml, Loader=yaml.Loader)
    if not isinstance(cfg, dict):
        raise TypeError("NequIP config YAML did not deserialize to a mapping.")
    return cfg


def _reconstruct_from_config_and_state_dict(
    cfg_dict: dict[str, typing.Any],
    state_dict: dict[str, typing.Any],
    *,
    default_dtype_hint: str | None = None,
) -> tuple[typing.Any, dict[str, typing.Any]]:
    """Rebuild an eager NequIP/Allegro ``GraphModel`` from config + state_dict."""
    from nequip.model import model_from_config
    from nequip.utils import Config, dtype_from_name, torch_default_dtype

    cfg_copy = dict(cfg_dict)
    dd_name = default_dtype_hint or str(cfg_copy.get("default_dtype", "float32"))
    dd_name = dd_name.replace("torch.", "")
    if dd_name not in ("float32", "float64"):
        dd_name = "float32"
    default_dtype = dtype_from_name(dd_name)

    with torch_default_dtype(default_dtype):
        model = model_from_config(Config.from_dict(cfg_copy), initialize=False)

    # Check if state_dict keys lack or include leading "model." wrapper prefix.
    model_keys = set(model.state_dict().keys())
    sd_keys = set(state_dict.keys())
    aligned_sd = dict(state_dict)
    if (
        len(model_keys & sd_keys) == 0
        and any(k.startswith("model.") for k in model_keys)
        and not any(k.startswith("model.") for k in sd_keys)
    ):
        aligned_sd = {f"model.{k}": v for k, v in state_dict.items()}

    incompatible = model.load_state_dict(aligned_sd, strict=False)
    param_names = {name for name, _ in model.named_parameters()}
    missing_params = [k for k in incompatible.missing_keys if k in param_names]
    if missing_params:
        raise ValueError(
            "Checkpoint state_dict is missing required model parameters "
            f"(refusing silent partial load): {missing_params[:10]}"
        )
    model.eval()
    return model, cfg_copy


def load_nequip_ecosystem_model(
    source: str | Path | typing.Any,
    *,
    config: str | Path | dict[str, typing.Any] | None = None,
) -> tuple[typing.Any, dict[str, typing.Any]]:
    """Load a real NequIP or Allegro PyTorch model from disk or live ``nn.Module``.

    Supported checkpoint sources:
    - Live PyTorch ``torch.nn.Module`` (``GraphModel``, ``RescaleOutput``,
      ``GradientOutput``, ``SequentialGraphNetwork``).
    - Deployed TorchScript ``.pth`` / ``.nequip.pth`` archives created by
      ``nequip-deploy build`` (reads embedded ``config`` + ``state_dict``).
    - Training checkpoints ``.pth`` / ``.pt`` / ``.ckpt`` containing either a
      pickled ``nn.Module``, a dict ``{"config": ..., "state_dict": ...}``, or a
      raw ``state_dict`` paired with ``config`` / sibling ``config.yaml``.

    Returns ``(eager_model, metadata_dict)``.
    """
    import torch

    if isinstance(source, torch.nn.Module):
        if isinstance(source, torch.jit.ScriptModule):
            raise TypeError(
                "Passing a bare TorchScript ScriptModule without embedded config "
                "metadata is not supported directly; pass the deployed '.pth' file "
                "path (which embeds NequIP config metadata) or the eager PyTorch model."
            )
        source.eval()
        meta: dict[str, typing.Any] = {}
        if isinstance(config, dict):
            meta["config"] = dict(config)
        elif isinstance(config, (str, Path)):
            meta["config"] = _parse_yaml_config(
                Path(config).read_text(encoding="utf-8")
            )
        return source, meta

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"NequIP/Allegro checkpoint file not found: '{path}'")

    # 1. Try deployed TorchScript archive (`nequip-deploy build` `.pth` / `.nequip.pth`).
    extra_files = {k: "" for k in _NEQUIP_DEPLOY_META_KEYS}
    ts_err: Exception | None = None
    try:
        ts_model = torch.jit.load(
            str(path), map_location="cpu", _extra_files=extra_files
        )
    except (RuntimeError, ValueError, OSError, zipfile.BadZipFile) as exc:
        ts_model = None
        ts_err = exc

    if ts_model is not None:
        decoded = {
            k: (v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v))
            for k, v in extra_files.items()
        }
        cfg_dict: dict[str, typing.Any] | None = None
        if config is not None:
            cfg_dict = (
                dict(config)
                if isinstance(config, dict)
                else _parse_yaml_config(Path(config).read_text(encoding="utf-8"))
            )
        elif decoded.get("config"):
            cfg_dict = _parse_yaml_config(decoded["config"])
        else:
            sibling_cfg = path.parent / "config.yaml"
            if sibling_cfg.is_file():
                cfg_dict = _parse_yaml_config(sibling_cfg.read_text(encoding="utf-8"))

        if cfg_dict is None:
            raise ValueError(
                f"Deployed TorchScript archive '{path}' has no embedded NequIP "
                "'config' metadata and no config= argument / sibling config.yaml."
            )

        eager_model, cfg_out = _reconstruct_from_config_and_state_dict(
            cfg_dict,
            ts_model.state_dict(),
            default_dtype_hint=decoded.get("default_dtype") or None,
        )
        decoded["config"] = cfg_out
        return eager_model, decoded

    # 2. Fallback to standard PyTorch checkpoint (`torch.save`).
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(
            f"Failed to load checkpoint '{path}' as TorchScript ({ts_err}) "
            f"or PyTorch checkpoint ({exc})."
        ) from exc

    if isinstance(obj, torch.nn.Module):
        obj.eval()
        meta_out: dict[str, typing.Any] = {}
        if isinstance(config, dict):
            meta_out["config"] = dict(config)
        elif isinstance(config, (str, Path)):
            meta_out["config"] = _parse_yaml_config(
                Path(config).read_text(encoding="utf-8")
            )
        return obj, meta_out

    if isinstance(obj, dict):
        # Detect combined checkpoint dict vs raw state_dict.
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            sd = obj["state_dict"]
            raw_cfg = obj.get("config") or obj.get("hyper_parameters")
        elif "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            sd = obj["model_state_dict"]
            raw_cfg = obj.get("config") or obj.get("hyper_parameters")
        elif all(isinstance(v, torch.Tensor) for v in obj.values()):
            sd = obj
            raw_cfg = None
        else:
            raise ValueError(
                f"Unrecognized dict checkpoint structure in '{path}' "
                f"(top-level keys: {sorted(obj.keys())[:10]})."
            )

        if config is not None:
            cfg_dict = (
                dict(config)
                if isinstance(config, dict)
                else _parse_yaml_config(Path(config).read_text(encoding="utf-8"))
            )
        elif isinstance(raw_cfg, dict):
            cfg_dict = dict(raw_cfg)
        elif isinstance(raw_cfg, str):
            cfg_dict = _parse_yaml_config(raw_cfg)
        else:
            sibling_cfg = path.parent / "config.yaml"
            if sibling_cfg.is_file():
                cfg_dict = _parse_yaml_config(sibling_cfg.read_text(encoding="utf-8"))
            else:
                raise ValueError(
                    f"State-dict checkpoint '{path}' requires a NequIP/Allegro config "
                    "(pass config=..., embed 'config' in the checkpoint dict, or place "
                    "'config.yaml' alongside the checkpoint)."
                )

        eager_model, cfg_out = _reconstruct_from_config_and_state_dict(cfg_dict, sd)
        return eager_model, {"config": cfg_out}

    raise ValueError(
        f"Unsupported PyTorch object type {type(obj).__name__} loaded from '{path}'."
    )


def unwrap_nequip_model(
    model: typing.Any,
) -> tuple[typing.Any, dict[str, float]]:
    """Unwrap ``GraphModel`` / ``RescaleOutput`` / ``GradientOutput`` -> inner sequence.

    Returns ``(sequential_net, rescale_info)`` where ``rescale_info`` captures
    exact ``global_scale``, ``global_shift_total``, and ``global_shift_atom``
    applied in ``eval()`` mode.
    """
    global_scale = 1.0
    global_shift_total = 0.0
    global_shift_atom = 0.0

    cur = model
    for _ in range(16):
        cls_name = type(cur).__name__
        if cls_name == "GraphModel" and hasattr(cur, "model"):
            cur = cur.model
            continue
        if cls_name == "RescaleOutput" and hasattr(cur, "model"):
            # Walking outer -> inner: Outer(Inner(x)) = s_out*(s_in*x + b_in) + b_out.
            # Accumulate shift scaled by outer global_scale before updating global_scale.
            s_keys = set(getattr(cur, "scale_keys", ()))
            sh_keys = set(getattr(cur, "shift_keys", ()))
            if getattr(cur, "has_shift", False):
                sh_val = float(cur.shift_by.detach().cpu().reshape(-1)[0].item())
                if "total_energy" in sh_keys:
                    global_shift_total += global_scale * sh_val
                if "atomic_energy" in sh_keys:
                    global_shift_atom += global_scale * sh_val
            if getattr(cur, "has_scale", False) and (
                "total_energy" in s_keys or "atomic_energy" in s_keys
            ):
                s_val = float(cur.scale_by.detach().cpu().reshape(-1)[0].item())
                global_scale *= s_val
            cur = cur.model
            continue
        if cls_name in (
            "GradientOutput",
            "PartialForceOutput",
            "StressOutput",
        ) and hasattr(cur, "func"):
            cur = cur.func
            continue
        break

    return cur, {
        "global_scale": float(global_scale),
        "global_shift_total": float(global_shift_total),
        "global_shift_atom": float(global_shift_atom),
    }


def resolve_type_names_and_selection(
    seq_net: typing.Any,
    metadata: dict[str, typing.Any],
    *,
    num_types: int,
    species: typing.Sequence[str] | None = None,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Resolve model ``type_names`` and index array selecting active ``species``."""
    model_types: list[str] | None = None

    cfg = metadata.get("config")
    if isinstance(cfg, dict):
        if cfg.get("type_names"):
            model_types = [str(s) for s in cfg["type_names"]]
        elif isinstance(cfg.get("chemical_symbol_to_type"), dict):
            inv = {int(v): str(k) for k, v in cfg["chemical_symbol_to_type"].items()}
            model_types = [inv[i] for i in range(len(inv))]

    if model_types is None and metadata.get("type_names"):
        raw_tn = metadata["type_names"]
        if isinstance(raw_tn, str):
            model_types = [s for s in raw_tn.strip().split() if s]
        elif isinstance(raw_tn, (list, tuple)):
            model_types = [str(s) for s in raw_tn]

    if model_types is None:
        for mod in seq_net._modules.values():
            tn = getattr(mod, "type_names", None)
            if tn:
                model_types = [str(s) for s in tn]
                break

    if model_types is None:
        if species is not None:
            if len(species) != num_types:
                raise ValueError(
                    f"Model has num_types={num_types}, but species={tuple(species)!r} "
                    f"has {len(species)} entries and model metadata has no type_names."
                )
            return tuple(str(s) for s in species), np.arange(num_types, dtype=np.int64)
        model_types = [f"Type{i}" for i in range(num_types)]

    if len(model_types) != num_types:
        raise ValueError(
            f"Inconsistent type_names length ({len(model_types)}) vs model num_types ({num_types})."
        )

    if species is None:
        return tuple(model_types), np.arange(num_types, dtype=np.int64)

    active = tuple(str(s) for s in species)
    type_to_idx = {name: i for i, name in enumerate(model_types)}
    missing = [s for s in active if s not in type_to_idx]
    if missing:
        raise ValueError(
            f"Requested species {missing} not present in model type_names {model_types}."
        )
    sel = np.array([type_to_idx[s] for s in active], dtype=np.int64)
    return active, sel


def extract_energy_scaling(
    seq_net: typing.Any,
    rescale_info: dict[str, float],
    *,
    num_types: int,
    sel_indices: np.ndarray,
) -> dict[str, typing.Any]:
    """Extract per-species scale/shift, AtomwiseReduce constant, and global rescale."""
    per_scale = np.ones((num_types,), dtype=np.float64)
    per_shift = np.zeros((num_types,), dtype=np.float64)
    reduce_constant = 1.0

    for mod in seq_net._modules.values():
        cls_name = type(mod).__name__
        if cls_name == "PerSpeciesScaleShift":
            if getattr(mod, "has_scales", False) and mod.scales.numel() > 0:
                per_scale = per_scale * mod.scales.detach().cpu().numpy().astype(
                    np.float64
                ).reshape(num_types)
            if getattr(mod, "has_shifts", False) and mod.shifts.numel() > 0:
                # PerSpeciesScaleShift applies: scale * x + shift
                per_shift = per_shift * (
                    mod.scales.detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(num_types)
                    if (getattr(mod, "has_scales", False) and mod.scales.numel() > 0)
                    else 1.0
                ) + mod.shifts.detach().cpu().numpy().astype(np.float64).reshape(
                    num_types
                )
        elif (
            cls_name == "AtomwiseReduce"
            and getattr(mod, "out_field", "") == "total_energy"
        ):
            reduce_constant *= float(getattr(mod, "constant", 1.0))

    return {
        "per_species_scale": np.ascontiguousarray(per_scale[sel_indices]),
        "per_species_shift": np.ascontiguousarray(per_shift[sel_indices]),
        "reduce_constant": float(reduce_constant),
        "global_scale": float(rescale_info["global_scale"]),
        "global_shift_total": float(rescale_info["global_shift_total"]),
        "global_shift_atom": float(rescale_info["global_shift_atom"]),
    }


def apply_energy_scaling(
    tr: typing.Any,
    e_raw: typing.Any,
    dst_type: typing.Any,
    scaling: dict[str, typing.Any],
    *,
    edge_dtype: str,
) -> tuple[typing.Any, typing.Any]:
    """Apply extracted per-species and global energy rescaling in pure Array-API."""
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    scale_tbl = tr.asarray(scaling["per_species_scale"].astype(np_dt), dtype=edge_dtype)
    shift_tbl = tr.asarray(scaling["per_species_shift"].astype(np_dt), dtype=edge_dtype)
    scale_i = tr.take(scale_tbl, dst_type, axis=0)
    shift_i = tr.take(shift_tbl, dst_type, axis=0)

    atom_e = e_raw * scale_i + shift_i
    rc = float(scaling.get("reduce_constant", 1.0))
    gs = float(scaling.get("global_scale", 1.0))
    combined_scale = rc * gs
    if combined_scale != 1.0:
        atom_e = atom_e * combined_scale
    gsa = float(scaling.get("global_shift_atom", 0.0))
    if gsa != 0.0:
        atom_e = atom_e + gsa

    total_e = tr.sum(atom_e, axis=0)
    gst = float(scaling.get("global_shift_total", 0.0))
    if gst != 0.0:
        total_e = total_e + gst
    return total_e, atom_e
