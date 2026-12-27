"""Parameter-archive I/O and random-weight safety guard for architecture-only MLIP frontends.

Architecture-only MLIP frontends (``ani``, ``nequip``, ``painn``, ``grace``, ``esen``,
``uma``, ``eqv2``, ``mattersim``, ``pet``, ``allegro``) implement pure Array-API forward
passes that compile through GenerativeQC TensorIR -> CUDA, but do NOT bundle published
pretrained weights.

This module enforces two strict safety invariants across all 10 frontends:

1. **No silent random weights**: Passing a preset string (e.g. ``"uma-s-1"`` or ``"ani2x"``)
   raises ``ValueError`` by default. Callers who intentionally want synthetic random
   weights for architecture/compiler benchmarking must pass ``allow_random_weights=True``
   explicitly, which emits a ``UserWarning`` and marks ``MlipModelSpec.training_level``
   with ``[UNTRAINED RANDOM WEIGHTS]``.
2. **Bit-exact ``.npz`` parameter persistence (zero dropped weights)**:
   :func:`save_mlip_params_npz` and :func:`load_mlip_params_npz` serialize and validate
   every scalar, array, array-tuple, and nested block-dataclass field of any frozen
   ``*Params`` dataclass, raising ``ValueError`` on missing or mismatched archives instead
   of silently falling back to random weights.
"""

from __future__ import annotations

import dataclasses
import json
import typing
import warnings
from pathlib import Path

import numpy as np

_T = typing.TypeVar("_T")

_SCHEMA_KEY = "__gmd_mlip_schema__"
_SCHEMA_VERSION = 1

_FILE_SUFFIXES = (
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".model",
    ".pb",
    ".dp",
    ".json",
    ".safetensors",
    ".h5",
)


def save_mlip_params_npz(params: typing.Any, path: str | Path) -> Path:
    """Serialize a frozen MLIP ``*Params`` dataclass to a validated ``.npz`` archive.

    Every scalar, ``np.ndarray``, tuple of ``np.ndarray``, and tuple of nested block
    dataclasses is stored losslessly so :func:`load_mlip_params_npz` reconstructs the
    exact parameter bundle bit-for-bit.
    """
    if not dataclasses.is_dataclass(params):
        raise TypeError(f"Expected a dataclass instance, got {type(params).__name__}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, typing.Any] = {
        "schema_version": _SCHEMA_VERSION,
        "params_class": type(params).__name__,
        "fields": {},
    }

    for f in dataclasses.fields(params):
        val = getattr(params, f.name)
        if isinstance(val, np.ndarray):
            key = f"arr__{f.name}"
            arrays[key] = np.asarray(val)
            meta["fields"][f.name] = {"kind": "ndarray", "key": key}
        elif isinstance(val, (bool, int, float, str)):
            meta["fields"][f.name] = {"kind": "scalar", "value": val}
        elif isinstance(val, tuple):
            if len(val) == 0:
                meta["fields"][f.name] = {"kind": "empty_tuple"}
            elif all(isinstance(x, str) for x in val):
                meta["fields"][f.name] = {"kind": "str_tuple", "value": list(val)}
            elif all(isinstance(x, np.ndarray) for x in val):
                keys = []
                for idx, arr in enumerate(val):
                    key = f"arr__{f.name}__{idx}"
                    arrays[key] = np.asarray(arr)
                    keys.append(key)
                meta["fields"][f.name] = {"kind": "ndarray_tuple", "keys": keys}
            elif all(dataclasses.is_dataclass(x) for x in val):
                block_entries = []
                for idx, blk in enumerate(val):
                    blk_fields: dict[str, typing.Any] = {}
                    for bf in dataclasses.fields(blk):
                        bval = getattr(blk, bf.name)
                        if isinstance(bval, np.ndarray):
                            key = f"arr__{f.name}__{idx}__{bf.name}"
                            arrays[key] = np.asarray(bval)
                            blk_fields[bf.name] = {"kind": "ndarray", "key": key}
                        elif isinstance(bval, (bool, int, float, str)):
                            blk_fields[bf.name] = {"kind": "scalar", "value": bval}
                        else:
                            raise TypeError(
                                f"Unsupported nested field {f.name}[{idx}].{bf.name} "
                                f"of type {type(bval).__name__}"
                            )
                    block_entries.append(
                        {"class": type(blk).__name__, "fields": blk_fields}
                    )
                meta["fields"][f.name] = {
                    "kind": "dataclass_tuple",
                    "items": block_entries,
                }
            else:
                raise TypeError(
                    f"Unsupported tuple field '{f.name}' in {type(params).__name__}"
                )
        else:
            raise TypeError(
                f"Unsupported field '{f.name}' of type {type(val).__name__} in {type(params).__name__}"
            )

    arrays[_SCHEMA_KEY] = np.array(json.dumps(meta, sort_keys=True), dtype=np.str_)
    np.savez(out_path, **arrays)
    return out_path


def load_mlip_params_npz(
    path: str | Path,
    params_cls: type[_T],
    *,
    block_cls: type[typing.Any] | None = None,
) -> _T:
    """Load and validate a frozen MLIP ``*Params`` dataclass from a ``.npz`` archive."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"MLIP parameter archive not found: {in_path}")

    with np.load(in_path, allow_pickle=False) as raw:
        if _SCHEMA_KEY not in raw.files:
            raise ValueError(
                f"Archive '{in_path}' is missing '{_SCHEMA_KEY}' metadata required for "
                f"{params_cls.__name__}. Save trained parameters using "
                "`generativemd.potentials.mlip.save_mlip_params_npz(params, path)`."
            )
        try:
            meta = json.loads(str(raw[_SCHEMA_KEY].item()))
        except Exception as exc:
            raise ValueError(f"Corrupt schema metadata in '{in_path}': {exc}") from exc

        if meta.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {meta.get('schema_version')!r} in '{in_path}'"
            )
        expected_cls = params_cls.__name__
        if meta.get("params_class") != expected_cls:
            raise ValueError(
                f"Archive '{in_path}' stores '{meta.get('params_class')}', "
                f"expected '{expected_cls}'."
            )

        fields_meta = meta.get("fields", {})
        kwargs: dict[str, typing.Any] = {}
        for f in dataclasses.fields(params_cls):
            if f.name not in fields_meta:
                if f.default is not dataclasses.MISSING:
                    kwargs[f.name] = f.default
                    continue
                raise ValueError(
                    f"Archive '{in_path}' is missing required field '{f.name}' for {expected_cls}."
                )
            spec = fields_meta[f.name]
            kind = spec["kind"]
            if kind == "ndarray":
                key = spec["key"]
                if key not in raw.files:
                    raise ValueError(f"Archive '{in_path}' is missing array '{key}'.")
                kwargs[f.name] = np.array(raw[key])
            elif kind == "scalar":
                kwargs[f.name] = spec["value"]
            elif kind == "empty_tuple":
                kwargs[f.name] = ()
            elif kind == "str_tuple":
                kwargs[f.name] = tuple(str(x) for x in spec["value"])
            elif kind == "ndarray_tuple":
                arrs = []
                for key in spec["keys"]:
                    if key not in raw.files:
                        raise ValueError(
                            f"Archive '{in_path}' is missing array '{key}'."
                        )
                    arrs.append(np.array(raw[key]))
                kwargs[f.name] = tuple(arrs)
            elif kind == "dataclass_tuple":
                if block_cls is None:
                    raise ValueError(
                        f"Internal error: block_cls must be provided to load '{f.name}' of {expected_cls}."
                    )
                blocks = []
                for item in spec["items"]:
                    b_kwargs: dict[str, typing.Any] = {}
                    for bf in dataclasses.fields(block_cls):
                        if bf.name not in item["fields"]:
                            raise ValueError(
                                f"Archive '{in_path}' is missing block field '{bf.name}' for {block_cls.__name__}."
                            )
                        bspec = item["fields"][bf.name]
                        if bspec["kind"] == "ndarray":
                            bkey = bspec["key"]
                            if bkey not in raw.files:
                                raise ValueError(
                                    f"Archive '{in_path}' is missing array '{bkey}'."
                                )
                            b_kwargs[bf.name] = np.array(raw[bkey])
                        else:
                            b_kwargs[bf.name] = bspec["value"]
                    blocks.append(block_cls(**b_kwargs))
                kwargs[f.name] = tuple(blocks)
            else:
                raise ValueError(
                    f"Unknown field kind {kind!r} for '{f.name}' in '{in_path}'."
                )

    return params_cls(**kwargs)


def _looks_like_file_path(raw: str) -> bool:
    low = raw.lower()
    return (
        ("/" in raw)
        or ("\\" in raw)
        or any(low.endswith(suf) for suf in _FILE_SUFFIXES)
    )


def resolve_architecture_mlip_params(
    source: str | Path | _T | None,
    *,
    frontend: str,
    params_cls: type[_T],
    block_cls: type[typing.Any] | None = None,
    valid_presets: typing.Collection[str],
    preset_factory: typing.Callable[[str], _T],
    allow_random_weights: bool = False,
) -> tuple[_T, bool]:
    """Resolve MLIP parameters for an architecture-only frontend without silent random weights.

    Returns ``(params, used_random_weights)``.
    """
    if isinstance(source, params_cls):
        return source, False

    if source is None:
        raise ValueError(
            f"Frontend '{frontend}' does not bundle pretrained weights. Pass a trained "
            f"'.npz' archive (created via save_mlip_params_npz) or a {params_cls.__name__} "
            f"instance, or pass a preset name from {sorted(valid_presets)} together with "
            "allow_random_weights=True for synthetic architecture benchmarking."
        )

    raw = str(source).strip()
    cand_path = Path(raw)
    if cand_path.is_file():
        if cand_path.suffix.lower() == ".npz":
            return load_mlip_params_npz(
                cand_path, params_cls, block_cls=block_cls
            ), False
        raise ValueError(
            f"Frontend '{frontend}' does not ship a native '{cand_path.suffix}' checkpoint "
            f"converter yet (got '{cand_path}'). Export trained weights into a validated "
            f"'.npz' archive via save_mlip_params_npz({params_cls.__name__}(...), path) "
            "or pass a populated parameter dataclass directly."
        )

    norm = raw.lower()
    valid_lower = {p.lower() for p in valid_presets}
    if norm in valid_lower:
        if not allow_random_weights:
            raise ValueError(
                f"Preset '{raw}' for frontend '{frontend}' defines only the network "
                f"architecture and does NOT bundle pretrained weights (random weights "
                f"produce unphysical energies/forces). Pass a trained '.npz' archive or "
                f"{params_cls.__name__} instance, or pass allow_random_weights=True "
                "explicitly if you intentionally want untrained random weights for "
                "architecture/compiler benchmarking."
            )
        warnings.warn(
            f"Loading UNTRAINED RANDOM WEIGHTS for frontend '{frontend}' preset '{raw}' "
            "(allow_random_weights=True). Do NOT use these weights for physical MD.",
            UserWarning,
            stacklevel=3,
        )
        return preset_factory(norm), True

    if _looks_like_file_path(raw):
        raise FileNotFoundError(
            f"Model file not found for frontend '{frontend}': '{raw}'."
        )

    raise ValueError(
        f"Unsupported source '{raw}' for frontend '{frontend}'. Pass a trained '.npz' "
        f"archive, a {params_cls.__name__} instance, or one of the architecture presets "
        f"{sorted(valid_presets)} with allow_random_weights=True."
    )
