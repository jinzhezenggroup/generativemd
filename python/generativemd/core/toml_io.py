"""Declarative ``gmd.toml`` workflow utilities and GPUMD ``run.in`` importer."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def convert_gpumd_run_in(
    run_in_path: str | Path,
    *,
    structure_file: str = "model.xyz",
    compiled_bundle: str | None = None,
) -> str:
    """Convert a GPUMD ``run.in`` script into a clean multi-stage ``gmd.toml`` configuration."""
    pot_file = compiled_bundle or ""
    dt_fs, init_vel_temp = 1.0, None
    ensemble_mode, temp_k, tau_fs = "nve", 300.0, 100.0
    press_bar: float | list[float] = 1.0
    barostat_mode, tau_p_fs = "isotropic", 1000.0
    thermo_every, traj_every = 100, 0
    stages: list[dict[str, Any]] = []

    for raw in Path(run_in_path).read_text(encoding="utf-8").splitlines():
        clean = raw.split("#", 1)[0].strip()
        if not clean:
            continue
        tok = clean.split()
        kw = tok[0].lower()
        if kw == "potential" and len(tok) >= 2 and not compiled_bundle:
            pot_file = tok[1]
        elif kw == "time_step" and len(tok) >= 2:
            dt_fs = float(tok[1])
        elif kw == "velocity" and len(tok) >= 2:
            init_vel_temp = float(tok[1])
        elif kw == "dump_thermo" and len(tok) >= 2:
            thermo_every = int(tok[1])
        elif kw in ("dump_exyz", "dump_position") and len(tok) >= 2:
            traj_every = int(tok[1])
        elif kw == "ensemble" and len(tok) >= 2:
            em = tok[1].lower()
            if em == "nve":
                ensemble_mode = "nve"
            elif em.startswith(("nvt", "npt")):
                if len(tok) >= 3:
                    temp_k = float(tok[2])
                if len(tok) >= 5:
                    tau_fs = float(tok[4]) * dt_fs
                if em.startswith("nvt_lan"):
                    ensemble_mode = "nvt_langevin"
                elif em.startswith("nvt"):
                    ensemble_mode = "nvt_csvr"
                else:
                    ensemble_mode, barostat_mode = "npt_crescale", "isotropic"
                    # GPUMD npt_scr / npt_ber: isotropic (8 tok), anisotropic (12 tok), triclinic (18 tok)
                    if len(tok) >= 18:
                        barostat_mode = "triclinic"
                        press_bar = [float(tok[5 + k]) * 10000.0 for k in range(6)]
                        tau_p_fs = float(tok[17]) * dt_fs
                    elif len(tok) >= 12:
                        barostat_mode = "anisotropic"
                        press_bar = [float(tok[5 + k]) * 10000.0 for k in range(3)]
                        tau_p_fs = float(tok[11]) * dt_fs
                    elif len(tok) >= 6:
                        # GPUMD pressure is in GPa -> bar (* 10000.0)
                        press_bar = float(tok[5]) * 10000.0
                        if len(tok) >= 8:
                            tau_p_fs = float(tok[7]) * dt_fs
        elif kw == "minimize" and len(tok) >= 4:
            stages.append(
                {
                    "name": f"min_{len(stages) + 1}",
                    "ensemble": "minimize",
                    "fmax": float(tok[2]),
                    "steps": int(tok[3]),
                }
            )
        elif kw == "run" and len(tok) >= 2:
            st: dict[str, Any] = {
                "name": f"stage_{len(stages) + 1}",
                "ensemble": ensemble_mode,
                "steps": int(tok[1]),
                "dt_fs": dt_fs,
                "thermo_every": thermo_every,
            }
            if ensemble_mode != "nve":
                st["temp"], st["tau_fs"] = temp_k, tau_fs
            if ensemble_mode == "npt_crescale":
                st["press_bar"] = press_bar
                if barostat_mode != "isotropic":
                    st["barostat_mode"] = barostat_mode
                st["tau_p_fs"] = tau_p_fs
            if init_vel_temp is not None:
                st["init_temp"], init_vel_temp = init_vel_temp, None
            if traj_every > 0:
                st["dump"] = (f"dump_{len(stages) + 1}.extxyz", traj_every)
            stages.append(st)

    out = [
        "# Auto-converted from GPUMD run.in by GenerativeMD",
        "[system]",
        f'file = "{structure_file}"',
        "",
        "[potential]",
        f'bundle = "{pot_file}"',
        "skin = 1.0",
    ]
    for st in stages:
        out.extend(["", "[[stage]]"])
        for k, v in st.items():
            if k == "dump":
                out.append(f'dump = {{ file = "{v[0]}", every = {v[1]} }}')
            elif isinstance(v, str):
                out.append(f'{k} = "{v}"')
            else:
                out.append(f"{k} = {v}")
    return "\n".join(out) + "\n"
