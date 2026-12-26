"""Classical, Many-Body & Reactive Empirical Force Fields (`generativemd.potentials.ff`)."""

from __future__ import annotations

FF_MODULES: tuple[str, ...] = (
    "born_mayer_tt",
    "buckingham",
    "eam",
    "eam_fs",
    "lj",
    "meam",
    "mie",
    "morse",
    "reaxff",
    "rebo",
    "sw",
    "tersoff",
    "vashishta",
    "yukawa",
    "zbl",
)

__all__ = list(FF_MODULES)
