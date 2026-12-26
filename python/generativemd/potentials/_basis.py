"""Shared Array-API angular spherical-harmonic and channel-packing primitives.

Used uniformly across equivariant/ACE MLIPs (`potentials.mlip`), exact O(E)
many-body force fields (`potentials.ff`), and 3-body Axilrod-Teller-Muto
dispersion (`potentials.dispersion`) without cross-package coupling.
"""

from __future__ import annotations

import math
import typing


def _real_sph_harm_basis(tr: typing.Any, ux: typing.Any, uy: typing.Any, uz: typing.Any, lmax: int) -> list[list[typing.Any]]:
    """Real spherical harmonics Z_lm(u) normalized so sum_m Z_lm(u) Z_lm(v) = P_l(u.v)."""
    one = ux * 0.0 + 1.0
    cm = [one]
    sm = [ux * 0.0]
    for m in range(1, lmax + 1):
        cm.append(cm[m - 1] * ux - sm[m - 1] * uy)
        sm.append(sm[m - 1] * ux + cm[m - 1] * uy)

    q_tbl: dict[tuple[int, int], typing.Any] = {}
    dfact = 1.0
    for m in range(lmax + 1):
        if m > 0:
            dfact *= 2 * m - 1
        q_tbl[(m, m)] = one * dfact
        if m + 1 <= lmax:
            q_tbl[(m + 1, m)] = ((2 * m + 1) * dfact) * uz
        for l_deg in range(m + 2, lmax + 1):
            c1 = (2 * l_deg - 1) / float(l_deg - m)
            c2 = (l_deg + m - 1) / float(l_deg - m)
            q_tbl[(l_deg, m)] = c1 * uz * q_tbl[(l_deg - 1, m)] - c2 * q_tbl[(l_deg - 2, m)]

    basis: list[list[typing.Any]] = []
    for l_deg in range(lmax + 1):
        row = [q_tbl[(l_deg, 0)]]
        for m in range(1, l_deg + 1):
            norm = math.sqrt(2.0 * math.factorial(l_deg - m) / math.factorial(l_deg + m))
            qlm = q_tbl[(l_deg, m)]
            row.append((norm * qlm) * cm[m])
            row.append((norm * qlm) * sm[m])
        basis.append(row)
    return basis


def _stack_channels(tr: typing.Any, chans: list[typing.Any]) -> typing.Any:
    """Stack arbitrary number of 1D (E,) channel arrays into (E, C), respecting <=64-arg stack."""
    if len(chans) <= 32:
        return tr.stack(chans, axis=-1)
    chunks = [tr.stack(chans[k : k + 32], axis=-1) for k in range(0, len(chans), 32)]
    return tr.concat(chunks, axis=-1)
