"""Shared Array-API angular spherical-harmonic and channel-packing primitives.

Used uniformly across equivariant/ACE MLIPs (`potentials.mlip`), exact O(E)
many-body force fields (`potentials.ff`), and 3-body Axilrod-Teller-Muto
dispersion (`potentials.dispersion`) without cross-package coupling.
"""

from __future__ import annotations

import math
import typing


def _real_sph_harm_basis(
    tr: typing.Any, ux: typing.Any, uy: typing.Any, uz: typing.Any, lmax: int
) -> list[list[typing.Any]]:
    """Real spherical harmonics Z_lm(u) normalized so sum_m Z_lm(u) Z_lm(v) = P_l(u.v).

    Evaluated in degree-major (l-outer) order so only two rolling Q(l-1, m) / Q(l-2, m)
    levels stay live at once, cutting register / SMEM lifetime pressure on high lmax.
    """
    one = ux * 0.0 + 1.0
    cm = [one]
    sm = [ux * 0.0]
    for m in range(1, lmax + 1):
        cm.append(cm[m - 1] * ux - sm[m - 1] * uy)
        sm.append(sm[m - 1] * ux + cm[m - 1] * uy)

    dfact_m = [1.0] * (lmax + 1)
    for m in range(1, lmax + 1):
        dfact_m[m] = dfact_m[m - 1] * (2 * m - 1)

    q_prev2: dict[int, typing.Any] = {}
    q_prev1: dict[int, typing.Any] = {}
    basis: list[list[typing.Any]] = []
    for l_deg in range(lmax + 1):
        q_cur: dict[int, typing.Any] = {}
        row: list[typing.Any] = []
        for m in range(l_deg + 1):
            if m == l_deg:
                qlm = one * dfact_m[m]
            elif l_deg == m + 1:
                qlm = ((2 * m + 1) * dfact_m[m]) * uz
            else:
                c1 = (2 * l_deg - 1) / float(l_deg - m)
                c2 = (l_deg + m - 1) / float(l_deg - m)
                qlm = c1 * uz * q_prev1[m] - c2 * q_prev2[m]
            q_cur[m] = qlm
            if m == 0:
                row.append(qlm)
            else:
                norm = math.sqrt(
                    2.0 * math.factorial(l_deg - m) / math.factorial(l_deg + m)
                )
                row.append((norm * qlm) * cm[m])
                row.append((norm * qlm) * sm[m])
        q_prev2, q_prev1 = q_prev1, q_cur
        basis.append(row)
    return basis


def _stack_channels(tr: typing.Any, chans: list[typing.Any]) -> typing.Any:
    """Stack arbitrary number of 1D (E,) channel arrays into (E, C), respecting <=64-arg stack."""
    if len(chans) <= 32:
        return tr.stack(chans, axis=-1)
    chunks = [tr.stack(chans[k : k + 32], axis=-1) for k in range(0, len(chans), 32)]
    return tr.concat(chunks, axis=-1)
