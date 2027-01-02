"""MD-specific builder helpers built on ``generative_compiler.low_ir.builder``.

Provides concise, typed domain helpers for GenerativeMD's ``low_ir`` kernel specs:
periodic triclinic/orthorhombic cell transforms, minimum-image displacement (MIC)
with Voronoi refinement, ghost-halo slab tests, 3D AABB squared distance,
SplitMix64 PRNG, and common warp/sub-warp reduction patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from generative_compiler.low_ir.builder import BufRef, KernelBuilder, Val, const

if TYPE_CHECKING:
    from collections.abc import Callable

Vec3 = tuple[Val, Val, Val]


@dataclass(frozen=True, slots=True)
class CellParams:
    """Scalar ``Val`` handles for a flattened ``GmdBox`` parameter block."""

    lo0: Val
    lo1: Val
    lo2: Val
    lx: Val
    ly: Val
    lz: Val
    xy: Val
    xz: Val
    yz: Val
    inv_lx: Val
    inv_ly: Val
    inv_lz: Val
    hinv_xy: Val
    hinv_xz: Val
    hinv_yz: Val
    hp0: Val
    hp1: Val
    hp2: Val
    r_vor_sq: Val
    pbc0: Val
    pbc1: Val
    pbc2: Val
    is_tri: Val


def add_cell_full_params(b: KernelBuilder) -> CellParams:
    """Declare the 23-scalar ``GmdBox`` parameter sequence on ``b``."""
    return CellParams(
        lo0=b.param("c_lo0", "f64"),
        lo1=b.param("c_lo1", "f64"),
        lo2=b.param("c_lo2", "f64"),
        lx=b.param("c_lx", "f64"),
        ly=b.param("c_ly", "f64"),
        lz=b.param("c_lz", "f64"),
        xy=b.param("c_xy", "f64"),
        xz=b.param("c_xz", "f64"),
        yz=b.param("c_yz", "f64"),
        inv_lx=b.param("c_inv_lx", "f64"),
        inv_ly=b.param("c_inv_ly", "f64"),
        inv_lz=b.param("c_inv_lz", "f64"),
        hinv_xy=b.param("c_hinv_xy", "f64"),
        hinv_xz=b.param("c_hinv_xz", "f64"),
        hinv_yz=b.param("c_hinv_yz", "f64"),
        hp0=b.param("c_hp0", "f64"),
        hp1=b.param("c_hp1", "f64"),
        hp2=b.param("c_hp2", "f64"),
        r_vor_sq=b.param("c_r_vor_sq", "f64"),
        pbc0=b.param("c_pbc0", "i32"),
        pbc1=b.param("c_pbc1", "i32"),
        pbc2=b.param("c_pbc2", "i32"),
        is_tri=b.param("c_is_tri", "i32"),
    )


# ---------------------------------------------------------------------------
# Compact Vec3, Grid, AABB, and Periodic Slab Helpers
# ---------------------------------------------------------------------------


def load3(buf: BufRef, idx: Val, *, stride: int = 3) -> Vec3:
    """Load 3 contiguous components starting at ``stride * idx``."""
    base = idx if stride == 1 else stride * idx
    return (buf[base], buf[base + 1], buf[base + 2])


def store3(buf: BufRef, idx: Val, vec: Vec3, *, stride: int = 3) -> None:
    """Store 3 contiguous components starting at ``stride * idx``."""
    base = idx if stride == 1 else stride * idx
    buf[base] = vec[0]
    buf[base + 1] = vec[1]
    buf[base + 2] = vec[2]


def store4(
    buf: BufRef,
    idx: Val,
    v0: Val | float,
    v1: Val | float,
    v2: Val | float,
    v3: Val | float,
) -> None:
    """Store 4 contiguous components starting at ``4 * idx``."""
    base = 4 * idx
    buf[base] = v0
    buf[base + 1] = v1
    buf[base + 2] = v2
    buf[base + 3] = v3


def dot3(a: Vec3, b: Vec3) -> Val:
    """3D dot product ``a . b``."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm2_3(a: Vec3) -> Val:
    """Squared Euclidean norm ``|a|^2``."""
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def clamp_bin(val: Val, n: Val) -> Val:
    """Convert floating-point bin coordinate to clamped ``i32`` index in ``[0, n - 1]``."""
    return val.floor().cast("i32").max(0).min(n - 1)


def aabb_dist2(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> Val:
    """Squared minimum distance between two FP32 axis-aligned bounding boxes."""
    zero = const(0.0, "f32")
    dx = zero.max((a0[0] - b1[0]).max(b0[0] - a1[0]))
    dy = zero.max((a0[1] - b1[1]).max(b0[1] - a1[1]))
    dz = zero.max((a0[2] - b1[2]).max(b0[2] - a1[2]))
    return dx.fma(dx, dy.fma(dy, dz * dz))


def image_in_slab(u: Val, length: Val, shift: Val, r_pad: Val) -> Val:
    """Check whether periodic image ``shift`` overlaps slab ``[0, r_pad)``."""
    pos = (u + (shift - 1).cast("f64") * length) < r_pad
    neg = ((length - u) + (-shift - 1).cast("f64") * length) < r_pad
    return shift.eq(0).or_((shift > 0).select(pos, neg))


# ---------------------------------------------------------------------------
# Periodic Cell Transforms, Wrapping, MIC, and Ghost-Slab Subroutines
# ---------------------------------------------------------------------------


def emit_cart_to_frac(
    b: KernelBuilder, cell: CellParams, r: Vec3, pfx: str = "cf"
) -> Vec3:
    """Declare and compute fractional coordinates ``s = H^{-1} r``."""
    sx = b.var(f"{pfx}_sx", "f64", 0.0)
    sy = b.var(f"{pfx}_sy", "f64", 0.0)
    sz = b.var(f"{pfx}_sz", "f64", 0.0)
    rx, ry, rz = r
    with b.if_(cell.is_tri.eq(0)) as br:
        b.assign(sx, rx * cell.inv_lx)
        b.assign(sy, ry * cell.inv_ly)
        b.assign(sz, rz * cell.inv_lz)
    with br.else_():
        b.assign(sz, rz * cell.inv_lz)
        b.assign(sy, ry * cell.inv_ly + cell.hinv_yz * rz)
        b.assign(sx, rx * cell.inv_lx + cell.hinv_xy * ry + cell.hinv_xz * rz)
    return (sx, sy, sz)


def emit_frac_to_cart(
    b: KernelBuilder,
    cell: CellParams,
    s: Vec3,
    pfx: str = "fc",
    *,
    dst: Vec3 | None = None,
) -> Vec3:
    """Compute Cartesian vector ``r = H s`` into ``dst`` (or fresh ``f64`` vars)."""
    if dst is None:
        rx = b.var(f"{pfx}_rx", "f64", 0.0)
        ry = b.var(f"{pfx}_ry", "f64", 0.0)
        rz = b.var(f"{pfx}_rz", "f64", 0.0)
    else:
        rx, ry, rz = dst
    sx, sy, sz = s
    with b.if_(cell.is_tri.eq(0)) as br:
        b.assign(rx, cell.lx * sx)
        b.assign(ry, cell.ly * sy)
        b.assign(rz, cell.lz * sz)
    with br.else_():
        b.assign(rx, cell.lx * sx + cell.xy * sy + cell.xz * sz)
        b.assign(ry, cell.ly * sy + cell.yz * sz)
        b.assign(rz, cell.lz * sz)
    return (rx, ry, rz)


def emit_wrap_point(
    b: KernelBuilder, cell: CellParams, x: Val, y: Val, z: Val, pfx: str = "wp"
) -> None:
    """Wrap mutable ``f64`` point ``(x, y, z)`` into the primary periodic cell."""
    with b.if_(cell.is_tri.eq(0)) as br:
        for coord, lo, length, inv_l, pbc in (
            (x, cell.lo0, cell.lx, cell.inv_lx, cell.pbc0),
            (y, cell.lo1, cell.ly, cell.inv_ly, cell.pbc1),
            (z, cell.lo2, cell.lz, cell.inv_lz, cell.pbc2),
        ):
            with b.if_(pbc.ne(0).and_(length > 0.0)):
                b.assign(coord, length * ((coord - lo) * inv_l).floor(), "-=")
                with b.if_(coord >= lo + length):
                    b.assign(coord, length, "-=")
    with br.else_():
        sx, sy, sz = emit_cart_to_frac(
            b, cell, (x - cell.lo0, y - cell.lo1, z - cell.lo2), pfx=pfx
        )
        for sv, pbc in ((sx, cell.pbc0), (sy, cell.pbc1), (sz, cell.pbc2)):
            with b.if_(pbc.ne(0)):
                b.assign(sv, sv.floor(), "-=")
                with b.if_(sv >= 1.0):
                    b.assign(sv, 1.0, "-=")
        rx, ry, rz = emit_frac_to_cart(b, cell, (sx, sy, sz), pfx=f"{pfx}_r")
        b.assign(x, cell.lo0 + rx)
        b.assign(y, cell.lo1 + ry)
        b.assign(z, cell.lo2 + rz)


def emit_mic_delta(
    b: KernelBuilder,
    cell: CellParams,
    pt_a: Vec3,
    pt_b: Vec3,
    pfx: str = "mic",
) -> Vec3:
    """Compute exact minimum-image displacement ``dr = pt_b - pt_a`` into fresh ``f64`` vars."""
    dx = b.var(f"{pfx}_dx", "f64", pt_b[0] - pt_a[0])
    dy = b.var(f"{pfx}_dy", "f64", pt_b[1] - pt_a[1])
    dz = b.var(f"{pfx}_dz", "f64", pt_b[2] - pt_a[2])
    with b.if_(cell.is_tri.eq(0)) as br:
        for d, length, inv_l, pbc in (
            (dx, cell.lx, cell.inv_lx, cell.pbc0),
            (dy, cell.ly, cell.inv_ly, cell.pbc1),
            (dz, cell.lz, cell.inv_lz, cell.pbc2),
        ):
            with b.if_(pbc.ne(0).and_(length > 0.0)):
                b.assign(d, length * (d * inv_l).round(), "-=")
    with br.else_():
        sx, sy, sz = emit_cart_to_frac(b, cell, (dx, dy, dz), pfx=pfx)
        for sv, pbc in ((sx, cell.pbc0), (sy, cell.pbc1), (sz, cell.pbc2)):
            with b.if_(pbc.ne(0)):
                b.assign(sv, sv.round(), "-=")
        emit_frac_to_cart(b, cell, (sx, sy, sz), pfx=f"{pfx}_fc", dst=(dx, dy, dz))
        best_r2 = b.var(f"{pfx}_br2", "f64", norm2_3((dx, dy, dz)))
        with b.if_(best_r2 >= cell.r_vor_sq):
            ix_lim = b.let(f"{pfx}_ixl", cell.pbc0.ne(0).select(1, 0))
            iy_lim = b.let(f"{pfx}_iyl", cell.pbc1.ne(0).select(1, 0))
            iz_lim = b.let(f"{pfx}_izl", cell.pbc2.ne(0).select(1, 0))
            with b.for_(f"{pfx}_pass", 0, 2):
                imp = b.var(f"{pfx}_imp", "bool", False)
                cx = b.let(f"{pfx}_cx", dx)
                cy = b.let(f"{pfx}_cy", dy)
                cz = b.let(f"{pfx}_cz", dz)
                with b.for_(f"{pfx}_iz", -iz_lim, iz_lim + 1) as iz:
                    tz = b.let(f"{pfx}_tz", iz.cast("f64"))
                    with b.for_(f"{pfx}_iy", -iy_lim, iy_lim + 1) as iy:
                        ty = b.let(f"{pfx}_ty", iy.cast("f64"))
                        cand_y = b.let(f"{pfx}_ky", cy + ty * cell.ly + tz * cell.yz)
                        cand_z = b.let(f"{pfx}_kz", cz + tz * cell.lz)
                        yz2 = b.let(f"{pfx}_yz2", cand_y * cand_y + cand_z * cand_z)
                        with (
                            b.if_(yz2 < best_r2),
                            b.for_(f"{pfx}_ix", -ix_lim, ix_lim + 1) as ix,
                            b.if_(ix.ne(0).or_(iy.ne(0)).or_(iz.ne(0))),
                        ):
                            cand_x = b.let(
                                f"{pfx}_kx",
                                cx
                                + ix.cast("f64") * cell.lx
                                + ty * cell.xy
                                + tz * cell.xz,
                            )
                            r2 = b.let(f"{pfx}_r2", cand_x * cand_x + yz2)
                            with b.if_(r2 < best_r2 - 1e-14):
                                b.assign(best_r2, r2)
                                b.assign(dx, cand_x)
                                b.assign(dy, cand_y)
                                b.assign(dz, cand_z)
                                b.assign(imp, True)
                with b.if_(imp.not_()):
                    b.break_()
    return (dx, dy, dz)


def emit_ghost_slab_coords(
    b: KernelBuilder, cell: CellParams, pos: Vec3
) -> tuple[Vec3, Vec3]:
    """Compute perpendicular slab coordinates ``(u, h)`` for ortho or triclinic cells."""
    ux, uy, uz = (
        b.var("ux", "f64", 0.0),
        b.var("uy", "f64", 0.0),
        b.var("uz", "f64", 0.0),
    )
    hx, hy, hz = (
        b.var("hx", "f64", 0.0),
        b.var("hy", "f64", 0.0),
        b.var("hz", "f64", 0.0),
    )
    with b.if_(cell.is_tri.eq(0)) as br:
        b.assign(ux, pos[0] - cell.lo0)
        b.assign(uy, pos[1] - cell.lo1)
        b.assign(uz, pos[2] - cell.lo2)
        b.assign(hx, cell.lx)
        b.assign(hy, cell.ly)
        b.assign(hz, cell.lz)
    with br.else_():
        sxf, syf, szf = emit_cart_to_frac(
            b, cell, (pos[0] - cell.lo0, pos[1] - cell.lo1, pos[2] - cell.lo2), pfx="gs"
        )
        b.assign(hx, cell.hp0)
        b.assign(hy, cell.hp1)
        b.assign(hz, cell.hp2)
        b.assign(ux, sxf * hx)
        b.assign(uy, syf * hy)
        b.assign(uz, szf * hz)
    return (ux, uy, uz), (hx, hy, hz)


# ---------------------------------------------------------------------------
# SplitMix64 PRNG and Warp / Sub-Warp Reduction Patterns
# ---------------------------------------------------------------------------


def emit_splitmix64_u01(b: KernelBuilder, x_init: Val, out_name: str, pfx: str) -> Val:
    """Emit SplitMix64 hash + uniform ``(0, 1)`` FP64 sample bound to ``out_name``."""
    z0 = b.let(f"{pfx}_z0", x_init + 0x9E3779B97F4A7C15)
    z1 = b.let(f"{pfx}_z1", (z0 ^ (z0 >> 30)) * 0xBF58476D1CE4E5B9)
    z2 = b.let(f"{pfx}_z2", (z1 ^ (z1 >> 27)) * 0x94D049BB133111EB)
    z3 = b.let(f"{pfx}_z3", z2 ^ (z2 >> 31))
    return b.let(out_name, ((z3 >> 11).cast("f64") + 0.5) * (1.0 / 9007199254740992.0))


def emit_warp_sum_down(
    b: KernelBuilder, acc: Val, *, width: int = 32, tmp_name: str = "sh_acc"
) -> None:
    """In-place 32-lane butterfly-down sum reduction into lane 0."""
    sh = b.var(tmp_name, acc.dtype, 0)
    for off in (16, 8, 4, 2, 1):
        b.warp_shuffle("down", acc, off, dst=sh, width=width)
        b.assign(acc, sh, "+=")


def emit_subwarp8_bbox_butterfly(
    b: KernelBuilder, mins: Vec3, maxs: Vec3, *, tmp_name: str = "sh_v"
) -> None:
    """In-place 8-lane sub-warp min/max AABB butterfly reduction."""
    sh = b.var(tmp_name, "f32", 0.0)
    for off in (4, 2, 1):
        for v_min in mins:
            b.warp_shuffle("xor", v_min, off, dst=sh, width=8)
            b.assign(v_min, v_min.min(sh))
        for v_max in maxs:
            b.warp_shuffle("xor", v_max, off, dst=sh, width=8)
            b.assign(v_max, v_max.max(sh))


def emit_4warp_ballot_step(
    b: KernelBuilder,
    keep: Val,
    lane: Val,
    s_out_pos: BufRef,
    emit_write: Callable[[Val], None],
) -> None:
    """Compact active lanes via warp ballot + shared atomic reservation."""
    mask = b.warp_ballot(keep, dst="mask", width=32)
    pop = b.let("pop", mask.popc())
    with b.if_(pop > 0):
        w_base = b.var("w_base", "i32", 0)
        with b.if_(lane.eq(0)):
            s_out_pos.atomic_op("add", 0, pop, dst=w_base)
        b.warp_shuffle("idx", w_base, 0, dst=w_base, width=32)
        with b.if_(keep):
            rank = b.let(
                "rank", (mask & ((const(1, "u32") << lane.cast("u32")) - 1)).popc()
            )
            emit_write(w_base + rank)


def emit_4warp_count_epilogue(
    b: KernelBuilder,
    cnt: Val,
    wid: Val,
    lane: Val,
    s_wcnt: BufRef,
    d_cnt: BufRef,
    row_idx: Val,
) -> None:
    """Reduce 4 warps' counts through ``s_wcnt[4]`` and store to ``d_cnt[row_idx]``."""
    emit_warp_sum_down(b, cnt, tmp_name="sh_c")
    with b.if_(lane.eq(0)):
        s_wcnt[wid] = cnt
    b.barrier()
    with b.if_(b.tid().eq(0)):
        d_cnt[row_idx] = (s_wcnt[0] + s_wcnt[1]) + (s_wcnt[2] + s_wcnt[3])
