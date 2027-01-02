"""Core spatial wrapping, ghost halo, 3D cell-list, and warp-CSR neighbor kernels in ``low_ir``.

Replaces the final 6 hand-written ``__global__`` kernels in ``src/engine/gmd_kernels.cuh``
(bringing ``gmd_kernels.cuh`` to ZERO hand-written ``__global__`` kernels):

- ``wrap_and_hold``
- ``ghosts_count`` / ``ghosts_fill``
- ``count_cells``
- ``scatter_cells``
- ``nlist_warp_1_count`` / ``nlist_warp_1_fill`` / ``nlist_warp_4_count`` / ``nlist_warp_4_fill``
- ``update_ghosts_and_zero_f``
"""

from __future__ import annotations

from generative_compiler.low_ir.builder import KernelBuilder, const
from generative_compiler.low_ir.ir import KernelFunc, LowIrModule

from generativemd._codegen.low_ir_helpers import (
    add_cell_full_params,
    clamp_bin,
    emit_frac_to_cart,
    emit_ghost_slab_coords,
    emit_warp_sum_down,
    emit_wrap_point,
    image_in_slab,
    load3,
    store3,
    store4,
)


def _k_wrap_and_hold() -> KernelFunc:
    b = KernelBuilder(
        "wrap_and_hold",
        doc="Wrap local/subset coordinates into primary cell, snapshot x_hold, and set 1-based tags.",
    )
    n_items = b.param("n_items", "i32")
    cell = add_cell_full_params(b)
    d_x = b.buf("d_x", "f64", readonly=False)
    d_x_hold = b.buf("d_x_hold", "f64", readonly=False)
    d_tag = b.buf("d_tag", "i32", readonly=False)
    d_subset_atoms = b.buf("d_subset_atoms", "i32", readonly_cache=True)

    t = b.let("t", b.gid())
    with b.if_(t >= n_items):
        b.return_()
    i = b.var("i", "i32", t)
    with b.if_(d_subset_atoms.is_null().not_()):
        b.assign(i, d_subset_atoms[t])
    px, py, pz = load3(d_x, i)
    x, y, z = b.var("x", "f64", px), b.var("y", "f64", py), b.var("z", "f64", pz)
    emit_wrap_point(b, cell, x, y, z, "wh")
    store3(d_x, i, (x, y, z))
    store3(d_x_hold, i, (x, y, z))
    d_tag[i] = i + 1
    return b.build()


def _k_ghosts(*, fill: bool) -> KernelFunc:
    b = KernelBuilder(
        "ghosts_fill" if fill else "ghosts_count",
        doc="Multi-image periodic ghost halo counter/filler.",
    )
    nlocal = b.param("nlocal", "i32")
    cell = add_cell_full_params(b)
    nix = b.param("nix", "i32")
    niy = b.param("niy", "i32")
    niz = b.param("niz", "i32")
    r_list = b.param("r_list", "f64")
    d_x = b.buf("d_x", "f64", readonly=False)
    d_sys_type = b.buf("d_sys_type", "i32", readonly=False)
    d_tag = b.buf("d_tag", "i32", readonly=False)
    d_ghost_counts_or_off = b.buf("d_ghost_counts_or_off", "i32", readonly=False)
    d_ghost_owner = b.buf("d_ghost_owner", "i32", readonly=False)
    d_ghost_shift = b.buf("d_ghost_shift", "i32", readonly=False)

    i = b.let("i", b.gid())
    with b.if_(i >= nlocal):
        b.return_()
    px, py, pz = load3(d_x, i)
    xi, yi, zi = b.let("xi", px), b.let("yi", py), b.let("zi", pz)
    (ux, uy, uz), (hx, hy, hz) = emit_ghost_slab_coords(b, cell, (xi, yi, zi))
    r_pad = b.let("r_pad", r_list + 1e-6)
    ti = b.let("ti", d_sys_type[i] if fill else const(0, "i32"))
    pos = b.var("pos", "i32", d_ghost_counts_or_off[i] if fill else 0)

    with (
        b.for_("sz", -niz, niz + 1) as sz,
        b.if_(image_in_slab(uz, hz, sz, r_pad)),
        b.for_("sy", -niy, niy + 1) as sy,
        b.if_(image_in_slab(uy, hy, sy, r_pad)),
        b.for_("sx", -nix, nix + 1) as sx,
    ):
        nonzero = sx.ne(0).or_(sy.ne(0)).or_(sz.ne(0))
        with b.if_(nonzero.and_(image_in_slab(ux, hx, sx, r_pad))):
            if fill:
                g = b.let("g", nlocal + pos)
                d_ghost_owner[pos] = i
                store4(d_ghost_shift, pos, sx, sy, sz, 0)
                shx, shy, shz = emit_frac_to_cart(
                    b,
                    cell,
                    (sx.cast("f64"), sy.cast("f64"), sz.cast("f64")),
                    pfx="gh",
                )
                store3(d_x, g, (xi + shx, yi + shy, zi + shz))
                d_sys_type[g] = ti
                d_tag[g] = i + 1
            b.assign(pos, 1, "+=")
    if not fill:
        d_ghost_counts_or_off[i] = pos
    return b.build()


def _k_count_cells() -> KernelFunc:
    b = KernelBuilder("count_cells", doc="Count atoms into 3D cell grid buckets.")
    nall = b.param("nall", "i32")
    ox, oy, oz = b.param("ox", "f64"), b.param("oy", "f64"), b.param("oz", "f64")
    inv_hx = b.param("inv_hx", "f64")
    inv_hy = b.param("inv_hy", "f64")
    inv_hz = b.param("inv_hz", "f64")
    ncx, ncy, ncz = b.param("ncx", "i32"), b.param("ncy", "i32"), b.param("ncz", "i32")
    d_x = b.buf("d_x", "f64")
    d_atom_cell = b.buf("d_atom_cell", "i32", readonly=False)
    d_cell_counts = b.buf("d_cell_counts", "i32", readonly=False)

    a = b.let("a", b.gid())
    with b.if_(a >= nall):
        b.return_()
    px, py, pz = load3(d_x, a)
    cx = b.let("cx", clamp_bin((px - ox) * inv_hx, ncx))
    cy = b.let("cy", clamp_bin((py - oy) * inv_hy, ncy))
    cz = b.let("cz", clamp_bin((pz - oz) * inv_hz, ncz))
    cid = b.let("cid", (cz * ncy + cy) * ncx + cx)
    d_atom_cell[a] = cid
    d_cell_counts.atomic_op("add", cid, 1)
    return b.build()


def _k_scatter_cells() -> KernelFunc:
    b = KernelBuilder(
        "scatter_cells",
        doc="Scatter atoms (packed FP32 x,y,z,bitcast(a)) or cluster indices into 3D cell buckets.",
    )
    n_items = b.param("n_items", "i32")
    d_x = b.buf("d_x", "f64")
    d_item_cell = b.buf("d_item_cell", "i32")
    d_cell_write = b.buf("d_cell_write", "i32", readonly=False)
    d_cell_x4 = b.buf("d_cell_x4", "f32", readonly=False)
    d_cell_items = b.buf("d_cell_items", "i32", readonly=False)

    a = b.let("a", b.gid())
    with b.if_(a >= n_items):
        b.return_()
    cid = b.let("cid", d_item_cell[a])
    pos = d_cell_write.atomic_op("add", cid, 1, dst="pos")
    with b.if_(d_cell_x4.is_null().not_()) as br:
        px, py, pz = load3(d_x, a)
        store4(
            d_cell_x4,
            pos,
            px.cast("f32"),
            py.cast("f32"),
            pz.cast("f32"),
            a.bitcast("f32"),
        )
    with br.else_():
        d_cell_items[pos] = a
    return b.build()


def _k_nlist_warp(*, warps_per_blk: int, fill: bool) -> KernelFunc:
    b = KernelBuilder(
        f"nlist_warp_{warps_per_blk}_{'fill' if fill else 'count'}",
        launch_bounds=(warps_per_blk * 32,),
        workgroup_size=(warps_per_blk * 32, 1, 1),
        doc="Warp-per-atom coalesced 3D cell-list CSR neighbor list counter/filler.",
    )
    nlocal = b.param("nlocal", "i32")
    ncx, ncy, ncz = b.param("ncx", "i32"), b.param("ncy", "i32"), b.param("ncz", "i32")
    r_list_sq_f = b.param("r_list_sq_f", "f32")
    d_x = b.buf("d_x", "f64")
    d_atom_cell = b.buf("d_atom_cell", "i32")
    d_cell_start = b.buf("d_cell_start", "i32")
    d_cell_x4 = b.buf("d_cell_x4", "f32", readonly_cache=True)
    d_counts_or_row_ptr = b.buf("d_counts_or_row_ptr", "i32", readonly=False)
    d_col_idx = b.buf("d_col_idx", "i32", readonly=False)

    lane = b.let("lane", b.lane_id())
    i = b.let(
        "i", b.bid() if warps_per_blk == 1 else b.bid() * warps_per_blk + b.warp_id()
    )
    with b.if_(i >= nlocal):
        b.return_()
    px0, py0, pz0 = load3(d_x, i)
    xi = b.let("xi", px0.cast("f32"))
    yi = b.let("yi", py0.cast("f32"))
    zi = b.let("zi", pz0.cast("f32"))
    cid = b.let("cid", d_atom_cell[i])
    cx0 = b.let("cx0", cid % ncx)
    tmp_c = b.let("tmp_c", cid // ncx)
    cy0 = b.let("cy0", tmp_c % ncy)
    cz0 = b.let("cz0", tmp_c // ncy)
    xlo, xhi = b.let("xlo", (cx0 - 1).max(0)), b.let("xhi", (cx0 + 1).min(ncx - 1))
    ylo, yhi = b.let("ylo", (cy0 - 1).max(0)), b.let("yhi", (cy0 + 1).min(ncy - 1))
    zlo, zhi = b.let("zlo", (cz0 - 1).max(0)), b.let("zhi", (cz0 + 1).min(ncz - 1))
    acc = b.var("acc", "i32", d_counts_or_row_ptr[i] if fill else 0)
    lane_mask_lt = b.let("lane_mask_lt", (const(1, "u32") << lane.cast("u32")) - 1)

    with b.for_("cz", zlo, zhi + 1) as cz, b.for_("cy", ylo, yhi + 1) as cy:
        base = b.let("base", (cz * ncy + cy) * ncx)
        beg = b.let("beg", d_cell_start[base + xlo])
        end = b.let("end", d_cell_start[base + xhi + 1])
        with b.for_("k0", beg, end, step=32) as k0:
            k = b.let("k", k0 + lane)
            j = b.var("j", "i32", -1)
            hit = b.var("hit", "bool", False)
            with b.if_(k < end):
                k4 = 4 * k
                px = b.let("px", d_cell_x4[k4])
                py = b.let("py", d_cell_x4[k4 + 1])
                pz = b.let("pz", d_cell_x4[k4 + 2])
                pw = b.let("pw", d_cell_x4[k4 + 3])
                b.assign(j, pw.bitcast("i32"))
                dx, dy, dz = (
                    b.let("dx", px - xi),
                    b.let("dy", py - yi),
                    b.let("dz", pz - zi),
                )
                b.assign(
                    hit, j.ne(i).and_(dx.fma(dx, dy.fma(dy, dz * dz)) < r_list_sq_f)
                )
            if fill:
                mask = b.warp_ballot(hit, dst="mask", width=32)
                with b.if_(hit):
                    rank = b.let("rank", (mask & lane_mask_lt).popc())
                    d_col_idx[acc + rank] = j
                b.assign(acc, mask.popc(), "+=")
            else:
                with b.if_(hit):
                    b.assign(acc, 1, "+=")
    if not fill:
        emit_warp_sum_down(b, acc)
        with b.if_(lane.eq(0)):
            d_counts_or_row_ptr[i] = acc
    return b.build()


def _k_update_ghosts_and_zero_f() -> KernelFunc:
    b = KernelBuilder(
        "update_ghosts_and_zero_f",
        doc="Fused ghost coordinate update (with optional device cell override) and force zeroing.",
    )
    nlocal = b.param("nlocal", "i32")
    nall = b.param("nall", "i32")
    c_lx, c_ly, c_lz = (
        b.param("c_lx", "f64"),
        b.param("c_ly", "f64"),
        b.param("c_lz", "f64"),
    )
    c_xy, c_xz, c_yz = (
        b.param("c_xy", "f64"),
        b.param("c_xz", "f64"),
        b.param("c_yz", "f64"),
    )
    d_ghost_owner = b.buf("d_ghost_owner", "i32")
    d_ghost_shift = b.buf("d_ghost_shift", "i32")
    d_x = b.buf("d_x", "f64", readonly=False)
    d_f = b.buf("d_f", "f64", readonly=False)
    d_cell_h6 = b.buf("d_cell_h6", "f64")

    a = b.let("a", b.gid())
    with b.if_(a >= nall):
        b.return_()
    zero = const(0.0, "f64")
    store3(d_f, a, (zero, zero, zero))
    with b.if_(a >= nlocal):
        lx, ly, lz = (
            b.var("lx", "f64", c_lx),
            b.var("ly", "f64", c_ly),
            b.var("lz", "f64", c_lz),
        )
        xy, xz, yz = (
            b.var("xy", "f64", c_xy),
            b.var("xz", "f64", c_xz),
            b.var("yz", "f64", c_yz),
        )
        with b.if_(d_cell_h6.is_null().not_()):
            for idx, v_h in enumerate((lx, ly, lz, xy, xz, yz)):
                b.assign(v_h, d_cell_h6[idx])
        g_idx = b.let("g_idx", a - nlocal)
        owner = b.let("owner", d_ghost_owner[g_idx])
        gs0, gs1, gs2 = load3(d_ghost_shift, g_idx, stride=4)
        sx, sy, sz = (
            b.let("sx", gs0.cast("f64")),
            b.let("sy", gs1.cast("f64")),
            b.let("sz", gs2.cast("f64")),
        )
        ox, oy, oz = load3(d_x, owner)
        store3(
            d_x,
            a,
            (
                ox + (lx * sx + xy * sy + xz * sz),
                oy + (ly * sy + yz * sz),
                oz + lz * sz,
            ),
        )
    return b.build()


def spatial_nlist_low_ir_module() -> LowIrModule:
    """Return the verified ``LowIrModule`` for all spatial wrap/ghost/cell/nlist kernels."""
    return LowIrModule(
        kernels=(
            _k_wrap_and_hold(),
            _k_ghosts(fill=False),
            _k_ghosts(fill=True),
            _k_count_cells(),
            _k_scatter_cells(),
            _k_nlist_warp(warps_per_blk=1, fill=False),
            _k_nlist_warp(warps_per_blk=1, fill=True),
            _k_nlist_warp(warps_per_blk=4, fill=False),
            _k_nlist_warp(warps_per_blk=4, fill=True),
            _k_update_ghosts_and_zero_f(),
        ),
        metadata=(("module", "generativemd_spatial_nlist"),),
    )
