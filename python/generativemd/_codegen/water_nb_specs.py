"""Specialized 3-site rigid water & solute NB builder kernels in ``generative_compiler.low_ir``.

Replaces all 11 remaining hand-written ``__global__`` kernels in
``src/engine/gmd_nb_water.cuh`` (bringing ALL of ``generativemd/src/`` to ZERO
hand-written ``__global__`` kernels):

- ``wrap_and_hold_waters``
- ``mark_col_z_segments``
- ``write_seg_bounds``
- ``scatter_seg_clusters_water`` / ``scatter_seg_clusters_solute``
- ``subset_ghosts_count`` / ``subset_ghosts_fill``
- ``scatter_ghost_clusters_water`` / ``scatter_ghost_clusters_solute``
- ``pack_water_coords``
- ``pack_solute_coords``
- ``sw_pairs_count`` / ``sw_pairs_fill``
- ``canon_pairs_count_self`` / ``canon_pairs_fill_self``
- ``canon_pairs_count_cross`` / ``canon_pairs_fill_cross``
- ``prune_pairs_live_noexcl`` / ``prune_pairs_live_excl``
"""

from __future__ import annotations

from generative_compiler.low_ir.builder import BufRef, KernelBuilder, Val, const
from generative_compiler.low_ir.ir import KernelFunc, LowIrModule

from generativemd._codegen.low_ir_helpers import (
    Vec3,
    aabb_dist2,
    add_cell_full_params,
    clamp_bin,
    emit_4warp_ballot_step,
    emit_4warp_count_epilogue,
    emit_cart_to_frac,
    emit_frac_to_cart,
    emit_ghost_slab_coords,
    emit_mic_delta,
    emit_subwarp8_bbox_butterfly,
    emit_wrap_point,
    image_in_slab,
    load3,
    store3,
    store4,
)


def _k_wrap_and_hold_waters() -> KernelFunc:
    b = KernelBuilder(
        "wrap_and_hold_waters",
        doc="Molecule-coherent PBC wrap and x_hold snapshot for rigid 3-site waters.",
    )
    n_water = b.param("n_water", "i32")
    cell = add_cell_full_params(b)
    d_water_atoms = b.buf("d_water_atoms", "i32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly=False)
    d_x_hold = b.buf("d_x_hold", "f64", readonly=False)
    d_tag = b.buf("d_tag", "i32", readonly=False)

    w = b.let("w", b.gid())
    with b.if_(w >= n_water):
        b.return_()
    w_atoms = load3(d_water_atoms, w)
    io, ih1, ih2 = (
        b.let("io", w_atoms[0]),
        b.let("ih1", w_atoms[1]),
        b.let("ih2", w_atoms[2]),
    )
    po = load3(d_x, io)
    ox, oy, oz = (
        b.var("ox", "f64", po[0]),
        b.var("oy", "f64", po[1]),
        b.var("oz", "f64", po[2]),
    )
    d1 = emit_mic_delta(b, cell, (ox, oy, oz), load3(d_x, ih1), "wh1")
    d2 = emit_mic_delta(b, cell, (ox, oy, oz), load3(d_x, ih2), "wh2")
    emit_wrap_point(b, cell, ox, oy, oz, "ww")
    h1 = (b.let("h1x", ox + d1[0]), b.let("h1y", oy + d1[1]), b.let("h1z", oz + d1[2]))
    h2 = (b.let("h2x", ox + d2[0]), b.let("h2y", oy + d2[1]), b.let("h2z", oz + d2[2]))
    for idx, pt in ((io, (ox, oy, oz)), (ih1, h1), (ih2, h2)):
        store3(d_x, idx, pt)
        store3(d_x_hold, idx, pt)
        d_tag[idx] = idx + 1
    return b.build()


def _k_mark_col_z_segments() -> KernelFunc:
    b = KernelBuilder(
        "mark_col_z_segments",
        doc="Mark starts of contiguous column+z-gap segments along sorted array.",
    )
    n_items = b.param("n_items", "i32")
    stride = b.param("stride", "i32")
    z_gap_cut = b.param("z_gap_cut", "f64")
    d_sorted_keys = b.buf("d_sorted_keys", "u32", readonly_cache=True)
    d_sorted_idx = b.buf("d_sorted_idx", "i32", readonly_cache=True)
    d_items = b.buf("d_items", "i32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_seg_flags = b.buf("d_seg_flags", "i32", readonly=False)

    k = b.let("k", b.gid())
    with b.if_(k >= n_items):
        b.return_()
    with b.if_(k.eq(0)):
        d_seg_flags[0] = 1
        b.return_()
    col_cur = b.let("col_cur", d_sorted_keys[k] >> 16)
    col_prev = b.let("col_prev", d_sorted_keys[k - 1] >> 16)
    with b.if_(col_cur.ne(col_prev)):
        d_seg_flags[k] = 1
        b.return_()
    a_cur = b.let("a_cur", d_items[stride * d_sorted_idx[k]])
    a_prev = b.let("a_prev", d_items[stride * d_sorted_idx[k - 1]])
    dz = b.let("dz", d_x[3 * a_cur + 2] - d_x[3 * a_prev + 2])
    d_seg_flags[k] = (abs(dz) > z_gap_cut).select(1, 0)
    return b.build()


def _k_write_seg_bounds() -> KernelFunc:
    b = KernelBuilder(
        "write_seg_bounds",
        doc="Write per-segment start offsets and sentinel n_items.",
    )
    n_items = b.param("n_items", "i32")
    d_seg_flags = b.buf("d_seg_flags", "i32", readonly_cache=True)
    d_seg_id_1b = b.buf("d_seg_id_1b", "i32", readonly_cache=True)
    d_seg_a_off = b.buf("d_seg_a_off", "i32", readonly=False)

    k = b.let("k", b.gid())
    with b.if_(k >= n_items):
        b.return_()
    seg = b.let("seg", d_seg_id_1b[k] - 1)
    with b.if_(d_seg_flags[k].ne(0)):
        d_seg_a_off[seg] = k
    with b.if_(k.eq(n_items - 1)):
        d_seg_a_off[seg + 1] = n_items
    return b.build()


def _k_scatter_seg_clusters(*, solute: bool) -> KernelFunc:
    b = KernelBuilder(
        "scatter_seg_clusters_solute" if solute else "scatter_seg_clusters_water",
        doc="Scatter gap-split column-Z segments into 8-slot water or solute clusters.",
    )
    n_items = b.param("n_items", "i32")
    d_item_atoms = b.buf("d_item_atoms", "i32", readonly_cache=True)
    d_seg_id_1b = b.buf("d_seg_id_1b", "i32", readonly_cache=True)
    d_sorted_idx = b.buf("d_sorted_idx", "i32", readonly_cache=True)
    d_seg_a_off = b.buf("d_seg_a_off", "i32", readonly_cache=True)
    d_seg_c_off = b.buf("d_seg_c_off", "i32", readonly_cache=True)
    d_nb_atom_type = b.buf("d_nb_atom_type", "i32", readonly_cache=True)
    d_q = b.buf("d_q", "f64", readonly_cache=True)
    d_c2item = b.buf("d_c2item", "i32", readonly=False)
    d_c_shift = b.buf("d_c_shift", "i32", readonly=False)
    d_ctype = b.buf("d_ctype", "i32", readonly=False)
    d_c_q = b.buf("d_c_q", "f32", readonly=False)

    k = b.let("k", b.gid())
    with b.if_(k >= n_items):
        b.return_()
    seg = b.let("seg", d_seg_id_1b[k] - 1)
    rank = b.let("rank", k - d_seg_a_off[seg])
    slot = b.let("slot", (d_seg_c_off[seg] + (rank >> 3)) * 8 + (rank & 7))
    idx = b.let("idx", d_sorted_idx[k])
    val = b.let("val", d_item_atoms[idx] if solute else idx)
    d_c2item[slot] = val
    store4(d_c_shift, slot, 0, 0, 0, 0)
    if solute:
        d_ctype[slot] = d_nb_atom_type[val]
        d_c_q[slot] = d_q[val].cast("f32")
    return b.build()


def _k_subset_ghosts(*, fill: bool) -> KernelFunc:
    b = KernelBuilder(
        "subset_ghosts_fill" if fill else "subset_ghosts_count",
        doc="Periodic-image ghost counter and 3D-cell bucketer for water/solute subsets.",
    )
    n_items = b.param("n_items", "i32")
    stride = b.param("stride", "i32")
    cell = add_cell_full_params(b)
    n_img_x, n_img_y, n_img_z = (
        b.param("n_img_x", "i32"),
        b.param("n_img_y", "i32"),
        b.param("n_img_z", "i32"),
    )
    r_list = b.param("r_list", "f64")
    ox, oy, oz = b.param("ox", "f64"), b.param("oy", "f64"), b.param("oz", "f64")
    inv_hx = b.param("inv_hx", "f64")
    inv_hy = b.param("inv_hy", "f64")
    inv_hz = b.param("inv_hz", "f64")
    gx_n, gy_n, gz_n = (
        b.param("gx_n", "i32"),
        b.param("gy_n", "i32"),
        b.param("gz_n", "i32"),
    )
    d_item_atoms = b.buf("d_item_atoms", "i32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_counts_or_off = b.buf(
        "d_counts_or_off", "i32", readonly=False, readonly_cache=True
    )
    d_g_owner = b.buf("d_g_owner", "i32", readonly=False)
    d_g_shift = b.buf("d_g_shift", "i32", readonly=False)
    d_g_cell = b.buf("d_g_cell", "i32", readonly=False)
    d_gcell_cnt = b.buf("d_gcell_cnt", "i32", readonly=False)

    idx = b.let("idx", b.gid())
    with b.if_(idx >= n_items):
        b.return_()
    a = b.let("a", d_item_atoms[idx * stride])
    pa = load3(d_x, a)
    x, y, z = b.let("x", pa[0]), b.let("y", pa[1]), b.let("z", pa[2])
    (ux, uy, uz), (hx, hy, hz) = emit_ghost_slab_coords(b, cell, (x, y, z))
    r_pad = b.let("r_pad", r_list + 1e-6)
    pos = b.var("pos", "i32", d_counts_or_off[idx] if fill else 0)

    with (
        b.for_("sz", -n_img_z, n_img_z + 1) as sz,
        b.if_(image_in_slab(uz, hz, sz, r_pad)),
        b.for_("sy", -n_img_y, n_img_y + 1) as sy,
        b.if_(image_in_slab(uy, hy, sy, r_pad)),
        b.for_("sx", -n_img_x, n_img_x + 1) as sx,
    ):
        nonzero = sx.ne(0).or_(sy.ne(0)).or_(sz.ne(0))
        with b.if_(nonzero.and_(image_in_slab(ux, hx, sx, r_pad))):
            if fill:
                shx, shy, shz = emit_frac_to_cart(
                    b,
                    cell,
                    (sx.cast("f64"), sy.cast("f64"), sz.cast("f64")),
                    pfx="sg",
                )
                ix = b.let("ix", clamp_bin(((x + shx) - ox) * inv_hx, gx_n))
                iy = b.let("iy", clamp_bin(((y + shy) - oy) * inv_hy, gy_n))
                iz = b.let("iz", clamp_bin(((z + shz) - oz) * inv_hz, gz_n))
                cid = b.let("cid", (ix * gy_n + iy) * gz_n + iz)
                d_g_owner[pos] = stride.eq(3).select(idx, a)
                store4(d_g_shift, pos, sx, sy, sz, 0)
                d_g_cell[pos] = cid
                d_gcell_cnt.atomic_op("add", cid, 1)
            b.assign(pos, 1, "+=")
    if not fill:
        d_counts_or_off[idx] = pos
    return b.build()


def _k_scatter_ghost_clusters(*, solute: bool) -> KernelFunc:
    b = KernelBuilder(
        "scatter_ghost_clusters_solute" if solute else "scatter_ghost_clusters_water",
        doc="Scatter subset ghost entries into 8-slot water or solute ghost clusters.",
    )
    n_ghost = b.param("n_ghost", "i32")
    n_local_clusters = b.param("n_local_clusters", "i32")
    d_g_owner = b.buf("d_g_owner", "i32")
    d_g_shift = b.buf("d_g_shift", "i32")
    d_g_cell = b.buf("d_g_cell", "i32")
    d_gcell_write = b.buf("d_gcell_write", "i32", readonly=False)
    d_gcell_c_off = b.buf("d_gcell_c_off", "i32", readonly_cache=True)
    d_nb_atom_type = b.buf("d_nb_atom_type", "i32", readonly_cache=True)
    d_q = b.buf("d_q", "f64", readonly_cache=True)
    d_c2item = b.buf("d_c2item", "i32", readonly=False)
    d_c_shift = b.buf("d_c_shift", "i32", readonly=False)
    d_ctype = b.buf("d_ctype", "i32", readonly=False)
    d_c_q = b.buf("d_c_q", "f32", readonly=False)

    g = b.let("g", b.gid())
    with b.if_(g >= n_ghost):
        b.return_()
    cid = b.let("cid", d_g_cell[g])
    rank = d_gcell_write.atomic_op("add", cid, 1, dst="rank")
    slot = b.let(
        "slot", (n_local_clusters + d_gcell_c_off[cid] + (rank >> 3)) * 8 + (rank & 7)
    )
    owner = b.let("owner", d_g_owner[g])
    d_c2item[slot] = owner
    g4 = 4 * g
    store4(
        d_c_shift,
        slot,
        d_g_shift[g4],
        d_g_shift[g4 + 1],
        d_g_shift[g4 + 2],
        d_g_shift[g4 + 3],
    )
    if solute:
        d_ctype[slot] = d_nb_atom_type[owner]
        d_c_q[slot] = d_q[owner].cast("f32")
    return b.build()


def _emit_cell_override_lo_h6(
    b: KernelBuilder,
    c_vals: tuple[Val, ...],
    d_cell_d: BufRef,
) -> tuple[Val, ...]:
    names = ("lo0", "lo1", "lo2", "lx", "ly", "lz", "xy", "xz", "yz")
    out = tuple(b.var(nm, "f64", v0) for nm, v0 in zip(names, c_vals, strict=True))
    with b.if_(d_cell_d.is_null().not_()):
        for idx, var in enumerate(out):
            b.assign(var, d_cell_d[idx])
    return out


def _emit_slot_shift(
    b: KernelBuilder,
    slot: Val,
    local_slots: Val,
    d_shift: BufRef,
    cell9: tuple[Val, ...],
) -> Vec3:
    lo0, lo1, lo2, lx, ly, lz, xy, xz, yz = cell9
    shx, shy, shz = (
        b.var("shx", "f64", -lo0),
        b.var("shy", "f64", -lo1),
        b.var("shz", "f64", -lo2),
    )
    with b.if_(slot >= local_slots):
        s0, s1, s2 = load3(d_shift, slot, stride=4)
        sx, sy, sz = (
            b.let("sx", s0.cast("f64")),
            b.let("sy", s1.cast("f64")),
            b.let("sz", s2.cast("f64")),
        )
        b.assign(shx, lx * sx + xy * sy + xz * sz, "+=")
        b.assign(shy, ly * sy + yz * sz, "+=")
        b.assign(shz, lz * sz, "+=")
    return (shx, shy, shz)


def _emit_subwarp8_bbox_reduce(
    b: KernelBuilder,
    bbmin: BufRef,
    bbmax: BufRef,
    slot: Val,
    mins: Vec3,
    maxs: Vec3,
) -> None:
    with b.if_(bbmin.is_null().not_()):
        emit_subwarp8_bbox_butterfly(b, mins, maxs, tmp_name="sh_b")
        with b.if_((b.tid() & 7).eq(0)):
            c_bb = b.let("c_bb", slot >> 3)
            store4(bbmin, c_bb, mins[0], mins[1], mins[2], 0.0)
            store4(bbmax, c_bb, maxs[0], maxs[1], maxs[2], 0.0)


def _k_pack_water_coords() -> KernelFunc:
    b = KernelBuilder(
        "pack_water_coords",
        doc="Pack 3-site water coordinates with optional fused 8-slot live AABB reduction.",
    )
    total_slots = b.param("total_slots", "i32")
    local_slots = b.param("local_slots", "i32")
    c_vals = tuple(
        b.param(nm, "f64")
        for nm in (
            "c_lo0",
            "c_lo1",
            "c_lo2",
            "c_lx",
            "c_ly",
            "c_lz",
            "c_xy",
            "c_xz",
            "c_yz",
        )
    )
    d_wc2w = b.buf("d_wc2w", "i32", readonly_cache=True)
    d_wc_shift = b.buf("d_wc_shift", "i32", readonly_cache=True)
    d_water_atoms = b.buf("d_water_atoms", "i32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_wxO = b.buf("d_wxO", "f32", readonly=False)
    d_wxH1 = b.buf("d_wxH1", "f32", readonly=False)
    d_wxH2 = b.buf("d_wxH2", "f32", readonly=False)
    d_cell_d = b.buf("d_cell_d", "f64")
    d_wbbmin_live = b.buf("d_wbbmin_live", "f32", readonly=False)
    d_wbbmax_live = b.buf("d_wbbmax_live", "f32", readonly=False)

    slot = b.let("slot", b.gid())
    with b.if_(slot >= total_slots):
        b.return_()
    cell9 = _emit_cell_override_lo_h6(b, c_vals, d_cell_d)
    w = b.let("w", d_wc2w[slot])
    mins = (
        b.var("xmin", "f32", 1e30),
        b.var("ymin", "f32", 1e30),
        b.var("zmin", "f32", 1e30),
    )
    maxs = (
        b.var("xmax", "f32", -1e30),
        b.var("ymax", "f32", -1e30),
        b.var("zmax", "f32", -1e30),
    )
    with b.if_(w < 0) as br:
        for buf in (d_wxO, d_wxH1, d_wxH2):
            store4(buf, slot, 1e12, 1e12, 1e12, 0.0)
    with br.else_():
        wa = load3(d_water_atoms, w)
        io, ih1, ih2 = b.let("io", wa[0]), b.let("ih1", wa[1]), b.let("ih2", wa[2])
        shx, shy, shz = _emit_slot_shift(b, slot, local_slots, d_wc_shift, cell9)
        pts: list[Vec3] = []
        for pfx, atom, out_buf in (
            ("o", io, d_wxO),
            ("h1", ih1, d_wxH1),
            ("h2", ih2, d_wxH2),
        ):
            p = load3(d_x, atom)
            px = b.let(f"{pfx}x", (p[0] + shx).cast("f32"))
            py = b.let(f"{pfx}y", (p[1] + shy).cast("f32"))
            pz = b.let(f"{pfx}z", (p[2] + shz).cast("f32"))
            store4(out_buf, slot, px, py, pz, 0.0)
            pts.append((px, py, pz))
        with b.if_(d_wbbmin_live.is_null().not_()):
            for c in range(3):
                b.assign(mins[c], pts[0][c].min(pts[1][c].min(pts[2][c])))
                b.assign(maxs[c], pts[0][c].max(pts[1][c].max(pts[2][c])))
    _emit_subwarp8_bbox_reduce(b, d_wbbmin_live, d_wbbmax_live, slot, mins, maxs)
    return b.build()


def _k_pack_solute_coords() -> KernelFunc:
    b = KernelBuilder(
        "pack_solute_coords",
        doc="Pack solute coordinates with shift-based PBC and optional live AABB reduction.",
    )
    total_slots = b.param("total_slots", "i32")
    local_slots = b.param("local_slots", "i32")
    c_vals = tuple(
        b.param(nm, "f64")
        for nm in (
            "c_lo0",
            "c_lo1",
            "c_lo2",
            "c_lx",
            "c_ly",
            "c_lz",
            "c_xy",
            "c_xz",
            "c_yz",
        )
    )
    d_sc2a = b.buf("d_sc2a", "i32", readonly_cache=True)
    d_sc_shift = b.buf("d_sc_shift", "i32", readonly_cache=True)
    d_sc_q = b.buf("d_sc_q", "f32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_scx4 = b.buf("d_scx4", "f32", readonly=False)
    d_cell_d = b.buf("d_cell_d", "f64")
    d_sbbmin_live = b.buf("d_sbbmin_live", "f32", readonly=False)
    d_sbbmax_live = b.buf("d_sbbmax_live", "f32", readonly=False)

    slot = b.let("slot", b.gid())
    with b.if_(slot >= total_slots):
        b.return_()
    cell9 = _emit_cell_override_lo_h6(b, c_vals, d_cell_d)
    a = b.let("a", d_sc2a[slot])
    mins = (
        b.var("xmin", "f32", 1e30),
        b.var("ymin", "f32", 1e30),
        b.var("zmin", "f32", 1e30),
    )
    maxs = (
        b.var("xmax", "f32", -1e30),
        b.var("ymax", "f32", -1e30),
        b.var("zmax", "f32", -1e30),
    )
    with b.if_(a < 0) as br:
        store4(d_scx4, slot, 0.0, 0.0, 0.0, 0.0)
    with br.else_():
        shx, shy, shz = _emit_slot_shift(b, slot, local_slots, d_sc_shift, cell9)
        pa = load3(d_x, a)
        px = b.let("px", (pa[0] + shx).cast("f32"))
        py = b.let("py", (pa[1] + shy).cast("f32"))
        pz = b.let("pz", (pa[2] + shz).cast("f32"))
        store4(d_scx4, slot, px, py, pz, d_sc_q[slot])
        for c, pv in enumerate((px, py, pz)):
            b.assign(mins[c], pv)
            b.assign(maxs[c], pv)
    _emit_subwarp8_bbox_reduce(b, d_sbbmin_live, d_sbbmax_live, slot, mins, maxs)
    return b.build()


def _k_sw_pairs(*, fill: bool) -> KernelFunc:
    b = KernelBuilder(
        "sw_pairs_fill" if fill else "sw_pairs_count",
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="Solute-water 27-neighbor-cell pair counter/filler.",
    )
    n_si = b.param("n_si", "i32")
    w_ox, w_oy, w_oz = (
        b.param("w_ox", "f32"),
        b.param("w_oy", "f32"),
        b.param("w_oz", "f32"),
    )
    w_inv_hx = b.param("w_inv_hx", "f32")
    w_inv_hy = b.param("w_inv_hy", "f32")
    w_inv_hz = b.param("w_inv_hz", "f32")
    w_ncx, w_ncy, w_ncz = (
        b.param("w_ncx", "i32"),
        b.param("w_ncy", "i32"),
        b.param("w_ncz", "i32"),
    )
    r_list_sw_sq = b.param("r_list_sw_sq", "f32")
    d_sbbmin = b.buf("d_sbbmin", "f32", readonly_cache=True)
    d_sbbmax = b.buf("d_sbbmax", "f32", readonly_cache=True)
    d_wcell_start = b.buf("d_wcell_start", "i32", readonly_cache=True)
    d_wcell_clusters = b.buf("d_wcell_clusters", "i32", readonly_cache=True)
    d_wbbmin = b.buf("d_wbbmin", "f32", readonly_cache=True)
    d_wbbmax = b.buf("d_wbbmax", "f32", readonly_cache=True)
    d_cnt_or_row_ptr = b.buf(
        "d_cnt_or_row_ptr", "i32", readonly=False, readonly_cache=True
    )
    d_sw_col_idx = b.buf("d_sw_col_idx", "i32", readonly=False)
    s_buf = b.shared("s_out_pos", "i32", 1) if fill else b.shared("s_wcnt", "i32", 4)

    si = b.let("si", b.bid())
    with b.if_(si >= n_si, uniform=True):
        b.return_()
    wid, lane = b.let("wid", b.warp_id()), b.let("lane", b.lane_id())
    if fill:
        with b.if_(b.tid().eq(0)):
            s_buf[0] = d_cnt_or_row_ptr[si]
        b.barrier()

    bi0 = load3(d_sbbmin, si, stride=4)
    bi1 = load3(d_sbbmax, si, stride=4)
    bi0_v = (b.let("bi0x", bi0[0]), b.let("bi0y", bi0[1]), b.let("bi0z", bi0[2]))
    bi1_v = (b.let("bi1x", bi1[0]), b.let("bi1y", bi1[1]), b.let("bi1z", bi1[2]))
    cx = b.let("cx", 0.5 * (bi0_v[0] + bi1_v[0]))
    cy = b.let("cy", 0.5 * (bi0_v[1] + bi1_v[1]))
    cz = b.let("cz", 0.5 * (bi0_v[2] + bi1_v[2]))
    ix = b.let("ix", clamp_bin((cx - w_ox) * w_inv_hx, w_ncx))
    iy = b.let("iy", clamp_bin((cy - w_oy) * w_inv_hy, w_ncy))
    iz = b.let("iz", clamp_bin((cz - w_oz) * w_inv_hz, w_ncz))
    cnt = b.var("cnt", "i32", 0) if not fill else None

    with b.for_("c_off", wid, 27, step=4) as c_off:
        nx = b.let("nx", ix + (c_off // 9) - 1)
        ny = b.let("ny", iy + ((c_off // 3) % 3) - 1)
        nz = b.let("nz", iz + (c_off % 3) - 1)
        in_bounds = (
            (nx >= 0)
            .and_(nx < w_ncx)
            .and_((ny >= 0).and_(ny < w_ncy))
            .and_((nz >= 0).and_(nz < w_ncz))
        )
        with b.if_(in_bounds):
            ncid = b.let("ncid", (nx * w_ncy + ny) * w_ncz + nz)
            beg = b.let("beg", d_wcell_start[ncid])
            end = b.let("end", d_wcell_start[ncid + 1])
            with b.for_("p_base", beg, end, step=32) as p_base:
                p = b.let("p", p_base + lane)
                wj = b.var("wj", "i32", -1)
                keep = b.var("keep", "bool", False)
                with b.if_(p < end):
                    b.assign(wj, d_wcell_clusters[p])
                    bj0 = load3(d_wbbmin, wj, stride=4)
                    bj1 = load3(d_wbbmax, wj, stride=4)
                    b.assign(keep, aabb_dist2(bi0_v, bi1_v, bj0, bj1) <= r_list_sw_sq)
                if fill:

                    def _write(pos: Val, _wj: Val = wj) -> None:
                        d_sw_col_idx[pos] = _wj

                    emit_4warp_ballot_step(b, keep, lane, s_buf, _write)
                else:
                    assert cnt is not None
                    with b.if_(keep):
                        b.assign(cnt, 1, "+=")
    if not fill:
        assert cnt is not None
        emit_4warp_count_epilogue(b, cnt, wid, lane, s_buf, d_cnt_or_row_ptr, si)
    return b.build()


def _k_canon_pairs(*, fill: bool, self_half: bool) -> KernelFunc:
    b = KernelBuilder(
        f"canon_pairs_{'fill' if fill else 'count'}_{'self' if self_half else 'cross'}",
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="Canonical 27-shift periodic cluster pair counter/filler (W3-W3 half or S-W cross).",
    )
    n_i = b.param("n_i", "i32")
    cell = add_cell_full_params(b)
    ncx, ncy, ncz = b.param("ncx", "i32"), b.param("ncy", "i32"), b.param("ncz", "i32")
    r_list_sq = b.param("r_list_sq", "f32")
    d_ic_cell = b.buf("d_ic_cell", "i32", readonly_cache=True)
    d_ibbmin = b.buf("d_ibbmin", "f32", readonly_cache=True)
    d_ibbmax = b.buf("d_ibbmax", "f32", readonly_cache=True)
    d_jcell_start = b.buf("d_jcell_start", "i32", readonly_cache=True)
    d_jcell_clusters = b.buf("d_jcell_clusters", "i32", readonly_cache=True)
    d_jbbmin = b.buf("d_jbbmin", "f32", readonly_cache=True)
    d_jbbmax = b.buf("d_jbbmax", "f32", readonly_cache=True)
    d_cnt_or_row_ptr = b.buf(
        "d_cnt_or_row_ptr", "i32", readonly=False, readonly_cache=True
    )
    d_out_ci = b.buf("d_out_ci", "i32", readonly=False)
    d_out_col_idx = b.buf("d_out_col_idx", "i32", readonly=False)
    s_buf = b.shared("s_out_pos", "i32", 1) if fill else b.shared("s_wcnt", "i32", 4)

    ci = b.let("ci", b.bid())
    with b.if_(ci >= n_i, uniform=True):
        b.return_()
    wid, lane = b.let("wid", b.warp_id()), b.let("lane", b.lane_id())
    if fill:
        with b.if_(b.tid().eq(0)):
            s_buf[0] = d_cnt_or_row_ptr[ci]
        b.barrier()

    bi0 = load3(d_ibbmin, ci, stride=4)
    bi1 = load3(d_ibbmax, ci, stride=4)
    bi0_v = (b.let("bi0x", bi0[0]), b.let("bi0y", bi0[1]), b.let("bi0z", bi0[2]))
    bi1_v = (b.let("bi1x", bi1[0]), b.let("bi1y", bi1[1]), b.let("bi1z", bi1[2]))
    if self_half:
        cid = b.let("cid", d_ic_cell[ci])
        iz = b.let("iz", cid % ncz)
        tmp_c = b.let("tmp_c", cid // ncz)
        iy, ix = b.let("iy", tmp_c % ncy), b.let("ix", tmp_c // ncy)
    else:
        fx, fy, fz = emit_cart_to_frac(
            b,
            cell,
            (
                0.5 * (bi0_v[0] + bi1_v[0]).cast("f64"),
                0.5 * (bi0_v[1] + bi1_v[1]).cast("f64"),
                0.5 * (bi0_v[2] + bi1_v[2]).cast("f64"),
            ),
            pfx="cp",
        )
        for fv in (fx, fy, fz):
            b.assign(fv, fv.floor(), "-=")
        ix = b.let("ix", clamp_bin(fx * ncx.cast("f64"), ncx))
        iy = b.let("iy", clamp_bin(fy * ncy.cast("f64"), ncy))
        iz = b.let("iz", clamp_bin(fz * ncz.cast("f64"), ncz))
    cnt = b.var("cnt", "i32", 0) if not fill else None

    def _emit_shift_cell(
        nx: Val, ny: Val, nz: Val, sx: Val, sy: Val, sz: Val, sc: Val
    ) -> None:
        shx, shy, shz = (
            b.var("shx", "f32", 0.0),
            b.var("shy", "f32", 0.0),
            b.var("shz", "f32", 0.0),
        )
        with b.if_(sc.ne(13)):
            fsx, fsy, fsz = (
                b.let("fsx", sx.cast("f64")),
                b.let("fsy", sy.cast("f64")),
                b.let("fsz", sz.cast("f64")),
            )
            b.assign(shx, (fsx * cell.lx + fsy * cell.xy + fsz * cell.xz).cast("f32"))
            b.assign(shy, (fsy * cell.ly + fsz * cell.yz).cast("f32"))
            b.assign(shz, (fsz * cell.lz).cast("f32"))
        ncid = b.let("ncid", (nx * ncy + ny) * ncz + nz)
        beg = b.let("beg", d_jcell_start[ncid])
        end = b.let("end", d_jcell_start[ncid + 1])
        with b.for_("p_base", beg, end, step=32) as p_base:
            p = b.let("p", p_base + lane)
            wj = b.var("wj", "i32", -1)
            keep = b.var("keep", "bool", False)
            with b.if_(p < end):
                b.assign(wj, d_jcell_clusters[p])
                ok_half = b.var("ok_half", "bool", True)
                if self_half:
                    with b.if_(sc.eq(13).and_(wj.ne(ci))):
                        b.assign(
                            ok_half, ((ci + wj) & 1).ne(0).select(wj > ci, wj < ci)
                        )
                with b.if_(ok_half):
                    bj0 = load3(d_jbbmin, wj, stride=4)
                    bj1 = load3(d_jbbmax, wj, stride=4)
                    b.assign(
                        keep,
                        aabb_dist2(
                            bi0_v,
                            bi1_v,
                            (bj0[0] + shx, bj0[1] + shy, bj0[2] + shz),
                            (bj1[0] + shx, bj1[1] + shy, bj1[2] + shz),
                        )
                        <= r_list_sq,
                    )
            if fill:

                def _write(
                    pos: Val, _ci: Val = ci, _sc: Val = sc, _wj: Val = wj
                ) -> None:
                    if self_half:
                        d_out_ci[pos] = _ci
                    d_out_col_idx[pos] = (
                        (_sc.cast("u32") << 27) | _wj.cast("u32")
                    ).cast("i32")

                emit_4warp_ballot_step(b, keep, lane, s_buf, _write)
            else:
                assert cnt is not None
                with b.if_(keep):
                    b.assign(cnt, 1, "+=")

    with b.for_("c_off", wid, 27, step=4) as c_off:
        nx = b.var("nx", "i32", ix + (c_off // 9) - 1)
        ny = b.var("ny", "i32", iy + ((c_off // 3) % 3) - 1)
        nz = b.var("nz", "i32", iz + (c_off % 3) - 1)
        sx, sy, sz = b.var("sx", "i32", 0), b.var("sy", "i32", 0), b.var("sz", "i32", 0)
        for n_v, nc, s_v in ((nx, ncx, sx), (ny, ncy, sy), (nz, ncz, sz)):
            with b.if_(n_v < 0) as br_w:
                b.assign(n_v, nc, "+=")
                b.assign(s_v, -1)
            with br_w.elif_(n_v >= nc):
                b.assign(n_v, nc, "-=")
                b.assign(s_v, 1)
        sc = b.let("sc", (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1))
        if self_half:
            with b.if_(sc >= 13):
                _emit_shift_cell(nx, ny, nz, sx, sy, sz, sc)
        else:
            _emit_shift_cell(nx, ny, nz, sx, sy, sz, sc)
    if not fill:
        assert cnt is not None
        emit_4warp_count_epilogue(b, cnt, wid, lane, s_buf, d_cnt_or_row_ptr, ci)
    return b.build()


def _k_prune_pairs_live(*, with_excl: bool) -> KernelFunc:
    b = KernelBuilder(
        "prune_pairs_live_excl" if with_excl else "prune_pairs_live_noexcl",
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="Single-pass warp-compaction live AABB pair pruner with optional exclusion masks.",
    )
    n_ci = b.param("n_ci", "i32")
    r2_cut = b.param("r2_cut", "f32")
    d_row_ptr = b.buf("d_row_ptr", "i32", readonly_cache=True)
    d_col_idx = b.buf("d_col_idx", "i32", readonly_cache=True)
    d_excl = b.buf("d_excl", "u64", readonly_cache=True)
    d_ibbmin = b.buf("d_ibbmin", "f32", readonly_cache=True)
    d_ibbmax = b.buf("d_ibbmax", "f32", readonly_cache=True)
    d_jbbmin = b.buf("d_jbbmin", "f32", readonly_cache=True)
    d_jbbmax = b.buf("d_jbbmax", "f32", readonly_cache=True)
    d_inner_col_idx = b.buf("d_inner_col_idx", "i32", readonly=False)
    d_inner_excl = b.buf("d_inner_excl", "u64", readonly=False)
    d_inner_end = b.buf("d_inner_end", "i32", readonly=False)
    canon_pbc = b.param("canon_pbc", "i32")
    c_h6 = (
        b.param("c_lx", "f64"),
        b.param("c_ly", "f64"),
        b.param("c_lz", "f64"),
        b.param("c_xy", "f64"),
        b.param("c_xz", "f64"),
        b.param("c_yz", "f64"),
    )
    d_cell_h6 = b.buf("d_cell_h6", "f64")
    s_h6 = None if with_excl else b.shared("s_h6", "f32", 6)

    if s_h6 is not None:
        with b.if_(canon_pbc.ne(0).and_(b.tid().eq(0))):
            with b.if_(d_cell_h6.is_null().not_()) as br_h:
                for k in range(6):
                    s_h6[k] = d_cell_h6[k].cast("f32")
            with br_h.else_():
                for k in range(6):
                    s_h6[k] = c_h6[k].cast("f32")
        b.barrier()

    ci = b.let("ci", b.gid() >> 5)
    with b.if_(ci >= n_ci):
        b.return_()
    lane = b.let("lane", b.lane_id())
    lane_lt = b.let("lane_lt", (const(1, "u32") << lane.cast("u32")) - 1)
    beg, end = b.let("beg", d_row_ptr[ci]), b.let("end", d_row_ptr[ci + 1])
    bi0 = load3(d_ibbmin, ci, stride=4)
    bi1 = load3(d_ibbmax, ci, stride=4)
    bi0_v = (b.let("bi0x", bi0[0]), b.let("bi0y", bi0[1]), b.let("bi0z", bi0[2]))
    bi1_v = (b.let("bi1x", bi1[0]), b.let("bi1y", bi1[1]), b.let("bi1z", bi1[2]))
    out = b.var("out", "i32", beg)

    with b.for_("base", beg, end, step=32) as base:
        e = b.let("e", base + lane)
        raw = b.var("raw", "i32", 0)
        keep = b.var("keep", "bool", False)
        with b.if_(e < end):
            b.assign(raw, d_col_idx[e])
            cj = b.var("cj", "i32", raw)
            shx, shy, shz = (
                b.var("shx", "f32", 0.0),
                b.var("shy", "f32", 0.0),
                b.var("shz", "f32", 0.0),
            )
            if s_h6 is not None:
                with b.if_(canon_pbc.ne(0)):
                    u_raw = b.let("u_raw", raw.cast("u32"))
                    b.assign(cj, (u_raw & 0x07FFFFFF).cast("i32"))
                    sc = b.let("sc", (u_raw >> 27).cast("i32"))
                    with b.if_(sc.ne(13)):
                        sx = b.let("sx", ((sc // 9) - 1).cast("f32"))
                        sy = b.let("sy", (((sc // 3) % 3) - 1).cast("f32"))
                        sz = b.let("sz", ((sc % 3) - 1).cast("f32"))
                        b.assign(shx, sx.fma(s_h6[0], sy.fma(s_h6[3], sz * s_h6[4])))
                        b.assign(shy, sy.fma(s_h6[1], sz * s_h6[5]))
                        b.assign(shz, sz * s_h6[2])
            bj0 = load3(d_jbbmin, cj, stride=4)
            bj1 = load3(d_jbbmax, cj, stride=4)
            b.assign(
                keep,
                aabb_dist2(
                    bi0_v,
                    bi1_v,
                    (bj0[0] + shx, bj0[1] + shy, bj0[2] + shz),
                    (bj1[0] + shx, bj1[1] + shy, bj1[2] + shz),
                )
                <= r2_cut,
            )
        m = b.warp_ballot(keep, dst="m", width=32)
        with b.if_(keep):
            dst = b.let("dst", out + (m & lane_lt).popc())
            d_inner_col_idx[dst] = raw
            if with_excl:
                d_inner_excl[dst] = d_excl[e]
        b.assign(out, m.popc(), "+=")
    with b.if_(lane.eq(0)):
        d_inner_end[ci] = out
    return b.build()


def water_nb_low_ir_module() -> LowIrModule:
    """Return the verified ``LowIrModule`` for all water/solute NB builder kernels."""
    return LowIrModule(
        kernels=(
            _k_wrap_and_hold_waters(),
            _k_mark_col_z_segments(),
            _k_write_seg_bounds(),
            _k_scatter_seg_clusters(solute=False),
            _k_scatter_seg_clusters(solute=True),
            _k_subset_ghosts(fill=False),
            _k_subset_ghosts(fill=True),
            _k_scatter_ghost_clusters(solute=False),
            _k_scatter_ghost_clusters(solute=True),
            _k_pack_water_coords(),
            _k_pack_solute_coords(),
            _k_sw_pairs(fill=False),
            _k_sw_pairs(fill=True),
            _k_canon_pairs(fill=False, self_half=True),
            _k_canon_pairs(fill=True, self_half=True),
            _k_canon_pairs(fill=False, self_half=False),
            _k_canon_pairs(fill=True, self_half=False),
            _k_prune_pairs_live(with_excl=False),
            _k_prune_pairs_live(with_excl=True),
        ),
        metadata=(("module", "generativemd_water_nb"),),
    )
