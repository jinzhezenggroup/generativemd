"""Cluster-tile NBNxM builder kernels lowered through ``generative_compiler.low_ir``.

Replaces all 10 remaining hand-written ``__global__`` kernels in
``src/engine/gmd_nb_cluster.cuh`` (bringing ``gmd_nb_cluster.cuh`` to ZERO
hand-written ``__global__`` kernels):

- ``compute_col_z_keys``
- ``scatter_local_col_clusters``
- ``count_ghost_3d_cells``
- ``scatter_ghost_3d_clusters``
- ``pack_cluster_x4``
- ``compute_cluster_bbox``
- ``count_cluster_cells_cart`` / ``count_cluster_cells_frac``
- ``compute_max_excl_dist2``
- ``cluster_pairs_count`` / ``cluster_pairs_fill``
- ``build_cluster_excl_masks_noshift`` / ``build_cluster_excl_masks_shift``
"""

from __future__ import annotations

from generative_compiler.low_ir.builder import KernelBuilder, Val, const
from generative_compiler.low_ir.ir import KernelFunc, LowIrModule

from generativemd._codegen.low_ir_helpers import (
    aabb_dist2,
    add_cell_full_params,
    clamp_bin,
    emit_4warp_ballot_step,
    emit_4warp_count_epilogue,
    emit_cart_to_frac,
    emit_frac_to_cart,
    emit_mic_delta,
    emit_subwarp8_bbox_butterfly,
    load3,
    norm2_3,
    store4,
)


def _k_compute_col_z_keys() -> KernelFunc:
    b = KernelBuilder(
        "compute_col_z_keys",
        doc="Compute 2D-column + z-quantized sort key for local atoms or indexed subset.",
    )
    n_items = b.param("n_items", "i32")
    stride = b.param("stride", "i32")
    ox, oy, oz = b.param("ox", "f64"), b.param("oy", "f64"), b.param("oz", "f64")
    inv_sx = b.param("inv_sx", "f64")
    inv_sy = b.param("inv_sy", "f64")
    inv_sz = b.param("inv_sz", "f64")
    nx, ny = b.param("nx", "i32"), b.param("ny", "i32")
    d_items = b.buf("d_items", "i32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_keys = b.buf("d_keys", "u32", readonly=False)
    d_vals = b.buf("d_vals", "i32", readonly=False)
    d_col_cnt = b.buf("d_col_cnt", "i32", readonly=False)

    idx = b.let("idx", b.gid())
    with b.if_(idx >= n_items):
        b.return_()
    a = b.var("a", "i32", idx)
    with b.if_(d_items.is_null().not_()):
        b.assign(a, d_items[stride * idx])
    px, py, pz = load3(d_x, a)
    fx = b.let("fx", ((px - ox) * inv_sx).cast("f32"))
    fy = b.let("fy", ((py - oy) * inv_sy).cast("f32"))
    fz = b.let("fz", ((pz - oz) * inv_sz).cast("f32"))
    ix = b.let("ix", clamp_bin(fx * nx.cast("f32"), nx))
    iy = b.let("iy", clamp_bin(fy * ny.cast("f32"), ny))
    col = b.let("col", ix * ny + iy)
    zq = b.let("zq", (fz * 65535.0).max(0.0).min(65535.0).cast("u32"))
    d_keys[idx] = (col.cast("u32") << 16) | zq
    d_vals[idx] = idx
    with b.if_(d_col_cnt.is_null().not_()):
        d_col_cnt.atomic_op("add", col, 1)
    return b.build()


def _k_scatter_local_col_clusters() -> KernelFunc:
    b = KernelBuilder(
        "scatter_local_col_clusters",
        doc="Scatter sorted local atoms into per-column 8-atom clusters.",
    )
    nlocal = b.param("nlocal", "i32")
    d_sorted_keys = b.buf("d_sorted_keys", "u32")
    d_sorted_atoms = b.buf("d_sorted_atoms", "i32")
    d_col_a_off = b.buf("d_col_a_off", "i32", readonly_cache=True)
    d_col_c_off = b.buf("d_col_c_off", "i32", readonly_cache=True)
    d_tag = b.buf("d_tag", "i32", readonly_cache=True)
    d_nb_atom_type = b.buf("d_nb_atom_type", "i32", readonly_cache=True)
    d_q = b.buf("d_q", "f64", readonly_cache=True)
    d_c2a = b.buf("d_c2a", "i32", readonly=False)
    d_c_owner = b.buf("d_c_owner", "i32", readonly=False)
    d_ctype = b.buf("d_ctype", "i32", readonly=False)
    d_c_q = b.buf("d_c_q", "f32", readonly=False)

    k = b.let("k", b.gid())
    with b.if_(k >= nlocal):
        b.return_()
    col = b.let("col", (d_sorted_keys[k] >> 16).cast("i32"))
    rank = b.let("rank", k - d_col_a_off[col])
    c_idx = b.let("c_idx", d_col_c_off[col] + (rank >> 3))
    slot = b.let("slot", c_idx * 8 + (rank & 7))
    a = b.let("a", d_sorted_atoms[k])
    owner = b.var("owner", "i32", a)
    with b.if_(d_tag.is_null().not_()):
        b.assign(owner, d_tag[a] - 1)
    d_c2a[slot] = a
    d_c_owner[slot] = owner
    d_ctype[slot] = d_nb_atom_type[owner]
    d_c_q[slot] = d_q[owner].cast("f32")
    return b.build()


def _k_count_ghost_3d_cells() -> KernelFunc:
    b = KernelBuilder(
        "count_ghost_3d_cells",
        doc="Count ghost atoms into tight 3D spatial cells.",
    )
    nlocal = b.param("nlocal", "i32")
    nghost = b.param("nghost", "i32")
    ox, oy, oz = b.param("ox", "f64"), b.param("oy", "f64"), b.param("oz", "f64")
    inv_hx = b.param("inv_hx", "f64")
    inv_hy = b.param("inv_hy", "f64")
    inv_hz = b.param("inv_hz", "f64")
    gx, gy, gz = b.param("gx", "i32"), b.param("gy", "i32"), b.param("gz", "i32")
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_ghost_cell = b.buf("d_ghost_cell", "i32", readonly=False)
    d_gcell_cnt = b.buf("d_gcell_cnt", "i32", readonly=False)

    g = b.let("g", b.gid())
    with b.if_(g >= nghost):
        b.return_()
    a = b.let("a", nlocal + g)
    px, py, pz = load3(d_x, a)
    ix = b.let("ix", clamp_bin((px - ox) * inv_hx, gx))
    iy = b.let("iy", clamp_bin((py - oy) * inv_hy, gy))
    iz = b.let("iz", clamp_bin((pz - oz) * inv_hz, gz))
    cid = b.let("cid", (ix * gy + iy) * gz + iz)
    d_ghost_cell[g] = cid
    d_gcell_cnt.atomic_op("add", cid, 1)
    return b.build()


def _k_scatter_ghost_3d_clusters() -> KernelFunc:
    b = KernelBuilder(
        "scatter_ghost_3d_clusters",
        doc="Scatter ghost atoms into per-3D-cell 8-atom clusters starting at n_ci.",
    )
    nlocal = b.param("nlocal", "i32")
    nghost = b.param("nghost", "i32")
    n_ci = b.param("n_ci", "i32")
    d_ghost_cell = b.buf("d_ghost_cell", "i32")
    d_gcell_write = b.buf("d_gcell_write", "i32", readonly=False)
    d_gcell_c_off = b.buf("d_gcell_c_off", "i32", readonly_cache=True)
    d_tag = b.buf("d_tag", "i32", readonly_cache=True)
    d_nb_atom_type = b.buf("d_nb_atom_type", "i32", readonly_cache=True)
    d_q = b.buf("d_q", "f64", readonly_cache=True)
    d_c2a = b.buf("d_c2a", "i32", readonly=False)
    d_c_owner = b.buf("d_c_owner", "i32", readonly=False)
    d_ctype = b.buf("d_ctype", "i32", readonly=False)
    d_c_q = b.buf("d_c_q", "f32", readonly=False)

    g = b.let("g", b.gid())
    with b.if_(g >= nghost):
        b.return_()
    cid = b.let("cid", d_ghost_cell[g])
    rank = d_gcell_write.atomic_op("add", cid, 1, dst="rank")
    c_idx = b.let("c_idx", n_ci + d_gcell_c_off[cid] + (rank >> 3))
    slot = b.let("slot", c_idx * 8 + (rank & 7))
    a = b.let("a", nlocal + g)
    owner = b.let("owner", d_tag[a] - 1)
    d_c2a[slot] = a
    d_c_owner[slot] = owner
    d_ctype[slot] = d_nb_atom_type[owner]
    d_c_q[slot] = d_q[owner].cast("f32")
    return b.build()


def _k_pack_cluster_x4() -> KernelFunc:
    b = KernelBuilder(
        "pack_cluster_x4",
        doc="Pack FP64 atom coordinates minus cell origin into coalesced FP32 (x,y,z,q) slots.",
    )
    total_slots = b.param("total_slots", "i32")
    lo0, lo1, lo2 = b.param("lo0", "f64"), b.param("lo1", "f64"), b.param("lo2", "f64")
    d_c2a = b.buf("d_c2a", "i32", readonly_cache=True)
    d_c_q = b.buf("d_c_q", "f32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_cx4 = b.buf("d_cx4", "f32", readonly=False)

    slot = b.let("slot", b.gid())
    with b.if_(slot >= total_slots):
        b.return_()
    a = b.let("a", d_c2a[slot])
    with b.if_(a >= 0) as br:
        px, py, pz = load3(d_x, a)
        store4(
            d_cx4,
            slot,
            (px - lo0).cast("f32"),
            (py - lo1).cast("f32"),
            (pz - lo2).cast("f32"),
            d_c_q[slot],
        )
    with br.else_():
        store4(d_cx4, slot, 0.0, 0.0, 0.0, 0.0)
    return b.build()


def _k_compute_cluster_bbox() -> KernelFunc:
    b = KernelBuilder(
        "compute_cluster_bbox",
        doc="Compute 8-slot cluster AABB via 8-lane sub-warp butterfly reduction.",
    )
    n_clusters = b.param("n_clusters", "i32")
    d_c2a = b.buf("d_c2a", "i32", readonly_cache=True)
    d_cx4 = b.buf("d_cx4", "f32", readonly_cache=True)
    d_bbmin = b.buf("d_bbmin", "f32", readonly=False)
    d_bbmax = b.buf("d_bbmax", "f32", readonly=False)
    d_max_span_bits = b.buf("d_max_span_bits", "u32", readonly=False)
    d_cx_ext1 = b.buf("d_cx_ext1", "f32", readonly_cache=True)
    d_cx_ext2 = b.buf("d_cx_ext2", "f32", readonly_cache=True)

    t = b.let("t", b.gid())
    c = b.let("c", t >> 3)
    lane = b.let("lane", t & 7)
    with b.if_(c >= n_clusters):
        b.return_()
    slot = b.let("slot", c * 8 + lane)
    a = b.let("a", d_c2a[slot])
    minx, miny, minz = (
        b.var("minx", "f32", 1e30),
        b.var("miny", "f32", 1e30),
        b.var("minz", "f32", 1e30),
    )
    maxx, maxy, maxz = (
        b.var("maxx", "f32", -1e30),
        b.var("maxy", "f32", -1e30),
        b.var("maxz", "f32", -1e30),
    )
    with b.if_(a >= 0):
        q = load3(d_cx4, slot, stride=4)
        qx, qy, qz = b.let("qx", q[0]), b.let("qy", q[1]), b.let("qz", q[2])
        for vmin, vmax, qv in ((minx, maxx, qx), (miny, maxy, qy), (minz, maxz, qz)):
            b.assign(vmin, qv)
            b.assign(vmax, qv)
        with b.if_(d_cx_ext1.is_null().not_().and_(d_cx_ext2.is_null().not_())):
            e1 = load3(d_cx_ext1, slot, stride=4)
            e2 = load3(d_cx_ext2, slot, stride=4)
            for vmin, vmax, v1, v2 in (
                (minx, maxx, e1[0], e2[0]),
                (miny, maxy, e1[1], e2[1]),
                (minz, maxz, e1[2], e2[2]),
            ):
                b.assign(vmin, vmin.min(v1.min(v2)))
                b.assign(vmax, vmax.max(v1.max(v2)))

    emit_subwarp8_bbox_butterfly(b, (minx, miny, minz), (maxx, maxy, maxz))
    with b.if_(lane.eq(0)):
        store4(d_bbmin, c, minx, miny, minz, 0.0)
        store4(d_bbmax, c, maxx, maxy, maxz, 0.0)
        with b.if_(d_max_span_bits.is_null().not_()):
            span = b.let("span", (maxx - minx).max((maxy - miny).max(maxz - minz)))
            with b.if_(span > 0.0):
                d_max_span_bits.atomic_op("max", 0, span.bitcast("u32"))
    return b.build()


def _k_count_cluster_cells(*, frac_periodic: bool) -> KernelFunc:
    b = KernelBuilder(
        "count_cluster_cells_frac" if frac_periodic else "count_cluster_cells_cart",
        doc="Bin cluster AABB centers into 3D Cartesian or fractional periodic cell grid.",
    )
    n_clusters = b.param("n_clusters", "i32")
    ox, oy, oz = b.param("ox", "f32"), b.param("oy", "f32"), b.param("oz", "f32")
    inv_hx = b.param("inv_hx", "f32")
    inv_hy = b.param("inv_hy", "f32")
    inv_hz = b.param("inv_hz", "f32")
    ncx, ncy, ncz = b.param("ncx", "i32"), b.param("ncy", "i32"), b.param("ncz", "i32")
    d_bbmin = b.buf("d_bbmin", "f32", readonly_cache=True)
    d_bbmax = b.buf("d_bbmax", "f32", readonly_cache=True)
    d_c_cell = b.buf("d_c_cell", "i32", readonly=False)
    d_cell_cnt = b.buf("d_cell_cnt", "i32", readonly=False)
    cell = add_cell_full_params(b)

    c = b.let("c", b.gid())
    with b.if_(c >= n_clusters):
        b.return_()
    b0 = load3(d_bbmin, c, stride=4)
    b1 = load3(d_bbmax, c, stride=4)
    if frac_periodic:
        cx = b.let("cx", 0.5 * (b0[0] + b1[0]).cast("f64"))
        cy = b.let("cy", 0.5 * (b0[1] + b1[1]).cast("f64"))
        cz = b.let("cz", 0.5 * (b0[2] + b1[2]).cast("f64"))
        fx, fy, fz = emit_cart_to_frac(b, cell, (cx, cy, cz), pfx="cc")
        for fv in (fx, fy, fz):
            b.assign(fv, fv.floor(), "-=")
        ix = b.let("ix", clamp_bin(fx * ncx.cast("f64"), ncx))
        iy = b.let("iy", clamp_bin(fy * ncy.cast("f64"), ncy))
        iz = b.let("iz", clamp_bin(fz * ncz.cast("f64"), ncz))
    else:
        cx = b.let("cx", 0.5 * (b0[0] + b1[0]))
        cy = b.let("cy", 0.5 * (b0[1] + b1[1]))
        cz = b.let("cz", 0.5 * (b0[2] + b1[2]))
        ix = b.let("ix", clamp_bin((cx - ox) * inv_hx, ncx))
        iy = b.let("iy", clamp_bin((cy - oy) * inv_hy, ncy))
        iz = b.let("iz", clamp_bin((cz - oz) * inv_hz, ncz))
    cid = b.let("cid", (ix * ncy + iy) * ncz + iz)
    d_c_cell[c] = cid
    d_cell_cnt.atomic_op("add", cid, 1)
    return b.build()


def _k_compute_max_excl_dist2() -> KernelFunc:
    b = KernelBuilder(
        "compute_max_excl_dist2",
        doc="Compute global maximum squared MIC distance among topology exclusion pairs.",
    )
    n_items = b.param("n_items", "i32")
    cell = add_cell_full_params(b)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_excl_row_ptr = b.buf("d_excl_row_ptr", "i32", readonly_cache=True)
    d_excl_col_idx = b.buf("d_excl_col_idx", "i32", readonly_cache=True)
    d_max_excl_r2_bits = b.buf("d_max_excl_r2_bits", "u32", readonly=False)
    d_subset_atoms = b.buf("d_subset_atoms", "i32", readonly_cache=True)
    nlocal_limit = b.param("nlocal_limit", "i32")

    t = b.let("t", b.gid())
    lim = b.let("lim", (nlocal_limit > 0).select(nlocal_limit, n_items))
    max_r2 = b.var("max_r2", "f32", 0.0)
    with b.if_(t < n_items):
        i = b.var("i", "i32", t)
        with b.if_(d_subset_atoms.is_null().not_()):
            b.assign(i, d_subset_atoms[t])
        beg = b.let("beg", d_excl_row_ptr[i])
        end = b.let("end", d_excl_row_ptr[i + 1])
        with b.if_(end > beg):
            pi = load3(d_x, i)
            xi, yi, zi = b.let("xi", pi[0]), b.let("yi", pi[1]), b.let("zi", pi[2])
            with b.for_("p", beg, end) as p:
                j = b.let("j", d_excl_col_idx[p])
                with b.if_((j > i).and_(j < lim)):
                    dx, dy, dz = emit_mic_delta(
                        b, cell, (xi, yi, zi), load3(d_x, j), "ex"
                    )
                    b.assign(max_r2, max_r2.max(norm2_3((dx, dy, dz)).cast("f32")))

    sh_r = b.var("sh_r", "f32", 0.0)
    for off in (16, 8, 4, 2, 1):
        b.warp_shuffle("xor", max_r2, off, dst=sh_r, width=32)
        b.assign(max_r2, max_r2.max(sh_r))
    with b.if_((b.tid() & 31).eq(0).and_(max_r2 > 0.0)):
        d_max_excl_r2_bits.atomic_op("max", 0, max_r2.bitcast("u32"))
    return b.build()


def _k_cluster_pairs(*, fill: bool) -> KernelFunc:
    b = KernelBuilder(
        "cluster_pairs_fill" if fill else "cluster_pairs_count",
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="4-warp-per-cluster 27-neighbor-cell checkerboard half-list pair builder.",
    )
    n_ci = b.param("n_ci", "i32")
    ncx, ncy, ncz = b.param("ncx", "i32"), b.param("ncy", "i32"), b.param("ncz", "i32")
    r_list_sq = b.param("r_list_sq", "f32")
    d_c_cell = b.buf("d_c_cell", "i32", readonly_cache=True)
    d_cell_start = b.buf("d_cell_start", "i32", readonly_cache=True)
    d_cell_clusters = b.buf("d_cell_clusters", "i32", readonly_cache=True)
    d_bbmin = b.buf("d_bbmin", "f32", readonly_cache=True)
    d_bbmax = b.buf("d_bbmax", "f32", readonly_cache=True)
    d_cnt_or_row_ptr = b.buf(
        "d_cnt_or_row_ptr", "i32", readonly=False, readonly_cache=True
    )
    d_cp_ci = b.buf("d_cp_ci", "i32", readonly=False)
    d_cp_col_idx = b.buf("d_cp_col_idx", "i32", readonly=False)
    s_buf = b.shared("s_out_pos", "i32", 1) if fill else b.shared("s_wcnt", "i32", 4)

    ci = b.let("ci", b.bid())
    with b.if_(ci >= n_ci, uniform=True):
        b.return_()
    wid, lane = b.let("wid", b.warp_id()), b.let("lane", b.lane_id())
    if fill:
        with b.if_(b.tid().eq(0)):
            s_buf[0] = d_cnt_or_row_ptr[ci]
        b.barrier()

    bi0 = load3(d_bbmin, ci, stride=4)
    bi1 = load3(d_bbmax, ci, stride=4)
    bi0_v = (b.let("bi0x", bi0[0]), b.let("bi0y", bi0[1]), b.let("bi0z", bi0[2]))
    bi1_v = (b.let("bi1x", bi1[0]), b.let("bi1y", bi1[1]), b.let("bi1z", bi1[2]))
    cid = b.let("cid", d_c_cell[ci])
    iz = b.let("iz", cid % ncz)
    tmp_c = b.let("tmp_c", cid // ncz)
    iy, ix = b.let("iy", tmp_c % ncy), b.let("ix", tmp_c // ncy)
    cnt = b.var("cnt", "i32", 0) if not fill else None

    with b.for_("c_off", wid, 27, step=4) as c_off:
        nx = b.let("nx", ix + (c_off // 9) - 1)
        ny = b.let("ny", iy + ((c_off // 3) % 3) - 1)
        nz = b.let("nz", iz + (c_off % 3) - 1)
        in_bounds = (
            (nx >= 0)
            .and_(nx < ncx)
            .and_((ny >= 0).and_(ny < ncy))
            .and_((nz >= 0).and_(nz < ncz))
        )
        with b.if_(in_bounds):
            ncid = b.let("ncid", (nx * ncy + ny) * ncz + nz)
            beg, end = (
                b.let("beg", d_cell_start[ncid]),
                b.let("end", d_cell_start[ncid + 1]),
            )
            with b.for_("p_base", beg, end, step=32) as p_base:
                p = b.let("p", p_base + lane)
                cj = b.var("cj", "i32", -1)
                keep = b.var("keep", "bool", False)
                with b.if_(p < end):
                    b.assign(cj, d_cell_clusters[p])
                    allow = b.var("allow", "bool", True)
                    with b.if_((cj < n_ci).and_(cj.ne(ci))):
                        b.assign(allow, ((ci + cj) & 1).ne(0).select(cj > ci, cj < ci))
                    with b.if_(allow):
                        bj0 = load3(d_bbmin, cj, stride=4)
                        bj1 = load3(d_bbmax, cj, stride=4)
                        b.assign(keep, aabb_dist2(bi0_v, bi1_v, bj0, bj1) <= r_list_sq)
                if fill:

                    def _write(pos: Val, _ci: Val = ci, _cj: Val = cj) -> None:
                        d_cp_ci[pos] = _ci
                        d_cp_col_idx[pos] = _cj

                    emit_4warp_ballot_step(b, keep, lane, s_buf, _write)
                else:
                    assert cnt is not None
                    with b.if_(keep):
                        b.assign(cnt, 1, "+=")
    if not fill:
        assert cnt is not None
        emit_4warp_count_epilogue(b, cnt, wid, lane, s_buf, d_cnt_or_row_ptr, ci)
    return b.build()


def _k_build_cluster_excl_masks(*, has_shift: bool) -> KernelFunc:
    b = KernelBuilder(
        "build_cluster_excl_masks_shift"
        if has_shift
        else "build_cluster_excl_masks_noshift",
        doc="Precompute 64-bit exclusion bitmask per 8x8 cluster-pair using 8-lane sub-warps.",
    )
    n_pairs = b.param("n_pairs", "i32")
    cell = add_cell_full_params(b)
    max_excl_r2_cut = b.param("max_excl_r2_cut", "f32")
    d_cp_ci = b.buf("d_cp_ci", "i32", readonly_cache=True)
    d_cp_col_idx = b.buf("d_cp_col_idx", "i32", readonly_cache=True)
    d_bbmin = b.buf("d_bbmin", "f32", readonly_cache=True)
    d_bbmax = b.buf("d_bbmax", "f32", readonly_cache=True)
    d_c2a = b.buf("d_c2a", "i32", readonly_cache=True)
    d_c_owner = b.buf("d_c_owner", "i32", readonly_cache=True)
    d_x = b.buf("d_x", "f64", readonly_cache=True)
    d_excl_row_ptr = b.buf("d_excl_row_ptr", "i32", readonly_cache=True)
    d_excl_col_idx = b.buf("d_excl_col_idx", "i32", readonly_cache=True)
    d_cp_excl = b.buf("d_cp_excl", "u64", readonly=False)
    n_local_clusters = b.param("n_local_clusters", "i32")
    d_c_shift = b.buf("d_c_shift", "i32", readonly_cache=True)

    tid64 = b.let("tid64", b.gid(dtype="i64"))
    pair_idx = b.let("pair_idx", (tid64 >> 3).cast("i32"))
    ti = b.let("ti", (tid64 & 7).cast("i32"))
    with b.if_(pair_idx >= n_pairs):
        b.return_()
    ci, cj = b.let("ci", d_cp_ci[pair_idx]), b.let("cj", d_cp_col_idx[pair_idx])
    maybe_excl = b.var("maybe_excl", "bool", False)
    with b.if_(d_excl_row_ptr.is_null().not_().and_(max_excl_r2_cut >= 0.0)):
        d2 = aabb_dist2(
            load3(d_bbmin, ci, stride=4),
            load3(d_bbmax, ci, stride=4),
            load3(d_bbmin, cj, stride=4),
            load3(d_bbmax, cj, stride=4),
        )
        b.assign(maybe_excl, d2 <= max_excl_r2_cut)

    fast_empty = (
        maybe_excl.not_()
        .and_(ci.ne(cj))
        .and_((d_c2a[ci * 8 + 7] >= 0).and_(d_c2a[cj * 8 + 7] >= 0))
    )
    with b.if_(fast_empty):
        with b.if_(ti.eq(0)):
            d_cp_excl[pair_idx] = 0
        b.return_()

    ai = b.let("ai", d_c2a[ci * 8 + ti])
    aj_lane = b.let("aj_lane", d_c2a[cj * 8 + ti])

    if has_shift:
        owner_i = b.let("owner_i", ai)
        owner_j_lane = b.let("owner_j_lane", aj_lane)
        sjx_l = b.var("sjx_l", "i32", 0)
        sjy_l = b.var("sjy_l", "i32", 0)
        sjz_l = b.var("sjz_l", "i32", 0)
        with b.if_(cj >= n_local_clusters):
            s0, s1, s2 = load3(d_c_shift, cj * 8 + ti, stride=4)
            b.assign(sjx_l, s0)
            b.assign(sjy_l, s1)
            b.assign(sjz_l, s2)
    else:
        owner_i = b.var("owner_i", "i32", -1)
        owner_j_lane = b.var("owner_j_lane", "i32", -1)
        with b.if_(maybe_excl.and_(ai >= 0)):
            b.assign(owner_i, d_c_owner[ci * 8 + ti])
        with b.if_(maybe_excl.and_(aj_lane >= 0)):
            b.assign(owner_j_lane, d_c_owner[cj * 8 + ti])

    aj_vals: list[Val] = []
    oj_vals: list[Val] = []
    shift_vals: list[tuple[Val, Val, Val]] = []
    for k in range(8):
        aj_k = b.var(f"aj_{k}", "i32", -1)
        b.warp_shuffle("idx", aj_lane, k, dst=aj_k, width=8)
        aj_vals.append(aj_k)
        if has_shift:
            sx_k = b.var(f"sx_{k}", "i32", 0)
            sy_k = b.var(f"sy_{k}", "i32", 0)
            sz_k = b.var(f"sz_{k}", "i32", 0)
            b.warp_shuffle("idx", sjx_l, k, dst=sx_k, width=8)
            b.warp_shuffle("idx", sjy_l, k, dst=sy_k, width=8)
            b.warp_shuffle("idx", sjz_l, k, dst=sz_k, width=8)
            shift_vals.append((sx_k, sy_k, sz_k))
            oj_vals.append(aj_k)
        else:
            oj_k = b.var(f"oj_{k}", "i32", -1)
            with b.if_(maybe_excl):
                b.warp_shuffle("idx", owner_j_lane, k, dst=oj_k, width=8)
            oj_vals.append(oj_k)

    my_byte = b.var("my_byte", "u32", 0)
    with b.if_(ai < 0) as br_ai:
        b.assign(my_byte, 0xFF)
    with br_ai.else_():
        ex_beg, ex_end = b.var("ex_beg", "i32", 0), b.var("ex_end", "i32", 0)
        with b.if_(maybe_excl):
            b.assign(ex_beg, d_excl_row_ptr[owner_i])
            b.assign(ex_end, d_excl_row_ptr[owner_i + 1])
        loaded_xi = b.var("loaded_xi", "bool", False)
        xi, yi, zi = (
            b.var("xi", "f64", 0.0),
            b.var("yi", "f64", 0.0),
            b.var("zi", "f64", 0.0),
        )

        for k in range(8):
            aj_k, oj_k = aj_vals[k], oj_vals[k]
            same_img = (
                b.let(
                    f"si_{k}",
                    shift_vals[k][0]
                    .eq(0)
                    .and_(shift_vals[k][1].eq(0))
                    .and_(shift_vals[k][2].eq(0)),
                )
                if has_shift
                else b.let(f"si_{k}", True)
            )
            ex_k = b.var(f"ex_{k}", "bool", (aj_k < 0).or_(ai.eq(aj_k).and_(same_img)))
            with b.if_(ex_k.not_().and_(ex_end > ex_beg)):
                lo_k = b.var(f"lo_{k}", "i32", ex_beg)
                hi_k = b.var(f"hi_{k}", "i32", ex_end - 1)
                in_ex = b.var(f"in_ex_{k}", "bool", False)
                with b.while_(lo_k <= hi_k):
                    mid_k = b.let(f"mid_{k}", (lo_k + hi_k) >> 1)
                    exj_k = b.let(f"exj_{k}", d_excl_col_idx[mid_k])
                    with b.if_(exj_k.eq(oj_k)) as br_bs:
                        b.assign(in_ex, True)
                        b.break_()
                    with br_bs.elif_(exj_k < oj_k) as br_bs2:
                        b.assign(lo_k, mid_k + 1)
                    with br_bs2.else_():
                        b.assign(hi_k, mid_k - 1)
                with b.if_(in_ex):
                    with b.if_(loaded_xi.not_()):
                        pi = load3(d_x, ai)
                        b.assign(xi, pi[0])
                        b.assign(yi, pi[1])
                        b.assign(zi, pi[2])
                        b.assign(loaded_xi, True)
                    shx_k = b.var(f"shx_{k}", "f64", 0.0)
                    shy_k = b.var(f"shy_{k}", "f64", 0.0)
                    shz_k = b.var(f"shz_{k}", "f64", 0.0)
                    if has_shift:
                        sx_k, sy_k, sz_k = shift_vals[k]
                        with b.if_(same_img.not_()):
                            emit_frac_to_cart(
                                b,
                                cell,
                                (sx_k.cast("f64"), sy_k.cast("f64"), sz_k.cast("f64")),
                                pfx=f"shf_{k}",
                                dst=(shx_k, shy_k, shz_k),
                            )
                    pj = load3(d_x, aj_k)
                    dx_k = b.let(f"dx_{k}", (pj[0] + shx_k) - xi)
                    dy_k = b.let(f"dy_{k}", (pj[1] + shy_k) - yi)
                    dz_k = b.let(f"dz_{k}", (pj[2] + shz_k) - zi)
                    with b.if_(cell.is_tri.eq(0)) as br_tri:
                        in_box = (
                            cell.pbc0.eq(0)
                            .or_(abs(dx_k) <= 0.5 * cell.lx + 1e-6)
                            .and_(
                                cell.pbc1.eq(0).or_(abs(dy_k) <= 0.5 * cell.ly + 1e-6)
                            )
                            .and_(
                                cell.pbc2.eq(0).or_(abs(dz_k) <= 0.5 * cell.lz + 1e-6)
                            )
                        )
                        b.assign(ex_k, in_box)
                    with br_tri.else_():
                        zero = const(0.0, "f64")
                        mdx_k, mdy_k, mdz_k = emit_mic_delta(
                            b, cell, (zero, zero, zero), (dx_k, dy_k, dz_k), f"ni{k}"
                        )
                        b.assign(
                            ex_k,
                            (abs(dx_k - mdx_k) < 1e-5)
                            .and_(abs(dy_k - mdy_k) < 1e-5)
                            .and_(abs(dz_k - mdz_k) < 1e-5),
                        )
            with b.if_(ex_k):
                b.assign(my_byte, 1 << k, "|=")

    lo32 = b.var(
        "lo32", "u32", (ti < 4).select(my_byte << (ti * 8).cast("u32"), const(0, "u32"))
    )
    hi32 = b.var(
        "hi32",
        "u32",
        (ti >= 4).select(my_byte << ((ti - 4) * 8).cast("u32"), const(0, "u32")),
    )
    sh_u = b.var("sh_u", "u32", 0)
    for off in (4, 2, 1):
        b.warp_shuffle("xor", lo32, off, dst=sh_u, width=8)
        b.assign(lo32, sh_u, "|=")
        b.warp_shuffle("xor", hi32, off, dst=sh_u, width=8)
        b.assign(hi32, sh_u, "|=")
    with b.if_(ti.eq(0)):
        d_cp_excl[pair_idx] = (hi32.cast("u64") << 32) | lo32.cast("u64")
    return b.build()


def cluster_nb_low_ir_module() -> LowIrModule:
    """Return the verified ``LowIrModule`` for all cluster-tile NB builder kernels."""
    return LowIrModule(
        kernels=(
            _k_compute_col_z_keys(),
            _k_scatter_local_col_clusters(),
            _k_count_ghost_3d_cells(),
            _k_scatter_ghost_3d_clusters(),
            _k_pack_cluster_x4(),
            _k_compute_cluster_bbox(),
            _k_count_cluster_cells(frac_periodic=False),
            _k_count_cluster_cells(frac_periodic=True),
            _k_compute_max_excl_dist2(),
            _k_cluster_pairs(fill=False),
            _k_cluster_pairs(fill=True),
            _k_build_cluster_excl_masks(has_shift=False),
            _k_build_cluster_excl_masks(has_shift=True),
        ),
        metadata=(("module", "generativemd_cluster_nb"),),
    )
