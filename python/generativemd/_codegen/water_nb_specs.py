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

from generative_compiler.low_ir.ir import KernelFunc, LowIrModule, SharedBuffer, Stmt

from generativemd._codegen.low_ir_helpers import (
    aabb_dist2_expr,
    abs_,
    add,
    atomic_op,
    ballot,
    bid,
    bit_and,
    bit_or,
    buf_ro,
    buf_rw,
    c_bool,
    c_f32,
    c_f64,
    c_i32,
    c_u32,
    call,
    cast,
    cell_full_params,
    decl,
    div,
    emit_cart_to_frac,
    emit_frac_to_cart,
    emit_mic_delta,
    emit_wrap_point,
    eq,
    fma,
    for_,
    ge,
    gid,
    gt,
    if_,
    image_in_slab_expr,
    is_not_null,
    land,
    lane_id,
    le,
    let,
    load,
    lor,
    lt,
    mod,
    mul,
    ne,
    neg,
    ret,
    sel,
    set_,
    shfl_down,
    shfl_idx,
    shfl_xor,
    shl,
    shr,
    sload,
    sp,
    sstore,
    store,
    sub,
    sync,
    tid,
    v,
    warp_id,
)


def _k_wrap_and_hold_waters() -> KernelFunc:
    w = v("w", "i32")
    w3 = mul(c_i32(3), w)
    io, ih1, ih2 = v("io", "i32"), v("ih1", "i32"), v("ih2", "i32")
    io3, ih13, ih23 = mul(c_i32(3), io), mul(c_i32(3), ih1), mul(c_i32(3), ih2)
    ox, oy, oz = v("ox", "f64"), v("oy", "f64"), v("oz", "f64")
    h1x, h1y, h1z = v("h1x", "f64"), v("h1y", "f64"), v("h1z", "f64")
    h2x, h2y, h2z = v("h2x", "f64"), v("h2y", "f64"), v("h2z", "f64")
    return KernelFunc(
        name="wrap_and_hold_waters",
        params=(
            sp("n_water", "i32"),
            *cell_full_params(),
            buf_ro("d_water_atoms", "i32"),
            buf_rw("d_x", "f64"),
            buf_rw("d_x_hold", "f64"),
            buf_rw("d_tag", "i32"),
        ),
        body=(
            let("w", gid()),
            if_(ge(w, v("n_water", "i32")), [ret()]),
            let("io", load("d_water_atoms", add(w3, c_i32(0)), "i32", ldg=True)),
            let("ih1", load("d_water_atoms", add(w3, c_i32(1)), "i32", ldg=True)),
            let("ih2", load("d_water_atoms", add(w3, c_i32(2)), "i32", ldg=True)),
            decl("ox", "f64", load("d_x", add(io3, c_i32(0)), "f64")),
            decl("oy", "f64", load("d_x", add(io3, c_i32(1)), "f64")),
            decl("oz", "f64", load("d_x", add(io3, c_i32(2)), "f64")),
            decl("d1x", "f64", c_f64(0.0)),
            decl("d1y", "f64", c_f64(0.0)),
            decl("d1z", "f64", c_f64(0.0)),
            decl("d2x", "f64", c_f64(0.0)),
            decl("d2y", "f64", c_f64(0.0)),
            decl("d2z", "f64", c_f64(0.0)),
            *emit_mic_delta(
                ox,
                oy,
                oz,
                load("d_x", add(ih13, c_i32(0)), "f64"),
                load("d_x", add(ih13, c_i32(1)), "f64"),
                load("d_x", add(ih13, c_i32(2)), "f64"),
                "d1x",
                "d1y",
                "d1z",
                "wh1",
            ),
            *emit_mic_delta(
                ox,
                oy,
                oz,
                load("d_x", add(ih23, c_i32(0)), "f64"),
                load("d_x", add(ih23, c_i32(1)), "f64"),
                load("d_x", add(ih23, c_i32(2)), "f64"),
                "d2x",
                "d2y",
                "d2z",
                "wh2",
            ),
            *emit_wrap_point("ox", "oy", "oz", "ww"),
            let("h1x", add(ox, v("d1x", "f64"))),
            let("h1y", add(oy, v("d1y", "f64"))),
            let("h1z", add(oz, v("d1z", "f64"))),
            let("h2x", add(ox, v("d2x", "f64"))),
            let("h2y", add(oy, v("d2y", "f64"))),
            let("h2z", add(oz, v("d2z", "f64"))),
            store("d_x", add(io3, c_i32(0)), ox),
            store("d_x", add(io3, c_i32(1)), oy),
            store("d_x", add(io3, c_i32(2)), oz),
            store("d_x", add(ih13, c_i32(0)), h1x),
            store("d_x", add(ih13, c_i32(1)), h1y),
            store("d_x", add(ih13, c_i32(2)), h1z),
            store("d_x", add(ih23, c_i32(0)), h2x),
            store("d_x", add(ih23, c_i32(1)), h2y),
            store("d_x", add(ih23, c_i32(2)), h2z),
            store("d_x_hold", add(io3, c_i32(0)), ox),
            store("d_x_hold", add(io3, c_i32(1)), oy),
            store("d_x_hold", add(io3, c_i32(2)), oz),
            store("d_x_hold", add(ih13, c_i32(0)), h1x),
            store("d_x_hold", add(ih13, c_i32(1)), h1y),
            store("d_x_hold", add(ih13, c_i32(2)), h1z),
            store("d_x_hold", add(ih23, c_i32(0)), h2x),
            store("d_x_hold", add(ih23, c_i32(1)), h2y),
            store("d_x_hold", add(ih23, c_i32(2)), h2z),
            store("d_tag", io, add(io, c_i32(1))),
            store("d_tag", ih1, add(ih1, c_i32(1))),
            store("d_tag", ih2, add(ih2, c_i32(1))),
        ),
        doc="Molecule-coherent PBC wrap and x_hold snapshot for rigid 3-site waters.",
    )


def _k_mark_col_z_segments() -> KernelFunc:
    k = v("k", "i32")
    return KernelFunc(
        name="mark_col_z_segments",
        params=(
            sp("n_items", "i32"),
            sp("stride", "i32"),
            sp("z_gap_cut", "f64"),
            buf_ro("d_sorted_keys", "u32"),
            buf_ro("d_sorted_idx", "i32"),
            buf_ro("d_items", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_seg_flags", "i32"),
        ),
        body=(
            let("k", gid()),
            if_(ge(k, v("n_items", "i32")), [ret()]),
            if_(eq(k, c_i32(0)), [store("d_seg_flags", c_i32(0), c_i32(1)), ret()]),
            let("col_cur", shr(load("d_sorted_keys", k, "u32", ldg=True), c_u32(16))),
            let(
                "col_prev",
                shr(
                    load("d_sorted_keys", sub(k, c_i32(1)), "u32", ldg=True), c_u32(16)
                ),
            ),
            if_(
                ne(v("col_cur", "u32"), v("col_prev", "u32")),
                [store("d_seg_flags", k, c_i32(1)), ret()],
            ),
            let(
                "a_cur",
                load(
                    "d_items",
                    mul(v("stride", "i32"), load("d_sorted_idx", k, "i32", ldg=True)),
                    "i32",
                    ldg=True,
                ),
            ),
            let(
                "a_prev",
                load(
                    "d_items",
                    mul(
                        v("stride", "i32"),
                        load("d_sorted_idx", sub(k, c_i32(1)), "i32", ldg=True),
                    ),
                    "i32",
                    ldg=True,
                ),
            ),
            let(
                "dz",
                sub(
                    load(
                        "d_x",
                        add(mul(c_i32(3), v("a_cur", "i32")), c_i32(2)),
                        "f64",
                        ldg=True,
                    ),
                    load(
                        "d_x",
                        add(mul(c_i32(3), v("a_prev", "i32")), c_i32(2)),
                        "f64",
                        ldg=True,
                    ),
                ),
            ),
            store(
                "d_seg_flags",
                k,
                sel(
                    gt(abs_(v("dz", "f64")), v("z_gap_cut", "f64")), c_i32(1), c_i32(0)
                ),
            ),
        ),
        doc="Mark starts of contiguous column+z-gap segments along sorted array.",
    )


def _k_write_seg_bounds() -> KernelFunc:
    k = v("k", "i32")
    seg = v("seg", "i32")
    return KernelFunc(
        name="write_seg_bounds",
        params=(
            sp("n_items", "i32"),
            buf_ro("d_seg_flags", "i32"),
            buf_ro("d_seg_id_1b", "i32"),
            buf_rw("d_seg_a_off", "i32"),
        ),
        body=(
            let("k", gid()),
            if_(ge(k, v("n_items", "i32")), [ret()]),
            let("seg", sub(load("d_seg_id_1b", k, "i32", ldg=True), c_i32(1))),
            if_(
                ne(load("d_seg_flags", k, "i32", ldg=True), c_i32(0)),
                [store("d_seg_a_off", seg, k)],
            ),
            if_(
                eq(k, sub(v("n_items", "i32"), c_i32(1))),
                [store("d_seg_a_off", add(seg, c_i32(1)), v("n_items", "i32"))],
            ),
        ),
        doc="Write per-segment start offsets and sentinel n_items.",
    )


def _k_scatter_seg_clusters(*, solute: bool) -> KernelFunc:
    k = v("k", "i32")
    seg = v("seg", "i32")
    rank = v("rank", "i32")
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    idx = v("idx", "i32")
    val = v("val", "i32")
    extra: list[Stmt] = (
        [
            store("d_ctype", slot, load("d_nb_atom_type", val, "i32", ldg=True)),
            store("d_c_q", slot, cast(load("d_q", val, "f64", ldg=True), "f32")),
        ]
        if solute
        else []
    )
    return KernelFunc(
        name="scatter_seg_clusters_solute" if solute else "scatter_seg_clusters_water",
        params=(
            sp("n_items", "i32"),
            buf_ro("d_item_atoms", "i32"),
            buf_ro("d_seg_id_1b", "i32"),
            buf_ro("d_sorted_idx", "i32"),
            buf_ro("d_seg_a_off", "i32"),
            buf_ro("d_seg_c_off", "i32"),
            buf_ro("d_nb_atom_type", "i32"),
            buf_ro("d_q", "f64"),
            buf_rw("d_c2item", "i32"),
            buf_rw("d_c_shift", "i32"),
            buf_rw("d_ctype", "i32"),
            buf_rw("d_c_q", "f32"),
        ),
        body=(
            let("k", gid()),
            if_(ge(k, v("n_items", "i32")), [ret()]),
            let("seg", sub(load("d_seg_id_1b", k, "i32", ldg=True), c_i32(1))),
            let("rank", sub(k, load("d_seg_a_off", seg, "i32", ldg=True))),
            let(
                "slot",
                add(
                    mul(
                        add(
                            load("d_seg_c_off", seg, "i32", ldg=True),
                            shr(rank, c_i32(3)),
                        ),
                        c_i32(8),
                    ),
                    bit_and(rank, c_i32(7)),
                ),
            ),
            let("idx", load("d_sorted_idx", k, "i32", ldg=True)),
            let("val", load("d_item_atoms", idx, "i32", ldg=True) if solute else idx),
            store("d_c2item", slot, val),
            store("d_c_shift", add(s4, c_i32(0)), c_i32(0)),
            store("d_c_shift", add(s4, c_i32(1)), c_i32(0)),
            store("d_c_shift", add(s4, c_i32(2)), c_i32(0)),
            store("d_c_shift", add(s4, c_i32(3)), c_i32(0)),
            *extra,
        ),
        doc="Scatter gap-split column-Z segments into 8-slot water or solute clusters.",
    )


def _k_subset_ghosts(*, fill: bool) -> KernelFunc:
    idx = v("idx", "i32")
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    x, y, z = v("x", "f64"), v("y", "f64"), v("z", "f64")
    ux, uy, uz = v("ux", "f64"), v("uy", "f64"), v("uz", "f64")
    hx, hy, hz = v("hx", "f64"), v("hy", "f64"), v("hz", "f64")
    sz, sy, sx = v("sz", "i32"), v("sy", "i32"), v("sx", "i32")
    r_pad = v("r_pad", "f64")
    pos = v("pos", "i32")

    inner_hit: list[Stmt] = []
    if fill:
        p4 = mul(c_i32(4), pos)
        inner_hit.extend(
            [
                decl("shx", "f64", c_f64(0.0)),
                decl("shy", "f64", c_f64(0.0)),
                decl("shz", "f64", c_f64(0.0)),
                *emit_frac_to_cart(
                    cast(sx, "f64"),
                    cast(sy, "f64"),
                    cast(sz, "f64"),
                    "shx",
                    "shy",
                    "shz",
                ),
                let(
                    "ix",
                    call(
                        "min",
                        sub(v("gx_n", "i32"), c_i32(1)),
                        call(
                            "max",
                            c_i32(0),
                            cast(
                                call(
                                    "floor",
                                    mul(
                                        sub(add(x, v("shx", "f64")), v("ox", "f64")),
                                        v("inv_hx", "f64"),
                                    ),
                                ),
                                "i32",
                            ),
                        ),
                    ),
                ),
                let(
                    "iy",
                    call(
                        "min",
                        sub(v("gy_n", "i32"), c_i32(1)),
                        call(
                            "max",
                            c_i32(0),
                            cast(
                                call(
                                    "floor",
                                    mul(
                                        sub(add(y, v("shy", "f64")), v("oy", "f64")),
                                        v("inv_hy", "f64"),
                                    ),
                                ),
                                "i32",
                            ),
                        ),
                    ),
                ),
                let(
                    "iz",
                    call(
                        "min",
                        sub(v("gz_n", "i32"), c_i32(1)),
                        call(
                            "max",
                            c_i32(0),
                            cast(
                                call(
                                    "floor",
                                    mul(
                                        sub(add(z, v("shz", "f64")), v("oz", "f64")),
                                        v("inv_hz", "f64"),
                                    ),
                                ),
                                "i32",
                            ),
                        ),
                    ),
                ),
                let(
                    "cid",
                    add(
                        mul(
                            add(mul(v("ix", "i32"), v("gy_n", "i32")), v("iy", "i32")),
                            v("gz_n", "i32"),
                        ),
                        v("iz", "i32"),
                    ),
                ),
                store("d_g_owner", pos, sel(eq(v("stride", "i32"), c_i32(3)), idx, a)),
                store("d_g_shift", add(p4, c_i32(0)), sx),
                store("d_g_shift", add(p4, c_i32(1)), sy),
                store("d_g_shift", add(p4, c_i32(2)), sz),
                store("d_g_shift", add(p4, c_i32(3)), c_i32(0)),
                store("d_g_cell", pos, v("cid", "i32")),
                atomic_op("add", "d_gcell_cnt", v("cid", "i32"), c_i32(1), dt="i32"),
            ]
        )
    inner_hit.append(set_("pos", c_i32(1), "+="))

    tail: list[Stmt] = [] if fill else [store("d_counts_or_off", idx, pos)]

    return KernelFunc(
        name="subset_ghosts_fill" if fill else "subset_ghosts_count",
        params=(
            sp("n_items", "i32"),
            sp("stride", "i32"),
            *cell_full_params(),
            sp("n_img_x", "i32"),
            sp("n_img_y", "i32"),
            sp("n_img_z", "i32"),
            sp("r_list", "f64"),
            sp("ox", "f64"),
            sp("oy", "f64"),
            sp("oz", "f64"),
            sp("inv_hx", "f64"),
            sp("inv_hy", "f64"),
            sp("inv_hz", "f64"),
            sp("gx_n", "i32"),
            sp("gy_n", "i32"),
            sp("gz_n", "i32"),
            buf_ro("d_item_atoms", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_counts_or_off", "i32"),
            buf_rw("d_g_owner", "i32"),
            buf_rw("d_g_shift", "i32"),
            buf_rw("d_g_cell", "i32"),
            buf_rw("d_gcell_cnt", "i32"),
        ),
        body=(
            let("idx", gid()),
            if_(ge(idx, v("n_items", "i32")), [ret()]),
            let(
                "a", load("d_item_atoms", mul(idx, v("stride", "i32")), "i32", ldg=True)
            ),
            let("x", load("d_x", add(a3, c_i32(0)), "f64", ldg=True)),
            let("y", load("d_x", add(a3, c_i32(1)), "f64", ldg=True)),
            let("z", load("d_x", add(a3, c_i32(2)), "f64", ldg=True)),
            decl("ux", "f64", c_f64(0.0)),
            decl("uy", "f64", c_f64(0.0)),
            decl("uz", "f64", c_f64(0.0)),
            decl("hx", "f64", c_f64(0.0)),
            decl("hy", "f64", c_f64(0.0)),
            decl("hz", "f64", c_f64(0.0)),
            if_(
                eq(v("c_is_tri", "i32"), c_i32(0)),
                [
                    set_("ux", sub(x, v("c_lo0", "f64"))),
                    set_("uy", sub(y, v("c_lo1", "f64"))),
                    set_("uz", sub(z, v("c_lo2", "f64"))),
                    set_("hx", v("c_lx", "f64")),
                    set_("hy", v("c_ly", "f64")),
                    set_("hz", v("c_lz", "f64")),
                ],
                [
                    decl("sxf", "f64", c_f64(0.0)),
                    decl("syf", "f64", c_f64(0.0)),
                    decl("szf", "f64", c_f64(0.0)),
                    *emit_cart_to_frac(
                        sub(x, v("c_lo0", "f64")),
                        sub(y, v("c_lo1", "f64")),
                        sub(z, v("c_lo2", "f64")),
                        "sxf",
                        "syf",
                        "szf",
                    ),
                    set_("hx", v("c_hp0", "f64")),
                    set_("hy", v("c_hp1", "f64")),
                    set_("hz", v("c_hp2", "f64")),
                    set_("ux", mul(v("sxf", "f64"), hx)),
                    set_("uy", mul(v("syf", "f64"), hy)),
                    set_("uz", mul(v("szf", "f64"), hz)),
                ],
            ),
            let("r_pad", add(v("r_list", "f64"), c_f64(1e-6))),
            decl(
                "pos",
                "i32",
                load("d_counts_or_off", idx, "i32", ldg=True) if fill else c_i32(0),
            ),
            for_(
                "sz",
                neg(v("n_img_z", "i32")),
                add(v("n_img_z", "i32"), c_i32(1)),
                [
                    if_(
                        image_in_slab_expr(uz, hz, sz, r_pad),
                        [
                            for_(
                                "sy",
                                neg(v("n_img_y", "i32")),
                                add(v("n_img_y", "i32"), c_i32(1)),
                                [
                                    if_(
                                        image_in_slab_expr(uy, hy, sy, r_pad),
                                        [
                                            for_(
                                                "sx",
                                                neg(v("n_img_x", "i32")),
                                                add(v("n_img_x", "i32"), c_i32(1)),
                                                [
                                                    if_(
                                                        land(
                                                            lor(
                                                                lor(
                                                                    ne(sx, c_i32(0)),
                                                                    ne(sy, c_i32(0)),
                                                                ),
                                                                ne(sz, c_i32(0)),
                                                            ),
                                                            image_in_slab_expr(
                                                                ux, hx, sx, r_pad
                                                            ),
                                                        ),
                                                        inner_hit,
                                                    )
                                                ],
                                            )
                                        ],
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
            *tail,
        ),
        doc="Periodic-image ghost counter and 3D-cell bucketer for water/solute subsets.",
    )


def _k_scatter_ghost_clusters(*, solute: bool) -> KernelFunc:
    g = v("g", "i32")
    g4 = mul(c_i32(4), g)
    cid = v("cid", "i32")
    rank = v("rank", "i32")
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    owner = v("owner", "i32")
    extra: list[Stmt] = (
        [
            store("d_ctype", slot, load("d_nb_atom_type", owner, "i32", ldg=True)),
            store("d_c_q", slot, cast(load("d_q", owner, "f64", ldg=True), "f32")),
        ]
        if solute
        else []
    )
    return KernelFunc(
        name="scatter_ghost_clusters_solute"
        if solute
        else "scatter_ghost_clusters_water",
        params=(
            sp("n_ghost", "i32"),
            sp("n_local_clusters", "i32"),
            buf_ro("d_g_owner", "i32"),
            buf_ro("d_g_shift", "i32"),
            buf_ro("d_g_cell", "i32"),
            buf_rw("d_gcell_write", "i32"),
            buf_ro("d_gcell_c_off", "i32"),
            buf_ro("d_nb_atom_type", "i32"),
            buf_ro("d_q", "f64"),
            buf_rw("d_c2item", "i32"),
            buf_rw("d_c_shift", "i32"),
            buf_rw("d_ctype", "i32"),
            buf_rw("d_c_q", "f32"),
        ),
        body=(
            let("g", gid()),
            if_(ge(g, v("n_ghost", "i32")), [ret()]),
            let("cid", load("d_g_cell", g, "i32")),
            decl("rank", "i32", c_i32(0)),
            atomic_op("add", "d_gcell_write", cid, c_i32(1), dst="rank", dt="i32"),
            let(
                "slot",
                add(
                    mul(
                        add(
                            add(
                                v("n_local_clusters", "i32"),
                                load("d_gcell_c_off", cid, "i32", ldg=True),
                            ),
                            shr(rank, c_i32(3)),
                        ),
                        c_i32(8),
                    ),
                    bit_and(rank, c_i32(7)),
                ),
            ),
            let("owner", load("d_g_owner", g, "i32")),
            store("d_c2item", slot, owner),
            store(
                "d_c_shift",
                add(s4, c_i32(0)),
                load("d_g_shift", add(g4, c_i32(0)), "i32"),
            ),
            store(
                "d_c_shift",
                add(s4, c_i32(1)),
                load("d_g_shift", add(g4, c_i32(1)), "i32"),
            ),
            store(
                "d_c_shift",
                add(s4, c_i32(2)),
                load("d_g_shift", add(g4, c_i32(2)), "i32"),
            ),
            store(
                "d_c_shift",
                add(s4, c_i32(3)),
                load("d_g_shift", add(g4, c_i32(3)), "i32"),
            ),
            *extra,
        ),
        doc="Scatter subset ghost entries into 8-slot water or solute ghost clusters.",
    )


def _cell_override_lo_h6_stmts() -> list[Stmt]:
    return [
        decl("lo0", "f64", v("c_lo0", "f64")),
        decl("lo1", "f64", v("c_lo1", "f64")),
        decl("lo2", "f64", v("c_lo2", "f64")),
        decl("lx", "f64", v("c_lx", "f64")),
        decl("ly", "f64", v("c_ly", "f64")),
        decl("lz", "f64", v("c_lz", "f64")),
        decl("xy", "f64", v("c_xy", "f64")),
        decl("xz", "f64", v("c_xz", "f64")),
        decl("yz", "f64", v("c_yz", "f64")),
        if_(
            is_not_null("d_cell_d"),
            [
                set_("lo0", load("d_cell_d", c_i32(0), "f64")),
                set_("lo1", load("d_cell_d", c_i32(1), "f64")),
                set_("lo2", load("d_cell_d", c_i32(2), "f64")),
                set_("lx", load("d_cell_d", c_i32(3), "f64")),
                set_("ly", load("d_cell_d", c_i32(4), "f64")),
                set_("lz", load("d_cell_d", c_i32(5), "f64")),
                set_("xy", load("d_cell_d", c_i32(6), "f64")),
                set_("xz", load("d_cell_d", c_i32(7), "f64")),
                set_("yz", load("d_cell_d", c_i32(8), "f64")),
            ],
        ),
    ]


def _subwarp8_bbox_reduce(bbmin_buf: str, bbmax_buf: str, slot_v: str) -> list[Stmt]:
    red: list[Stmt] = [decl("sh_b", "f32", c_f32(0.0))]
    for off in (4, 2, 1):
        for nm, fn in (
            ("xmin", "min"),
            ("ymin", "min"),
            ("zmin", "min"),
            ("xmax", "max"),
            ("ymax", "max"),
            ("zmax", "max"),
        ):
            red.extend(
                [
                    shfl_xor("sh_b", v(nm, "f32"), c_i32(off), width=8, dt="f32"),
                    set_(nm, call(fn, v(nm, "f32"), v("sh_b", "f32"))),
                ]
            )
    c_idx = v("c_bb", "i32")
    c4 = mul(c_i32(4), c_idx)
    red.append(
        if_(
            eq(bit_and(tid(), c_i32(7)), c_i32(0)),
            [
                let("c_bb", shr(v(slot_v, "i32"), c_i32(3))),
                store(bbmin_buf, add(c4, c_i32(0)), v("xmin", "f32")),
                store(bbmin_buf, add(c4, c_i32(1)), v("ymin", "f32")),
                store(bbmin_buf, add(c4, c_i32(2)), v("zmin", "f32")),
                store(bbmin_buf, add(c4, c_i32(3)), c_f32(0.0)),
                store(bbmax_buf, add(c4, c_i32(0)), v("xmax", "f32")),
                store(bbmax_buf, add(c4, c_i32(1)), v("ymax", "f32")),
                store(bbmax_buf, add(c4, c_i32(2)), v("zmax", "f32")),
                store(bbmax_buf, add(c4, c_i32(3)), c_f32(0.0)),
            ],
        )
    )
    return [if_(is_not_null(bbmin_buf), red)]


def _k_pack_water_coords() -> KernelFunc:
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    w = v("w", "i32")
    w3 = mul(c_i32(3), w)
    io, ih1, ih2 = v("io", "i32"), v("ih1", "i32"), v("ih2", "i32")
    io3, ih13, ih23 = mul(c_i32(3), io), mul(c_i32(3), ih1), mul(c_i32(3), ih2)
    shx, shy, shz = v("shx", "f64"), v("shy", "f64"), v("shz", "f64")
    return KernelFunc(
        name="pack_water_coords",
        params=(
            sp("total_slots", "i32"),
            sp("local_slots", "i32"),
            sp("c_lo0", "f64"),
            sp("c_lo1", "f64"),
            sp("c_lo2", "f64"),
            sp("c_lx", "f64"),
            sp("c_ly", "f64"),
            sp("c_lz", "f64"),
            sp("c_xy", "f64"),
            sp("c_xz", "f64"),
            sp("c_yz", "f64"),
            buf_ro("d_wc2w", "i32"),
            buf_ro("d_wc_shift", "i32"),
            buf_ro("d_water_atoms", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_wxO", "f32"),
            buf_rw("d_wxH1", "f32"),
            buf_rw("d_wxH2", "f32"),
            buf_ro("d_cell_d", "f64"),
            buf_rw("d_wbbmin_live", "f32"),
            buf_rw("d_wbbmax_live", "f32"),
        ),
        body=(
            let("slot", gid()),
            if_(ge(slot, v("total_slots", "i32")), [ret()]),
            *_cell_override_lo_h6_stmts(),
            let("w", load("d_wc2w", slot, "i32", ldg=True)),
            decl("xmin", "f32", c_f32(1e30)),
            decl("ymin", "f32", c_f32(1e30)),
            decl("zmin", "f32", c_f32(1e30)),
            decl("xmax", "f32", c_f32(-1e30)),
            decl("ymax", "f32", c_f32(-1e30)),
            decl("zmax", "f32", c_f32(-1e30)),
            if_(
                lt(w, c_i32(0)),
                [
                    store("d_wxO", add(s4, c_i32(0)), c_f32(1e12)),
                    store("d_wxO", add(s4, c_i32(1)), c_f32(1e12)),
                    store("d_wxO", add(s4, c_i32(2)), c_f32(1e12)),
                    store("d_wxO", add(s4, c_i32(3)), c_f32(0.0)),
                    store("d_wxH1", add(s4, c_i32(0)), c_f32(1e12)),
                    store("d_wxH1", add(s4, c_i32(1)), c_f32(1e12)),
                    store("d_wxH1", add(s4, c_i32(2)), c_f32(1e12)),
                    store("d_wxH1", add(s4, c_i32(3)), c_f32(0.0)),
                    store("d_wxH2", add(s4, c_i32(0)), c_f32(1e12)),
                    store("d_wxH2", add(s4, c_i32(1)), c_f32(1e12)),
                    store("d_wxH2", add(s4, c_i32(2)), c_f32(1e12)),
                    store("d_wxH2", add(s4, c_i32(3)), c_f32(0.0)),
                ],
                [
                    let(
                        "io", load("d_water_atoms", add(w3, c_i32(0)), "i32", ldg=True)
                    ),
                    let(
                        "ih1", load("d_water_atoms", add(w3, c_i32(1)), "i32", ldg=True)
                    ),
                    let(
                        "ih2", load("d_water_atoms", add(w3, c_i32(2)), "i32", ldg=True)
                    ),
                    decl("shx", "f64", neg(v("lo0", "f64"))),
                    decl("shy", "f64", neg(v("lo1", "f64"))),
                    decl("shz", "f64", neg(v("lo2", "f64"))),
                    if_(
                        ge(slot, v("local_slots", "i32")),
                        [
                            let(
                                "sx",
                                cast(
                                    load(
                                        "d_wc_shift", add(s4, c_i32(0)), "i32", ldg=True
                                    ),
                                    "f64",
                                ),
                            ),
                            let(
                                "sy",
                                cast(
                                    load(
                                        "d_wc_shift", add(s4, c_i32(1)), "i32", ldg=True
                                    ),
                                    "f64",
                                ),
                            ),
                            let(
                                "sz",
                                cast(
                                    load(
                                        "d_wc_shift", add(s4, c_i32(2)), "i32", ldg=True
                                    ),
                                    "f64",
                                ),
                            ),
                            set_(
                                "shx",
                                add(
                                    add(
                                        mul(v("lx", "f64"), v("sx", "f64")),
                                        mul(v("xy", "f64"), v("sy", "f64")),
                                    ),
                                    mul(v("xz", "f64"), v("sz", "f64")),
                                ),
                                "+=",
                            ),
                            set_(
                                "shy",
                                add(
                                    mul(v("ly", "f64"), v("sy", "f64")),
                                    mul(v("yz", "f64"), v("sz", "f64")),
                                ),
                                "+=",
                            ),
                            set_("shz", mul(v("lz", "f64"), v("sz", "f64")), "+="),
                        ],
                    ),
                    let(
                        "ox",
                        cast(
                            add(load("d_x", add(io3, c_i32(0)), "f64", ldg=True), shx),
                            "f32",
                        ),
                    ),
                    let(
                        "oy",
                        cast(
                            add(load("d_x", add(io3, c_i32(1)), "f64", ldg=True), shy),
                            "f32",
                        ),
                    ),
                    let(
                        "oz",
                        cast(
                            add(load("d_x", add(io3, c_i32(2)), "f64", ldg=True), shz),
                            "f32",
                        ),
                    ),
                    let(
                        "h1x",
                        cast(
                            add(load("d_x", add(ih13, c_i32(0)), "f64", ldg=True), shx),
                            "f32",
                        ),
                    ),
                    let(
                        "h1y",
                        cast(
                            add(load("d_x", add(ih13, c_i32(1)), "f64", ldg=True), shy),
                            "f32",
                        ),
                    ),
                    let(
                        "h1z",
                        cast(
                            add(load("d_x", add(ih13, c_i32(2)), "f64", ldg=True), shz),
                            "f32",
                        ),
                    ),
                    let(
                        "h2x",
                        cast(
                            add(load("d_x", add(ih23, c_i32(0)), "f64", ldg=True), shx),
                            "f32",
                        ),
                    ),
                    let(
                        "h2y",
                        cast(
                            add(load("d_x", add(ih23, c_i32(1)), "f64", ldg=True), shy),
                            "f32",
                        ),
                    ),
                    let(
                        "h2z",
                        cast(
                            add(load("d_x", add(ih23, c_i32(2)), "f64", ldg=True), shz),
                            "f32",
                        ),
                    ),
                    store("d_wxO", add(s4, c_i32(0)), v("ox", "f32")),
                    store("d_wxO", add(s4, c_i32(1)), v("oy", "f32")),
                    store("d_wxO", add(s4, c_i32(2)), v("oz", "f32")),
                    store("d_wxO", add(s4, c_i32(3)), c_f32(0.0)),
                    store("d_wxH1", add(s4, c_i32(0)), v("h1x", "f32")),
                    store("d_wxH1", add(s4, c_i32(1)), v("h1y", "f32")),
                    store("d_wxH1", add(s4, c_i32(2)), v("h1z", "f32")),
                    store("d_wxH1", add(s4, c_i32(3)), c_f32(0.0)),
                    store("d_wxH2", add(s4, c_i32(0)), v("h2x", "f32")),
                    store("d_wxH2", add(s4, c_i32(1)), v("h2y", "f32")),
                    store("d_wxH2", add(s4, c_i32(2)), v("h2z", "f32")),
                    store("d_wxH2", add(s4, c_i32(3)), c_f32(0.0)),
                    if_(
                        is_not_null("d_wbbmin_live"),
                        [
                            set_(
                                "xmin",
                                call(
                                    "min",
                                    v("ox", "f32"),
                                    call("min", v("h1x", "f32"), v("h2x", "f32")),
                                ),
                            ),
                            set_(
                                "ymin",
                                call(
                                    "min",
                                    v("oy", "f32"),
                                    call("min", v("h1y", "f32"), v("h2y", "f32")),
                                ),
                            ),
                            set_(
                                "zmin",
                                call(
                                    "min",
                                    v("oz", "f32"),
                                    call("min", v("h1z", "f32"), v("h2z", "f32")),
                                ),
                            ),
                            set_(
                                "xmax",
                                call(
                                    "max",
                                    v("ox", "f32"),
                                    call("max", v("h1x", "f32"), v("h2x", "f32")),
                                ),
                            ),
                            set_(
                                "ymax",
                                call(
                                    "max",
                                    v("oy", "f32"),
                                    call("max", v("h1y", "f32"), v("h2y", "f32")),
                                ),
                            ),
                            set_(
                                "zmax",
                                call(
                                    "max",
                                    v("oz", "f32"),
                                    call("max", v("h1z", "f32"), v("h2z", "f32")),
                                ),
                            ),
                        ],
                    ),
                ],
            ),
            *_subwarp8_bbox_reduce("d_wbbmin_live", "d_wbbmax_live", "slot"),
        ),
        doc="Pack 3-site water coordinates with optional fused 8-slot live AABB reduction.",
    )


def _k_pack_solute_coords() -> KernelFunc:
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    shx, shy, shz = v("shx", "f64"), v("shy", "f64"), v("shz", "f64")
    return KernelFunc(
        name="pack_solute_coords",
        params=(
            sp("total_slots", "i32"),
            sp("local_slots", "i32"),
            sp("c_lo0", "f64"),
            sp("c_lo1", "f64"),
            sp("c_lo2", "f64"),
            sp("c_lx", "f64"),
            sp("c_ly", "f64"),
            sp("c_lz", "f64"),
            sp("c_xy", "f64"),
            sp("c_xz", "f64"),
            sp("c_yz", "f64"),
            buf_ro("d_sc2a", "i32"),
            buf_ro("d_sc_shift", "i32"),
            buf_ro("d_sc_q", "f32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_scx4", "f32"),
            buf_ro("d_cell_d", "f64"),
            buf_rw("d_sbbmin_live", "f32"),
            buf_rw("d_sbbmax_live", "f32"),
        ),
        body=(
            let("slot", gid()),
            if_(ge(slot, v("total_slots", "i32")), [ret()]),
            *_cell_override_lo_h6_stmts(),
            let("a", load("d_sc2a", slot, "i32", ldg=True)),
            decl("xmin", "f32", c_f32(1e30)),
            decl("ymin", "f32", c_f32(1e30)),
            decl("zmin", "f32", c_f32(1e30)),
            decl("xmax", "f32", c_f32(-1e30)),
            decl("ymax", "f32", c_f32(-1e30)),
            decl("zmax", "f32", c_f32(-1e30)),
            if_(
                lt(a, c_i32(0)),
                [
                    store("d_scx4", add(s4, c_i32(0)), c_f32(0.0)),
                    store("d_scx4", add(s4, c_i32(1)), c_f32(0.0)),
                    store("d_scx4", add(s4, c_i32(2)), c_f32(0.0)),
                    store("d_scx4", add(s4, c_i32(3)), c_f32(0.0)),
                ],
                [
                    decl("shx", "f64", neg(v("lo0", "f64"))),
                    decl("shy", "f64", neg(v("lo1", "f64"))),
                    decl("shz", "f64", neg(v("lo2", "f64"))),
                    if_(
                        ge(slot, v("local_slots", "i32")),
                        [
                            let(
                                "sx",
                                cast(
                                    load(
                                        "d_sc_shift", add(s4, c_i32(0)), "i32", ldg=True
                                    ),
                                    "f64",
                                ),
                            ),
                            let(
                                "sy",
                                cast(
                                    load(
                                        "d_sc_shift", add(s4, c_i32(1)), "i32", ldg=True
                                    ),
                                    "f64",
                                ),
                            ),
                            let(
                                "sz",
                                cast(
                                    load(
                                        "d_sc_shift", add(s4, c_i32(2)), "i32", ldg=True
                                    ),
                                    "f64",
                                ),
                            ),
                            set_(
                                "shx",
                                add(
                                    add(
                                        mul(v("lx", "f64"), v("sx", "f64")),
                                        mul(v("xy", "f64"), v("sy", "f64")),
                                    ),
                                    mul(v("xz", "f64"), v("sz", "f64")),
                                ),
                                "+=",
                            ),
                            set_(
                                "shy",
                                add(
                                    mul(v("ly", "f64"), v("sy", "f64")),
                                    mul(v("yz", "f64"), v("sz", "f64")),
                                ),
                                "+=",
                            ),
                            set_("shz", mul(v("lz", "f64"), v("sz", "f64")), "+="),
                        ],
                    ),
                    let(
                        "px",
                        cast(
                            add(load("d_x", add(a3, c_i32(0)), "f64", ldg=True), shx),
                            "f32",
                        ),
                    ),
                    let(
                        "py",
                        cast(
                            add(load("d_x", add(a3, c_i32(1)), "f64", ldg=True), shy),
                            "f32",
                        ),
                    ),
                    let(
                        "pz",
                        cast(
                            add(load("d_x", add(a3, c_i32(2)), "f64", ldg=True), shz),
                            "f32",
                        ),
                    ),
                    store("d_scx4", add(s4, c_i32(0)), v("px", "f32")),
                    store("d_scx4", add(s4, c_i32(1)), v("py", "f32")),
                    store("d_scx4", add(s4, c_i32(2)), v("pz", "f32")),
                    store(
                        "d_scx4",
                        add(s4, c_i32(3)),
                        load("d_sc_q", slot, "f32", ldg=True),
                    ),
                    set_("xmin", v("px", "f32")),
                    set_("xmax", v("px", "f32")),
                    set_("ymin", v("py", "f32")),
                    set_("ymax", v("py", "f32")),
                    set_("zmin", v("pz", "f32")),
                    set_("zmax", v("pz", "f32")),
                ],
            ),
            *_subwarp8_bbox_reduce("d_sbbmin_live", "d_sbbmax_live", "slot"),
        ),
        doc="Pack solute coordinates with shift-based PBC and optional live AABB reduction.",
    )


def _k_sw_pairs(*, fill: bool) -> KernelFunc:
    si = v("si", "i32")
    si4 = mul(c_i32(4), si)
    wid = v("wid", "i32")
    lane = v("lane", "i32")
    w_ncx, w_ncy, w_ncz = v("w_ncx", "i32"), v("w_ncy", "i32"), v("w_ncz", "i32")
    c_off = v("c_off", "i32")
    nx, ny, nz = v("nx", "i32"), v("ny", "i32"), v("nz", "i32")
    p_base, p = v("p_base", "i32"), v("p", "i32")
    wj = v("wj", "i32")
    wj4 = mul(c_i32(4), wj)
    cnt = v("cnt", "i32")

    sbufs = (
        (SharedBuffer("s_out_pos", "i32", 1),)
        if fill
        else (SharedBuffer("s_wcnt", "i32", 4),)
    )
    init_smem: list[Stmt] = (
        [
            if_(
                eq(tid(), c_i32(0)),
                [
                    sstore(
                        "s_out_pos",
                        c_i32(0),
                        load("d_cnt_or_row_ptr", si, "i32", ldg=True),
                    )
                ],
            ),
            sync(),
        ]
        if fill
        else []
    )
    if fill:
        step_ballot: list[Stmt] = [
            decl("mask", "u32", c_u32(0)),
            ballot("mask", v("keep", "bool"), width=32),
            let("pop", call("popc", v("mask", "u32"), dt="i32")),
            if_(
                gt(v("pop", "i32"), c_i32(0)),
                [
                    decl("w_base", "i32", c_i32(0)),
                    if_(
                        eq(lane, c_i32(0)),
                        [
                            atomic_op(
                                "add",
                                "s_out_pos",
                                c_i32(0),
                                v("pop", "i32"),
                                dst="w_base",
                                dt="i32",
                                memspace="shared",
                            )
                        ],
                    ),
                    shfl_idx(
                        "w_base", v("w_base", "i32"), c_i32(0), width=32, dt="i32"
                    ),
                    if_(
                        v("keep", "bool"),
                        [
                            let(
                                "rank",
                                call(
                                    "popc",
                                    bit_and(
                                        v("mask", "u32"),
                                        sub(shl(c_u32(1), cast(lane, "u32")), c_u32(1)),
                                    ),
                                    dt="i32",
                                ),
                            ),
                            store(
                                "d_sw_col_idx",
                                add(v("w_base", "i32"), v("rank", "i32")),
                                wj,
                            ),
                        ],
                    ),
                ],
            ),
        ]
        epilogue: list[Stmt] = []
    else:
        step_ballot = [if_(v("keep", "bool"), [set_("cnt", c_i32(1), "+=")])]
        epilogue = [decl("sh_c", "i32", c_i32(0))]
        for off in (16, 8, 4, 2, 1):
            epilogue.extend(
                [
                    shfl_down("sh_c", cnt, c_i32(off), width=32, dt="i32"),
                    set_("cnt", v("sh_c", "i32"), "+="),
                ]
            )
        epilogue.extend(
            [
                if_(eq(lane, c_i32(0)), [sstore("s_wcnt", wid, cnt)]),
                sync(),
                if_(
                    eq(tid(), c_i32(0)),
                    [
                        store(
                            "d_cnt_or_row_ptr",
                            si,
                            add(
                                add(
                                    sload("s_wcnt", c_i32(0), "i32"),
                                    sload("s_wcnt", c_i32(1), "i32"),
                                ),
                                add(
                                    sload("s_wcnt", c_i32(2), "i32"),
                                    sload("s_wcnt", c_i32(3), "i32"),
                                ),
                            ),
                        )
                    ],
                ),
            ]
        )

    return KernelFunc(
        name="sw_pairs_fill" if fill else "sw_pairs_count",
        params=(
            sp("n_si", "i32"),
            sp("w_ox", "f32"),
            sp("w_oy", "f32"),
            sp("w_oz", "f32"),
            sp("w_inv_hx", "f32"),
            sp("w_inv_hy", "f32"),
            sp("w_inv_hz", "f32"),
            sp("w_ncx", "i32"),
            sp("w_ncy", "i32"),
            sp("w_ncz", "i32"),
            sp("r_list_sw_sq", "f32"),
            buf_ro("d_sbbmin", "f32"),
            buf_ro("d_sbbmax", "f32"),
            buf_ro("d_wcell_start", "i32"),
            buf_ro("d_wcell_clusters", "i32"),
            buf_ro("d_wbbmin", "f32"),
            buf_ro("d_wbbmax", "f32"),
            buf_rw("d_cnt_or_row_ptr", "i32"),
            buf_rw("d_sw_col_idx", "i32"),
        ),
        shared_buffers=sbufs,
        body=(
            let("si", bid()),
            if_(ge(si, v("n_si", "i32")), [ret()], uniform=True),
            let("wid", warp_id()),
            let("lane", lane_id()),
            *init_smem,
            let("bi0x", load("d_sbbmin", add(si4, c_i32(0)), "f32", ldg=True)),
            let("bi0y", load("d_sbbmin", add(si4, c_i32(1)), "f32", ldg=True)),
            let("bi0z", load("d_sbbmin", add(si4, c_i32(2)), "f32", ldg=True)),
            let("bi1x", load("d_sbbmax", add(si4, c_i32(0)), "f32", ldg=True)),
            let("bi1y", load("d_sbbmax", add(si4, c_i32(1)), "f32", ldg=True)),
            let("bi1z", load("d_sbbmax", add(si4, c_i32(2)), "f32", ldg=True)),
            let("cx", mul(c_f32(0.5), add(v("bi0x", "f32"), v("bi1x", "f32")))),
            let("cy", mul(c_f32(0.5), add(v("bi0y", "f32"), v("bi1y", "f32")))),
            let("cz", mul(c_f32(0.5), add(v("bi0z", "f32"), v("bi1z", "f32")))),
            let(
                "ix",
                call(
                    "min",
                    sub(w_ncx, c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(v("cx", "f32"), v("w_ox", "f32")),
                                    v("w_inv_hx", "f32"),
                                ),
                            ),
                            "i32",
                        ),
                    ),
                ),
            ),
            let(
                "iy",
                call(
                    "min",
                    sub(w_ncy, c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(v("cy", "f32"), v("w_oy", "f32")),
                                    v("w_inv_hy", "f32"),
                                ),
                            ),
                            "i32",
                        ),
                    ),
                ),
            ),
            let(
                "iz",
                call(
                    "min",
                    sub(w_ncz, c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(v("cz", "f32"), v("w_oz", "f32")),
                                    v("w_inv_hz", "f32"),
                                ),
                            ),
                            "i32",
                        ),
                    ),
                ),
            ),
            *(() if fill else (decl("cnt", "i32", c_i32(0)),)),
            for_(
                "c_off",
                wid,
                c_i32(27),
                [
                    let("nx", sub(add(v("ix", "i32"), div(c_off, c_i32(9))), c_i32(1))),
                    let(
                        "ny",
                        sub(
                            add(v("iy", "i32"), mod(div(c_off, c_i32(3)), c_i32(3))),
                            c_i32(1),
                        ),
                    ),
                    let("nz", sub(add(v("iz", "i32"), mod(c_off, c_i32(3))), c_i32(1))),
                    if_(
                        land(
                            land(ge(nx, c_i32(0)), lt(nx, w_ncx)),
                            land(
                                land(ge(ny, c_i32(0)), lt(ny, w_ncy)),
                                land(ge(nz, c_i32(0)), lt(nz, w_ncz)),
                            ),
                        ),
                        [
                            let("ncid", add(mul(add(mul(nx, w_ncy), ny), w_ncz), nz)),
                            let(
                                "beg",
                                load(
                                    "d_wcell_start", v("ncid", "i32"), "i32", ldg=True
                                ),
                            ),
                            let(
                                "end",
                                load(
                                    "d_wcell_start",
                                    add(v("ncid", "i32"), c_i32(1)),
                                    "i32",
                                    ldg=True,
                                ),
                            ),
                            for_(
                                "p_base",
                                v("beg", "i32"),
                                v("end", "i32"),
                                [
                                    let("p", add(p_base, lane)),
                                    decl("wj", "i32", c_i32(-1)),
                                    decl("keep", "bool", c_bool(False)),
                                    if_(
                                        lt(p, v("end", "i32")),
                                        [
                                            set_(
                                                "wj",
                                                load(
                                                    "d_wcell_clusters",
                                                    p,
                                                    "i32",
                                                    ldg=True,
                                                ),
                                            ),
                                            set_(
                                                "keep",
                                                le(
                                                    aabb_dist2_expr(
                                                        v("bi0x", "f32"),
                                                        v("bi0y", "f32"),
                                                        v("bi0z", "f32"),
                                                        v("bi1x", "f32"),
                                                        v("bi1y", "f32"),
                                                        v("bi1z", "f32"),
                                                        load(
                                                            "d_wbbmin",
                                                            add(wj4, c_i32(0)),
                                                            "f32",
                                                            ldg=True,
                                                        ),
                                                        load(
                                                            "d_wbbmin",
                                                            add(wj4, c_i32(1)),
                                                            "f32",
                                                            ldg=True,
                                                        ),
                                                        load(
                                                            "d_wbbmin",
                                                            add(wj4, c_i32(2)),
                                                            "f32",
                                                            ldg=True,
                                                        ),
                                                        load(
                                                            "d_wbbmax",
                                                            add(wj4, c_i32(0)),
                                                            "f32",
                                                            ldg=True,
                                                        ),
                                                        load(
                                                            "d_wbbmax",
                                                            add(wj4, c_i32(1)),
                                                            "f32",
                                                            ldg=True,
                                                        ),
                                                        load(
                                                            "d_wbbmax",
                                                            add(wj4, c_i32(2)),
                                                            "f32",
                                                            ldg=True,
                                                        ),
                                                    ),
                                                    v("r_list_sw_sq", "f32"),
                                                ),
                                            ),
                                        ],
                                    ),
                                    *step_ballot,
                                ],
                                step=c_i32(32),
                            ),
                        ],
                    ),
                ],
                step=c_i32(4),
            ),
            *epilogue,
        ),
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="Solute-water 27-neighbor-cell pair counter/filler.",
    )


def _k_canon_pairs(*, fill: bool, self_half: bool) -> KernelFunc:
    ci = v("ci", "i32")
    ci4 = mul(c_i32(4), ci)
    wid = v("wid", "i32")
    lane = v("lane", "i32")
    ncx, ncy, ncz = v("ncx", "i32"), v("ncy", "i32"), v("ncz", "i32")
    c_off = v("c_off", "i32")
    nx, ny, nz = v("nx", "i32"), v("ny", "i32"), v("nz", "i32")
    sx, sy, sz = v("sx", "i32"), v("sy", "i32"), v("sz", "i32")
    sc = v("sc", "i32")
    shx, shy, shz = v("shx", "f32"), v("shy", "f32"), v("shz", "f32")
    p_base, p = v("p_base", "i32"), v("p", "i32")
    wj = v("wj", "i32")
    wj4 = mul(c_i32(4), wj)
    cnt = v("cnt", "i32")

    sbufs = (
        (SharedBuffer("s_out_pos", "i32", 1),)
        if fill
        else (SharedBuffer("s_wcnt", "i32", 4),)
    )
    init_smem: list[Stmt] = (
        [
            if_(
                eq(tid(), c_i32(0)),
                [
                    sstore(
                        "s_out_pos",
                        c_i32(0),
                        load("d_cnt_or_row_ptr", ci, "i32", ldg=True),
                    )
                ],
            ),
            sync(),
        ]
        if fill
        else []
    )
    if self_half:
        cell_idx_stmts: list[Stmt] = [
            let("cid", load("d_ic_cell", ci, "i32", ldg=True)),
            let("iz", mod(v("cid", "i32"), ncz)),
            let("tmp_c", div(v("cid", "i32"), ncz)),
            let("iy", mod(v("tmp_c", "i32"), ncy)),
            let("ix", div(v("tmp_c", "i32"), ncy)),
        ]
    else:
        cell_idx_stmts = [
            decl("fx", "f64", c_f64(0.0)),
            decl("fy", "f64", c_f64(0.0)),
            decl("fz", "f64", c_f64(0.0)),
            *emit_cart_to_frac(
                mul(c_f64(0.5), cast(add(v("bi0x", "f32"), v("bi1x", "f32")), "f64")),
                mul(c_f64(0.5), cast(add(v("bi0y", "f32"), v("bi1y", "f32")), "f64")),
                mul(c_f64(0.5), cast(add(v("bi0z", "f32"), v("bi1z", "f32")), "f64")),
                "fx",
                "fy",
                "fz",
            ),
            set_("fx", call("floor", v("fx", "f64")), "-="),
            set_("fy", call("floor", v("fy", "f64")), "-="),
            set_("fz", call("floor", v("fz", "f64")), "-="),
            let(
                "ix",
                call(
                    "min",
                    sub(ncx, c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call("floor", mul(v("fx", "f64"), cast(ncx, "f64"))), "i32"
                        ),
                    ),
                ),
            ),
            let(
                "iy",
                call(
                    "min",
                    sub(ncy, c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call("floor", mul(v("fy", "f64"), cast(ncy, "f64"))), "i32"
                        ),
                    ),
                ),
            ),
            let(
                "iz",
                call(
                    "min",
                    sub(ncz, c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call("floor", mul(v("fz", "f64"), cast(ncz, "f64"))), "i32"
                        ),
                    ),
                ),
            ),
        ]

    half_check: list[Stmt] = (
        [
            if_(
                land(eq(sc, c_i32(13)), ne(wj, ci)),
                [
                    set_(
                        "ok_half",
                        sel(
                            ne(bit_and(add(ci, wj), c_i32(1)), c_i32(0)),
                            gt(wj, ci),
                            lt(wj, ci),
                        ),
                    )
                ],
            )
        ]
        if self_half
        else []
    )

    if fill:
        write_ci: list[Stmt] = (
            [store("d_out_ci", add(v("w_base", "i32"), v("rank", "i32")), ci)]
            if self_half
            else []
        )
        step_ballot: list[Stmt] = [
            decl("mask", "u32", c_u32(0)),
            ballot("mask", v("keep", "bool"), width=32),
            let("pop", call("popc", v("mask", "u32"), dt="i32")),
            if_(
                gt(v("pop", "i32"), c_i32(0)),
                [
                    decl("w_base", "i32", c_i32(0)),
                    if_(
                        eq(lane, c_i32(0)),
                        [
                            atomic_op(
                                "add",
                                "s_out_pos",
                                c_i32(0),
                                v("pop", "i32"),
                                dst="w_base",
                                dt="i32",
                                memspace="shared",
                            )
                        ],
                    ),
                    shfl_idx(
                        "w_base", v("w_base", "i32"), c_i32(0), width=32, dt="i32"
                    ),
                    if_(
                        v("keep", "bool"),
                        [
                            let(
                                "rank",
                                call(
                                    "popc",
                                    bit_and(
                                        v("mask", "u32"),
                                        sub(shl(c_u32(1), cast(lane, "u32")), c_u32(1)),
                                    ),
                                    dt="i32",
                                ),
                            ),
                            *write_ci,
                            store(
                                "d_out_col_idx",
                                add(v("w_base", "i32"), v("rank", "i32")),
                                cast(
                                    bit_or(
                                        shl(cast(sc, "u32"), c_u32(27)), cast(wj, "u32")
                                    ),
                                    "i32",
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ]
        epilogue: list[Stmt] = []
    else:
        step_ballot = [if_(v("keep", "bool"), [set_("cnt", c_i32(1), "+=")])]
        epilogue = [decl("sh_c", "i32", c_i32(0))]
        for off in (16, 8, 4, 2, 1):
            epilogue.extend(
                [
                    shfl_down("sh_c", cnt, c_i32(off), width=32, dt="i32"),
                    set_("cnt", v("sh_c", "i32"), "+="),
                ]
            )
        epilogue.extend(
            [
                if_(eq(lane, c_i32(0)), [sstore("s_wcnt", wid, cnt)]),
                sync(),
                if_(
                    eq(tid(), c_i32(0)),
                    [
                        store(
                            "d_cnt_or_row_ptr",
                            ci,
                            add(
                                add(
                                    sload("s_wcnt", c_i32(0), "i32"),
                                    sload("s_wcnt", c_i32(1), "i32"),
                                ),
                                add(
                                    sload("s_wcnt", c_i32(2), "i32"),
                                    sload("s_wcnt", c_i32(3), "i32"),
                                ),
                            ),
                        )
                    ],
                ),
            ]
        )

    shift_body: list[Stmt] = [
        decl("shx", "f32", c_f32(0.0)),
        decl("shy", "f32", c_f32(0.0)),
        decl("shz", "f32", c_f32(0.0)),
        if_(
            ne(sc, c_i32(13)),
            [
                let("fsx", cast(sx, "f64")),
                let("fsy", cast(sy, "f64")),
                let("fsz", cast(sz, "f64")),
                set_(
                    "shx",
                    cast(
                        add(
                            add(
                                mul(v("fsx", "f64"), v("c_lx", "f64")),
                                mul(v("fsy", "f64"), v("c_xy", "f64")),
                            ),
                            mul(v("fsz", "f64"), v("c_xz", "f64")),
                        ),
                        "f32",
                    ),
                ),
                set_(
                    "shy",
                    cast(
                        add(
                            mul(v("fsy", "f64"), v("c_ly", "f64")),
                            mul(v("fsz", "f64"), v("c_yz", "f64")),
                        ),
                        "f32",
                    ),
                ),
                set_("shz", cast(mul(v("fsz", "f64"), v("c_lz", "f64")), "f32")),
            ],
        ),
        let("ncid", add(mul(add(mul(nx, ncy), ny), ncz), nz)),
        let("beg", load("d_jcell_start", v("ncid", "i32"), "i32", ldg=True)),
        let(
            "end",
            load("d_jcell_start", add(v("ncid", "i32"), c_i32(1)), "i32", ldg=True),
        ),
        for_(
            "p_base",
            v("beg", "i32"),
            v("end", "i32"),
            [
                let("p", add(p_base, lane)),
                decl("wj", "i32", c_i32(-1)),
                decl("keep", "bool", c_bool(False)),
                if_(
                    lt(p, v("end", "i32")),
                    [
                        set_("wj", load("d_jcell_clusters", p, "i32", ldg=True)),
                        decl("ok_half", "bool", c_bool(True)),
                        *half_check,
                        if_(
                            v("ok_half", "bool"),
                            [
                                set_(
                                    "keep",
                                    le(
                                        aabb_dist2_expr(
                                            v("bi0x", "f32"),
                                            v("bi0y", "f32"),
                                            v("bi0z", "f32"),
                                            v("bi1x", "f32"),
                                            v("bi1y", "f32"),
                                            v("bi1z", "f32"),
                                            add(
                                                load(
                                                    "d_jbbmin",
                                                    add(wj4, c_i32(0)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                                shx,
                                            ),
                                            add(
                                                load(
                                                    "d_jbbmin",
                                                    add(wj4, c_i32(1)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                                shy,
                                            ),
                                            add(
                                                load(
                                                    "d_jbbmin",
                                                    add(wj4, c_i32(2)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                                shz,
                                            ),
                                            add(
                                                load(
                                                    "d_jbbmax",
                                                    add(wj4, c_i32(0)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                                shx,
                                            ),
                                            add(
                                                load(
                                                    "d_jbbmax",
                                                    add(wj4, c_i32(1)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                                shy,
                                            ),
                                            add(
                                                load(
                                                    "d_jbbmax",
                                                    add(wj4, c_i32(2)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                                shz,
                                            ),
                                        ),
                                        v("r_list_sq", "f32"),
                                    ),
                                )
                            ],
                        ),
                    ],
                ),
                *step_ballot,
            ],
            step=c_i32(32),
        ),
    ]

    sc_guarded: list[Stmt] = (
        [if_(ge(sc, c_i32(13)), shift_body)] if self_half else shift_body
    )

    return KernelFunc(
        name=f"canon_pairs_{'fill' if fill else 'count'}_{'self' if self_half else 'cross'}",
        params=(
            sp("n_i", "i32"),
            *cell_full_params(),
            sp("ncx", "i32"),
            sp("ncy", "i32"),
            sp("ncz", "i32"),
            sp("r_list_sq", "f32"),
            buf_ro("d_ic_cell", "i32"),
            buf_ro("d_ibbmin", "f32"),
            buf_ro("d_ibbmax", "f32"),
            buf_ro("d_jcell_start", "i32"),
            buf_ro("d_jcell_clusters", "i32"),
            buf_ro("d_jbbmin", "f32"),
            buf_ro("d_jbbmax", "f32"),
            buf_rw("d_cnt_or_row_ptr", "i32"),
            buf_rw("d_out_ci", "i32"),
            buf_rw("d_out_col_idx", "i32"),
        ),
        shared_buffers=sbufs,
        body=(
            let("ci", bid()),
            if_(ge(ci, v("n_i", "i32")), [ret()], uniform=True),
            let("wid", warp_id()),
            let("lane", lane_id()),
            *init_smem,
            let("bi0x", load("d_ibbmin", add(ci4, c_i32(0)), "f32", ldg=True)),
            let("bi0y", load("d_ibbmin", add(ci4, c_i32(1)), "f32", ldg=True)),
            let("bi0z", load("d_ibbmin", add(ci4, c_i32(2)), "f32", ldg=True)),
            let("bi1x", load("d_ibbmax", add(ci4, c_i32(0)), "f32", ldg=True)),
            let("bi1y", load("d_ibbmax", add(ci4, c_i32(1)), "f32", ldg=True)),
            let("bi1z", load("d_ibbmax", add(ci4, c_i32(2)), "f32", ldg=True)),
            *cell_idx_stmts,
            *(() if fill else (decl("cnt", "i32", c_i32(0)),)),
            for_(
                "c_off",
                wid,
                c_i32(27),
                [
                    decl(
                        "nx",
                        "i32",
                        sub(add(v("ix", "i32"), div(c_off, c_i32(9))), c_i32(1)),
                    ),
                    decl(
                        "ny",
                        "i32",
                        sub(
                            add(v("iy", "i32"), mod(div(c_off, c_i32(3)), c_i32(3))),
                            c_i32(1),
                        ),
                    ),
                    decl(
                        "nz",
                        "i32",
                        sub(add(v("iz", "i32"), mod(c_off, c_i32(3))), c_i32(1)),
                    ),
                    decl("sx", "i32", c_i32(0)),
                    decl("sy", "i32", c_i32(0)),
                    decl("sz", "i32", c_i32(0)),
                    if_(
                        lt(nx, c_i32(0)),
                        [set_("nx", ncx, "+="), set_("sx", c_i32(-1))],
                        [
                            if_(
                                ge(nx, ncx),
                                [set_("nx", ncx, "-="), set_("sx", c_i32(1))],
                            )
                        ],
                    ),
                    if_(
                        lt(ny, c_i32(0)),
                        [set_("ny", ncy, "+="), set_("sy", c_i32(-1))],
                        [
                            if_(
                                ge(ny, ncy),
                                [set_("ny", ncy, "-="), set_("sy", c_i32(1))],
                            )
                        ],
                    ),
                    if_(
                        lt(nz, c_i32(0)),
                        [set_("nz", ncz, "+="), set_("sz", c_i32(-1))],
                        [
                            if_(
                                ge(nz, ncz),
                                [set_("nz", ncz, "-="), set_("sz", c_i32(1))],
                            )
                        ],
                    ),
                    let(
                        "sc",
                        add(
                            add(
                                mul(add(sx, c_i32(1)), c_i32(9)),
                                mul(add(sy, c_i32(1)), c_i32(3)),
                            ),
                            add(sz, c_i32(1)),
                        ),
                    ),
                    *sc_guarded,
                ],
                step=c_i32(4),
            ),
            *epilogue,
        ),
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="Canonical 27-shift periodic cluster pair counter/filler (W3-W3 half or S-W cross).",
    )


def _k_prune_pairs_live(*, with_excl: bool) -> KernelFunc:
    ci = v("ci", "i32")
    ci4 = mul(c_i32(4), ci)
    lane = v("lane", "i32")
    base, e = v("base", "i32"), v("e", "i32")
    cj = v("cj", "i32")
    cj4 = mul(c_i32(4), cj)
    out = v("out", "i32")

    sbufs = () if with_excl else (SharedBuffer("s_h6", "f32", 6),)
    init_smem: list[Stmt] = (
        []
        if with_excl
        else [
            if_(
                land(ne(v("canon_pbc", "i32"), c_i32(0)), eq(tid(), c_i32(0))),
                [
                    if_(
                        is_not_null("d_cell_h6"),
                        [
                            sstore(
                                "s_h6",
                                c_i32(0),
                                cast(load("d_cell_h6", c_i32(0), "f64"), "f32"),
                            ),
                            sstore(
                                "s_h6",
                                c_i32(1),
                                cast(load("d_cell_h6", c_i32(1), "f64"), "f32"),
                            ),
                            sstore(
                                "s_h6",
                                c_i32(2),
                                cast(load("d_cell_h6", c_i32(2), "f64"), "f32"),
                            ),
                            sstore(
                                "s_h6",
                                c_i32(3),
                                cast(load("d_cell_h6", c_i32(3), "f64"), "f32"),
                            ),
                            sstore(
                                "s_h6",
                                c_i32(4),
                                cast(load("d_cell_h6", c_i32(4), "f64"), "f32"),
                            ),
                            sstore(
                                "s_h6",
                                c_i32(5),
                                cast(load("d_cell_h6", c_i32(5), "f64"), "f32"),
                            ),
                        ],
                        [
                            sstore("s_h6", c_i32(0), cast(v("c_lx", "f64"), "f32")),
                            sstore("s_h6", c_i32(1), cast(v("c_ly", "f64"), "f32")),
                            sstore("s_h6", c_i32(2), cast(v("c_lz", "f64"), "f32")),
                            sstore("s_h6", c_i32(3), cast(v("c_xy", "f64"), "f32")),
                            sstore("s_h6", c_i32(4), cast(v("c_xz", "f64"), "f32")),
                            sstore("s_h6", c_i32(5), cast(v("c_yz", "f64"), "f32")),
                        ],
                    )
                ],
            ),
            sync(),
        ]
    )

    decode_shift: list[Stmt] = (
        []
        if with_excl
        else [
            if_(
                ne(v("canon_pbc", "i32"), c_i32(0)),
                [
                    let("u_raw", cast(v("raw", "i32"), "u32")),
                    set_(
                        "cj", cast(bit_and(v("u_raw", "u32"), c_u32(0x07FFFFFF)), "i32")
                    ),
                    let("sc", cast(shr(v("u_raw", "u32"), c_u32(27)), "i32")),
                    if_(
                        ne(v("sc", "i32"), c_i32(13)),
                        [
                            let(
                                "sx",
                                cast(
                                    sub(div(v("sc", "i32"), c_i32(9)), c_i32(1)), "f32"
                                ),
                            ),
                            let(
                                "sy",
                                cast(
                                    sub(
                                        mod(div(v("sc", "i32"), c_i32(3)), c_i32(3)),
                                        c_i32(1),
                                    ),
                                    "f32",
                                ),
                            ),
                            let(
                                "sz",
                                cast(
                                    sub(mod(v("sc", "i32"), c_i32(3)), c_i32(1)), "f32"
                                ),
                            ),
                            set_(
                                "shx",
                                fma(
                                    v("sx", "f32"),
                                    sload("s_h6", c_i32(0), "f32"),
                                    fma(
                                        v("sy", "f32"),
                                        sload("s_h6", c_i32(3), "f32"),
                                        mul(
                                            v("sz", "f32"),
                                            sload("s_h6", c_i32(4), "f32"),
                                        ),
                                    ),
                                ),
                            ),
                            set_(
                                "shy",
                                fma(
                                    v("sy", "f32"),
                                    sload("s_h6", c_i32(1), "f32"),
                                    mul(v("sz", "f32"), sload("s_h6", c_i32(5), "f32")),
                                ),
                            ),
                            set_(
                                "shz",
                                mul(v("sz", "f32"), sload("s_h6", c_i32(2), "f32")),
                            ),
                        ],
                    ),
                ],
            )
        ]
    )

    write_excl: list[Stmt] = (
        [store("d_inner_excl", v("dst", "i32"), load("d_excl", e, "u64", ldg=True))]
        if with_excl
        else []
    )

    return KernelFunc(
        name="prune_pairs_live_excl" if with_excl else "prune_pairs_live_noexcl",
        params=(
            sp("n_ci", "i32"),
            sp("r2_cut", "f32"),
            buf_ro("d_row_ptr", "i32"),
            buf_ro("d_col_idx", "i32"),
            buf_ro("d_excl", "u64"),
            buf_ro("d_ibbmin", "f32"),
            buf_ro("d_ibbmax", "f32"),
            buf_ro("d_jbbmin", "f32"),
            buf_ro("d_jbbmax", "f32"),
            buf_rw("d_inner_col_idx", "i32"),
            buf_rw("d_inner_excl", "u64"),
            buf_rw("d_inner_end", "i32"),
            sp("canon_pbc", "i32"),
            sp("c_lx", "f64"),
            sp("c_ly", "f64"),
            sp("c_lz", "f64"),
            sp("c_xy", "f64"),
            sp("c_xz", "f64"),
            sp("c_yz", "f64"),
            buf_ro("d_cell_h6", "f64"),
        ),
        shared_buffers=sbufs,
        body=(
            *init_smem,
            let("ci", shr(gid(), c_i32(5))),
            if_(ge(ci, v("n_ci", "i32")), [ret()]),
            let("lane", lane_id()),
            let("lane_lt", sub(shl(c_u32(1), cast(lane, "u32")), c_u32(1))),
            let("beg", load("d_row_ptr", ci, "i32", ldg=True)),
            let("end", load("d_row_ptr", add(ci, c_i32(1)), "i32", ldg=True)),
            let("bi0x", load("d_ibbmin", add(ci4, c_i32(0)), "f32", ldg=True)),
            let("bi0y", load("d_ibbmin", add(ci4, c_i32(1)), "f32", ldg=True)),
            let("bi0z", load("d_ibbmin", add(ci4, c_i32(2)), "f32", ldg=True)),
            let("bi1x", load("d_ibbmax", add(ci4, c_i32(0)), "f32", ldg=True)),
            let("bi1y", load("d_ibbmax", add(ci4, c_i32(1)), "f32", ldg=True)),
            let("bi1z", load("d_ibbmax", add(ci4, c_i32(2)), "f32", ldg=True)),
            decl("out", "i32", v("beg", "i32")),
            for_(
                "base",
                v("beg", "i32"),
                v("end", "i32"),
                [
                    let("e", add(base, lane)),
                    decl("raw", "i32", c_i32(0)),
                    decl("keep", "bool", c_bool(False)),
                    if_(
                        lt(e, v("end", "i32")),
                        [
                            set_("raw", load("d_col_idx", e, "i32", ldg=True)),
                            decl("cj", "i32", v("raw", "i32")),
                            decl("shx", "f32", c_f32(0.0)),
                            decl("shy", "f32", c_f32(0.0)),
                            decl("shz", "f32", c_f32(0.0)),
                            *decode_shift,
                            set_(
                                "keep",
                                le(
                                    aabb_dist2_expr(
                                        v("bi0x", "f32"),
                                        v("bi0y", "f32"),
                                        v("bi0z", "f32"),
                                        v("bi1x", "f32"),
                                        v("bi1y", "f32"),
                                        v("bi1z", "f32"),
                                        add(
                                            load(
                                                "d_jbbmin",
                                                add(cj4, c_i32(0)),
                                                "f32",
                                                ldg=True,
                                            ),
                                            v("shx", "f32"),
                                        ),
                                        add(
                                            load(
                                                "d_jbbmin",
                                                add(cj4, c_i32(1)),
                                                "f32",
                                                ldg=True,
                                            ),
                                            v("shy", "f32"),
                                        ),
                                        add(
                                            load(
                                                "d_jbbmin",
                                                add(cj4, c_i32(2)),
                                                "f32",
                                                ldg=True,
                                            ),
                                            v("shz", "f32"),
                                        ),
                                        add(
                                            load(
                                                "d_jbbmax",
                                                add(cj4, c_i32(0)),
                                                "f32",
                                                ldg=True,
                                            ),
                                            v("shx", "f32"),
                                        ),
                                        add(
                                            load(
                                                "d_jbbmax",
                                                add(cj4, c_i32(1)),
                                                "f32",
                                                ldg=True,
                                            ),
                                            v("shy", "f32"),
                                        ),
                                        add(
                                            load(
                                                "d_jbbmax",
                                                add(cj4, c_i32(2)),
                                                "f32",
                                                ldg=True,
                                            ),
                                            v("shz", "f32"),
                                        ),
                                    ),
                                    v("r2_cut", "f32"),
                                ),
                            ),
                        ],
                    ),
                    decl("m", "u32", c_u32(0)),
                    ballot("m", v("keep", "bool"), width=32),
                    if_(
                        v("keep", "bool"),
                        [
                            let(
                                "dst",
                                add(
                                    out,
                                    call(
                                        "popc",
                                        bit_and(v("m", "u32"), v("lane_lt", "u32")),
                                        dt="i32",
                                    ),
                                ),
                            ),
                            store("d_inner_col_idx", v("dst", "i32"), v("raw", "i32")),
                            *write_excl,
                        ],
                    ),
                    set_("out", call("popc", v("m", "u32"), dt="i32"), "+="),
                ],
                step=c_i32(32),
            ),
            if_(eq(lane, c_i32(0)), [store("d_inner_end", ci, out)]),
        ),
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="Single-pass warp-compaction live AABB pair pruner with optional exclusion masks.",
    )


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
