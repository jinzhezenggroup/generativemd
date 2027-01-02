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
    bitcast,
    brk,
    buf_ro,
    buf_rw,
    c_bool,
    c_f32,
    c_f64,
    c_i32,
    c_i64,
    c_u32,
    c_u64,
    call,
    cast,
    cell_full_params,
    decl,
    div,
    emit_cart_to_frac,
    emit_frac_to_cart,
    emit_mic_delta,
    eq,
    for_,
    ge,
    gid,
    gt,
    if_,
    is_not_null,
    land,
    lane_id,
    le,
    let,
    lnot,
    load,
    lor,
    lt,
    mod,
    mul,
    ne,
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
    while_,
)


def _k_compute_col_z_keys() -> KernelFunc:
    idx = v("idx", "i32")
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    col = v("col", "i32")
    return KernelFunc(
        name="compute_col_z_keys",
        params=(
            sp("n_items", "i32"),
            sp("stride", "i32"),
            sp("ox", "f64"),
            sp("oy", "f64"),
            sp("oz", "f64"),
            sp("inv_sx", "f64"),
            sp("inv_sy", "f64"),
            sp("inv_sz", "f64"),
            sp("nx", "i32"),
            sp("ny", "i32"),
            buf_ro("d_items", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_keys", "u32"),
            buf_rw("d_vals", "i32"),
            buf_rw("d_col_cnt", "i32"),
        ),
        body=(
            let("idx", gid()),
            if_(ge(idx, v("n_items", "i32")), [ret()]),
            decl("a", "i32", idx),
            if_(
                is_not_null("d_items"),
                [
                    set_(
                        "a",
                        load("d_items", mul(v("stride", "i32"), idx), "i32", ldg=True),
                    )
                ],
            ),
            let(
                "fx",
                cast(
                    mul(
                        sub(
                            load("d_x", add(a3, c_i32(0)), "f64", ldg=True),
                            v("ox", "f64"),
                        ),
                        v("inv_sx", "f64"),
                    ),
                    "f32",
                ),
            ),
            let(
                "fy",
                cast(
                    mul(
                        sub(
                            load("d_x", add(a3, c_i32(1)), "f64", ldg=True),
                            v("oy", "f64"),
                        ),
                        v("inv_sy", "f64"),
                    ),
                    "f32",
                ),
            ),
            let(
                "fz",
                cast(
                    mul(
                        sub(
                            load("d_x", add(a3, c_i32(2)), "f64", ldg=True),
                            v("oz", "f64"),
                        ),
                        v("inv_sz", "f64"),
                    ),
                    "f32",
                ),
            ),
            let(
                "ix",
                call(
                    "min",
                    sub(v("nx", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(v("fx", "f32"), cast(v("nx", "i32"), "f32")),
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
                    sub(v("ny", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(v("fy", "f32"), cast(v("ny", "i32"), "f32")),
                            ),
                            "i32",
                        ),
                    ),
                ),
            ),
            let("col", add(mul(v("ix", "i32"), v("ny", "i32")), v("iy", "i32"))),
            let(
                "zq",
                cast(
                    call(
                        "min",
                        call("max", mul(v("fz", "f32"), c_f32(65535.0)), c_f32(0.0)),
                        c_f32(65535.0),
                    ),
                    "u32",
                ),
            ),
            store(
                "d_keys", idx, bit_or(shl(cast(col, "u32"), c_u32(16)), v("zq", "u32"))
            ),
            store("d_vals", idx, idx),
            if_(
                is_not_null("d_col_cnt"),
                [atomic_op("add", "d_col_cnt", col, c_i32(1), dt="i32")],
            ),
        ),
        doc="Compute 2D-column + z-quantized sort key for local atoms or indexed subset.",
    )


def _k_scatter_local_col_clusters() -> KernelFunc:
    k = v("k", "i32")
    col = v("col", "i32")
    rank = v("rank", "i32")
    slot = v("slot", "i32")
    a = v("a", "i32")
    owner = v("owner", "i32")
    return KernelFunc(
        name="scatter_local_col_clusters",
        params=(
            sp("nlocal", "i32"),
            buf_ro("d_sorted_keys", "u32"),
            buf_ro("d_sorted_atoms", "i32"),
            buf_ro("d_col_a_off", "i32"),
            buf_ro("d_col_c_off", "i32"),
            buf_ro("d_tag", "i32"),
            buf_ro("d_nb_atom_type", "i32"),
            buf_ro("d_q", "f64"),
            buf_rw("d_c2a", "i32"),
            buf_rw("d_c_owner", "i32"),
            buf_rw("d_ctype", "i32"),
            buf_rw("d_c_q", "f32"),
        ),
        body=(
            let("k", gid()),
            if_(ge(k, v("nlocal", "i32")), [ret()]),
            let("col", cast(shr(load("d_sorted_keys", k, "u32"), c_u32(16)), "i32")),
            let("rank", sub(k, load("d_col_a_off", col, "i32", ldg=True))),
            let(
                "c_idx",
                add(load("d_col_c_off", col, "i32", ldg=True), shr(rank, c_i32(3))),
            ),
            let("slot", add(mul(v("c_idx", "i32"), c_i32(8)), bit_and(rank, c_i32(7)))),
            let("a", load("d_sorted_atoms", k, "i32")),
            decl("owner", "i32", a),
            if_(
                is_not_null("d_tag"),
                [set_("owner", sub(load("d_tag", a, "i32", ldg=True), c_i32(1)))],
            ),
            store("d_c2a", slot, a),
            store("d_c_owner", slot, owner),
            store("d_ctype", slot, load("d_nb_atom_type", owner, "i32", ldg=True)),
            store("d_c_q", slot, cast(load("d_q", owner, "f64", ldg=True), "f32")),
        ),
        doc="Scatter sorted local atoms into per-column 8-atom clusters.",
    )


def _k_count_ghost_3d_cells() -> KernelFunc:
    g = v("g", "i32")
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    cid = v("cid", "i32")
    return KernelFunc(
        name="count_ghost_3d_cells",
        params=(
            sp("nlocal", "i32"),
            sp("nghost", "i32"),
            sp("ox", "f64"),
            sp("oy", "f64"),
            sp("oz", "f64"),
            sp("inv_hx", "f64"),
            sp("inv_hy", "f64"),
            sp("inv_hz", "f64"),
            sp("gx", "i32"),
            sp("gy", "i32"),
            sp("gz", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_ghost_cell", "i32"),
            buf_rw("d_gcell_cnt", "i32"),
        ),
        body=(
            let("g", gid()),
            if_(ge(g, v("nghost", "i32")), [ret()]),
            let("a", add(v("nlocal", "i32"), g)),
            let(
                "ix",
                call(
                    "min",
                    sub(v("gx", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(
                                        load("d_x", add(a3, c_i32(0)), "f64", ldg=True),
                                        v("ox", "f64"),
                                    ),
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
                    sub(v("gy", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(
                                        load("d_x", add(a3, c_i32(1)), "f64", ldg=True),
                                        v("oy", "f64"),
                                    ),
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
                    sub(v("gz", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(
                                        load("d_x", add(a3, c_i32(2)), "f64", ldg=True),
                                        v("oz", "f64"),
                                    ),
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
                        add(mul(v("ix", "i32"), v("gy", "i32")), v("iy", "i32")),
                        v("gz", "i32"),
                    ),
                    v("iz", "i32"),
                ),
            ),
            store("d_ghost_cell", g, cid),
            atomic_op("add", "d_gcell_cnt", cid, c_i32(1), dt="i32"),
        ),
        doc="Count ghost atoms into tight 3D spatial cells.",
    )


def _k_scatter_ghost_3d_clusters() -> KernelFunc:
    g = v("g", "i32")
    cid = v("cid", "i32")
    rank = v("rank", "i32")
    slot = v("slot", "i32")
    a = v("a", "i32")
    owner = v("owner", "i32")
    return KernelFunc(
        name="scatter_ghost_3d_clusters",
        params=(
            sp("nlocal", "i32"),
            sp("nghost", "i32"),
            sp("n_ci", "i32"),
            buf_ro("d_ghost_cell", "i32"),
            buf_rw("d_gcell_write", "i32"),
            buf_ro("d_gcell_c_off", "i32"),
            buf_ro("d_tag", "i32"),
            buf_ro("d_nb_atom_type", "i32"),
            buf_ro("d_q", "f64"),
            buf_rw("d_c2a", "i32"),
            buf_rw("d_c_owner", "i32"),
            buf_rw("d_ctype", "i32"),
            buf_rw("d_c_q", "f32"),
        ),
        body=(
            let("g", gid()),
            if_(ge(g, v("nghost", "i32")), [ret()]),
            let("cid", load("d_ghost_cell", g, "i32")),
            decl("rank", "i32", c_i32(0)),
            atomic_op("add", "d_gcell_write", cid, c_i32(1), dst="rank", dt="i32"),
            let(
                "c_idx",
                add(
                    add(v("n_ci", "i32"), load("d_gcell_c_off", cid, "i32", ldg=True)),
                    shr(rank, c_i32(3)),
                ),
            ),
            let("slot", add(mul(v("c_idx", "i32"), c_i32(8)), bit_and(rank, c_i32(7)))),
            let("a", add(v("nlocal", "i32"), g)),
            let("owner", sub(load("d_tag", a, "i32", ldg=True), c_i32(1))),
            store("d_c2a", slot, a),
            store("d_c_owner", slot, owner),
            store("d_ctype", slot, load("d_nb_atom_type", owner, "i32", ldg=True)),
            store("d_c_q", slot, cast(load("d_q", owner, "f64", ldg=True), "f32")),
        ),
        doc="Scatter ghost atoms into per-3D-cell 8-atom clusters starting at n_ci.",
    )


def _k_pack_cluster_x4() -> KernelFunc:
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    return KernelFunc(
        name="pack_cluster_x4",
        params=(
            sp("total_slots", "i32"),
            sp("lo0", "f64"),
            sp("lo1", "f64"),
            sp("lo2", "f64"),
            buf_ro("d_c2a", "i32"),
            buf_ro("d_c_q", "f32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_cx4", "f32"),
        ),
        body=(
            let("slot", gid()),
            if_(ge(slot, v("total_slots", "i32")), [ret()]),
            let("a", load("d_c2a", slot, "i32", ldg=True)),
            if_(
                ge(a, c_i32(0)),
                [
                    store(
                        "d_cx4",
                        add(s4, c_i32(0)),
                        cast(
                            sub(
                                load("d_x", add(a3, c_i32(0)), "f64", ldg=True),
                                v("lo0", "f64"),
                            ),
                            "f32",
                        ),
                    ),
                    store(
                        "d_cx4",
                        add(s4, c_i32(1)),
                        cast(
                            sub(
                                load("d_x", add(a3, c_i32(1)), "f64", ldg=True),
                                v("lo1", "f64"),
                            ),
                            "f32",
                        ),
                    ),
                    store(
                        "d_cx4",
                        add(s4, c_i32(2)),
                        cast(
                            sub(
                                load("d_x", add(a3, c_i32(2)), "f64", ldg=True),
                                v("lo2", "f64"),
                            ),
                            "f32",
                        ),
                    ),
                    store(
                        "d_cx4", add(s4, c_i32(3)), load("d_c_q", slot, "f32", ldg=True)
                    ),
                ],
                [
                    store("d_cx4", add(s4, c_i32(0)), c_f32(0.0)),
                    store("d_cx4", add(s4, c_i32(1)), c_f32(0.0)),
                    store("d_cx4", add(s4, c_i32(2)), c_f32(0.0)),
                    store("d_cx4", add(s4, c_i32(3)), c_f32(0.0)),
                ],
            ),
        ),
        doc="Pack FP64 atom coordinates minus cell origin into coalesced FP32 (x,y,z,q) slots.",
    )


def _k_compute_cluster_bbox() -> KernelFunc:
    t = v("t", "i32")
    c = v("c", "i32")
    lane = v("lane", "i32")
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    c4 = mul(c_i32(4), c)
    minx, miny, minz = v("minx", "f32"), v("miny", "f32"), v("minz", "f32")
    maxx, maxy, maxz = v("maxx", "f32"), v("maxy", "f32"), v("maxz", "f32")

    red: list[Stmt] = [decl("sh_v", "f32", c_f32(0.0))]
    for off in (4, 2, 1):
        for nm, fn in (
            ("minx", "min"),
            ("miny", "min"),
            ("minz", "min"),
            ("maxx", "max"),
            ("maxy", "max"),
            ("maxz", "max"),
        ):
            red.extend(
                [
                    shfl_xor("sh_v", v(nm, "f32"), c_i32(off), width=8, dt="f32"),
                    set_(nm, call(fn, v(nm, "f32"), v("sh_v", "f32"))),
                ]
            )

    return KernelFunc(
        name="compute_cluster_bbox",
        params=(
            sp("n_clusters", "i32"),
            buf_ro("d_c2a", "i32"),
            buf_ro("d_cx4", "f32"),
            buf_rw("d_bbmin", "f32"),
            buf_rw("d_bbmax", "f32"),
            buf_rw("d_max_span_bits", "u32"),
            buf_ro("d_cx_ext1", "f32"),
            buf_ro("d_cx_ext2", "f32"),
        ),
        body=(
            let("t", gid()),
            let("c", shr(t, c_i32(3))),
            let("lane", bit_and(t, c_i32(7))),
            if_(ge(c, v("n_clusters", "i32")), [ret()]),
            let("slot", add(mul(c, c_i32(8)), lane)),
            let("a", load("d_c2a", slot, "i32", ldg=True)),
            decl("minx", "f32", c_f32(1e30)),
            decl("miny", "f32", c_f32(1e30)),
            decl("minz", "f32", c_f32(1e30)),
            decl("maxx", "f32", c_f32(-1e30)),
            decl("maxy", "f32", c_f32(-1e30)),
            decl("maxz", "f32", c_f32(-1e30)),
            if_(
                ge(v("a", "i32"), c_i32(0)),
                [
                    let("qx", load("d_cx4", add(s4, c_i32(0)), "f32", ldg=True)),
                    let("qy", load("d_cx4", add(s4, c_i32(1)), "f32", ldg=True)),
                    let("qz", load("d_cx4", add(s4, c_i32(2)), "f32", ldg=True)),
                    set_("minx", v("qx", "f32")),
                    set_("maxx", v("qx", "f32")),
                    set_("miny", v("qy", "f32")),
                    set_("maxy", v("qy", "f32")),
                    set_("minz", v("qz", "f32")),
                    set_("maxz", v("qz", "f32")),
                    if_(
                        land(is_not_null("d_cx_ext1"), is_not_null("d_cx_ext2")),
                        [
                            let(
                                "e1x",
                                load("d_cx_ext1", add(s4, c_i32(0)), "f32", ldg=True),
                            ),
                            let(
                                "e1y",
                                load("d_cx_ext1", add(s4, c_i32(1)), "f32", ldg=True),
                            ),
                            let(
                                "e1z",
                                load("d_cx_ext1", add(s4, c_i32(2)), "f32", ldg=True),
                            ),
                            let(
                                "e2x",
                                load("d_cx_ext2", add(s4, c_i32(0)), "f32", ldg=True),
                            ),
                            let(
                                "e2y",
                                load("d_cx_ext2", add(s4, c_i32(1)), "f32", ldg=True),
                            ),
                            let(
                                "e2z",
                                load("d_cx_ext2", add(s4, c_i32(2)), "f32", ldg=True),
                            ),
                            set_(
                                "minx",
                                call(
                                    "min",
                                    minx,
                                    call("min", v("e1x", "f32"), v("e2x", "f32")),
                                ),
                            ),
                            set_(
                                "miny",
                                call(
                                    "min",
                                    miny,
                                    call("min", v("e1y", "f32"), v("e2y", "f32")),
                                ),
                            ),
                            set_(
                                "minz",
                                call(
                                    "min",
                                    minz,
                                    call("min", v("e1z", "f32"), v("e2z", "f32")),
                                ),
                            ),
                            set_(
                                "maxx",
                                call(
                                    "max",
                                    maxx,
                                    call("max", v("e1x", "f32"), v("e2x", "f32")),
                                ),
                            ),
                            set_(
                                "maxy",
                                call(
                                    "max",
                                    maxy,
                                    call("max", v("e1y", "f32"), v("e2y", "f32")),
                                ),
                            ),
                            set_(
                                "maxz",
                                call(
                                    "max",
                                    maxz,
                                    call("max", v("e1z", "f32"), v("e2z", "f32")),
                                ),
                            ),
                        ],
                    ),
                ],
            ),
            *red,
            if_(
                eq(lane, c_i32(0)),
                [
                    store("d_bbmin", add(c4, c_i32(0)), minx),
                    store("d_bbmin", add(c4, c_i32(1)), miny),
                    store("d_bbmin", add(c4, c_i32(2)), minz),
                    store("d_bbmin", add(c4, c_i32(3)), c_f32(0.0)),
                    store("d_bbmax", add(c4, c_i32(0)), maxx),
                    store("d_bbmax", add(c4, c_i32(1)), maxy),
                    store("d_bbmax", add(c4, c_i32(2)), maxz),
                    store("d_bbmax", add(c4, c_i32(3)), c_f32(0.0)),
                    if_(
                        is_not_null("d_max_span_bits"),
                        [
                            let(
                                "span",
                                call(
                                    "max",
                                    sub(maxx, minx),
                                    call("max", sub(maxy, miny), sub(maxz, minz)),
                                ),
                            ),
                            if_(
                                gt(v("span", "f32"), c_f32(0.0)),
                                [
                                    atomic_op(
                                        "max",
                                        "d_max_span_bits",
                                        c_i32(0),
                                        bitcast(v("span", "f32"), "u32"),
                                        dt="u32",
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ),
        doc="Compute 8-slot cluster AABB via 8-lane sub-warp butterfly reduction.",
    )


def _k_count_cluster_cells(*, frac_periodic: bool) -> KernelFunc:
    c = v("c", "i32")
    c4 = mul(c_i32(4), c)
    b0x = load("d_bbmin", add(c4, c_i32(0)), "f32", ldg=True)
    b0y = load("d_bbmin", add(c4, c_i32(1)), "f32", ldg=True)
    b0z = load("d_bbmin", add(c4, c_i32(2)), "f32", ldg=True)
    b1x = load("d_bbmax", add(c4, c_i32(0)), "f32", ldg=True)
    b1y = load("d_bbmax", add(c4, c_i32(1)), "f32", ldg=True)
    b1z = load("d_bbmax", add(c4, c_i32(2)), "f32", ldg=True)

    if frac_periodic:
        bin_stmts: list[Stmt] = [
            let("cx", mul(c_f64(0.5), cast(add(b0x, b1x), "f64"))),
            let("cy", mul(c_f64(0.5), cast(add(b0y, b1y), "f64"))),
            let("cz", mul(c_f64(0.5), cast(add(b0z, b1z), "f64"))),
            decl("fx", "f64", c_f64(0.0)),
            decl("fy", "f64", c_f64(0.0)),
            decl("fz", "f64", c_f64(0.0)),
            *emit_cart_to_frac(
                v("cx", "f64"), v("cy", "f64"), v("cz", "f64"), "fx", "fy", "fz"
            ),
            set_("fx", call("floor", v("fx", "f64")), "-="),
            set_("fy", call("floor", v("fy", "f64")), "-="),
            set_("fz", call("floor", v("fz", "f64")), "-="),
            let(
                "ix",
                call(
                    "min",
                    sub(v("ncx", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(v("fx", "f64"), cast(v("ncx", "i32"), "f64")),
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
                    sub(v("ncy", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(v("fy", "f64"), cast(v("ncy", "i32"), "f64")),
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
                    sub(v("ncz", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(v("fz", "f64"), cast(v("ncz", "i32"), "f64")),
                            ),
                            "i32",
                        ),
                    ),
                ),
            ),
        ]
    else:
        bin_stmts = [
            let("cx", mul(c_f32(0.5), add(b0x, b1x))),
            let("cy", mul(c_f32(0.5), add(b0y, b1y))),
            let("cz", mul(c_f32(0.5), add(b0z, b1z))),
            let(
                "ix",
                call(
                    "min",
                    sub(v("ncx", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(v("cx", "f32"), v("ox", "f32")),
                                    v("inv_hx", "f32"),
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
                    sub(v("ncy", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(v("cy", "f32"), v("oy", "f32")),
                                    v("inv_hy", "f32"),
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
                    sub(v("ncz", "i32"), c_i32(1)),
                    call(
                        "max",
                        c_i32(0),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(v("cz", "f32"), v("oz", "f32")),
                                    v("inv_hz", "f32"),
                                ),
                            ),
                            "i32",
                        ),
                    ),
                ),
            ),
        ]

    return KernelFunc(
        name="count_cluster_cells_frac"
        if frac_periodic
        else "count_cluster_cells_cart",
        params=(
            sp("n_clusters", "i32"),
            sp("ox", "f32"),
            sp("oy", "f32"),
            sp("oz", "f32"),
            sp("inv_hx", "f32"),
            sp("inv_hy", "f32"),
            sp("inv_hz", "f32"),
            sp("ncx", "i32"),
            sp("ncy", "i32"),
            sp("ncz", "i32"),
            buf_ro("d_bbmin", "f32"),
            buf_ro("d_bbmax", "f32"),
            buf_rw("d_c_cell", "i32"),
            buf_rw("d_cell_cnt", "i32"),
            *cell_full_params(),
        ),
        body=(
            let("c", gid()),
            if_(ge(c, v("n_clusters", "i32")), [ret()]),
            *bin_stmts,
            let(
                "cid",
                add(
                    mul(
                        add(mul(v("ix", "i32"), v("ncy", "i32")), v("iy", "i32")),
                        v("ncz", "i32"),
                    ),
                    v("iz", "i32"),
                ),
            ),
            store("d_c_cell", c, v("cid", "i32")),
            atomic_op("add", "d_cell_cnt", v("cid", "i32"), c_i32(1), dt="i32"),
        ),
        doc="Bin cluster AABB centers into 3D Cartesian or fractional periodic cell grid.",
    )


def _k_compute_max_excl_dist2() -> KernelFunc:
    t = v("t", "i32")
    lim = v("lim", "i32")
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    j = v("j", "i32")
    j3 = mul(c_i32(3), j)
    dx, dy, dz = v("dx", "f64"), v("dy", "f64"), v("dz", "f64")

    red: list[Stmt] = [decl("sh_r", "f32", c_f32(0.0))]
    for off in (16, 8, 4, 2, 1):
        red.extend(
            [
                shfl_xor("sh_r", v("max_r2", "f32"), c_i32(off), width=32, dt="f32"),
                set_("max_r2", call("max", v("max_r2", "f32"), v("sh_r", "f32"))),
            ]
        )

    return KernelFunc(
        name="compute_max_excl_dist2",
        params=(
            sp("n_items", "i32"),
            *cell_full_params(),
            buf_ro("d_x", "f64"),
            buf_ro("d_excl_row_ptr", "i32"),
            buf_ro("d_excl_col_idx", "i32"),
            buf_rw("d_max_excl_r2_bits", "u32"),
            buf_ro("d_subset_atoms", "i32"),
            sp("nlocal_limit", "i32"),
        ),
        body=(
            let("t", gid()),
            let(
                "lim",
                sel(
                    gt(v("nlocal_limit", "i32"), c_i32(0)),
                    v("nlocal_limit", "i32"),
                    v("n_items", "i32"),
                ),
            ),
            decl("max_r2", "f32", c_f32(0.0)),
            if_(
                lt(t, v("n_items", "i32")),
                [
                    decl("i", "i32", t),
                    if_(
                        is_not_null("d_subset_atoms"),
                        [set_("i", load("d_subset_atoms", t, "i32", ldg=True))],
                    ),
                    let("beg", load("d_excl_row_ptr", i, "i32", ldg=True)),
                    let(
                        "end", load("d_excl_row_ptr", add(i, c_i32(1)), "i32", ldg=True)
                    ),
                    if_(
                        gt(v("end", "i32"), v("beg", "i32")),
                        [
                            let("xi", load("d_x", add(i3, c_i32(0)), "f64", ldg=True)),
                            let("yi", load("d_x", add(i3, c_i32(1)), "f64", ldg=True)),
                            let("zi", load("d_x", add(i3, c_i32(2)), "f64", ldg=True)),
                            for_(
                                "p",
                                v("beg", "i32"),
                                v("end", "i32"),
                                [
                                    let(
                                        "j",
                                        load(
                                            "d_excl_col_idx",
                                            v("p", "i32"),
                                            "i32",
                                            ldg=True,
                                        ),
                                    ),
                                    if_(
                                        land(gt(j, i), lt(j, lim)),
                                        [
                                            decl("dx", "f64", c_f64(0.0)),
                                            decl("dy", "f64", c_f64(0.0)),
                                            decl("dz", "f64", c_f64(0.0)),
                                            *emit_mic_delta(
                                                v("xi", "f64"),
                                                v("yi", "f64"),
                                                v("zi", "f64"),
                                                load(
                                                    "d_x",
                                                    add(j3, c_i32(0)),
                                                    "f64",
                                                    ldg=True,
                                                ),
                                                load(
                                                    "d_x",
                                                    add(j3, c_i32(1)),
                                                    "f64",
                                                    ldg=True,
                                                ),
                                                load(
                                                    "d_x",
                                                    add(j3, c_i32(2)),
                                                    "f64",
                                                    ldg=True,
                                                ),
                                                "dx",
                                                "dy",
                                                "dz",
                                                "ex",
                                            ),
                                            set_(
                                                "max_r2",
                                                call(
                                                    "max",
                                                    v("max_r2", "f32"),
                                                    cast(
                                                        add(
                                                            add(
                                                                mul(dx, dx), mul(dy, dy)
                                                            ),
                                                            mul(dz, dz),
                                                        ),
                                                        "f32",
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            *red,
            if_(
                land(
                    eq(bit_and(tid(), c_i32(31)), c_i32(0)),
                    gt(v("max_r2", "f32"), c_f32(0.0)),
                ),
                [
                    atomic_op(
                        "max",
                        "d_max_excl_r2_bits",
                        c_i32(0),
                        bitcast(v("max_r2", "f32"), "u32"),
                        dt="u32",
                    )
                ],
            ),
        ),
        doc="Compute global maximum squared MIC distance among topology exclusion pairs.",
    )


def _k_cluster_pairs(*, fill: bool) -> KernelFunc:
    ci = v("ci", "i32")
    ci4 = mul(c_i32(4), ci)
    wid = v("wid", "i32")
    lane = v("lane", "i32")
    cid = v("cid", "i32")
    ncx, ncy, ncz = v("ncx", "i32"), v("ncy", "i32"), v("ncz", "i32")
    c_off = v("c_off", "i32")
    nx, ny, nz = v("nx", "i32"), v("ny", "i32"), v("nz", "i32")
    p_base, p = v("p_base", "i32"), v("p", "i32")
    cj = v("cj", "i32")
    cj4 = mul(c_i32(4), cj)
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
                                "d_cp_ci", add(v("w_base", "i32"), v("rank", "i32")), ci
                            ),
                            store(
                                "d_cp_col_idx",
                                add(v("w_base", "i32"), v("rank", "i32")),
                                cj,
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

    return KernelFunc(
        name="cluster_pairs_fill" if fill else "cluster_pairs_count",
        params=(
            sp("n_ci", "i32"),
            sp("ncx", "i32"),
            sp("ncy", "i32"),
            sp("ncz", "i32"),
            sp("r_list_sq", "f32"),
            buf_ro("d_c_cell", "i32"),
            buf_ro("d_cell_start", "i32"),
            buf_ro("d_cell_clusters", "i32"),
            buf_ro("d_bbmin", "f32"),
            buf_ro("d_bbmax", "f32"),
            buf_rw("d_cnt_or_row_ptr", "i32"),
            buf_rw("d_cp_ci", "i32"),
            buf_rw("d_cp_col_idx", "i32"),
        ),
        shared_buffers=sbufs,
        body=(
            let("ci", bid()),
            if_(ge(ci, v("n_ci", "i32")), [ret()], uniform=True),
            let("wid", warp_id()),
            let("lane", lane_id()),
            *init_smem,
            let("bi0x", load("d_bbmin", add(ci4, c_i32(0)), "f32", ldg=True)),
            let("bi0y", load("d_bbmin", add(ci4, c_i32(1)), "f32", ldg=True)),
            let("bi0z", load("d_bbmin", add(ci4, c_i32(2)), "f32", ldg=True)),
            let("bi1x", load("d_bbmax", add(ci4, c_i32(0)), "f32", ldg=True)),
            let("bi1y", load("d_bbmax", add(ci4, c_i32(1)), "f32", ldg=True)),
            let("bi1z", load("d_bbmax", add(ci4, c_i32(2)), "f32", ldg=True)),
            let("cid", load("d_c_cell", ci, "i32", ldg=True)),
            let("iz", mod(cid, ncz)),
            let("tmp_c", div(cid, ncz)),
            let("iy", mod(v("tmp_c", "i32"), ncy)),
            let("ix", div(v("tmp_c", "i32"), ncy)),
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
                            land(ge(nx, c_i32(0)), lt(nx, ncx)),
                            land(
                                land(ge(ny, c_i32(0)), lt(ny, ncy)),
                                land(ge(nz, c_i32(0)), lt(nz, ncz)),
                            ),
                        ),
                        [
                            let("ncid", add(mul(add(mul(nx, ncy), ny), ncz), nz)),
                            let(
                                "beg",
                                load("d_cell_start", v("ncid", "i32"), "i32", ldg=True),
                            ),
                            let(
                                "end",
                                load(
                                    "d_cell_start",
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
                                    decl("cj", "i32", c_i32(-1)),
                                    decl("keep", "bool", c_bool(False)),
                                    if_(
                                        lt(p, v("end", "i32")),
                                        [
                                            set_(
                                                "cj",
                                                load(
                                                    "d_cell_clusters",
                                                    p,
                                                    "i32",
                                                    ldg=True,
                                                ),
                                            ),
                                            decl("allow", "bool", c_bool(True)),
                                            if_(
                                                land(
                                                    lt(cj, v("n_ci", "i32")), ne(cj, ci)
                                                ),
                                                [
                                                    set_(
                                                        "allow",
                                                        sel(
                                                            ne(
                                                                bit_and(
                                                                    add(ci, cj),
                                                                    c_i32(1),
                                                                ),
                                                                c_i32(0),
                                                            ),
                                                            gt(cj, ci),
                                                            lt(cj, ci),
                                                        ),
                                                    )
                                                ],
                                            ),
                                            if_(
                                                v("allow", "bool"),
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
                                                                load(
                                                                    "d_bbmin",
                                                                    add(cj4, c_i32(0)),
                                                                    "f32",
                                                                    ldg=True,
                                                                ),
                                                                load(
                                                                    "d_bbmin",
                                                                    add(cj4, c_i32(1)),
                                                                    "f32",
                                                                    ldg=True,
                                                                ),
                                                                load(
                                                                    "d_bbmin",
                                                                    add(cj4, c_i32(2)),
                                                                    "f32",
                                                                    ldg=True,
                                                                ),
                                                                load(
                                                                    "d_bbmax",
                                                                    add(cj4, c_i32(0)),
                                                                    "f32",
                                                                    ldg=True,
                                                                ),
                                                                load(
                                                                    "d_bbmax",
                                                                    add(cj4, c_i32(1)),
                                                                    "f32",
                                                                    ldg=True,
                                                                ),
                                                                load(
                                                                    "d_bbmax",
                                                                    add(cj4, c_i32(2)),
                                                                    "f32",
                                                                    ldg=True,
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
                        ],
                    ),
                ],
                step=c_i32(4),
            ),
            *epilogue,
        ),
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
        doc="4-warp-per-cluster 27-neighbor-cell checkerboard half-list pair builder.",
    )


def _k_build_cluster_excl_masks(*, has_shift: bool) -> KernelFunc:
    tid64 = v("tid64", "i64")
    pair_idx = v("pair_idx", "i32")
    ti = v("ti", "i32")
    ci, cj = v("ci", "i32"), v("cj", "i32")
    ci4, cj4 = mul(c_i32(4), ci), mul(c_i32(4), cj)
    ai = v("ai", "i32")
    aj_lane = v("aj_lane", "i32")

    gather_j: list[Stmt] = []
    for k in range(8):
        gather_j.extend(
            [
                decl(f"aj_{k}", "i32", c_i32(-1)),
                shfl_idx(f"aj_{k}", aj_lane, c_i32(k), width=8, dt="i32"),
            ]
        )
        if has_shift:
            gather_j.extend(
                [
                    decl(f"sx_{k}", "i32", c_i32(0)),
                    decl(f"sy_{k}", "i32", c_i32(0)),
                    decl(f"sz_{k}", "i32", c_i32(0)),
                    shfl_idx(f"sx_{k}", v("sjx_l", "i32"), c_i32(k), width=8, dt="i32"),
                    shfl_idx(f"sy_{k}", v("sjy_l", "i32"), c_i32(k), width=8, dt="i32"),
                    shfl_idx(f"sz_{k}", v("sjz_l", "i32"), c_i32(k), width=8, dt="i32"),
                ]
            )
        else:
            gather_j.extend(
                [
                    decl(f"oj_{k}", "i32", c_i32(-1)),
                    if_(
                        v("maybe_excl", "bool"),
                        [
                            shfl_idx(
                                f"oj_{k}",
                                v("owner_j_lane", "i32"),
                                c_i32(k),
                                width=8,
                                dt="i32",
                            )
                        ],
                    ),
                ]
            )

    k_checks: list[Stmt] = []
    for k in range(8):
        aj_k = v(f"aj_{k}", "i32")
        oj_k = aj_k if has_shift else v(f"oj_{k}", "i32")
        if has_shift:
            same_img_e = land(
                land(
                    eq(v(f"sx_{k}", "i32"), c_i32(0)), eq(v(f"sy_{k}", "i32"), c_i32(0))
                ),
                eq(v(f"sz_{k}", "i32"), c_i32(0)),
            )
            shift_stmts: list[Stmt] = [
                if_(
                    lnot(v(f"si_{k}", "bool")),
                    emit_frac_to_cart(
                        cast(v(f"sx_{k}", "i32"), "f64"),
                        cast(v(f"sy_{k}", "i32"), "f64"),
                        cast(v(f"sz_{k}", "i32"), "f64"),
                        f"shx_{k}",
                        f"shy_{k}",
                        f"shz_{k}",
                    ),
                )
            ]
        else:
            same_img_e = c_bool(True)
            shift_stmts = []

        dx_k = v(f"dx_{k}", "f64")
        dy_k = v(f"dy_{k}", "f64")
        dz_k = v(f"dz_{k}", "f64")
        mdx_k, mdy_k, mdz_k = (
            v(f"mdx_{k}", "f64"),
            v(f"mdy_{k}", "f64"),
            v(f"mdz_{k}", "f64"),
        )
        nearest_stmts: list[Stmt] = [
            if_(
                eq(v("c_is_tri", "i32"), c_i32(0)),
                [
                    set_(
                        f"ex_{k}",
                        land(
                            land(
                                lor(
                                    eq(v("c_pbc0", "i32"), c_i32(0)),
                                    le(
                                        abs_(dx_k),
                                        add(
                                            mul(c_f64(0.5), v("c_lx", "f64")),
                                            c_f64(1e-6),
                                        ),
                                    ),
                                ),
                                lor(
                                    eq(v("c_pbc1", "i32"), c_i32(0)),
                                    le(
                                        abs_(dy_k),
                                        add(
                                            mul(c_f64(0.5), v("c_ly", "f64")),
                                            c_f64(1e-6),
                                        ),
                                    ),
                                ),
                            ),
                            lor(
                                eq(v("c_pbc2", "i32"), c_i32(0)),
                                le(
                                    abs_(dz_k),
                                    add(mul(c_f64(0.5), v("c_lz", "f64")), c_f64(1e-6)),
                                ),
                            ),
                        ),
                    )
                ],
                [
                    decl(f"mdx_{k}", "f64", c_f64(0.0)),
                    decl(f"mdy_{k}", "f64", c_f64(0.0)),
                    decl(f"mdz_{k}", "f64", c_f64(0.0)),
                    *emit_mic_delta(
                        c_f64(0.0),
                        c_f64(0.0),
                        c_f64(0.0),
                        dx_k,
                        dy_k,
                        dz_k,
                        f"mdx_{k}",
                        f"mdy_{k}",
                        f"mdz_{k}",
                        f"ni{k}",
                    ),
                    set_(
                        f"ex_{k}",
                        land(
                            land(
                                lt(abs_(sub(dx_k, mdx_k)), c_f64(1e-5)),
                                lt(abs_(sub(dy_k, mdy_k)), c_f64(1e-5)),
                            ),
                            lt(abs_(sub(dz_k, mdz_k)), c_f64(1e-5)),
                        ),
                    ),
                ],
            )
        ]

        k_checks.extend(
            [
                let(f"si_{k}", same_img_e),
                decl(
                    f"ex_{k}",
                    "bool",
                    lor(lt(aj_k, c_i32(0)), land(eq(ai, aj_k), v(f"si_{k}", "bool"))),
                ),
                if_(
                    land(
                        lnot(v(f"ex_{k}", "bool")),
                        gt(v("ex_end", "i32"), v("ex_beg", "i32")),
                    ),
                    [
                        decl(f"lo_{k}", "i32", v("ex_beg", "i32")),
                        decl(f"hi_{k}", "i32", sub(v("ex_end", "i32"), c_i32(1))),
                        decl(f"in_ex_{k}", "bool", c_bool(False)),
                        while_(
                            le(v(f"lo_{k}", "i32"), v(f"hi_{k}", "i32")),
                            [
                                let(
                                    f"mid_{k}",
                                    shr(
                                        add(v(f"lo_{k}", "i32"), v(f"hi_{k}", "i32")),
                                        c_i32(1),
                                    ),
                                ),
                                let(
                                    f"exj_{k}",
                                    load(
                                        "d_excl_col_idx",
                                        v(f"mid_{k}", "i32"),
                                        "i32",
                                        ldg=True,
                                    ),
                                ),
                                if_(
                                    eq(v(f"exj_{k}", "i32"), oj_k),
                                    [set_(f"in_ex_{k}", c_bool(True)), brk()],
                                    [
                                        if_(
                                            lt(v(f"exj_{k}", "i32"), oj_k),
                                            [
                                                set_(
                                                    f"lo_{k}",
                                                    add(v(f"mid_{k}", "i32"), c_i32(1)),
                                                )
                                            ],
                                            [
                                                set_(
                                                    f"hi_{k}",
                                                    sub(v(f"mid_{k}", "i32"), c_i32(1)),
                                                )
                                            ],
                                        )
                                    ],
                                ),
                            ],
                        ),
                        if_(
                            v(f"in_ex_{k}", "bool"),
                            [
                                if_(
                                    lnot(v("loaded_xi", "bool")),
                                    [
                                        set_(
                                            "xi",
                                            load(
                                                "d_x",
                                                add(mul(c_i32(3), ai), c_i32(0)),
                                                "f64",
                                                ldg=True,
                                            ),
                                        ),
                                        set_(
                                            "yi",
                                            load(
                                                "d_x",
                                                add(mul(c_i32(3), ai), c_i32(1)),
                                                "f64",
                                                ldg=True,
                                            ),
                                        ),
                                        set_(
                                            "zi",
                                            load(
                                                "d_x",
                                                add(mul(c_i32(3), ai), c_i32(2)),
                                                "f64",
                                                ldg=True,
                                            ),
                                        ),
                                        set_("loaded_xi", c_bool(True)),
                                    ],
                                ),
                                decl(f"shx_{k}", "f64", c_f64(0.0)),
                                decl(f"shy_{k}", "f64", c_f64(0.0)),
                                decl(f"shz_{k}", "f64", c_f64(0.0)),
                                *shift_stmts,
                                let(
                                    f"dx_{k}",
                                    sub(
                                        add(
                                            load(
                                                "d_x",
                                                add(mul(c_i32(3), aj_k), c_i32(0)),
                                                "f64",
                                                ldg=True,
                                            ),
                                            v(f"shx_{k}", "f64"),
                                        ),
                                        v("xi", "f64"),
                                    ),
                                ),
                                let(
                                    f"dy_{k}",
                                    sub(
                                        add(
                                            load(
                                                "d_x",
                                                add(mul(c_i32(3), aj_k), c_i32(1)),
                                                "f64",
                                                ldg=True,
                                            ),
                                            v(f"shy_{k}", "f64"),
                                        ),
                                        v("yi", "f64"),
                                    ),
                                ),
                                let(
                                    f"dz_{k}",
                                    sub(
                                        add(
                                            load(
                                                "d_x",
                                                add(mul(c_i32(3), aj_k), c_i32(2)),
                                                "f64",
                                                ldg=True,
                                            ),
                                            v(f"shz_{k}", "f64"),
                                        ),
                                        v("zi", "f64"),
                                    ),
                                ),
                                *nearest_stmts,
                            ],
                        ),
                    ],
                ),
                if_(v(f"ex_{k}", "bool"), [set_("my_byte", c_u32(1 << k), "|=")]),
            ]
        )

    owner_init: list[Stmt] = (
        [
            let("owner_i", ai),
            let("owner_j_lane", aj_lane),
            decl("sjx_l", "i32", c_i32(0)),
            decl("sjy_l", "i32", c_i32(0)),
            decl("sjz_l", "i32", c_i32(0)),
            if_(
                ge(cj, v("n_local_clusters", "i32")),
                [
                    let("s_off", mul(c_i32(4), add(mul(cj, c_i32(8)), ti))),
                    set_(
                        "sjx_l",
                        load(
                            "d_c_shift",
                            add(v("s_off", "i32"), c_i32(0)),
                            "i32",
                            ldg=True,
                        ),
                    ),
                    set_(
                        "sjy_l",
                        load(
                            "d_c_shift",
                            add(v("s_off", "i32"), c_i32(1)),
                            "i32",
                            ldg=True,
                        ),
                    ),
                    set_(
                        "sjz_l",
                        load(
                            "d_c_shift",
                            add(v("s_off", "i32"), c_i32(2)),
                            "i32",
                            ldg=True,
                        ),
                    ),
                ],
            ),
        ]
        if has_shift
        else [
            decl("owner_i", "i32", c_i32(-1)),
            decl("owner_j_lane", "i32", c_i32(-1)),
            if_(
                land(v("maybe_excl", "bool"), ge(ai, c_i32(0))),
                [
                    set_(
                        "owner_i",
                        load("d_c_owner", add(mul(ci, c_i32(8)), ti), "i32", ldg=True),
                    )
                ],
            ),
            if_(
                land(v("maybe_excl", "bool"), ge(aj_lane, c_i32(0))),
                [
                    set_(
                        "owner_j_lane",
                        load("d_c_owner", add(mul(cj, c_i32(8)), ti), "i32", ldg=True),
                    )
                ],
            ),
        ]
    )

    pack64: list[Stmt] = [
        decl(
            "lo32",
            "u32",
            sel(
                lt(ti, c_i32(4)),
                shl(v("my_byte", "u32"), cast(mul(ti, c_i32(8)), "u32")),
                c_u32(0),
            ),
        ),
        decl(
            "hi32",
            "u32",
            sel(
                ge(ti, c_i32(4)),
                shl(v("my_byte", "u32"), cast(mul(sub(ti, c_i32(4)), c_i32(8)), "u32")),
                c_u32(0),
            ),
        ),
        decl("sh_u", "u32", c_u32(0)),
    ]
    for off in (4, 2, 1):
        pack64.extend(
            [
                shfl_xor("sh_u", v("lo32", "u32"), c_i32(off), width=8, dt="u32"),
                set_("lo32", v("sh_u", "u32"), "|="),
                shfl_xor("sh_u", v("hi32", "u32"), c_i32(off), width=8, dt="u32"),
                set_("hi32", v("sh_u", "u32"), "|="),
            ]
        )
    pack64.append(
        if_(
            eq(ti, c_i32(0)),
            [
                store(
                    "d_cp_excl",
                    pair_idx,
                    bit_or(
                        shl(cast(v("hi32", "u32"), "u64"), c_u64(32)),
                        cast(v("lo32", "u32"), "u64"),
                    ),
                )
            ],
        )
    )

    return KernelFunc(
        name="build_cluster_excl_masks_shift"
        if has_shift
        else "build_cluster_excl_masks_noshift",
        params=(
            sp("n_pairs", "i32"),
            *cell_full_params(),
            sp("max_excl_r2_cut", "f32"),
            buf_ro("d_cp_ci", "i32"),
            buf_ro("d_cp_col_idx", "i32"),
            buf_ro("d_bbmin", "f32"),
            buf_ro("d_bbmax", "f32"),
            buf_ro("d_c2a", "i32"),
            buf_ro("d_c_owner", "i32"),
            buf_ro("d_x", "f64"),
            buf_ro("d_excl_row_ptr", "i32"),
            buf_ro("d_excl_col_idx", "i32"),
            buf_rw("d_cp_excl", "u64"),
            sp("n_local_clusters", "i32"),
            buf_ro("d_c_shift", "i32"),
        ),
        body=(
            let("tid64", gid("i64")),
            let("pair_idx", cast(shr(tid64, c_i64(3)), "i32")),
            let("ti", cast(bit_and(tid64, c_i64(7)), "i32")),
            if_(ge(pair_idx, v("n_pairs", "i32")), [ret()]),
            let("ci", load("d_cp_ci", pair_idx, "i32", ldg=True)),
            let("cj", load("d_cp_col_idx", pair_idx, "i32", ldg=True)),
            decl("maybe_excl", "bool", c_bool(False)),
            if_(
                land(
                    is_not_null("d_excl_row_ptr"),
                    ge(v("max_excl_r2_cut", "f32"), c_f32(0.0)),
                ),
                [
                    set_(
                        "maybe_excl",
                        le(
                            aabb_dist2_expr(
                                load("d_bbmin", add(ci4, c_i32(0)), "f32", ldg=True),
                                load("d_bbmin", add(ci4, c_i32(1)), "f32", ldg=True),
                                load("d_bbmin", add(ci4, c_i32(2)), "f32", ldg=True),
                                load("d_bbmax", add(ci4, c_i32(0)), "f32", ldg=True),
                                load("d_bbmax", add(ci4, c_i32(1)), "f32", ldg=True),
                                load("d_bbmax", add(ci4, c_i32(2)), "f32", ldg=True),
                                load("d_bbmin", add(cj4, c_i32(0)), "f32", ldg=True),
                                load("d_bbmin", add(cj4, c_i32(1)), "f32", ldg=True),
                                load("d_bbmin", add(cj4, c_i32(2)), "f32", ldg=True),
                                load("d_bbmax", add(cj4, c_i32(0)), "f32", ldg=True),
                                load("d_bbmax", add(cj4, c_i32(1)), "f32", ldg=True),
                                load("d_bbmax", add(cj4, c_i32(2)), "f32", ldg=True),
                            ),
                            v("max_excl_r2_cut", "f32"),
                        ),
                    )
                ],
            ),
            if_(
                land(
                    land(lnot(v("maybe_excl", "bool")), ne(ci, cj)),
                    land(
                        ge(
                            load(
                                "d_c2a",
                                add(mul(ci, c_i32(8)), c_i32(7)),
                                "i32",
                                ldg=True,
                            ),
                            c_i32(0),
                        ),
                        ge(
                            load(
                                "d_c2a",
                                add(mul(cj, c_i32(8)), c_i32(7)),
                                "i32",
                                ldg=True,
                            ),
                            c_i32(0),
                        ),
                    ),
                ),
                [
                    if_(eq(ti, c_i32(0)), [store("d_cp_excl", pair_idx, c_u64(0))]),
                    ret(),
                ],
            ),
            let("ai", load("d_c2a", add(mul(ci, c_i32(8)), ti), "i32", ldg=True)),
            let("aj_lane", load("d_c2a", add(mul(cj, c_i32(8)), ti), "i32", ldg=True)),
            *owner_init,
            *gather_j,
            decl("my_byte", "u32", c_u32(0)),
            if_(
                lt(ai, c_i32(0)),
                [set_("my_byte", c_u32(0xFF))],
                [
                    decl("ex_beg", "i32", c_i32(0)),
                    decl("ex_end", "i32", c_i32(0)),
                    if_(
                        v("maybe_excl", "bool"),
                        [
                            set_(
                                "ex_beg",
                                load(
                                    "d_excl_row_ptr",
                                    v("owner_i", "i32"),
                                    "i32",
                                    ldg=True,
                                ),
                            ),
                            set_(
                                "ex_end",
                                load(
                                    "d_excl_row_ptr",
                                    add(v("owner_i", "i32"), c_i32(1)),
                                    "i32",
                                    ldg=True,
                                ),
                            ),
                        ],
                    ),
                    decl("loaded_xi", "bool", c_bool(False)),
                    decl("xi", "f64", c_f64(0.0)),
                    decl("yi", "f64", c_f64(0.0)),
                    decl("zi", "f64", c_f64(0.0)),
                    *k_checks,
                ],
            ),
            *pack64,
        ),
        doc="Precompute 64-bit exclusion bitmask per 8x8 cluster-pair using 8-lane sub-warps.",
    )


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
