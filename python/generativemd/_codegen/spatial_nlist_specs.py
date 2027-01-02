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

from generative_compiler.low_ir.ir import KernelFunc, LowIrModule, Stmt

from generativemd._codegen.low_ir_helpers import (
    add,
    atomic_op,
    ballot,
    bid,
    bit_and,
    bitcast,
    buf_ro,
    buf_rw,
    c_bool,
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
    emit_wrap_point,
    eq,
    fma,
    for_,
    ge,
    gid,
    if_,
    image_in_slab_expr,
    is_not_null,
    land,
    lane_id,
    let,
    load,
    lor,
    lt,
    mod,
    mul,
    ne,
    neg,
    ret,
    set_,
    shfl_down,
    shl,
    sp,
    store,
    sub,
    v,
    warp_id,
)


def _k_wrap_and_hold() -> KernelFunc:
    t = v("t", "i32")
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    x, y, z = v("x", "f64"), v("y", "f64"), v("z", "f64")
    return KernelFunc(
        name="wrap_and_hold",
        params=(
            sp("n_items", "i32"),
            *cell_full_params(),
            buf_rw("d_x", "f64"),
            buf_rw("d_x_hold", "f64"),
            buf_rw("d_tag", "i32"),
            buf_ro("d_subset_atoms", "i32"),
        ),
        body=(
            let("t", gid()),
            if_(ge(t, v("n_items", "i32")), [ret()]),
            decl("i", "i32", t),
            if_(
                is_not_null("d_subset_atoms"),
                [set_("i", load("d_subset_atoms", t, "i32", ldg=True))],
            ),
            decl("x", "f64", load("d_x", add(i3, c_i32(0)), "f64")),
            decl("y", "f64", load("d_x", add(i3, c_i32(1)), "f64")),
            decl("z", "f64", load("d_x", add(i3, c_i32(2)), "f64")),
            *emit_wrap_point("x", "y", "z", "wh"),
            store("d_x", add(i3, c_i32(0)), x),
            store("d_x", add(i3, c_i32(1)), y),
            store("d_x", add(i3, c_i32(2)), z),
            store("d_x_hold", add(i3, c_i32(0)), x),
            store("d_x_hold", add(i3, c_i32(1)), y),
            store("d_x_hold", add(i3, c_i32(2)), z),
            store("d_tag", i, add(i, c_i32(1))),
        ),
        doc="Wrap local/subset coordinates into primary cell, snapshot x_hold, and set 1-based tags.",
    )


def _k_ghosts(*, fill: bool) -> KernelFunc:
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    xi, yi, zi = v("xi", "f64"), v("yi", "f64"), v("zi", "f64")
    ux, uy, uz = v("ux", "f64"), v("uy", "f64"), v("uz", "f64")
    hx, hy, hz = v("hx", "f64"), v("hy", "f64"), v("hz", "f64")
    sz, sy, sx = v("sz", "i32"), v("sy", "i32"), v("sx", "i32")
    r_pad = v("r_pad", "f64")
    pos = v("pos", "i32")

    inner_hit: list[Stmt] = []
    if fill:
        g = v("g", "i32")
        g3 = mul(c_i32(3), g)
        p4 = mul(c_i32(4), pos)
        inner_hit.extend(
            [
                let("g", add(v("nlocal", "i32"), pos)),
                store("d_ghost_owner", pos, i),
                store("d_ghost_shift", add(p4, c_i32(0)), sx),
                store("d_ghost_shift", add(p4, c_i32(1)), sy),
                store("d_ghost_shift", add(p4, c_i32(2)), sz),
                store("d_ghost_shift", add(p4, c_i32(3)), c_i32(0)),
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
                store("d_x", add(g3, c_i32(0)), add(xi, v("shx", "f64"))),
                store("d_x", add(g3, c_i32(1)), add(yi, v("shy", "f64"))),
                store("d_x", add(g3, c_i32(2)), add(zi, v("shz", "f64"))),
                store("d_sys_type", g, v("ti", "i32")),
                store("d_tag", g, add(i, c_i32(1))),
            ]
        )
    inner_hit.append(set_("pos", c_i32(1), "+="))

    tail: list[Stmt] = [] if fill else [store("d_ghost_counts_or_off", i, pos)]

    return KernelFunc(
        name="ghosts_fill" if fill else "ghosts_count",
        params=(
            sp("nlocal", "i32"),
            *cell_full_params(),
            sp("nix", "i32"),
            sp("niy", "i32"),
            sp("niz", "i32"),
            sp("r_list", "f64"),
            buf_rw("d_x", "f64"),
            buf_rw("d_sys_type", "i32"),
            buf_rw("d_tag", "i32"),
            buf_rw("d_ghost_counts_or_off", "i32"),
            buf_rw("d_ghost_owner", "i32"),
            buf_rw("d_ghost_shift", "i32"),
        ),
        body=(
            let("i", gid()),
            if_(ge(i, v("nlocal", "i32")), [ret()]),
            let("xi", load("d_x", add(i3, c_i32(0)), "f64")),
            let("yi", load("d_x", add(i3, c_i32(1)), "f64")),
            let("zi", load("d_x", add(i3, c_i32(2)), "f64")),
            decl("ux", "f64", c_f64(0.0)),
            decl("uy", "f64", c_f64(0.0)),
            decl("uz", "f64", c_f64(0.0)),
            decl("hx", "f64", c_f64(0.0)),
            decl("hy", "f64", c_f64(0.0)),
            decl("hz", "f64", c_f64(0.0)),
            if_(
                eq(v("c_is_tri", "i32"), c_i32(0)),
                [
                    set_("ux", sub(xi, v("c_lo0", "f64"))),
                    set_("uy", sub(yi, v("c_lo1", "f64"))),
                    set_("uz", sub(zi, v("c_lo2", "f64"))),
                    set_("hx", v("c_lx", "f64")),
                    set_("hy", v("c_ly", "f64")),
                    set_("hz", v("c_lz", "f64")),
                ],
                [
                    decl("sxf", "f64", c_f64(0.0)),
                    decl("syf", "f64", c_f64(0.0)),
                    decl("szf", "f64", c_f64(0.0)),
                    *emit_cart_to_frac(
                        sub(xi, v("c_lo0", "f64")),
                        sub(yi, v("c_lo1", "f64")),
                        sub(zi, v("c_lo2", "f64")),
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
            let("ti", load("d_sys_type", i, "i32") if fill else c_i32(0)),
            decl(
                "pos",
                "i32",
                load("d_ghost_counts_or_off", i, "i32") if fill else c_i32(0),
            ),
            for_(
                "sz",
                neg(v("niz", "i32")),
                add(v("niz", "i32"), c_i32(1)),
                [
                    if_(
                        image_in_slab_expr(uz, hz, sz, r_pad),
                        [
                            for_(
                                "sy",
                                neg(v("niy", "i32")),
                                add(v("niy", "i32"), c_i32(1)),
                                [
                                    if_(
                                        image_in_slab_expr(uy, hy, sy, r_pad),
                                        [
                                            for_(
                                                "sx",
                                                neg(v("nix", "i32")),
                                                add(v("nix", "i32"), c_i32(1)),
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
        doc="Multi-image periodic ghost halo counter/filler.",
    )


def _k_count_cells() -> KernelFunc:
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    cx, cy, cz = v("cx", "i32"), v("cy", "i32"), v("cz", "i32")
    cid = v("cid", "i32")
    return KernelFunc(
        name="count_cells",
        params=(
            sp("nall", "i32"),
            sp("ox", "f64"),
            sp("oy", "f64"),
            sp("oz", "f64"),
            sp("inv_hx", "f64"),
            sp("inv_hy", "f64"),
            sp("inv_hz", "f64"),
            sp("ncx", "i32"),
            sp("ncy", "i32"),
            sp("ncz", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_atom_cell", "i32"),
            buf_rw("d_cell_counts", "i32"),
        ),
        body=(
            let("a", gid()),
            if_(ge(a, v("nall", "i32")), [ret()]),
            let(
                "cx",
                call(
                    "max",
                    c_i32(0),
                    call(
                        "min",
                        sub(v("ncx", "i32"), c_i32(1)),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(
                                        load("d_x", add(a3, c_i32(0)), "f64"),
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
                "cy",
                call(
                    "max",
                    c_i32(0),
                    call(
                        "min",
                        sub(v("ncy", "i32"), c_i32(1)),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(
                                        load("d_x", add(a3, c_i32(1)), "f64"),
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
                "cz",
                call(
                    "max",
                    c_i32(0),
                    call(
                        "min",
                        sub(v("ncz", "i32"), c_i32(1)),
                        cast(
                            call(
                                "floor",
                                mul(
                                    sub(
                                        load("d_x", add(a3, c_i32(2)), "f64"),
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
                "cid", add(mul(add(mul(cz, v("ncy", "i32")), cy), v("ncx", "i32")), cx)
            ),
            store("d_atom_cell", a, cid),
            atomic_op("add", "d_cell_counts", cid, c_i32(1), dt="i32"),
        ),
        doc="Count atoms into 3D cell grid buckets.",
    )


def _k_scatter_cells() -> KernelFunc:
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    cid = v("cid", "i32")
    pos = v("pos", "i32")
    p4 = mul(c_i32(4), pos)
    return KernelFunc(
        name="scatter_cells",
        params=(
            sp("n_items", "i32"),
            buf_ro("d_x", "f64"),
            buf_ro("d_item_cell", "i32"),
            buf_rw("d_cell_write", "i32"),
            buf_rw("d_cell_x4", "f32"),
            buf_rw("d_cell_items", "i32"),
        ),
        body=(
            let("a", gid()),
            if_(ge(a, v("n_items", "i32")), [ret()]),
            let("cid", load("d_item_cell", a, "i32")),
            decl("pos", "i32", c_i32(0)),
            atomic_op("add", "d_cell_write", cid, c_i32(1), dst="pos", dt="i32"),
            if_(
                is_not_null("d_cell_x4"),
                [
                    store(
                        "d_cell_x4",
                        add(p4, c_i32(0)),
                        cast(load("d_x", add(a3, c_i32(0)), "f64"), "f32"),
                    ),
                    store(
                        "d_cell_x4",
                        add(p4, c_i32(1)),
                        cast(load("d_x", add(a3, c_i32(1)), "f64"), "f32"),
                    ),
                    store(
                        "d_cell_x4",
                        add(p4, c_i32(2)),
                        cast(load("d_x", add(a3, c_i32(2)), "f64"), "f32"),
                    ),
                    store("d_cell_x4", add(p4, c_i32(3)), bitcast(a, "f32")),
                ],
                [store("d_cell_items", pos, a)],
            ),
        ),
        doc="Scatter atoms (packed FP32 x,y,z,bitcast(a)) or cluster indices into 3D cell buckets.",
    )


def _k_nlist_warp(*, warps_per_blk: int, fill: bool) -> KernelFunc:
    lane = v("lane", "i32")
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    cid = v("cid", "i32")
    ncx, ncy, ncz = v("ncx", "i32"), v("ncy", "i32"), v("ncz", "i32")
    cz, cy = v("cz", "i32"), v("cy", "i32")
    k0, k = v("k0", "i32"), v("k", "i32")
    k4 = mul(c_i32(4), k)
    dx, dy, dz = v("dx", "f32"), v("dy", "f32"), v("dz", "f32")
    acc = v("acc", "i32")

    warp_expr = c_i32(0) if warps_per_blk == 1 else warp_id()
    i_expr = (
        bid()
        if warps_per_blk == 1
        else add(mul(bid(), c_i32(warps_per_blk)), warp_expr)
    )

    if fill:
        step_ballot: list[Stmt] = [
            decl("mask", "u32", c_u32(0)),
            ballot("mask", v("hit", "bool"), width=32),
            if_(
                v("hit", "bool"),
                [
                    let(
                        "rank",
                        call(
                            "popc",
                            bit_and(v("mask", "u32"), v("lane_mask_lt", "u32")),
                            dt="i32",
                        ),
                    ),
                    store("d_col_idx", add(acc, v("rank", "i32")), v("j", "i32")),
                ],
            ),
            set_("acc", call("popc", v("mask", "u32"), dt="i32"), "+="),
        ]
        epilogue: list[Stmt] = []
    else:
        step_ballot = [if_(v("hit", "bool"), [set_("acc", c_i32(1), "+=")])]
        epilogue = [decl("sh_acc", "i32", c_i32(0))]
        for off in (16, 8, 4, 2, 1):
            epilogue.extend(
                [
                    shfl_down("sh_acc", acc, c_i32(off), width=32, dt="i32"),
                    set_("acc", v("sh_acc", "i32"), "+="),
                ]
            )
        epilogue.append(if_(eq(lane, c_i32(0)), [store("d_counts_or_row_ptr", i, acc)]))

    return KernelFunc(
        name=f"nlist_warp_{warps_per_blk}_{'fill' if fill else 'count'}",
        params=(
            sp("nlocal", "i32"),
            sp("ncx", "i32"),
            sp("ncy", "i32"),
            sp("ncz", "i32"),
            sp("r_list_sq_f", "f32"),
            buf_ro("d_x", "f64"),
            buf_ro("d_atom_cell", "i32"),
            buf_ro("d_cell_start", "i32"),
            buf_ro("d_cell_x4", "f32"),
            buf_rw("d_counts_or_row_ptr", "i32"),
            buf_rw("d_col_idx", "i32"),
        ),
        body=(
            let("lane", lane_id()),
            let("i", i_expr),
            if_(ge(i, v("nlocal", "i32")), [ret()]),
            let("xi", cast(load("d_x", add(i3, c_i32(0)), "f64"), "f32")),
            let("yi", cast(load("d_x", add(i3, c_i32(1)), "f64"), "f32")),
            let("zi", cast(load("d_x", add(i3, c_i32(2)), "f64"), "f32")),
            let("cid", load("d_atom_cell", i, "i32")),
            let("cx0", mod(cid, ncx)),
            let("tmp_c", div(cid, ncx)),
            let("cy0", mod(v("tmp_c", "i32"), ncy)),
            let("cz0", div(v("tmp_c", "i32"), ncy)),
            let("xlo", call("max", c_i32(0), sub(v("cx0", "i32"), c_i32(1)))),
            let("xhi", call("min", sub(ncx, c_i32(1)), add(v("cx0", "i32"), c_i32(1)))),
            let("ylo", call("max", c_i32(0), sub(v("cy0", "i32"), c_i32(1)))),
            let("yhi", call("min", sub(ncy, c_i32(1)), add(v("cy0", "i32"), c_i32(1)))),
            let("zlo", call("max", c_i32(0), sub(v("cz0", "i32"), c_i32(1)))),
            let("zhi", call("min", sub(ncz, c_i32(1)), add(v("cz0", "i32"), c_i32(1)))),
            decl(
                "acc",
                "i32",
                load("d_counts_or_row_ptr", i, "i32") if fill else c_i32(0),
            ),
            let("lane_mask_lt", sub(shl(c_u32(1), cast(lane, "u32")), c_u32(1))),
            for_(
                "cz",
                v("zlo", "i32"),
                add(v("zhi", "i32"), c_i32(1)),
                [
                    for_(
                        "cy",
                        v("ylo", "i32"),
                        add(v("yhi", "i32"), c_i32(1)),
                        [
                            let("base", mul(add(mul(cz, ncy), cy), ncx)),
                            let(
                                "beg",
                                load(
                                    "d_cell_start",
                                    add(v("base", "i32"), v("xlo", "i32")),
                                    "i32",
                                ),
                            ),
                            let(
                                "end",
                                load(
                                    "d_cell_start",
                                    add(
                                        add(v("base", "i32"), v("xhi", "i32")), c_i32(1)
                                    ),
                                    "i32",
                                ),
                            ),
                            for_(
                                "k0",
                                v("beg", "i32"),
                                v("end", "i32"),
                                [
                                    let("k", add(k0, lane)),
                                    decl("j", "i32", c_i32(-1)),
                                    decl("hit", "bool", c_bool(False)),
                                    if_(
                                        lt(k, v("end", "i32")),
                                        [
                                            let(
                                                "px",
                                                load(
                                                    "d_cell_x4",
                                                    add(k4, c_i32(0)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                            ),
                                            let(
                                                "py",
                                                load(
                                                    "d_cell_x4",
                                                    add(k4, c_i32(1)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                            ),
                                            let(
                                                "pz",
                                                load(
                                                    "d_cell_x4",
                                                    add(k4, c_i32(2)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                            ),
                                            let(
                                                "pw",
                                                load(
                                                    "d_cell_x4",
                                                    add(k4, c_i32(3)),
                                                    "f32",
                                                    ldg=True,
                                                ),
                                            ),
                                            set_("j", bitcast(v("pw", "f32"), "i32")),
                                            let(
                                                "dx",
                                                sub(v("px", "f32"), v("xi", "f32")),
                                            ),
                                            let(
                                                "dy",
                                                sub(v("py", "f32"), v("yi", "f32")),
                                            ),
                                            let(
                                                "dz",
                                                sub(v("pz", "f32"), v("zi", "f32")),
                                            ),
                                            set_(
                                                "hit",
                                                land(
                                                    ne(v("j", "i32"), i),
                                                    lt(
                                                        fma(
                                                            dx,
                                                            dx,
                                                            fma(dy, dy, mul(dz, dz)),
                                                        ),
                                                        v("r_list_sq_f", "f32"),
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                    *step_ballot,
                                ],
                                step=c_i32(32),
                            ),
                        ],
                    )
                ],
            ),
            *epilogue,
        ),
        launch_bounds=(warps_per_blk * 32,),
        workgroup_size=(warps_per_blk * 32, 1, 1),
        doc="Warp-per-atom coalesced 3D cell-list CSR neighbor list counter/filler.",
    )


def _k_update_ghosts_and_zero_f() -> KernelFunc:
    a = v("a", "i32")
    a3 = mul(c_i32(3), a)
    g_idx = v("g_idx", "i32")
    g4 = mul(c_i32(4), g_idx)
    owner = v("owner", "i32")
    o3 = mul(c_i32(3), owner)
    sx, sy, sz = v("sx", "f64"), v("sy", "f64"), v("sz", "f64")
    lx, ly, lz = v("lx", "f64"), v("ly", "f64"), v("lz", "f64")
    xy, xz, yz = v("xy", "f64"), v("xz", "f64"), v("yz", "f64")
    return KernelFunc(
        name="update_ghosts_and_zero_f",
        params=(
            sp("nlocal", "i32"),
            sp("nall", "i32"),
            sp("c_lx", "f64"),
            sp("c_ly", "f64"),
            sp("c_lz", "f64"),
            sp("c_xy", "f64"),
            sp("c_xz", "f64"),
            sp("c_yz", "f64"),
            buf_ro("d_ghost_owner", "i32"),
            buf_ro("d_ghost_shift", "i32"),
            buf_rw("d_x", "f64"),
            buf_rw("d_f", "f64"),
            buf_ro("d_cell_h6", "f64"),
        ),
        body=(
            let("a", gid()),
            if_(ge(a, v("nall", "i32")), [ret()]),
            store("d_f", add(a3, c_i32(0)), c_f64(0.0)),
            store("d_f", add(a3, c_i32(1)), c_f64(0.0)),
            store("d_f", add(a3, c_i32(2)), c_f64(0.0)),
            if_(
                ge(a, v("nlocal", "i32")),
                [
                    decl("lx", "f64", v("c_lx", "f64")),
                    decl("ly", "f64", v("c_ly", "f64")),
                    decl("lz", "f64", v("c_lz", "f64")),
                    decl("xy", "f64", v("c_xy", "f64")),
                    decl("xz", "f64", v("c_xz", "f64")),
                    decl("yz", "f64", v("c_yz", "f64")),
                    if_(
                        is_not_null("d_cell_h6"),
                        [
                            set_("lx", load("d_cell_h6", c_i32(0), "f64")),
                            set_("ly", load("d_cell_h6", c_i32(1), "f64")),
                            set_("lz", load("d_cell_h6", c_i32(2), "f64")),
                            set_("xy", load("d_cell_h6", c_i32(3), "f64")),
                            set_("xz", load("d_cell_h6", c_i32(4), "f64")),
                            set_("yz", load("d_cell_h6", c_i32(5), "f64")),
                        ],
                    ),
                    let("g_idx", sub(a, v("nlocal", "i32"))),
                    let("owner", load("d_ghost_owner", g_idx, "i32")),
                    let(
                        "sx",
                        cast(load("d_ghost_shift", add(g4, c_i32(0)), "i32"), "f64"),
                    ),
                    let(
                        "sy",
                        cast(load("d_ghost_shift", add(g4, c_i32(1)), "i32"), "f64"),
                    ),
                    let(
                        "sz",
                        cast(load("d_ghost_shift", add(g4, c_i32(2)), "i32"), "f64"),
                    ),
                    store(
                        "d_x",
                        add(a3, c_i32(0)),
                        add(
                            load("d_x", add(o3, c_i32(0)), "f64"),
                            add(add(mul(lx, sx), mul(xy, sy)), mul(xz, sz)),
                        ),
                    ),
                    store(
                        "d_x",
                        add(a3, c_i32(1)),
                        add(
                            load("d_x", add(o3, c_i32(1)), "f64"),
                            add(mul(ly, sy), mul(yz, sz)),
                        ),
                    ),
                    store(
                        "d_x",
                        add(a3, c_i32(2)),
                        add(load("d_x", add(o3, c_i32(2)), "f64"), mul(lz, sz)),
                    ),
                ],
            ),
        ),
        doc="Fused ghost coordinate update (with optional device cell override) and force zeroing.",
    )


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
