"""Auxiliary MD GPU kernels lowered through ``generative_compiler.low_ir``.

Replaces all 10 auxiliary ``__global__`` kernels in ``src/engine/gmd_kernels.cuh``
(11 kernel specializations total) with verified, hardware-agnostic ``low_ir``
ASTs compiled to CUDA, AMD ROCm HIP, Apple Metal, CPU C++17, and WGSL:

- ``compute_csvr_alpha``
- ``nemd_langevin_bath``
- ``nemd_bin_profile``
- ``cv_harmonic_bias``
- ``dprc_unwrap_centers``
- ``dprc_select_halo``
- ``dprc_halo_csr_count`` / ``dprc_halo_csr_fill``
- ``qmmm_unwrap_qm_and_links``
- ``qmmm_select_mm_halo``
- ``qmmm_project_links_and_scatter_qm``
"""

from __future__ import annotations

from generative_compiler.low_ir.ir import (
    Expr,
    KernelFunc,
    LowIrModule,
    SharedBuffer,
    Stmt,
)

from generativemd._codegen.low_ir_helpers import (
    abs_,
    add,
    atomic_add,
    atomic_op,
    bdim,
    bid,
    bit_and,
    bit_xor,
    brk,
    buf_ro,
    buf_rw,
    c_bool,
    c_f32,
    c_f64,
    c_i32,
    c_i64,
    c_u8,
    c_u64,
    call,
    cast,
    cell_full_params,
    decl,
    div,
    emit_mic_delta,
    emit_splitmix64_u01,
    eq,
    fma,
    for_,
    ge,
    gid,
    gt,
    if_,
    is_not_null,
    le,
    let,
    lnot,
    load,
    lor,
    lt,
    mul,
    ne,
    neg,
    ret,
    sel,
    set_,
    shfl_down,
    shr,
    sload,
    sp,
    sstore,
    store,
    sub,
    sync,
    tid,
    v,
    while_,
)

_K_MVV2E = 1.0364269656262174e-4
_TWO_PI_F64 = 6.28318530717958647692
_TWO_PI_F32 = 6.28318530717958647692


def _emit_csvr_next_u01(state_var: str, out_var: str, pfx: str) -> list[Stmt]:
    return [
        set_(state_var, c_u64(0x9E3779B97F4A7C15), "+="),
        *emit_splitmix64_u01(v(state_var, "u64"), out_var, pfx),
    ]


def _emit_csvr_next_norm(state_var: str, out_var: str, pfx: str) -> list[Stmt]:
    ua, ub = f"{pfx}_ua", f"{pfx}_ub"
    a_f, b_f = f"{pfx}_af", f"{pfx}_bf"
    return [
        *_emit_csvr_next_u01(state_var, ua, f"{pfx}_1"),
        *_emit_csvr_next_u01(state_var, ub, f"{pfx}_2"),
        let(a_f, call("max", cast(v(ua, "f64"), "f32"), c_f32(1e-30))),
        let(b_f, cast(v(ub, "f64"), "f32")),
        let(
            out_var,
            cast(
                mul(
                    call("sqrt", mul(c_f32(-2.0), call("log", v(a_f, "f32")))),
                    call("cos", mul(c_f32(_TWO_PI_F32), v(b_f, "f32"))),
                ),
                "f64",
            ),
        ),
    ]


def _k_compute_csvr_alpha() -> KernelFunc:
    st = v("st", "u64")
    ke = v("ke", "f64")
    ndof = v("ndof", "i64")
    c_val = v("c_val", "f64")
    r1 = v("r1", "f64")
    r_sum_sq = v("r_sum_sq", "f64")
    shape = v("shape", "f32")
    d_mt = v("d_mt", "f32")
    c_mt = v("c_mt", "f32")
    x = v("mt_x", "f32")
    v_base = v("mt_vb", "f32")
    v3 = v("mt_v", "f32")
    u = v("mt_u", "f32")
    x2 = v("mt_x2", "f32")
    factor = v("factor", "f64")
    ke_new_ratio = v("ke_new_ratio", "f64")

    mt_loop = for_(
        "mt_iter",
        c_i32(0),
        c_i32(64),
        [
            *_emit_csvr_next_norm("rng_st", "mt_xd", "mt_n"),
            let("mt_x", cast(v("mt_xd", "f64"), "f32")),
            let("mt_vb", fma(c_mt, x, c_f32(1.0))),
            if_(
                gt(v_base, c_f32(0.0)),
                [
                    let("mt_v", mul(mul(v_base, v_base), v_base)),
                    *_emit_csvr_next_u01("rng_st", "mt_ud", "mt_u0"),
                    let("mt_u", cast(v("mt_ud", "f64"), "f32")),
                    let("mt_x2", mul(x, x)),
                    if_(
                        lor(
                            lt(u, sub(c_f32(1.0), mul(mul(c_f32(0.0331), x2), x2))),
                            lt(
                                call("log", call("max", u, c_f32(1e-30))),
                                add(
                                    mul(c_f32(0.5), x2),
                                    mul(
                                        d_mt, add(sub(c_f32(1.0), v3), call("log", v3))
                                    ),
                                ),
                            ),
                        ),
                        [
                            set_("g_sample", mul(d_mt, v3)),
                            brk(),
                        ],
                    ),
                ],
            ),
        ],
    )

    return KernelFunc(
        name="compute_csvr_alpha",
        params=(
            buf_ro("d_ke", "f64"),
            sp("ke_target", "f64"),
            sp("ndof", "i64"),
            sp("dt_over_tau", "f64"),
            sp("seed", "u64"),
            buf_rw("d_rng_step", "u64"),
            buf_rw("d_alpha_out", "f64"),
        ),
        body=(
            if_(lor(ne(tid(), c_i32(0)), ne(bid(), c_i32(0))), [ret()]),
            let("st", load("d_rng_step", c_i32(0), "u64")),
            store("d_rng_step", c_i32(0), add(st, c_u64(1))),
            let("ke", load("d_ke", c_i32(0), "f64")),
            if_(
                lor(le(ke, c_f64(0.0)), le(v("dt_over_tau", "f64"), c_f64(0.0))),
                [store("d_alpha_out", c_i32(0), c_f64(1.0)), ret()],
            ),
            decl(
                "rng_st",
                "u64",
                bit_xor(
                    bit_xor(v("seed", "u64"), mul(st, c_u64(0x517CC1B727220A95))),
                    c_u64(0x9E3779B97F4A7C15),
                ),
            ),
            let(
                "c_val",
                cast(call("exp", cast(neg(v("dt_over_tau", "f64")), "f32")), "f64"),
            ),
            *_emit_csvr_next_norm("rng_st", "r1", "n1"),
            decl("r_sum_sq", "f64", c_f64(0.0)),
            if_(
                eq(ndof, c_i64(2)),
                [
                    *_emit_csvr_next_norm("rng_st", "z2", "n2"),
                    set_("r_sum_sq", mul(v("z2", "f64"), v("z2", "f64"))),
                ],
                [
                    if_(
                        gt(ndof, c_i64(2)),
                        [
                            let(
                                "shape",
                                mul(c_f32(0.5), cast(sub(ndof, c_i64(1)), "f32")),
                            ),
                            let("d_mt", sub(shape, c_f32(1.0 / 3.0))),
                            let("c_mt", call("rsqrt", mul(c_f32(9.0), d_mt))),
                            decl("g_sample", "f32", shape),
                            mt_loop,
                            set_(
                                "r_sum_sq",
                                mul(c_f64(2.0), cast(v("g_sample", "f32"), "f64")),
                            ),
                        ],
                    )
                ],
            ),
            let(
                "factor",
                div(
                    mul(sub(c_f64(1.0), c_val), v("ke_target", "f64")),
                    mul(cast(ndof, "f64"), ke),
                ),
            ),
            let(
                "ke_new_ratio",
                add(
                    add(c_val, mul(factor, add(mul(r1, r1), r_sum_sq))),
                    mul(
                        mul(c_f64(2.0), r1),
                        cast(call("sqrt", cast(mul(c_val, factor), "f32")), "f64"),
                    ),
                ),
            ),
            store(
                "d_alpha_out",
                c_i32(0),
                call("sqrt", call("max", ke_new_ratio, c_f64(1e-12))),
            ),
        ),
        workgroup_size=(1, 1, 1),
        doc="Bussi-Donadio-Parrinello CSVR canonical velocity scaling factor via Marsaglia-Tsang.",
    )


def _k_nemd_langevin_bath() -> KernelFunc:
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    u = v("u", "f64")
    role = v("role", "i32")
    bw = v("bath_w", "f64")
    fw = v("fix_w", "f64")

    classify_stmts: list[Stmt] = [
        decl(
            "u",
            "f64",
            div(
                sub(load("d_x", add(i3, v("axis", "i32")), "f64"), v("lo_ax", "f64")),
                v("box_ax", "f64"),
            ),
        ),
        set_("u", call("floor", u), "-="),
        if_(ge(u, c_f64(1.0)), [set_("u", c_f64(1.0), "-=")]),
        if_(
            eq(v("geometry", "i32"), c_i32(1)),
            [
                if_(
                    lor(lt(u, fw), ge(u, sub(c_f64(1.0), fw))),
                    [set_("role", c_i32(3))],
                    [
                        if_(
                            lt(u, add(fw, bw)),
                            [set_("role", c_i32(1))],
                            [
                                if_(
                                    ge(u, sub(sub(c_f64(1.0), fw), bw)),
                                    [set_("role", c_i32(2))],
                                    [set_("role", c_i32(0))],
                                )
                            ],
                        )
                    ],
                )
            ],
            [
                if_(
                    lt(abs_(sub(u, c_f64(0.25))), mul(c_f64(0.5), bw)),
                    [set_("role", c_i32(1))],
                    [
                        if_(
                            lt(abs_(sub(u, c_f64(0.75))), mul(c_f64(0.5), bw)),
                            [set_("role", c_i32(2))],
                            [set_("role", c_i32(0))],
                        )
                    ],
                )
            ],
        ),
    ]

    vx0, vy0, vz0 = v("vx0", "f64"), v("vy0", "f64"), v("vz0", "f64")
    vx1, vy1, vz1 = v("vx1", "f64"), v("vy1", "f64"), v("vz1", "f64")
    m = v("m", "f64")
    base = v("rng_base", "u64")
    r1, r2 = v("r1", "f64"), v("r2", "f64")
    sig = v("sigma", "f64")
    bath_update: list[Stmt] = [
        let("vx0", load("d_v", add(i3, c_i32(0)), "f64")),
        let("vy0", load("d_v", add(i3, c_i32(1)), "f64")),
        let("vz0", load("d_v", add(i3, c_i32(2)), "f64")),
        let("m", load("d_mass", i, "f64")),
        let(
            "ke0",
            mul(
                mul(c_f64(0.5 * _K_MVV2E), m),
                add(add(mul(vx0, vx0), mul(vy0, vy0)), mul(vz0, vz0)),
            ),
        ),
        let(
            "rng_base",
            bit_xor(
                v("step_seed", "u64"), mul(cast(i, "u64"), c_u64(0x9E3779B97F4A7C15))
            ),
        ),
        *emit_splitmix64_u01(add(base, c_u64(1)), "u1", "sm1"),
        *emit_splitmix64_u01(add(base, c_u64(2)), "u2", "sm2"),
        *emit_splitmix64_u01(add(base, c_u64(3)), "u3", "sm3"),
        *emit_splitmix64_u01(add(base, c_u64(4)), "u4", "sm4"),
        let("r1", call("sqrt", mul(c_f64(-2.0), call("log", v("u1", "f64"))))),
        let("r2", call("sqrt", mul(c_f64(-2.0), call("log", v("u3", "f64"))))),
        let("g0", mul(r1, call("cos", mul(c_f64(_TWO_PI_F64), v("u2", "f64"))))),
        let("g1", mul(r1, call("sin", mul(c_f64(_TWO_PI_F64), v("u2", "f64"))))),
        let("g2", mul(r2, call("cos", mul(c_f64(_TWO_PI_F64), v("u4", "f64"))))),
        let(
            "sigma",
            mul(
                sel(eq(role, c_i32(1)), v("c2_hot", "f64"), v("c2_cold", "f64")),
                call("sqrt", load("d_inv_mass", i, "f64")),
            ),
        ),
        let("vx1", add(mul(v("c1", "f64"), vx0), mul(sig, v("g0", "f64")))),
        let("vy1", add(mul(v("c1", "f64"), vy0), mul(sig, v("g1", "f64")))),
        let("vz1", add(mul(v("c1", "f64"), vz0), mul(sig, v("g2", "f64")))),
        store("d_v", add(i3, c_i32(0)), vx1),
        store("d_v", add(i3, c_i32(1)), vy1),
        store("d_v", add(i3, c_i32(2)), vz1),
        let(
            "ke1",
            mul(
                mul(c_f64(0.5 * _K_MVV2E), m),
                add(add(mul(vx1, vx1), mul(vy1, vy1)), mul(vz1, vz1)),
            ),
        ),
        if_(
            eq(role, c_i32(1)),
            [set_("de_hot", sub(v("ke1", "f64"), v("ke0", "f64")))],
            [set_("de_cold", sub(v("ke1", "f64"), v("ke0", "f64")))],
        ),
    ]

    reduce_stmts: list[Stmt] = [
        decl("sh_h", "f64", c_f64(0.0)),
        decl("sh_c", "f64", c_f64(0.0)),
    ]
    for off in (16, 8, 4, 2, 1):
        reduce_stmts.extend(
            [
                shfl_down("sh_h", v("de_hot", "f64"), c_i32(off), width=32, dt="f64"),
                set_("de_hot", v("sh_h", "f64"), "+="),
                shfl_down("sh_c", v("de_cold", "f64"), c_i32(off), width=32, dt="f64"),
                set_("de_cold", v("sh_c", "f64"), "+="),
            ]
        )

    return KernelFunc(
        name="nemd_langevin_bath",
        params=(
            sp("nlocal", "i32"),
            sp("axis", "i32"),
            sp("dynamic_slabs", "i32"),
            sp("geometry", "i32"),
            sp("lo_ax", "f64"),
            sp("box_ax", "f64"),
            sp("bath_w", "f64"),
            sp("fix_w", "f64"),
            sp("step_seed", "u64"),
            sp("c1", "f64"),
            sp("c2_hot", "f64"),
            sp("c2_cold", "f64"),
            buf_ro("d_static_role", "i32"),
            buf_ro("d_x", "f64"),
            buf_ro("d_mass", "f64"),
            buf_ro("d_inv_mass", "f64"),
            buf_rw("d_v", "f64"),
            buf_rw("d_work2", "f64"),
        ),
        body=(
            let("i", gid()),
            decl("de_hot", "f64", c_f64(0.0)),
            decl("de_cold", "f64", c_f64(0.0)),
            if_(
                lt(i, v("nlocal", "i32")),
                [
                    decl("role", "i32", c_i32(0)),
                    if_(
                        ne(v("dynamic_slabs", "i32"), c_i32(0)),
                        classify_stmts,
                        [set_("role", load("d_static_role", i, "i32"))],
                    ),
                    if_(
                        eq(role, c_i32(3)),
                        [
                            store("d_v", add(i3, c_i32(0)), c_f64(0.0)),
                            store("d_v", add(i3, c_i32(1)), c_f64(0.0)),
                            store("d_v", add(i3, c_i32(2)), c_f64(0.0)),
                        ],
                        [
                            if_(
                                lor(eq(role, c_i32(1)), eq(role, c_i32(2))), bath_update
                            ),
                        ],
                    ),
                ],
            ),
            *reduce_stmts,
            if_(
                eq(bit_and(tid(), c_i32(31)), c_i32(0)),
                [
                    if_(
                        ne(v("de_hot", "f64"), c_f64(0.0)),
                        [atomic_add("d_work2", c_i32(0), v("de_hot", "f64"))],
                    ),
                    if_(
                        ne(v("de_cold", "f64"), c_f64(0.0)),
                        [atomic_add("d_work2", c_i32(1), v("de_cold", "f64"))],
                    ),
                ],
            ),
        ),
        doc="Regional hot/cold Langevin thermostat for NEMD with exact per-step KE accounting.",
    )


def _k_nemd_bin_profile() -> KernelFunc:
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    u = v("u", "f64")
    b = v("b", "i32")
    vx, vy, vz = v("vx", "f64"), v("vy", "f64"), v("vz", "f64")
    return KernelFunc(
        name="nemd_bin_profile",
        params=(
            sp("nlocal", "i32"),
            sp("axis", "i32"),
            sp("n_bins", "i32"),
            sp("use_ref_pos", "i32"),
            sp("lo_ax", "f64"),
            sp("box_ax", "f64"),
            buf_ro("d_static_role", "i32"),
            buf_ro("d_pos_for_bin", "f64"),
            buf_ro("d_mass", "f64"),
            buf_ro("d_v", "f64"),
            buf_rw("d_bin_ke_sum", "f64"),
            buf_rw("d_bin_atom_sum", "f64"),
        ),
        body=(
            let("i", gid()),
            if_(ge(i, v("nlocal", "i32")), [ret()]),
            if_(
                is_not_null("d_static_role"),
                [if_(eq(load("d_static_role", i, "i32"), c_i32(3)), [ret()])],
            ),
            decl(
                "u",
                "f64",
                div(
                    sub(
                        load("d_pos_for_bin", add(i3, v("axis", "i32")), "f64"),
                        v("lo_ax", "f64"),
                    ),
                    v("box_ax", "f64"),
                ),
            ),
            if_(
                eq(v("use_ref_pos", "i32"), c_i32(0)),
                [
                    set_("u", call("floor", u), "-="),
                    if_(ge(u, c_f64(1.0)), [set_("u", c_f64(1.0), "-=")]),
                ],
            ),
            let(
                "b",
                call(
                    "max",
                    c_i32(0),
                    call(
                        "min",
                        sub(v("n_bins", "i32"), c_i32(1)),
                        cast(
                            call("floor", mul(u, cast(v("n_bins", "i32"), "f64"))),
                            "i32",
                        ),
                    ),
                ),
            ),
            let("vx", load("d_v", add(i3, c_i32(0)), "f64")),
            let("vy", load("d_v", add(i3, c_i32(1)), "f64")),
            let("vz", load("d_v", add(i3, c_i32(2)), "f64")),
            let(
                "ke",
                mul(
                    mul(c_f64(0.5 * _K_MVV2E), load("d_mass", i, "f64")),
                    add(add(mul(vx, vx), mul(vy, vy)), mul(vz, vz)),
                ),
            ),
            atomic_add("d_bin_ke_sum", b, v("ke", "f64")),
            atomic_add("d_bin_atom_sum", b, c_f64(1.0)),
        ),
        doc="Accumulate spatial slab kinetic energy and active atom counts for NEMD profiles.",
    )


def _k_cv_harmonic_bias() -> KernelFunc:
    a0, a1, a2, a3 = v("a0", "i32"), v("a1", "i32"), v("a2", "i32"), v("a3", "i32")

    def x_a(atom: Expr, c: int) -> Expr:
        return load("d_x", add(mul(c_i32(3), atom), c_i32(c)), "f64")

    def f_add(atom: Expr, c: int, dv: Expr) -> Stmt:
        return store(
            "d_f",
            add(mul(c_i32(3), atom), c_i32(c)),
            add(load("d_f", add(mul(c_i32(3), atom), c_i32(c)), "f64"), dv),
        )

    # Kind 0: pair distance
    dx, dy, dz = v("d_dx", "f64"), v("d_dy", "f64"), v("d_dz", "f64")
    kind0: list[Stmt] = [
        decl("d_dx", "f64", c_f64(0.0)),
        decl("d_dy", "f64", c_f64(0.0)),
        decl("d_dz", "f64", c_f64(0.0)),
        *emit_mic_delta(
            x_a(a0, 0),
            x_a(a0, 1),
            x_a(a0, 2),
            x_a(a1, 0),
            x_a(a1, 1),
            x_a(a1, 2),
            "d_dx",
            "d_dy",
            "d_dz",
            "cv0",
        ),
        set_(
            "xi",
            call(
                "sqrt",
                call(
                    "max", add(add(mul(dx, dx), mul(dy, dy)), mul(dz, dz)), c_f64(1e-30)
                ),
            ),
        ),
        set_("dxi", sub(v("xi", "f64"), v("target_now", "f64"))),
        let(
            "f_over_r",
            div(mul(neg(v("k_spring", "f64")), v("dxi", "f64")), v("xi", "f64")),
        ),
        let("fjx", mul(v("f_over_r", "f64"), dx)),
        let("fjy", mul(v("f_over_r", "f64"), dy)),
        let("fjz", mul(v("f_over_r", "f64"), dz)),
        f_add(a0, 0, neg(v("fjx", "f64"))),
        f_add(a0, 1, neg(v("fjy", "f64"))),
        f_add(a0, 2, neg(v("fjz", "f64"))),
        f_add(a1, 0, v("fjx", "f64")),
        f_add(a1, 1, v("fjy", "f64")),
        f_add(a1, 2, v("fjz", "f64")),
    ]

    # Kind 1: bond angle
    ux, uy, uz = v("ux", "f64"), v("uy", "f64"), v("uz", "f64")
    wx, wy, wz = v("wx", "f64"), v("wy", "f64"), v("wz", "f64")
    ir_u, ir_w, c_ang, pre = (
        v("inv_ru", "f64"),
        v("inv_rw", "f64"),
        v("c_ang", "f64"),
        v("pre", "f64"),
    )
    fix, fiy, fiz = v("fix", "f64"), v("fiy", "f64"), v("fiz", "f64")
    fkx, fky, fkz = v("fkx", "f64"), v("fky", "f64"), v("fkz", "f64")
    kind1: list[Stmt] = [
        decl("ux", "f64", c_f64(0.0)),
        decl("uy", "f64", c_f64(0.0)),
        decl("uz", "f64", c_f64(0.0)),
        decl("wx", "f64", c_f64(0.0)),
        decl("wy", "f64", c_f64(0.0)),
        decl("wz", "f64", c_f64(0.0)),
        *emit_mic_delta(
            x_a(a1, 0),
            x_a(a1, 1),
            x_a(a1, 2),
            x_a(a0, 0),
            x_a(a0, 1),
            x_a(a0, 2),
            "ux",
            "uy",
            "uz",
            "cv1a",
        ),
        *emit_mic_delta(
            x_a(a1, 0),
            x_a(a1, 1),
            x_a(a1, 2),
            x_a(a2, 0),
            x_a(a2, 1),
            x_a(a2, 2),
            "wx",
            "wy",
            "wz",
            "cv1b",
        ),
        let(
            "inv_ru",
            div(
                c_f64(1.0),
                call(
                    "sqrt",
                    call(
                        "max",
                        add(add(mul(ux, ux), mul(uy, uy)), mul(uz, uz)),
                        c_f64(1e-30),
                    ),
                ),
            ),
        ),
        let(
            "inv_rw",
            div(
                c_f64(1.0),
                call(
                    "sqrt",
                    call(
                        "max",
                        add(add(mul(wx, wx), mul(wy, wy)), mul(wz, wz)),
                        c_f64(1e-30),
                    ),
                ),
            ),
        ),
        let(
            "c_ang",
            call(
                "min",
                c_f64(1.0),
                call(
                    "max",
                    c_f64(-1.0),
                    mul(
                        mul(add(add(mul(ux, wx), mul(uy, wy)), mul(uz, wz)), ir_u), ir_w
                    ),
                ),
            ),
        ),
        set_("xi", call("acos", c_ang)),
        set_("dxi", sub(v("xi", "f64"), v("target_now", "f64"))),
        let(
            "sin_t",
            call(
                "max",
                call(
                    "sqrt", call("max", c_f64(0.0), sub(c_f64(1.0), mul(c_ang, c_ang)))
                ),
                c_f64(1e-12),
            ),
        ),
        let("pre", div(mul(v("k_spring", "f64"), v("dxi", "f64")), v("sin_t", "f64"))),
        let("fix", mul(mul(pre, ir_u), sub(mul(wx, ir_w), mul(mul(c_ang, ux), ir_u)))),
        let("fiy", mul(mul(pre, ir_u), sub(mul(wy, ir_w), mul(mul(c_ang, uy), ir_u)))),
        let("fiz", mul(mul(pre, ir_u), sub(mul(wz, ir_w), mul(mul(c_ang, uz), ir_u)))),
        let("fkx", mul(mul(pre, ir_w), sub(mul(ux, ir_u), mul(mul(c_ang, wx), ir_w)))),
        let("fky", mul(mul(pre, ir_w), sub(mul(uy, ir_u), mul(mul(c_ang, wy), ir_w)))),
        let("fkz", mul(mul(pre, ir_w), sub(mul(uz, ir_u), mul(mul(c_ang, wz), ir_w)))),
        f_add(a0, 0, fix),
        f_add(a0, 1, fiy),
        f_add(a0, 2, fiz),
        f_add(a2, 0, fkx),
        f_add(a2, 1, fky),
        f_add(a2, 2, fkz),
        f_add(a1, 0, neg(add(fix, fkx))),
        f_add(a1, 1, neg(add(fiy, fky))),
        f_add(a1, 2, neg(add(fiz, fkz))),
    ]

    # Kind 2: torsion angle
    b1x, b1y, b1z = v("b1x", "f64"), v("b1y", "f64"), v("b1z", "f64")
    b2x, b2y, b2z = v("b2x", "f64"), v("b2y", "f64"), v("b2z", "f64")
    b3x, b3y, b3z = v("b3x", "f64"), v("b3y", "f64"), v("b3z", "f64")
    mx, my, mz = v("mx", "f64"), v("my", "f64"), v("mz", "f64")
    nx, ny, nz = v("nx", "f64"), v("ny", "f64"), v("nz", "f64")
    b2n, ib2sq = v("b2_norm", "f64"), v("inv_b2_sq", "f64")
    gix, giy, giz = v("gix", "f64"), v("giy", "f64"), v("giz", "f64")
    gjx, gjy, gjz = v("gjx", "f64"), v("gjy", "f64"), v("gjz", "f64")
    gkx, gky, gkz = v("gkx", "f64"), v("gky", "f64"), v("gkz", "f64")
    glx, gly, glz = v("glx", "f64"), v("gly", "f64"), v("glz", "f64")
    ndp = v("neg_dedphi", "f64")
    kind2: list[Stmt] = [
        decl("b1x", "f64", c_f64(0.0)),
        decl("b1y", "f64", c_f64(0.0)),
        decl("b1z", "f64", c_f64(0.0)),
        decl("b2x", "f64", c_f64(0.0)),
        decl("b2y", "f64", c_f64(0.0)),
        decl("b2z", "f64", c_f64(0.0)),
        decl("b3x", "f64", c_f64(0.0)),
        decl("b3y", "f64", c_f64(0.0)),
        decl("b3z", "f64", c_f64(0.0)),
        *emit_mic_delta(
            x_a(a0, 0),
            x_a(a0, 1),
            x_a(a0, 2),
            x_a(a1, 0),
            x_a(a1, 1),
            x_a(a1, 2),
            "b1x",
            "b1y",
            "b1z",
            "cv2a",
        ),
        *emit_mic_delta(
            x_a(a1, 0),
            x_a(a1, 1),
            x_a(a1, 2),
            x_a(a2, 0),
            x_a(a2, 1),
            x_a(a2, 2),
            "b2x",
            "b2y",
            "b2z",
            "cv2b",
        ),
        *emit_mic_delta(
            x_a(a2, 0),
            x_a(a2, 1),
            x_a(a2, 2),
            x_a(a3, 0),
            x_a(a3, 1),
            x_a(a3, 2),
            "b3x",
            "b3y",
            "b3z",
            "cv2c",
        ),
        let("mx", sub(mul(b1y, b2z), mul(b1z, b2y))),
        let("my", sub(mul(b1z, b2x), mul(b1x, b2z))),
        let("mz", sub(mul(b1x, b2y), mul(b1y, b2x))),
        let("nx", sub(mul(b2y, b3z), mul(b2z, b3y))),
        let("ny", sub(mul(b2z, b3x), mul(b2x, b3z))),
        let("nz", sub(mul(b2x, b3y), mul(b2y, b3x))),
        let(
            "b2_sq",
            call(
                "max",
                add(add(mul(b2x, b2x), mul(b2y, b2y)), mul(b2z, b2z)),
                c_f64(1e-30),
            ),
        ),
        let("b2_norm", call("sqrt", v("b2_sq", "f64"))),
        let("inv_b2_sq", div(c_f64(1.0), v("b2_sq", "f64"))),
        let(
            "m_sq",
            call("max", add(add(mul(mx, mx), mul(my, my)), mul(mz, mz)), c_f64(1e-30)),
        ),
        let(
            "n_sq",
            call("max", add(add(mul(nx, nx), mul(ny, ny)), mul(nz, nz)), c_f64(1e-30)),
        ),
        set_(
            "xi",
            call(
                "atan2",
                mul(b2n, add(add(mul(b1x, nx), mul(b1y, ny)), mul(b1z, nz))),
                add(add(mul(mx, nx), mul(my, ny)), mul(mz, nz)),
            ),
        ),
        let("raw_d", sub(v("xi", "f64"), v("target_now", "f64"))),
        set_(
            "dxi",
            call(
                "atan2", call("sin", v("raw_d", "f64")), call("cos", v("raw_d", "f64"))
            ),
        ),
        let("neg_dedphi", mul(neg(v("k_spring", "f64")), v("dxi", "f64"))),
        let("sm", div(neg(b2n), v("m_sq", "f64"))),
        let("sn", div(b2n, v("n_sq", "f64"))),
        let("gix", mul(v("sm", "f64"), mx)),
        let("giy", mul(v("sm", "f64"), my)),
        let("giz", mul(v("sm", "f64"), mz)),
        let("glx", mul(v("sn", "f64"), nx)),
        let("gly", mul(v("sn", "f64"), ny)),
        let("glz", mul(v("sn", "f64"), nz)),
        let("c12", mul(add(add(mul(b1x, b2x), mul(b1y, b2y)), mul(b1z, b2z)), ib2sq)),
        let("c32", mul(add(add(mul(b3x, b2x), mul(b3y, b2y)), mul(b3z, b2z)), ib2sq)),
        let(
            "gjx",
            add(
                mul(neg(add(c_f64(1.0), v("c12", "f64"))), gix),
                mul(v("c32", "f64"), glx),
            ),
        ),
        let(
            "gjy",
            add(
                mul(neg(add(c_f64(1.0), v("c12", "f64"))), giy),
                mul(v("c32", "f64"), gly),
            ),
        ),
        let(
            "gjz",
            add(
                mul(neg(add(c_f64(1.0), v("c12", "f64"))), giz),
                mul(v("c32", "f64"), glz),
            ),
        ),
        let("gkx", neg(add(add(gix, gjx), glx))),
        let("gky", neg(add(add(giy, gjy), gly))),
        let("gkz", neg(add(add(giz, gjz), glz))),
        f_add(a0, 0, mul(ndp, gix)),
        f_add(a0, 1, mul(ndp, giy)),
        f_add(a0, 2, mul(ndp, giz)),
        f_add(a1, 0, mul(ndp, gjx)),
        f_add(a1, 1, mul(ndp, gjy)),
        f_add(a1, 2, mul(ndp, gjz)),
        f_add(a2, 0, mul(ndp, gkx)),
        f_add(a2, 1, mul(ndp, gky)),
        f_add(a2, 2, mul(ndp, gkz)),
        f_add(a3, 0, mul(ndp, glx)),
        f_add(a3, 1, mul(ndp, gly)),
        f_add(a3, 2, mul(ndp, glz)),
    ]

    rec = v("record_idx", "i32")
    return KernelFunc(
        name="cv_harmonic_bias",
        params=(
            sp("cv_kind", "i32"),
            sp("a0", "i32"),
            sp("a1", "i32"),
            sp("a2", "i32"),
            sp("a3", "i32"),
            *cell_full_params(),
            sp("k_spring", "f64"),
            sp("target_now", "f64"),
            sp("d_target_step", "f64"),
            sp("record_idx", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_f", "f64"),
            buf_rw("d_cum_work", "f64"),
            buf_rw("d_cv_out", "f64"),
            buf_rw("d_target_out", "f64"),
            buf_rw("d_work_out", "f64"),
        ),
        body=(
            if_(lor(ne(bid(), c_i32(0)), ne(tid(), c_i32(0))), [ret()]),
            decl("xi", "f64", c_f64(0.0)),
            decl("dxi", "f64", c_f64(0.0)),
            if_(
                eq(v("cv_kind", "i32"), c_i32(0)),
                kind0,
                [if_(eq(v("cv_kind", "i32"), c_i32(1)), kind1, kind2)],
            ),
            let(
                "w_now",
                sub(
                    load("d_cum_work", c_i32(0), "f64"),
                    mul(
                        mul(v("k_spring", "f64"), v("dxi", "f64")),
                        v("d_target_step", "f64"),
                    ),
                ),
            ),
            store("d_cum_work", c_i32(0), v("w_now", "f64")),
            if_(
                ge(rec, c_i32(0)),
                [
                    if_(
                        is_not_null("d_cv_out"),
                        [store("d_cv_out", rec, v("xi", "f64"))],
                    ),
                    if_(
                        is_not_null("d_target_out"),
                        [store("d_target_out", rec, v("target_now", "f64"))],
                    ),
                    if_(
                        is_not_null("d_work_out"),
                        [store("d_work_out", rec, v("w_now", "f64"))],
                    ),
                ],
            ),
        ),
        workgroup_size=(1, 1, 1),
        doc="Collective-variable harmonic restraint / Umbrella / Steered-MD bias kernel.",
    )


def _k_dprc_unwrap_centers() -> KernelFunc:
    c = v("c", "i32")
    a0, ai = v("a0", "i32"), v("ai", "i32")
    x0, y0, z0 = v("x0", "f64"), v("y0", "f64"), v("z0", "f64")
    c3 = mul(c_i32(3), c)
    return KernelFunc(
        name="dprc_unwrap_centers",
        params=(
            sp("n_center", "i32"),
            *cell_full_params(),
            buf_ro("d_center_atoms", "i32"),
            buf_ro("d_x", "f64"),
            buf_rw("d_center_x", "f64"),
        ),
        body=(
            let("c", gid()),
            if_(ge(c, v("n_center", "i32")), [ret()]),
            let("a0", load("d_center_atoms", c_i32(0), "i32")),
            let("x0", load("d_x", add(mul(c_i32(3), a0), c_i32(0)), "f64")),
            let("y0", load("d_x", add(mul(c_i32(3), a0), c_i32(1)), "f64")),
            let("z0", load("d_x", add(mul(c_i32(3), a0), c_i32(2)), "f64")),
            if_(
                eq(c, c_i32(0)),
                [
                    store("d_center_x", c_i32(0), x0),
                    store("d_center_x", c_i32(1), y0),
                    store("d_center_x", c_i32(2), z0),
                    ret(),
                ],
            ),
            let("ai", load("d_center_atoms", c, "i32")),
            decl("dx", "f64", c_f64(0.0)),
            decl("dy", "f64", c_f64(0.0)),
            decl("dz", "f64", c_f64(0.0)),
            *emit_mic_delta(
                x0,
                y0,
                z0,
                load("d_x", add(mul(c_i32(3), ai), c_i32(0)), "f64"),
                load("d_x", add(mul(c_i32(3), ai), c_i32(1)), "f64"),
                load("d_x", add(mul(c_i32(3), ai), c_i32(2)), "f64"),
                "dx",
                "dy",
                "dz",
                "du",
            ),
            store("d_center_x", add(c3, c_i32(0)), add(x0, v("dx", "f64"))),
            store("d_center_x", add(c3, c_i32(1)), add(y0, v("dy", "f64"))),
            store("d_center_x", add(c3, c_i32(2)), add(z0, v("dz", "f64"))),
        ),
        doc="Unwrap DPRc center atoms continuously around center[0] via MIC.",
    )


def _k_dprc_select_halo() -> KernelFunc:
    i = v("i", "i32")
    tp = v("tp", "i32")
    x0, y0, z0 = v("x0", "f64"), v("y0", "f64"), v("z0", "f64")
    px, py, pz = v("px", "f64"), v("py", "f64"), v("pz", "f64")
    c = v("c", "i32")
    rx, ry, rz = v("rx", "f64"), v("ry", "f64"), v("rz", "f64")
    slot = v("slot", "i32")
    s3 = mul(c_i32(3), slot)
    return KernelFunc(
        name="dprc_select_halo",
        params=(
            sp("nlocal", "i32"),
            sp("n_center", "i32"),
            sp("env_cut_sq", "f64"),
            *cell_full_params(),
            buf_ro("d_x", "f64"),
            buf_ro("d_center_x", "f64"),
            buf_ro("d_is_center", "u8"),
            buf_ro("d_dprc_types", "i32"),
            buf_rw("d_halo_count", "i32"),
            buf_rw("d_halo_idx", "i32"),
            buf_rw("d_halo_type", "i32"),
            buf_rw("d_halo_x", "f64"),
        ),
        body=(
            let("i", gid()),
            if_(ge(i, v("nlocal", "i32")), [ret()]),
            let("tp", load("d_dprc_types", i, "i32")),
            if_(lt(tp, c_i32(0)), [ret()]),
            let("x0", load("d_center_x", c_i32(0), "f64")),
            let("y0", load("d_center_x", c_i32(1), "f64")),
            let("z0", load("d_center_x", c_i32(2), "f64")),
            decl("dx0", "f64", c_f64(0.0)),
            decl("dy0", "f64", c_f64(0.0)),
            decl("dz0", "f64", c_f64(0.0)),
            *emit_mic_delta(
                x0,
                y0,
                z0,
                load("d_x", add(mul(c_i32(3), i), c_i32(0)), "f64"),
                load("d_x", add(mul(c_i32(3), i), c_i32(1)), "f64"),
                load("d_x", add(mul(c_i32(3), i), c_i32(2)), "f64"),
                "dx0",
                "dy0",
                "dz0",
                "ds",
            ),
            let("px", add(x0, v("dx0", "f64"))),
            let("py", add(y0, v("dy0", "f64"))),
            let("pz", add(z0, v("dz0", "f64"))),
            decl("keep", "bool", ne(load("d_is_center", i, "u8"), c_u8(0))),
            if_(
                lnot(v("keep", "bool")),
                [
                    for_(
                        "c",
                        c_i32(0),
                        v("n_center", "i32"),
                        [
                            let(
                                "rx",
                                sub(
                                    px,
                                    load(
                                        "d_center_x",
                                        add(mul(c_i32(3), c), c_i32(0)),
                                        "f64",
                                    ),
                                ),
                            ),
                            let(
                                "ry",
                                sub(
                                    py,
                                    load(
                                        "d_center_x",
                                        add(mul(c_i32(3), c), c_i32(1)),
                                        "f64",
                                    ),
                                ),
                            ),
                            let(
                                "rz",
                                sub(
                                    pz,
                                    load(
                                        "d_center_x",
                                        add(mul(c_i32(3), c), c_i32(2)),
                                        "f64",
                                    ),
                                ),
                            ),
                            if_(
                                lt(
                                    add(add(mul(rx, rx), mul(ry, ry)), mul(rz, rz)),
                                    v("env_cut_sq", "f64"),
                                ),
                                [set_("keep", c_bool(True)), brk()],
                            ),
                        ],
                    )
                ],
            ),
            if_(lnot(v("keep", "bool")), [ret()]),
            decl("slot", "i32", c_i32(0)),
            atomic_op("add", "d_halo_count", c_i32(0), c_i32(1), dst="slot", dt="i32"),
            store("d_halo_idx", slot, i),
            store("d_halo_type", slot, tp),
            store("d_halo_x", add(s3, c_i32(0)), px),
            store("d_halo_x", add(s3, c_i32(1)), py),
            store("d_halo_x", add(s3, c_i32(2)), pz),
        ),
        doc="Select DPRc center and environment halo atoms unwrapped around center[0].",
    )


def _k_dprc_halo_csr(*, fill: bool) -> KernelFunc:
    i, j = v("i", "i32"), v("j", "i32")
    i3, j3 = mul(c_i32(3), i), mul(c_i32(3), j)
    dx, dy, dz = v("dx", "f64"), v("dy", "f64"), v("dz", "f64")
    hit_body: list[Stmt] = []
    if fill:
        hit_body.append(store("d_col_idx", v("pos", "i32"), j))
    hit_body.append(set_("pos", c_i32(1), "+="))
    tail: list[Stmt] = (
        [] if fill else [store("d_counts_or_row_ptr", i, v("pos", "i32"))]
    )
    return KernelFunc(
        name="dprc_halo_csr_fill" if fill else "dprc_halo_csr_count",
        params=(
            sp("nhalo", "i32"),
            sp("rcut_sq", "f64"),
            buf_ro("d_halo_x", "f64"),
            buf_rw("d_counts_or_row_ptr", "i32"),
            buf_rw("d_col_idx", "i32"),
        ),
        body=(
            let("i", gid()),
            if_(ge(i, v("nhalo", "i32")), [ret()]),
            let("xi", load("d_halo_x", add(i3, c_i32(0)), "f64")),
            let("yi", load("d_halo_x", add(i3, c_i32(1)), "f64")),
            let("zi", load("d_halo_x", add(i3, c_i32(2)), "f64")),
            decl(
                "pos",
                "i32",
                load("d_counts_or_row_ptr", i, "i32") if fill else c_i32(0),
            ),
            for_(
                "j",
                c_i32(0),
                v("nhalo", "i32"),
                [
                    if_(
                        ne(j, i),
                        [
                            let(
                                "dx",
                                sub(
                                    load("d_halo_x", add(j3, c_i32(0)), "f64"),
                                    v("xi", "f64"),
                                ),
                            ),
                            let(
                                "dy",
                                sub(
                                    load("d_halo_x", add(j3, c_i32(1)), "f64"),
                                    v("yi", "f64"),
                                ),
                            ),
                            let(
                                "dz",
                                sub(
                                    load("d_halo_x", add(j3, c_i32(2)), "f64"),
                                    v("zi", "f64"),
                                ),
                            ),
                            if_(
                                lt(
                                    add(add(mul(dx, dx), mul(dy, dy)), mul(dz, dz)),
                                    v("rcut_sq", "f64"),
                                ),
                                hit_body,
                            ),
                        ],
                    )
                ],
            ),
            *tail,
        ),
        workgroup_size=(128, 1, 1),
        doc="Build non-periodic CSR neighbor list over compact unwrapped DPRc halo.",
    )


def _k_qmmm_unwrap_qm_and_links() -> KernelFunc:
    a0 = v("a0", "i32")
    x0, y0, z0 = v("x0", "f64"), v("y0", "f64"), v("z0", "f64")
    i, l_idx = v("i", "i32"), v("l", "i32")
    i3, l3 = mul(c_i32(3), i), mul(c_i32(3), l_idx)
    qi, qs, ms = v("qi", "i32"), v("qs", "i32"), v("ms", "i32")
    dst = v("dst", "i32")
    r_v = v("r_v", "f64")
    alpha = v("alpha", "f64")
    stride = v("stride", "i32")
    return KernelFunc(
        name="qmmm_unwrap_qm_and_links",
        params=(
            sp("n_qm", "i32"),
            sp("n_links", "i32"),
            sp("link_use_scale", "i32"),
            sp("link_distance", "f64"),
            sp("link_scale", "f64"),
            *cell_full_params(),
            buf_ro("d_x", "f64"),
            buf_ro("d_qm_atoms", "i32"),
            buf_ro("d_link_qm_local", "i32"),
            buf_ro("d_link_qm_sys", "i32"),
            buf_ro("d_link_mm_sys", "i32"),
            buf_rw("d_qm_all_x", "f64"),
            buf_rw("d_link_u", "f64"),
            buf_rw("d_link_r", "f64"),
            buf_rw("d_link_alpha", "f64"),
            buf_rw("d_qm_max_rad", "f64"),
        ),
        shared_buffers=(SharedBuffer("sm_max", "f64", 128),),
        body=(
            let("a0", load("d_qm_atoms", c_i32(0), "i32")),
            let("x0", load("d_x", add(mul(c_i32(3), a0), c_i32(0)), "f64")),
            let("y0", load("d_x", add(mul(c_i32(3), a0), c_i32(1)), "f64")),
            let("z0", load("d_x", add(mul(c_i32(3), a0), c_i32(2)), "f64")),
            for_(
                "i",
                tid(),
                v("n_qm", "i32"),
                [
                    if_(
                        eq(i, c_i32(0)),
                        [
                            store("d_qm_all_x", c_i32(0), x0),
                            store("d_qm_all_x", c_i32(1), y0),
                            store("d_qm_all_x", c_i32(2), z0),
                        ],
                        [
                            let("idx", load("d_qm_atoms", i, "i32")),
                            decl("dx", "f64", c_f64(0.0)),
                            decl("dy", "f64", c_f64(0.0)),
                            decl("dz", "f64", c_f64(0.0)),
                            *emit_mic_delta(
                                x0,
                                y0,
                                z0,
                                load(
                                    "d_x",
                                    add(mul(c_i32(3), v("idx", "i32")), c_i32(0)),
                                    "f64",
                                ),
                                load(
                                    "d_x",
                                    add(mul(c_i32(3), v("idx", "i32")), c_i32(1)),
                                    "f64",
                                ),
                                load(
                                    "d_x",
                                    add(mul(c_i32(3), v("idx", "i32")), c_i32(2)),
                                    "f64",
                                ),
                                "dx",
                                "dy",
                                "dz",
                                "qu",
                            ),
                            store(
                                "d_qm_all_x", add(i3, c_i32(0)), add(x0, v("dx", "f64"))
                            ),
                            store(
                                "d_qm_all_x", add(i3, c_i32(1)), add(y0, v("dy", "f64"))
                            ),
                            store(
                                "d_qm_all_x", add(i3, c_i32(2)), add(z0, v("dz", "f64"))
                            ),
                        ],
                    )
                ],
                step=bdim(),
            ),
            sync(),
            for_(
                "l",
                tid(),
                v("n_links", "i32"),
                [
                    let("qi", load("d_link_qm_local", l_idx, "i32")),
                    let("qs", load("d_link_qm_sys", l_idx, "i32")),
                    let("ms", load("d_link_mm_sys", l_idx, "i32")),
                    decl("ldx", "f64", c_f64(0.0)),
                    decl("ldy", "f64", c_f64(0.0)),
                    decl("ldz", "f64", c_f64(0.0)),
                    *emit_mic_delta(
                        load("d_x", add(mul(c_i32(3), qs), c_i32(0)), "f64"),
                        load("d_x", add(mul(c_i32(3), qs), c_i32(1)), "f64"),
                        load("d_x", add(mul(c_i32(3), qs), c_i32(2)), "f64"),
                        load("d_x", add(mul(c_i32(3), ms), c_i32(0)), "f64"),
                        load("d_x", add(mul(c_i32(3), ms), c_i32(1)), "f64"),
                        load("d_x", add(mul(c_i32(3), ms), c_i32(2)), "f64"),
                        "ldx",
                        "ldy",
                        "ldz",
                        "ql",
                    ),
                    let(
                        "r_v",
                        call(
                            "sqrt",
                            add(
                                add(
                                    mul(v("ldx", "f64"), v("ldx", "f64")),
                                    mul(v("ldy", "f64"), v("ldy", "f64")),
                                ),
                                mul(v("ldz", "f64"), v("ldz", "f64")),
                            ),
                        ),
                    ),
                    let(
                        "alpha",
                        sel(
                            ne(v("link_use_scale", "i32"), c_i32(0)),
                            v("link_scale", "f64"),
                            sel(
                                gt(r_v, c_f64(1e-12)),
                                div(
                                    v("link_distance", "f64"),
                                    call("max", r_v, c_f64(1e-30)),
                                ),
                                c_f64(0.0),
                            ),
                        ),
                    ),
                    store("d_link_u", add(l3, c_i32(0)), v("ldx", "f64")),
                    store("d_link_u", add(l3, c_i32(1)), v("ldy", "f64")),
                    store("d_link_u", add(l3, c_i32(2)), v("ldz", "f64")),
                    store("d_link_r", l_idx, r_v),
                    store("d_link_alpha", l_idx, alpha),
                    let("dst", add(v("n_qm", "i32"), l_idx)),
                    store(
                        "d_qm_all_x",
                        add(mul(c_i32(3), dst), c_i32(0)),
                        add(
                            load("d_qm_all_x", add(mul(c_i32(3), qi), c_i32(0)), "f64"),
                            mul(alpha, v("ldx", "f64")),
                        ),
                    ),
                    store(
                        "d_qm_all_x",
                        add(mul(c_i32(3), dst), c_i32(1)),
                        add(
                            load("d_qm_all_x", add(mul(c_i32(3), qi), c_i32(1)), "f64"),
                            mul(alpha, v("ldy", "f64")),
                        ),
                    ),
                    store(
                        "d_qm_all_x",
                        add(mul(c_i32(3), dst), c_i32(2)),
                        add(
                            load("d_qm_all_x", add(mul(c_i32(3), qi), c_i32(2)), "f64"),
                            mul(alpha, v("ldz", "f64")),
                        ),
                    ),
                ],
                step=bdim(),
            ),
            sync(),
            let("nqt", add(v("n_qm", "i32"), v("n_links", "i32"))),
            decl("local_max", "f64", c_f64(0.0)),
            for_(
                "r_i",
                tid(),
                v("nqt", "i32"),
                [
                    let(
                        "rdx",
                        sub(
                            load(
                                "d_qm_all_x",
                                add(mul(c_i32(3), v("r_i", "i32")), c_i32(0)),
                                "f64",
                            ),
                            x0,
                        ),
                    ),
                    let(
                        "rdy",
                        sub(
                            load(
                                "d_qm_all_x",
                                add(mul(c_i32(3), v("r_i", "i32")), c_i32(1)),
                                "f64",
                            ),
                            y0,
                        ),
                    ),
                    let(
                        "rdz",
                        sub(
                            load(
                                "d_qm_all_x",
                                add(mul(c_i32(3), v("r_i", "i32")), c_i32(2)),
                                "f64",
                            ),
                            z0,
                        ),
                    ),
                    let(
                        "rr",
                        call(
                            "sqrt",
                            add(
                                add(
                                    mul(v("rdx", "f64"), v("rdx", "f64")),
                                    mul(v("rdy", "f64"), v("rdy", "f64")),
                                ),
                                mul(v("rdz", "f64"), v("rdz", "f64")),
                            ),
                        ),
                    ),
                    if_(
                        gt(v("rr", "f64"), v("local_max", "f64")),
                        [set_("local_max", v("rr", "f64"))],
                    ),
                ],
                step=bdim(),
            ),
            sstore("sm_max", tid(), v("local_max", "f64")),
            sync(),
            decl("stride", "i32", shr(bdim(), c_i32(1))),
            while_(
                gt(stride, c_i32(0)),
                [
                    if_(
                        lt(tid(), stride),
                        [
                            let("cand_m", sload("sm_max", add(tid(), stride), "f64")),
                            if_(
                                gt(v("cand_m", "f64"), sload("sm_max", tid(), "f64")),
                                [sstore("sm_max", tid(), v("cand_m", "f64"))],
                            ),
                        ],
                    ),
                    sync(),
                    set_("stride", shr(stride, c_i32(1))),
                ],
                uniform=True,
            ),
            if_(
                eq(tid(), c_i32(0)),
                [store("d_qm_max_rad", c_i32(0), sload("sm_max", c_i32(0), "f64"))],
            ),
        ),
        workgroup_size=(128, 1, 1),
        doc="Unwrap QM atoms around qm[0], place Link-H sites, and compute QM cluster radius.",
    )


def _k_qmmm_select_mm_halo() -> KernelFunc:
    j = v("j", "i32")
    j3 = mul(c_i32(3), j)
    use_smem = v("use_smem", "bool")
    xj, yj, zj = v("xj", "f64"), v("yj", "f64"), v("zj", "f64")
    x0, y0, z0 = v("x0", "f64"), v("y0", "f64"), v("z0", "f64")
    dx0, dy0, dz0 = v("dx0", "f64"), v("dy0", "f64"), v("dz0", "f64")
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    rx, ry, rz = v("rx", "f64"), v("ry", "f64"), v("rz", "f64")
    slot = v("slot", "i32")
    s3 = mul(c_i32(3), slot)
    return KernelFunc(
        name="qmmm_select_mm_halo",
        params=(
            sp("nlocal", "i32"),
            sp("n_qm_total", "i32"),
            sp("use_cut", "i32"),
            sp("cutoff_ang", "f64"),
            sp("cut2", "f64"),
            sp("is_ortho", "i32"),
            *cell_full_params(),
            buf_ro("d_x", "f64"),
            buf_ro("d_q", "f64"),
            buf_ro("d_qm_all_x", "f64"),
            buf_ro("d_qm_max_rad", "f64"),
            buf_ro("d_is_qm_or_link", "u8"),
            buf_rw("d_mm_count", "i32"),
            buf_rw("d_mm_idx", "i32"),
            buf_rw("d_mm_x", "f64"),
            buf_rw("d_mm_q", "f64"),
        ),
        shared_buffers=(SharedBuffer("sm_qm_x", "f64", dynamic=True),),
        body=(
            let("use_smem", le(v("n_qm_total", "i32"), c_i32(512))),
            if_(
                use_smem,
                [
                    for_(
                        "k",
                        tid(),
                        mul(c_i32(3), v("n_qm_total", "i32")),
                        [
                            sstore(
                                "sm_qm_x",
                                v("k", "i32"),
                                load("d_qm_all_x", v("k", "i32"), "f64"),
                            )
                        ],
                        step=bdim(),
                    ),
                    sync(),
                ],
                uniform=True,
            ),
            let("j", gid()),
            if_(ge(j, v("nlocal", "i32")), [ret()]),
            if_(ne(load("d_is_qm_or_link", j, "u8"), c_u8(0)), [ret()]),
            let("qj", load("d_q", j, "f64")),
            if_(eq(v("qj", "f64"), c_f64(0.0)), [ret()]),
            let("xj", load("d_x", add(j3, c_i32(0)), "f64")),
            let("yj", load("d_x", add(j3, c_i32(1)), "f64")),
            let("zj", load("d_x", add(j3, c_i32(2)), "f64")),
            decl("x0", "f64", c_f64(0.0)),
            decl("y0", "f64", c_f64(0.0)),
            decl("z0", "f64", c_f64(0.0)),
            if_(
                use_smem,
                [
                    set_("x0", sload("sm_qm_x", c_i32(0), "f64")),
                    set_("y0", sload("sm_qm_x", c_i32(1), "f64")),
                    set_("z0", sload("sm_qm_x", c_i32(2), "f64")),
                ],
                [
                    set_("x0", load("d_qm_all_x", c_i32(0), "f64")),
                    set_("y0", load("d_qm_all_x", c_i32(1), "f64")),
                    set_("z0", load("d_qm_all_x", c_i32(2), "f64")),
                ],
            ),
            decl("dx0", "f64", c_f64(0.0)),
            decl("dy0", "f64", c_f64(0.0)),
            decl("dz0", "f64", c_f64(0.0)),
            *emit_mic_delta(x0, y0, z0, xj, yj, zj, "dx0", "dy0", "dz0", "qm0"),
            let("px", add(x0, dx0)),
            let("py", add(y0, dy0)),
            let("pz", add(z0, dz0)),
            decl("selected", "bool", eq(v("use_cut", "i32"), c_i32(0))),
            if_(
                ne(v("use_cut", "i32"), c_i32(0)),
                [
                    if_(
                        ne(v("is_ortho", "i32"), c_i32(0)),
                        [
                            let(
                                "bound",
                                add(
                                    add(
                                        v("cutoff_ang", "f64"),
                                        load("d_qm_max_rad", c_i32(0), "f64"),
                                    ),
                                    c_f64(1e-4),
                                ),
                            ),
                            if_(
                                ge(
                                    add(
                                        add(mul(dx0, dx0), mul(dy0, dy0)), mul(dz0, dz0)
                                    ),
                                    mul(v("bound", "f64"), v("bound", "f64")),
                                ),
                                [ret()],
                            ),
                        ],
                    ),
                    for_(
                        "i",
                        c_i32(0),
                        v("n_qm_total", "i32"),
                        [
                            decl("qix", "f64", c_f64(0.0)),
                            decl("qiy", "f64", c_f64(0.0)),
                            decl("qiz", "f64", c_f64(0.0)),
                            if_(
                                use_smem,
                                [
                                    set_(
                                        "qix",
                                        sload("sm_qm_x", add(i3, c_i32(0)), "f64"),
                                    ),
                                    set_(
                                        "qiy",
                                        sload("sm_qm_x", add(i3, c_i32(1)), "f64"),
                                    ),
                                    set_(
                                        "qiz",
                                        sload("sm_qm_x", add(i3, c_i32(2)), "f64"),
                                    ),
                                ],
                                [
                                    set_(
                                        "qix",
                                        load("d_qm_all_x", add(i3, c_i32(0)), "f64"),
                                    ),
                                    set_(
                                        "qiy",
                                        load("d_qm_all_x", add(i3, c_i32(1)), "f64"),
                                    ),
                                    set_(
                                        "qiz",
                                        load("d_qm_all_x", add(i3, c_i32(2)), "f64"),
                                    ),
                                ],
                            ),
                            decl("rx", "f64", c_f64(0.0)),
                            decl("ry", "f64", c_f64(0.0)),
                            decl("rz", "f64", c_f64(0.0)),
                            *emit_mic_delta(
                                v("qix", "f64"),
                                v("qiy", "f64"),
                                v("qiz", "f64"),
                                xj,
                                yj,
                                zj,
                                "rx",
                                "ry",
                                "rz",
                                "qmi",
                            ),
                            if_(
                                lt(
                                    add(add(mul(rx, rx), mul(ry, ry)), mul(rz, rz)),
                                    v("cut2", "f64"),
                                ),
                                [set_("selected", c_bool(True)), brk()],
                            ),
                        ],
                    ),
                ],
            ),
            if_(lnot(v("selected", "bool")), [ret()]),
            decl("slot", "i32", c_i32(0)),
            atomic_op("add", "d_mm_count", c_i32(0), c_i32(1), dst="slot", dt="i32"),
            store("d_mm_idx", slot, j),
            store("d_mm_x", add(s3, c_i32(0)), v("px", "f64")),
            store("d_mm_x", add(s3, c_i32(1)), v("py", "f64")),
            store("d_mm_x", add(s3, c_i32(2)), v("pz", "f64")),
            store("d_mm_q", slot, v("qj", "f64")),
        ),
        doc="Select charged MM atoms within QM/MM cutoff into compact unwrapped buffers.",
    )


def _k_qmmm_project_links_and_scatter_qm() -> KernelFunc:
    l_idx = v("l", "i32")
    l3 = mul(c_i32(3), l_idx)
    qi, mm_sys = v("qi", "i32"), v("mm_sys", "i32")
    flx, fly, flz = v("flx", "f64"), v("fly", "f64"), v("flz", "f64")
    alpha = v("alpha", "f64")
    fmx, fmy, fmz = v("fmx", "f64"), v("fmy", "f64"), v("fmz", "f64")
    r_v, ir = v("r_v", "f64"), v("inv_r", "f64")
    ux, uy, uz, dot = v("ux", "f64"), v("uy", "f64"), v("uz", "f64"), v("dot", "f64")
    i, sys_idx = v("i", "i32"), v("sys_idx", "i32")
    return KernelFunc(
        name="qmmm_project_links_and_scatter_qm",
        params=(
            sp("n_qm", "i32"),
            sp("n_links", "i32"),
            sp("link_use_scale", "i32"),
            buf_ro("d_qm_atoms", "i32"),
            buf_ro("d_link_qm_local", "i32"),
            buf_ro("d_link_mm_sys", "i32"),
            buf_ro("d_link_u", "f64"),
            buf_ro("d_link_r", "f64"),
            buf_ro("d_link_alpha", "f64"),
            buf_rw("d_f_qm_ev", "f64"),
            buf_rw("d_f", "f64"),
        ),
        body=(
            for_(
                "l",
                tid(),
                v("n_links", "i32"),
                [
                    let("qi", load("d_link_qm_local", l_idx, "i32")),
                    let("mm_sys", load("d_link_mm_sys", l_idx, "i32")),
                    let("src_l", mul(c_i32(3), add(v("n_qm", "i32"), l_idx))),
                    let(
                        "flx",
                        load("d_f_qm_ev", add(v("src_l", "i32"), c_i32(0)), "f64"),
                    ),
                    let(
                        "fly",
                        load("d_f_qm_ev", add(v("src_l", "i32"), c_i32(1)), "f64"),
                    ),
                    let(
                        "flz",
                        load("d_f_qm_ev", add(v("src_l", "i32"), c_i32(2)), "f64"),
                    ),
                    let("alpha", load("d_link_alpha", l_idx, "f64")),
                    decl("fmx", "f64", c_f64(0.0)),
                    decl("fmy", "f64", c_f64(0.0)),
                    decl("fmz", "f64", c_f64(0.0)),
                    if_(
                        ne(v("link_use_scale", "i32"), c_i32(0)),
                        [
                            set_("fmx", mul(alpha, flx)),
                            set_("fmy", mul(alpha, fly)),
                            set_("fmz", mul(alpha, flz)),
                        ],
                        [
                            let("r_v", load("d_link_r", l_idx, "f64")),
                            let(
                                "inv_r",
                                sel(
                                    gt(r_v, c_f64(1e-12)),
                                    div(c_f64(1.0), call("max", r_v, c_f64(1e-30))),
                                    c_f64(0.0),
                                ),
                            ),
                            let(
                                "ux",
                                mul(load("d_link_u", add(l3, c_i32(0)), "f64"), ir),
                            ),
                            let(
                                "uy",
                                mul(load("d_link_u", add(l3, c_i32(1)), "f64"), ir),
                            ),
                            let(
                                "uz",
                                mul(load("d_link_u", add(l3, c_i32(2)), "f64"), ir),
                            ),
                            let(
                                "dot",
                                add(add(mul(flx, ux), mul(fly, uy)), mul(flz, uz)),
                            ),
                            set_("fmx", mul(alpha, sub(flx, mul(dot, ux)))),
                            set_("fmy", mul(alpha, sub(fly, mul(dot, uy)))),
                            set_("fmz", mul(alpha, sub(flz, mul(dot, uz)))),
                        ],
                    ),
                    atomic_add(
                        "d_f_qm_ev", add(mul(c_i32(3), qi), c_i32(0)), sub(flx, fmx)
                    ),
                    atomic_add(
                        "d_f_qm_ev", add(mul(c_i32(3), qi), c_i32(1)), sub(fly, fmy)
                    ),
                    atomic_add(
                        "d_f_qm_ev", add(mul(c_i32(3), qi), c_i32(2)), sub(flz, fmz)
                    ),
                    store(
                        "d_f",
                        add(mul(c_i32(3), mm_sys), c_i32(0)),
                        add(
                            load("d_f", add(mul(c_i32(3), mm_sys), c_i32(0)), "f64"),
                            fmx,
                        ),
                    ),
                    store(
                        "d_f",
                        add(mul(c_i32(3), mm_sys), c_i32(1)),
                        add(
                            load("d_f", add(mul(c_i32(3), mm_sys), c_i32(1)), "f64"),
                            fmy,
                        ),
                    ),
                    store(
                        "d_f",
                        add(mul(c_i32(3), mm_sys), c_i32(2)),
                        add(
                            load("d_f", add(mul(c_i32(3), mm_sys), c_i32(2)), "f64"),
                            fmz,
                        ),
                    ),
                ],
                step=bdim(),
            ),
            sync(),
            for_(
                "i",
                tid(),
                v("n_qm", "i32"),
                [
                    let("sys_idx", load("d_qm_atoms", i, "i32")),
                    store(
                        "d_f",
                        add(mul(c_i32(3), sys_idx), c_i32(0)),
                        add(
                            load("d_f", add(mul(c_i32(3), sys_idx), c_i32(0)), "f64"),
                            load("d_f_qm_ev", add(mul(c_i32(3), i), c_i32(0)), "f64"),
                        ),
                    ),
                    store(
                        "d_f",
                        add(mul(c_i32(3), sys_idx), c_i32(1)),
                        add(
                            load("d_f", add(mul(c_i32(3), sys_idx), c_i32(1)), "f64"),
                            load("d_f_qm_ev", add(mul(c_i32(3), i), c_i32(1)), "f64"),
                        ),
                    ),
                    store(
                        "d_f",
                        add(mul(c_i32(3), sys_idx), c_i32(2)),
                        add(
                            load("d_f", add(mul(c_i32(3), sys_idx), c_i32(2)), "f64"),
                            load("d_f_qm_ev", add(mul(c_i32(3), i), c_i32(2)), "f64"),
                        ),
                    ),
                ],
                step=bdim(),
            ),
        ),
        workgroup_size=(128, 1, 1),
        doc="Project Link-H forces via analytical Jacobian and scatter QM forces to global d_f.",
    )


def aux_md_low_ir_module(*, atomic_free_only: bool = False) -> LowIrModule:
    """Return the verified ``LowIrModule`` for all auxiliary MD kernels."""
    kernels: list[KernelFunc] = [
        _k_compute_csvr_alpha(),
        _k_cv_harmonic_bias(),
        _k_dprc_unwrap_centers(),
        _k_dprc_select_halo(),
        _k_dprc_halo_csr(fill=False),
        _k_dprc_halo_csr(fill=True),
        _k_qmmm_unwrap_qm_and_links(),
        _k_qmmm_select_mm_halo(),
    ]
    if not atomic_free_only:
        kernels.extend(
            [
                _k_nemd_langevin_bath(),
                _k_nemd_bin_profile(),
                _k_qmmm_project_links_and_scatter_qm(),
            ]
        )
    return LowIrModule(
        kernels=tuple(kernels),
        metadata=(("module", "generativemd_aux_md"),),
    )
