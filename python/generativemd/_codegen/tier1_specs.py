"""Tier-1 structural & utility MD kernels lowered through ``generative_compiler.low_ir``.

Replaces 9 hand-written ``__global__`` kernels from ``src/engine/gmd_kernels.cuh``
and ``src/engine/gmd_nb_cluster.cuh`` with verified, hardware-agnostic ``low_ir``
kernels compiled to CUDA, AMD ROCm HIP, Apple Metal, CPU C++17, and WGSL:

- ``gather_shifted_vec3``
- ``scatter_add_vec3_direct`` / ``scatter_add_vec3_atomic``
- ``remap_model_types``
- ``check_skin_rebuild_dense`` / ``check_skin_rebuild_subset``
- ``bump_u64``
- ``dprc_init_identity_tags``
- ``counts_to_cluster_counts_direct`` / ``counts_to_cluster_counts_from_bounds``
- ``init_cluster_slots_empty``
"""

from __future__ import annotations

from generative_compiler.low_ir.ir import KernelFunc, LowIrModule, Stmt

from generativemd._codegen.low_ir_helpers import (
    add,
    atomic_add,
    atomic_op,
    bid,
    buf_ro,
    buf_rw,
    c_f32,
    c_f64,
    c_i32,
    c_u8,
    c_u64,
    cast,
    decl,
    eq,
    ge,
    gid,
    gt,
    if_,
    is_not_null,
    land,
    le,
    let,
    load,
    lt,
    mul,
    ret,
    set_,
    shr,
    sp,
    store,
    sub,
    tid,
    v,
)


def _k_gather_shifted_vec3() -> KernelFunc:
    k = v("k", "i32")
    i = v("i", "i32")
    ox, oy, oz = v("ox", "f64"), v("oy", "f64"), v("oz", "f64")
    k3 = mul(c_i32(3), k)
    i3 = mul(c_i32(3), i)
    return KernelFunc(
        name="gather_shifted_vec3",
        params=(
            sp("count", "i32"),
            buf_ro("d_src", "f64"),
            buf_ro("d_src_idx", "i32"),
            buf_ro("d_shift3", "f64"),
            sp("sx", "f64"),
            sp("sy", "f64"),
            sp("sz", "f64"),
            buf_rw("d_out", "f64"),
        ),
        body=(
            let("k", gid()),
            if_(ge(k, v("count", "i32")), [ret()]),
            let("i", load("d_src_idx", k, "i32")),
            decl("ox", "f64", v("sx", "f64")),
            decl("oy", "f64", v("sy", "f64")),
            decl("oz", "f64", v("sz", "f64")),
            if_(
                is_not_null("d_shift3"),
                [
                    set_("ox", load("d_shift3", add(k3, c_i32(0)), "f64")),
                    set_("oy", load("d_shift3", add(k3, c_i32(1)), "f64")),
                    set_("oz", load("d_shift3", add(k3, c_i32(2)), "f64")),
                ],
            ),
            store(
                "d_out",
                add(k3, c_i32(0)),
                add(load("d_src", add(i3, c_i32(0)), "f64"), ox),
            ),
            store(
                "d_out",
                add(k3, c_i32(1)),
                add(load("d_src", add(i3, c_i32(1)), "f64"), oy),
            ),
            store(
                "d_out",
                add(k3, c_i32(2)),
                add(load("d_src", add(i3, c_i32(2)), "f64"), oz),
            ),
        ),
        doc="Indexed 3D coordinate gather with optional per-item or constant shift.",
    )


def _k_scatter_add_vec3(*, atomic: bool) -> KernelFunc:
    k = v("k", "i32")
    i = v("i", "i32")
    k3 = mul(c_i32(3), k)
    i3 = mul(c_i32(3), i)
    fx, fy, fz = v("fx", "f64"), v("fy", "f64"), v("fz", "f64")
    if atomic:
        updates: tuple[Stmt, ...] = (
            atomic_add("d_dst", add(i3, c_i32(0)), fx),
            atomic_add("d_dst", add(i3, c_i32(1)), fy),
            atomic_add("d_dst", add(i3, c_i32(2)), fz),
        )
    else:
        updates = (
            store(
                "d_dst",
                add(i3, c_i32(0)),
                add(load("d_dst", add(i3, c_i32(0)), "f64"), fx),
            ),
            store(
                "d_dst",
                add(i3, c_i32(1)),
                add(load("d_dst", add(i3, c_i32(1)), "f64"), fy),
            ),
            store(
                "d_dst",
                add(i3, c_i32(2)),
                add(load("d_dst", add(i3, c_i32(2)), "f64"), fz),
            ),
        )
    return KernelFunc(
        name="scatter_add_vec3_atomic" if atomic else "scatter_add_vec3_direct",
        params=(
            sp("count", "i32"),
            sp("scale", "f64"),
            buf_ro("d_dst_idx", "i32"),
            buf_ro("d_in", "f64"),
            buf_rw("d_dst", "f64"),
        ),
        body=(
            let("k", gid()),
            if_(ge(k, v("count", "i32")), [ret()]),
            let("i", load("d_dst_idx", k, "i32")),
            let("fx", mul(v("scale", "f64"), load("d_in", add(k3, c_i32(0)), "f64"))),
            let("fy", mul(v("scale", "f64"), load("d_in", add(k3, c_i32(1)), "f64"))),
            let("fz", mul(v("scale", "f64"), load("d_in", add(k3, c_i32(2)), "f64"))),
            *updates,
        ),
        doc="Indexed 3D force scatter-add (direct or atomic).",
    )


def _k_remap_model_types() -> KernelFunc:
    a = v("a", "i32")
    return KernelFunc(
        name="remap_model_types",
        params=(
            sp("nall", "i32"),
            buf_ro("d_sys_type", "i32"),
            buf_ro("d_sys_to_model", "i32"),
            buf_rw("d_model_type", "i32"),
        ),
        body=(
            let("a", gid()),
            if_(ge(a, v("nall", "i32")), [ret()]),
            store(
                "d_model_type",
                a,
                load("d_sys_to_model", load("d_sys_type", a, "i32"), "i32"),
            ),
        ),
        doc="Map system species indices to per-model type indices.",
    )


def _k_check_skin_rebuild(*, subset: bool) -> KernelFunc:
    t = v("t", "i32")
    i = v("i", "i32")
    i3 = mul(c_i32(3), i)
    dx, dy, dz = v("dx", "f64"), v("dy", "f64"), v("dz", "f64")
    r2 = add(add(mul(dx, dx), mul(dy, dy)), mul(dz, dz))
    body: list[Stmt] = [
        let("t", gid()),
        if_(ge(t, v("n", "i32")), [ret()]),
        let("i", load("d_subset_atoms", t, "i32", ldg=True) if subset else t),
        if_(le(load("d_inv_mass", i, "f64", ldg=True), c_f64(0.0)), [ret()]),
        decl("hsq", "f64", v("half_skin_sq", "f64")),
        if_(
            is_not_null("d_half_skin_sq"),
            [set_("hsq", load("d_half_skin_sq", c_i32(0), "f64"))],
        ),
        decl("role", "u8", c_u8(2 if subset else 3)),
    ]
    if not subset:
        body.append(
            if_(
                is_not_null("d_skin_role"),
                [
                    set_("role", load("d_skin_role", i, "u8", ldg=True)),
                    if_(eq(v("role", "u8"), c_u8(0)), [ret()]),
                ],
            )
        )
    body.extend(
        [
            let(
                "dx",
                sub(
                    load("d_x", add(i3, c_i32(0)), "f64"),
                    load("d_x_hold", add(i3, c_i32(0)), "f64", ldg=True),
                ),
            ),
            let(
                "dy",
                sub(
                    load("d_x", add(i3, c_i32(1)), "f64"),
                    load("d_x_hold", add(i3, c_i32(1)), "f64", ldg=True),
                ),
            ),
            let(
                "dz",
                sub(
                    load("d_x", add(i3, c_i32(2)), "f64"),
                    load("d_x_hold", add(i3, c_i32(2)), "f64", ldg=True),
                ),
            ),
            if_(
                gt(r2, v("hsq", "f64")),
                [
                    atomic_op(
                        "or", "d_need_rebuild", c_i32(0), cast(v("role", "u8"), "i32")
                    )
                    if subset
                    else if_(
                        is_not_null("d_skin_role"),
                        [
                            atomic_op(
                                "or",
                                "d_need_rebuild",
                                c_i32(0),
                                cast(v("role", "u8"), "i32"),
                            )
                        ],
                        [store("d_need_rebuild", c_i32(0), c_i32(1))],
                    )
                ],
            ),
        ]
    )
    return KernelFunc(
        name="check_skin_rebuild_subset" if subset else "check_skin_rebuild_dense",
        params=(
            sp("n", "i32"),
            sp("half_skin_sq", "f64"),
            buf_ro("d_inv_mass", "f64"),
            buf_ro("d_x_hold", "f64"),
            buf_ro("d_x", "f64"),
            buf_rw("d_need_rebuild", "i32"),
            buf_ro("d_skin_role", "u8"),
            buf_ro("d_half_skin_sq", "f64"),
            buf_ro("d_subset_atoms", "i32"),
        ),
        body=tuple(body),
        doc="Split-horizon skin displacement rebuild check (dense or subset).",
    )


def _k_bump_u64() -> KernelFunc:
    return KernelFunc(
        name="bump_u64",
        params=(buf_rw("d_counter", "u64"),),
        body=(
            if_(
                land(eq(tid(), c_i32(0)), eq(bid(), c_i32(0))),
                [
                    store(
                        "d_counter",
                        c_i32(0),
                        add(load("d_counter", c_i32(0), "u64"), c_u64(1)),
                    )
                ],
            ),
        ),
        workgroup_size=(1, 1, 1),
        doc="Increment device-resident uint64 counter on thread 0.",
    )


def _k_dprc_init_identity_tags() -> KernelFunc:
    i = v("i", "i32")
    return KernelFunc(
        name="dprc_init_identity_tags",
        params=(
            sp("n", "i32"),
            buf_rw("d_tag", "i32"),
            buf_rw("d_map", "i32"),
        ),
        body=(
            let("i", gid()),
            if_(eq(i, c_i32(0)), [store("d_map", c_i32(0), c_i32(-1))]),
            if_(
                lt(i, v("n", "i32")),
                [
                    store("d_tag", i, add(i, c_i32(1))),
                    store("d_map", add(i, c_i32(1)), i),
                ],
            ),
        ),
        doc="Initialize 1-based identity atom tags and tag-to-index map.",
    )


def _k_counts_to_cluster_counts(*, from_bounds: bool) -> KernelFunc:
    b = v("b", "i32")
    if from_bounds:
        body: tuple[Stmt, ...] = (
            let("b", gid()),
            if_(ge(b, v("n_buckets", "i32")), [ret()]),
            let(
                "n_segs",
                load(
                    "d_seg_id_1b", sub(v("n_buckets", "i32"), c_i32(1)), "i32", ldg=True
                ),
            ),
            if_(
                lt(b, v("n_segs", "i32")),
                [
                    let(
                        "cnt",
                        sub(
                            load("d_cnt_or_off", add(b, c_i32(1)), "i32", ldg=True),
                            load("d_cnt_or_off", b, "i32", ldg=True),
                        ),
                    ),
                    store("d_c_cnt", b, shr(add(v("cnt", "i32"), c_i32(7)), c_i32(3))),
                ],
                [store("d_c_cnt", b, c_i32(0))],
            ),
        )
    else:
        body = (
            let("b", gid()),
            if_(ge(b, v("n_buckets", "i32")), [ret()]),
            store(
                "d_c_cnt",
                b,
                shr(add(load("d_cnt_or_off", b, "i32"), c_i32(7)), c_i32(3)),
            ),
        )
    return KernelFunc(
        name=(
            "counts_to_cluster_counts_from_bounds"
            if from_bounds
            else "counts_to_cluster_counts_direct"
        ),
        params=(
            sp("n_buckets", "i32"),
            buf_ro("d_cnt_or_off", "i32"),
            buf_rw("d_c_cnt", "i32"),
            buf_ro("d_seg_id_1b", "i32"),
        ),
        body=body,
        doc="Convert per-bucket item counts or segment bounds to ceil(count/8) cluster counts.",
    )


def _k_init_cluster_slots_empty() -> KernelFunc:
    slot = v("slot", "i32")
    s4 = mul(c_i32(4), slot)
    return KernelFunc(
        name="init_cluster_slots_empty",
        params=(
            sp("total_slots", "i32"),
            buf_rw("d_c2a", "i32"),
            buf_rw("d_c_owner", "i32"),
            buf_rw("d_ctype", "i32"),
            buf_rw("d_c_q", "f32"),
            buf_rw("d_c_shift", "i32"),
        ),
        body=(
            let("slot", gid()),
            if_(ge(slot, v("total_slots", "i32")), [ret()]),
            store("d_c2a", slot, c_i32(-1)),
            if_(is_not_null("d_c_owner"), [store("d_c_owner", slot, c_i32(-1))]),
            if_(is_not_null("d_ctype"), [store("d_ctype", slot, c_i32(-1))]),
            if_(is_not_null("d_c_q"), [store("d_c_q", slot, c_f32(0.0))]),
            if_(
                is_not_null("d_c_shift"),
                [
                    store("d_c_shift", add(s4, c_i32(0)), c_i32(0)),
                    store("d_c_shift", add(s4, c_i32(1)), c_i32(0)),
                    store("d_c_shift", add(s4, c_i32(2)), c_i32(0)),
                    store("d_c_shift", add(s4, c_i32(3)), c_i32(0)),
                ],
            ),
        ),
        doc="Initialize 8-slot cluster arrays to empty sentinels.",
    )


def tier1_ops_low_ir_module(*, atomic_free_only: bool = False) -> LowIrModule:
    """Return the verified ``LowIrModule`` for all Tier-1 utility MD kernels."""
    kernels: list[KernelFunc] = [
        _k_gather_shifted_vec3(),
        _k_scatter_add_vec3(atomic=False),
        _k_remap_model_types(),
        _k_check_skin_rebuild(subset=False),
        _k_check_skin_rebuild(subset=True),
        _k_bump_u64(),
        _k_dprc_init_identity_tags(),
        _k_counts_to_cluster_counts(from_bounds=False),
        _k_counts_to_cluster_counts(from_bounds=True),
        _k_init_cluster_slots_empty(),
    ]
    if not atomic_free_only:
        kernels.insert(2, _k_scatter_add_vec3(atomic=True))
    return LowIrModule(
        kernels=tuple(kernels),
        metadata=(("module", "generativemd_tier1_ops"),),
    )
