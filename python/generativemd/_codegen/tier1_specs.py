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

from generative_compiler.low_ir.builder import KernelBuilder
from generative_compiler.low_ir.ir import KernelFunc, LowIrModule

from generativemd._codegen.low_ir_helpers import load3, norm2_3, store3, store4


def _k_gather_shifted_vec3() -> KernelFunc:
    b = KernelBuilder(
        "gather_shifted_vec3",
        doc="Indexed 3D coordinate gather with optional per-item or constant shift.",
    )
    count = b.param("count", "i32")
    d_src = b.buf("d_src", "f64")
    d_src_idx = b.buf("d_src_idx", "i32")
    d_shift3 = b.buf("d_shift3", "f64")
    sx, sy, sz = b.param("sx", "f64"), b.param("sy", "f64"), b.param("sz", "f64")
    d_out = b.buf("d_out", "f64", readonly=False)

    k = b.let("k", b.gid())
    with b.if_(k >= count):
        b.return_()
    i = b.let("i", d_src_idx[k])
    ox, oy, oz = b.var("ox", "f64", sx), b.var("oy", "f64", sy), b.var("oz", "f64", sz)
    with b.if_(d_shift3.is_null().not_()):
        sh0, sh1, sh2 = load3(d_shift3, k)
        b.assign(ox, sh0)
        b.assign(oy, sh1)
        b.assign(oz, sh2)
    px, py, pz = load3(d_src, i)
    store3(d_out, k, (px + ox, py + oy, pz + oz))
    return b.build()


def _k_scatter_add_vec3(*, atomic: bool) -> KernelFunc:
    b = KernelBuilder(
        "scatter_add_vec3_atomic" if atomic else "scatter_add_vec3_direct",
        doc="Indexed 3D force scatter-add (direct or atomic).",
    )
    count = b.param("count", "i32")
    scale = b.param("scale", "f64")
    d_dst_idx = b.buf("d_dst_idx", "i32")
    d_in = b.buf("d_in", "f64")
    d_dst = b.buf("d_dst", "f64", readonly=False)

    k = b.let("k", b.gid())
    with b.if_(k >= count):
        b.return_()
    i = b.let("i", d_dst_idx[k])
    ix, iy, iz = load3(d_in, k)
    fx, fy, fz = (
        b.let("fx", scale * ix),
        b.let("fy", scale * iy),
        b.let("fz", scale * iz),
    )
    i3 = 3 * i
    if atomic:
        for c, fv in enumerate((fx, fy, fz)):
            d_dst.atomic_add(i3 + c, fv)
    else:
        for c, fv in enumerate((fx, fy, fz)):
            d_dst[i3 + c] = d_dst[i3 + c] + fv
    return b.build()


def _k_remap_model_types() -> KernelFunc:
    b = KernelBuilder(
        "remap_model_types",
        doc="Map system species indices to per-model type indices.",
    )
    nall = b.param("nall", "i32")
    d_sys_type = b.buf("d_sys_type", "i32")
    d_sys_to_model = b.buf("d_sys_to_model", "i32")
    d_model_type = b.buf("d_model_type", "i32", readonly=False)

    a = b.let("a", b.gid())
    with b.if_(a >= nall):
        b.return_()
    d_model_type[a] = d_sys_to_model[d_sys_type[a]]
    return b.build()


def _k_check_skin_rebuild(*, subset: bool) -> KernelFunc:
    b = KernelBuilder(
        "check_skin_rebuild_subset" if subset else "check_skin_rebuild_dense",
        doc="Split-horizon skin displacement rebuild check (dense or subset).",
    )
    n = b.param("n", "i32")
    half_skin_sq = b.param("half_skin_sq", "f64")
    d_inv_mass = b.buf("d_inv_mass", "f64", readonly_cache=True)
    d_x_hold = b.buf("d_x_hold", "f64", readonly_cache=True)
    d_x = b.buf("d_x", "f64")
    d_need_rebuild = b.buf("d_need_rebuild", "i32", readonly=False)
    d_skin_role = b.buf("d_skin_role", "u8", readonly_cache=True)
    d_half_skin_sq = b.buf("d_half_skin_sq", "f64")
    d_subset_atoms = b.buf("d_subset_atoms", "i32", readonly_cache=True)

    t = b.let("t", b.gid())
    with b.if_(t >= n):
        b.return_()
    i = b.let("i", d_subset_atoms[t] if subset else t)
    with b.if_(d_inv_mass[i] <= 0.0):
        b.return_()
    hsq = b.var("hsq", "f64", half_skin_sq)
    with b.if_(d_half_skin_sq.is_null().not_()):
        b.assign(hsq, d_half_skin_sq[0])
    role = b.var("role", "u8", 2 if subset else 3)
    if not subset:
        with b.if_(d_skin_role.is_null().not_()):
            b.assign(role, d_skin_role[i])
            with b.if_(role.eq(0)):
                b.return_()
    x0, y0, z0 = load3(d_x, i)
    hx, hy, hz = load3(d_x_hold, i)
    dx, dy, dz = b.let("dx", x0 - hx), b.let("dy", y0 - hy), b.let("dz", z0 - hz)
    with b.if_(norm2_3((dx, dy, dz)) > hsq):
        if subset:
            d_need_rebuild.atomic_op("or", 0, role.cast("i32"))
        else:
            with b.if_(d_skin_role.is_null().not_()) as br:
                d_need_rebuild.atomic_op("or", 0, role.cast("i32"))
            with br.else_():
                d_need_rebuild[0] = 1
    return b.build()


def _k_bump_u64() -> KernelFunc:
    b = KernelBuilder(
        "bump_u64",
        workgroup_size=(1, 1, 1),
        doc="Increment device-resident uint64 counter on thread 0.",
    )
    d_counter = b.buf("d_counter", "u64", readonly=False)
    with b.if_(b.tid().eq(0).and_(b.bid().eq(0))):
        d_counter[0] = d_counter[0] + 1
    return b.build()


def _k_dprc_init_identity_tags() -> KernelFunc:
    b = KernelBuilder(
        "dprc_init_identity_tags",
        doc="Initialize 1-based identity atom tags and tag-to-index map.",
    )
    n = b.param("n", "i32")
    d_tag = b.buf("d_tag", "i32", readonly=False)
    d_map = b.buf("d_map", "i32", readonly=False)

    i = b.let("i", b.gid())
    with b.if_(i.eq(0)):
        d_map[0] = -1
    with b.if_(i < n):
        d_tag[i] = i + 1
        d_map[i + 1] = i
    return b.build()


def _k_counts_to_cluster_counts(*, from_bounds: bool) -> KernelFunc:
    b = KernelBuilder(
        "counts_to_cluster_counts_from_bounds"
        if from_bounds
        else "counts_to_cluster_counts_direct",
        doc="Convert per-bucket item counts or segment bounds to ceil(count/8) cluster counts.",
    )
    n_buckets = b.param("n_buckets", "i32")
    d_cnt_or_off = b.buf("d_cnt_or_off", "i32", readonly_cache=from_bounds)
    d_c_cnt = b.buf("d_c_cnt", "i32", readonly=False)
    d_seg_id_1b = b.buf("d_seg_id_1b", "i32", readonly_cache=True)

    idx = b.let("b", b.gid())
    with b.if_(idx >= n_buckets):
        b.return_()
    if from_bounds:
        n_segs = b.let("n_segs", d_seg_id_1b[n_buckets - 1])
        with b.if_(idx < n_segs) as br:
            cnt = b.let("cnt", d_cnt_or_off[idx + 1] - d_cnt_or_off[idx])
            d_c_cnt[idx] = (cnt + 7) >> 3
        with br.else_():
            d_c_cnt[idx] = 0
    else:
        d_c_cnt[idx] = (d_cnt_or_off[idx] + 7) >> 3
    return b.build()


def _k_init_cluster_slots_empty() -> KernelFunc:
    b = KernelBuilder(
        "init_cluster_slots_empty",
        doc="Initialize 8-slot cluster arrays to empty sentinels.",
    )
    total_slots = b.param("total_slots", "i32")
    d_c2a = b.buf("d_c2a", "i32", readonly=False)
    d_c_owner = b.buf("d_c_owner", "i32", readonly=False)
    d_ctype = b.buf("d_ctype", "i32", readonly=False)
    d_c_q = b.buf("d_c_q", "f32", readonly=False)
    d_c_shift = b.buf("d_c_shift", "i32", readonly=False)

    slot = b.let("slot", b.gid())
    with b.if_(slot >= total_slots):
        b.return_()
    d_c2a[slot] = -1
    with b.if_(d_c_owner.is_null().not_()):
        d_c_owner[slot] = -1
    with b.if_(d_ctype.is_null().not_()):
        d_ctype[slot] = -1
    with b.if_(d_c_q.is_null().not_()):
        d_c_q[slot] = 0.0
    with b.if_(d_c_shift.is_null().not_()):
        store4(d_c_shift, slot, 0, 0, 0, 0)
    return b.build()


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
