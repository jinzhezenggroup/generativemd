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

from generative_compiler.low_ir.builder import BufRef, KernelBuilder, Val
from generative_compiler.low_ir.ir import KernelFunc, LowIrModule

from generativemd._codegen.low_ir_helpers import (
    Vec3,
    add_cell_full_params,
    clamp_bin,
    dot3,
    emit_mic_delta,
    emit_splitmix64_u01,
    emit_warp_sum_down,
    load3,
    norm2_3,
    store3,
)

_K_MVV2E = 1.0364269656262174e-4
_TWO_PI_F64 = 6.28318530717958647692
_TWO_PI_F32 = 6.28318530717958647692


def _csvr_next_u01(b: KernelBuilder, rng_st: Val, out_name: str, pfx: str) -> Val:
    b.assign(rng_st, 0x9E3779B97F4A7C15, "+=")
    return emit_splitmix64_u01(b, rng_st, out_name, pfx)


def _csvr_next_norm(b: KernelBuilder, rng_st: Val, out_name: str, pfx: str) -> Val:
    ua = _csvr_next_u01(b, rng_st, f"{pfx}_ua", f"{pfx}_1")
    ub = _csvr_next_u01(b, rng_st, f"{pfx}_ub", f"{pfx}_2")
    a_f = b.let(f"{pfx}_af", ua.cast("f32").max(1e-30))
    b_f = b.let(f"{pfx}_bf", ub.cast("f32"))
    return b.let(
        out_name,
        ((-2.0 * a_f.log()).sqrt() * (_TWO_PI_F32 * b_f).cos()).cast("f64"),
    )


def _k_compute_csvr_alpha() -> KernelFunc:
    b = KernelBuilder(
        "compute_csvr_alpha",
        workgroup_size=(1, 1, 1),
        doc="Bussi-Donadio-Parrinello CSVR canonical velocity scaling factor via Marsaglia-Tsang.",
    )
    d_ke = b.buf("d_ke", "f64")
    ke_target = b.param("ke_target", "f64")
    ndof = b.param("ndof", "i64")
    dt_over_tau = b.param("dt_over_tau", "f64")
    seed = b.param("seed", "u64")
    d_rng_step = b.buf("d_rng_step", "u64", readonly=False)
    d_alpha_out = b.buf("d_alpha_out", "f64", readonly=False)

    with b.if_(b.tid().ne(0).or_(b.bid().ne(0))):
        b.return_()
    st = b.let("st", d_rng_step[0])
    d_rng_step[0] = st + 1
    ke = b.let("ke", d_ke[0])
    with b.if_((ke <= 0.0).or_(dt_over_tau <= 0.0)):
        d_alpha_out[0] = 1.0
        b.return_()
    rng_st = b.var(
        "rng_st",
        "u64",
        (seed ^ (st * 0x517CC1B727220A95)) ^ 0x9E3779B97F4A7C15,
    )
    c_val = b.let("c_val", (-dt_over_tau).cast("f32").exp().cast("f64"))
    r1 = _csvr_next_norm(b, rng_st, "r1", "n1")
    r_sum_sq = b.var("r_sum_sq", "f64", 0.0)
    with b.if_(ndof.eq(2)) as br:
        z2 = _csvr_next_norm(b, rng_st, "z2", "n2")
        b.assign(r_sum_sq, z2 * z2)
    with br.elif_(ndof > 2):
        shape = b.let("shape", 0.5 * (ndof - 1).cast("f32"))
        d_mt = b.let("d_mt", shape - (1.0 / 3.0))
        c_mt = b.let("c_mt", (9.0 * d_mt).rsqrt())
        g_sample = b.var("g_sample", "f32", shape)
        with b.for_("mt_iter", 0, 64):
            mt_xd = _csvr_next_norm(b, rng_st, "mt_xd", "mt_n")
            x = b.let("mt_x", mt_xd.cast("f32"))
            v_base = b.let("mt_vb", c_mt.fma(x, 1.0))
            with b.if_(v_base > 0.0):
                v3 = b.let("mt_v", v_base * v_base * v_base)
                mt_ud = _csvr_next_u01(b, rng_st, "mt_ud", "mt_u0")
                u = b.let("mt_u", mt_ud.cast("f32"))
                x2 = b.let("mt_x2", x * x)
                accept = (u < 1.0 - (0.0331 * x2) * x2).or_(
                    u.max(1e-30).log() < 0.5 * x2 + d_mt * (1.0 - v3 + v3.log())
                )
                with b.if_(accept):
                    b.assign(g_sample, d_mt * v3)
                    b.break_()
        b.assign(r_sum_sq, 2.0 * g_sample.cast("f64"))
    factor = b.let("factor", ((1.0 - c_val) * ke_target) / (ndof.cast("f64") * ke))
    ke_new_ratio = b.let(
        "ke_new_ratio",
        c_val
        + factor * (r1 * r1 + r_sum_sq)
        + (2.0 * r1) * (c_val * factor).cast("f32").sqrt().cast("f64"),
    )
    d_alpha_out[0] = ke_new_ratio.max(1e-12).sqrt()
    return b.build()


def _k_nemd_langevin_bath() -> KernelFunc:
    b = KernelBuilder(
        "nemd_langevin_bath",
        doc="Regional hot/cold Langevin thermostat for NEMD with exact per-step KE accounting.",
    )
    nlocal = b.param("nlocal", "i32")
    axis = b.param("axis", "i32")
    dynamic_slabs = b.param("dynamic_slabs", "i32")
    geometry = b.param("geometry", "i32")
    lo_ax = b.param("lo_ax", "f64")
    box_ax = b.param("box_ax", "f64")
    bw = b.param("bath_w", "f64")
    fw = b.param("fix_w", "f64")
    step_seed = b.param("step_seed", "u64")
    c1 = b.param("c1", "f64")
    c2_hot = b.param("c2_hot", "f64")
    c2_cold = b.param("c2_cold", "f64")
    d_static_role = b.buf("d_static_role", "i32")
    d_x = b.buf("d_x", "f64")
    d_mass = b.buf("d_mass", "f64")
    d_inv_mass = b.buf("d_inv_mass", "f64")
    d_v = b.buf("d_v", "f64", readonly=False)
    d_work2 = b.buf("d_work2", "f64", readonly=False)

    i = b.let("i", b.gid())
    de_hot = b.var("de_hot", "f64", 0.0)
    de_cold = b.var("de_cold", "f64", 0.0)
    with b.if_(i < nlocal):
        role = b.var("role", "i32", 0)
        with b.if_(dynamic_slabs.ne(0)) as br_dyn:
            u = b.var("u", "f64", (d_x[3 * i + axis] - lo_ax) / box_ax)
            b.assign(u, u.floor(), "-=")
            with b.if_(u >= 1.0):
                b.assign(u, 1.0, "-=")
            with b.if_(geometry.eq(1)) as br_geom:
                with b.if_((u < fw).or_(u >= 1.0 - fw)) as b1:
                    b.assign(role, 3)
                with b1.elif_(u < fw + bw) as b2:
                    b.assign(role, 1)
                with b2.elif_(u >= (1.0 - fw) - bw) as b3:
                    b.assign(role, 2)
                with b3.else_():
                    b.assign(role, 0)
            with br_geom.else_():
                with b.if_(abs(u - 0.25) < 0.5 * bw) as b1:
                    b.assign(role, 1)
                with b1.elif_(abs(u - 0.75) < 0.5 * bw) as b2:
                    b.assign(role, 2)
                with b2.else_():
                    b.assign(role, 0)
        with br_dyn.else_():
            b.assign(role, d_static_role[i])

        with b.if_(role.eq(3)) as br_role:
            z = b.const(0.0, "f64")
            store3(d_v, i, (z, z, z))
        with br_role.elif_(role.eq(1).or_(role.eq(2))):
            v0x, v0y, v0z = load3(d_v, i)
            vx0, vy0, vz0 = b.let("vx0", v0x), b.let("vy0", v0y), b.let("vz0", v0z)
            m = b.let("m", d_mass[i])
            ke0 = b.let("ke0", (0.5 * _K_MVV2E) * m * norm2_3((vx0, vy0, vz0)))
            rng_base = b.let(
                "rng_base", step_seed ^ (i.cast("u64") * 0x9E3779B97F4A7C15)
            )
            u1 = emit_splitmix64_u01(b, rng_base + 1, "u1", "sm1")
            u2 = emit_splitmix64_u01(b, rng_base + 2, "u2", "sm2")
            u3 = emit_splitmix64_u01(b, rng_base + 3, "u3", "sm3")
            u4 = emit_splitmix64_u01(b, rng_base + 4, "u4", "sm4")
            r1 = b.let("r1", (-2.0 * u1.log()).sqrt())
            r2 = b.let("r2", (-2.0 * u3.log()).sqrt())
            g0 = b.let("g0", r1 * (_TWO_PI_F64 * u2).cos())
            g1 = b.let("g1", r1 * (_TWO_PI_F64 * u2).sin())
            g2 = b.let("g2", r2 * (_TWO_PI_F64 * u4).cos())
            sig = b.let(
                "sigma", role.eq(1).select(c2_hot, c2_cold) * d_inv_mass[i].sqrt()
            )
            vx1 = b.let("vx1", c1 * vx0 + sig * g0)
            vy1 = b.let("vy1", c1 * vy0 + sig * g1)
            vz1 = b.let("vz1", c1 * vz0 + sig * g2)
            store3(d_v, i, (vx1, vy1, vz1))
            ke1 = b.let("ke1", (0.5 * _K_MVV2E) * m * norm2_3((vx1, vy1, vz1)))
            with b.if_(role.eq(1)) as br_hc:
                b.assign(de_hot, ke1 - ke0)
            with br_hc.else_():
                b.assign(de_cold, ke1 - ke0)

    emit_warp_sum_down(b, de_hot, tmp_name="sh_h")
    emit_warp_sum_down(b, de_cold, tmp_name="sh_c")
    with b.if_((b.tid() & 31).eq(0)):
        with b.if_(de_hot.ne(0.0)):
            d_work2.atomic_add(0, de_hot)
        with b.if_(de_cold.ne(0.0)):
            d_work2.atomic_add(1, de_cold)
    return b.build()


def _k_nemd_bin_profile() -> KernelFunc:
    b = KernelBuilder(
        "nemd_bin_profile",
        doc="Accumulate spatial slab kinetic energy and active atom counts for NEMD profiles.",
    )
    nlocal = b.param("nlocal", "i32")
    axis = b.param("axis", "i32")
    n_bins = b.param("n_bins", "i32")
    use_ref_pos = b.param("use_ref_pos", "i32")
    lo_ax = b.param("lo_ax", "f64")
    box_ax = b.param("box_ax", "f64")
    d_static_role = b.buf("d_static_role", "i32")
    d_pos_for_bin = b.buf("d_pos_for_bin", "f64")
    d_mass = b.buf("d_mass", "f64")
    d_v = b.buf("d_v", "f64")
    d_bin_ke_sum = b.buf("d_bin_ke_sum", "f64", readonly=False)
    d_bin_atom_sum = b.buf("d_bin_atom_sum", "f64", readonly=False)

    i = b.let("i", b.gid())
    with b.if_(i >= nlocal):
        b.return_()
    with b.if_(d_static_role.is_null().not_()), b.if_(d_static_role[i].eq(3)):
        b.return_()
    u = b.var("u", "f64", (d_pos_for_bin[3 * i + axis] - lo_ax) / box_ax)
    with b.if_(use_ref_pos.eq(0)):
        b.assign(u, u.floor(), "-=")
        with b.if_(u >= 1.0):
            b.assign(u, 1.0, "-=")
    bin_idx = b.let("b", clamp_bin(u * n_bins.cast("f64"), n_bins))
    vx, vy, vz = load3(d_v, i)
    vx, vy, vz = b.let("vx", vx), b.let("vy", vy), b.let("vz", vz)
    ke = b.let("ke", (0.5 * _K_MVV2E) * d_mass[i] * norm2_3((vx, vy, vz)))
    d_bin_ke_sum.atomic_add(bin_idx, ke)
    d_bin_atom_sum.atomic_add(bin_idx, 1.0)
    return b.build()


def _k_cv_harmonic_bias() -> KernelFunc:
    b = KernelBuilder(
        "cv_harmonic_bias",
        workgroup_size=(1, 1, 1),
        doc="Collective-variable harmonic restraint / Umbrella / Steered-MD bias kernel.",
    )
    cv_kind = b.param("cv_kind", "i32")
    a0, a1 = b.param("a0", "i32"), b.param("a1", "i32")
    a2, a3 = b.param("a2", "i32"), b.param("a3", "i32")
    cell = add_cell_full_params(b)
    k_spring = b.param("k_spring", "f64")
    target_now = b.param("target_now", "f64")
    d_target_step = b.param("d_target_step", "f64")
    record_idx = b.param("record_idx", "i32")
    d_x = b.buf("d_x", "f64")
    d_f = b.buf("d_f", "f64", readonly=False)
    d_cum_work = b.buf("d_cum_work", "f64", readonly=False)
    d_cv_out = b.buf("d_cv_out", "f64", readonly=False)
    d_target_out = b.buf("d_target_out", "f64", readonly=False)
    d_work_out = b.buf("d_work_out", "f64", readonly=False)

    def _f_add(atom: Val, fv: Vec3) -> None:
        base = 3 * atom
        for c in range(3):
            d_f[base + c] = d_f[base + c] + fv[c]

    with b.if_(b.bid().ne(0).or_(b.tid().ne(0))):
        b.return_()
    xi = b.var("xi", "f64", 0.0)
    dxi = b.var("dxi", "f64", 0.0)

    with b.if_(cv_kind.eq(0)) as br_kind:
        # Kind 0: pair distance
        dx, dy, dz = emit_mic_delta(b, cell, load3(d_x, a0), load3(d_x, a1), "cv0")
        b.assign(xi, norm2_3((dx, dy, dz)).max(1e-30).sqrt())
        b.assign(dxi, xi - target_now)
        f_over_r = b.let("f_over_r", (-k_spring * dxi) / xi)
        fjx, fjy, fjz = (
            b.let("fjx", f_over_r * dx),
            b.let("fjy", f_over_r * dy),
            b.let("fjz", f_over_r * dz),
        )
        _f_add(a0, (-fjx, -fjy, -fjz))
        _f_add(a1, (fjx, fjy, fjz))
    with br_kind.elif_(cv_kind.eq(1)) as br_kind1:
        # Kind 1: bond angle
        u = emit_mic_delta(b, cell, load3(d_x, a1), load3(d_x, a0), "cv1a")
        w = emit_mic_delta(b, cell, load3(d_x, a1), load3(d_x, a2), "cv1b")
        ir_u = b.let("inv_ru", 1.0 / norm2_3(u).max(1e-30).sqrt())
        ir_w = b.let("inv_rw", 1.0 / norm2_3(w).max(1e-30).sqrt())
        c_ang = b.let("c_ang", (dot3(u, w) * ir_u * ir_w).max(-1.0).min(1.0))
        b.assign(xi, c_ang.acos())
        b.assign(dxi, xi - target_now)
        sin_t = b.let("sin_t", (1.0 - c_ang * c_ang).max(0.0).sqrt().max(1e-12))
        pre = b.let("pre", (k_spring * dxi) / sin_t)
        fi = (
            b.let("fix", (pre * ir_u) * (w[0] * ir_w - (c_ang * u[0]) * ir_u)),
            b.let("fiy", (pre * ir_u) * (w[1] * ir_w - (c_ang * u[1]) * ir_u)),
            b.let("fiz", (pre * ir_u) * (w[2] * ir_w - (c_ang * u[2]) * ir_u)),
        )
        fk = (
            b.let("fkx", (pre * ir_w) * (u[0] * ir_u - (c_ang * w[0]) * ir_w)),
            b.let("fky", (pre * ir_w) * (u[1] * ir_u - (c_ang * w[1]) * ir_w)),
            b.let("fkz", (pre * ir_w) * (u[2] * ir_u - (c_ang * w[2]) * ir_w)),
        )
        _f_add(a0, fi)
        _f_add(a2, fk)
        _f_add(a1, (-(fi[0] + fk[0]), -(fi[1] + fk[1]), -(fi[2] + fk[2])))
    with br_kind1.else_():
        # Kind 2: torsion angle
        b1 = emit_mic_delta(b, cell, load3(d_x, a0), load3(d_x, a1), "cv2a")
        b2 = emit_mic_delta(b, cell, load3(d_x, a1), load3(d_x, a2), "cv2b")
        b3 = emit_mic_delta(b, cell, load3(d_x, a2), load3(d_x, a3), "cv2c")
        m = (
            b.let("mx", b1[1] * b2[2] - b1[2] * b2[1]),
            b.let("my", b1[2] * b2[0] - b1[0] * b2[2]),
            b.let("mz", b1[0] * b2[1] - b1[1] * b2[0]),
        )
        n = (
            b.let("nx", b2[1] * b3[2] - b2[2] * b3[1]),
            b.let("ny", b2[2] * b3[0] - b2[0] * b3[2]),
            b.let("nz", b2[0] * b3[1] - b2[1] * b3[0]),
        )
        b2_sq = b.let("b2_sq", norm2_3(b2).max(1e-30))
        b2n = b.let("b2_norm", b2_sq.sqrt())
        ib2sq = b.let("inv_b2_sq", 1.0 / b2_sq)
        m_sq = b.let("m_sq", norm2_3(m).max(1e-30))
        n_sq = b.let("n_sq", norm2_3(n).max(1e-30))
        b.assign(xi, (b2n * dot3(b1, n)).atan2(dot3(m, n)))
        raw_d = b.let("raw_d", xi - target_now)
        b.assign(dxi, raw_d.sin().atan2(raw_d.cos()))
        ndp = b.let("neg_dedphi", -k_spring * dxi)
        sm, sn = b.let("sm", -b2n / m_sq), b.let("sn", b2n / n_sq)
        gi = (b.let("gix", sm * m[0]), b.let("giy", sm * m[1]), b.let("giz", sm * m[2]))
        gl = (b.let("glx", sn * n[0]), b.let("gly", sn * n[1]), b.let("glz", sn * n[2]))
        c12 = b.let("c12", dot3(b1, b2) * ib2sq)
        c32 = b.let("c32", dot3(b3, b2) * ib2sq)
        gj = (
            b.let("gjx", -(1.0 + c12) * gi[0] + c32 * gl[0]),
            b.let("gjy", -(1.0 + c12) * gi[1] + c32 * gl[1]),
            b.let("gjz", -(1.0 + c12) * gi[2] + c32 * gl[2]),
        )
        gk = (
            b.let("gkx", -(gi[0] + gj[0] + gl[0])),
            b.let("gky", -(gi[1] + gj[1] + gl[1])),
            b.let("gkz", -(gi[2] + gj[2] + gl[2])),
        )
        for atom, g_v in ((a0, gi), (a1, gj), (a2, gk), (a3, gl)):
            _f_add(atom, (ndp * g_v[0], ndp * g_v[1], ndp * g_v[2]))

    w_now = b.let("w_now", d_cum_work[0] - (k_spring * dxi) * d_target_step)
    d_cum_work[0] = w_now
    with b.if_(record_idx >= 0):
        for out_buf, val in (
            (d_cv_out, xi),
            (d_target_out, target_now),
            (d_work_out, w_now),
        ):
            with b.if_(out_buf.is_null().not_()):
                out_buf[record_idx] = val
    return b.build()


def _k_dprc_unwrap_centers() -> KernelFunc:
    b = KernelBuilder(
        "dprc_unwrap_centers",
        doc="Unwrap DPRc center atoms continuously around center[0] via MIC.",
    )
    n_center = b.param("n_center", "i32")
    cell = add_cell_full_params(b)
    d_center_atoms = b.buf("d_center_atoms", "i32")
    d_x = b.buf("d_x", "f64")
    d_center_x = b.buf("d_center_x", "f64", readonly=False)

    c = b.let("c", b.gid())
    with b.if_(c >= n_center):
        b.return_()
    a0 = b.let("a0", d_center_atoms[0])
    p0 = load3(d_x, a0)
    x0, y0, z0 = b.let("x0", p0[0]), b.let("y0", p0[1]), b.let("z0", p0[2])
    with b.if_(c.eq(0)):
        store3(d_center_x, c, (x0, y0, z0))
        b.return_()
    ai = b.let("ai", d_center_atoms[c])
    dx, dy, dz = emit_mic_delta(b, cell, (x0, y0, z0), load3(d_x, ai), "du")
    store3(d_center_x, c, (x0 + dx, y0 + dy, z0 + dz))
    return b.build()


def _k_dprc_select_halo() -> KernelFunc:
    b = KernelBuilder(
        "dprc_select_halo",
        doc="Select DPRc center and environment halo atoms unwrapped around center[0].",
    )
    nlocal = b.param("nlocal", "i32")
    n_center = b.param("n_center", "i32")
    env_cut_sq = b.param("env_cut_sq", "f64")
    cell = add_cell_full_params(b)
    d_x = b.buf("d_x", "f64")
    d_center_x = b.buf("d_center_x", "f64")
    d_is_center = b.buf("d_is_center", "u8")
    d_dprc_types = b.buf("d_dprc_types", "i32")
    d_halo_count = b.buf("d_halo_count", "i32", readonly=False)
    d_halo_idx = b.buf("d_halo_idx", "i32", readonly=False)
    d_halo_type = b.buf("d_halo_type", "i32", readonly=False)
    d_halo_x = b.buf("d_halo_x", "f64", readonly=False)

    i = b.let("i", b.gid())
    with b.if_(i >= nlocal):
        b.return_()
    tp = b.let("tp", d_dprc_types[i])
    with b.if_(tp < 0):
        b.return_()
    x0, y0, z0 = (
        b.let("x0", d_center_x[0]),
        b.let("y0", d_center_x[1]),
        b.let("z0", d_center_x[2]),
    )
    dx0, dy0, dz0 = emit_mic_delta(b, cell, (x0, y0, z0), load3(d_x, i), "ds")
    px, py, pz = b.let("px", x0 + dx0), b.let("py", y0 + dy0), b.let("pz", z0 + dz0)
    keep = b.var("keep", "bool", d_is_center[i].ne(0))
    with b.if_(keep.not_()), b.for_("c", 0, n_center) as c:
        cx, cy, cz = load3(d_center_x, c)
        rx, ry, rz = (
            b.let("rx", px - cx),
            b.let("ry", py - cy),
            b.let("rz", pz - cz),
        )
        with b.if_(norm2_3((rx, ry, rz)) < env_cut_sq):
            b.assign(keep, True)
            b.break_()
    with b.if_(keep.not_()):
        b.return_()
    slot = d_halo_count.atomic_op("add", 0, 1, dst="slot")
    d_halo_idx[slot] = i
    d_halo_type[slot] = tp
    store3(d_halo_x, slot, (px, py, pz))
    return b.build()


def _k_dprc_halo_csr(*, fill: bool) -> KernelFunc:
    b = KernelBuilder(
        "dprc_halo_csr_fill" if fill else "dprc_halo_csr_count",
        workgroup_size=(128, 1, 1),
        doc="Build non-periodic CSR neighbor list over compact unwrapped DPRc halo.",
    )
    nhalo = b.param("nhalo", "i32")
    rcut_sq = b.param("rcut_sq", "f64")
    d_halo_x = b.buf("d_halo_x", "f64")
    d_counts_or_row_ptr = b.buf("d_counts_or_row_ptr", "i32", readonly=False)
    d_col_idx = b.buf("d_col_idx", "i32", readonly=False)

    i = b.let("i", b.gid())
    with b.if_(i >= nhalo):
        b.return_()
    pi = load3(d_halo_x, i)
    xi, yi, zi = b.let("xi", pi[0]), b.let("yi", pi[1]), b.let("zi", pi[2])
    pos = b.var("pos", "i32", d_counts_or_row_ptr[i] if fill else 0)
    with b.for_("j", 0, nhalo) as j, b.if_(j.ne(i)):
        pj = load3(d_halo_x, j)
        dx, dy, dz = (
            b.let("dx", pj[0] - xi),
            b.let("dy", pj[1] - yi),
            b.let("dz", pj[2] - zi),
        )
        with b.if_(norm2_3((dx, dy, dz)) < rcut_sq):
            if fill:
                d_col_idx[pos] = j
            b.assign(pos, 1, "+=")
    if not fill:
        d_counts_or_row_ptr[i] = pos
    return b.build()


def _k_qmmm_unwrap_qm_and_links() -> KernelFunc:
    b = KernelBuilder(
        "qmmm_unwrap_qm_and_links",
        workgroup_size=(128, 1, 1),
        doc="Unwrap QM atoms around qm[0], place Link-H sites, and compute QM cluster radius.",
    )
    n_qm = b.param("n_qm", "i32")
    n_links = b.param("n_links", "i32")
    link_use_scale = b.param("link_use_scale", "i32")
    link_distance = b.param("link_distance", "f64")
    link_scale = b.param("link_scale", "f64")
    cell = add_cell_full_params(b)
    d_x = b.buf("d_x", "f64")
    d_qm_atoms = b.buf("d_qm_atoms", "i32")
    d_link_qm_local = b.buf("d_link_qm_local", "i32")
    d_link_qm_sys = b.buf("d_link_qm_sys", "i32")
    d_link_mm_sys = b.buf("d_link_mm_sys", "i32")
    d_qm_all_x = b.buf("d_qm_all_x", "f64", readonly=False)
    d_link_u = b.buf("d_link_u", "f64", readonly=False)
    d_link_r = b.buf("d_link_r", "f64", readonly=False)
    d_link_alpha = b.buf("d_link_alpha", "f64", readonly=False)
    d_qm_max_rad = b.buf("d_qm_max_rad", "f64", readonly=False)
    sm_max = b.shared("sm_max", "f64", 128)

    a0 = b.let("a0", d_qm_atoms[0])
    p0 = load3(d_x, a0)
    x0, y0, z0 = b.let("x0", p0[0]), b.let("y0", p0[1]), b.let("z0", p0[2])

    with b.for_("i", b.tid(), n_qm, step=b.bdim()) as i:
        with b.if_(i.eq(0)) as br:
            store3(d_qm_all_x, i, (x0, y0, z0))
        with br.else_():
            idx = b.let("idx", d_qm_atoms[i])
            dx, dy, dz = emit_mic_delta(b, cell, (x0, y0, z0), load3(d_x, idx), "qu")
            store3(d_qm_all_x, i, (x0 + dx, y0 + dy, z0 + dz))
    b.barrier()

    with b.for_("l", b.tid(), n_links, step=b.bdim()) as l_idx:
        qi = b.let("qi", d_link_qm_local[l_idx])
        qs = b.let("qs", d_link_qm_sys[l_idx])
        ms = b.let("ms", d_link_mm_sys[l_idx])
        ldx, ldy, ldz = emit_mic_delta(b, cell, load3(d_x, qs), load3(d_x, ms), "ql")
        r_v = b.let("r_v", norm2_3((ldx, ldy, ldz)).sqrt())
        alpha = b.let(
            "alpha",
            link_use_scale.ne(0).select(
                link_scale, (r_v > 1e-12).select(link_distance / r_v.max(1e-30), 0.0)
            ),
        )
        store3(d_link_u, l_idx, (ldx, ldy, ldz))
        d_link_r[l_idx] = r_v
        d_link_alpha[l_idx] = alpha
        dst = b.let("dst", n_qm + l_idx)
        qx, qy, qz = load3(d_qm_all_x, qi)
        store3(d_qm_all_x, dst, (qx + alpha * ldx, qy + alpha * ldy, qz + alpha * ldz))
    b.barrier()

    nqt = b.let("nqt", n_qm + n_links)
    local_max = b.var("local_max", "f64", 0.0)
    with b.for_("r_i", b.tid(), nqt, step=b.bdim()) as r_i:
        rx, ry, rz = load3(d_qm_all_x, r_i)
        rr = b.let("rr", norm2_3((rx - x0, ry - y0, rz - z0)).sqrt())
        with b.if_(rr > local_max):
            b.assign(local_max, rr)
    sm_max[b.tid()] = local_max
    b.barrier()

    stride = b.var("stride", "i32", b.bdim() >> 1)
    with b.while_(stride > 0, uniform=True):
        with b.if_(b.tid() < stride):
            cand_m = b.let("cand_m", sm_max[b.tid() + stride])
            with b.if_(cand_m > sm_max[b.tid()]):
                sm_max[b.tid()] = cand_m
        b.barrier()
        b.assign(stride, stride >> 1)
    with b.if_(b.tid().eq(0)):
        d_qm_max_rad[0] = sm_max[0]
    return b.build()


def _k_qmmm_select_mm_halo() -> KernelFunc:
    b = KernelBuilder(
        "qmmm_select_mm_halo",
        doc="Select charged MM atoms within QM/MM cutoff into compact unwrapped buffers.",
    )
    nlocal = b.param("nlocal", "i32")
    n_qm_total = b.param("n_qm_total", "i32")
    use_cut = b.param("use_cut", "i32")
    cutoff_ang = b.param("cutoff_ang", "f64")
    cut2 = b.param("cut2", "f64")
    is_ortho = b.param("is_ortho", "i32")
    cell = add_cell_full_params(b)
    d_x = b.buf("d_x", "f64")
    d_q = b.buf("d_q", "f64")
    d_qm_all_x = b.buf("d_qm_all_x", "f64")
    d_qm_max_rad = b.buf("d_qm_max_rad", "f64")
    d_is_qm_or_link = b.buf("d_is_qm_or_link", "u8")
    d_mm_count = b.buf("d_mm_count", "i32", readonly=False)
    d_mm_idx = b.buf("d_mm_idx", "i32", readonly=False)
    d_mm_x = b.buf("d_mm_x", "f64", readonly=False)
    d_mm_q = b.buf("d_mm_q", "f64", readonly=False)
    sm_qm_x = b.shared("sm_qm_x", "f64", dynamic=True)

    use_smem = b.let("use_smem", n_qm_total <= 512)
    with b.if_(use_smem, uniform=True):
        with b.for_("k", b.tid(), 3 * n_qm_total, step=b.bdim()) as k:
            sm_qm_x[k] = d_qm_all_x[k]
        b.barrier()

    j = b.let("j", b.gid())
    with b.if_(j >= nlocal):
        b.return_()
    with b.if_(d_is_qm_or_link[j].ne(0)):
        b.return_()
    qj = b.let("qj", d_q[j])
    with b.if_(qj.eq(0.0)):
        b.return_()
    pj = load3(d_x, j)
    xj, yj, zj = b.let("xj", pj[0]), b.let("yj", pj[1]), b.let("zj", pj[2])

    def _load_qm_pt(idx: Val, pfx: str) -> Vec3:
        vx, vy, vz = (
            b.var(f"{pfx}x", "f64", 0.0),
            b.var(f"{pfx}y", "f64", 0.0),
            b.var(f"{pfx}z", "f64", 0.0),
        )
        with b.if_(use_smem) as br_sm:
            s0, s1, s2 = load3(sm_qm_x, idx)
            b.assign(vx, s0)
            b.assign(vy, s1)
            b.assign(vz, s2)
        with br_sm.else_():
            g0, g1, g2 = load3(d_qm_all_x, idx)
            b.assign(vx, g0)
            b.assign(vy, g1)
            b.assign(vz, g2)
        return (vx, vy, vz)

    x0, y0, z0 = _load_qm_pt(b.const(0, "i32"), "p0")
    dx0, dy0, dz0 = emit_mic_delta(b, cell, (x0, y0, z0), (xj, yj, zj), "qm0")
    px, py, pz = b.let("px", x0 + dx0), b.let("py", y0 + dy0), b.let("pz", z0 + dz0)
    selected = b.var("selected", "bool", use_cut.eq(0))
    with b.if_(use_cut.ne(0)):
        with b.if_(is_ortho.ne(0)):
            bound = b.let("bound", cutoff_ang + d_qm_max_rad[0] + 1e-4)
            with b.if_(norm2_3((dx0, dy0, dz0)) >= bound * bound):
                b.return_()
        with b.for_("i", 0, n_qm_total) as i:
            qix, qiy, qiz = _load_qm_pt(i, "qi")
            rx, ry, rz = emit_mic_delta(b, cell, (qix, qiy, qiz), (xj, yj, zj), "qmi")
            with b.if_(norm2_3((rx, ry, rz)) < cut2):
                b.assign(selected, True)
                b.break_()
    with b.if_(selected.not_()):
        b.return_()
    slot = d_mm_count.atomic_op("add", 0, 1, dst="slot")
    d_mm_idx[slot] = j
    store3(d_mm_x, slot, (px, py, pz))
    d_mm_q[slot] = qj
    return b.build()


def _k_qmmm_project_links_and_scatter_qm() -> KernelFunc:
    b = KernelBuilder(
        "qmmm_project_links_and_scatter_qm",
        workgroup_size=(128, 1, 1),
        doc="Project Link-H forces via analytical Jacobian and scatter QM forces to global d_f.",
    )
    n_qm = b.param("n_qm", "i32")
    n_links = b.param("n_links", "i32")
    link_use_scale = b.param("link_use_scale", "i32")
    d_qm_atoms = b.buf("d_qm_atoms", "i32")
    d_link_qm_local = b.buf("d_link_qm_local", "i32")
    d_link_mm_sys = b.buf("d_link_mm_sys", "i32")
    d_link_u = b.buf("d_link_u", "f64")
    d_link_r = b.buf("d_link_r", "f64")
    d_link_alpha = b.buf("d_link_alpha", "f64")
    d_f_qm_ev = b.buf("d_f_qm_ev", "f64", readonly=False)
    d_f = b.buf("d_f", "f64", readonly=False)

    def _add3(buf: BufRef, idx: Val, vec: Vec3, *, atomic: bool = False) -> None:
        base = 3 * idx
        for c in range(3):
            if atomic:
                buf.atomic_add(base + c, vec[c])
            else:
                buf[base + c] = buf[base + c] + vec[c]

    with b.for_("l", b.tid(), n_links, step=b.bdim()) as l_idx:
        qi = b.let("qi", d_link_qm_local[l_idx])
        mm_sys = b.let("mm_sys", d_link_mm_sys[l_idx])
        fl0, fl1, fl2 = load3(d_f_qm_ev, n_qm + l_idx)
        flx, fly, flz = b.let("flx", fl0), b.let("fly", fl1), b.let("flz", fl2)
        alpha = b.let("alpha", d_link_alpha[l_idx])
        fmx, fmy, fmz = (
            b.var("fmx", "f64", 0.0),
            b.var("fmy", "f64", 0.0),
            b.var("fmz", "f64", 0.0),
        )
        with b.if_(link_use_scale.ne(0)) as br_sc:
            b.assign(fmx, alpha * flx)
            b.assign(fmy, alpha * fly)
            b.assign(fmz, alpha * flz)
        with br_sc.else_():
            r_v = b.let("r_v", d_link_r[l_idx])
            ir = b.let("inv_r", (r_v > 1e-12).select(1.0 / r_v.max(1e-30), 0.0))
            lu = load3(d_link_u, l_idx)
            ux, uy, uz = (
                b.let("ux", lu[0] * ir),
                b.let("uy", lu[1] * ir),
                b.let("uz", lu[2] * ir),
            )
            dot = b.let("dot", dot3((flx, fly, flz), (ux, uy, uz)))
            b.assign(fmx, alpha * (flx - dot * ux))
            b.assign(fmy, alpha * (fly - dot * uy))
            b.assign(fmz, alpha * (flz - dot * uz))
        _add3(d_f_qm_ev, qi, (flx - fmx, fly - fmy, flz - fmz), atomic=True)
        _add3(d_f, mm_sys, (fmx, fmy, fmz))
    b.barrier()

    with b.for_("i", b.tid(), n_qm, step=b.bdim()) as i:
        sys_idx = b.let("sys_idx", d_qm_atoms[i])
        _add3(d_f, sys_idx, load3(d_f_qm_ev, i))
    return b.build()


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
