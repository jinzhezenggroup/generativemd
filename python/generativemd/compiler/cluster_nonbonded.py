"""Pass 5: Hardware-Aware AOT 8x8 Cluster Nonbonded & Canonical PBC Lowering.

Compiles pairwise atomic and rigid multi-site (e.g., 3-site TIP3P/SPC or 4-site
TIP4P/OPC water) nonbonded force fields ahead-of-time (AOT) into standalone CUDA
kernels combining the verified high-throughput GPU optimizations from GenerativeMD:

1. **Zero-SMEM Normalized ``[4/4]`` Minimax Rational Ewald Surrogate** (via Pass 1
   :func:`~generative_compiler.mlip.singularity_surrogate.lower_singularity_surrogate`
   with ``bank_conflict_aware=True``), eliminating 4 KB SMEM tables, 4-way
   ``LDS.128`` bank conflicts, and ``__syncthreads()`` in the pair inner loop.
2. **Single-GPU Canonical 13-Direction Periodic Shift Encoding**
   (``packed = (shift_code << 27) | cj``), deduplicating periodic ghost pairs across
   both orthorhombic and triclinic boxes while updating both ``i`` and ``j`` forces.
3. **Sequential Multi-Site Register Scheduling** (evaluating ``site_j = 0, 1, ...``
   one site at a time with 8-lane subgroup shuffle reductions), keeping live j-site
   coordinates and force accumulators minimal (3 floats instead of ``3 * n_sites``).
4. **Three-Mode ``kEvMode`` Specialization** (``0`` = force-only, ``1`` = virial-only
   for NPT barostat steps without energy math, ``2`` = full energy + virial) paired
   with **CTA-level warp+SMEM tree virial reduction** (1 coalesced 6-lane FP64
   ``atomicAdd`` per thread block).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)

from .singularity_surrogate import (
    CertifiedSingularitySurrogate,
    lower_singularity_surrogate,
)

# Coulomb constant e^2 / (4 * pi * eps_0) in eV * Angstrom.
COULOMB_EV_ANG: float = 14.39964547842567


@dataclass(frozen=True)
class SiteSpec:
    """One interaction site inside an atomic (1-site) or rigid multi-site molecule."""

    name: str
    charge: float
    sigma: float = 0.0
    epsilon: float = 0.0


@dataclass(frozen=True)
class ClusterNonbondedSpec:
    """Physical specification for an AOT-compiled 8x8 cluster nonbonded kernel."""

    name: str
    sites: tuple[SiteSpec, ...]
    rcut: float
    coul_alpha: float = 0.0
    disp_lrc: bool = False
    max_intra_radius: float = 0.0

    def __post_init__(self) -> None:
        if not self.sites:
            raise ValueError("ClusterNonbondedSpec requires at least one SiteSpec")
        if not (math.isfinite(self.rcut) and self.rcut > 0.0):
            raise ValueError(f"rcut must be finite and positive, got {self.rcut}")
        if not (math.isfinite(self.coul_alpha) and self.coul_alpha >= 0.0):
            raise ValueError(
                f"coul_alpha must be finite and >= 0, got {self.coul_alpha}"
            )
        if not (math.isfinite(self.max_intra_radius) and self.max_intra_radius >= 0.0):
            raise ValueError(
                f"max_intra_radius must be finite and >= 0, got {self.max_intra_radius}"
            )


@dataclass(frozen=True)
class ClusterNonbondedPlan:
    """Hardware-aware AOT lowering plan for 8x8 cluster nonbonded CUDA codegen."""

    spec: ClusterNonbondedSpec
    target_arch: str
    tile_i: int
    tile_j: int
    block_threads: int
    k_split: int
    canon_pbc: bool
    live_aabb_prune: bool
    ev_modes: tuple[int, ...]
    coulomb_surrogate: CertifiedSingularitySurrogate | None
    rationale: str


@dataclass(frozen=True)
class ClusterNonbondedArtifact:
    """AOT-compiled standalone CUDA cluster nonbonded shared library and source."""

    out_dir: Path
    cu_path: Path
    so_path: Path
    plan: ClusterNonbondedPlan


def _ewald_direct_force_over_r_fn(
    alpha: float,
) -> typing.Callable[[np.ndarray], np.ndarray]:
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)

    def _fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        u = alpha * r_arr
        erfc_u = np.vectorize(math.erfc)(u)
        return (erfc_u + two_over_sqrt_pi * u * np.exp(-(u * u))) / (r_arr**3)

    return _fn


def _ewald_psi_r2_fn(alpha: float) -> typing.Callable[[np.ndarray], np.ndarray]:
    """Exact singularity-cancelled residual ``Psi(r^2) = -alpha^3 * Phi(alpha^2 * r^2)``."""
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)
    a2 = alpha * alpha
    a3 = a2 * alpha

    def _psi(s: np.ndarray) -> np.ndarray:
        s_arr = np.asarray(s, dtype=np.float64)
        x = a2 * s_arr
        out = np.empty_like(x, dtype=np.float64)
        small = x < 1e-2
        if np.any(small):
            xs = x[small]
            phi = np.zeros_like(xs)
            term = np.ones_like(xs)
            for m in range(10):
                phi += term / float(2 * m + 3)
                term *= -xs / float(m + 1)
            out[small] = -a3 * (2.0 * two_over_sqrt_pi) * phi
        if np.any(~small):
            xl = x[~small]
            u = np.sqrt(xl)
            erf_u = np.vectorize(math.erf)(u)
            phi = (erf_u - two_over_sqrt_pi * u * np.exp(-xl)) / (u * xl)
            out[~small] = -a3 * phi
        return out

    return _psi


def plan_cluster_nonbonded(
    spec: ClusterNonbondedSpec,
    *,
    n_clusters: int = 2400,
    box_h_perp: tuple[float, float, float] = (90.0, 90.0, 90.0),
    skin: float = 1.89,
    target: str | CudaTargetInfo = "sm_120",
    live_regs_per_thread: int = 60,
    allow_canon_pbc: bool = True,
) -> ClusterNonbondedPlan:
    """Select GPU architecture parameters and certified surrogate for 8x8 cluster NB."""
    tinfo = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    block_threads = 128  # 4 warps/CTA -> 8 blocks/SM at 64 regs on sm_90/sm_120
    # Choose k_split so total launched warps saturate the device (~60+ warps/SM across
    # H100/RTX 5090/A100 without starving short-list clusters).
    target_warps = 8192
    if n_clusters <= 0:
        k_split = 1
    elif n_clusters * 4 <= target_warps:
        k_split = 8
    elif n_clusters * 2 <= target_warps:
        k_split = 4
    elif n_clusters <= target_warps:
        k_split = 2
    else:
        k_split = 1

    # Single-GPU canonical 13-direction PBC requires >= 2 cells along every box axis
    # so no cluster pair wraps onto itself across multiple periodic images.
    min_cell_h = spec.rcut + max(skin, 0.0) + 2.0 * spec.max_intra_radius + 4.0
    canon_pbc = bool(
        allow_canon_pbc and all(float(h) >= 2.0 * min_cell_h for h in box_h_perp)
    )

    surrogate: CertifiedSingularitySurrogate | None = None
    if spec.coul_alpha > 0.0 and any(abs(s.charge) > 0.0 for s in spec.sites):
        surrogate = lower_singularity_surrogate(
            _ewald_direct_force_over_r_fn(spec.coul_alpha),
            psi_r2_fn=_ewald_psi_r2_fn(spec.coul_alpha),
            r_min=0.0,
            r_max=spec.rcut,
            pole_order=3,
            pole_coeff=1.0,
            target=tinfo,
            live_regs_per_thread=live_regs_per_thread,
            existing_smem_bytes=1056,
            threads_per_block=block_threads,
            deg_p=4,
            deg_q=4,
            dtype="float32",
            bank_conflict_aware=True,
        )

    rationale = (
        f"8x8 cluster NB on {tinfo.architecture}: k_split={k_split} (n_clusters={n_clusters}), "
        f"canon_pbc={canon_pbc}, sites={len(spec.sites)}, "
        f"surrogate={surrogate.decision.strategy if surrogate else 'none'}."
    )
    return ClusterNonbondedPlan(
        spec=spec,
        target_arch=tinfo.architecture,
        tile_i=8,
        tile_j=8,
        block_threads=block_threads,
        k_split=k_split,
        canon_pbc=canon_pbc,
        live_aabb_prune=True,
        ev_modes=(0, 1, 2),
        coulomb_surrogate=surrogate,
        rationale=rationale,
    )


def _lj_pair_coeffs(
    si: SiteSpec, sj: SiteSpec, rcut: float, disp_lrc: bool
) -> tuple[float, float, float, float]:
    """Lorentz-Berthelot LJ 12-6 coefficients ``(c6, c12, u_rc, f_rc)``."""
    eps = math.sqrt(max(si.epsilon, 0.0) * max(sj.epsilon, 0.0))
    if eps <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    sig = 0.5 * (si.sigma + sj.sigma)
    if sig <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    s6 = sig**6
    c6 = 4.0 * eps * s6
    c12 = 4.0 * eps * s6 * s6
    inv_rc = 1.0 / rcut
    inv_rc6 = inv_rc**6
    u_rc = c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6
    f_rc = (
        0.0
        if disp_lrc
        else (12.0 * c12 * inv_rc6 * inv_rc6 - 6.0 * c6 * inv_rc6) * inv_rc
    )
    return (c6, c12, u_rc, f_rc)


def emit_cluster_nonbonded_cuda(
    plan: ClusterNonbondedPlan,
    *,
    symbol_prefix: str = "gqc_cluster_nb",
) -> str:
    """Emit standalone AOT CUDA C++ for an 8x8 cluster nonbonded multi-site kernel.

    Generates:
    - Zero-SMEM normalized ``[4/4]`` minimax rational Ewald evaluator (when Coulomb active)
    - Canonical 13-direction periodic shift decoder (ortho & triclinic via ``h6``)
    - ``template <int kEvMode, int kSplit>`` kernel with sequential j-site register
      scheduling (``site_j = 0 .. n_sites-1``) and CTA warp+SMEM tree virial reduction
    - ``extern "C"`` entry point ``{symbol_prefix}_eval(...)`` callable via ctypes/C++
    """
    spec = plan.spec
    n_sites = len(spec.sites)
    has_coul = spec.coul_alpha > 0.0 and any(abs(s.charge) > 0.0 for s in spec.sites)
    if has_coul and plan.coulomb_surrogate is not None:
        surr_code = plan.coulomb_surrogate.emit_cuda_rational_struct_and_eval(
            struct_name=f"{symbol_prefix}_EwaldRat",
            fn_name=f"{symbol_prefix}_eval_ewald_g_r3",
        )
    else:
        surr_code = ""

    # Precompute site-pair LJ and qq constants as compile-time FP32 literals.
    site_j_blocks: list[str] = []
    for sj_idx, sj in enumerate(spec.sites):
        inner_i_stmts: list[str] = []
        for si_idx, si in enumerate(spec.sites):
            c6, c12, u_rc, f_rc = _lj_pair_coeffs(si, sj, spec.rcut, spec.disp_lrc)
            qq = COULOMB_EV_ANG * si.charge * sj.charge if has_coul else 0.0
            if c6 == 0.0 and c12 == 0.0 and abs(qq) == 0.0:
                continue
            lj_code = ""
            if c6 != 0.0 or c12 != 0.0:
                if spec.disp_lrc:
                    lj_code = (
                        f"const float inv_r6 = inv_r2 * inv_r2 * inv_r2;\n"
                        f"          const float c6_r6 = {c6:.9e}f * inv_r6;\n"
                        f"          const float c12_r12 = {c12:.9e}f * inv_r6 * inv_r6;\n"
                        f"          f_over_r = (12.0f * c12_r12 - 6.0f * c6_r6) * inv_r2;\n"
                        f"          if constexpr (kEvMode == 2) u_pair = c12_r12 - c6_r6 - {u_rc:.9e}f;\n"
                    )
                else:
                    lj_code = (
                        f"const float inv_r6 = inv_r2 * inv_r2 * inv_r2;\n"
                        f"          const float c6_r6 = {c6:.9e}f * inv_r6;\n"
                        f"          const float c12_r12 = {c12:.9e}f * inv_r6 * inv_r6;\n"
                        f"          f_over_r = (12.0f * c12_r12 - 6.0f * c6_r6) * inv_r2 - {f_rc:.9e}f * inv_r;\n"
                        f"          if constexpr (kEvMode == 2) {{\n"
                        f"            const float r = r2 * inv_r;\n"
                        f"            u_pair = c12_r12 - c6_r6 - {u_rc:.9e}f + (r - {spec.rcut:.9e}f) * {f_rc:.9e}f;\n"
                        f"          }}\n"
                    )
            coul_code = ""
            if abs(qq) > 0.0:
                coul_code = (
                    f"if constexpr (kEvMode < 2) {{\n"
                    f"            const float g_r3 = {symbol_prefix}_eval_ewald_g_r3(ewald_rat, r2, inv_r, inv_r2);\n"
                    f"            f_over_r = fmaf({qq:.9e}f, g_r3, f_over_r);\n"
                    f"          }} else {{\n"
                    f"            const float r = r2 * inv_r;\n"
                    f"            const float ar = {spec.coul_alpha:.9e}f * r;\n"
                    f"            const float erfc_ar = erfcf(ar);\n"
                    f"            const float g_ar = 1.1283791671f * __expf(-ar * ar);\n"
                    f"            f_over_r = fmaf({qq:.9e}f, (erfc_ar * inv_r2 + g_ar * {spec.coul_alpha:.9e}f * inv_r) * inv_r, f_over_r);\n"
                    f"            u_pair = fmaf({qq:.9e}f, erfc_ar * inv_r, u_pair);\n"
                    f"          }}\n"
                )
            inner_i_stmts.append(
                f"""        {{
          const float dx = xj.x - xi_{si_idx};
          const float dy = xj.y - yi_{si_idx};
          const float dz = xj.z - zi_{si_idx};
          const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
          if (r2 < kRcutSq && r2 > 1e-12f) {{
            const float inv_r = rsqrtf(r2);
            const float inv_r2 = inv_r * inv_r;
            float f_over_r = 0.0f;
            float u_pair = 0.0f;
            {lj_code}{coul_code}
            const float fx = -f_over_r * dx;
            const float fy = -f_over_r * dy;
            const float fz = -f_over_r * dz;
            fi_{si_idx}_x += fx; fi_{si_idx}_y += fy; fi_{si_idx}_z += fz;
            fjx -= fx; fjy -= fy; fjz -= fz;
            if constexpr (kEvMode == 2) {{
              e_acc = fmaf(ev_wt, u_pair, e_acc);
            }}
            if constexpr (kEvMode >= 1) {{
              const float fw = ev_wt * f_over_r;
              const float frx = fw * dx, fry = fw * dy, frz = fw * dz;
              wxx = fmaf(frx, dx, wxx); wyy = fmaf(fry, dy, wyy); wzz = fmaf(frz, dz, wzz);
              wxy = fmaf(frx, dy, wxy); wxz = fmaf(frx, dz, wxz); wyz = fmaf(fry, dz, wyz);
            }}
          }}
        }}"""
            )
        inner_body = "\n".join(inner_i_stmts)
        site_j_blocks.append(
            f"""      // Sequential j-site {sj_idx} ({sj.name}): only 1 float4 coord + 3 j-force regs live.
      {{
        const float4 xj = __ldg(d_site_x + (static_cast<size_t>({sj_idx}) * n_clusters + cj) * 8ULL + j_loc);
        float fjx = 0.0f, fjy = 0.0f, fjz = 0.0f;
        if (act) {{
{inner_body}
        }}
        if (is_half_sym) {{
          #pragma unroll
          for (int off = 4; off >= 1; off >>= 1) {{
            fjx += __shfl_down_sync(submask, fjx, off, 8);
            fjy += __shfl_down_sync(submask, fjy, off, 8);
            fjz += __shfl_down_sync(submask, fjz, off, 8);
          }}
          if (ti == 0 && mol_j >= 0 && (fjx != 0.0f || fjy != 0.0f || fjz != 0.0f)) {{
            const int32_t aj = __ldg(d_mol_atoms + static_cast<size_t>(mol_j) * {n_sites}ULL + {sj_idx}ULL);
            atomicAdd(d_f_f32 + static_cast<size_t>(aj) * 3ULL + 0ULL, fjx);
            atomicAdd(d_f_f32 + static_cast<size_t>(aj) * 3ULL + 1ULL, fjy);
            atomicAdd(d_f_f32 + static_cast<size_t>(aj) * 3ULL + 2ULL, fjz);
          }}
        }}
      }}"""
        )

    load_i_sites = "\n".join(
        f"    const float4 ci_{s} = __ldg(d_site_x + (static_cast<size_t>({s}) * n_clusters + ci) * 8ULL + ti);\n"
        f"    float fi_{s}_x = 0.0f, fi_{s}_y = 0.0f, fi_{s}_z = 0.0f;"
        for s in range(n_sites)
    )
    shift_i_sites = "\n".join(
        f"      const float xi_{s} = ci_{s}.x - shx, yi_{s} = ci_{s}.y - shy, zi_{s} = ci_{s}.z - shz;"
        for s in range(n_sites)
    )
    reduce_store_i = "\n".join(
        f"""    fi_{s}_x += __shfl_down_sync(0xffffffffu, fi_{s}_x, 16);
    fi_{s}_x += __shfl_down_sync(0xffffffffu, fi_{s}_x, 8);
    fi_{s}_y += __shfl_down_sync(0xffffffffu, fi_{s}_y, 16);
    fi_{s}_y += __shfl_down_sync(0xffffffffu, fi_{s}_y, 8);
    fi_{s}_z += __shfl_down_sync(0xffffffffu, fi_{s}_z, 16);
    fi_{s}_z += __shfl_down_sync(0xffffffffu, fi_{s}_z, 8);
    if (g == 0 && mol_i >= 0 && (fi_{s}_x != 0.0f || fi_{s}_y != 0.0f || fi_{s}_z != 0.0f)) {{
      const int32_t ai = __ldg(d_mol_atoms + static_cast<size_t>(mol_i) * {n_sites}ULL + {s}ULL);
      atomicAdd(d_f_f32 + static_cast<size_t>(ai) * 3ULL + 0ULL, fi_{s}_x);
      atomicAdd(d_f_f32 + static_cast<size_t>(ai) * 3ULL + 1ULL, fi_{s}_y);
      atomicAdd(d_f_f32 + static_cast<size_t>(ai) * 3ULL + 2ULL, fi_{s}_z);
    }}"""
        for s in range(n_sites)
    )
    r_cull = spec.rcut + 2.0 * spec.max_intra_radius + 0.05
    rat_param = f"    {symbol_prefix}_EwaldRat ewald_rat,\n" if has_coul else ""
    rat_arg = "ewald_rat, " if has_coul else ""
    rat_init = (
        f"  const auto ewald_rat = make_default_{symbol_prefix}_EwaldRat();\n"
        if has_coul
        else ""
    )

    return f"""// Auto-generated by generative-compiler Pass 5: Hardware-Aware 8x8 Cluster Nonbonded Lowering
// Spec: {spec.name} (sites={n_sites}, rcut={spec.rcut:.4f} A, alpha={spec.coul_alpha:.6f})
// Plan: {plan.rationale}
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

{surr_code}
// Canonical 13-direction periodic shift decoder + 8x8 sequential multi-site cluster kernel.
// kEvMode: 0 = force-only, 1 = virial-only (NPT barostat), 2 = full energy + virial.
template <int kEvMode, int kSplit>
__global__ void __launch_bounds__({plan.block_threads}) {symbol_prefix}_kernel(
    int32_t n_clusters,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const int32_t* __restrict__ d_c2mol,
    const int32_t* __restrict__ d_mol_atoms,
    const float4* __restrict__ d_site_x,
    float h0, float h1, float h2, float h3, float h4, float h5,
    int32_t canon_pbc,
{rat_param}    float* __restrict__ d_f_f32,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6) {{
  constexpr float kRcutSq = {spec.rcut * spec.rcut:.9e}f;
  constexpr float kRCullSq = {r_cull * r_cull:.9e}f;
  constexpr int kNumWarps = {plan.block_threads // 32};

  __shared__ float s_h6[6];
  if (threadIdx.x == 0) {{
    s_h6[0] = h0; s_h6[1] = h1; s_h6[2] = h2;
    s_h6[3] = h3; s_h6[4] = h4; s_h6[5] = h5;
  }}
  __syncthreads();

  const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int32_t ci = warp_id / kSplit;
  const int32_t sp = warp_id % kSplit;
  const int lane = threadIdx.x & 31;
  const int ti = lane & 7;
  const int g = lane >> 3;
  const unsigned submask = 0xFFu << (g * 8);

  float e_acc = 0.0f;
  float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f, wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;

  if (ci < n_clusters) {{
    const int32_t mol_i = __ldg(d_c2mol + ci * 8 + ti);
{load_i_sites}
    const int32_t beg = __ldg(d_row_ptr + ci);
    const int32_t end = __ldg(d_row_ptr + ci + 1);

    for (int32_t e = beg + sp; e < end; e += kSplit) {{
      int32_t cj;
      int32_t sc = 13;
      float shx = 0.0f, shy = 0.0f, shz = 0.0f;
      if (canon_pbc != 0) {{
        const uint32_t packed = static_cast<uint32_t>(__ldg(d_col_idx + e));
        cj = static_cast<int32_t>(packed & 0x07FFFFFFu);
        sc = static_cast<int32_t>(packed >> 27);
        if (sc != 13) {{
          const float sx = static_cast<float>(sc / 9 - 1);
          const float sy = static_cast<float>((sc / 3) % 3 - 1);
          const float sz = static_cast<float>(sc % 3 - 1);
          shx = fmaf(sx, s_h6[0], fmaf(sy, s_h6[3], sz * s_h6[4]));
          shy = fmaf(sy, s_h6[1], sz * s_h6[5]);
          shz = sz * s_h6[2];
        }}
      }} else {{
        cj = __ldg(d_col_idx + e);
      }}
      const bool is_self = (cj == ci && sc == 13);
      const bool is_half_sym = (cj < n_clusters) && !is_self;
      const float ev_wt = is_half_sym ? 1.0f : 0.5f;
{shift_i_sites}

      #pragma unroll
      for (int sw = 0; sw < 2; ++sw) {{
        const int j_loc = g + sw * 4;
        const float4 xj0 = __ldg(d_site_x + static_cast<size_t>(cj) * 8ULL + j_loc);
        const float d0x = xj0.x - xi_0;
        const float d0y = xj0.y - yi_0;
        const float d0z = xj0.z - zi_0;
        const float r2_0 = fmaf(d0x, d0x, fmaf(d0y, d0y, d0z * d0z));
        const bool act = (mol_i >= 0) && !(is_self && ti == j_loc) && (r2_0 < kRCullSq);
        const unsigned m = __ballot_sync(0xffffffffu, act);
        const unsigned gm = (m >> (g * 8)) & 0xFFu;
        if (gm == 0u) continue;
        const int32_t mol_j = (ti == 0) ? __ldg(d_c2mol + cj * 8 + j_loc) : -1;
{chr(10).join(site_j_blocks)}
      }}
    }}
{reduce_store_i}
  }}

  // Uniform-exit warp + CTA SMEM tree reduction for PE and 6-component virial.
  if constexpr (kEvMode == 2) {{
    double pe_v = static_cast<double>(e_acc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {{
      pe_v += __shfl_down_sync(0xffffffffu, pe_v, off);
    }}
    __shared__ double s_pe[kNumWarps];
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_pe[wid] = pe_v;
    __syncthreads();
    if (threadIdx.x == 0 && d_pe != nullptr) {{
      double tot = 0.0;
      #pragma unroll
      for (int w = 0; w < kNumWarps; ++w) tot += s_pe[w];
      if (tot != 0.0) atomicAdd(d_pe, tot);
    }}
  }}
  if constexpr (kEvMode >= 1) {{
    double cv0 = static_cast<double>(wxx), cv1 = static_cast<double>(wyy), cv2 = static_cast<double>(wzz);
    double cv3 = static_cast<double>(wxy), cv4 = static_cast<double>(wxz), cv5 = static_cast<double>(wyz);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {{
      cv0 += __shfl_down_sync(0xffffffffu, cv0, off);
      cv1 += __shfl_down_sync(0xffffffffu, cv1, off);
      cv2 += __shfl_down_sync(0xffffffffu, cv2, off);
      cv3 += __shfl_down_sync(0xffffffffu, cv3, off);
      cv4 += __shfl_down_sync(0xffffffffu, cv4, off);
      cv5 += __shfl_down_sync(0xffffffffu, cv5, off);
    }}
    __shared__ double s_vir[kNumWarps][6];
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {{
      s_vir[wid][0] = cv0; s_vir[wid][1] = cv1; s_vir[wid][2] = cv2;
      s_vir[wid][3] = cv3; s_vir[wid][4] = cv4; s_vir[wid][5] = cv5;
    }}
    __syncthreads();
    if (threadIdx.x < 6 && d_vir6 != nullptr) {{
      double tot = 0.0;
      #pragma unroll
      for (int w = 0; w < kNumWarps; ++w) tot += s_vir[w][threadIdx.x];
      if (tot != 0.0) atomicAdd(d_vir6 + threadIdx.x, tot);
    }}
  }}
}}

extern "C" int {symbol_prefix}_eval(
    int32_t n_clusters,
    int32_t n_atoms,
    int32_t n_pairs,
    int32_t ev_mode,
    int32_t canon_pbc,
    const int32_t* h_row_ptr,
    const int32_t* h_col_idx,
    const int32_t* h_c2mol,
    const int32_t* h_mol_atoms,
    const float* h_site_x4,
    const float* h_h6,
    float* h_f_out,
    double* h_pe_out,
    double* h_vir6_out) {{
  if (n_clusters <= 0 || n_atoms <= 0) return 0;
{rat_init}  int32_t *d_rp = nullptr, *d_ci = nullptr, *d_c2m = nullptr, *d_ma = nullptr;
  float4* d_sx = nullptr;
  float* d_f = nullptr;
  double *d_pe = nullptr, *d_vir = nullptr;
  const size_t n_mol_slots = static_cast<size_t>(n_clusters) * 8ULL;
  const size_t n_site_slots = static_cast<size_t>({n_sites}) * n_mol_slots;
  if (cudaMalloc(&d_rp, static_cast<size_t>(n_clusters + 1) * sizeof(int32_t)) != cudaSuccess) return -1;
  if (cudaMalloc(&d_ci, static_cast<size_t>(n_pairs > 0 ? n_pairs : 1) * sizeof(int32_t)) != cudaSuccess) return -2;
  if (cudaMalloc(&d_c2m, n_mol_slots * sizeof(int32_t)) != cudaSuccess) return -3;
  if (cudaMalloc(&d_ma, static_cast<size_t>(n_atoms) * sizeof(int32_t)) != cudaSuccess) return -4;
  if (cudaMalloc(&d_sx, n_site_slots * sizeof(float4)) != cudaSuccess) return -5;
  if (cudaMalloc(&d_f, static_cast<size_t>(n_atoms) * 3ULL * sizeof(float)) != cudaSuccess) return -6;
  if (cudaMalloc(&d_pe, sizeof(double)) != cudaSuccess) return -7;
  if (cudaMalloc(&d_vir, 6ULL * sizeof(double)) != cudaSuccess) return -8;

  cudaMemcpy(d_rp, h_row_ptr, static_cast<size_t>(n_clusters + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
  if (n_pairs > 0) cudaMemcpy(d_ci, h_col_idx, static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_c2m, h_c2mol, n_mol_slots * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ma, h_mol_atoms, static_cast<size_t>(n_atoms) * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_sx, h_site_x4, n_site_slots * sizeof(float4), cudaMemcpyHostToDevice);
  cudaMemset(d_f, 0, static_cast<size_t>(n_atoms) * 3ULL * sizeof(float));
  cudaMemset(d_pe, 0, sizeof(double));
  cudaMemset(d_vir, 0, 6ULL * sizeof(double));

  constexpr int kSplit = {plan.k_split};
  const int n_warps = n_clusters * kSplit;
  const int warps_per_blk = {plan.block_threads // 32};
  const int blocks = (n_warps + warps_per_blk - 1) / warps_per_blk;
  if (ev_mode == 0) {{
    {symbol_prefix}_kernel<0, kSplit><<<blocks, {plan.block_threads}>>>(
        n_clusters, d_rp, d_ci, d_c2m, d_ma, d_sx,
        h_h6[0], h_h6[1], h_h6[2], h_h6[3], h_h6[4], h_h6[5],
        canon_pbc, {rat_arg}d_f, nullptr, nullptr);
  }} else if (ev_mode == 1) {{
    {symbol_prefix}_kernel<1, kSplit><<<blocks, {plan.block_threads}>>>(
        n_clusters, d_rp, d_ci, d_c2m, d_ma, d_sx,
        h_h6[0], h_h6[1], h_h6[2], h_h6[3], h_h6[4], h_h6[5],
        canon_pbc, {rat_arg}d_f, nullptr, d_vir);
  }} else {{
    {symbol_prefix}_kernel<2, kSplit><<<blocks, {plan.block_threads}>>>(
        n_clusters, d_rp, d_ci, d_c2m, d_ma, d_sx,
        h_h6[0], h_h6[1], h_h6[2], h_h6[3], h_h6[4], h_h6[5],
        canon_pbc, {rat_arg}d_f, d_pe, d_vir);
  }}
  const cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) {{
    cudaMemcpy(h_f_out, d_f, static_cast<size_t>(n_atoms) * 3ULL * sizeof(float), cudaMemcpyDeviceToHost);
    if (h_pe_out != nullptr) cudaMemcpy(h_pe_out, d_pe, sizeof(double), cudaMemcpyDeviceToHost);
    if (h_vir6_out != nullptr) cudaMemcpy(h_vir6_out, d_vir, 6ULL * sizeof(double), cudaMemcpyDeviceToHost);
  }}
  cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_c2m); cudaFree(d_ma);
  cudaFree(d_sx); cudaFree(d_f); cudaFree(d_pe); cudaFree(d_vir);
  return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}}
"""


def compile_cluster_nonbonded_cuda_bundle(
    plan: ClusterNonbondedPlan,
    out_dir: str | Path,
    *,
    cuda_archs: typing.Sequence[str] = ("120",),
    nvcc: str = "nvcc",
    symbol_prefix: str = "gqc_cluster_nb",
) -> ClusterNonbondedArtifact:
    """AOT-compile a :class:`ClusterNonbondedPlan` into a standalone CUDA ``.so``."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cu_path = target_dir / f"{symbol_prefix}.cu"
    so_path = target_dir / f"{symbol_prefix}.so"
    cu_path.write_text(
        emit_cluster_nonbonded_cuda(plan, symbol_prefix=symbol_prefix),
        encoding="utf-8",
    )
    nvcc_bin = shutil.which(nvcc) or nvcc
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in cuda_archs)
    gencode_flags: list[str] = []
    for arch in compile_archs:
        sm = arch.removeprefix("sm_")
        gencode_flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
    cmd = [
        nvcc_bin,
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        *gencode_flags,
        "-o",
        str(so_path),
        str(cu_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc failed compiling {cu_path} (exit {proc.returncode}):\n{proc.stderr}"
        )
    return ClusterNonbondedArtifact(
        out_dir=target_dir,
        cu_path=cu_path,
        so_path=so_path,
        plan=plan,
    )


__all__ = [
    "COULOMB_EV_ANG",
    "ClusterNonbondedArtifact",
    "ClusterNonbondedPlan",
    "ClusterNonbondedSpec",
    "SiteSpec",
    "compile_cluster_nonbonded_cuda_bundle",
    "emit_cluster_nonbonded_cuda",
    "plan_cluster_nonbonded",
]
