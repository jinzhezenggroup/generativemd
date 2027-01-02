"""Live Introspection & Auto-Generated Supported-Methods Catalog (`generativemd.catalog`).

Eliminates manual maintenance of supported-potential, analyzer, collective-variable,
enhanced-sampling, and integrator tables across Sphinx / Read the Docs and `README.md`:

  1. **Potentials (`generativemd.potentials`)**: AST-parses every module registered in
     `POTENTIAL_MODULES` (without importing optional `generativeqc` / `torch` dependencies
     on Read the Docs), automatically extracting built-in `*_PRESETS` keys, loader entry
     functions, and docstrings.
  2. **Post-Processing Analyzers (`generativemd.analysis`)**: Live-introspects every
     `@register_analyzer` entry in `_ANALYZER_REGISTRY`, its `gmd.<fn>` symbol, parameters,
     and docstring summary.
  3. **Collective Variables (`generativemd.cv.CV`) & Biases (`generativemd.sampling.BiasPotential`)**:
     Live-introspects `@classmethod` constructors on `CV` and concrete `BiasPotential`
     subclasses.
  4. **Integrators, Quantum `PIMD` Modes, Rigid Constraints & Ecosystem Formats**:
     Live-introspects `Integrator` subclasses and built-in format readers.

Used directly at Sphinx build time via `docs/conf.py` (`{gmd-catalog}` directive +
MyST `{{ n_potentials }}` substitutions) and via `gmd-py sync-docs` for `README.md`.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from . import potentials as _potentials_pkg
from .core import simulation as _sim_mod
from .core.jax_adapters import JAX_ADAPTERS
from .core.torch_adapters import TORCH_ADAPTERS
from .sampling import bias as _sampling_mod
from .sampling import cv as _cv_mod
from .sampling import plumed as _plumed_mod  # noqa: F401 - register PlumedBias subclass
from .workflows import analysis as _analysis_mod

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

README_START_MARKER = "<!-- GMD-AUTO-CATALOG:START -->"
README_END_MARKER = "<!-- GMD-AUTO-CATALOG:END -->"


@dataclass(frozen=True)
class PotentialCatalogEntry:
    """Introspected metadata for a canonical potential frontend module."""

    name: str
    module: str
    loader_fn: str
    category: str  # "mlip" | "pairwise" | "manybody"
    presets: tuple[str, ...]
    input_spec_en: str
    input_spec_zh: str
    summary_en: str
    summary_zh: str


@dataclass(frozen=True)
class AnalyzerCatalogEntry:
    """Introspected metadata for a registered trajectory analyzer."""

    key: str
    func_name: str
    params: tuple[str, ...]
    summary_en: str
    summary_zh: str


@dataclass(frozen=True)
class ClassMethodCatalogEntry:
    """Introspected metadata for a CV constructor, BiasPotential, or Integrator."""

    symbol: str
    signature: str
    summary_en: str
    summary_zh: str


@dataclass(frozen=True)
class CompiledKernelGroupEntry:
    """Introspected metadata for one build-time compiled kernel codegen group."""

    target: str
    spec_module: str
    ir_layer: str
    kernel_count: int
    headers: tuple[str, ...]
    hardware_targets: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class CApiFunctionEntry:
    """Introspected public C ABI function declaration from ``include/generativemd/gmd_*.h``."""

    header: str
    name: str
    return_type: str
    params: str


@dataclass(frozen=True)
class CApiHeaderEntry:
    """Introspected summary of one public C ABI header under ``include/generativemd/``."""

    header: str
    summary: str
    functions: tuple[CApiFunctionEntry, ...]
    structs: tuple[str, ...]
    handles: tuple[str, ...]
    enum_count: int


@dataclass(frozen=True)
class CliOptionEntry:
    """Introspected CLI flag or positional argument."""

    flags: tuple[str, ...]
    metavar: str
    default: str
    choices: tuple[str, ...]
    help: str


@dataclass(frozen=True)
class CliSubcommandEntry:
    """Introspected ``gmd-py`` subcommand."""

    name: str
    help: str
    options: tuple[CliOptionEntry, ...]


@dataclass(frozen=True)
class TomlKeyEntry:
    """Introspected ``gmd.toml`` configuration key from ``src/engine/gmd_toml_runner.cpp``."""

    section: str
    key: str
    aliases: tuple[str, ...]
    default: str
    description: str


# Curated bilingual enrichment (`name ;; cat ;; spec_en ;; spec_zh ;; sum_en ;; sum_zh`).
# `@PJ`/`@XC` expand to shared preset/JSON specs; unlisted modules fall back to AST metadata.
_SPEC_SHORTCUTS = {
    "@PJ": ("preset or JSON", "预设名或 JSON"),
    "@XC": ("XC preset or JSON", "泛函预设名或 JSON"),
}
_POTENTIAL_HINT_TABLE = r"""
deepmd ;; mlip ;; `.pt`, `.pth`, `.pt2`, `.dp`, `.pb`, `.json`, `.jax` (`head=...` for multi-task) ;; `.pt` / `.pth` / `.pt2` / `.dp` / `.pb` / `.json`（多任务传 `head=...`） ;; Unified DeePMD-kit frontend auto-detecting single- & multi-task DPA4C, DPA4, DPA-4.5, DPA3, `se_atten_v2`, and `se_e2_a` (incl. zero-TF `.pb`) ;; 统一 DeePMD 前端：自动识别单任务与多任务 `DPA4C`、`DPA4`、`DPA-4.5`、`DPA3`、`se_atten_v2` 与 `se_e2_a`（含零 TF 依赖 `.pb` 直载）
nep ;; mlip ;; `nep.txt` (NEP3 / NEP4 / NEP89) ;; `nep.txt`（NEP3 / NEP4 / NEP89） ;; Neuroevolution Potential (Chebyshev radial + Legendre $L \le 4$ + 5-body descriptors) ;; 神经演化势（Chebyshev 径向基 + Legendre $L \le 4$ 三体 + 五体描述符）
lj ;; pairwise ;; @PJ ;; @PJ ;; CSR-spline-fused shifted / $C^2$-switched 12-6 Lennard-Jones pair potential ;; 编译器 CSR 样条融合 12-6 Lennard-Jones 对势
mie ;; pairwise ;; @PJ ;; @PJ ;; Generalized $(\gamma_r, \gamma_a)$ Mie potential (SAFT-$\gamma$ fluids & Class-II `9-6`) ;; 广义 $(\gamma_r, \gamma_a)$ Mie 势（SAFT-$\gamma$ 粗粒化流体与 Class-II `9-6`）
buckingham ;; pairwise ;; @PJ ;; @PJ ;; Buckingham & Born-Mayer-Huggins / Tosi-Fumi / BKS oxide & molten-salt potential ;; Buckingham / Tosi-Fumi 熔盐 / BKS 氧化物离子短程势
morse ;; pairwise ;; @PJ ;; @PJ ;; Anharmonic Morse pair potential with smooth cutoff switch ;; 带 $C^2$ 截断开关的非谐 Morse 金属/键伸缩对势
yukawa ;; pairwise ;; @PJ ;; @PJ ;; Yukawa / Debye-Hückel screened electrostatic potential $\frac{A_{ij}}{r}e^{-\kappa r}$ ;; Yukawa / Debye-Hückel 胶体与等离子体屏蔽静电势
zbl ;; pairwise ;; `species=[...]`, `r_inner`, `rcut` ;; `species=[...]`, `r_inner`, `rcut` ;; Universal 118-element Ziegler-Biersack-Littmark screened nuclear repulsion ;; 全 118 元素 ZBL 高能辐照级联短程屏蔽核排斥势
born_mayer_tt ;; pairwise ;; @PJ ;; @PJ ;; DMFF / SAPT Born-Mayer repulsion $A e^{-Br}$ + Tang-Toennies damped $C_6/C_8/C_{10}$ dispersion ;; DMFF / SAPT 指数排斥 + Tang-Toennies 阻尼 $C_6/C_8/C_{10}$ 多极色散势
sw ;; manybody ;; preset or `.sw` ;; 预设名或 `.sw` ;; Exact $O(E)$ rank-0/1/2 moment-contracted 2+3-body Stillinger-Weber ;; 精确 $O(E)$ 张量矩收缩 Stillinger-Weber 二体+三体势
eam ;; manybody ;; preset or `.eam.alloy` ;; 预设名或 `.eam.alloy` ;; Embedded-Atom Method (`eam/alloy` cubic splines) ;; 嵌入原子法多金属合金势（`.eam.alloy` 三次样条）
eam_fs ;; manybody ;; preset or `.eam.fs` ;; 预设名或 `.eam.fs` ;; Finnis-Sinclair pair-specific $\rho_{\beta\alpha}(r)$ EAM & Sutton-Chen metals ;; Finnis-Sinclair 对特化电子密度过渡金属势与 Sutton-Chen 势
meam ;; manybody ;; @PJ ;; @PJ ;; Exact $O(E)$ rank-0/1/2/3 angular-density Baskes Modified EAM (`t1, t2, t3`) ;; 精确 $O(E)$ 0–3 阶角向电子密度修正嵌入原子势（Baskes MEAM）
vashishta ;; manybody ;; preset or `.vashishta` / JSON ;; 预设名或 `.vashishta` / JSON ;; Exact $O(E)$ Legendre-decomposed Vashishta 2+3-body oxide/ceramic/glass potential ;; 精确 $O(E)$ Vashishta 氧化物/陶瓷/玻璃二体+三体势
tersoff ;; manybody ;; preset or `.tersoff` ;; 预设名或 `.tersoff` ;; Exact $O(E)$ Tersoff covalent bond-order potential ;; 精确 $O(E)$ Tersoff 共价半导体键级势
rebo ;; manybody ;; @PJ ;; @PJ ;; Exact $O(E)$ 2nd-generation Brenner REBO hydrocarbon potential + Stuart AIREBO LJ ;; 精确 $O(E)$ 二代 Brenner REBO 碳氢反应键级势 + Stuart AIREBO 分子间 LJ
reaxff ;; manybody ;; preset or `ffield.reax` ;; 预设名或 `ffield.reax` ;; Differentiable $O(E)$ Reactive Force Field (bond order, over/under-coord, valence, EEM) ;; 可微 $O(E)$ ReaxFF 反应力场（连续键级、过/欠配位、价角扭转与 EEM 电荷均衡）
dftd3 ;; dispersion ;; @XC ;; @XC ;; Grimme `DFT-D3(BJ / zero)` coordination-weighted $C_6/C_8$ + $O(E)$ ATM 3-body dispersion ;; Grimme `DFT-D3(BJ / zero)` 配位数加权 $C_6/C_8$ 与 $O(E)$ ATM 三体色散修正
dftd4 ;; dispersion ;; @XC ;; @XC ;; Grimme `DFT-D4(BJ-EEQ + ATM)` partial-charge-scaled $\zeta(q_A)$ + $O(E)$ ATM dispersion ;; Grimme `DFT-D4(BJ-EEQ + ATM)` 原子电荷极化率缩放与 $O(E)$ ATM 三体色散修正
"""

_TOML_DESC_TABLE = """
[system]
file: Path to structure file (resolved relative to the TOML directory)
topology: Optional GROMACS `.top` or AMBER `.prmtop` molecular topology path
format: Optional explicit format override (`extxyz`, `poscar`, `lammps_data`, `gro`, `amber`)
elements: Element symbols mapping numeric LAMMPS atom types `1..K` (e.g. `["O", "H"]`)
pbc: Periodic boundary flags (`bool` or `[bx, by, bz]`)
box: Override box lengths `[Lx, Ly, Lz]` or `[Lx, Ly, Lz, xy, xz, yz]` in Å
tilt: LAMMPS upper-triangular triclinic tilt factors `[xy, xz, yz]` in Å
cell: General 3×3 lattice row-vector matrix in Å (auto-canonicalized)
[potential]
bundle: Primary compiled `.so` potential bundle path
models: Array of additive compiled `.so` bundles (e.g. `["mlip.so", "zbl.so"]`)
weights: Optional explicit `.weights.bin` path for the primary bundle
nb_rcut: Classical nonbonded real-space cutoff in Å
coul_alpha: DSF / Ewald electrostatic damping parameter α in 1/Å
nonbonded: Enable or disable classical LJ + Coulomb evaluation
constraints: Holonomic rigid bond constraints (`none`, `water`, `h-bonds`, `all-bonds`)
coul_method: Electrostatics method (`dsf` or `pme` / `ewald`)
pme_grid_spacing: Smooth PME 3D FFT grid spacing in Å
disp_lrc: Enable analytical isotropic long-range LJ dispersion tail correction
lj_form: Lennard-Jones functional form (`12-6` or Class-II `9-6`)
comb_rule: LJ combination rule (`lorentz-berthelot`, `geometric`, or `sixthpower`)
skin: Verlet neighbor-list skin buffer in Å
[execution]
device: Execution backend (`auto`, `cuda`, or `cpu`)
threads: OpenMP CPU threads per process (`0` = all cores)
gpus: Single-node multi-GPU slab DD device ordinal list (e.g. `[0, 1]`)
[distributed]
backend: Multi-node communicator (`auto`, `mpi`, `tcp`, or `loopback`)
grid: Explicit 3D brick DD processor grid `[Px, Py, Pz]` (`[0, 0, 0]` = auto)
halo_layers: Multi-hop ghost halo multiplier `L` (`r_halo = L * r_cut + skin`)
[[stage]] (MD & Minimization)
name: Stage label for logging and progress reporting
ensemble: Stage mode (`minimize`, `nve`, `nvt_csvr`, `nvt_langevin`, `npt_crescale`, `thermal_nemd`, `pimd`, `rpmd`, `trpmd`, `cmd`)
traj: Output trajectory path (`.extxyz`, `.xyz`, or binary `.dcd`)
traj_every: Trajectory frame output stride in steps
dump: Inline trajectory table `{ file = "...", every = 100 }`
dump_forces: ASCII output file for final-step atomic forces (`id fx fy fz`)
steps: Production MD or minimization step count
warmup: Warmup steps executed prior to production timing
dt_fs: Integration timestep in fs
temp: Target temperature in K
tau_fs: Thermostat coupling time in fs
init_temp: Initial velocity temperature in K (`<0` keeps velocities; `0` zeroes velocities)
zero_vel: Set initial velocities to zero before starting the stage
press_bar: Target pressure in bar (scalar, `[Pxy, Pz]`, `[Px, Py, Pz]`, or 6-component tensor)
barostat_mode: Barostat coupling (`isotropic`, `semiisotropic`, `anisotropic`, `triclinic`)
surface_tension: Total box surface tension γ in mN/m for semi-isotropic NPT
tau_p_fs: Barostat relaxation time in fs
compressibility: Isothermal compressibility in 1/bar
fmax: Maximum atomic force convergence threshold in eV/Å (`minimize`)
max_step: Maximum per-step atomic displacement in Å (`minimize`)
min_style: Minimization algorithm (`fire`, `cg`, or `lbfgs`)
pmax_bar: Cell stress convergence tolerance in bar when `relax_cell` is active
lbfgs_memory: L-BFGS history depth `m` when `min_style = "lbfgs"`
relax_cell: Cell relaxation mask (`false`, `true`/`iso`, `aniso`, `xy`, `z`, `triclinic`, or 3/6 bool array)
relax_cell_couple: Cell relaxation coupling (`none`/`aniso`, `iso`, or `xy`)
seed: Deterministic RNG seed
thermo_every: Thermodynamic summary logging stride in steps (`0` disables)
check_every: Neighbor-list skin displacement check stride in steps
virial: Compute full 6-component virial tensor on thermo steps
progress_every_steps: Emit flushed step/rate/ETA progress line every `K` steps (`0` disables)
[[stage]] (thermal_nemd)
axis: Heat-transport axis (`x`, `y`, or `z`)
geometry: Bath geometry (`symmetric_periodic` or `fixed_ends`)
dynamic_slabs: Assign bath slabs dynamically by coordinate (`true` for fluids, `false` for crystals)
n_bins: Number of spatial temperature-profile bins along `axis`
bath_width_frac: Fractional width of hot and cold Langevin bath slabs
fix_width_frac: Fractional width of fixed end walls when `geometry = "fixed_ends"`
temp_hot: Hot bath target temperature in K
temp_cold: Cold bath target temperature in K
tau_fs: Langevin bath coupling time in fs
dt_fs: Integration timestep in fs
warmup: Steady-state thermal-gradient warmup steps
steps: Production averaging steps
sample_every: Temperature-bin and cumulative heat-work sampling stride
check_every: Neighbor-list skin check stride
seed: Deterministic RNG seed
progress_every_steps: Progress/ETA reporting stride in steps (`0` disables)
[[stage]] (pimd / rpmd / trpmd / cmd)
n_beads: Number of imaginary-time Trotter ring-polymer beads `P`
cmd_gamma: PA-CMD adiabatic frequency separation factor γ_ad
"""

_POTENTIAL_HINTS: dict[str, tuple[str, str, str, str, str]] = {}
for _ln in _POTENTIAL_HINT_TABLE.strip().splitlines():
    _nm, _cat, _se, _sz, _ue, _uz = (p.strip() for p in _ln.split(" ;; "))
    if _se in _SPEC_SHORTCUTS:
        _se, _sz = _SPEC_SHORTCUTS[_se]
    _POTENTIAL_HINTS[_nm] = (_cat, _se, _sz, _ue, _uz)

_TOML_KEY_DESCRIPTIONS: dict[str, dict[str, str]] = {}
_cur_sec = ""
for _ln in _TOML_DESC_TABLE.strip().splitlines():
    if _ln.startswith("["):
        _cur_sec = _ln.strip()
        _TOML_KEY_DESCRIPTIONS[_cur_sec] = {}
    elif ": " in _ln:
        _k, _d = _ln.split(": ", 1)
        _TOML_KEY_DESCRIPTIONS[_cur_sec][_k.strip()] = _d.strip()

_ANALYZER_ZH: dict[str, str] = {
    "adf": "第一配位壳层键角分布 $P(\\theta)$",
    "density_profile": "平面质量/数密度/电荷密度剖面与 1D 泊松静电势 $\\Phi(z)$ [V]",
    "hbonds": "几何 $\\text{D–H}\\cdots\\text{A}$ 氢键网络计数与寿命自相关 $C_{\\text{HB}}(t)$",
    "ionic_conductivity": "Green-Kubo 集体离子电导率 $\\sigma_{\\text{GK}}$、Nernst-Einstein $\\sigma_{\\text{NE}}$ [S/m] 与 Haven 比 $H_R$",
    "ir_spectrum": "电荷流偶极导数傅里叶红外吸收光谱 $I(\\nu)$",
    "msd": "解周期均方位移 $\\text{MSD}(t)$、自扩散系数 $D$ [cm$^2$/s] 与非高斯笼效应参数 $\\alpha_2(t)$",
    "rdf": "偏径向分布函数 $g_{\\alpha\\beta}(r)$ 与运行配位数 $N_{\\alpha\\beta}(r)$",
    "rmsd": "Kabsch 最优刚体对齐 $\\text{RMSD}(t)$ 与逐原子涨落 $\\text{RMSF}_i$ [$\\text{\\AA}$]",
    "shape": "回转张量本征值、回转半径 $R_g(t)$、非球度与相对各向异性 $\\kappa^2$",
    "sq": "X 射线/中子衍射静态结构因子 $S(q)$（$q \\in \\text{\\AA}^{-1}$）",
    "steinhardt": "旋转不变键取向序参量 $Q_l$ 与近邻平均 $\\bar{Q}_l$（$l=4,6$）",
    "vdos": "FFT 速度自相关 $\\text{VACF}(t)$ 与振动声子态密度 $\\text{VDOS}(\\nu)$ [THz / cm$^{-1}$]",
    "viscosity": "Green-Kubo 应力张量自相关剪切粘度 $\\eta(t)$ [mPa$\\cdot$s]",
}
_INLINE_CODEGEN_SUMMARIES = {
    "particle_mesh": "Smooth Particle-Mesh Ewald (B-spline spread, charge gather, reciprocal-space force/virial)",
    "constraints": "Holonomic rigid constraints (analytic 3-site SETTLE & coupled-cluster RATTLE/SHAKE)",
}
_CATEGORY_META = {
    "mlip": ("Machine-Learning Interatomic Potentials (MLIPs)", "MLIP"),
    "pairwise": ("Pairwise Empirical Force Fields", "Pairwise FF"),
    "manybody": ("Many-Body & Reactive Force Fields", "Many-Body FF"),
    "dispersion": ("DFT Dispersion Corrections", "Dispersion"),
}
_ARCH_ONLY_MLIPS = frozenset(
    {
        "allegro",
        "ani",
        "eqv2",
        "esen",
        "grace",
        "mattersim",
        "nequip",
        "painn",
        "pet",
        "uma",
    }
)


# ---------------------------------------------------------------------------
# Shared AST, path, and Markdown formatting helpers
# ---------------------------------------------------------------------------
def _repo_root(repo_root: str | Path | None = None) -> Path:
    """Resolve the repository root containing ``python/``, ``include/``, and ``src/``."""
    return (
        Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    )


def _first_doc_line(doc: str | None) -> str:
    return next(
        (s.rstrip(".") for ln in (doc or "").strip().splitlines() if (s := ln.strip())),
        "",
    )


def _const_str(node: ast.AST | None) -> str | None:
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else None
    )


def _ast_assign(node: ast.stmt) -> tuple[str, ast.AST | None]:
    """Return `(name, value)` for single-name `Assign`/`AnnAssign`, else `('', None)`."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        t = node.targets[0]
        return (t.id, node.value) if isinstance(t, ast.Name) else ("", None)
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id, node.value
    return "", None


def _parse_py(py_path: Path) -> ast.Module:
    return ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))


def _ast_presets(tree: ast.Module) -> tuple[str, ...]:
    """Extract string keys from top-level `*_PRESETS` / `*_SPECS` / `*_TABLE` dicts."""
    out: list[str] = []
    for node in tree.body:
        name, val = _ast_assign(node)
        if name.endswith(("PRESETS", "_SPECS", "_TABLE")) and isinstance(val, ast.Dict):
            out.extend(s for k in val.keys if (s := _const_str(k)) and s not in out)
    return tuple(out)


def _safe_unparse(node: ast.AST, fallback: str = "") -> str:
    try:
        return ast.unparse(node)
    except (ValueError, TypeError, AttributeError):
        return fallback


def _code_join(
    items: Sequence[str],
    *,
    limit: int | None = None,
    quote: bool = False,
    empty: str = "—",
) -> str:
    """Format items as inline-code comma list with optional truncation count."""
    if not items:
        return empty
    fmt = (lambda x: f'`"{x}"`') if quote else (lambda x: f"`{x}`")
    if limit is not None and len(items) > limit:
        return f"{', '.join(fmt(x) for x in items[:limit])}, … ({len(items)})"
    return ", ".join(fmt(x) for x in items)


def _esc(text: str) -> str:
    return text.replace("|", "\\|")


def _md_table(header_spec: str, rows: Iterable[str], *, align: str = "") -> str:
    """Render a GFM Markdown table from `' | '`-delimited header string and row lines."""
    headers = [h.strip() for h in header_spec.split(" | ")]
    sep = [a.strip() for a in align.split(" | ")] if align else [":---"] * len(headers)
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(sep) + " |",
            *(f"| {r} |" for r in rows),
        ]
    )


# ---------------------------------------------------------------------------
# Discovery: potentials, analyzers, CVs, biases, integrators
# ---------------------------------------------------------------------------
def _ast_extract_presets_and_loader(py_path: Path) -> tuple[str, tuple[str, ...], str]:
    tree = _parse_py(py_path)
    loader = ""
    for n in tree.body:
        if (
            isinstance(n, ast.FunctionDef)
            and "load_and_trace" in n.name
            and (not loader or not n.name.startswith("_"))
        ):
            loader = n.name
    return _first_doc_line(ast.get_docstring(tree)), _ast_presets(tree), loader


def discover_potentials() -> tuple[PotentialCatalogEntry, ...]:
    """Introspect all canonical potential modules in `generativemd.potentials`."""
    pot_dir = Path(_potentials_pkg.__file__).resolve().parent
    cat_ord = {"mlip": 0, "pairwise": 1, "manybody": 2, "dispersion": 3}
    h_ord = list(_POTENTIAL_HINTS)
    entries: list[PotentialCatalogEntry] = []
    for name in _potentials_pkg.POTENTIAL_MODULES:
        sub = _potentials_pkg.POTENTIAL_SUBPACKAGES[name]
        doc, presets, loader = _ast_extract_presets_and_loader(
            pot_dir / sub / f"{name}.py"
        )
        cat_d = sub if sub in ("mlip", "dispersion") else "manybody"
        fb = (
            cat_d,
            "preset or file",
            "预设名或参数文件",
            doc or f"`{name}` Array-API potential frontend",
            doc or f"`{name}` Array-API 势函数前端",
        )
        cat, s_en, s_zh, sum_en, sum_zh = _POTENTIAL_HINTS.get(name, fb)
        mod = f"generativemd.potentials.{sub}.{name}"
        fn = loader or f"load_and_trace_{name}"
        entries.append(
            PotentialCatalogEntry(
                name, mod, fn, cat, presets, s_en, s_zh, sum_en, sum_zh
            )
        )
    entries.sort(
        key=lambda e: (
            cat_ord.get(e.category, 9),
            h_ord.index(e.name) if e.name in h_ord else 999,
            e.name,
        )
    )
    return tuple(entries)


def discover_analyzers() -> tuple[AnalyzerCatalogEntry, ...]:
    """Live-introspect all built-in registered trajectory analyzers in `generativemd.workflows.analysis`."""
    out: list[AnalyzerCatalogEntry] = []
    for key in _analysis_mod.available_analyzers():
        fn = _analysis_mod._ANALYZER_REGISTRY[key]
        if not fn.__module__.startswith("generativemd."):
            continue
        sig = inspect.signature(fn).parameters.values()
        params = tuple(
            p.name for i, p in enumerate(sig) if i > 0 and p.name != "selector"
        )
        doc_en = _first_doc_line(inspect.getdoc(fn))
        fname = f"gmd.{getattr(fn, '__name__', key)}"
        out.append(
            AnalyzerCatalogEntry(
                key, fname, params, doc_en, _ANALYZER_ZH.get(key, doc_en)
            )
        )
    return tuple(out)


def discover_cvs() -> tuple[ClassMethodCatalogEntry, ...]:
    """Live-introspect all `@classmethod` collective-variable builders on `generativemd.cv.CV`."""
    out: list[ClassMethodCatalogEntry] = []
    for n, m in inspect.getmembers(_cv_mod.CV, predicate=inspect.ismethod):
        if not n.startswith("_") and n != "from_dict":
            doc = _first_doc_line(inspect.getdoc(m)) or f"`CV.{n}` collective variable"
            out.append(
                ClassMethodCatalogEntry(
                    f"gmd.CV.{n}", f"CV.{n}{inspect.signature(m)}", doc, doc
                )
            )
    return tuple(out)


def discover_biases() -> tuple[ClassMethodCatalogEntry, ...]:
    """Live-introspect all concrete `BiasPotential` subclasses in `generativemd.sampling`."""
    seen: list[type[_sampling_mod.BiasPotential]] = []

    def _walk(cls: type[_sampling_mod.BiasPotential]) -> None:
        for sub in cls.__subclasses__():
            if (
                sub.__module__.startswith("generativemd.")
                and sub.__name__ != "CompositeBias"
                and sub not in seen
            ):
                seen.append(sub)
            _walk(sub)

    _walk(_sampling_mod.BiasPotential)
    out: list[ClassMethodCatalogEntry] = []
    for c in seen:
        sig = (
            str(inspect.signature(c.__init__))
            .replace("(self, ", "(")
            .replace("(self)", "()")
        )
        doc = _first_doc_line(inspect.getdoc(c))
        out.append(
            ClassMethodCatalogEntry(f"gmd.{c.__name__}", f"{c.__name__}{sig}", doc, doc)
        )
    return tuple(out)


def discover_integrators() -> tuple[ClassMethodCatalogEntry, ...]:
    """Live-introspect all `Integrator` classes in `generativemd.simulation`."""
    out: list[ClassMethodCatalogEntry] = []
    for c in _sim_mod.Integrator.__subclasses__():
        if c.__module__.startswith("generativemd."):
            doc = _first_doc_line(inspect.getdoc(c))
            out.append(
                ClassMethodCatalogEntry(
                    f"gmd.{c.__name__}", f"{c.__name__}{inspect.signature(c)}", doc, doc
                )
            )
    return tuple(out)


# ---------------------------------------------------------------------------
# Discovery: compiled kernel groups, C ABI, CLI, TOML schema, Python API
# ---------------------------------------------------------------------------
def _count_list_mutations(
    stmts: Sequence[ast.stmt], var: str, *, include_orelse: bool = True
) -> int:
    total = 0
    for s in stmts:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            fn = s.value.func
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == var
            ):
                if fn.attr in ("append", "insert"):
                    total += 1
                elif (
                    fn.attr == "extend"
                    and s.value.args
                    and isinstance(s.value.args[0], (ast.List, ast.Tuple))
                ):
                    total += len(s.value.args[0].elts)
        elif isinstance(s, ast.For):
            n_it = len(s.iter.elts) if isinstance(s.iter, (ast.Tuple, ast.List)) else 1
            total += n_it * _count_list_mutations(s.body, var)
        elif isinstance(s, ast.If):
            total += _count_list_mutations(s.body, var)
            if include_orelse:
                total += _count_list_mutations(s.orelse, var)
    return total


def _ast_count_specs_in_func(fn_node: ast.FunctionDef) -> int:
    for s in fn_node.body:
        if isinstance(s, ast.Return) and s.value is not None:
            ret = s.value
            if isinstance(ret, (ast.Tuple, ast.List)):
                return len(ret.elts)
            if isinstance(ret, ast.Call):
                for kw in ret.keywords:
                    if kw.arg == "kernels" and isinstance(
                        kw.value, (ast.Tuple, ast.List)
                    ):
                        return len(kw.value.elts)
    counts = {
        name: len(val.elts)
        + _count_list_mutations(fn_node.body, name, include_orelse=False)
        for s in fn_node.body
        for name, val in [_ast_assign(s)]
        if name and isinstance(val, ast.List)
    }
    return (
        counts.get("kernels") or counts.get("specs") or max(counts.values(), default=1)
    )


def _cmp_eq_str(node: ast.AST, var: str) -> str | None:
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.left, ast.Name)
        and node.left.id == var
    ):
        return _const_str(node.comparators[0])
    return None


def discover_compiled_kernel_groups(
    repo_root: str | Path | None = None,
) -> tuple[CompiledKernelGroupEntry, ...]:
    """AST-introspect all build-time compiled kernel codegen groups in ``generativemd._codegen``.

    Parses ``compile_kernels.py`` and every referenced ``*_specs.py`` without importing
    optional ``generative_compiler`` modules so Read the Docs builds work out of the box.
    """
    codegen_dir = _repo_root(repo_root) / "python" / "generativemd" / "_codegen"
    driver = codegen_dir / "compile_kernels.py"
    if not driver.is_file():
        return ()

    targets: list[str] = []
    has_loop_export = False
    gen_fn: ast.FunctionDef | None = None
    for node in _parse_py(driver).body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "generate_target_headers":
                gen_fn = node
            elif node.name == "compile_integrator_loops_for_target":
                has_loop_export = True
        name, val = _ast_assign(node)
        if name == "CODEGEN_TARGETS" and isinstance(val, ast.Tuple):
            targets.extend(s for e in val.elts if (s := _const_str(e)))

    branches = {
        t: s.body
        for s in (gen_fn.body if gen_fn else ())
        if isinstance(s, ast.If) and (t := _cmp_eq_str(s.test, "target"))
    }
    hw_all = ("CUDA", "AMD HIP", "Apple Metal", "C++17", "WGSL")
    hw_tensor = ("CUDA", "AMD HIP", "C++17")
    entries: list[CompiledKernelGroupEntry] = []

    for target in targets:
        mods: list[str] = []
        mod_fns: dict[str, list[str]] = {}
        hdrs: list[str] = []
        low_ir = fused = False
        inline_mod = ""
        for sub in ast.walk(ast.Module(body=branches.get(target, []), type_ignores=[])):
            if isinstance(sub, ast.ImportFrom) and sub.module:
                m = sub.module
                if m.startswith("generativemd._codegen."):
                    short = m.removeprefix("generativemd._codegen.")
                    if short not in mods:
                        mods.append(short)
                    mod_fns.setdefault(short, []).extend(a.name for a in sub.names)
                elif m == "generative_compiler.low_ir.target_backend":
                    low_ir = True
                elif m == "generative_compiler.tensor.fused_loop":
                    fused = True
                elif m.startswith("generative_compiler.tensor."):
                    inline_mod = m
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "_write_if_changed"
                and sub.args
            ):
                a0 = sub.args[0]
                if (
                    isinstance(a0, ast.BinOp)
                    and isinstance(a0.op, ast.Div)
                    and (h := _const_str(a0.right))
                    and h not in hdrs
                ):
                    hdrs.append(h)

        k_cnt, summary = 0, ""
        if mods:
            for short in mods:
                if (sp := codegen_dir / f"{short}.py").is_file():
                    sp_tree = _parse_py(sp)
                    summary = summary or _first_doc_line(ast.get_docstring(sp_tree))
                    fdefs = {
                        n.name: n
                        for n in sp_tree.body
                        if isinstance(n, ast.FunctionDef)
                    }
                    k_cnt += sum(
                        _ast_count_specs_in_func(fdefs[f])
                        for f in mod_fns.get(short, ())
                        if f in fdefs
                    )
            label = ", ".join(f"generativemd._codegen.{m}" for m in mods)
        else:
            k_cnt, label = 1, inline_mod or "generativemd._codegen.compile_kernels"
            summary = _INLINE_CODEGEN_SUMMARIES.get(
                target, f"Compiled `{target}` kernel suite"
            )

        if low_ir:
            ir, hw = "low_ir", hw_all
        elif fused and has_loop_export:
            ir, hw = "TensorIR + low_ir", hw_all
        else:
            ir, hw = "TensorIR", hw_tensor
        entries.append(
            CompiledKernelGroupEntry(target, label, ir, k_cnt, tuple(hdrs), hw, summary)
        )
    return tuple(entries)


def _parse_c_header(path: Path) -> CApiHeaderEntry:
    raw = path.read_text(encoding="utf-8")
    summary = ""
    for ln in raw.splitlines():
        if not (s := ln.strip()):
            continue
        if not s.startswith("//"):
            break
        if (b := s.removeprefix("//").strip()) and not b.startswith(
            "SPDX-License-Identifier:"
        ):
            summary = b.rstrip(".")
            break

    clean = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL))
    structs = tuple(
        dict.fromkeys(re.findall(r"typedef\s+struct\s+(gmd_[A-Za-z0-9_]+)\s*\{", clean))
    )
    h1 = re.findall(
        r"typedef\s+struct\s+[A-Za-z0-9_]+\s*\*\s*(gmd_[A-Za-z0-9_]+)\s*;", clean
    )
    h2 = re.findall(
        r"typedef\s+[A-Za-z0-9_\s\*]+\(\s*\*\s*(gmd_[A-Za-z0-9_]+)\s*\)", clean
    )
    handles = tuple(dict.fromkeys([*h1, *h2]))
    enum_count = len(set(re.findall(r"\b(GMD_[A-Z0-9_]+)\s*=", clean)))

    no_pp = "\n".join(
        ln for ln in clean.splitlines() if not ln.lstrip().startswith("#")
    )
    body_txt = re.sub(r'extern\s+"C"\s*\{', "", no_pp)
    prev = ""
    while body_txt != prev:
        prev, body_txt = body_txt, re.sub(r"\{[^{}]*\}", "", body_txt)

    fn_re = re.compile(
        r"^\s*(?P<ret>(?:const\s+)?[A-Za-z_][A-Za-z0-9_\s\*]*?)\s*(?P<name>gmd_[A-Za-z0-9_]+)\s*\((?P<params>[^;]*)\)\s*$"
    )
    fns: list[CApiFunctionEntry] = []
    for raw_s in body_txt.split(";"):
        stmt = " ".join(raw_s.replace("}", " ").split())
        if stmt and not stmt.startswith("typedef ") and (m := fn_re.match(stmt)):
            ret, nm, ps = (
                " ".join(m.group("ret").split()),
                m.group("name").strip(),
                " ".join(m.group("params").split()),
            )
            fns.append(CApiFunctionEntry(path.name, nm, ret, ps))
    return CApiHeaderEntry(path.name, summary, tuple(fns), structs, handles, enum_count)


def discover_c_api(repo_root: str | Path | None = None) -> tuple[CApiHeaderEntry, ...]:
    """Parse ``include/generativemd/gmd_*.h`` directly to introspect the public C ABI."""
    inc_dir = _repo_root(repo_root) / "include" / "generativemd"
    if not inc_dir.is_dir():
        return ()
    hdrs = {p.name: p for p in sorted(inc_dir.glob("gmd_*.h"))}
    ordered: list[str] = []
    if "gmd_c_api.h" in hdrs:
        ordered.append("gmd_c_api.h")
        umb = hdrs["gmd_c_api.h"].read_text(encoding="utf-8")
        ordered.extend(
            n
            for n in re.findall(
                r'#include\s+"generativemd/(gmd_[A-Za-z0-9_]+\.h)"', umb
            )
            if n in hdrs
        )
    return tuple(
        _parse_c_header(hdrs[n]) for n in dict.fromkeys([*ordered, *sorted(hdrs)])
    )


def discover_py_cli() -> tuple[CliSubcommandEntry, ...]:
    """Live-introspect all ``gmd-py`` subcommands and options from ``generativemd.cli``."""
    from . import cli as _cli_mod

    sub = next(
        (
            a
            for a in _cli_mod.build_parser()._actions
            if isinstance(a, argparse._SubParsersAction)
        ),
        None,
    )
    if sub is None:
        return ()
    helps = {
        str(d): str(getattr(a, "help", "") or "")
        for a in getattr(sub, "_choices_actions", ())
        if (d := getattr(a, "dest", ""))
    }
    entries: list[CliSubcommandEntry] = []
    for cmd, sp in sub.choices.items():
        if not isinstance(sp, argparse.ArgumentParser):
            continue
        opts: list[CliOptionEntry] = []
        for a in sp._actions:
            if isinstance(a, argparse._HelpAction):
                continue
            flags = tuple(a.option_strings) if a.option_strings else (a.dest,)
            mv = (
                str(a.metavar)
                if a.metavar is not None
                else (f"<{a.dest}>" if a.option_strings and a.nargs != 0 else "")
            )
            if a.default is argparse.SUPPRESS or a.default is None:
                d_str = "—"
            elif isinstance(a.default, bool):
                d_str = "on" if a.default else "off"
            else:
                d_str = f"`{a.default}`"
            ch = tuple(str(c) for c in a.choices) if a.choices else ()
            opts.append(CliOptionEntry(flags, mv, d_str, ch, str(a.help or "").strip()))
        entries.append(
            CliSubcommandEntry(str(cmd), helps.get(str(cmd), ""), tuple(opts))
        )
    return tuple(entries)


def discover_cpp_cli_flags(
    repo_root: str | Path | None = None,
) -> tuple[CliOptionEntry, ...]:
    """Parse standalone ``gmd`` CLI flags directly from ``src/cli/main.cpp``."""
    cli_path = _repo_root(repo_root) / "src" / "cli" / "main.cpp"
    if not cli_path.is_file():
        return ()
    text = cli_path.read_text(encoding="utf-8")
    aliases: dict[str, list[str]] = {}
    for m in re.finditer(
        r'a\s*==\s*"(--[a-z0-9-]+)"\s*\|\|\s*a\s*==\s*"(--[a-z0-9-]+)"', text
    ):
        aliases.setdefault(m.group(1), []).append(m.group(2))
    if not (
        usage := re.search(
            r"void\s+print_usage\([^)]*\)\s*\{(.*?)\n\}", text, re.DOTALL
        )
    ):
        return ()
    out: list[CliOptionEntry] = []
    for m in re.finditer(
        r'"\s{2}(--[a-z0-9-]+)(?:\s+(<[^>]+>))?\s{2,}([^"]+?)\\n"', usage.group(1)
    ):
        flag, mv, desc = m.group(1), m.group(2) or "", m.group(3).strip()
        dm = re.search(r"\(default:\s*([^)]+)\)", desc)
        d_str = f"`{dm.group(1).strip()}`" if dm else ("off" if not mv else "—")
        out.append(CliOptionEntry((flag, *aliases.get(flag, ())), mv, d_str, (), desc))
    return tuple(out)


def discover_toml_schema(
    repo_root: str | Path | None = None,
) -> tuple[TomlKeyEntry, ...]:
    """Parse ``src/engine/gmd_toml_runner.cpp`` to extract every supported ``gmd.toml`` key."""
    runner = _repo_root(repo_root) / "src" / "engine" / "gmd_toml_runner.cpp"
    if not runner.is_file():
        return ()
    text = runner.read_text(encoding="utf-8")
    tbl_sec = {
        "sys_tbl": "[system]",
        "pot_tbl": "[potential]",
        "exec_tbl": "[execution]",
        "dist_tbl": "[distributed]",
    }
    nemd_pos, pimd_pos = text.find('== "thermal_nemd"'), text.find('ens_low == "pimd"')
    events: list[tuple[int, str, list[str], str]] = []

    def _add(pos: int, tbl: str, keys: list[str], raw: str | None) -> None:
        if tbl != "st":
            sec = tbl_sec[tbl]
        elif pimd_pos != -1 and pos >= pimd_pos:
            sec = "[[stage]] (pimd / rpmd / trpmd / cmd)"
        elif nemd_pos != -1 and pos >= nemd_pos:
            sec = "[[stage]] (thermal_nemd)"
        else:
            sec = "[[stage]] (MD & Minimization)"
        s = (raw or "").strip()
        if not raw:
            d_str = "—"
        elif not s or any(t in s for t in ("(", "?", "sdata.", "default_")):
            d_str = "auto"
        else:
            d_str = '`""`' if s == '""' else f"`{s}`"
        events.append((pos, sec, keys, d_str))

    for m in re.finditer(
        r"get_str\(\s*(sys_tbl|pot_tbl|exec_tbl|dist_tbl|st)\s*,\s*\{([^}]+)\}(?:\s*,\s*([^)]+))?\)",
        text,
    ):
        tbl, pre = m.group(1), text[max(0, m.start() - 40) : m.start()]
        if not (tbl in ("sys_tbl", "exec_tbl") and "get_str(" in pre and "," in pre):
            _add(m.start(), tbl, re.findall(r'"([^"]+)"', m.group(2)), m.group(3))
    for m in re.finditer(r"get_(?:num|i64)\(\s*\{([^}]+)\}\s*,\s*([^)]+)\)", text):
        _add(m.start(), "st", re.findall(r'"([^"]+)"', m.group(1)), m.group(2))
    for m in re.finditer(
        r'\b(sys_tbl|pot_tbl|exec_tbl|dist_tbl|st)\.find\(\s*"([^"]+)"\s*\)', text
    ):
        tbl, key = m.group(1), m.group(2)
        ln_pre = text[text.rfind("\n", 0, m.start()) + 1 : m.start()]
        if not ("else if" in ln_pre and tbl in ("sys_tbl", "exec_tbl")):
            dm = re.search(
                r"\.as_(?:float|int|bool)\(([^)]+)\)", text[m.end() : m.end() + 140]
            )
            _add(m.start(), tbl, [key], dm.group(1) if dm else None)

    seen: dict[tuple[str, str], TomlKeyEntry] = {}
    order: list[tuple[str, str]] = []
    for _, sec, keys, d_str in sorted(events, key=lambda x: x[0]):
        if not keys:
            continue
        pri, al = keys[0], tuple(k for k in keys[1:] if k != keys[0])
        ident = (sec, pri)
        if ident in seen:
            p = seen[ident]
            merged = tuple(dict.fromkeys([*p.aliases, *al]))
            seen[ident] = TomlKeyEntry(
                sec,
                pri,
                merged,
                p.default if p.default != "—" else d_str,
                p.description,
            )
        else:
            desc = _TOML_KEY_DESCRIPTIONS.get(sec, {}).get(
                pri, f"TOML key `{pri}` in `{sec}`"
            )
            seen[ident] = TomlKeyEntry(sec, pri, al, d_str, desc)
            order.append(ident)

    sec_ord = list(_TOML_KEY_DESCRIPTIONS)

    def _sort_key(e: TomlKeyEntry) -> tuple[int, int]:
        return (
            sec_ord.index(e.section) if e.section in sec_ord else 99,
            order.index((e.section, e.key)),
        )

    return tuple(sorted((seen[k] for k in order), key=_sort_key))


def discover_gpumd_keywords(repo_root: str | Path | None = None) -> tuple[str, ...]:
    """AST-extract supported GPUMD ``run.in`` keywords from ``generativemd.core.toml_io``."""
    p = _repo_root(repo_root) / "python" / "generativemd" / "core" / "toml_io.py"
    if not p.is_file():
        return ()
    kws: list[str] = []
    for n in ast.walk(_parse_py(p)):
        if (v := _cmp_eq_str(n, "kw")) and v not in kws:
            kws.append(v)
        elif (
            isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and isinstance(n.ops[0], ast.In)
        ):
            c = n.comparators[0]
            if (
                isinstance(n.left, ast.Name)
                and n.left.id == "kw"
                and isinstance(c, (ast.Tuple, ast.List, ast.Set))
            ):
                kws.extend(v for e in c.elts if (v := _const_str(e)) and v not in kws)
    return tuple(kws)


def discover_module_api_members(module_name: str) -> tuple[str, ...]:
    """Introspect the public API members of ``module_name`` for Sphinx ``autodoc``.

    Uses ``__all__`` whenever the module defines it; otherwise inspects the module's
    top-level AST definitions (public classes, functions, exported constants, and public
    aliases) while excluding private helpers, ``TypeVar`` declarations, and foreign
    imports so ``docs/reference/python-api.md`` never drifts when APIs are added.
    """
    mod = importlib.import_module(module_name)
    if (mod_all := getattr(mod, "__all__", None)) is not None:
        return tuple(str(n) for n in mod_all if hasattr(mod, str(n)))

    import generativemd as _gmd_pkg

    top_all = set(getattr(_gmd_pkg, "__all__", ()))
    mod_file = getattr(mod, "__file__", None)
    if not mod_file or not Path(mod_file).is_file():
        return tuple(
            k
            for k, v in vars(mod).items()
            if not k.startswith("_")
            and not inspect.ismodule(v)
            and getattr(v, "__module__", None) == module_name
        )

    members: list[str] = []
    for node in _parse_py(Path(mod_file)).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            cand, ok = node.name, not node.name.startswith("_")
        else:
            cand, val = _ast_assign(node)
            is_tv = isinstance(val, ast.Call) and (
                val.func.id
                if isinstance(val.func, ast.Name)
                else getattr(val.func, "attr", "")
            ) in ("TypeVar", "ParamSpec", "TypeVarTuple")
            ok = (
                bool(cand)
                and not cand.startswith("_")
                and not is_tv
                and (cand.isupper() or cand in top_all)
            )
        if ok and hasattr(mod, cand) and cand not in members:
            members.append(cand)
    return tuple(members)


# ---------------------------------------------------------------------------
# Counts & Markdown table renderers
# ---------------------------------------------------------------------------
def catalog_counts() -> dict[str, int]:
    """Return live method counts across all introspected subsystems."""
    pots, groups, c_hdrs = (
        discover_potentials(),
        discover_compiled_kernel_groups(),
        discover_c_api(),
    )
    return {
        "n_potentials": len(pots),
        "n_mlips": sum(p.category == "mlip" for p in pots),
        "n_forcefields": sum(p.category in ("pairwise", "manybody") for p in pots),
        "n_dispersion": sum(p.category == "dispersion" for p in pots),
        "n_analyzers": len(discover_analyzers()),
        "n_cvs": len(discover_cvs()),
        "n_biases": len(discover_biases()),
        "n_integrators": len(discover_integrators()),
        "n_kernel_groups": len(groups),
        "n_compiled_kernels": sum(g.kernel_count for g in groups),
        "n_c_headers": len(c_hdrs),
        "n_c_functions": sum(len(h.functions) for h in c_hdrs),
        "n_py_cli_commands": len(discover_py_cli()),
        "n_cpp_cli_flags": len(discover_cpp_cli_flags()),
        "n_toml_keys": len(discover_toml_schema()),
    }


def catalog_substitutions() -> dict[str, str]:
    """MyST `{{ key }}` string substitutions populated automatically in `docs/conf.py`."""
    return {k: str(v) for k, v in catalog_counts().items()}


def _format_presets_col(entry: PotentialCatalogEntry, lang: str) -> str:
    spec = entry.input_spec_zh if lang == "zh" else entry.input_spec_en
    return (
        f"{_code_join(entry.presets, limit=4, quote=True)} ({spec})"
        if entry.presets
        else spec
    )


def _opt_values_col(opt: CliOptionEntry) -> str:
    if opt.choices:
        return _code_join(opt.choices)
    if opt.metavar:
        return f"`{opt.metavar}`"
    return (
        "*(positional)*"
        if opt.flags and not opt.flags[0].startswith("-")
        else "*(flag)*"
    )


def render_catalog_markdown(section: str = "all", *, lang: str = "en") -> str:
    """Render live-introspected Markdown documentation tables for Sphinx or `README.md`."""
    sec = section.strip().lower()
    zh = lang.strip().lower().startswith("zh")
    lk = "zh" if zh else "en"
    blocks: list[str] = []

    def _sub(title: str) -> None:
        if sec == "all":
            blocks.append(f"\n### {title}\n")

    if sec in ("potentials", "all"):
        t_ad, j_ad = _code_join(TORCH_ADAPTERS), _code_join(JAX_ADAPTERS)
        if zh:
            hdr = "编译入口 / `frontend` | Python 模块 | 模型架构 / 物理形式 | 内置适配器、预设与输入格式"
            rows = [
                f"`gmd.torch_potential` *(零 Array-API)* | `generativemd.core.torch_adapters` | PyTorch Core ATen FX $\\to$ 动态 `(N, E)` TensorIR 直编（零 PyTorch 运行时 `.so`） | 内置适配器：{t_ad}；支持任意 `torch.nn.Module`（也可直接传 `gmd.potential(model)`）",
                f"`gmd.jax_potential` *(零 Array-API)* | `generativemd.core.jax_adapters` | JAX `ClosedJaxpr` $\\to$ 动态 `(N, E)` TensorIR 直编（零 JAX 运行时 `.so`） | 内置适配器：{j_ad}；支持 Flax Linen、GRACE 与任意纯 JAX 函数",
            ]
        else:
            hdr = "Entry Point / `frontend` Key | Module | Architecture / Functional Form | Live Adapters, Presets & Accepted Input"
            rows = [
                f"`gmd.torch_potential` *(Zero-Array-API)* | `generativemd.core.torch_adapters` | Unmodified PyTorch `nn.Module` $\\to$ Core ATen FX $\\to$ dynamic `(N, E)` TensorIR (zero-PyTorch `.so`) | Built-in adapters: {t_ad} (also auto-dispatched by `gmd.potential(model)`)",
                f"`gmd.jax_potential` *(Zero-Array-API)* | `generativemd.core.jax_adapters` | Unmodified JAX / Flax / GRACE $\\to$ `ClosedJaxpr` $\\to$ dynamic `(N, E)` TensorIR (zero-JAX `.so`) | Built-in adapters: {j_ad} (also auto-dispatched by `gmd.potential(flax_mod, params=...)`)",
            ]
        for p in discover_potentials():
            rows.append(
                f"`{p.name}` | `{p.module}` | {p.summary_zh if zh else p.summary_en} | {_format_presets_col(p, lk)}"
            )
        blocks.append(_md_table(hdr, rows))

    if sec == "readme_potentials":
        pots, cnt = discover_potentials(), catalog_counts()
        cats = {
            c: [p.name for p in pots if p.category == c]
            for c in ("mlip", "pairwise", "manybody", "dispersion")
        }
        cv_s = _code_join([c.symbol.removeprefix("gmd.") for c in discover_cvs()])
        bias_s = _code_join([b.symbol.removeprefix("gmd.") for b in discover_biases()])
        an_s = _code_join([a.key for a in discover_analyzers()])
        r_rows = [
            f"**Zero-Array-API PyTorch MLIPs** (`gmd.torch_potential`) | {_code_join(TORCH_ADAPTERS)} *(compiles unmodified `torch.nn.Module` via Core ATen FX into zero-PyTorch `.so`)*",
            f"**Zero-Array-API JAX / Flax MLIPs** (`gmd.jax_potential`) | {_code_join(JAX_ADAPTERS)} *(compiles unmodified JAX/Flax/GRACE via `ClosedJaxpr` into zero-JAX `.so`)*",
            f"**Native Array-API MLIPs ({cnt['n_mlips']})** (`potentials.mlip`) | {_code_join(cats['mlip'])} *(unified `deepmd` supports DPA4C, DPA4, DPA-4.5, DPA3, `se_atten_v2`, `se_e2_a/r`, `se_e3`, incl. zero-TF `.pb`)*",
            f"**CSR-Fused Pairwise Potentials ({len(cats['pairwise'])})** (`potentials.ff`) | {_code_join(cats['pairwise'])}",
            f"**$O(E)$ Many-Body & Reactive FFs ({len(cats['manybody'])})** (`potentials.ff`) | {_code_join(cats['manybody'])}",
            f'**DFT Dispersion Overlays ({cnt["n_dispersion"]})** (`potentials.dispersion`) | {_code_join(cats["dispersion"])} *(composable with any MLIP: `pot_mlip + gmd.potential("dftd3:pbe")`)*',
            "**Subwarp-CUDA MM, Constraints & Polarizable/FEP** | `SETTLE` & `RATTLE`, CHARMM (`Urey-Bradley`, Improper, 2D `CMAP`), Class-II (`9-6` LJ, 6th-power, quartic, cross), `cuFFT` PME, Virtual Sites, `NBFix`, `QEq` (`const_q`/`conp`), `Thole`, Softcore `FEP` + `BAR`/`MBAR`",
            f"**Collective Variables ({cnt['n_cvs']}) & Biases ({cnt['n_biases']})** (`sampling`) | {cv_s} · {bias_s}",
            f"**Post-Processing Analyzers ({cnt['n_analyzers']})** (`workflows.analysis`) | {an_s}",
        ]
        blocks.append(
            _md_table(
                "Subsystem (Auto-Generated via `gmd-py sync-docs`) | Registered Modules & Symbols",
                r_rows,
            )
        )

    if sec in ("analyzers", "all"):
        _sub("Post-Processing Trajectory Analyzers (`generativemd.analysis`)")
        hdr = (
            "注册键名 (`gmd.analyze`) | 直接调用函数 | 可选参数 | 输出物理量与物理含义"
            if zh
            else "Registry Key (`gmd.analyze`) | Direct Function | Key Parameters | Observable & Description"
        )
        an_rows = [
            f'`"{a.key}"` | `{a.func_name}` | {_code_join(a.params[:5])} | {a.summary_zh if zh else a.summary_en}'
            for a in discover_analyzers()
        ]
        blocks.append(_md_table(hdr, an_rows))

    if sec in ("sampling", "all"):
        _sub(
            "Collective Variables (`gmd.CV`) & Enhanced-Sampling Biases (`generativemd.sampling`)"
        )
        s_rows = [
            f"`{i.symbol}` | `{i.signature}` | {i.summary_en}"
            for i in (*discover_cvs(), *discover_biases())
        ]
        blocks.append(_md_table("Symbol | Signature | Summary", s_rows))

    if sec in ("integrators", "all"):
        _sub("Dynamical Integrators (`generativemd.simulation`)")
        i_rows = [
            f"`{i.symbol}` | `{i.signature}` | {i.summary_en}"
            for i in discover_integrators()
        ]
        blocks.append(_md_table("Class | Constructor Signature | Description", i_rows))

    if sec in ("kernels", "all"):
        _sub("Compiled GPU & CPU Kernel Codegen Groups (`generativemd._codegen`)")
        groups = discover_compiled_kernel_groups()
        k_rows = [
            f"`{g.target}` | `{g.spec_module}` | `{g.ir_layer}` | {g.kernel_count} | {_code_join(g.headers)} | {', '.join(g.hardware_targets)}"
            for g in groups
        ]
        blocks.append(
            _md_table(
                "Codegen Group | Spec Module | IR Layer | Kernel / Spec Count | Emitted Header(s) | Hardware Targets",
                k_rows,
                align=":--- | :--- | :--- | :---: | :--- | :---",
            )
        )
        blocks.append(
            f"\n*Total: **{len(groups)}** compiled kernel codegen groups (**{sum(g.kernel_count for g in groups)}** declarative kernel/spec definitions; zero hand-written `__global__` kernels in `src/`).*"
        )

    if sec in ("c-api", "all"):
        _sub(
            "Public C ABI Headers & Exported Functions (`include/generativemd/gmd_*.h`)"
        )
        c_hdrs = discover_c_api()
        h_rows = [
            f"`generativemd/{h.header}` | {h.summary or '—'} | {len(h.functions)} | {_code_join([*h.handles, *h.structs], limit=5, empty='Umbrella include' if h.header == 'gmd_c_api.h' else '—')}"
            for h in c_hdrs
        ]
        fn_rows: list[str] = []
        for h in c_hdrs:
            for fn in h.functions:
                p = fn.params.replace("|", "\\|")
                p = p[:93].rstrip() + "…" if len(p) > 96 else p
                fn_rows.append(
                    f"`{h.header}` | `{fn.name}` | `{fn.return_type}` | `{p}`"
                )
        blocks.append("#### Public C ABI Headers\n")
        blocks.append(
            _md_table(
                "Header | Role / Summary | Functions | Structs & Handles",
                h_rows,
                align=":--- | :--- | :---: | :---",
            )
        )
        blocks.append("\n#### Exported C Functions (`libgmd_core.so`)\n")
        blocks.append(
            _md_table("Header | Exported Function | Return Type | Parameters", fn_rows)
        )

    if sec in ("cli-toml", "cli-gmd"):
        g_rows = [
            f"{_code_join(o.flags)} | {f'`{o.metavar}`' if o.metavar else '*(flag)*'} | {o.default} | {_esc(o.help)}"
            for o in discover_cpp_cli_flags()
        ]
        blocks.append("### Standalone `gmd` Direct-Flag Options (`src/cli/main.cpp`)\n")
        blocks.append(_md_table("Flag | Argument | Default | Description", g_rows))

    if sec in ("cli-toml", "cli-py"):
        blocks.append("\n### `gmd-py` Subcommands & Options (`generativemd.cli`)\n")
        for cmd in discover_py_cli():
            blocks.append(f"#### `gmd-py {cmd.name}`\n")
            if cmd.help:
                blocks.append(f"{cmd.help}.\n")
            o_rows = [
                f"{_code_join(o.flags)} | {o.default} | {_opt_values_col(o)} | {_esc(o.help or '—')}"
                for o in cmd.options
            ]
            blocks.append(
                _md_table(
                    "Argument / Flag | Default | Choices / Values | Description", o_rows
                )
            )
            blocks.append("")

    if sec in ("cli-toml", "toml-schema"):
        blocks.append(
            "### `gmd.toml` Schema Tables & Keys (`src/engine/gmd_toml_runner.cpp`)\n"
        )
        by_sec: dict[str, list[TomlKeyEntry]] = {}
        for entry in discover_toml_schema():
            by_sec.setdefault(entry.section, []).append(entry)
        for sec_name, sec_entries in by_sec.items():
            t_rows = [
                f"`{e.key}` | {_code_join(e.aliases)} | {e.default} | {_esc(e.description)}"
                for e in sec_entries
            ]
            blocks.append(f"#### `{sec_name}`\n")
            blocks.append(_md_table("Key | Aliases | Default | Description", t_rows))
            blocks.append("")
        if gpumd_kws := discover_gpumd_keywords():
            blocks.append(
                f"#### GPUMD `run.in` Importer Keywords (`generativemd.core.toml_io`)\n\nSupported `run.in` directives translated by `gmd-py from-gpumd` / `convert_gpumd_run_in`: {_code_join(gpumd_kws)}.\n"
            )

    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Per-potential Sphinx reference page generation
# ---------------------------------------------------------------------------
class _PotentialDetails(TypedDict):
    module_doc: str
    presets: tuple[str, ...]
    public_funcs: tuple[tuple[str, str, str], ...]
    public_classes: tuple[tuple[str, str, tuple[str, ...]], ...]


def _ast_extract_potential_details(py_path: Path) -> _PotentialDetails:
    tree = _parse_py(py_path)
    funcs: list[tuple[str, str, str]] = []
    classes: list[tuple[str, str, tuple[str, ...]]] = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and not n.name.startswith("_"):
            ret = _safe_unparse(n.returns) if n.returns is not None else ""
            sig = (
                f"{n.name}({_safe_unparse(n.args, '...')}){f' -> {ret}' if ret else ''}"
            )
            funcs.append((n.name, sig, ast.get_docstring(n) or ""))
        elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
            flds = [
                f"{it.target.id}: {ann}"
                if (ann := _safe_unparse(it.annotation))
                else it.target.id
                for it in n.body
                if isinstance(it, ast.AnnAssign)
                and isinstance(it.target, ast.Name)
                and not it.target.id.startswith("_")
            ]
            classes.append((n.name, ast.get_docstring(n) or "", tuple(flds)))
    return {
        "module_doc": ast.get_docstring(tree) or "",
        "presets": _ast_presets(tree),
        "public_funcs": tuple(funcs),
        "public_classes": tuple(classes),
    }


def _potential_usage_snippet(
    entry: PotentialCatalogEntry, *, is_arch_only: bool
) -> tuple[str, str]:
    first = entry.presets[0] if entry.presets else None
    if entry.category == "dispersion":
        tag = f"{entry.name}:{first or 'pbe'}"
        py = (
            f'import generativemd as gmd\n\ndisp = gmd.potential("{tag}", species=["C", "H", "O"])\n'
            'base = gmd.potential("model.pt", species=["C", "H", "O"])\n'
            'pot = base + disp  # Hybrid MLIP + Dispersion\n\nsys = gmd.load("system.extxyz")\n'
            'with gmd.Simulation(sys, pot, device="cuda") as sim:\n'
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=1.0, temp_k=300.0))"
        )
        return py, tag

    if entry.category in ("pairwise", "manybody"):
        toml_model = f"{entry.name}:{first}" if first else f"params.{entry.name}"
        spec = (
            f'"{toml_model}"' if first else f'"{toml_model}", frontend="{entry.name}"'
        )
        setup, sfile, dt_fs = (
            [f"pot = gmd.potential({spec})"],
            "structure.extxyz",
            "1.0",
        )
    elif is_arch_only:
        toml_model = f"trained_{entry.name}.npz"
        setup = [
            "# Load user-trained weights saved via save_mlip_params_npz(...):",
            f'pot = gmd.potential("{toml_model}", frontend="{entry.name}", species=["O", "H"], precision="fp32")',
            "# For compiler/architecture benchmarking only (explicit opt-in to untrained random weights):",
            f'# pot = gmd.potential("{entry.name}:{first or entry.name}", species=["O", "H"], allow_random_weights=True)',
        ]
        sfile, dt_fs = "water.extxyz", "0.5"
    else:
        toml_model = f"{entry.name}:{first}" if first else "model_checkpoint"
        fe = "" if first else f', frontend="{entry.name}"'
        setup, sfile, dt_fs = (
            [
                f'pot = gmd.potential("{toml_model}"{fe}, species=["O", "H"], precision="fp32")'
            ],
            "water.extxyz",
            "0.5",
        )

    body = "\n".join(setup)
    py = (
        f'import generativemd as gmd\n\n{body}\nsys = gmd.load("{sfile}")\n'
        'with gmd.Simulation(sys, pot, device="cuda") as sim:\n'
        f"    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs={dt_fs}, temp_k=300.0))\n"
        '    print(f"{res.ns_per_day:.2f} ns/day")'
    )
    return py, toml_model


def render_potential_page_markdown(entry: PotentialCatalogEntry) -> str:
    """Render a standalone MyST Markdown documentation page for one potential frontend."""
    pot_dir = Path(_potentials_pkg.__file__).resolve().parent
    sub = _potentials_pkg.POTENTIAL_SUBPACKAGES[entry.name]
    details = _ast_extract_potential_details(pot_dir / sub / f"{entry.name}.py")
    is_arch_only = entry.name in _ARCH_ONLY_MLIPS
    _, cat_badge = _CATEGORY_META.get(entry.category, ("Potentials", entry.category))
    presets_col = _code_join(
        entry.presets, quote=True, empty="Checkpoint / parameter file"
    )
    meta_rows = [
        f"**Canonical `frontend` key** | `{entry.name}`",
        f"**Category** | {cat_badge}",
        f"**Python Module** | `{entry.module}`",
        f"**Primary Tracer / Loader** | `{entry.loader_fn}`",
        f"**Accepted Input Formats** | {entry.input_spec_en}",
        f"**Built-in Presets** | {presets_col}",
    ]
    lines = [
        f"# `{entry.name}` — {cat_badge}\n\n*{entry.summary_en}.*\n\n> **中文简介**：{entry.summary_zh}。\n",
        _md_table("Property | Value", meta_rows),
        "",
    ]
    if is_arch_only:
        lines.append(
            f":::{{warning}}\n**Architecture-only template (no bundled pretrained weights)**:\n"
            f"Calling `{entry.name}` with a preset name raises `ValueError` by default so untrained\n"
            f"random weights can never be used silently in physical MD. Pass a trained `.npz` archive\n"
            f"(saved via `generativemd.potentials.mlip.save_mlip_params_npz`) or populated parameter\n"
            f"dataclass, or pass `allow_random_weights=True` explicitly for compiler/architecture benchmarking.\n:::\n"
        )
    if mod_doc := str(details["module_doc"]).strip():
        lines.append(f"## Overview & Physics\n\n```text\n{mod_doc}\n```\n")

    py_ex, toml_model = _potential_usage_snippet(entry, is_arch_only=is_arch_only)
    lines.append(
        f"## Quick Usage\n\n### Python API\n\n```python\n{py_ex}\n```\n\n"
        f'### Standalone CLI (`gmd.toml`)\n\n```toml\n[potential]\nmodel = "{toml_model}"\n'
        f'frontend = "{entry.name}"\nprecision = "fp32"\n\n[simulation]\ninput = "structure.extxyz"\n'
        f"steps = 10000\ndt_fs = 1.0\ntemp_k = 300.0\n```\n"
    )
    if entry.presets:
        p_rows = [
            f'`"{p}"` | `gmd.potential("{entry.name}:{p}")`' for p in entry.presets
        ]
        lines.extend(
            [
                "## Built-in Presets\n",
                _md_table("Preset Key | Usage Shorthand", p_rows),
                "",
            ]
        )

    def _myst(doc: str) -> str:
        return re.sub(
            r":[a-zA-Z0-9_.-]+:`([^`]+)`", r"`\1`", _first_doc_line(doc)
        ).replace("``", "`")

    if details["public_classes"]:
        lines.append("## Parameter & Model Data Classes\n")
        for cname, cdoc, fields in details["public_classes"]:
            lines.append(f"### `class {cname}`\n")
            if cdoc:
                lines.append(f"{_myst(cdoc)}\n")
            if fields:
                lines.append(
                    "```python\n" + "\n".join(f"  {fl}" for fl in fields) + "\n```\n"
                )
    if details["public_funcs"]:
        lines.append("## Public Functions\n")
        for fname, sig, fdoc in details["public_funcs"]:
            lines.append(f"### `{fname}`\n\n```python\ndef {sig}\n```\n")
            if fdoc:
                lines.append(f"{_myst(fdoc)}\n")
    lines.append(
        f"---\n\n*Auto-generated directly from `{entry.module}` at Sphinx build time.*\n"
    )
    return "\n".join(lines)


_TORCH_MLIP_PAGE_TMPL = """\
# Zero-Array-API PyTorch MLIP Compiler (`gmd.torch_potential`)

Compiles PyTorch `torch.nn.Module` models and edge-graph functions directly via PyTorch Core ATen FX (`generativemd.compiler.torch_export.trace_torch_edge_mlip`) into dynamic `(N, E)` TensorIR, derives exact analytical forces $-\\nabla_{{\\mathbf{{R}}}} E$ and 6-component virials via symbolic reverse-mode AD, and AOT-compiles a standalone **zero-PyTorch CUDA `.so`** (`~1 MB`).

## Module & Graph Requirements

Arbitrary PyTorch modules cannot be compiled without meeting the edge-graph tracing contract below:

1. **Input / output signature** (required for `adapter="callable"`, handled automatically by built-in adapters where compatible):
   - **4-argument form**: `forward(edge_vec, dst_idx, src_idx, dst_type)`
   - **6-argument form**: `forward(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)`
   - Tensor shapes: `edge_vec` `(E, 3)` displacement vectors $\\mathbf{{r}}_j - \\mathbf{{r}}_i$, `dst_idx` / `src_idx` `(E,)` `int64` atom indices, `dst_type` `(N,)` `int64` species indices (`0 .. n_species - 1`).
   - Return value: scalar `total_energy` or tuple `(total_energy, atom_energy)` with `atom_energy` of shape `(N,)`.
2. **Pure energy forward only**:
   - Do **not** call `torch.autograd.grad(...)` / `.backward()` inside `forward` — conservative forces and virials are derived symbolically by the compiler.
   - Do **not** run neighbor-list construction inside `forward` or rely on absolute Cartesian coordinates; geometry must enter through `edge_vec` so translation invariance and virials stay exact.
3. **`torch.fx` (`make_fx`) traceability**:
   - Fixed hyperparameter loops (e.g. `for layer in self.interactions:`) are supported.
   - Data-dependent Python control flow (`if x.item() > 0:`, `while`), `.numpy()`, or `.tolist()` escapes are **not** supported.
4. **Standard Core ATen ops only (no opaque custom CUDA/C++ kernels)**:
   - Opaque third-party C++/CUDA/Triton extensions (such as `cuEquivariance`, custom `torch_scatter` C++ kernels, or Triton ops) must be disabled in favor of pure PyTorch ops before tracing.
   - `e3nn` TorchScript modules are automatically unscripted by `unscript_e3nn_module` prior to tracing.
5. **Dynamic axes `(N, E)` and deterministic `eval()` mode**:
   - Dynamic tensor dimensions must scale with atom count `N` or edge count `E` (using `index_add` / `scatter_add` for message passing); arbitrary dynamic 3-body/4-body triplet index lists `T` are not directly traced as a third dynamic axis.
   - Modules are traced in `.eval()` mode and must not depend on stochastic `Dropout` or mutating `BatchNorm` buffers.

## Built-In Thin Adapters (`generativemd.core.torch_adapters.TORCH_ADAPTERS`)

Auto-detected by `adapter="auto"` (also auto-dispatched when passing an `nn.Module` directly to `gmd.potential(model)`): {t_ad}.

| Adapter | Upstream Package | Status & Notes |
| :--- | :--- | :--- |
| `mace` | `mace-torch` (`MACE`, `ScaleShiftMACE`) | **Direct module adapter**: auto-infers `rcut` and `species`, unscripts `e3nn`, bypasses internal `autograd.grad`. |
| `nequip` / `allegro` | `nequip` / `allegro` (`SequentialGraphNetwork`) | **Graph-dict adapter**: passes `edge_vectors`, `edge_lengths`, `edge_index`, `atom_types`; pass explicit `rcut` and `species`. |
| `sevennet`, `orb`, `mattersim`, `pet`, `fairchem`, `torchani` | `sevenn`, `orb-models`, `mattersim`, `metatrain`, `fairchem-core`, `torchani` | **Generic graph-dict adapter**: works when the module accepts a plain dict of edge tensors; if a specific release expects a custom container class (e.g. `AtomicData`/`PyG Data`) or computes forces inside `forward`, wrap the inner energy layers in a ~10-line `edge_fn` and pass `adapter="callable"`. |
| `callable` | Any custom `torch.nn.Module` or function | Direct 4-arg or 6-arg edge-graph energy function. |

## Concrete Software Examples

### 1. `mace-torch` (`MACE-OFF23` / `MACE-MP-0`)

```python
from mace.calculators import mace_off  # or mace_mp(model="medium", default_dtype="float32")
import generativemd as gmd

# Extract the underlying unmodified torch.nn.Module (disable cuEquivariance so pure PyTorch ops are traced)
calc = mace_off(model="small", device="cpu", default_dtype="float32", enable_cueq=False)
mace_model = calc.models[0]

# rcut and species are auto-inferred from mace_model; precision defaults to IEEE fp32
pot = gmd.potential(mace_model)  # equivalent to gmd.torch_potential(mace_model, precision="fp32")

sys = gmd.load("water.extxyz")
with gmd.Simulation(sys, pot, device="cuda") as sim:
    res = sim.run(10_000, integrator=gmd.CSVR(temp=300.0, dt_fs=0.5, tau_fs=100.0))
    print(f"MACE-OFF23 throughput: {{res.ns_per_day:.2f}} ns/day")
```

### 2. `nequip` / `allegro` (`SequentialGraphNetwork`)

```python
import torch
import generativemd as gmd

# Load an uncompiled/eager NequIP or Allegro SequentialGraphNetwork (energy-only head)
# For checkpoints that wrap the network in ForceOutput, pass the inner energy module.
nequip_energy_model = torch.load("nequip_energy_module.pt", map_location="cpu")
pot = gmd.torch_potential(
    nequip_energy_model,
    adapter="nequip",          # or "allegro"
    rcut=5.0,
    species=["O", "H"],
    precision="fp32",
)
```

### 3. Wrapping Other Upstream PyTorch MLIPs (`sevenn`, `orb-models`, `mattersim`, `fairchem`, `torchani`)

When an upstream model expects a library-specific batch/graph object or computes forces inside its outer `forward`, wrap its pure-energy layers in a thin 4-argument function with `adapter="callable"`:

```python
import torch
import generativemd as gmd

# Example pattern for an upstream energy module taking (z, edge_vec, edge_index) -> atomic_energies
z_table = torch.tensor([8, 1], dtype=torch.long)  # maps species index [0, 1] -> [O, H]

def upstream_energy_wrapper(edge_vec, dst_idx, src_idx, dst_type):
    z = z_table[dst_type]
    edge_index = torch.stack([src_idx, dst_idx], dim=0)
    atom_e = my_upstream_energy_net(z=z, edge_vec=edge_vec, edge_index=edge_index)
    return atom_e.sum(), atom_e

pot = gmd.torch_potential(
    upstream_energy_wrapper,
    adapter="callable",
    rcut=5.0,
    species=["O", "H"],
    precision="fp32",
)
```

### 4. Custom PyTorch `nn.Module` From Scratch (Plus Hybrid Dispersion Overlay)

```python
import torch
import torch.nn as nn
import generativemd as gmd

class SimpleEdgeMPNN(nn.Module):
    def __init__(self, n_species: int = 2, hidden: int = 64, rcut: float = 5.0):
        super().__init__()
        self.rcut = rcut
        self.emb = nn.Embedding(n_species, hidden)
        self.edge_mlp = nn.Sequential(nn.Linear(1 + hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, edge_vec, dst_idx, src_idx, dst_type):
        r = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)
        cut = 0.5 * (torch.cos(torch.pi * (r / self.rcut).clamp(max=1.0)) + 1.0)
        h = self.emb(dst_type)
        msg = self.edge_mlp(torch.cat([r, h[src_idx]], dim=-1)) * cut
        agg = torch.zeros_like(h).index_add(0, dst_idx, msg)
        atom_e = self.readout(h + agg).squeeze(-1)
        return atom_e.sum(), atom_e

model = SimpleEdgeMPNN(n_species=2, hidden=64, rcut=5.0)
pot_custom = gmd.potential(model, rcut=5.0, species=["O", "H"], precision="fp32")
# Composes seamlessly with Grimme DFT-D3/D4, ZBL, and classical MM via `+`
pot_hybrid = pot_custom + gmd.potential("dftd3:pbe", species=["O", "H"], precision="fp32")
```

## Performance Verification (NVIDIA RTX 5090)

On liquid water with an unmodified `mace-torch` (`64x0e + 64x1o`, $L=2$, `correlation=3`) model, a single `.so` compiled once at `(N=7, E=17)` runs at **`22.9×` (FP32, `F_rmse = 4.19e-8 eV/Å`)** to **`29.4×` (FP16, `39.2 ns/day`)** faster than PyTorch CUDA at `N=96` — with zero PyTorch or `e3nn` needed at simulation runtime.
"""

_JAX_MLIP_PAGE_TMPL = """\
# Zero-Array-API JAX / Flax MLIP Compiler (`gmd.jax_potential`)

Compiles JAX, Flax Linen, GRACE (`tensorpotential`), Equinox, and JAX-MD edge-graph models directly via `jax.make_jaxpr` (`generativemd.compiler.jax_export.trace_jax_edge_mlip`) into dynamic `(N, E)` TensorIR, derives exact analytical forces $-\\nabla_{{\\mathbf{{R}}}} E$ and 6-component virials via symbolic reverse-mode AD, and AOT-compiles a standalone **zero-JAX CUDA `.so`** (`~1 MB`).

## Module & Graph Requirements

1. **Input / output signature**:
   - **Flax Linen (`adapter="flax"`)**: `module.apply(params, edge_vec, dst_idx, src_idx, dst_type)` (or 6-arg with `dst_type_e, src_type_e`) returning `total_energy` or `(total_energy, atom_energy)`.
   - **GRACE (`adapter="grace"`)**: pure-JAX graph-dict forward accepting `{{"edge_vectors", "receivers", "senders", "atom_types", "n_atoms"}}`.
   - **Generic JAX callable (`adapter="callable"`)**: `fn(params, edge_vec, dst_idx, src_idx, dst_type)` (or without `params` if closed over).
2. **Pure energy forward only**: do not invoke `jax.grad` / `jax.value_and_grad` or neighbor-list construction inside the traced callable; forces and virials are derived symbolically by the compiler.
3. **`jax.make_jaxpr` traceability**: use pure JAX primitives (`Dense`, `LayerNorm`, `jnp.where`, `one_hot`, `silu`/`tanh`, `jax.ops.segment_sum`, `lax.scan`) without Python data-dependent branches on traced values, NumPy escapes, or host callbacks; dynamic dimensions must scale with `(N, E)`.

## Built-In Thin Adapters (`generativemd.core.jax_adapters.JAX_ADAPTERS`)

Auto-detected by `adapter="auto"` (also auto-dispatched when passing a Flax module + `params=...` to `gmd.potential(...)`): {j_ad}.

## Concrete Software Examples

### 1. Flax Linen Edge MPNN (`flax.linen`)

```python
import jax
import jax.numpy as jnp
import flax.linen as nn
import generativemd as gmd

class EdgeMPNN(nn.Module):
    hidden: int = 64
    rcut: float = 5.0

    @nn.compact
    def __call__(self, edge_vec, dst_idx, src_idx, dst_type):
        r = jnp.linalg.norm(edge_vec, axis=-1, keepdims=True)
        cut = 0.5 * (jnp.cos(jnp.pi * jnp.clip(r / self.rcut, 0.0, 1.0)) + 1.0)
        h = nn.Dense(self.hidden)(jax.nn.one_hot(dst_type, 2))
        msg = nn.silu(nn.Dense(self.hidden)(jnp.concatenate([r, h[src_idx]], axis=-1))) * cut
        agg = jax.ops.segment_sum(msg, dst_idx, num_segments=dst_type.shape[0])
        atom_e = nn.Dense(1)(nn.silu(h + agg)).squeeze(-1)
        return jnp.sum(atom_e), atom_e

mod = EdgeMPNN(hidden=64, rcut=5.0)
variables = mod.init(
    jax.random.PRNGKey(0),
    jnp.ones((4, 3), dtype=jnp.float32),
    jnp.zeros((4,), dtype=jnp.int32),
    jnp.zeros((4,), dtype=jnp.int32),
    jnp.zeros((2,), dtype=jnp.int32),
)
pot_flax = gmd.potential(mod, params=variables, rcut=5.0, species=["H", "O"], precision="fp32")
```

### 2. GRACE (`grace-tensorpotential`)

```python
from tensorpotential.potentials import grace_fm  # or load your trained GRACE Flax model + params
import generativemd as gmd

# Pass the underlying pure-JAX GRACE model & params pytree
pot_grace = gmd.jax_potential(
    grace_model,
    params=grace_params,
    adapter="grace",
    rcut=6.0,
    species=["Li", "P", "S"],
    precision="fp32",
)
```

### 3. Pure JAX / Equinox / JAX-MD Energy Function

```python
import jax.numpy as jnp
import generativemd as gmd

def jax_morse_energy(params, edge_vec, dst_idx, src_idx, dst_type):
    r = jnp.linalg.norm(edge_vec, axis=-1)
    exp_term = jnp.exp(-params["alpha"] * (r - params["r0"]))
    pair_e = 0.5 * params["D"] * ((1.0 - exp_term) ** 2 - 1.0)
    return jnp.sum(pair_e)

params = {{"D": jnp.float32(0.34), "alpha": jnp.float32(1.36), "r0": jnp.float32(2.86)}}
pot_jax = gmd.jax_potential(jax_morse_energy, params=params, rcut=5.5, species=["Cu"], precision="fp32")
```

## Performance Verification (NVIDIA RTX 5090)

An unmodified Flax Linen MPNN compiled via `gmd.jax_potential` produces a standalone **`0.93 MB`** zero-JAX CUDA `.so` matching `jax.value_and_grad` to **`|ΔE| = 1.91e-6 eV`** and **`F_rmse = 4.15e-8 eV/Å`** at `N=96` (`275.0 µs/step`, `157.1 ns/day` at `0.5 fs`).
"""


def generate_potential_docs(out_dir: str | Path) -> list[Path]:
    """Auto-generate `index.md` and one dedicated Sphinx page per potential in `out_dir`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pots = discover_potentials()
    by_cat: dict[str, list[PotentialCatalogEntry]] = {}
    for p in pots:
        by_cat.setdefault(p.category, []).append(p)

    t_ad, j_ad = _code_join(TORCH_ADAPTERS), _code_join(JAX_ADAPTERS)
    comp_rows = [
        f"[`torch_mlip`](torch_mlip.md) (`gmd.torch_potential`) | `generativemd.core.torch_adapters` | {t_ad} *(auto-dispatched by `gmd.potential(torch_model)`)*",
        f"[`jax_mlip`](jax_mlip.md) (`gmd.jax_potential`) | `generativemd.core.jax_adapters` | {j_ad} *(auto-dispatched by `gmd.potential(flax_mod, params=...)`)*",
    ]

    def _toc(caption: str, items: Sequence[str]) -> str:
        return (
            "```{toctree}\n:hidden:\n:caption: "
            + caption
            + "\n\n"
            + "\n".join(items)
            + "\n```\n"
        )

    idx_lines = [
        "# Interatomic Potentials Catalog\n",
        f"GenerativeMD combines **zero-Array-API AOT compilers for PyTorch (`gmd.torch_potential`) and JAX/Flax (`gmd.jax_potential`)** with **{len(pots)} native Array-API interatomic potential modules** (`generativemd.potentials.*`), each with an auto-generated reference page.\n",
        "All potentials lower through [`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler)'s dynamic `(N, E)` `TensorIR` $\\to$ AOT CUDA/CPU pipeline into standalone `~1 MB` shared libraries (zero PyTorch/JAX runtime dependency) and compose freely via hybrid algebra (`pot_a + pot_b`, `pot.on_species(...)`, `pot.on_atoms(...)`, `@gmd.custom_potential`).\n",
        "## Zero-Array-API PyTorch & JAX MLIP Compilers (2)\n",
        _md_table(
            "Compiler Entry Point | Module | Supported Upstream Ecosystems (Auto-Introspected)",
            comp_rows,
        ),
        "",
        _toc("Zero-Array-API MLIP Compilers", ("torch_mlip", "jax_mlip")),
    ]
    for cat_key in ("mlip", "pairwise", "manybody", "dispersion"):
        if not (cat_entries := by_cat.get(cat_key, [])):
            continue
        heading = _CATEGORY_META[cat_key][0]
        c_rows = [
            f"[`{p.name}`]({p.name}.md) | `{p.module}` | {p.summary_en} | {_format_presets_col(p, 'en')}"
            for p in cat_entries
        ]
        idx_lines.extend(
            [
                f"## {heading} ({len(cat_entries)})\n",
                _md_table(
                    "Potential | Module | Architecture / Physics | Built-in Presets & Inputs",
                    c_rows,
                ),
                "",
                _toc(heading, [p.name for p in cat_entries]),
            ]
        )

    pages = [
        ("index.md", "\n".join(idx_lines)),
        ("torch_mlip.md", _TORCH_MLIP_PAGE_TMPL.format(t_ad=t_ad)),
        ("jax_mlip.md", _JAX_MLIP_PAGE_TMPL.format(j_ad=j_ad)),
        *((f"{p.name}.md", render_potential_page_markdown(p)) for p in pots),
    ]
    written: list[Path] = []
    for name, body in pages:
        fpath = dest / name
        if not fpath.exists() or fpath.read_text(encoding="utf-8") != body:
            fpath.write_text(body, encoding="utf-8")
        written.append(fpath)
    expected = {name for name, _ in pages}
    for old_md in dest.glob("*.md"):
        if old_md.name not in expected:
            old_md.unlink()
    return written


def sync_readme_catalog(
    readme_path: str | Path | None = None, *, check_only: bool = False
) -> bool:
    """Update (or verify when `check_only=True`) the auto-generated catalog block in `README.md`."""
    default_p = _repo_root() / "README.md"
    path = (
        Path(readme_path)
        if readme_path is not None
        else (default_p if default_p.is_file() else Path.cwd() / "README.md")
    )
    text = path.read_text(encoding="utf-8")
    if README_START_MARKER not in text or README_END_MARKER not in text:
        raise ValueError(
            f"Missing {README_START_MARKER} ... {README_END_MARKER} markers in {path}"
        )
    pre, rest = text.split(README_START_MARKER, 1)
    old_inner, post = rest.split(README_END_MARKER, 1)
    rendered = "\n" + render_catalog_markdown("readme_potentials") + "\n"
    if check_only:
        return old_inner == rendered
    new_text = pre + README_START_MARKER + rendered + README_END_MARKER + post
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m generativemd.catalog",
        description="Render or sync GenerativeMD's auto-generated supported-methods catalog.",
    )
    sections = (
        "all",
        "potentials",
        "analyzers",
        "sampling",
        "integrators",
        "kernels",
        "c-api",
        "cli-toml",
        "cli-gmd",
        "cli-py",
        "toml-schema",
        "readme_potentials",
    )
    parser.add_argument("--section", default="all", choices=sections)
    parser.add_argument("--lang", default="en", choices=("en", "zh"))
    parser.add_argument(
        "--sync-readme",
        action="store_true",
        help="Update README.md catalog block in place",
    )
    parser.add_argument(
        "--check-readme",
        action="store_true",
        help="Exit non-zero if README.md catalog drifted",
    )
    args = parser.parse_args(argv)
    if args.check_readme:
        ok = sync_readme_catalog(check_only=True)
        print(
            "README.md catalog is up to date."
            if ok
            else "README.md catalog is out of sync; run `gmd-py sync-docs`.",
            file=sys.stdout if ok else sys.stderr,
        )
        return 0 if ok else 1
    if args.sync_readme:
        sync_readme_catalog(check_only=False)
        print("Synced auto-generated catalog in README.md.")
        return 0
    print(render_catalog_markdown(args.section, lang=args.lang))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
