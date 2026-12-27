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
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path

from . import potentials as _potentials_pkg
from .core import simulation as _sim_mod
from .sampling import bias as _sampling_mod
from .sampling import cv as _cv_mod
from .workflows import analysis as _analysis_mod

README_START_MARKER = "<!-- GMD-AUTO-CATALOG:START -->"
README_END_MARKER = "<!-- GMD-AUTO-CATALOG:END -->"


@dataclass(frozen=True)
class PotentialCatalogEntry:
    """Introspected metadata for a canonical potential frontend module."""

    name: str
    module: str
    loader_fn: str
    category: str          # "mlip" | "pairwise" | "manybody"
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


# Curated bilingual enrichment keyed by canonical frontend name; any newly added
# module in `generativemd/potentials/` not listed here automatically falls back
# to its AST docstring + live `*_PRESETS` keys with zero manual doc edits needed.
_POTENTIAL_HINTS: dict[str, tuple[str, str, str, str, str]] = {
    "deepmd": (
        "mlip",
        "`.pt`, `.pth`, `.dp`, `.json`, `.jax` (`head=...` for multi-task)",
        "`.pt` / `.pth` / `.dp` / `.json`（多任务传 `head=...`）",
        "Unified DeePMD-kit frontend auto-detecting single- & multi-task DPA4C, DPA4, DPA-4.5, DPA3, and `se_e2_a`",
        "统一 DeePMD 前端：自动识别单任务与多任务 `DPA4C`、`DPA4`、`DPA-4.5`、`DPA3` 与 `se_e2_a`",
    ),
    "nep": (
        "mlip",
        "`nep.txt` (NEP3 / NEP4 / NEP89)",
        "`nep.txt`（NEP3 / NEP4 / NEP89）",
        "Neuroevolution Potential (Chebyshev radial + Legendre $L \\le 4$ + 5-body descriptors)",
        "神经演化势（Chebyshev 径向基 + Legendre $L \\le 4$ 三体 + 五体描述符）",
    ),
    "mace": (
        "mlip",
        "`.model` / `.npz`",
        "`.model` / `.npz`",
        "Higher-order $E(3)$-equivariant message-passing MACE (`MACE-MP-0`, `MACE-OFF23`)",
        "高阶多体 $E(3)$ 等变消息传递图网络（`MACE-MP-0`、`MACE-OFF23`）",
    ),
    "sevennet": (
        "mlip",
        "`.pth` / preset",
        "`.pth` / 预设名",
        "Scalable $E(3)$-equivariant SevenNet (`SevenNet-0`, `SevenNet-MF-ompa`)",
        "$E(3)$ 等变材料大模型 SevenNet（`SevenNet-0`、`MF-ompa`）",
    ),
    "orb_v3": (
        "mlip",
        "checkpoint / preset",
        "检查点 / 预设名",
        "Orbital Materials conservative `Orb-v3` GNN",
        "Orbital Materials 保守力场大模型 `Orb-v3`",
    ),
    "ani": (
        "mlip",
        "trained `.npz` / `ANIParams` *(architecture template)*",
        "已训练 `.npz` / `ANIParams`（架构模板，无内置预训练权重）",
        "Behler-Parrinello AEV molecular neural network (`ANI-1x`, `ANI-2x`; architecture template — pass trained `.npz`/`ANIParams` or `allow_random_weights=True` for benchmarking)",
        "分子对称函数神经网络势（`ANI-1x`、`ANI-2x` 架构模板；无内置预训练权重，需传入已训练 `.npz`/`ANIParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "nequip": (
        "mlip",
        "trained `.npz` / `NequIPParams` *(architecture template)*",
        "已训练 `.npz` / `NequIPParams`（架构模板，无内置预训练权重）",
        "$E(3)$-equivariant tensor-product NequIP (architecture template — pass trained `.npz`/`NequIPParams` or `allow_random_weights=True` for benchmarking)",
        "$E(3)$ 等变张量积神经网络 NequIP（架构模板；无内置预训练权重，需传入已训练 `.npz`/`NequIPParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "painn": (
        "mlip",
        "trained `.npz` / `PaiNNParams` *(architecture template)*",
        "已训练 `.npz` / `PaiNNParams`（架构模板，无内置预训练权重）",
        "Polarizable Atom Interaction Neural Network (architecture template — pass trained `.npz`/`PaiNNParams` or `allow_random_weights=True` for benchmarking)",
        "极化原子相互作用等变网络 PaiNN（架构模板；无内置预训练权重，需传入已训练 `.npz`/`PaiNNParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "grace": (
        "mlip",
        "trained `.npz` / `GRACEParams` *(architecture template)*",
        "已训练 `.npz` / `GRACEParams`（架构模板，无内置预训练权重）",
        "Graph Atomic Cluster Expansion (`GRACE-1L`, `GRACE-2L`; architecture template — pass trained `.npz`/`GRACEParams` or `allow_random_weights=True` for benchmarking)",
        "图原子簇展开架构（`GRACE-1L`、`GRACE-2L` 架构模板；无内置预训练权重，需传入已训练 `.npz`/`GRACEParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "esen": (
        "mlip",
        "trained `.npz` / `eSENParams` *(architecture template)*",
        "已训练 `.npz` / `eSENParams`（架构模板，无内置预训练权重）",
        "Smooth Equivariant Network (`eSEN`; architecture template — pass trained `.npz`/`eSENParams` or `allow_random_weights=True` for benchmarking)",
        "光滑等变网络架构（`eSEN` 架构模板；无内置预训练权重，需传入已训练 `.npz`/`eSENParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "uma": (
        "mlip",
        "trained `.npz` / `UMAParams` *(architecture template)*",
        "已训练 `.npz` / `UMAParams`（架构模板，无内置预训练权重）",
        "Meta FAIR `UMA` MoLE equivariant GNN (architecture template — pass trained `.npz`/`UMAParams` or `allow_random_weights=True` for benchmarking)",
        "Meta FAIR `UMA` 混合线性专家（MoLE）架构模板（无内置预训练权重，需传入已训练 `.npz`/`UMAParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "eqv2": (
        "mlip",
        "trained `.npz` / `EqV2Params` *(architecture template)*",
        "已训练 `.npz` / `EqV2Params`（架构模板，无内置预训练权重）",
        "EquiformerV2 (`eqV2`) $SO(2)/SO(3)$ multi-head equivariant attention GNN (architecture template — pass trained `.npz`/`EqV2Params` or `allow_random_weights=True` for benchmarking)",
        "EquiformerV2（`eqV2`）多头等变注意力架构模板（无内置预训练权重，需传入已训练 `.npz`/`EqV2Params` 或显式 `allow_random_weights=True` 测速）",
    ),
    "mattersim": (
        "mlip",
        "trained `.npz` / `MatterSimParams` *(architecture template)*",
        "已训练 `.npz` / `MatterSimParams`（架构模板，无内置预训练权重）",
        "Microsoft `MatterSim` $O(E)$ 3-body spherical-Bessel / Legendre GNN (architecture template — pass trained `.npz`/`MatterSimParams` or `allow_random_weights=True` for benchmarking)",
        "Microsoft `MatterSim` $O(E)$ 三体架构模板（无内置预训练权重，需传入已训练 `.npz`/`MatterSimParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "pet": (
        "mlip",
        "trained `.npz` / `PETParams` *(architecture template)*",
        "已训练 `.npz` / `PETParams`（架构模板，无内置预训练权重）",
        "Point-Edge Transformer (`PET-MAD` / `UPET`; architecture template — pass trained `.npz`/`PETParams` or `allow_random_weights=True` for benchmarking)",
        "点-边 Transformer 架构模板（`PET-MAD` / `UPET`；无内置预训练权重，需传入已训练 `.npz`/`PETParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "allegro": (
        "mlip",
        "trained `.npz` / `AllegroParams` *(architecture template)*",
        "已训练 `.npz` / `AllegroParams`（架构模板，无内置预训练权重）",
        "Strictly-local many-body $E(3)$-equivariant `Allegro` (architecture template — pass trained `.npz`/`AllegroParams` or `allow_random_weights=True` for benchmarking)",
        "严格局域多体 $E(3)$ 等变架构模板 `Allegro`（无内置预训练权重，需传入已训练 `.npz`/`AllegroParams` 或显式 `allow_random_weights=True` 测速）",
    ),
    "lj": (
        "pairwise",
        "preset or JSON",
        "预设名或 JSON",
        "CSR-spline-fused shifted / $C^2$-switched 12-6 Lennard-Jones pair potential",
        "编译器 CSR 样条融合 12-6 Lennard-Jones 对势",
    ),
    "mie": (
        "pairwise",
        "preset or JSON",
        "预设名或 JSON",
        "Generalized $(\\gamma_r, \\gamma_a)$ Mie potential (SAFT-$\\gamma$ fluids & Class-II `9-6`)",
        "广义 $(\\gamma_r, \\gamma_a)$ Mie 势（SAFT-$\\gamma$ 粗粒化流体与 Class-II `9-6`）",
    ),
    "buckingham": (
        "pairwise",
        "preset or JSON",
        "预设名或 JSON",
        "Buckingham & Born-Mayer-Huggins / Tosi-Fumi / BKS oxide & molten-salt potential",
        "Buckingham / Tosi-Fumi 熔盐 / BKS 氧化物离子短程势",
    ),
    "morse": (
        "pairwise",
        "preset or JSON",
        "预设名或 JSON",
        "Anharmonic Morse pair potential with smooth cutoff switch",
        "带 $C^2$ 截断开关的非谐 Morse 金属/键伸缩对势",
    ),
    "yukawa": (
        "pairwise",
        "preset or JSON",
        "预设名或 JSON",
        "Yukawa / Debye-Hückel screened electrostatic potential $\\frac{A_{ij}}{r}e^{-\\kappa r}$",
        "Yukawa / Debye-Hückel 胶体与等离子体屏蔽静电势",
    ),
    "zbl": (
        "pairwise",
        "`species=[...]`, `r_inner`, `rcut`",
        "`species=[...]`, `r_inner`, `rcut`",
        "Universal 118-element Ziegler-Biersack-Littmark screened nuclear repulsion",
        "全 118 元素 ZBL 高能辐照级联短程屏蔽核排斥势",
    ),
    "born_mayer_tt": (
        "pairwise",
        "preset or JSON",
        "预设名或 JSON",
        "DMFF / SAPT Born-Mayer repulsion $A e^{-Br}$ + Tang-Toennies damped $C_6/C_8/C_{10}$ dispersion",
        "DMFF / SAPT 指数排斥 + Tang-Toennies 阻尼 $C_6/C_8/C_{10}$ 多极色散势",
    ),
    "sw": (
        "manybody",
        "preset or `.sw`",
        "预设名或 `.sw`",
        "Exact $O(E)$ rank-0/1/2 moment-contracted 2+3-body Stillinger-Weber",
        "精确 $O(E)$ 张量矩收缩 Stillinger-Weber 二体+三体势",
    ),
    "eam": (
        "manybody",
        "preset or `.eam.alloy`",
        "预设名或 `.eam.alloy`",
        "Embedded-Atom Method (`eam/alloy` cubic splines)",
        "嵌入原子法多金属合金势（`.eam.alloy` 三次样条）",
    ),
    "eam_fs": (
        "manybody",
        "preset or `.eam.fs`",
        "预设名或 `.eam.fs`",
        "Finnis-Sinclair pair-specific $\\rho_{\\beta\\alpha}(r)$ EAM & Sutton-Chen metals",
        "Finnis-Sinclair 对特化电子密度过渡金属势与 Sutton-Chen 势",
    ),
    "meam": (
        "manybody",
        "preset or JSON",
        "预设名或 JSON",
        "Exact $O(E)$ rank-0/1/2/3 angular-density Baskes Modified EAM (`t1, t2, t3`)",
        "精确 $O(E)$ 0–3 阶角向电子密度修正嵌入原子势（Baskes MEAM）",
    ),
    "vashishta": (
        "manybody",
        "preset or `.vashishta` / JSON",
        "预设名或 `.vashishta` / JSON",
        "Exact $O(E)$ Legendre-decomposed Vashishta 2+3-body oxide/ceramic/glass potential",
        "精确 $O(E)$ Vashishta 氧化物/陶瓷/玻璃二体+三体势",
    ),
    "tersoff": (
        "manybody",
        "preset or `.tersoff`",
        "预设名或 `.tersoff`",
        "Exact $O(E)$ Tersoff covalent bond-order potential",
        "精确 $O(E)$ Tersoff 共价半导体键级势",
    ),
    "rebo": (
        "manybody",
        "preset or JSON",
        "预设名或 JSON",
        "Exact $O(E)$ 2nd-generation Brenner REBO hydrocarbon potential + Stuart AIREBO LJ",
        "精确 $O(E)$ 二代 Brenner REBO 碳氢反应键级势 + Stuart AIREBO 分子间 LJ",
    ),
    "reaxff": (
        "manybody",
        "preset or `ffield.reax`",
        "预设名或 `ffield.reax`",
        "Differentiable $O(E)$ Reactive Force Field (bond order, over/under-coord, valence, EEM)",
        "可微 $O(E)$ ReaxFF 反应力场（连续键级、过/欠配位、价角扭转与 EEM 电荷均衡）",
    ),
    "dftd3": (
        "dispersion",
        "XC preset or JSON",
        "泛函预设名或 JSON",
        "Grimme `DFT-D3(BJ / zero)` coordination-weighted $C_6/C_8$ + $O(E)$ ATM 3-body dispersion",
        "Grimme `DFT-D3(BJ / zero)` 配位数加权 $C_6/C_8$ 与 $O(E)$ ATM 三体色散修正",
    ),
    "dftd4": (
        "dispersion",
        "XC preset or JSON",
        "泛函预设名或 JSON",
        "Grimme `DFT-D4(BJ-EEQ + ATM)` partial-charge-scaled $\\zeta(q_A)$ + $O(E)$ ATM dispersion",
        "Grimme `DFT-D4(BJ-EEQ + ATM)` 原子电荷极化率缩放与 $O(E)$ ATM 三体色散修正",
    ),
}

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


def _first_doc_line(doc: str | None) -> str:
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        s = line.strip()
        if s:
            return s.rstrip(".")
    return ""


def _ast_extract_presets_and_loader(py_path: Path) -> tuple[str, tuple[str, ...], str]:
    """Parse a potential module's AST without importing optional compiler/ML packages."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    doc_first = _first_doc_line(ast.get_docstring(tree))
    presets: list[str] = []
    loader_fn = ""

    for node in tree.body:
        target_name = ""
        val_node = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value

        if target_name.endswith(("PRESETS", "_SPECS", "_TABLE")) and isinstance(val_node, ast.Dict):
            for k in val_node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value not in presets:
                    presets.append(k.value)

        if (
            isinstance(node, ast.FunctionDef)
            and "load_and_trace" in node.name
            and (not loader_fn or not node.name.startswith("_"))
        ):
            loader_fn = node.name

    return doc_first, tuple(presets), loader_fn


def discover_potentials() -> tuple[PotentialCatalogEntry, ...]:
    """Introspect all canonical potential modules in `generativemd.potentials`."""
    pot_dir = Path(_potentials_pkg.__file__).resolve().parent
    ordered_order = {"mlip": 0, "pairwise": 1, "manybody": 2, "dispersion": 3}
    entries: list[PotentialCatalogEntry] = []

    for name in _potentials_pkg.POTENTIAL_MODULES:
        subpkg = _potentials_pkg.POTENTIAL_SUBPACKAGES[name]
        py_path = pot_dir / subpkg / f"{name}.py"
        doc_first, presets, loader_fn = _ast_extract_presets_and_loader(py_path)
        if name in _POTENTIAL_HINTS:
            cat, spec_en, spec_zh, sum_en, sum_zh = _POTENTIAL_HINTS[name]
        else:
            cat = subpkg if subpkg in ("mlip", "dispersion") else "manybody"
            spec_en = "preset or file"
            spec_zh = "预设名或参数文件"
            sum_en = doc_first or f"`{name}` Array-API potential frontend"
            sum_zh = doc_first or f"`{name}` Array-API 势函数前端"
        entries.append(
            PotentialCatalogEntry(
                name=name,
                module=f"generativemd.potentials.{subpkg}.{name}",
                loader_fn=loader_fn or f"load_and_trace_{name}",
                category=cat,
                presets=presets,
                input_spec_en=spec_en,
                input_spec_zh=spec_zh,
                summary_en=sum_en,
                summary_zh=sum_zh,
            )
        )

    # Sort deterministically by category (MLIP -> Pairwise -> Many-Body), preserving order in _POTENTIAL_HINTS
    hint_keys = list(_POTENTIAL_HINTS.keys())
    entries.sort(
        key=lambda e: (
            ordered_order.get(e.category, 9),
            hint_keys.index(e.name) if e.name in hint_keys else 999,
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
        sig = inspect.signature(fn)
        params = tuple(
            p.name for i, p in enumerate(sig.parameters.values()) if i > 0 and p.name != "selector"
        )
        doc_en = _first_doc_line(inspect.getdoc(fn))
        doc_zh = _ANALYZER_ZH.get(key, doc_en)
        out.append(
            AnalyzerCatalogEntry(
                key=key,
                func_name=f"gmd.{fn.__name__}",
                params=params,
                summary_en=doc_en,
                summary_zh=doc_zh,
            )
        )
    return tuple(out)


def discover_cvs() -> tuple[ClassMethodCatalogEntry, ...]:
    """Live-introspect all `@classmethod` collective-variable builders on `generativemd.cv.CV`."""
    out: list[ClassMethodCatalogEntry] = []
    for name, member in inspect.getmembers(_cv_mod.CV, predicate=inspect.ismethod):
        if name.startswith("_"):
            continue
        sig = str(inspect.signature(member))
        doc = _first_doc_line(inspect.getdoc(member)) or f"`CV.{name}` collective variable"
        out.append(
            ClassMethodCatalogEntry(
                symbol=f"gmd.CV.{name}",
                signature=f"CV.{name}{sig}",
                summary_en=doc,
                summary_zh=doc,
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
    for cls in seen:
        sig = str(inspect.signature(cls.__init__)).replace("(self, ", "(").replace("(self)", "()")
        doc = _first_doc_line(inspect.getdoc(cls))
        out.append(
            ClassMethodCatalogEntry(
                symbol=f"gmd.{cls.__name__}",
                signature=f"{cls.__name__}{sig}",
                summary_en=doc,
                summary_zh=doc,
            )
        )
    return tuple(out)


def discover_integrators() -> tuple[ClassMethodCatalogEntry, ...]:
    """Live-introspect all `Integrator` classes in `generativemd.simulation`."""
    out: list[ClassMethodCatalogEntry] = []
    for cls in _sim_mod.Integrator.__subclasses__():
        if not cls.__module__.startswith("generativemd."):
            continue
        sig = str(inspect.signature(cls))
        doc = _first_doc_line(inspect.getdoc(cls))
        out.append(
            ClassMethodCatalogEntry(
                symbol=f"gmd.{cls.__name__}",
                signature=f"{cls.__name__}{sig}",
                summary_en=doc,
                summary_zh=doc,
            )
        )
    return tuple(out)


def catalog_counts() -> dict[str, int]:
    """Return live method counts across all introspected subsystems."""
    pots = discover_potentials()
    return {
        "n_potentials": len(pots),
        "n_mlips": sum(1 for p in pots if p.category == "mlip"),
        "n_forcefields": sum(1 for p in pots if p.category in ("pairwise", "manybody")),
        "n_dispersion": sum(1 for p in pots if p.category == "dispersion"),
        "n_analyzers": len(discover_analyzers()),
        "n_cvs": len(discover_cvs()),
        "n_biases": len(discover_biases()),
        "n_integrators": len(discover_integrators()),
    }


def catalog_substitutions() -> dict[str, str]:
    """MyST `{{ key }}` string substitutions populated automatically in `docs/conf.py`."""
    return {k: str(v) for k, v in catalog_counts().items()}


def _format_presets_col(entry: PotentialCatalogEntry, lang: str) -> str:
    spec = entry.input_spec_zh if lang == "zh" else entry.input_spec_en
    if not entry.presets:
        return spec
    if len(entry.presets) <= 4:
        p_str = ", ".join(f'`"{p}"`' for p in entry.presets)
    else:
        head = ", ".join(f'`"{p}"`' for p in entry.presets[:4])
        p_str = f"{head}, … ({len(entry.presets)})"
    return f"{p_str} ({spec})"


def render_catalog_markdown(section: str = "all", *, lang: str = "en") -> str:
    """Render live-introspected Markdown documentation tables for Sphinx or `README.md`."""
    sec = section.strip().lower()
    zh = lang.strip().lower().startswith("zh")
    blocks: list[str] = []

    if sec in ("potentials", "all"):
        pots = discover_potentials()
        if zh:
            blocks.append(
                "| `frontend` 标识 | Python 模块 | 模型架构 / 物理形式 | 内置预设与输入格式 |\n"
                "| :--- | :--- | :--- | :--- |"
            )
            for p in pots:
                blocks.append(
                    f"| `{p.name}` | `{p.module}` | {p.summary_zh} | {_format_presets_col(p, 'zh')} |"
                )
        else:
            blocks.append(
                "| `frontend` Key | Module | Architecture / Functional Form | Live Presets & Accepted Input |\n"
                "| :--- | :--- | :--- | :--- |"
            )
            for p in pots:
                blocks.append(
                    f"| `{p.name}` | `{p.module}` | {p.summary_en} | {_format_presets_col(p, 'en')} |"
                )

    if sec == "readme_potentials":
        pots = discover_potentials()
        mlips = ", ".join(f"`{p.name}`" for p in pots if p.category == "mlip")
        pairs = ", ".join(f"`{p.name}`" for p in pots if p.category == "pairwise")
        many = ", ".join(f"`{p.name}`" for p in pots if p.category == "manybody")
        disp = ", ".join(f"`{p.name}`" for p in pots if p.category == "dispersion")
        an = ", ".join(f"`{a.key}`" for a in discover_analyzers())
        cvs = ", ".join(f"`{c.symbol.removeprefix('gmd.')}`" for c in discover_cvs())
        biases = ", ".join(f"`{b.symbol.removeprefix('gmd.')}`" for b in discover_biases())
        cnt = catalog_counts()
        blocks.append(
            f"| Subsystem (Auto-Generated via `gmd-py sync-docs`) | Registered Modules & Symbols |\n"
            f"| :--- | :--- |\n"
            f"| **Machine-Learning Potentials ({cnt['n_mlips']})** (`potentials.mlip`) | {mlips} *(unified `deepmd` covers DPA4C, DPA4, DPA-4.5, DPA3 & SeA)* |\n"
            f"| **CSR-Fused Pairwise Potentials ({sum(1 for p in pots if p.category == 'pairwise')})** (`potentials.ff`) | {pairs} |\n"
            f"| **$O(E)$ Many-Body & Reactive FFs ({sum(1 for p in pots if p.category == 'manybody')})** (`potentials.ff`) | {many} |\n"
            f"| **DFT Dispersion Overlays ({cnt['n_dispersion']})** (`potentials.dispersion`) | {disp} *(composable with any MLIP: `pot_mlip + gmd.potential(\"dftd3:pbe\")`)* |\n"
            f"| **Subwarp-CUDA MM, Constraints & Polarizable/FEP** | `SETTLE` & `RATTLE`, CHARMM (`Urey-Bradley`, Improper, 2D `CMAP`), Class-II (`9-6` LJ, 6th-power, quartic, cross), `cuFFT` PME, Virtual Sites, `NBFix`, `QEq` (`const_q`/`conp`), `Thole`, Softcore `FEP` + `BAR`/`MBAR` |\n"
            f"| **Collective Variables ({cnt['n_cvs']}) & Biases ({cnt['n_biases']})** (`sampling`) | {cvs} · {biases} |\n"
            f"| **Post-Processing Analyzers ({cnt['n_analyzers']})** (`workflows.analysis`) | {an} |"
        )

    if sec in ("analyzers", "all"):
        if sec == "all":
            blocks.append("\n### Post-Processing Trajectory Analyzers (`generativemd.analysis`)\n")
        ans = discover_analyzers()
        if zh:
            blocks.append(
                "| 注册键名 (`gmd.analyze`) | 直接调用函数 | 可选参数 | 输出物理量与物理含义 |\n"
                "| :--- | :--- | :--- | :--- |"
            )
            for a in ans:
                p_txt = ", ".join(f"`{x}`" for x in a.params[:5]) if a.params else "—"
                blocks.append(f"| `\"{a.key}\"` | `{a.func_name}` | {p_txt} | {a.summary_zh} |")
        else:
            blocks.append(
                "| Registry Key (`gmd.analyze`) | Direct Function | Key Parameters | Observable & Description |\n"
                "| :--- | :--- | :--- | :--- |"
            )
            for a in ans:
                p_txt = ", ".join(f"`{x}`" for x in a.params[:5]) if a.params else "—"
                blocks.append(f"| `\"{a.key}\"` | `{a.func_name}` | {p_txt} | {a.summary_en} |")

    if sec in ("sampling", "all"):
        if sec == "all":
            blocks.append("\n### Collective Variables (`gmd.CV`) & Enhanced-Sampling Biases (`generativemd.sampling`)\n")
        blocks.append(
            "| Symbol | Signature | Summary |\n"
            "| :--- | :--- | :--- |"
        )
        for item in (*discover_cvs(), *discover_biases()):
            blocks.append(f"| `{item.symbol}` | `{item.signature}` | {item.summary_en} |")

    if sec in ("integrators", "all"):
        if sec == "all":
            blocks.append("\n### Dynamical Integrators (`generativemd.simulation`)\n")
        blocks.append(
            "| Class | Constructor Signature | Description |\n"
            "| :--- | :--- | :--- |"
        )
        for item in discover_integrators():
            blocks.append(f"| `{item.symbol}` | `{item.signature}` | {item.summary_en} |")

    return "\n".join(blocks)


def _sanitize_doc_for_myst(doc: str) -> str:
    """Convert light reStructuredText inline markup in Python docstrings to clean MyST Markdown."""
    import re

    out = doc.strip()
    # Replace :role:`target` with `target`
    out = re.sub(r":[a-zA-Z0-9_.-]+:`([^`]+)`", r"`\1`", out)
    # Replace double backticks ``foo`` with single backticks `foo`
    out = out.replace("``", "`")
    # Escape bare angle-bracket URLs or stray HTML-like tokens outside code spans if any
    return out


def _ast_extract_potential_details(py_path: Path) -> dict[str, object]:
    """Extract rich documentation metadata from a potential module using AST only."""
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    module_doc = ast.get_docstring(tree) or ""
    presets: list[str] = []
    public_funcs: list[tuple[str, str, str]] = []
    public_classes: list[tuple[str, str, tuple[str, ...]]] = []

    for node in tree.body:
        target_name = ""
        val_node = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value

        if target_name.endswith(("PRESETS", "_SPECS", "_TABLE")) and isinstance(
            val_node, ast.Dict
        ):
            for k in val_node.keys:
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and k.value not in presets
                ):
                    presets.append(k.value)

        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            try:
                args_str = ast.unparse(node.args)
            except (ValueError, TypeError, AttributeError):
                args_str = "..."
            ret_str = ""
            if node.returns is not None:
                try:
                    ret_str = f" -> {ast.unparse(node.returns)}"
                except (ValueError, TypeError, AttributeError):
                    ret_str = ""
            sig = f"{node.name}({args_str}){ret_str}"
            fdoc = ast.get_docstring(node) or ""
            public_funcs.append((node.name, sig, fdoc))

        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            cdoc = ast.get_docstring(node) or ""
            fields: list[str] = []
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and not item.target.id.startswith("_")
                ):
                    try:
                        ann = ast.unparse(item.annotation)
                    except (ValueError, TypeError, AttributeError):
                        ann = ""
                    fields.append(f"{item.target.id}: {ann}" if ann else item.target.id)
            public_classes.append((node.name, cdoc, tuple(fields)))

    return {
        "module_doc": module_doc,
        "presets": tuple(presets),
        "public_funcs": tuple(public_funcs),
        "public_classes": tuple(public_classes),
    }


_CATEGORY_META: dict[str, tuple[str, str]] = {
    "mlip": ("Machine-Learning Interatomic Potentials (MLIPs)", "MLIP"),
    "pairwise": ("Pairwise Empirical Force Fields", "Pairwise FF"),
    "manybody": ("Many-Body & Reactive Force Fields", "Many-Body FF"),
    "dispersion": ("DFT Dispersion Corrections", "Dispersion"),
}


_ARCH_ONLY_MLIPS: frozenset[str] = frozenset(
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


def render_potential_page_markdown(entry: PotentialCatalogEntry) -> str:
    """Render a standalone MyST Markdown documentation page for one potential frontend."""
    pot_dir = Path(_potentials_pkg.__file__).resolve().parent
    subpkg = _potentials_pkg.POTENTIAL_SUBPACKAGES[entry.name]
    py_path = pot_dir / subpkg / f"{entry.name}.py"
    details = _ast_extract_potential_details(py_path)

    is_arch_only = entry.name in _ARCH_ONLY_MLIPS
    _, cat_badge = _CATEGORY_META.get(entry.category, ("Potentials", entry.category))
    title = f"`{entry.name}` — {cat_badge}"

    presets_summary = (
        ", ".join(f'`"{p}"`' for p in entry.presets)
        if entry.presets
        else "Checkpoint / parameter file"
    )
    lines: list[str] = [
        f"# {title}",
        "",
        f"*{entry.summary_en}.*",
        "",
        f"> **中文简介**：{entry.summary_zh}。",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| **Canonical `frontend` key** | `{entry.name}` |",
        f"| **Category** | {cat_badge} |",
        f"| **Python Module** | `{entry.module}` |",
        f"| **Primary Tracer / Loader** | `{entry.loader_fn}` |",
        f"| **Accepted Input Formats** | {entry.input_spec_en} |",
        f"| **Built-in Presets** | {presets_summary} |",
        "",
    ]

    if is_arch_only:
        lines.extend(
            [
                ":::{warning}",
                "**Architecture-only template (no bundled pretrained weights)**:",
                f"Calling `{entry.name}` with a preset name raises `ValueError` by default so untrained",
                "random weights can never be used silently in physical MD. Pass a trained `.npz` archive",
                "(saved via `generativemd.potentials.mlip.save_mlip_params_npz`) or populated parameter",
                "dataclass, or pass `allow_random_weights=True` explicitly for compiler/architecture benchmarking.",
                ":::",
                "",
            ]
        )

    mod_doc = str(details["module_doc"]).strip()
    if mod_doc:
        lines.extend(
            [
                "## Overview & Physics",
                "",
                "```text",
                mod_doc,
                "```",
                "",
            ]
        )

    # Usage examples tailored to category & live presets
    first_preset = entry.presets[0] if entry.presets else None
    if entry.category == "dispersion":
        spec_arg = f'"{entry.name}:{first_preset or "pbe"}"'
        py_example = (
            "import generativemd as gmd\n\n"
            f'disp = gmd.potential({spec_arg}, species=["C", "H", "O"])\n'
            'base = gmd.potential("model.pt", species=["C", "H", "O"])\n'
            "pot = base + disp  # Hybrid MLIP + Dispersion\n\n"
            'sys = gmd.load("system.extxyz")\n'
            "with gmd.Simulation(sys, pot, device=\"cuda\") as sim:\n"
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=1.0, temp_k=300.0))\n"
        )
        toml_model = f"{entry.name}:{first_preset or 'pbe'}"
    elif entry.category in ("pairwise", "manybody"):
        if first_preset is not None:
            spec_arg = f'"{entry.name}:{first_preset}"'
            toml_model = f"{entry.name}:{first_preset}"
        else:
            spec_arg = f'"params.{entry.name}", frontend="{entry.name}"'
            toml_model = f"params.{entry.name}"
        py_example = (
            "import generativemd as gmd\n\n"
            f"pot = gmd.potential({spec_arg})\n"
            'sys = gmd.load("structure.extxyz")\n'
            "with gmd.Simulation(sys, pot, device=\"cuda\") as sim:\n"
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=1.0, temp_k=300.0))\n"
            '    print(f"{res.ns_per_day:.2f} ns/day")\n'
        )
    elif is_arch_only:
        spec_arg = f'"trained_{entry.name}.npz", frontend="{entry.name}", species=["O", "H"], precision="fp16"'
        toml_model = f"trained_{entry.name}.npz"
        bench_preset = first_preset or entry.name
        py_example = (
            "import generativemd as gmd\n\n"
            f"# Load user-trained weights saved via save_mlip_params_npz(...):\n"
            f"pot = gmd.potential({spec_arg})\n"
            f'# For compiler/architecture benchmarking only (explicit opt-in to untrained random weights):\n'
            f'# pot = gmd.potential("{entry.name}:{bench_preset}", species=["O", "H"], allow_random_weights=True)\n'
            'sys = gmd.load("water.extxyz")\n'
            "with gmd.Simulation(sys, pot, device=\"cuda\") as sim:\n"
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=0.5, temp_k=300.0))\n"
            '    print(f"{res.ns_per_day:.2f} ns/day")\n'
        )
    else:
        if first_preset is not None:
            spec_arg = f'"{entry.name}:{first_preset}", species=["O", "H"], precision="fp16"'
            toml_model = f"{entry.name}:{first_preset}"
        else:
            spec_arg = f'"model_checkpoint", frontend="{entry.name}", species=["O", "H"], precision="fp16"'
            toml_model = "model_checkpoint"
        py_example = (
            "import generativemd as gmd\n\n"
            f"pot = gmd.potential({spec_arg})\n"
            'sys = gmd.load("water.extxyz")\n'
            "with gmd.Simulation(sys, pot, device=\"cuda\") as sim:\n"
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=0.5, temp_k=300.0))\n"
            '    print(f"{res.ns_per_day:.2f} ns/day")\n'
        )

    lines.extend(
        [
            "## Quick Usage",
            "",
            "### Python API",
            "",
            "```python",
            py_example.rstrip(),
            "```",
            "",
            "### Standalone CLI (`gmd.toml`)",
            "",
            "```toml",
            "[potential]",
            f'model = "{toml_model}"',
            f'frontend = "{entry.name}"',
            'precision = "fp16"',
            "",
            "[simulation]",
            'input = "structure.extxyz"',
            "steps = 10000",
            "dt_fs = 1.0",
            "temp_k = 300.0",
            "```",
            "",
        ]
    )

    if entry.presets:
        lines.extend(
            [
                "## Built-in Presets",
                "",
                "| Preset Key | Usage Shorthand |",
                "| :--- | :--- |",
            ]
        )
        for p in entry.presets:
            lines.append(f'| `"{p}"` | `gmd.potential("{entry.name}:{p}")` |')
        lines.append("")

    public_classes = details["public_classes"]
    if public_classes:
        lines.extend(["## Parameter & Model Data Classes", ""])
        for cname, cdoc, fields in public_classes:
            lines.append(f"### `class {cname}`")
            lines.append("")
            if cdoc:
                lines.append(_sanitize_doc_for_myst(_first_doc_line(cdoc)))
                lines.append("")
            if fields:
                lines.append("```python")
                for fl in fields:
                    lines.append(f"  {fl}")
                lines.append("```")
                lines.append("")

    public_funcs = details["public_funcs"]
    if public_funcs:
        lines.extend(["## Public Functions", ""])
        for fname, sig, fdoc in public_funcs:
            lines.append(f"### `{fname}`")
            lines.append("")
            lines.append("```python")
            lines.append(f"def {sig}")
            lines.append("```")
            lines.append("")
            if fdoc:
                lines.append(_sanitize_doc_for_myst(_first_doc_line(fdoc)))
                lines.append("")

    lines.extend(
        [
            "---",
            "",
            f"*Auto-generated directly from `{entry.module}` at Sphinx build time.*",
            "",
        ]
    )
    return "\n".join(lines)


def generate_potential_docs(out_dir: str | Path) -> list[Path]:
    """Auto-generate `index.md` and one dedicated Sphinx page per potential in `out_dir`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pots = discover_potentials()
    written: list[Path] = []

    by_cat: dict[str, list[PotentialCatalogEntry]] = {
        "mlip": [],
        "pairwise": [],
        "manybody": [],
        "dispersion": [],
    }
    for p in pots:
        by_cat.setdefault(p.category, []).append(p)

    idx_lines: list[str] = [
        "# Interatomic Potentials Catalog",
        "",
        f"Every one of GenerativeMD's **{len(pots)} canonical interatomic potentials** has its own dedicated reference page automatically generated from the Python source code (`generativemd.potentials.*`) at Sphinx build time.",
        "",
        "All potentials lower through the exact same Array-API $\\to$ `TensorIR` $\\to$ AOT CUDA/CPU compiler pipeline and compose freely with the hybrid algebra (`pot_a + pot_b`, `pot.on_species(...)`, `pot.on_atoms(...)`, `@gmd.custom_potential`).",
        "",
    ]

    for cat_key in ("mlip", "pairwise", "manybody", "dispersion"):
        cat_entries = by_cat.get(cat_key, [])
        if not cat_entries:
            continue
        cat_heading, _ = _CATEGORY_META[cat_key]
        idx_lines.extend(
            [
                f"## {cat_heading} ({len(cat_entries)})",
                "",
                "| Potential | Module | Architecture / Physics | Built-in Presets & Inputs |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for p in cat_entries:
            idx_lines.append(
                f"| [`{p.name}`]({p.name}.md) | `{p.module}` | {p.summary_en} | {_format_presets_col(p, 'en')} |"
            )
        idx_lines.extend(
            [
                "",
                "```{toctree}",
                ":hidden:",
                f":caption: {cat_heading}",
                "",
            ]
        )
        for p in cat_entries:
            idx_lines.append(p.name)
        idx_lines.extend(["```", ""])

    idx_path = dest / "index.md"
    idx_text = "\n".join(idx_lines)
    if not idx_path.exists() or idx_path.read_text(encoding="utf-8") != idx_text:
        idx_path.write_text(idx_text, encoding="utf-8")
    written.append(idx_path)

    expected_names = {"index.md"}
    for p in pots:
        p_path = dest / f"{p.name}.md"
        expected_names.add(p_path.name)
        p_text = render_potential_page_markdown(p)
        if not p_path.exists() or p_path.read_text(encoding="utf-8") != p_text:
            p_path.write_text(p_text, encoding="utf-8")
        written.append(p_path)

    # Remove stale generated pages if a potential module is ever removed
    for old_md in dest.glob("*.md"):
        if old_md.name not in expected_names:
            old_md.unlink()

    return written


def sync_readme_catalog(readme_path: str | Path | None = None, *, check_only: bool = False) -> bool:
    """Update (or verify when `check_only=True`) the auto-generated catalog block in `README.md`."""
    path = (
        Path(readme_path)
        if readme_path is not None
        else Path(__file__).resolve().parents[2] / "README.md"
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
    parser.add_argument(
        "--section",
        default="all",
        choices=("all", "potentials", "analyzers", "sampling", "integrators", "readme_potentials"),
    )
    parser.add_argument("--lang", default="en", choices=("en", "zh"))
    parser.add_argument("--sync-readme", action="store_true", help="Update README.md catalog block in place")
    parser.add_argument("--check-readme", action="store_true", help="Exit non-zero if README.md catalog drifted")
    args = parser.parse_args(argv)

    if args.check_readme:
        ok = sync_readme_catalog(check_only=True)
        if not ok:
            print("README.md catalog is out of sync; run `gmd-py sync-docs`.", file=sys.stderr)
            return 1
        print("README.md catalog is up to date.")
        return 0

    if args.sync_readme:
        sync_readme_catalog(check_only=False)
        print("Synced auto-generated catalog in README.md.")
        return 0

    print(render_catalog_markdown(args.section, lang=args.lang))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
