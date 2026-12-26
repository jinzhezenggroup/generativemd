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
        "preset or `.npz`",
        "预设名或 `.npz`",
        "Behler-Parrinello AEV molecular neural network (`ANI-1x`, `ANI-2x`)",
        "分子对称函数神经网络势（`ANI-1x`、`ANI-2x`）",
    ),
    "nequip": (
        "mlip",
        "`.pth` / `.npz`",
        "`.pth` / `.npz`",
        "$E(3)$-equivariant tensor-product NequIP",
        "$E(3)$ 等变张量积神经网络 NequIP",
    ),
    "painn": (
        "mlip",
        "`.pth` / `.npz`",
        "`.pth` / `.npz`",
        "Polarizable Atom Interaction Neural Network (Schütt et al.)",
        "极化原子相互作用等变网络 PaiNN",
    ),
    "grace": (
        "mlip",
        "preset or checkpoint",
        "预设名或检查点",
        "Graph Atomic Cluster Expansion (`GRACE-1L`, `GRACE-2L`)",
        "图原子簇展开大模型（`GRACE-1L`、`GRACE-2L`）",
    ),
    "esen": (
        "mlip",
        "checkpoint / `.npz`",
        "检查点 / `.npz`",
        "Smooth Equivariant Network (`eSEN` / OMat24)",
        "光滑等变网络大模型（`eSEN` / OMat24）",
    ),
    "uma": (
        "mlip",
        "preset or `.npz`",
        "预设名或 `.npz`",
        "Meta FAIR Universal Models for Atoms (`UMA` Mixture-of-Linear-Experts equivariant GNN)",
        "Meta FAIR `UMA` 混合线性专家（MoLE）等变通用原子大模型",
    ),
    "eqv2": (
        "mlip",
        "preset or `.npz`",
        "预设名或 `.npz`",
        "EquiformerV2 (`eqV2` / OMat24) $SO(2)/SO(3)$ multi-head equivariant attention GNN",
        "EquiformerV2（`eqV2` / OMat24）多头等变注意力图网络",
    ),
    "mattersim": (
        "mlip",
        "preset or `.npz`",
        "预设名或 `.npz`",
        "Microsoft `MatterSim` $O(E)$ 3-body spherical-Bessel / Legendre foundation GNN",
        "Microsoft `MatterSim` $O(E)$ 三体球贝塞尔/勒让德材料基础大模型",
    ),
    "pet": (
        "mlip",
        "preset or `.npz`",
        "预设名或 `.npz`",
        "Point-Edge Transformer (`PET-MAD` / `UPET`) unconstrained edge-token transformer",
        "点-边 Transformer 大模型（`PET-MAD` / `UPET`）",
    ),
    "allegro": (
        "mlip",
        "preset or `.npz`",
        "预设名或 `.npz`",
        "Strictly-local many-body $E(3)$-equivariant `Allegro` tensor-product potential",
        "严格局域多体 $E(3)$ 等变张量积势 `Allegro`",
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
