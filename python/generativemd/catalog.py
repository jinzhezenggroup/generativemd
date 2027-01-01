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
from typing import TypedDict

from . import potentials as _potentials_pkg
from .core import simulation as _sim_mod
from .core.jax_adapters import JAX_ADAPTERS
from .core.torch_adapters import TORCH_ADAPTERS
from .sampling import bias as _sampling_mod
from .sampling import cv as _cv_mod
from .sampling import plumed as _plumed_mod  # noqa: F401 - register PlumedBias subclass
from .workflows import analysis as _analysis_mod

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


# Curated bilingual enrichment keyed by canonical frontend name; any newly added
# module in `generativemd/potentials/` not listed here automatically falls back
# to its AST docstring + live `*_PRESETS` keys with zero manual doc edits needed.
_POTENTIAL_HINTS: dict[str, tuple[str, str, str, str, str]] = {
    "deepmd": (
        "mlip",
        "`.pt`, `.pth`, `.pt2`, `.dp`, `.pb`, `.json`, `.jax` (`head=...` for multi-task)",
        "`.pt` / `.pth` / `.pt2` / `.dp` / `.pb` / `.json`（多任务传 `head=...`）",
        "Unified DeePMD-kit frontend auto-detecting single- & multi-task DPA4C, DPA4, DPA-4.5, DPA3, `se_atten_v2`, and `se_e2_a` (incl. zero-TF `.pb`)",
        "统一 DeePMD 前端：自动识别单任务与多任务 `DPA4C`、`DPA4`、`DPA-4.5`、`DPA3`、`se_atten_v2` 与 `se_e2_a`（含零 TF 依赖 `.pb` 直载）",
    ),
    "nep": (
        "mlip",
        "`nep.txt` (NEP3 / NEP4 / NEP89)",
        "`nep.txt`（NEP3 / NEP4 / NEP89）",
        "Neuroevolution Potential (Chebyshev radial + Legendre $L \\le 4$ + 5-body descriptors)",
        "神经演化势（Chebyshev 径向基 + Legendre $L \\le 4$ 三体 + 五体描述符）",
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
            p.name
            for i, p in enumerate(sig.parameters.values())
            if i > 0 and p.name != "selector"
        )
        doc_en = _first_doc_line(inspect.getdoc(fn))
        doc_zh = _ANALYZER_ZH.get(key, doc_en)
        fn_name = str(getattr(fn, "__name__", key))
        out.append(
            AnalyzerCatalogEntry(
                key=key,
                func_name=f"gmd.{fn_name}",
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
        if name.startswith("_") or name == "from_dict":
            continue
        sig = str(inspect.signature(member))
        doc = (
            _first_doc_line(inspect.getdoc(member))
            or f"`CV.{name}` collective variable"
        )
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
        sig = (
            str(inspect.signature(cls.__init__))
            .replace("(self, ", "(")
            .replace("(self)", "()")
        )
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
        t_ad = ", ".join(f"`{a}`" for a in TORCH_ADAPTERS)
        j_ad = ", ".join(f"`{a}`" for a in JAX_ADAPTERS)
        if zh:
            blocks.append(
                "| 编译入口 / `frontend` | Python 模块 | 模型架构 / 物理形式 | 内置适配器、预设与输入格式 |\n"
                "| :--- | :--- | :--- | :--- |\n"
                f"| `gmd.torch_potential` *(零 Array-API)* | `generativemd.core.torch_adapters` | PyTorch Core ATen FX $\\to$ 动态 `(N, E)` TensorIR 直编（零 PyTorch 运行时 `.so`） | 内置适配器：{t_ad}；支持任意 `torch.nn.Module`（也可直接传 `gmd.potential(model)`） |\n"
                f"| `gmd.jax_potential` *(零 Array-API)* | `generativemd.core.jax_adapters` | JAX `ClosedJaxpr` $\\to$ 动态 `(N, E)` TensorIR 直编（零 JAX 运行时 `.so`） | 内置适配器：{j_ad}；支持 Flax Linen、GRACE 与任意纯 JAX 函数 |"
            )
            for p in pots:
                blocks.append(
                    f"| `{p.name}` | `{p.module}` | {p.summary_zh} | {_format_presets_col(p, 'zh')} |"
                )
        else:
            blocks.append(
                "| Entry Point / `frontend` Key | Module | Architecture / Functional Form | Live Adapters, Presets & Accepted Input |\n"
                "| :--- | :--- | :--- | :--- |\n"
                f"| `gmd.torch_potential` *(Zero-Array-API)* | `generativemd.core.torch_adapters` | Unmodified PyTorch `nn.Module` $\\to$ Core ATen FX $\\to$ dynamic `(N, E)` TensorIR (zero-PyTorch `.so`) | Built-in adapters: {t_ad} (also auto-dispatched by `gmd.potential(model)`) |\n"
                f"| `gmd.jax_potential` *(Zero-Array-API)* | `generativemd.core.jax_adapters` | Unmodified JAX / Flax / GRACE $\\to$ `ClosedJaxpr` $\\to$ dynamic `(N, E)` TensorIR (zero-JAX `.so`) | Built-in adapters: {j_ad} (also auto-dispatched by `gmd.potential(flax_mod, params=...)`) |"
            )
            for p in pots:
                blocks.append(
                    f"| `{p.name}` | `{p.module}` | {p.summary_en} | {_format_presets_col(p, 'en')} |"
                )

    if sec == "readme_potentials":
        pots = discover_potentials()
        mlips = ", ".join(f"`{p.name}`" for p in pots if p.category == "mlip")
        t_ad = ", ".join(f"`{a}`" for a in TORCH_ADAPTERS)
        j_ad = ", ".join(f"`{a}`" for a in JAX_ADAPTERS)
        pairs = ", ".join(f"`{p.name}`" for p in pots if p.category == "pairwise")
        many = ", ".join(f"`{p.name}`" for p in pots if p.category == "manybody")
        disp = ", ".join(f"`{p.name}`" for p in pots if p.category == "dispersion")
        an = ", ".join(f"`{a.key}`" for a in discover_analyzers())
        cvs = ", ".join(f"`{c.symbol.removeprefix('gmd.')}`" for c in discover_cvs())
        biases = ", ".join(
            f"`{b.symbol.removeprefix('gmd.')}`" for b in discover_biases()
        )
        cnt = catalog_counts()
        blocks.append(
            f"| Subsystem (Auto-Generated via `gmd-py sync-docs`) | Registered Modules & Symbols |\n"
            f"| :--- | :--- |\n"
            f"| **Zero-Array-API PyTorch MLIPs** (`gmd.torch_potential`) | {t_ad} *(compiles unmodified `torch.nn.Module` via Core ATen FX into zero-PyTorch `.so`)* |\n"
            f"| **Zero-Array-API JAX / Flax MLIPs** (`gmd.jax_potential`) | {j_ad} *(compiles unmodified JAX/Flax/GRACE via `ClosedJaxpr` into zero-JAX `.so`)* |\n"
            f"| **Native Array-API MLIPs ({cnt['n_mlips']})** (`potentials.mlip`) | {mlips} *(unified `deepmd` supports DPA4C, DPA4, DPA-4.5, DPA3, `se_atten_v2`, `se_e2_a/r`, `se_e3`, incl. zero-TF `.pb`)* |\n"
            f"| **CSR-Fused Pairwise Potentials ({sum(1 for p in pots if p.category == 'pairwise')})** (`potentials.ff`) | {pairs} |\n"
            f"| **$O(E)$ Many-Body & Reactive FFs ({sum(1 for p in pots if p.category == 'manybody')})** (`potentials.ff`) | {many} |\n"
            f'| **DFT Dispersion Overlays ({cnt["n_dispersion"]})** (`potentials.dispersion`) | {disp} *(composable with any MLIP: `pot_mlip + gmd.potential("dftd3:pbe")`)* |\n'
            f"| **Subwarp-CUDA MM, Constraints & Polarizable/FEP** | `SETTLE` & `RATTLE`, CHARMM (`Urey-Bradley`, Improper, 2D `CMAP`), Class-II (`9-6` LJ, 6th-power, quartic, cross), `cuFFT` PME, Virtual Sites, `NBFix`, `QEq` (`const_q`/`conp`), `Thole`, Softcore `FEP` + `BAR`/`MBAR` |\n"
            f"| **Collective Variables ({cnt['n_cvs']}) & Biases ({cnt['n_biases']})** (`sampling`) | {cvs} · {biases} |\n"
            f"| **Post-Processing Analyzers ({cnt['n_analyzers']})** (`workflows.analysis`) | {an} |"
        )

    if sec in ("analyzers", "all"):
        if sec == "all":
            blocks.append(
                "\n### Post-Processing Trajectory Analyzers (`generativemd.analysis`)\n"
            )
        ans = discover_analyzers()
        if zh:
            blocks.append(
                "| 注册键名 (`gmd.analyze`) | 直接调用函数 | 可选参数 | 输出物理量与物理含义 |\n"
                "| :--- | :--- | :--- | :--- |"
            )
            for a in ans:
                p_txt = ", ".join(f"`{x}`" for x in a.params[:5]) if a.params else "—"
                blocks.append(
                    f'| `"{a.key}"` | `{a.func_name}` | {p_txt} | {a.summary_zh} |'
                )
        else:
            blocks.append(
                "| Registry Key (`gmd.analyze`) | Direct Function | Key Parameters | Observable & Description |\n"
                "| :--- | :--- | :--- | :--- |"
            )
            for a in ans:
                p_txt = ", ".join(f"`{x}`" for x in a.params[:5]) if a.params else "—"
                blocks.append(
                    f'| `"{a.key}"` | `{a.func_name}` | {p_txt} | {a.summary_en} |'
                )

    if sec in ("sampling", "all"):
        if sec == "all":
            blocks.append(
                "\n### Collective Variables (`gmd.CV`) & Enhanced-Sampling Biases (`generativemd.sampling`)\n"
            )
        blocks.append("| Symbol | Signature | Summary |\n| :--- | :--- | :--- |")
        for item in (*discover_cvs(), *discover_biases()):
            blocks.append(
                f"| `{item.symbol}` | `{item.signature}` | {item.summary_en} |"
            )

    if sec in ("integrators", "all"):
        if sec == "all":
            blocks.append("\n### Dynamical Integrators (`generativemd.simulation`)\n")
        blocks.append(
            "| Class | Constructor Signature | Description |\n| :--- | :--- | :--- |"
        )
        for item in discover_integrators():
            blocks.append(
                f"| `{item.symbol}` | `{item.signature}` | {item.summary_en} |"
            )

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


class _PotentialDetails(TypedDict):
    module_doc: str
    presets: tuple[str, ...]
    public_funcs: tuple[tuple[str, str, str], ...]
    public_classes: tuple[tuple[str, str, tuple[str, ...]], ...]


def _ast_extract_potential_details(py_path: Path) -> _PotentialDetails:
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
            'with gmd.Simulation(sys, pot, device="cuda") as sim:\n'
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
            'with gmd.Simulation(sys, pot, device="cuda") as sim:\n'
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=1.0, temp_k=300.0))\n"
            '    print(f"{res.ns_per_day:.2f} ns/day")\n'
        )
    elif is_arch_only:
        spec_arg = f'"trained_{entry.name}.npz", frontend="{entry.name}", species=["O", "H"], precision="fp32"'
        toml_model = f"trained_{entry.name}.npz"
        bench_preset = first_preset or entry.name
        py_example = (
            "import generativemd as gmd\n\n"
            f"# Load user-trained weights saved via save_mlip_params_npz(...):\n"
            f"pot = gmd.potential({spec_arg})\n"
            f"# For compiler/architecture benchmarking only (explicit opt-in to untrained random weights):\n"
            f'# pot = gmd.potential("{entry.name}:{bench_preset}", species=["O", "H"], allow_random_weights=True)\n'
            'sys = gmd.load("water.extxyz")\n'
            'with gmd.Simulation(sys, pot, device="cuda") as sim:\n'
            "    res = sim.run(steps=10_000, integrator=gmd.NVT(dt_fs=0.5, temp_k=300.0))\n"
            '    print(f"{res.ns_per_day:.2f} ns/day")\n'
        )
    else:
        if first_preset is not None:
            spec_arg = (
                f'"{entry.name}:{first_preset}", species=["O", "H"], precision="fp32"'
            )
            toml_model = f"{entry.name}:{first_preset}"
        else:
            spec_arg = f'"model_checkpoint", frontend="{entry.name}", species=["O", "H"], precision="fp32"'
            toml_model = "model_checkpoint"
        py_example = (
            "import generativemd as gmd\n\n"
            f"pot = gmd.potential({spec_arg})\n"
            'sys = gmd.load("water.extxyz")\n'
            'with gmd.Simulation(sys, pot, device="cuda") as sim:\n'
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
            'precision = "fp32"',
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

    t_ad = ", ".join(f"`{a}`" for a in TORCH_ADAPTERS)
    j_ad = ", ".join(f"`{a}`" for a in JAX_ADAPTERS)
    idx_lines: list[str] = [
        "# Interatomic Potentials Catalog",
        "",
        f"GenerativeMD combines **zero-Array-API AOT compilers for PyTorch (`gmd.torch_potential`) and JAX/Flax (`gmd.jax_potential`)** with **{len(pots)} native Array-API interatomic potential modules** (`generativemd.potentials.*`), each with an auto-generated reference page.",
        "",
        "All potentials lower through [`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler)'s dynamic `(N, E)` `TensorIR` $\\to$ AOT CUDA/CPU pipeline into standalone `~1 MB` shared libraries (zero PyTorch/JAX runtime dependency) and compose freely via hybrid algebra (`pot_a + pot_b`, `pot.on_species(...)`, `pot.on_atoms(...)`, `@gmd.custom_potential`).",
        "",
        "## Zero-Array-API PyTorch & JAX MLIP Compilers (2)",
        "",
        "| Compiler Entry Point | Module | Supported Upstream Ecosystems (Auto-Introspected) |",
        "| :--- | :--- | :--- |",
        f"| [`torch_mlip`](torch_mlip.md) (`gmd.torch_potential`) | `generativemd.core.torch_adapters` | {t_ad} *(auto-dispatched by `gmd.potential(torch_model)`)* |",
        f"| [`jax_mlip`](jax_mlip.md) (`gmd.jax_potential`) | `generativemd.core.jax_adapters` | {j_ad} *(auto-dispatched by `gmd.potential(flax_mod, params=...)`)* |",
        "",
        "```{toctree}",
        ":hidden:",
        ":caption: Zero-Array-API MLIP Compilers",
        "",
        "torch_mlip",
        "jax_mlip",
        "```",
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

    expected_names = {"index.md", "torch_mlip.md", "jax_mlip.md"}

    torch_page = "\n".join(
        [
            "# Zero-Array-API PyTorch MLIP Compiler (`gmd.torch_potential`)",
            "",
            "Compiles PyTorch `torch.nn.Module` models and edge-graph functions directly via PyTorch Core ATen FX (`generativemd.compiler.torch_export.trace_torch_edge_mlip`) into dynamic `(N, E)` TensorIR, derives exact analytical forces $-\\nabla_{\\mathbf{R}} E$ and 6-component virials via symbolic reverse-mode AD, and AOT-compiles a standalone **zero-PyTorch CUDA `.so`** (`~1 MB`).",
            "",
            "## Module & Graph Requirements",
            "",
            "Arbitrary PyTorch modules cannot be compiled without meeting the edge-graph tracing contract below:",
            "",
            '1. **Input / output signature** (required for `adapter="callable"`, handled automatically by built-in adapters where compatible):',
            "   - **4-argument form**: `forward(edge_vec, dst_idx, src_idx, dst_type)`",
            "   - **6-argument form**: `forward(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)`",
            "   - Tensor shapes: `edge_vec` `(E, 3)` displacement vectors $\\mathbf{r}_j - \\mathbf{r}_i$, `dst_idx` / `src_idx` `(E,)` `int64` atom indices, `dst_type` `(N,)` `int64` species indices (`0 .. n_species - 1`).",
            "   - Return value: scalar `total_energy` or tuple `(total_energy, atom_energy)` with `atom_energy` of shape `(N,)`.",
            "2. **Pure energy forward only**:",
            "   - Do **not** call `torch.autograd.grad(...)` / `.backward()` inside `forward` — conservative forces and virials are derived symbolically by the compiler.",
            "   - Do **not** run neighbor-list construction inside `forward` or rely on absolute Cartesian coordinates; geometry must enter through `edge_vec` so translation invariance and virials stay exact.",
            "3. **`torch.fx` (`make_fx`) traceability**:",
            "   - Fixed hyperparameter loops (e.g. `for layer in self.interactions:`) are supported.",
            "   - Data-dependent Python control flow (`if x.item() > 0:`, `while`), `.numpy()`, or `.tolist()` escapes are **not** supported.",
            "4. **Standard Core ATen ops only (no opaque custom CUDA/C++ kernels)**:",
            "   - Opaque third-party C++/CUDA/Triton extensions (such as `cuEquivariance`, custom `torch_scatter` C++ kernels, or Triton ops) must be disabled in favor of pure PyTorch ops before tracing.",
            "   - `e3nn` TorchScript modules are automatically unscripted by `unscript_e3nn_module` prior to tracing.",
            "5. **Dynamic axes `(N, E)` and deterministic `eval()` mode**:",
            "   - Dynamic tensor dimensions must scale with atom count `N` or edge count `E` (using `index_add` / `scatter_add` for message passing); arbitrary dynamic 3-body/4-body triplet index lists `T` are not directly traced as a third dynamic axis.",
            "   - Modules are traced in `.eval()` mode and must not depend on stochastic `Dropout` or mutating `BatchNorm` buffers.",
            "",
            "## Built-In Thin Adapters (`generativemd.core.torch_adapters.TORCH_ADAPTERS`)",
            "",
            f'Auto-detected by `adapter="auto"` (also auto-dispatched when passing an `nn.Module` directly to `gmd.potential(model)`): {t_ad}.',
            "",
            "| Adapter | Upstream Package | Status & Notes |",
            "| :--- | :--- | :--- |",
            "| `mace` | `mace-torch` (`MACE`, `ScaleShiftMACE`) | **Direct module adapter**: auto-infers `rcut` and `species`, unscripts `e3nn`, bypasses internal `autograd.grad`. |",
            "| `nequip` / `allegro` | `nequip` / `allegro` (`SequentialGraphNetwork`) | **Graph-dict adapter**: passes `edge_vectors`, `edge_lengths`, `edge_index`, `atom_types`; pass explicit `rcut` and `species`. |",
            '| `sevennet`, `orb`, `mattersim`, `pet`, `fairchem`, `torchani` | `sevenn`, `orb-models`, `mattersim`, `metatrain`, `fairchem-core`, `torchani` | **Generic graph-dict adapter**: works when the module accepts a plain dict of edge tensors; if a specific release expects a custom container class (e.g. `AtomicData`/`PyG Data`) or computes forces inside `forward`, wrap the inner energy layers in a ~10-line `edge_fn` and pass `adapter="callable"`. |',
            "| `callable` | Any custom `torch.nn.Module` or function | Direct 4-arg or 6-arg edge-graph energy function. |",
            "",
            "## Concrete Software Examples",
            "",
            "### 1. `mace-torch` (`MACE-OFF23` / `MACE-MP-0`)",
            "",
            "```python",
            'from mace.calculators import mace_off  # or mace_mp(model="medium", default_dtype="float32")',
            "import generativemd as gmd",
            "",
            "# Extract the underlying unmodified torch.nn.Module (disable cuEquivariance so pure PyTorch ops are traced)",
            'calc = mace_off(model="small", device="cpu", default_dtype="float32", enable_cueq=False)',
            "mace_model = calc.models[0]",
            "",
            "# rcut and species are auto-inferred from mace_model; precision defaults to IEEE fp32",
            'pot = gmd.potential(mace_model)  # equivalent to gmd.torch_potential(mace_model, precision="fp32")',
            "",
            'sys = gmd.load("water.extxyz")',
            'with gmd.Simulation(sys, pot, device="cuda") as sim:',
            "    res = sim.run(10_000, integrator=gmd.CSVR(temp=300.0, dt_fs=0.5, tau_fs=100.0))",
            '    print(f"MACE-OFF23 throughput: {res.ns_per_day:.2f} ns/day")',
            "```",
            "",
            "### 2. `nequip` / `allegro` (`SequentialGraphNetwork`)",
            "",
            "```python",
            "import torch",
            "import generativemd as gmd",
            "",
            "# Load an uncompiled/eager NequIP or Allegro SequentialGraphNetwork (energy-only head)",
            "# For checkpoints that wrap the network in ForceOutput, pass the inner energy module.",
            'nequip_energy_model = torch.load("nequip_energy_module.pt", map_location="cpu")',
            "pot = gmd.torch_potential(",
            "    nequip_energy_model,",
            '    adapter="nequip",          # or "allegro"',
            "    rcut=5.0,",
            '    species=["O", "H"],',
            '    precision="fp32",',
            ")",
            "```",
            "",
            "### 3. Wrapping Other Upstream PyTorch MLIPs (`sevenn`, `orb-models`, `mattersim`, `fairchem`, `torchani`)",
            "",
            'When an upstream model expects a library-specific batch/graph object or computes forces inside its outer `forward`, wrap its pure-energy layers in a thin 4-argument function with `adapter="callable"`:',
            "",
            "```python",
            "import torch",
            "import generativemd as gmd",
            "",
            "# Example pattern for an upstream energy module taking (z, edge_vec, edge_index) -> atomic_energies",
            "z_table = torch.tensor([8, 1], dtype=torch.long)  # maps species index [0, 1] -> [O, H]",
            "",
            "def upstream_energy_wrapper(edge_vec, dst_idx, src_idx, dst_type):",
            "    z = z_table[dst_type]",
            "    edge_index = torch.stack([src_idx, dst_idx], dim=0)",
            "    atom_e = my_upstream_energy_net(z=z, edge_vec=edge_vec, edge_index=edge_index)",
            "    return atom_e.sum(), atom_e",
            "",
            "pot = gmd.torch_potential(",
            "    upstream_energy_wrapper,",
            '    adapter="callable",',
            "    rcut=5.0,",
            '    species=["O", "H"],',
            '    precision="fp32",',
            ")",
            "```",
            "",
            "### 4. Custom PyTorch `nn.Module` From Scratch (Plus Hybrid Dispersion Overlay)",
            "",
            "```python",
            "import torch",
            "import torch.nn as nn",
            "import generativemd as gmd",
            "",
            "class SimpleEdgeMPNN(nn.Module):",
            "    def __init__(self, n_species: int = 2, hidden: int = 64, rcut: float = 5.0):",
            "        super().__init__()",
            "        self.rcut = rcut",
            "        self.emb = nn.Embedding(n_species, hidden)",
            "        self.edge_mlp = nn.Sequential(nn.Linear(1 + hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))",
            "        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))",
            "",
            "    def forward(self, edge_vec, dst_idx, src_idx, dst_type):",
            "        r = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)",
            "        cut = 0.5 * (torch.cos(torch.pi * (r / self.rcut).clamp(max=1.0)) + 1.0)",
            "        h = self.emb(dst_type)",
            "        msg = self.edge_mlp(torch.cat([r, h[src_idx]], dim=-1)) * cut",
            "        agg = torch.zeros_like(h).index_add(0, dst_idx, msg)",
            "        atom_e = self.readout(h + agg).squeeze(-1)",
            "        return atom_e.sum(), atom_e",
            "",
            "model = SimpleEdgeMPNN(n_species=2, hidden=64, rcut=5.0)",
            'pot_custom = gmd.potential(model, rcut=5.0, species=["O", "H"], precision="fp32")',
            "# Composes seamlessly with Grimme DFT-D3/D4, ZBL, and classical MM via `+`",
            'pot_hybrid = pot_custom + gmd.potential("dftd3:pbe", species=["O", "H"], precision="fp32")',
            "```",
            "",
            "## Performance Verification (NVIDIA RTX 5090)",
            "",
            "On liquid water with an unmodified `mace-torch` (`64x0e + 64x1o`, $L=2$, `correlation=3`) model, a single `.so` compiled once at `(N=7, E=17)` runs at **`22.9×` (FP32, `F_rmse = 4.19e-8 eV/Å`)** to **`29.4×` (FP16, `39.2 ns/day`)** faster than PyTorch CUDA at `N=96` — with zero PyTorch or `e3nn` needed at simulation runtime.",
            "",
        ]
    )
    jax_page = "\n".join(
        [
            "# Zero-Array-API JAX / Flax MLIP Compiler (`gmd.jax_potential`)",
            "",
            "Compiles JAX, Flax Linen, GRACE (`tensorpotential`), Equinox, and JAX-MD edge-graph models directly via `jax.make_jaxpr` (`generativemd.compiler.jax_export.trace_jax_edge_mlip`) into dynamic `(N, E)` TensorIR, derives exact analytical forces $-\\nabla_{\\mathbf{R}} E$ and 6-component virials via symbolic reverse-mode AD, and AOT-compiles a standalone **zero-JAX CUDA `.so`** (`~1 MB`).",
            "",
            "## Module & Graph Requirements",
            "",
            "1. **Input / output signature**:",
            '   - **Flax Linen (`adapter="flax"`)**: `module.apply(params, edge_vec, dst_idx, src_idx, dst_type)` (or 6-arg with `dst_type_e, src_type_e`) returning `total_energy` or `(total_energy, atom_energy)`.',
            '   - **GRACE (`adapter="grace"`)**: pure-JAX graph-dict forward accepting `{"edge_vectors", "receivers", "senders", "atom_types", "n_atoms"}`.',
            '   - **Generic JAX callable (`adapter="callable"`)**: `fn(params, edge_vec, dst_idx, src_idx, dst_type)` (or without `params` if closed over).',
            "2. **Pure energy forward only**: do not invoke `jax.grad` / `jax.value_and_grad` or neighbor-list construction inside the traced callable; forces and virials are derived symbolically by the compiler.",
            "3. **`jax.make_jaxpr` traceability**: use pure JAX primitives (`Dense`, `LayerNorm`, `jnp.where`, `one_hot`, `silu`/`tanh`, `jax.ops.segment_sum`, `lax.scan`) without Python data-dependent branches on traced values, NumPy escapes, or host callbacks; dynamic dimensions must scale with `(N, E)`.",
            "",
            "## Built-In Thin Adapters (`generativemd.core.jax_adapters.JAX_ADAPTERS`)",
            "",
            f'Auto-detected by `adapter="auto"` (also auto-dispatched when passing a Flax module + `params=...` to `gmd.potential(...)`): {j_ad}.',
            "",
            "## Concrete Software Examples",
            "",
            "### 1. Flax Linen Edge MPNN (`flax.linen`)",
            "",
            "```python",
            "import jax",
            "import jax.numpy as jnp",
            "import flax.linen as nn",
            "import generativemd as gmd",
            "",
            "class EdgeMPNN(nn.Module):",
            "    hidden: int = 64",
            "    rcut: float = 5.0",
            "",
            "    @nn.compact",
            "    def __call__(self, edge_vec, dst_idx, src_idx, dst_type):",
            "        r = jnp.linalg.norm(edge_vec, axis=-1, keepdims=True)",
            "        cut = 0.5 * (jnp.cos(jnp.pi * jnp.clip(r / self.rcut, 0.0, 1.0)) + 1.0)",
            "        h = nn.Dense(self.hidden)(jax.nn.one_hot(dst_type, 2))",
            "        msg = nn.silu(nn.Dense(self.hidden)(jnp.concatenate([r, h[src_idx]], axis=-1))) * cut",
            "        agg = jax.ops.segment_sum(msg, dst_idx, num_segments=dst_type.shape[0])",
            "        atom_e = nn.Dense(1)(nn.silu(h + agg)).squeeze(-1)",
            "        return jnp.sum(atom_e), atom_e",
            "",
            "mod = EdgeMPNN(hidden=64, rcut=5.0)",
            "variables = mod.init(",
            "    jax.random.PRNGKey(0),",
            "    jnp.ones((4, 3), dtype=jnp.float32),",
            "    jnp.zeros((4,), dtype=jnp.int32),",
            "    jnp.zeros((4,), dtype=jnp.int32),",
            "    jnp.zeros((2,), dtype=jnp.int32),",
            ")",
            'pot_flax = gmd.potential(mod, params=variables, rcut=5.0, species=["H", "O"], precision="fp32")',
            "```",
            "",
            "### 2. GRACE (`grace-tensorpotential`)",
            "",
            "```python",
            "from tensorpotential.potentials import grace_fm  # or load your trained GRACE Flax model + params",
            "import generativemd as gmd",
            "",
            "# Pass the underlying pure-JAX GRACE model & params pytree",
            "pot_grace = gmd.jax_potential(",
            "    grace_model,",
            "    params=grace_params,",
            '    adapter="grace",',
            "    rcut=6.0,",
            '    species=["Li", "P", "S"],',
            '    precision="fp32",',
            ")",
            "```",
            "",
            "### 3. Pure JAX / Equinox / JAX-MD Energy Function",
            "",
            "```python",
            "import jax.numpy as jnp",
            "import generativemd as gmd",
            "",
            "def jax_morse_energy(params, edge_vec, dst_idx, src_idx, dst_type):",
            "    r = jnp.linalg.norm(edge_vec, axis=-1)",
            '    exp_term = jnp.exp(-params["alpha"] * (r - params["r0"]))',
            '    pair_e = 0.5 * params["D"] * ((1.0 - exp_term) ** 2 - 1.0)',
            "    return jnp.sum(pair_e)",
            "",
            'params = {"D": jnp.float32(0.34), "alpha": jnp.float32(1.36), "r0": jnp.float32(2.86)}',
            'pot_jax = gmd.jax_potential(jax_morse_energy, params=params, rcut=5.5, species=["Cu"], precision="fp32")',
            "```",
            "",
            "## Performance Verification (NVIDIA RTX 5090)",
            "",
            "An unmodified Flax Linen MPNN compiled via `gmd.jax_potential` produces a standalone **`0.93 MB`** zero-JAX CUDA `.so` matching `jax.value_and_grad` to **`|ΔE| = 1.91e-6 eV`** and **`F_rmse = 4.15e-8 eV/Å`** at `N=96` (`275.0 µs/step`, `157.1 ns/day` at `0.5 fs`).",
            "",
        ]
    )
    for fname, body in (("torch_mlip.md", torch_page), ("jax_mlip.md", jax_page)):
        fpath = dest / fname
        if not fpath.exists() or fpath.read_text(encoding="utf-8") != body:
            fpath.write_text(body, encoding="utf-8")
        written.append(fpath)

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


def sync_readme_catalog(
    readme_path: str | Path | None = None, *, check_only: bool = False
) -> bool:
    """Update (or verify when `check_only=True`) the auto-generated catalog block in `README.md`."""
    if readme_path is not None:
        path = Path(readme_path)
    else:
        repo_readme = Path(__file__).resolve().parents[2] / "README.md"
        path = repo_readme if repo_readme.is_file() else Path.cwd() / "README.md"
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
        choices=(
            "all",
            "potentials",
            "analyzers",
            "sampling",
            "integrators",
            "readme_potentials",
        ),
    )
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
        if not ok:
            print(
                "README.md catalog is out of sync; run `gmd-py sync-docs`.",
                file=sys.stderr,
            )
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
