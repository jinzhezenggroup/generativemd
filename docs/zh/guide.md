# GenerativeMD 中文完整用户手册

欢迎使用 **`GenerativeMD`**（Python 包名 `generativemd`，独立超算可执行程序 `gmd`）。本手册面向中文科研用户，系统介绍 `GenerativeMD` 的编译安装、Python 与 `gmd.toml` 双前端用法、四大主流分子动力学软件（LAMMPS / GPUMD / GROMACS / AMBER）无缝迁移、{{ n_potentials }} 种机器学习势与经验/反应力场、刚性约束（`SETTLE`/`RATTLE`）与 CHARMM/Class-II 力场、热输运与声子力学、路径积分核量子动力学（`PIMD`）、增强采样、{{ n_analyzers }} 种轨迹后处理分析器，以及多核 / 多卡 / 多机分布式并行配置。

---

## 1. 设计理念与四层正交架构

传统分子动力学软件往往面临“**运行速度**”、“**零依赖超算部署**”与“**功能生态丰富度**”难以兼得的困境：`GenerativeMD` 通过与 [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc) TensorIR 编译器深度融合，采用**四层正交架构**，使任意势函数都能无缝组合任意硬件并行后端、任意动力学/量子采样算法以及任意后处理分析器：

1. **L0 势函数与可微物理力场层（分层模块化目录 `potentials/{mlip,ff,dispersion}` 与 `forcefields/`）**：
   - **零 Array-API 重写编译任意 PyTorch / JAX 机器学习势 + {{ n_potentials }} 种内置标准 Array-API 前端**：
     - **PyTorch / JAX 零重写直编（`gmd.torch_potential` & `gmd.jax_potential`）**：通过 `generative-compiler` 的 `torch_fx` 与 `jax_jaxpr` 前端，直接将未修改的 PyTorch（`MACE`、`NequIP`、`Allegro`、`SevenNet`、`Orb`、`MatterSim`、`PET-MAD`、FAIRChem `eSEN`/`eqV2`/`UMA`、`TorchANI` 及自定义 `nn.Module`）与 JAX/Flax（`GRACE`、Flax Linen、Equinox、JAX-MD）模型追踪为动态 `(N, E)` TensorIR 并 AOT 编译为零框架依赖的独立 CUDA `.so`（RTX 5090 上未修改 `mace-torch` 实测加速 **`22.9×–29.4×`**）。
     - **`potentials.mlip`（{{ n_mlips }} 种原生 Array-API 机器学习势）**：单一统一 **`deepmd`** 前端（直接复用上游 `deepmd.dpmodel`，自动识别单/多任务 `DPA4C`、`DPA4`、`DPA-4.5`、`DPA3` 及 `se_e2_a`）与 **`NEP / NEP89`**（直接编译 GPUMD `nep.txt`）。
     - **`potentials.ff`（{{ n_forcefields }} 种深度编译器优化的经典对势、多体与反应力场）**：7 种对势（`lj`、`mie`、`buckingham`、`morse`、`yukawa`、`zbl`、`born_mayer_tt`）默认通过编译器级 **CSR 双线性样条散射融合（`csr_edge_fused = True, bss_inline_edge_fused = True`）** 编译为**零显存边中间缓冲、零前向原子加的单核 Warp 协同 CUDA 核函数**；8 种多体与反应力场（`sw`、`eam`、`eam_fs`、`meam`、`vashishta`、`tersoff`、`rebo`/AIREBO、`reaxff`）全部通过球谐张量矩收缩从 $O(N d^2)$ 精确降阶为 **$O(E)$ 线性复杂度**。
     - **`potentials.dispersion`（{{ n_dispersion }} 种第一性原理色散修正）**：内置 Grimme **`DFT-D3(BJ / zero + ATM)`** 与 **`DFT-D4(BJ-EEQ + ATM)`**，支持与任意基于 PBE / r$^2$SCAN 等泛函训练的基础大模型一行叠加（`pot_mlip + gmd.potential("dftd3:pbe")` 或 `gmd.potential("dftd4:r2scan")`）。
   - **生物大分子、高分子（CHARMM36m / Class-II）与极化力场引擎（Sub-warp 协同 CUDA 核函数）**：非键 DSF/LJ/9-6 内核采用 **8-lane Sub-warp 协同加载与 Warp Shuffle 归约（零 `atomicAdd`、`__ldg` 只读缓存与二分排除表）**；内置闭式刚性水 **`SETTLE`** 与连通簇 **`RATTLE`**（支持 `2.0 fs` 步长）、CHARMM `Urey-Bradley`/非正常二面角/二维 `CMAP`、Class-II `COMPASS`/`PCFF`、GPU `cuFFT` 四阶 B 样条光滑 PME、虚拟位点、`NBFix`、恒电荷/恒电势电极 `QEq`、ADMP `Thole` 极化与软核炼金术自由能微扰（`FEP` + `BAR`/`MBAR`）。
2. **L1 多级并行执行层（`libgmd_core.so`）**：
   - 超算运行时**零 PyTorch、零 Kokkos、零 Python 依赖**（仅链接 CUDA Runtime / `cuFFT`、OpenMP 与可选 `libmpi`）。
   - 支持**单卡 CUDA**、**多核无锁 OpenMP CPU**、**单机多卡域分解**，以及基于**原生 MPI** 或**内置零依赖 POSIX TCP 套接字**的**多机三维块空间域分解（`3D Brick DD`）**与二维 `Replica × Spatial` 正交分组。
3. **L2 动力学、路径积分量子动力学、增强采样与物性求解层**：
   - 经典系综：`FIRE 2.0` 结构弛豫、`NVE`、`NVT`（`CSVR` / `Langevin`）、全功能 `NPT` / $NP\gamma T$（`C-rescale`，支持各向同性 `isotropic`、半各向同性 `semiisotropic` + 表面张力 $\gamma$、各向异性 `anisotropic` 与全 3×3 三斜晶胞 `triclinic` 四种耦合模式，以及正交快速路径零开销的通用三斜周期边界条件与光滑 PME/Ewald）。
   - 核量子效应：统一的环状聚合物简正模 `OBABO` 引擎，支持 **`PIMD`**（`PILE-G`/`PILE-L`）、**`RPMD`**、**`TRPMD`** 与绝热质心动力学 **`PA-CMD`**。
   - 增强采样：通用代数集体变量 `CV` DAG + 可叠加偏置势（`WT-MetaD`、`MetaD`、`OPES`、`ABF`、`GaMD`、伞形采样 + `WHAM`、拉伸 `SMD`、边界墙与多副本 `REMD`）。
   - 旗舰物性：GPU 双温区 `NEMD` 热导率与界面 Kapitza 热导、Green-Kubo 热导率、弹性张量 $C_{ij}$、Birch-Murnaghan 物态方程、简谐声子热力学、`CI-NEB` 过渡态搜索与委员会主动学习 `model_devi`。
4. **L3 双用户前端、四大生态原生 I/O 与统一后处理层**：
   - 交互式 Python API（`import generativemd as gmd`，底层 C++ 循环零 Python 步开销）与声明式 `gmd.toml` 超算执行器（`srun gmd run sim.toml`）。
   - 原生支持 `.extxyz`、`POSCAR`、LAMMPS `.data`、GROMACS `.gro` + `.top`、AMBER `.prmtop` + `.inpcrd`、`PDB`、GPUMD `run.in` 转换以及 `.extxyz` / 二进制 `.dcd` 轨迹。
   - `gmd.analyze` 统一轨迹分析流水线、13 种内置物理分析器与 `@gmd.register_analyzer` 插件机制。

### 1.1 `GenerativeQC` 与 `GenerativeMD` 是如何耦合的？

两个仓库采用 **“编译期双向深度耦合、运行期零依赖 C ABI 解耦”** 的架构设计：

1. **编译期双向耦合（Python Entry-Point 插件 + 共享 `TensorIR` 编译器）**：
   - **前端插件注册（`GenerativeMD` $\to$ `GenerativeQC`）**：`GenerativeQC` 核心库保持轻量与模型无关（仅保留符号边图追踪器 `trace_edge_mlip` 与原生 Array-API DeePMD 桥接）；`GenerativeMD` 在 `pyproject.toml` 中通过 `[project.entry-points."generativeqc.mlip.frontends"]` 向 `GenerativeQC` 一对一注册全部 {{ n_potentials }} 种标准 MLIP 与经典/多体/反应力场前端（无冗余别名）。每个前端只写纯 Python Array-API 前向能量函数，不含任何手写 CUDA 代码。
   - **统一 `TensorIR` 编译后端（`GenerativeQC` $\to$ `GenerativeMD`）**：当调用 `gmd.potential("model.pt")` 或 `gmd-py compile` 时，`generativemd.compiler` 调用 `generativeqc.mlip.cuda_export.export_mlip_cuda`，底层直接复用 **`GenerativeQC` 与量子化学 HF/DFT 共用的 `generativeqc_compiler.tensor` 编译器**（符号反向自动微分推导解析边梯度、共享 4-stream CUDA Graph DAG 调度器、NodeLocal SMEM 融合、CSR 样条边核融合、单核 FP32/FP16 Tensor Core 融合残差 MLP），AOT 生成独立的 `<model>.so`（约 `1 MB`）并缓存在 `~/.cache/generativemd`。
2. **运行期零依赖 C ABI 与显存零拷贝耦合（`<generativeqc/c_api/mlip_cuda.h>`）**：
   - 编译完成后，`GenerativeMD` 的 C++/CUDA 动力学核心 `libgmd_core.so` / `gmd` 通过 `dlopen` 加载 `<model>.so` 导出的 **5 个纯 C ABI 符号**（`gqc_mlip_cuda_abi_version`、`gqc_mlip_cuda_model_info`、`gqc_mlip_cuda_create`、`gqc_mlip_cuda_destroy`、`gqc_mlip_cuda_eval_device`），**在超算运行节点上完全不需要安装 `generativeqc`、`torch` 甚至 Python**。
   - 每步 MD 积分直接通过 `gqc_mlip_cuda_nlist_view_t` 在 GPU 显存内**零拷贝传递设备指针**（`d_x`、`d_type`、`d_f`），支持编译产物内置的单趟 GPU 3D 格点邻居表构建（`GQC_MLIP_NLIST_LAYOUT_CELL_AUTO`）、非重建步（`ago > 0`）多流 **CUDA Graph Replay** 以及多机 `3D Brick DD` 下的 `newton_pair` 幽灵原子力计算与反向折叠。
3. **当前物理层耦合边界说明（编译器耦合 vs. 在线量子化学波函数直连）**：
   - 目前两者的线上耦合位于 **编译器与 AOT 势函数 C ABI 层**（此外 `GenerativeQC` 计算的 DFT 能量/力可离线喂给 `GenerativeMD` 的 `CommitteeEvaluator` 主动学习筛选与 `ForceFieldOptimizer` 力场参数拟合）。
   - 当前 `libgmd_core.so` **尚未在每步 MD 循环内直接在线调用 `GenerativeQC` 的 SCF / HF / DFT / xTB 电子结构求解器**来运行第一性原理动力学（BOMD/AIMD）或实时波函数静电嵌入 DFT-QM/MM（若后续需要，可在 L0 层直接封装 `GenerativeQC` GPU 单点能量/梯度句柄而无需改动 L1–L3 任何采样与动力学代码）。

### 1.2 RTX 5090 实测性能、跨基线加速比与产物轻量化对比

所有数据均在单张 **NVIDIA GeForce RTX 5090 (`32 GB`, `sm_120`, CUDA `12.9.1`)** 上端到端实测，并通过 `compute-sanitizer --tool memcheck` **0 内存错误**及 10 ps NVE 能量守恒检验（完整分尺度详表见英文专章 [Performance & Footprint Benchmarks](../guide/benchmarks.md)）：

![RTX 5090 MLIP Speedup and Artifact Footprint](../_static/benchmarks/rtx5090_mlip_speedup_and_footprint.svg)

![RTX 5090 Multi-Scale and Classical FF Throughput](../_static/benchmarks/rtx5090_scaling_and_classical_ff.svg)

- **关于 `ns/day`、单步耗时 `µs/step` 与对比基线的口径说明**：
  - $\text{ns/day} = 86\,400 \times \Delta t\text{ (fs)} / t_{\text{step}}\text{ (µs)}$。下方液态水采用最严苛的全柔性轻氢步长 **$\Delta t = 0.5\text{ fs}$**（例如 `DPA4C-Air` 单步仅 **`104.4 µs`**，在 `0.5 fs` 下为 `413.8 ns/day`，换算至无机材料常用的 `1.0 fs` / 刚性水 `2.0 fs` 即 **`0.83 µs/day` / `1.66 µs/day`**；`DPA4C-Mini` 单步 **`83.1 µs`**，在 `0.5 / 1.0 / 2.0 fs` 下分别为 **`520.0 ns/day` / `1.04 µs/day` / `2.08 µs/day`**）。
  - DeePMD 系列对比的 `1.00×` 基线为官方天花板 **`dp compress` + `.pt2` AOTInductor + LAMMPS `pair_style deepmd/kk`**（若对比未编译的 PyTorch / ASE Eager `.pt`，实测加速比为 **`35×–55×`**）。

| 模型 / 体系 | 原子数 `N` | `GenerativeMD` 实测吞吐（单步耗时） | 相对最强原生/商业引擎加速比 | 独立 `.so` 体积与物理精度校验 |
| :--- | ---: | :--- | :--- | :--- |
| **`DPA4C-Air` (`fp16`)** 液态水 (`0.5 fs`) | 96 / 1,536 / 65,535 | **`413.8 / 298.5 / 19.09 ns/d`** (`104.4 µs` @ 96) | **`3.55× / 3.30× / 2.00×`** vs `deepmd/kk .pt2` *(~40× vs Eager)* | O,H 切片总包 `2.25 MB`（比 `151 MiB .pt2` **小 67×**），`\|ΔE\|=0.38 meV/at` |
| **`DPA4C-Air` (`fp16_fast` / 严苛 `fp32` 零溢出)** 水 | 1,536 / 65,535 | **`234.8 / 14.29 ns/d`** (`fp32`, `21.7 M/s` @ 65k)；`fp16_fast` `19.92 ns/d` | **同精度 `2.47× / 1.47×`**（96 原子 `3.03×`；`fp16_fast` `2.09×`）vs `.pt2` | `fp32` `\|ΔE\|=0.0000 meV/at`, `F_RMSE=9.2e-7 eV/Å`, 零寄存器溢出 |
| **`DPA4C-Mini` (`fp16` / 严苛 `fp32`)** 水 (`0.5 fs`) | 96 / 65,535 | **`520.0 / 31.27 ns/d`** (`fp16`) / **`26.78 ns/d`** (`fp32`, `40.6 M/s` @ 65k) | **`4.16× / 1.69×`** (`fp16`) / 同精度 **`1.45×`** (`fp32`) vs `.pt2` | 全 118 元素公平体积 `3.0 MiB`（比 `32.1 MiB` **小 10.9×**） |
| **`NEP89`** 液态水 (`0.5 fs`) / 金刚石 Si (`1.0 fs`) | 768 / 64,000 | 水 **`425.1 ns/d`** / Si **`166.1 ns/d`**（峰值 **`123.0 M/s`**） | 水 **`25.4×`** vs 原生 `GPUMD` / **`9.6×`** vs `WPE`（Si `8k` **`26.1× / 12.1×`**） | `0.89 MB .so`（比 `192 MB` 闭源 WPE **小 216×**） |
| **`Si_2022_NEP4_3body`** Si (`1.0 fs`) | 216 / 262,144 | **`1,687.1 / 33.6 ns/d`**（峰值 **`101.9 M/s`**） | **`5.04× / 2.88×`** vs 闭源 `GPUMD-WPE` | `F_RMSE=4.0e-6 eV/Å`, NVE 漂移 `0.042 meV/at` |
| **`MACE-OFF23-small`** ($L_{\max}=3, \nu=3$) | 96 / 768 / 6,144 | **`41.5 / 19.0 / 3.69 ns/d`** | **`30.7× / 14.3× / 6.36×`** vs PyTorch+`e3nn` | `1.09 MB .so`, `\|ΔE\|=0.026 meV/at` |
| **`DeePMD-SeA` (`se_e2_a`)** 液态水 | 96 / 768 / 6,144 | **`86.7 / 48.8 / 16.5 ns/d`** | **`26.6× / 20.1× / 15.5×`** vs DeePMD GPU `.pth` | `0.91 MB .so`, `F_RMSE=2.6e-7 eV/Å` |
| **`SevenNet-0` / `DPA-4.5-Mini` / `Orb-v3-25M`** | 96 | **`7.76 / 7.04 / 4.78 ns/d`** | **`13.0× / 12.4× / 5.23×`** vs 原生 PyTorch | `1.65–2.88 MB .so`, NVE `<= 0.038 meV/at` |
| **`DPA4-Air`** (全 118 元素 3-Block SO(3)+Lebedev) | 96 / 1,536 | **`2.76 / 0.20 ns/d`** | **`4.38×`** (`N=96`)；`N=1,536` **稳定不 OOM** *(原生 >31 GiB OOM)* | `3.56 MB .so`, `\|ΔE\|=0.016 meV/at` |
| **生物大分子 & 显式水 (`DHFR` / `ApoA1` / `Water-32k`)** | 23.5k / 92k / 32k | **`2.72 µs/d`** (`DHFR 4fs`) / **`516 ns/d`** (`ApoA1 2fs`) / **`1.24 µs/d`** (`Water`) | **`3.46×` / `3.06×` / `2.49×`** vs **OpenMM 8.6.1 CUDA** (`ApoA1 4fs` **`1.01 µs/d`**) | SPFP CUDA Graph (`8×4` 环移 + $r^2$-Hermite Ewald)，`memcheck` 0 错 |
| **`Stillinger-Weber` Si / `Vashishta-3B` / `AIREBO`** | 262k / 24k / 19.2k | **`1,116.4 M/s (1.12 G/s)`** / **`80.4 M/s`** / **`33.4 M/s`** | **`8.01×`** (`SW`) / **`11.02×`** (`Wide-M BSS`) / **`27.32×`** (`AIREBO`) | 零 HBM 内联边融合，NVE 漂移 `0.0043 meV/at`；16 核 CPU **`13.2×`** |

---

## 2. 编译与安装

### 环境要求

- **C++17 编译器**（GCC $\ge 10$ 或 Clang $\ge 14$）与 **CMake $\ge 3.22$**
- **CUDA Toolkit $\ge 12.0$**（Blackwell RTX 5090 `sm_120` 推荐使用 CUDA 12.8+ / 12.9+）
- **OpenMP**（多核 CPU 引擎）与可选 **MPI**（OpenMPI / MPICH / Intel MPI；若未安装 MPI，内置的 `TCP` 后端依然支持多机分布式运行！）
- **Python $\ge 3.10$** 及 `[GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)`（用于将模型检查点编译为 `.so`，超算纯运行节点无需安装 Python）

### 安装步骤

#### 方式一：直接通过 PyPI 一键安装（推荐）

Linux 平台发布单一多架构 CUDA（`sm_80/86/89/90/120` + PTX）与 OpenMP CPU 通用 wheel，自动包含 `libgmd_core.so`、`gmd` 命令行工具以及独立的 [`generative-compiler`](https://pypi.org/project/generative-compiler/)，且无 `libcudart`/`libcufft` 硬依赖（无 GPU 机器自动走 OpenMP CPU，有 NVIDIA 驱动机器直接跑多架构 GPU）：

```bash
# 一键安装核心包、原生引擎与编译器
python -m pip install generativemd

# 可选：在未安装系统 CUDA Toolkit 的机器上启用 GPU Smooth PME 长程静电（拉取 pip 托管的 cuFFT）
python -m pip install "generativemd[cuda]"

# 可选：按需安装第三方 MLIP 框架（仅首次 AOT 编译 .so 时使用，MD 运行期不再需要 PyTorch/JAX）
python -m pip install "generativemd[deepmd]"   # DeePMD-kit (DPA4C / DPA4 / SeA)
python -m pip install "generativemd[torch]"    # 任意 PyTorch MLIP (MACE / NequIP / Allegro / SevenNet / Orb / PET)
python -m pip install "generativemd[jax]"      # 任意 JAX / Flax / GRACE MLIP

# 验证安装
gmd --version
```

#### 方式二：从源码编译安装（启用超算原生 MPI 或定制 CMake 参数）

仓库 `include/` 目录已内置 `<generativeqc/c_api/mlip_cuda.h>` C ABI 头文件，编译 C++/CUDA 引擎**不依赖** `GenerativeQC` 源码：

```bash
git clone https://github.com/jinzhezenggroup/generativemd.git
cd generativemd

# 使用 scikit-build-core 一键编译并安装（自动探测 CUDA 与 MPI）
python -m pip install .
# 无 GPU 机器强制纯 CPU OpenMP 编译：
CMAKE_ARGS="-DGMD_ENABLE_CUDA=OFF" python -m pip install .

# 或直接使用 CMake 构建（编译出 build/libgmd_core.so 与 build/gmd）：
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGMD_ENABLE_MPI=ON
cmake --build build -j
```

如需挂载本地开发版 `generative-compiler` 仓库，可运行 `gmd-py setup-compiler --src /path/to/generative-compiler`；若计算节点仅运行预编译 `<model>.so`（`srun gmd run sim.toml`）或经典 AMBER/GROMACS/DMFF 拓扑，**完全不需要安装 Python 或编译器**。

安装完成后，运行以下命令验证编译器与已注册的全部势函数前端：

```bash
python -c "import generative_compiler.mlip; print(generative_compiler.mlip.spec.list_mlip_frontends())"
```

:::{tip}
如果 `build/libgmd_core.so` 位于非源码目录，可通过环境变量 `export GMD_CORE_LIB=/abs/path/to/libgmd_core.so` 指定动态库路径，并将 `build/` 加入 `PATH`。
:::

---

## 3. 五分钟快速上手：双前端工作流

### 方式一：Python 编程接口（`import generativemd as gmd`）

```python
import generativemd as gmd

# 1. 自动识别并加载任意生态体系文件（.extxyz / POSCAR / LAMMPS .data / GROMACS / AMBER / PDB）
sys = gmd.load("water_1536.data", elements=["O", "H"])

# 2. 一键 AOT 编译模型检查点（编译结果自动缓存，二次加载毫秒级完成）
pot = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp32")

# 3. GPU 常驻多阶段模拟（底层在 C++/CUDA 内核连续推进，每步零 Python 开销）
with gmd.Simulation(sys, pot, device="cuda", skin=1.0) as sim:
    sim.minimize(fmax=0.03, steps=500)
    sim.run(
        steps=10_000,
        integrator=gmd.NVT(temp=300.0, dt_fs=0.5, tau_fs=50.0),
        init_temp=300.0,
    )
    res = sim.run(
        steps=20_000,
        integrator=gmd.NVE(dt_fs=0.5),
        traj="water_prod.extxyz",
        traj_every=50,
    )
    print(
        f"性能: {res.ns_per_day:.2f} ns/day | NVE 能量漂移: {res.nve_drift_mev_per_atom:.4f} meV/atom"
    )

# 4. 一次遍历轨迹，同时计算多种结构与动力学性质
obs = gmd.analyze(
    "water_prod.extxyz",
    dt_ps=0.025,
    analyzers={
        "rdf": {"pair": ("O", "O"), "r_max": 8.0, "n_bins": 160},
        "sq": {"q_max": 12.0},
        "hbonds": {
            "donor_species": ("O",),
            "hydrogen_species": "H",
            "acceptor_species": ("O",),
        },
        "msd": {"species": "O"},
    },
)
print("氧原子自扩散系数 D [cm^2/s]:", obs["msd"].diffusion_cm2_s)
```

### 方式二：声明式 `gmd.toml` 超算工作流（计算节点零 Python 依赖）

1. 在登录节点或工作站提前编译生成 `.so` 势函数包：
   ```bash
   gmd-py compile DPA4C-Air.pt --species O,H --precision fp32 --arch 120 --out-dir ./bundles
   ```
2. 编写多阶段 `sim.toml`：
   ```toml
   [system]
   file = "water_1536.data"
   elements = ["O", "H"]

   [potential]
   bundle = "bundles/gmd_deepmd_bundle.so"
   skin = 1.0

   [execution]
   device = "cuda"

   [[stage]]
   name = "relax"
   ensemble = "minimize"
   fmax = 0.03
   steps = 500

   [[stage]]
   name = "equil_nvt"
   ensemble = "nvt_csvr"
   temp = 300.0
   tau_fs = 50.0
   dt_fs = 0.5
   steps = 10_000
   init_temp = 300.0

   [[stage]]
   name = "equil_npt"
   ensemble = "npt_crescale"
   temp = 300.0
   press_bar = 1.0              # 亦支持 [P_xy, P_z]、[Px, Py, Pz] 或 6 分量 [Pxx, Pyy, Pzz, Pxy, Pxz, Pyz]
   barostat_mode = "isotropic"  # "isotropic" | "semiisotropic" | "anisotropic" | "triclinic"
   surface_tension = 0.0        # 半各向同性膜/界面总表面张力 [mN/m]
   tau_fs = 50.0
   tau_p_fs = 500.0
   dt_fs = 0.5
   steps = 20_000
   dump = { file = "water_npt.dcd", every = 100 }
   ```
3. 直接使用独立二进制 `gmd` 提交超算任务：
   ```bash
   srun --partition=main --gres=gpu:5090:1 --time=01:00:00 gmd run sim.toml
   ```

---

## 4. 四大分子模拟生态无缝迁移

`GenerativeMD` 原生内置四大生态解析器，无需外部格式转换脚本：

| 来源生态 | 原有输入文件 | `GenerativeMD` Python 加载方式 | `gmd.toml` `[system]` 写法 |
| :--- | :--- | :--- | :--- |
| **GPUMD / ASE** | `model.xyz` (`.extxyz`) + `run.in` | `gmd.load("model.xyz")`；`gmd.convert_gpumd_run_in("run.in")` | `file = "model.xyz"` |
| **VASP** | `POSCAR` / `CONTCAR` | `gmd.load("POSCAR")` | `file = "POSCAR"` |
| **LAMMPS** | `system.data`（`atomic` / `charge` / `full`） | `gmd.load("system.data", elements=["O", "H"])` | `file = "system.data"` + `elements = ["O", "H"]` |
| **GROMACS** | `conf.gro` + `topol.top` | `gmd.load("conf.gro", topology="topol.top")` | `file = "conf.gro"` + `topology = "topol.top"` |
| **AMBER** | `system.prmtop` + `system.inpcrd`（含 `ff14SB` / `ff19SB` / `GAFF`、`NBFIX`、`CMAP` 与 Chamber 区块） | `gmd.load("system.inpcrd", topology="system.prmtop")` | `file = "system.inpcrd"` + `topology = "system.prmtop"` |
| **生物大分子 / 轨迹** | `protein.pdb` / `traj.dcd` | `gmd.read_pdb("protein.pdb")`；`gmd.read_dcd("traj.dcd", sys)` | `dump = { file = "traj.dcd", every = 100 }` |

- **GPUMD `run.in` 一键迁移**：运行 `gmd-py from-gpumd run.in --structure model.xyz --bundle nep.so -o sim.toml` 即可自动将 GPUMD 的时间步、控温控压参数（包括 GPa $\to$ bar 单位换算与各向异性/三斜控压）转换为多阶段 `gmd.toml`。
- **全生态通用三斜晶胞支持**：`.extxyz` 9 分量 `Lattice="..."`、VASP `POSCAR`、LAMMPS `.data`（`xy xz yz` 倾斜因子）、GROMACS `.gro` 9 分量晶胞、AMBER `.inpcrd` 晶胞角、PDB `CRYST1` 以及 `.dcd` 轨迹均完整读写通用三斜晶胞，并在内部自动规范化为 LAMMPS 上三角晶胞约定（正交体系保持零开销快速路径）。

---

## 5. {{ n_potentials }} 种势函数自动目录、精度控制与混合势叠加

### 内置势函数清单（由 `generativemd.catalog` 自动反射生成）

```{gmd-catalog} potentials
:lang: zh
```

:::{note}
**DeePMD-kit 检查点、原生 `.pt2`/`.pte` 与 TensorFlow `.pb` 冻结图支持**：
`GenerativeMD` 的统一势函数接口既支持通过 `deepmd.dpmodel`（`deepmd-kit >= 3.2`）加载 PyTorch（`.pt`、`.pth`、`.pt2`）、JAX（`.jax`）及跨后端 `.dp`/`.json`/`.yaml` 模型，也支持通过 `generative_compiler.tf_graphdef` **零 TensorFlow 依赖直接加载冻结 TensorFlow `.pb` 图**，并内置**三级原生 `.pt2`/`.pte` 加载通道**：

- **Tier 1（`torch.export.save` 导出的 `.pt2`/`.pte`，含 `models/model.json`）**：通过 `generative_compiler.pt2_export` **零 PyTorch 依赖**直接解析并编译为独立、无 LibTorch 依赖的高性能 CPU/CUDA `.so`。
- **Tier 2（DeePMD `pt_expt` `.pt2`，内嵌 `extra/model.json`）**：默认（`backend="auto"`）在安装 `deepmd-kit` 时编译为无 LibTorch 优化 `.so`；未安装 `deepmd-kit` 或显式传入 `backend="aoti"` 时自动切换至 Tier 3 纯 AOTI 通道即刻运行。
- **Tier 3（纯 AOTInductor `.pt2`，如 `freeze_pt2.py` 产物，无 `model.json`）**：通过轻量级 C++17 AOTI 适配器直接运行稠密邻居表（dense-nlist）CPU/CUDA AOTI 包，运行时按需 `dlopen` 用户环境中的 `libtorch`（不给 `generativemd` 增加任何硬依赖；若 `libtorch` 不在 Python `torch` 目录内，可通过 `libtorch_dir=...` 或环境变量 `LIBTORCH_DIR` 指定）。非稠密 `dpa_canonical`、长程拓扑或自旋 `.pt2` 包请使用 Tier 2（`backend="compiler"`）。
- **直接支持的 `.pb` 模型（v0.12–v3.x）**：`se_atten` / `se_atten_v2`（包括上游 `dp convert-backend` 无法转换的 `smooth_type_embedding=True` 模型）、`se_e2_a`、`se_e2_r`、`se_e3`（未压缩及 `dp --tf compress` 压缩的 `TabulateFusion*` 模型），以及短程 ZBL / `PairTab` 混合势。
- **不含 `model_attr/tmap` 的早期 v0.12 `.pb` 模型**：调用 `gmd.potential("model.pb", species=["O", "H"])` 显式传入元素顺序即可。
- **新训练模型建议**：对于新一代图原生架构（`DPA-2`、`DPA-3`、`DPA-4` / `DPA-4C`），仍建议使用 PyTorch（`dp --pt`）或 JAX（`dp --jax`）后端训练。
:::

### 四档数值精度与混合势叠加（`pot1 + pot2`）

- `precision="fp32"`：**默认与通用生产首选**（严苛 IEEE-754 单精度计算 + FP64 坐标/力归约/积分，力误差 $< 10^{-6}\text{ eV/\AA}$，适用于常规 NVT/NPT/NVE、结构弛豫、声子谱、弹性常数与 `CI-NEB`）。
- `precision="tf32"`：Ampere/Hopper/Blackwell GPU 上大型等变/描述符模型的无痛 Tensor Core 加速模式（保持 FP32 8-bit 指数动态范围，无 FP16 溢出风险）。
- `precision="fp16"` / `"fp16_fast"`：仅作显式可选的大体系吞吐模式（须在确认目标体系无数值溢出且力/能量误差可接受后再启用）。
- `precision="fp64"`：有限差分梯度校验、极严苛长时 NVE 基准测试与高阶力常数计算。
- **混合势（$\Delta$-ML / 物理基线叠加）**：任意两个已编译的 `PotentialBundle` 可直接相加 `pot_hybrid = pot_mlip + pot_zbl_or_dispersion`（在 `gmd.toml` 中通过 `extra_bundles = ["disp.so"]` 配置），在同一邻居表上融合求值。

### 直接编译 PyTorch / JAX 机器学习势的模块要求与具体软件示例

`gmd.torch_potential`（基于 `torch.fx` / `make_fx` Core ATen）与 `gmd.jax_potential`（基于 `jax.make_jaxpr`）对输入模块有明确的**边图纯能量前向**约束（详参 [PyTorch MLIP 编译器](../potentials/torch_mlip.md) 与 [JAX / Flax MLIP 编译器](../potentials/jax_mlip.md)）：

- **输入输出约定**：自定义模型需接受 4 参数 `(edge_vec, dst_idx, src_idx, dst_type)` 或 6 参数 `(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)`，返回标量总能或 `(total_energy, atom_energy)`；`mace-torch` 已内置直接模块级适配层（自动推断 `rcut`/`species` 并自动反编译 `e3nn` TorchScript），`nequip`/`allegro` 等内置图字典适配层；若上游库外壳使用自定义图对象或在 `forward` 内自带求力，套一层约 10 行的纯能量包装函数配 `adapter="callable"` 即可。
- **计算图限制**：`forward` 只能计算能量（不能调用 `torch.autograd.grad` / `jax.grad` 或自建邻居表，力与维里由编译器符号反向 AD 生成）；不能含数据依赖的 Python 控制流（如 `if x.item() > 0:`）、不能依赖不透明的第三方 C++/CUDA/Triton 扩展（如 `mace-torch` 需设 `enable_cueq=False` 回退至纯 PyTorch 算子）；动态维度须为 `(N, E)` 且处于确定性 `eval()` 态。

```python
# 示例 1：直接编译 mace-torch（MACE-OFF23 / MACE-MP-0）
from mace.calculators import mace_off
import generativemd as gmd

mace_model = mace_off(
    model="small", device="cpu", default_dtype="float32", enable_cueq=False
).models[0]
pot_mace = gmd.potential(
    mace_model
)  # 自动识别为 PyTorch MACE，默认 fp32，自动推断 rcut 与元素

# 示例 2：将任意第三方 PyTorch 纯能量网络包一层薄函数接入（adapter="callable"）
import torch

z_table = torch.tensor([8, 1], dtype=torch.long)


def my_energy_wrapper(edge_vec, dst_idx, src_idx, dst_type):
    edge_index = torch.stack([src_idx, dst_idx], dim=0)
    atom_e = upstream_energy_net(
        z=z_table[dst_type], edge_vec=edge_vec, edge_index=edge_index
    )
    return atom_e.sum(), atom_e


pot_custom = gmd.torch_potential(
    my_energy_wrapper, adapter="callable", rcut=5.0, species=["O", "H"]
)
```

---

## 6. 生物/高分子力场（`SETTLE`/`RATTLE`、CHARMM、Class-II）、DMFF、光滑 PME 与炼金术自由能（`FEP`）

`GenerativeMD` 深度集成了生物大分子、合成高分子、电解液与现代可微力场所需的全套物理项：

1. **完整几何刚性约束（闭式 `SETTLE` 刚性水 + 连通簇耦合 `RATTLE`）**：
   - 在 `Simulation(sys, "topology", constraints="h-bonds")`、`sys.apply_constraints("water" | "h-bonds" | "all-bonds")`、`gmd.toml` `[potential] constraints = "h-bonds"` 或 CLI `--constraints h-bonds` 中一键开启，将模拟步长安全提升至 **`dt_fs = 2.0`**（自动扣减受约束自由度 $N_{\text{dof}}$ 并计入精确解析约束维里张量；同时自动解析 GROMACS `[ settles ]` 段）。
2. **CHARMM36m 与 Class-II（`COMPASS` / `PCFF`）力场项**：
   - **CHARMM36m**：1-3 `Urey-Bradley` 谐振项（GROMACS `[ angles ]` `funct=5`）、谐振非正常二面角（GROMACS `[ dihedrals ]` `funct=2`）以及二维周期性双三次样条蛋白质骨架 **`CMAP`** 扭转耦合修正（兼容 OpenMM/DMFF `<CMAPTorsionForce>` XML）。
   - **Class-II（`COMPASS` / `PCFF`）**：Waldman-Hagler 6 次方混合规则（`comb_rule=gmd.COMB_RULE_SIXTHPOWER`）、`9-6` Lennard-Jones（`lj_form="9-6"`，含解析 `9-6` 长程色散尾修正）、四次非谐键伸缩（$k_2\Delta r^2 + k_3\Delta r^3 + k_4\Delta r^4$）与键-角交叉耦合项。
3. **GPU `cuFFT` 四阶光滑 PME + 色散尾修正（LRC）**：
   在 `gmd.Topology(..., coul_method="pme", pme_grid_spacing=0.45, disp_lrc=True)` 或 `gmd.toml` `[potential]` 中设置 `coulomb = "pme"` 与 `disp_lrc = true`。
4. **OpenMM / DMFF XML 加载、虚拟位点与 `NBFix`**：
   - `sys = gmd.load_dmff_xml("forcefield.xml", positions=coords, box=box, symbols=syms)` 直接解析 `<HarmonicBondForce>`、`<PeriodicTorsionForce>`、`<NonbondedForce>`（含 `<NBFixPair>` 特化对参数）及 `<VirtualSite>`。
   - 原生支持三类无质量虚拟位点坐标重构与链式法则力投射：卤键 $\sigma$-hole 共线位点（`VSITE_COLINEAR`）、水/芳环角平分线位点（`VSITE_BISECTOR`）及四点水 TIP4P/OPC M 位点（`VSITE_LINEAR3`）。
5. **恒电荷 / 恒电势电极 `QEq` 与 ADMP `Thole` 诱导偶极极化**：
   - `gmd.solve_qeq(..., mode="const_q")`（绝缘体/分子总电荷守恒）与 `mode="conp"`（电化学双电极恒定外加电压 $\Delta V$ 界面电容模拟）。
   - `gmd.eval_thole_polarizable(...)`：带指数 Thole 短程阻尼的自洽诱导偶极 $\boldsymbol{\mu}_i = \alpha_i \mathbf{E}_i^{\text{tot}}$ 能量与解析力求解。
6. **Beutler 软核炼金术 $\lambda$-FEP + 对数空间 `BAR` / `MBAR` + 可微力场拟合**：
   - `gmd.eval_softcore_alchemical(...)` 消除端点 $\lambda \to 0, 1$ 范德华奇点。
   - `gmd.solve_bar(w_fwd, w_rev, temp_k=300.0)` 与多窗口无直方图最优估计器 `gmd.solve_mbar(u_kln, n_k, temp_k=300.0)` 给出自由能差 $\Delta F \pm \sigma_{\Delta F}$。
   - `gmd.ForceFieldOptimizer` 支持对 DFT 参考能量与原子力联合拟合力场参数。

---

## 7. 热输运、晶体力学、声子热力学与 `CI-NEB` 过渡态

### 热导率与界面热阻（`gmd.thermal` / TOML `thermal_nemd`）

- **GPU 双温区 Langevin `NEMD`**：同时支持带固定端壁的纳米线/异质结（`geometry="fixed_ends"`）与全周期性反平行热流（`geometry="periodic"`），自动分块统计稳态热流 $J_q$、线性回归温度梯度 $\nabla T$、傅里叶热导率 $\kappa \pm \sigma_\kappa$ $[\text{W}/(\text{m}\cdot\text{K})]$ 及界面跳变 Kapitza 热导 $G_K$ $[\text{MW}/(\text{m}^2\cdot\text{K})]$：
  ```python
  nemd = gmd.compute_thermal_conductivity_nemd(
      sys,
      pot,
      axis="z",
      geometry="fixed_ends",
      temp=300.0,
      delta_temp=40.0,
      warmup_steps=50_000,
      production_steps=200_000,
  )
  print(f"热导率 kappa = {nemd.kappa_w_mk:.2f} +- {nemd.kappa_stderr_w_mk:.2f} W/(m*K)")
  ```
- **平衡态 Green-Kubo 热导率**：`gmd.compute_thermal_conductivity_green_kubo(heat_flux_ev_ang_fs, volume_ang3=..., temp_k=300.0, dt_fs=1.0)`。

### 弹性张量、物态方程与声子自由能（`gmd.mechanics`）

- `gmd.compute_elastic_constants(unit_cell, pot, relax_internal=True)`：含内坐标弛豫的弹性刚度矩阵 $C_{ij}$、体模量 $B_V$ 与剪切模量（GPa）。
- `gmd.compute_eos_birch_murnaghan(unit_cell, pot)`：三阶 Birch-Murnaghan 物态方程拟合 $(V_0, E_0, B_0, B'_0)$。
- `gmd.compute_vibrational_thermodynamics(unit_cell, pot, temp_k=300.0)`：有限位移简谐声子频率（$\text{THz}$ / $\text{cm}^{-1}$）、零点能 $\text{ZPE}$、谐振自由能 $F_{\text{vib}}(T)$、振动熵 $S_{\text{vib}}(T)$ 与定容热容 $C_V(T)$。

### 爬坡弹性带过渡态（`gmd.neb`）与委员会主动学习（`gmd.active_learning`）

- `neb = gmd.run_cineb(reactant, product, pot, n_images=9, climb=True, fmax=0.03)`：Henkelman-Jónsson 改进切线 + 全局 FIRE 2.0 收敛，直接输出正逆反应能垒并导出 `mep_path.extxyz`。
- `committee = gmd.CommitteeEvaluator(["m0.so", "m1.so", "m2.so", "m3.so"])`：兼容 DP-GEN 的原子力最大标准差 $\sigma_{F,\max}$ 在线筛选。

---

## 8. 路径积分核量子动力学（`PIMD / RPMD / TRPMD / PA-CMD`）

针对含氢体系、质子转移、同位素效应与低温晶格，一条命令即可在任意 MLIP 或力场上开启 $P$ 珠环状聚合物量子模拟（同时支持 Python 与 `gmd.toml` `ensemble = "pimd" | "rpmd" | "trpmd" | "cmd"`）：

| 模式 (`mode`) | 适用物理问题 | 核心机制 |
| :--- | :--- | :--- |
| **`"pimd"`** | 量子平衡态静态热力学性质（量子 RDF、动能、同位素分馏） | Cayley 精确简正模传播 + `PILE-G`（质心 CSVR）或 `PILE-L` 控温 |
| **`"rpmd"`** | 量子自扩散系数与反应速率常数 | 无控温哈密顿环状聚合物实时演化 |
| **`"trpmd"`** | 消除内部弹簧虚假共振的振动光谱与量子动力学 | 简正模临界阻尼 Langevin（$\gamma_k = 2\omega_k, k \ge 1$），质心自由演化 |
| **`"cmd"`** | 红外/拉曼光谱（`PA-CMD` 部分绝热质心分子动力学） | 高频重缩放非质心简正模质量（`cmd_adiabaticity=0.15`）实现绝热分离 |

```python
pimd_res = gmd.run_pimd(
    sys,
    pot,
    n_beads=32,
    mode="trpmd",
    temp=300.0,
    dt_fs=0.25,
    warmup_steps=5_000,
    production_steps=20_000,
    centroid_traj="water_centroid.extxyz",
    traj_every=20,
)
print("质心维里量子动能估算 [eV]:", pimd_res.mean_quantum_ke_virial_ev)
print("质子量子离域回转半径 R_g [Å]:", pimd_res.mean_radius_of_gyration_ang)
```

---

## 9. 通用集体变量（`CV`）与可组合增强采样

### 代数 `CV` 表达式图（自动微分精确传递原子偏置力与维里）

内置原语：`CV.distance(i, j)`、`CV.angle(i, j, k)`、`CV.dihedral(i, j, k, l)`、`CV.coordination(group_a, group_b, r0=...)`、`CV.com_distance(group_a, group_b)`、`CV.gyration_radius(indices)`、Kabsch 对齐 `CV.rmsd(reference_positions, indices=...)`、势能集体变量 **`CV.energy()`**（支持 `WTE` / `PT-WTE` / `PTWTE-WTM` 精确力缩放 $\mathbf{F}_{\text{eff}}=(1+\partial V/\partial U)\mathbf{F}$）以及自定义 `CV.custom(fn, name=...)`。

所有 `CV` 支持直接加减乘除与幂次组合——例如不对称质子转移反应坐标：

```python
s_pt = gmd.CV.distance(0, 2) - gmd.CV.distance(1, 2)
```

### 可叠加偏置势（`BiasPotential`）与自由能重构

支持 `+` 自由叠加（如 `bias = metad + upper_wall`）：

- **Well-Tempered Metadynamics (`gmd.WellTemperedMetadynamics`)** 与标准 **`gmd.Metadynamics`**（支持 `bias.save()` / `BiasPotential.load()` 断点续算与 `bias.freeze()` 静态冻结）
- **On-the-Fly Probability Enhanced Sampling (`gmd.OPES`)** 与广义目标分布 **`gmd.OPESExpanded` / `gmd.OPESMultithermal` / `gmd.OPESMultiumbrella`**（Invernizzi–Piaggi–Parrinello PRX 2020，单副本覆盖多温/多伞/联合扩展系综，支持精确重加权）
- **自适应偏置力 (`gmd.ABF`)**（含广义坐标雅可比几何度量力修正 $F_{\text{geom}}$，直接积分平均力得到 PMF）
- **高斯加速分子动力学 (`gmd.GaMD`)**（无需预设 CV，配合 `gmd.reweight_cumulant_2nd_order` 二阶累积量展开恢复无偏自由能面）
- **伞形采样 + 对数空间 `WHAM` (`gmd.run_umbrella_pmf`, `gmd.solve_wham_1d`)** 与 **拉伸动力学 (`gmd.run_steered_md`)**
- **平底边界墙 (`gmd.FlatBottomWall`)**、**自定义偏置势 (`gmd.CustomBias`)**、可选零依赖 **PLUMED 2 绑定 (`gmd.PlumedBias`)**，以及支持任意偏置势的 **广义副本交换 (`gmd.run_replica_exchange_remd`, `REUS`, `PT-MetaD`, `PT-OPES`, 两阶段 `gmd.run_ptwte_wtm`)**

```python
phi = gmd.CV.dihedral(4, 6, 8, 14)
bias = gmd.OPES(phi, barrier_ev=0.50, sigma=0.20, pace_steps=200) + gmd.FlatBottomWall(
    gmd.CV.distance(0, 10), upper=6.0, k_spring=50.0
)
enh = gmd.run_enhanced_md(sys, pot, bias, steps=100_000, temp=300.0, dt_fs=0.5)
```

---

## 10. 统一轨迹后处理与 {{ n_analyzers }} 种物理分析器（`gmd.analysis`）

通过 `gmd.analyze(traj, analyzers=...)` 共享单个惰性解周期 `TrajectoryView`，并可通过 `@gmd.register_analyzer("my_obs")` 注册自定义插件（下表由 `@register_analyzer` 注册表实时自动生成）：

```{gmd-catalog} analyzers
:lang: zh
```

---

## 11. 多核、单机多卡与多机分布式并行（`MPI` + 零依赖 `TCP`）

### 单节点多核 OpenMP 与单机多卡

- **多核 CPU**：`gmd run sim.toml --device cpu --threads 32` 或 `Simulation(sys, pot, device="cpu", threads=32)`。
- **单机多卡空间域分解与并行副本池**：`gmd.DomainDecomposedSimulation(sys, pot, devices=[0, 1, 2, 3])` 与 `gmd.ReplicaPool(pot, devices=[0, 1, 2, 3])`。

### 多机分布式双通信后端与三维块空间域分解（`3D Brick DD`）

`GenerativeMD` 同时支持超算标准 **`MPI`** 与**零外部依赖内置 `TCP` 全连接套接字后端**：

1. **Slurm / OpenMPI / MPICH 多机三维空间域分解启动**：
   ```bash
   # 4 节点 x 每节点 4 张 GPU = 16 卡自动最小表面积 3D 块分解 (Px * Py * Pz = 16)
   srun --nodes=4 --ntasks-per-node=4 --gpus-per-task=1 \
     gmd run large_sim.toml --dist mpi --dd-grid 0,0,0
   ```
   > **多跳图神经网络 `halo_layers` 提示**：对于 `NEP`、`DeePMD-SeA`、`ANI`、`SW`、`EAM`、`LJ` 等单跳/局域势保持默认 `halo_layers = 1`；对于具有 $L$ 层消息传递的 GNN（如 2 层 `MACE` / `NequIP`），在 `[execution]` 中设置 `halo_layers = 2`（或 CLI `--halo-layers 2`），引擎将交换完整感受野幽灵层并执行**反向幽灵原子力折叠（Reverse Ghost-Force Folding）**，确保多机结果与单卡达到机器精度一致！

2. **无 MPI 环境下的零依赖 `TCP` 多机启动**（类似 `torchrun` 环境变量约定）：
   ```bash
   # 在各机器的各进程上指定 MASTER_ADDR, MASTER_PORT, WORLD_SIZE 与全局 RANK (0..W-1)
   MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 WORLD_SIZE=4 RANK=0 gmd run sim.toml --dist tcp &
   ```

3. **多机 `PIMD`、多行者（Multiple-Walkers）增强采样、`REMD`、`CI-NEB` 及二维 `Replica × Spatial` 正交分组**：
   ```python
   with gmd.DistributedContext.init("auto") as world:
       # 示例 A：直接将全部多机 GPU 用于 32 珠量子 TRPMD 或多行者 WT-MetaD
       res_pimd = gmd.run_pimd(sys, pot, n_beads=32, mode="trpmd", temp=300.0, comm=world)

       # 示例 B：大规模二维正交并行（例如 32 张 GPU = 8 个温度/采样副本 x 每个副本 4 卡 3D 空间域分解）
       replica_comm, spatial_comm = world.split_2d(n_replicas=8)
       with gmd.DistributedSimulation(sys, pot, comm=spatial_comm) as dsim:
           dsim.run(
               steps=50_000, integrator=gmd.NVT(temp=300.0 + 20.0 * replica_comm.rank)
           )
   ```

---

## 12. 物理单位制速查表与常见问题（FAQ）

### 内部与接口标准单位（Metal-eV 统一约定）

| 物理量 | `GenerativeMD` 标准单位 | 说明 |
| :--- | :--- | :--- |
| 长度 / 晶胞 / 截断半径 | $\text{\AA}$（埃） | GROMACS `.gro` 的 $\text{nm}$ 在导入时自动 $\times 10$ 转为 $\text{\AA}$ |
| 能量 / 势垒 / 偏置高度 | $\text{eV}$（电子伏特） | GROMACS $\text{kJ/mol}$ 与 AMBER $\text{kcal/mol}$ 力常数在导入时自动精确转换为 $\text{eV}$ |
| 原子力 | $\text{eV/\AA}$ | 结构弛豫收敛阈值 `fmax` 单位同为 $\text{eV/\AA}$ |
| 时间步长 `dt_fs` / 弛豫时间 `tau_fs` | $\text{fs}$（飞秒） | 后处理 `gmd.analyze(..., dt_ps=...)` 帧间隔单位为 $\text{ps}$（$1\text{ ps} = 1000\text{ fs}$） |
| 温度 `temp` | $\text{K}$（开尔文） | |
| 压强 `press_bar` | $\text{bar}$（巴） | $1\text{ GPa} = 10\,000\text{ bar}$；弹性常数 $C_{ij}$ 输出为 $\text{GPa}$ |
| 原子电荷 | $e$（元电荷） | 界面静电势 $\Phi(z)$ 输出为 $\text{V}$；离子电导率输出为 $\text{S/m}$ |

### 常见问题排查（FAQ）

1. **导入 LAMMPS `.data` 时为什么需要传 `elements=["O", "H"]`？**
   LAMMPS `.data` 文件通常只记录数字原子类型 `1, 2, ...` 而不包含元素符号（除非 `Masses` 段带有 `# O` 注释）。显式传入 `elements` 可确保 `GenerativeMD` 将原子类型准确映射到 MLIP 模型的化学元素通道。
2. **如何在超算无外网计算节点上使用机器学习势？**
   在有 Python 环境的登录节点或本地机器上运行一次 `gmd-py compile model.pt --arch <目标GPU架构> --out-dir ./bundles`，将生成的轻量 `.so` 文件与 `sim.toml` 拷入计算目录，计算节点直接通过 `srun gmd run sim.toml` 运行即可，无需联网或加载 Python/PyTorch。
3. **NVE 模拟出现轻微能量漂移怎么办？**
   检查时间步长 `dt_fs`（含轻氢体系经典模拟建议 $\le 0.5\text{ fs}$，路径积分 `PIMD` 建议 $0.20\text{–}0.25\text{ fs}$）、邻居表缓冲层 `skin`（推荐 $0.8\text{–}1.2\text{ \AA}$），确保使用默认的 `precision="fp32"`（或在极端严苛的长时 NVE 校验中使用 `precision="fp64"`）。
