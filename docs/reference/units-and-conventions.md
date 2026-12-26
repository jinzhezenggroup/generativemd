# Units & Physical Conventions

`GenerativeMD` uses a consistent, high-precision **CODATA-2018 `metal` unit system** across all C++/CUDA/OpenMP kernels, compiled MLIP `.so` interfaces, Python APIs, and `gmd.toml` configurations (with integration timesteps specified in convenient **femtoseconds `fs`**).

---

## 1. Fundamental & Derived Units

| Physical Quantity | Unit | Symbol / Notes |
| :--- | :--- | :--- |
| **Length / Coordinates** | Ångström | $\text{\AA}$ ($10^{-10}\text{ m}$) |
| **Potential & Kinetic Energy** | Electronvolt | $\text{eV}$ ($1\text{ eV} = 96.485332\text{ kJ/mol} = 23.060548\text{ kcal/mol}$) |
| **Atomic Force** | Electronvolt per Ångström | $\text{eV/\AA}$ ($\mathbf{F}_i = -\nabla_{\mathbf{r}_i} U$) |
| **Mass** | Atomic mass unit | $\text{amu}$ ($\text{g/mol}$) |
| **MD Timestep & Relaxation Times** | Femtosecond | $\text{fs}$ ($10^{-15}\text{ s} = 10^{-3}\text{ ps}$) in `dt_fs`, `tau_fs`, `tau_p_fs` |
| **Internal Trajectory Time & Velocity** | Picosecond & Ångström/ps | $\text{ps}$ ($10^{-12}\text{ s}$) and $\text{\AA/ps}$ ($1\text{ \AA/ps} = 100\text{ m/s}$) |
| **Atomic Charge** | Elementary charge | $e$ |
| **Temperature** | Kelvin | $\text{K}$ |
| **Pressure** | Bar | $\text{bar}$ ($10^5\text{ Pa} \approx 0.986923\text{ atm}$) |
| **Elastic Moduli** | Gigapascal | $\text{GPa}$ ($1\text{ eV/\AA}^3 = 160.2176634\text{ GPa}$) |
| **Thermal Conductivity** | Watt per meter-Kelvin | $\text{W/(m}\cdot\text{K)}$ |
| **Interfacial Kapitza Conductance** | Megawatt per $\text{m}^2$-Kelvin | $\text{MW/(m}^2\cdot\text{K)}$ |
| **Shear Viscosity** | Millipascal-second | $\text{mPa}\cdot\text{s}$ ($1\text{ mPa}\cdot\text{s} = 1\text{ cP}$) |
| **Self-Diffusion Coefficient** | Square centimeter per second | $\text{cm}^2/\text{s}$ (and $\text{\AA}^2/\text{ps}$: $1\text{ \AA}^2/\text{ps} = 10^{-4}\text{ cm}^2/\text{s}$) |
| **Ionic Conductivity** | Siemens per meter | $\text{S/m}$ |
| **Vibrational Frequency** | Terahertz & Wavenumber | $\text{THz}$ ($\nu$, non-angular) and $\text{cm}^{-1}$ ($1\text{ THz} = 33.35641\text{ cm}^{-1}$) |

---

## 2. Exact CODATA-2018 Conversion Constants in `libgmd_core.so`

All integrators and force kernels use strict IEEE-754 `double` (`FP64`) arithmetic (never `--use_fast_math`) with the following exact physical constants:

- **Kinetic energy conversion (`kMvv2e`)**:
  $$K = \frac{1}{2} c_{\text{mvv2e}} \sum_{i=1}^{N} m_i \|\mathbf{v}_i\|^2, \quad c_{\text{mvv2e}} = 1.0364269656262174 \times 10^{-4}\ \frac{\text{eV}}{\text{amu}\cdot(\text{\AA/ps})^2}$$
- **Boltzmann constant (`kBoltzEv`)**:
  $$k_B = 8.617333262145179 \times 10^{-5}\ \text{eV/K}$$
- **Coulomb constant (`kCoulombEvAng`)**:
  $$\frac{e^2}{4\pi\varepsilon_0} = 14.39964547842567\ \text{eV}\cdot\text{\AA}/e^2$$
- **Reduced Planck constant (`kHbarEvPs`)**:
  $$\hbar = 6.582119569 \times 10^{-4}\ \text{eV}\cdot\text{ps}$$
- **Pressure conversion (`kEvAng3ToBar`)**:
  $$1\ \text{eV/\AA}^3 = 1\,602\,176.634\ \text{bar}$$

---

## 3. Virial Tensor & Pressure Sign Convention

`GenerativeMD` returns the 6-component symmetric configurational virial tensor `virial6_ev` in **eV** using standard Voigt order:

$$\mathbf{W} = \bigl(W_{xx},\ W_{yy},\ W_{zz},\ W_{xy},\ W_{xz},\ W_{yz}\bigr)$$

defined with **positive = repulsive / compressive** sign convention:

$$W_{\alpha\beta} = \sum_{\text{interactions}} r_{ij,\alpha}\, F_{j,\beta} = -\frac{\partial U}{\partial \varepsilon_{\alpha\beta}}$$

so the instantaneous macroscopic pressure tensor $P_{\alpha\beta}$ in `bar` for volume $V = L_x L_y L_z$ is:

$$P_{\alpha\beta} = \frac{c_{\text{mvv2e}} \sum_i m_i v_{i,\alpha} v_{i,\beta} + W_{\alpha\beta}}{V} \times 1\,602\,176.634, \qquad P = \frac{2K + W_{xx} + W_{yy} + W_{zz}}{3V} \times 1\,602\,176.634$$

---

## 4. Simulation Box & Periodic Boundary Conditions

- Orthogonal simulation domains are parameterized by origin `lo = (xlo, ylo, zlo)` (default `(0, 0, 0)`) and side lengths `box = (Lx, Ly, Lz)` in `Å`, with per-axis boolean periodicity `pbc = (px, py, pz)`.
- Massless virtual sites (`mass == 0`) are automatically excluded from kinetic degree-of-freedom counts:
  $$N_{\text{dof}} = \max\bigl(1,\ 3 N_{\text{real}} - 3\bigr) \quad (\text{for } N_{\text{real}} > 1)$$
