<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/generativemd-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/generativemd-logo.svg">
    <img alt="GenerativeMD" src="assets/generativemd-logo.svg" width="460">
  </picture>
</p>

<p align="center">
  <strong>Compiler-Generated, GPU-Resident Molecular Dynamics across Force Fields, MLIPs, and Nuclear Quantum Dynamics.</strong>
</p>

<p align="center">
  <a href="https://generativemd.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/generativemd/badge/?version=latest" alt="Documentation"></a>
  <a href="https://github.com/jinzhezenggroup/generativemd/actions/workflows/ci.yml"><img src="https://github.com/jinzhezenggroup/generativemd/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="License: GPL v3"></a>
</p>

---

**GenerativeMD** (`generativemd` / `gmd`) is a GPU-resident molecular dynamics engine paired with the [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc) TensorIR ahead-of-time compiler. All documentation — installation, quickstart, architecture, RTX 5090 benchmarks, hybrid/custom potentials, enhanced sampling, PIMD, HPC scaling, and auto-generated per-potential reference pages — lives in the Sphinx documentation:

- **Online Documentation (Read the Docs)**: <https://generativemd.readthedocs.io/>
- **Local Sphinx Build**: `pip install -e . -r docs/requirements.txt && python -m sphinx -b html docs docs/_build/html`

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](LICENSE).
