"""Universal Composable Collective-Variable (`CV`) Algebra (`generativemd.cv`).

PLUMED-inspired collective-variable abstraction designed so the **exact same `CV` object** works:
  1. **Inside compiled C++/CUDA/OpenMP MD** (`libgmd_core.so` via `gmd_engine_run_enhanced`) at full
     native speed with zero per-step Python dispatch overhead (including linear combinations such
     as antisymmetric proton-transfer coordinates `cv = CV.distance(0, 2) - CV.distance(1, 2)`!).
  2. **With arbitrary Python/JAX/NumPy callbacks** via `CV.custom(fn)` when prototyping exotic CVs.
  3. **In trajectory post-processing** via `cv.evaluate(system)` and `cv.project(trajectory)`.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..core.system import System, _minimum_image_fn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

CV_OP_DISTANCE = 0
CV_OP_ANGLE = 1
CV_OP_DIHEDRAL = 2
CV_OP_COORDINATION = 3
CV_OP_COM_DISTANCE = 4
CV_OP_GYRATION = 5
CV_OP_RMSD = 6
CV_OP_ENERGY = 7


@dataclass(frozen=True)
class CVPrimitiveSpec:
    """Native C++-compilable collective-variable primitive specification."""

    kind: int
    group_a: tuple[int, ...]
    group_b: tuple[int, ...] = ()
    r0_ang: float = 2.5
    nn_power: int = 6
    mm_power: int = 12
    ref_positions: np.ndarray | None = field(default=None, hash=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        """Serialize primitive specification to a JSON-compatible dictionary."""
        out: dict[str, object] = {
            "kind": int(self.kind),
            "group_a": [int(i) for i in self.group_a],
            "group_b": [int(i) for i in self.group_b],
            "r0_ang": float(self.r0_ang),
            "nn_power": int(self.nn_power),
            "mm_power": int(self.mm_power),
        }
        if self.ref_positions is not None:
            ref = np.ascontiguousarray(self.ref_positions, dtype="<f8")
            out["ref_positions"] = {
                "shape": list(ref.shape),
                "data_b64": base64.b64encode(ref.tobytes()).decode("ascii"),
            }
        else:
            out["ref_positions"] = None
        return out

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CVPrimitiveSpec:
        """Reconstruct a `CVPrimitiveSpec` from a dictionary created by `to_dict()`."""
        ref_raw = data.get("ref_positions")
        ref_arr: np.ndarray | None = None
        if isinstance(ref_raw, dict):
            buf = base64.b64decode(str(ref_raw["data_b64"]).encode("ascii"))
            shape = tuple(int(s) for s in ref_raw["shape"])  # type: ignore[union-attr]
            ref_arr = (
                np.frombuffer(buf, dtype="<f8")
                .astype(np.float64, copy=True)
                .reshape(shape)
            )
        elif ref_raw is not None:
            ref_arr = np.ascontiguousarray(ref_raw, dtype=np.float64)
        return cls(
            kind=int(data["kind"]),  # type: ignore[arg-type]
            group_a=tuple(int(i) for i in data.get("group_a", ())),  # type: ignore[union-attr]
            group_b=tuple(int(i) for i in data.get("group_b", ())),  # type: ignore[union-attr]
            r0_ang=float(data.get("r0_ang", 2.5)),  # type: ignore[arg-type]
            nn_power=int(data.get("nn_power", 6)),  # type: ignore[arg-type]
            mm_power=int(data.get("mm_power", 12)),  # type: ignore[arg-type]
            ref_positions=ref_arr,
        )

    def evaluate_python(
        self, system: System, *, potential_energy_ev: float | None = None
    ) -> tuple[float, np.ndarray]:
        """Evaluate `(value, grad_N3)` directly in Python/NumPy for inspection & post-processing."""
        val, grad, _ = self.evaluate_python_full(
            system, potential_energy_ev=potential_energy_ev
        )
        return val, grad

    def evaluate_python_full(
        self, system: System, *, potential_energy_ev: float | None = None
    ) -> tuple[float, np.ndarray, float]:
        """Evaluate `(value, d_val_d_pos_N3, d_val_d_U)` for geometric or energy primitives."""
        pos = system.positions
        masses = system.masses if system.masses is not None else np.ones(system.n_atoms)
        grad = np.zeros_like(pos)

        if self.kind == CV_OP_ENERGY:
            if potential_energy_ev is None:
                raise ValueError(
                    "CV.energy() requires `potential_energy_ev` when evaluated outside MD"
                )
            return float(potential_energy_ev), grad, 1.0

        mic = _minimum_image_fn(system.box, system.tilt, system.pbc)
        if self.kind == CV_OP_DISTANCE:
            i, j = self.group_a[0], self.group_a[1]
            d = mic(pos[j] - pos[i])
            r = max(float(np.linalg.norm(d)), 1e-15)
            grad[i] -= d / r
            grad[j] += d / r
            return r, grad, 0.0

        if self.kind == CV_OP_ANGLE:
            i, j, k = self.group_a[0], self.group_a[1], self.group_a[2]
            u = mic(pos[i] - pos[j])
            w = mic(pos[k] - pos[j])
            ru = max(float(np.linalg.norm(u)), 1e-15)
            rw = max(float(np.linalg.norm(w)), 1e-15)
            c = max(-1.0, min(1.0, float(np.dot(u, w)) / (ru * rw)))
            th = math.acos(c)
            sin_t = max(math.sqrt(max(0.0, 1.0 - c * c)), 1e-12)
            gi = -(1.0 / (sin_t * ru)) * (w / rw - c * u / ru)
            gk = -(1.0 / (sin_t * rw)) * (u / ru - c * w / rw)
            grad[i] += gi
            grad[k] += gk
            grad[j] -= gi + gk
            return th, grad, 0.0

        if self.kind == CV_OP_DIHEDRAL:
            i, j, k, l_at = self.group_a[:4]
            b1 = mic(pos[j] - pos[i])
            b2 = mic(pos[k] - pos[j])
            b3 = mic(pos[l_at] - pos[k])
            m = np.cross(b1, b2)
            n = np.cross(b2, b3)
            b2_sq = max(float(np.dot(b2, b2)), 1e-30)
            b2_n = math.sqrt(b2_sq)
            m_sq = max(float(np.dot(m, m)), 1e-30)
            n_sq = max(float(np.dot(n, n)), 1e-30)
            phi = math.atan2(b2_n * float(np.dot(b1, n)), float(np.dot(m, n)))
            gi = (-b2_n / m_sq) * m
            gl = (b2_n / n_sq) * n
            c12 = float(np.dot(b1, b2)) / b2_sq
            c32 = float(np.dot(b3, b2)) / b2_sq
            gj = -(1.0 + c12) * gi + c32 * gl
            gk = -(gi + gj + gl)
            grad[i] += gi
            grad[j] += gj
            grad[k] += gk
            grad[l_at] += gl
            return phi, grad, 0.0

        if self.kind == CV_OP_COORDINATION:
            cn = 0.0
            inv_r0 = 1.0 / max(self.r0_ang, 1e-6)
            ne, me = max(1, self.nn_power), max(self.nn_power + 1, self.mm_power)
            for ia in self.group_a:
                for jb in self.group_b:
                    if ia == jb:
                        continue
                    d = mic(pos[jb] - pos[ia])
                    r = max(float(np.linalg.norm(d)), 1e-15)
                    u = r * inv_r0
                    if abs(u - 1.0) < 1e-5:
                        s_val = (ne / me) * (1.0 - 0.5 * (me - ne) * (u - 1.0))
                        ds_dr = -(ne * (me - ne) / (2.0 * me)) * inv_r0
                    else:
                        un, um = u**ne, u**me
                        num, den = 1.0 - un, 1.0 - um
                        s_val = num / den
                        ds_dr = (
                            (-ne * (u ** (ne - 1)) * den + num * me * (u ** (me - 1)))
                            / (den * den)
                        ) * inv_r0
                    cn += s_val
                    g_ij = (ds_dr / r) * d
                    grad[ia] -= g_ij
                    grad[jb] += g_ij
            return cn, grad, 0.0

        if self.kind == CV_OP_COM_DISTANCE:
            ga = list(self.group_a)
            gb = list(self.group_b)
            ma = np.maximum(masses[ga], 1e-12)
            mb = np.maximum(masses[gb], 1e-12)
            ca = np.sum(pos[ga] * ma[:, None], axis=0) / np.sum(ma)
            cb = np.sum(pos[gb] * mb[:, None], axis=0) / np.sum(mb)
            d = mic(cb - ca)
            r = max(float(np.linalg.norm(d)), 1e-15)
            for idx_k, ia in enumerate(ga):
                grad[ia] -= (ma[idx_k] / np.sum(ma)) * (d / r)
            for idx_k, jb in enumerate(gb):
                grad[jb] += (mb[idx_k] / np.sum(mb)) * (d / r)
            return r, grad, 0.0

        if self.kind == CV_OP_GYRATION:
            ga = list(self.group_a)
            ma = np.maximum(masses[ga], 1e-12)
            mtot = float(np.sum(ma))
            com = np.sum(pos[ga] * ma[:, None], axis=0) / mtot
            rel = pos[ga] - com[None, :]
            rg = math.sqrt(max(float(np.sum(ma[:, None] * (rel * rel))) / mtot, 1e-30))
            for idx_k, ia in enumerate(ga):
                grad[ia] += (ma[idx_k] / (mtot * rg)) * rel[idx_k]
            return rg, grad, 0.0

        if self.kind == CV_OP_RMSD:
            assert self.ref_positions is not None
            ga = list(self.group_a)
            m_cnt = len(ga)
            x_sub = pos[ga]
            xc = x_sub - np.mean(x_sub, axis=0, keepdims=True)
            yc = self.ref_positions - np.mean(self.ref_positions, axis=0, keepdims=True)
            h_cov = xc.T @ yc
            u_svd, _, vt_svd = np.linalg.svd(h_cov)
            d_det = 1.0 if np.linalg.det(u_svd @ vt_svd) >= 0.0 else -1.0
            rot = u_svd @ np.diag([1.0, 1.0, d_det]) @ vt_svd
            diff = xc - (yc @ rot.T)
            rmsd = math.sqrt(max(float(np.sum(diff * diff)) / m_cnt, 1e-28))
            if rmsd > 1e-13:
                for idx_k, ia in enumerate(ga):
                    grad[ia] += diff[idx_k] / (m_cnt * rmsd)
            return rmsd, grad, 0.0

        raise ValueError(f"Unknown CV primitive kind: {self.kind}")


class CV:
    """Universal Collective Variable supporting algebraic composition (`+`, `-`, `*`) & C++ lowering."""

    def __init__(
        self,
        *,
        terms: Sequence[tuple[float, CVPrimitiveSpec]] = (),
        offset: float = 0.0,
        is_periodic: bool = False,
        period: float = 2.0 * math.pi,
        name: str = "cv",
        custom_fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]]
        | None = None,
    ) -> None:
        self.terms: tuple[tuple[float, CVPrimitiveSpec], ...] = tuple(
            (float(w), spec) for w, spec in terms if abs(float(w)) > 0.0
        )
        self.offset = float(offset)
        self.is_periodic = bool(is_periodic)
        self.period = float(period)
        self.name = str(name)
        self.custom_fn = custom_fn

    @property
    def is_energy(self) -> bool:
        """True if this CV depends on the system potential energy `U(r)` (e.g. `CV.energy()`)."""
        return any(spec.kind == CV_OP_ENERGY for _, spec in self.terms)

    @property
    def is_native_cpp(self) -> bool:
        """True if this CV lowers directly to `libgmd_core.so`'s C++/CUDA enhanced-sampling VM."""
        return self.custom_fn is None and len(self.terms) > 0 and not self.is_energy

    def to_dict(self) -> dict[str, object]:
        """Serialize this CV to a JSON-compatible dictionary for bias checkpointing."""
        if self.custom_fn is not None:
            raise TypeError(
                f"Cannot serialize CV {self.name!r} backed by an arbitrary Python callback (`CV.custom`)."
            )
        return {
            "name": self.name,
            "offset": float(self.offset),
            "is_periodic": bool(self.is_periodic),
            "period": float(self.period),
            "terms": [[float(w), spec.to_dict()] for w, spec in self.terms],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CV:
        """Reconstruct a `CV` from a dictionary created by `to_dict()`."""
        raw_terms = data.get("terms", ())
        terms = [
            (float(item[0]), CVPrimitiveSpec.from_dict(item[1]))  # type: ignore[index]
            for item in raw_terms  # type: ignore[union-attr]
        ]
        return cls(
            terms=terms,
            offset=float(data.get("offset", 0.0)),  # type: ignore[arg-type]
            is_periodic=bool(data.get("is_periodic", False)),
            period=float(data.get("period", 2.0 * math.pi)),  # type: ignore[arg-type]
            name=str(data.get("name", "cv")),
        )

    # --- Factory Constructors ---
    @classmethod
    def energy(cls, name: str = "potential_energy") -> CV:
        """Unbiased system potential energy `U(r)` [eV] as a collective variable (WTE / PT-WTE)."""
        spec = CVPrimitiveSpec(kind=CV_OP_ENERGY, group_a=())
        return cls(terms=((1.0, spec),), name=str(name))

    @classmethod
    def distance(cls, atom_i: int, atom_j: int, *, name: str | None = None) -> CV:
        spec = CVPrimitiveSpec(kind=CV_OP_DISTANCE, group_a=(int(atom_i), int(atom_j)))
        return cls(terms=((1.0, spec),), name=name or f"d({atom_i},{atom_j})")

    @classmethod
    def angle(
        cls, atom_i: int, atom_j: int, atom_k: int, *, name: str | None = None
    ) -> CV:
        spec = CVPrimitiveSpec(
            kind=CV_OP_ANGLE, group_a=(int(atom_i), int(atom_j), int(atom_k))
        )
        return cls(
            terms=((1.0, spec),), name=name or f"ang({atom_i},{atom_j},{atom_k})"
        )

    @classmethod
    def dihedral(
        cls,
        atom_i: int,
        atom_j: int,
        atom_k: int,
        atom_l: int,
        *,
        name: str | None = None,
    ) -> CV:
        spec = CVPrimitiveSpec(
            kind=CV_OP_DIHEDRAL,
            group_a=(int(atom_i), int(atom_j), int(atom_k), int(atom_l)),
        )
        return cls(
            terms=((1.0, spec),),
            is_periodic=True,
            period=2.0 * math.pi,
            name=name or f"dih({atom_i},{atom_j},{atom_k},{atom_l})",
        )

    @classmethod
    def coordination(
        cls,
        group_a: Sequence[int],
        group_b: Sequence[int],
        *,
        r0: float = 2.5,
        nn: int = 6,
        mm: int = 12,
        name: str = "coord_num",
    ) -> CV:
        spec = CVPrimitiveSpec(
            kind=CV_OP_COORDINATION,
            group_a=tuple(int(x) for x in group_a),
            group_b=tuple(int(x) for x in group_b),
            r0_ang=float(r0),
            nn_power=int(nn),
            mm_power=int(mm),
        )
        return cls(terms=((1.0, spec),), name=name)

    @classmethod
    def com_distance(
        cls, group_a: Sequence[int], group_b: Sequence[int], *, name: str = "com_dist"
    ) -> CV:
        spec = CVPrimitiveSpec(
            kind=CV_OP_COM_DISTANCE,
            group_a=tuple(int(x) for x in group_a),
            group_b=tuple(int(x) for x in group_b),
        )
        return cls(terms=((1.0, spec),), name=name)

    @classmethod
    def gyration_radius(cls, atoms: Sequence[int], *, name: str = "rg") -> CV:
        spec = CVPrimitiveSpec(
            kind=CV_OP_GYRATION, group_a=tuple(int(x) for x in atoms)
        )
        return cls(terms=((1.0, spec),), name=name)

    @classmethod
    def rmsd(
        cls,
        reference: System | np.ndarray,
        atoms: Sequence[int] | None = None,
        *,
        name: str = "rmsd",
    ) -> CV:
        if isinstance(reference, System):
            idx = (
                tuple(range(reference.n_atoms))
                if atoms is None
                else tuple(int(i) for i in atoms)
            )
            ref_pos = np.ascontiguousarray(
                reference.positions[list(idx)], dtype=np.float64
            )
        else:
            raw = np.ascontiguousarray(reference, dtype=np.float64)
            if atoms is None:
                idx = tuple(range(raw.shape[0]))
                ref_pos = raw.reshape(-1, 3)
            else:
                idx = tuple(int(i) for i in atoms)
                ref_pos = raw[list(idx)] if raw.shape[0] != len(idx) else raw
        spec = CVPrimitiveSpec(kind=CV_OP_RMSD, group_a=idx, ref_positions=ref_pos)
        return cls(terms=((1.0, spec),), name=name)

    @classmethod
    def custom(
        cls,
        fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]],
        *,
        is_periodic: bool = False,
        period: float = 2.0 * math.pi,
        name: str = "custom_cv",
    ) -> CV:
        """Wrap any user function `fn(positions_N3, box_3) -> (value, grad_N3)` as a `CV`."""
        return cls(custom_fn=fn, is_periodic=is_periodic, period=period, name=name)

    # --- Algebraic Composition (`a * cv1 + b * cv2 + c`) ---
    def __mul__(self, scalar: float) -> CV:
        s = float(scalar)
        if self.custom_fn is not None:
            orig = self.custom_fn
            return CV.custom(
                lambda x, b: (s * orig(x, b)[0], s * orig(x, b)[1]),
                name=f"({s}*{self.name})",
            )
        return CV(
            terms=[(s * w, sp) for w, sp in self.terms],
            offset=s * self.offset,
            is_periodic=False,
            name=f"({s}*{self.name})",
        )

    def __rmul__(self, scalar: float) -> CV:
        return self.__mul__(scalar)

    def __neg__(self) -> CV:
        return self.__mul__(-1.0)

    def __add__(self, other: CV | float) -> CV:
        if isinstance(other, (int, float)):
            c = float(other)
            if self.custom_fn is not None:
                orig = self.custom_fn
                return CV.custom(
                    lambda x, b: (orig(x, b)[0] + c, orig(x, b)[1]),
                    is_periodic=self.is_periodic,
                    period=self.period,
                    name=f"({self.name}+{c})",
                )
            return CV(
                terms=self.terms,
                offset=self.offset + c,
                is_periodic=self.is_periodic,
                period=self.period,
                name=f"({self.name}+{c})",
            )
        if isinstance(other, CV):
            if self.custom_fn is None and other.custom_fn is None:
                return CV(
                    terms=self.terms + other.terms,
                    offset=self.offset + other.offset,
                    is_periodic=False,
                    name=f"({self.name}+{other.name})",
                )
            return CV.custom(
                lambda x, b: self._eval_sum_custom(other, x, b),
                name=f"({self.name}+{other.name})",
            )
        return NotImplemented

    def __radd__(self, other: float) -> CV:
        return self.__add__(other)

    def __sub__(self, other: CV | float) -> CV:
        if isinstance(other, (int, float)):
            return self.__add__(-float(other))
        if isinstance(other, CV):
            return self.__add__(other.__mul__(-1.0))
        return NotImplemented

    def _eval_sum_custom(
        self, other: CV, pos: np.ndarray, box: np.ndarray
    ) -> tuple[float, np.ndarray]:
        tmp = System(symbols=["C"] * pos.shape[0], positions=pos, box=box)
        v1, g1 = self.evaluate_with_grad(tmp)
        v2, g2 = other.evaluate_with_grad(tmp)
        return v1 + v2, g1 + g2

    # --- Direct Evaluation & Trajectory Projection ---
    def evaluate_with_grad_and_du(
        self, system: System, *, potential_energy_ev: float | None = None
    ) -> tuple[float, np.ndarray, float]:
        """Return `(xi_value, d_xi_d_positions_N3, d_xi_d_U)` for `system`.

        For geometric CVs, `d_xi_d_U == 0.0`. For `CV.energy()`, `d_xi_d_positions` is zero
        and `d_xi_d_U == 1.0`, enabling exact unified force scaling
        `F_eff = (1 + dV/dU) * F_0 - (dV/dr)_U` in `BiasPotential`.
        """
        if self.custom_fn is not None:
            val, grad = self.custom_fn(system.positions, system.box)
            return (
                float(val),
                np.asarray(grad, dtype=np.float64).reshape(system.n_atoms, 3),
                0.0,
            )
        val = self.offset
        grad_tot = np.zeros_like(system.positions)
        d_du_tot = 0.0
        for w, spec in self.terms:
            pv, pg, pdu = spec.evaluate_python_full(
                system, potential_energy_ev=potential_energy_ev
            )
            val += w * pv
            grad_tot += w * pg
            d_du_tot += w * pdu
        return float(val), grad_tot, float(d_du_tot)

    def evaluate_with_grad(
        self, system: System, *, potential_energy_ev: float | None = None
    ) -> tuple[float, np.ndarray]:
        """Return `(xi_value, d_xi_d_positions_N3)` for `system`."""
        val, grad, _ = self.evaluate_with_grad_and_du(
            system, potential_energy_ev=potential_energy_ev
        )
        return val, grad

    def evaluate(
        self, system: System, *, potential_energy_ev: float | None = None
    ) -> float:
        """Evaluate scalar collective-variable value `xi(system)`."""
        return self.evaluate_with_grad_and_du(
            system, potential_energy_ev=potential_energy_ev
        )[0]

    def project(
        self,
        frames: Sequence[System],
        *,
        potential_energies_ev: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Project a trajectory `Sequence[System]` onto 1D NumPy array of CV values `(T,)`."""
        if potential_energies_ev is not None:
            return np.array(
                [
                    self.evaluate(fr, potential_energy_ev=float(u))
                    for fr, u in zip(frames, potential_energies_ev, strict=True)
                ],
                dtype=np.float64,
            )
        return np.array([self.evaluate(fr) for fr in frames], dtype=np.float64)
