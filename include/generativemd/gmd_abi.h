// SPDX-License-Identifier: GPL-3.0-or-later
// Core C ABI version, opaque handle types, and domain constants for GenerativeMD.

#ifndef GENERATIVEMD_GMD_ABI_H
#define GENERATIVEMD_GMD_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GMD_C_API_VERSION 1u

enum {
  GMD_COMB_RULE_LORENTZ_BERTHELOT = 0,  // AMBER, CHARMM & GROMACS comb-rule 2
  GMD_COMB_RULE_GEOMETRIC = 1,          // OPLS-AA & GROMACS comb-rule 3
  GMD_COMB_RULE_SIXTHPOWER = 2          // Class-II (COMPASS / PCFF) Waldman-Hagler 6th-power
};

enum {
  GMD_LJ_12_6 = 0,  // Standard Lennard-Jones 12-6: 4*eps*((sig/r)^12 - (sig/r)^6)
  GMD_LJ_9_6 = 1    // Class-II (COMPASS / PCFF) LJ 9-6: eps*(2*(sig/r)^9 - 3*(sig/r)^6)
};

enum {
  GMD_COUL_DSF = 0,  // Wolf / Fennell damped-shifted-force Coulomb
  GMD_COUL_PME = 1   // Smooth Particle-Mesh Ewald (cuFFT B-spline on GPU, exact Ewald on CPU)
};

enum {
  GMD_VSITE_COLINEAR = 1,  // 2-body colinear along (p0 - p1) at distance w1 (e.g. halogen sigma-hole)
  GMD_VSITE_BISECTOR = 2,  // 3-body unit bisector of (p0-p1, p0-p2) at distance w1 (DMFF vsite)
  GMD_VSITE_LINEAR3 = 3    // 3-body linear combination r0 + w1*(r1-r0) + w2*(r2-r0) (TIP4P/OPC M-site)
};

enum {
  GMD_NEMD_SYMMETRIC_PERIODIC = 0,  // Hot slab at 0.25*L, Cold slab at 0.75*L (2 symmetric paths)
  GMD_NEMD_FIXED_ENDS = 1           // Fixed walls at ends + Hot/Cold baths (1 unidirectional path)
};

enum {
  GMD_CV_DISTANCE = 0,      // Minimum-image pair distance r_ij [Angstrom]
  GMD_CV_ANGLE = 1,         // Bond angle theta_ijk [radian]
  GMD_CV_DIHEDRAL = 2,      // Periodic torsion angle phi_ijkl [radian]
  GMD_CV_COORDINATION = 3,  // Smooth rational coordination number S_AB
  GMD_CV_COM_DISTANCE = 4,  // Mass-weighted center-of-mass distance |R_A - R_B| [Angstrom]
  GMD_CV_GYRATION = 5,      // Mass-weighted radius of gyration R_g [Angstrom]
  GMD_CV_RMSD = 6           // Optimal Kabsch-aligned minimum RMSD to reference [Angstrom]
};

enum {
  GMD_BIAS_NONE = 0,
  GMD_BIAS_HARMONIC = 1,  // Static / moving harmonic restraint (Umbrella & SMD)
  GMD_BIAS_WALLS = 2,     // Lower + upper half-harmonic confining walls
  GMD_BIAS_METAD = 3,     // Standard & Well-Tempered Metadynamics (1D..ND)
  GMD_BIAS_OPES = 4,      // On-the-fly Probability Enhanced Sampling (Invernizzi-Parrinello)
  GMD_BIAS_ABF = 5,       // Adaptive Biasing Force (Darve-Pohorille with Jacobian correction)
  GMD_BIAS_GAMD = 6       // CV-free Gaussian Accelerated MD potential-energy boost
};

enum {
  GMD_PIMD_THERMOSTATTED = 0,  // Equilibrium PIMD with PILE-L / PILE-G mode thermostat
  GMD_PIMD_RPMD = 1,           // Microcanonical Ring-Polymer MD (Craig & Manolopoulos 2004)
  GMD_PIMD_TRPMD = 2,          // Thermostatted RPMD (Rossi, Ceriotti & Manolopoulos 2014)
  GMD_PIMD_CMD = 3             // Partially Adiabatic Centroid MD (Hone, Rossky & Voth 2006)
};

enum {
  GMD_BARO_ISOTROPIC = 0,      // Scalar mu from Tr(P)/3
  GMD_BARO_SEMIISOTROPIC = 1,  // Coupled xy from (Pxx+Pyy)/2 + independent z (+ optional surface tension)
  GMD_BARO_ANISOTROPIC = 2,    // Independent diagonal mu_x, mu_y, mu_z from Pxx, Pyy, Pzz
  GMD_BARO_TRICLINIC = 3       // Full upper-triangular 3x3 cell scaling from 6-component P tensor
};

// Opaque C handles shared across engine, parallel DD, communicator, and sampling APIs.
typedef struct gmd_engine_t* gmd_engine_handle_t;
typedef struct gmd_dd_engine_t* gmd_dd_engine_handle_t;
typedef struct gmd_pimd_t* gmd_pimd_handle_t;
typedef struct gmd_comm_t* gmd_comm_handle_t;
typedef struct gmd_dist_dd_t* gmd_dist_dd_handle_t;

uint32_t gmd_api_version(void);
int32_t gmd_has_cuda(void);

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEMD_GMD_ABI_H */
