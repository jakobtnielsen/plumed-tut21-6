#!/usr/bin/env python3
"""
Indistinguishable particles: order parameters for solid/liquid classification.

Physical context:
  When all atoms are identical (e.g. a Lennard-Jones crystal), there is no
  way to label them individually.  CVs must therefore be "permutation
  invariant" — they describe the local atomic environment without caring
  which specific atom is which.

  System: 5184 Lennard-Jones atoms in a solid/liquid interface slab.
  Reduced units throughout (UNITS NATURAL).

  Three order parameters are used:
    COORDINATIONNUMBER — number of neighbours within a switching function;
      takes similar values in solid and liquid → poor discriminator.
    FCCUBIC (ALPHA=27) — measures how much the 12-neighbour shell resembles
      FCC geometry; clearly bimodal across solid/liquid.
    MTRANSFORM_MORE (sigmoid of FCCUBIC) — maps the FCC order parameter
      through a sigmoid so that solid atoms → 1, liquid atoms → 0;
      the cleanest discriminator.

  The number of solid atoms is estimated without a threshold by solving:
    N   = n_s + n_l           (total atoms)
    Phi = n_s*phi_s + n_l*phi_l  (extensive order parameter)
  giving:
    n_s = (Phi - phi_l * N) / (phi_s - phi_l)
  where phi_s, phi_l are the per-atom means measured in pure-phase runs.

Four simulation runs (all via `plumed simplemd`):
  1. First-run    : interface.xyz, 1000 steps — DUMPMULTICOLVAR per-atom outputs
  2. Distribution : interface.xyz, 10000 steps — HISTOGRAM of all three params
  3. Solid/Liquid : solid.xyz / liquid.xyz, 10000 steps — calibrate phi_s / phi_l
  4. Interface    : interface.xyz, 10000 steps — track n_solid(t)

Outputs saved to outputs/:
  indist_order_params_histograms.png
  indist_solid_liquid_calibration.png
  indist_solid_atom_count.png
  indist_order_param_distributions.csv
  indist_solid_liquid_means.csv
  indist_solid_atom_count.csv
"""

import subprocess
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT, "data")
OUT_DIR  = os.path.join(PROJECT, "outputs")
WORK_DIR = os.path.join(PROJECT, "work")
PLUMED   = "/home/jakob/miniforge3/envs/plumed21-6/bin/plumed"
ENV      = {**os.environ, "OMPI_MCA_btl_base_warn_component_unused": "0"}
N_ATOMS  = 5184

os.makedirs(OUT_DIR, exist_ok=True)


def run_simplemd(run_dir, xyz_src, plumed_input, simplemd_input, label=""):
    """Write input files, copy initial config, and run `plumed simplemd`."""
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(xyz_src, os.path.join(run_dir, "interface.xyz"))
    with open(os.path.join(run_dir, "plumed.dat"), "w") as f:
        f.write(plumed_input)
    with open(os.path.join(run_dir, "in"), "w") as f:
        f.write(simplemd_input)
    print(f"  Running simplemd: {label} ...")
    result = subprocess.run(
        [PLUMED, "simplemd"],
        stdin=open(os.path.join(run_dir, "in")),
        capture_output=True, text=True, cwd=run_dir, env=ENV
    )
    if result.returncode != 0:
        print("STDERR:", result.stderr[-2000:])
        raise RuntimeError(f"simplemd failed in {run_dir} (exit {result.returncode})")
    print(f"    Done.")


# ═══════════════════════════════════════════════════════════════════════════════
# RUN 1: First-run — per-atom order parameters via DUMPMULTICOLVAR
# ═══════════════════════════════════════════════════════════════════════════════
# Physical purpose: visualise which atoms are solid-like vs liquid-like.
# DUMPMULTICOLVAR writes an XYZ file where extra columns hold the per-atom
# order parameter value, allowing per-atom colouring in e.g. chemiscope.
print("\n=== Run 1: First-run (DUMPMULTICOLVAR, 1000 steps) ===")

PLUMED_FIRST = """\
UNITS NATURAL
coord: COORDINATIONNUMBER SPECIES=1-5184 SWITCH={CUBIC D_0=1.2 D_MAX=1.5}
cub: FCCUBIC SPECIES=1-5184 SWITCH={CUBIC D_0=1.2 D_MAX=1.5} ALPHA=27
fcub: MTRANSFORM_MORE DATA=cub SWITCH={SMAP R_0=0.45 D_0=0.0 A=8 B=8}
DUMPMULTICOLVAR DATA=coord STRIDE=100 FILE=coord.xyz
DUMPMULTICOLVAR DATA=cub STRIDE=100 FILE=cub.xyz
DUMPMULTICOLVAR DATA=fcub STRIDE=100 FILE=fcub.xyz
"""

SIMPLEMD_SHORT = """\
inputfile interface.xyz
outputfile output.xyz
temperature 0.6
tstep 0.005
friction 1
forcecutoff 2.5
listcutoff  3.0
nstep 1000
nconfig 100 trajectory.xyz
nstat   100 energies.dat
"""

run1_dir = os.path.join(WORK_DIR, "indist_first_run")
run_simplemd(run1_dir, os.path.join(DATA_DIR, "interface.xyz"),
             PLUMED_FIRST, SIMPLEMD_SHORT, "first-run (interface)")

# Parse DUMPMULTICOLVAR XYZ files: extract the order parameter column
# Format: "X  x  y  z  value [extra...]" — column 5 for coord/cub, 6 for fcub
def parse_multicolvar_xyz(path, col):
    vals = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] == 'X':
                vals.append(float(parts[col - 1]))
    return np.array(vals)

coord_vals = parse_multicolvar_xyz(os.path.join(run1_dir, "coord.xyz"), col=5)
cub_vals   = parse_multicolvar_xyz(os.path.join(run1_dir, "cub.xyz"),   col=5)
fcub_vals  = parse_multicolvar_xyz(os.path.join(run1_dir, "fcub.xyz"),  col=6)
print(f"  Parsed {len(coord_vals)} atom-frame values from DUMPMULTICOLVAR")


# ═══════════════════════════════════════════════════════════════════════════════
# RUN 2: Distribution — HISTOGRAM of all three order parameters
# ═══════════════════════════════════════════════════════════════════════════════
# Physical purpose: show that FCCUBIC is bimodal (solid peak + liquid peak),
# while coordination number is not.  The transformed FCCUBIC maps
# solid atoms to 1 and liquid atoms to 0.
print("\n=== Run 2: Distribution histograms (10000 steps) ===")

PLUMED_DIST = """\
UNITS NATURAL
coord: COORDINATIONNUMBER SPECIES=1-5184 SWITCH={CUBIC D_0=1.2 D_MAX=1.5}
cub: FCCUBIC SPECIES=1-5184 SWITCH={CUBIC D_0=1.2 D_MAX=1.5} ALPHA=27
fcub: MTRANSFORM_MORE DATA=cub SWITCH={SMAP R_0=0.45 D_0=0.0 A=8 B=8}
coord_histo: HISTOGRAM DATA=coord STRIDE=10 GRID_MIN=2 GRID_MAX=15 GRID_BIN=100 KERNEL=DISCRETE
cub_histo: HISTOGRAM DATA=cub STRIDE=10 GRID_MIN=-1 GRID_MAX=1 GRID_BIN=100 KERNEL=DISCRETE
fcub_histo: HISTOGRAM DATA=fcub STRIDE=10 GRID_MIN=0 GRID_MAX=1 GRID_BIN=100 KERNEL=DISCRETE
DUMPGRID GRID=coord_histo FILE=coord_histo.dat
DUMPGRID GRID=cub_histo FILE=cub_histo.dat
DUMPGRID GRID=fcub_histo FILE=fcub_histo.dat
"""

SIMPLEMD_LONG = """\
inputfile interface.xyz
outputfile output.xyz
temperature 0.6
tstep 0.005
friction 1
forcecutoff 2.5
listcutoff  3.0
nstep 10000
nconfig 100 trajectory.xyz
nstat   100 energies.dat
"""

run2_dir = os.path.join(WORK_DIR, "indist_distribution")
run_simplemd(run2_dir, os.path.join(DATA_DIR, "interface.xyz"),
             PLUMED_DIST, SIMPLEMD_LONG, "distribution (interface)")

# Load histogram data — DUMPGRID writes: value  density  [extra cols]
def load_grid(path):
    data = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            data.append([float(x) for x in line.split()])
    return np.array(data)

coord_h = load_grid(os.path.join(run2_dir, "coord_histo.dat"))
cub_h   = load_grid(os.path.join(run2_dir, "cub_histo.dat"))
fcub_h  = load_grid(os.path.join(run2_dir, "fcub_histo.dat"))

# Save distribution CSV
dist_df = pd.DataFrame({
    "coord_bin": coord_h[:, 0], "coord_density": coord_h[:, 1],
})
pd.DataFrame({
    "cub_bin": cub_h[:, 0], "cub_density": cub_h[:, 1],
}).to_csv(os.path.join(OUT_DIR, "indist_cub_histogram.csv"), index=False, float_format="%.6f")
pd.DataFrame({
    "fcub_bin": fcub_h[:, 0], "fcub_density": fcub_h[:, 1],
}).to_csv(os.path.join(OUT_DIR, "indist_fcub_histogram.csv"), index=False, float_format="%.6f")
dist_df.to_csv(os.path.join(OUT_DIR, "indist_coord_histogram.csv"), index=False, float_format="%.6f")

# Plot: order parameter distributions
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(coord_h[:, 0], coord_h[:, 1], 'k-')
axes[0].set_xlabel("Coordination number")
axes[0].set_ylabel("Probability density")
axes[0].set_title("Coordination number\n(similar in solid & liquid)")

axes[1].plot(cub_h[:, 0], cub_h[:, 1], 'k-')
axes[1].set_xlabel("FCC cubic order parameter")
axes[1].set_title("FCCUBIC\n(bimodal: solid peak + liquid peak)")

axes[2].plot(fcub_h[:, 0], fcub_h[:, 1], 'k-')
axes[2].set_xlabel("Transformed FCC cubic (sigmoid)")
axes[2].set_title("Sigmoid-transformed FCCUBIC\n(solid→1, liquid→0)")

fig.suptitle("Order parameter distributions — LJ solid/liquid interface", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "indist_order_params_histograms.png"), dpi=150)
plt.close(fig)
print(f"  Saved: outputs/indist_order_params_histograms.png")


# ═══════════════════════════════════════════════════════════════════════════════
# RUNS 3 & 4: Calibrate phi_s and phi_l in pure solid and pure liquid
# ═══════════════════════════════════════════════════════════════════════════════
# Physical purpose: measure the mean per-atom value of each order parameter
# in a pure solid and pure liquid at the same temperature (T=0.6).
# These means (phi_s, phi_l) are used as calibration constants to count
# the number of solid atoms in the mixed interface system.
print("\n=== Runs 3 & 4: Solid and liquid calibration (10000 steps each) ===")

PLUMED_CAL = """\
UNITS NATURAL
coord: COORDINATIONNUMBER SPECIES=1-5184 SWITCH={CUBIC D_0=1.2 D_MAX=1.5} MEAN
cub: FCCUBIC SPECIES=1-5184 SWITCH={CUBIC D_0=1.2 D_MAX=1.5} ALPHA=27 MEAN
fcub: MTRANSFORM_MORE DATA=cub SWITCH={SMAP R_0=0.45 D_0=0.0 A=8 B=8} MEAN
acoord: AVERAGE ARG=coord.mean STRIDE=10
acub: AVERAGE ARG=cub.mean STRIDE=10
afcub: AVERAGE ARG=fcub.mean STRIDE=10
PRINT ARG=coord.mean,cub.mean,fcub.mean,acoord,acub,afcub STRIDE=10 FILE=colvar
"""

SIMPLEMD_CAL = """\
inputfile interface.xyz
outputfile output.xyz
temperature 0.6
tstep 0.005
friction 1
forcecutoff 2.5
listcutoff  3.0
nstep 10000
nconfig 1000 trajectory.xyz
nstat   1000 energies.dat
"""

solid_dir  = os.path.join(WORK_DIR, "indist_solid")
liquid_dir = os.path.join(WORK_DIR, "indist_liquid")

run_simplemd(solid_dir,  os.path.join(DATA_DIR, "solid.xyz"),  PLUMED_CAL, SIMPLEMD_CAL, "solid calibration")
run_simplemd(liquid_dir, os.path.join(DATA_DIR, "liquid.xyz"), PLUMED_CAL, SIMPLEMD_CAL, "liquid calibration")

av_solid  = np.loadtxt(os.path.join(solid_dir,  "colvar"), comments='#')
av_liquid = np.loadtxt(os.path.join(liquid_dir, "colvar"), comments='#')

# Columns: time  coord.mean  cub.mean  fcub.mean  acoord  acub  afcub
# Use the final running-average value as the calibrated mean
phi_s = {"coord": av_solid[-1, 4],  "cub": av_solid[-1, 5],  "fcub": av_solid[-1, 6]}
phi_l = {"coord": av_liquid[-1, 4], "cub": av_liquid[-1, 5], "fcub": av_liquid[-1, 6]}

print(f"  Calibrated means (per atom):")
for k in ["coord", "cub", "fcub"]:
    print(f"    {k}: solid={phi_s[k]:.4f}  liquid={phi_l[k]:.4f}")

# Save calibration CSV
means_df = pd.DataFrame({
    "order_param": ["coord", "cub", "fcub"],
    "phi_solid":   [phi_s["coord"], phi_s["cub"], phi_s["fcub"]],
    "phi_liquid":  [phi_l["coord"], phi_l["cub"], phi_l["fcub"]],
})
means_df.to_csv(os.path.join(OUT_DIR, "indist_solid_liquid_means.csv"),
                index=False, float_format="%.6f")
print(f"  Saved: outputs/indist_solid_liquid_means.csv")

# Plot convergence of solid and liquid averages
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
labels = ["Coordination number", "FCC cubic", "Sigmoid-transformed FCC"]
for i, (ax, lab) in enumerate(zip(axes, labels)):
    col_inst  = i + 1   # instantaneous mean column (1-indexed in data)
    col_avg   = i + 4   # running average column
    ax.plot(av_solid[:,0],  av_solid[:,col_inst],  'k--', alpha=0.5, label='solid (inst.)')
    ax.plot(av_liquid[:,0], av_liquid[:,col_inst], 'r--', alpha=0.5, label='liquid (inst.)')
    ax.plot(av_solid[:,0],  av_solid[:,col_avg],   'k-',  lw=1.5,    label='solid (avg)')
    ax.plot(av_liquid[:,0], av_liquid[:,col_avg],  'r-',  lw=1.5,    label='liquid (avg)')
    ax.set_xlabel("Time (reduced units)")
    ax.set_ylabel(f"Mean {lab}")
    ax.set_title(lab)
    if i == 0:
        ax.legend(fontsize=8)

fig.suptitle("Convergence of order parameter means in pure solid (black) and liquid (red)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "indist_solid_liquid_calibration.png"), dpi=150)
plt.close(fig)
print(f"  Saved: outputs/indist_solid_liquid_calibration.png")


# ═══════════════════════════════════════════════════════════════════════════════
# RUN 5: Interface — count solid atoms over time using calibrated phi_s/phi_l
# ═══════════════════════════════════════════════════════════════════════════════
# Physical purpose: track n_solid(t) = (Phi(t) - phi_l*N) / (phi_s - phi_l)
# where Phi(t) = N * <phi>(t) is the instantaneous extensive order parameter.
# The three curves (using coord, cub, fcub) should fluctuate around N/2 ≈ 2592
# because half the box is solid.  The transformed FCCUBIC curve is least noisy.
print("\n=== Run 5: Interface — track number of solid atoms (10000 steps) ===")

# Build PLUMED input with calibrated coefficients embedded as CUSTOM functions
def solid_count_func(phi_s_val, phi_l_val, n=N_ATOMS):
    """
    n_solid = N * phi.mean * m + c
    where m = 1/(phi_s - phi_l), c = -phi_l * N * m
    """
    m = 1.0 / (phi_s_val - phi_l_val)
    c = -phi_l_val * n * m
    return m, c

coord_m, coord_c = solid_count_func(phi_s["coord"], phi_l["coord"])
cub_m,   cub_c   = solid_count_func(phi_s["cub"],   phi_l["cub"])
fcub_m,  fcub_c  = solid_count_func(phi_s["fcub"],  phi_l["fcub"])

PLUMED_INTERFACE = f"""\
UNITS NATURAL
coord: COORDINATIONNUMBER SPECIES=1-5184 SWITCH={{CUBIC D_0=1.2 D_MAX=1.5}} MEAN
cub: FCCUBIC SPECIES=1-5184 SWITCH={{CUBIC D_0=1.2 D_MAX=1.5}} ALPHA=27 MEAN
fcub: MTRANSFORM_MORE DATA=cub SWITCH={{SMAP R_0=0.45 D_0=0.0 A=8 B=8}} MEAN
ncoord: CUSTOM ARG=coord.mean PERIODIC=NO FUNC={N_ATOMS}*x*{coord_m:.8f}+{coord_c:.8f}
ncub:   CUSTOM ARG=cub.mean   PERIODIC=NO FUNC={N_ATOMS}*x*{cub_m:.8f}+{cub_c:.8f}
nfcub:  CUSTOM ARG=fcub.mean  PERIODIC=NO FUNC={N_ATOMS}*x*{fcub_m:.8f}+{fcub_c:.8f}
PRINT ARG=ncoord,ncub,nfcub STRIDE=10 FILE=colvar
"""

iface_dir = os.path.join(WORK_DIR, "indist_interface")
run_simplemd(iface_dir, os.path.join(DATA_DIR, "interface.xyz"),
             PLUMED_INTERFACE, SIMPLEMD_CAL, "interface (solid-atom count)")

nsolid = np.loadtxt(os.path.join(iface_dir, "colvar"), comments='#')
# Columns: time  ncoord  ncub  nfcub

# Save CSV
nsolid_df = pd.DataFrame({
    "time":           nsolid[:, 0],
    "n_solid_coord":  nsolid[:, 1],
    "n_solid_cub":    nsolid[:, 2],
    "n_solid_fcub":   nsolid[:, 3],
})
nsolid_df.to_csv(os.path.join(OUT_DIR, "indist_solid_atom_count.csv"),
                 index=False, float_format="%.4f")
print(f"  Saved: outputs/indist_solid_atom_count.csv")

# Plot number of solid atoms vs time
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(nsolid[:, 0], nsolid[:, 1], 'k-', lw=1.2, alpha=0.8, label='Coordination number')
ax.plot(nsolid[:, 0], nsolid[:, 2], 'r-', lw=1.2, alpha=0.8, label='FCCUBIC')
ax.plot(nsolid[:, 0], nsolid[:, 3], 'g-', lw=1.2, alpha=0.9, label='Sigmoid-FCCUBIC')
ax.axhline(N_ATOMS / 2, color='gray', ls='--', lw=0.8, label=f'N/2 = {N_ATOMS//2}')
ax.set_xlabel("Time (reduced units)", fontsize=12)
ax.set_ylabel("Estimated number of solid atoms", fontsize=12)
ax.set_title("Number of solid atoms in LJ interface simulation\n"
             "(green = sigmoid-FCCUBIC, least noisy — clearest solid/liquid discrimination)",
             fontsize=10)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "indist_solid_atom_count.png"), dpi=150)
plt.close(fig)
print(f"  Saved: outputs/indist_solid_atom_count.png")

print("\n=== INDISTINGUISHABILITY section complete ===")
print(f"  Solid fraction ≈ {nsolid[-1, 3] / N_ATOMS:.2%} (fcub estimate at final step)")
print("  Expected: ~50% since interface.xyz is a half-solid, half-liquid box")
