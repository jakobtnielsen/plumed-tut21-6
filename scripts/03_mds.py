#!/usr/bin/env python3
"""
Classical Multidimensional Scaling (MDS) on Ramachandran angles.

Physical context:
  Unlike PCA (which operates on heavy-atom Cartesian positions), MDS works
  on a matrix of pairwise distances between configurations.  Here the
  "distance" between two trajectory frames is the Euclidean distance in
  the space of all 30 backbone dihedral angles (phi/psi for residues 2-16).

  Because dihedral angles are periodic, Euclidean distance is only
  approximate — but it is sufficient to reveal the major conformational
  clusters.

  To make MDS tractable on 1000+ frames, we:
    1. Select 500 landmark points by Farthest Point Sampling (FPS) — these
       are maximally spread out in dihedral space.
    2. Run classical MDS on just the landmark×landmark distance submatrix
       (diagonalising an N_lm × N_lm matrix, much cheaper than N × N).
    3. Project the remaining frames onto the MDS coordinates by an
       out-of-sample extension (PROJECT_ALL_ANALYSIS_DATA).

  The result is a 2D map of conformational space parameterised by
  dihedral geometry rather than Cartesian positions.

Steps:
  1. Write PLUMED input and run `plumed driver` on traj.pdb
  2. Parse mds_data and secondary_structure_data output files
  3. Save CSV to outputs/mds_projections.csv
  4. Generate MDS1/MDS2 scatter plots coloured by secondary structure
"""

import subprocess
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT, "data")
OUT_DIR  = os.path.join(PROJECT, "outputs")
PLUMED   = os.path.join("/home/jakob/miniforge3/envs/plumed21-6", "bin", "plumed")
os.makedirs(OUT_DIR, exist_ok=True)

# ── PLUMED input (correct PLUMED 2.7 syntax from the tutorial notebook) ────────
# Angles are collected for all 15 phi/psi pairs (residues 2-16).
# EUCLIDEAN_DISSIMILARITIES computes the pairwise distance matrix in
# the 30-dimensional dihedral space.
PLUMED_MDS = """\
MOLINFO STRUCTURE=bhp.pdb MOLTYPE=protein

# Collect heavy-atom positions (used for secondary structure calculation below)
cc: COLLECT_FRAMES ATOMS=@nonhydrogens

# Compute all 30 backbone dihedral angles (phi/psi for residues 2-16).
# @phi-N and @psi-N are MOLINFO shortcut groups for residue N backbone torsions.
r2-phi: TORSION ATOMS=@phi-2
r2-psi: TORSION ATOMS=@psi-2
r3-phi: TORSION ATOMS=@phi-3
r3-psi: TORSION ATOMS=@psi-3
r4-phi: TORSION ATOMS=@phi-4
r4-psi: TORSION ATOMS=@psi-4
r5-phi: TORSION ATOMS=@phi-5
r5-psi: TORSION ATOMS=@psi-5
r6-phi: TORSION ATOMS=@phi-6
r6-psi: TORSION ATOMS=@psi-6
r7-phi: TORSION ATOMS=@phi-7
r7-psi: TORSION ATOMS=@psi-7
r8-phi: TORSION ATOMS=@phi-8
r8-psi: TORSION ATOMS=@psi-8
r9-phi: TORSION ATOMS=@phi-9
r9-psi: TORSION ATOMS=@psi-9
r10-phi: TORSION ATOMS=@phi-10
r10-psi: TORSION ATOMS=@psi-10
r11-phi: TORSION ATOMS=@phi-11
r11-psi: TORSION ATOMS=@psi-11
r12-phi: TORSION ATOMS=@phi-12
r12-psi: TORSION ATOMS=@psi-12
r13-phi: TORSION ATOMS=@phi-13
r13-psi: TORSION ATOMS=@psi-13
r14-phi: TORSION ATOMS=@phi-14
r14-psi: TORSION ATOMS=@psi-14
r15-phi: TORSION ATOMS=@phi-15
r15-psi: TORSION ATOMS=@psi-15
r16-phi: TORSION ATOMS=@phi-16
r16-psi: TORSION ATOMS=@psi-16

# Store all 30 dihedral angles for every trajectory frame
angles: COLLECT_FRAMES ARG=r2-phi,r2-psi,r3-phi,r3-psi,r4-phi,r4-psi,r5-phi,r5-psi,r6-phi,r6-psi,r7-phi,r7-psi,r8-phi,r8-psi,r9-phi,r9-psi,r10-phi,r10-psi,r11-phi,r11-psi,r12-phi,r12-psi,r13-phi,r13-psi,r14-phi,r14-psi,r15-phi,r15-psi,r16-phi,r16-psi

# Compute the full N×N pairwise Euclidean distance matrix in dihedral space
distmat: EUCLIDEAN_DISSIMILARITIES USE_OUTPUT_DATA_FROM=angles METRIC=EUCLIDEAN

# Select 500 landmark points from the full set using Farthest Point Sampling.
# FPS greedily picks the point furthest from all previously selected landmarks,
# ensuring the landmarks are well-spread across conformational space.
fps: LANDMARK_SELECT_FPS USE_OUTPUT_DATA_FROM=distmat NLANDMARKS=500

# Run classical MDS on the 500×500 landmark distance submatrix.
# Classical MDS: centre the matrix, diagonalise, take top 2 eigenvectors.
mds: CLASSICAL_MDS USE_OUTPUT_DATA_FROM=fps NLOW_DIM=2

# Project all non-landmark frames onto the MDS coordinates using
# out-of-sample extension (distance-weighted interpolation from landmarks).
osample: PROJECT_ALL_ANALYSIS_DATA USE_OUTPUT_DATA_FROM=distmat PROJECTION=mds

# Write the 2D MDS projections for all frames
OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=osample ARG=osample.* FILE=mds_data

# Secondary structure content — used to interpret the MDS axes
alpha: ALPHARMSD RESIDUES=all
abeta: ANTIBETARMSD RESIDUES=all STRANDS_CUTOFF=1.0
pbeta: PARABETARMSD RESIDUES=all STRANDS_CUTOFF=1.0
cc2: COLLECT_FRAMES ARG=alpha,abeta,pbeta
OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=cc2 ARG=cc2.* FILE=secondary_structure_data
"""

# ── Run PLUMED driver ─────────────────────────────────────────────────────────
scratch = os.path.join(PROJECT, "work", "mds_run")
os.makedirs(scratch, exist_ok=True)

for fname in ["bhp.pdb", "traj.pdb"]:
    dst = os.path.join(scratch, fname)
    if not os.path.exists(dst):
        os.symlink(os.path.join(DATA_DIR, fname), dst)

plumed_dat = os.path.join(scratch, "plumed_mds.dat")
with open(plumed_dat, "w") as fh:
    fh.write(PLUMED_MDS)

print("Running PLUMED driver for MDS (this may take ~1-2 min for 1000+ frames) ...")
result = subprocess.run(
    [PLUMED, "driver", "--mf_pdb", "traj.pdb", "--plumed", "plumed_mds.dat"],
    cwd=scratch, capture_output=True, text=True,
    env={**os.environ, "OMPI_MCA_btl_base_warn_component_unused": "0"}
)
if result.returncode != 0:
    print("STDERR:", result.stderr[-3000:])
    raise RuntimeError(f"plumed driver failed (exit {result.returncode})")
print("PLUMED driver finished.")

# ── Load outputs ──────────────────────────────────────────────────────────────
mds_proj = np.loadtxt(os.path.join(scratch, "mds_data"))
ss_data  = np.loadtxt(os.path.join(scratch, "secondary_structure_data"))
print(f"  {mds_proj.shape[0]} frames, MDS shape: {mds_proj.shape}")
print(f"  Secondary structure shape: {ss_data.shape}")

# ── Save CSV ──────────────────────────────────────────────────────────────────
n = mds_proj.shape[0]
df = pd.DataFrame({
    "frame":         np.arange(1, n + 1),
    "MDS1":          mds_proj[:, 0],
    "MDS2":          mds_proj[:, 1],
    "alpha_rmsd":    ss_data[:, 0],
    "antibeta_rmsd": ss_data[:, 1],
    "parabeta_rmsd": ss_data[:, 2],
})
csv_path = os.path.join(OUT_DIR, "mds_projections.csv")
df.to_csv(csv_path, index=False, float_format="%.6f")
print(f"Saved: {csv_path}")

# ── Scatter plots ─────────────────────────────────────────────────────────────
# Physical meaning: MDS coordinates capture global topology of dihedral
# space.  Points close together share similar backbone torsion patterns.
# Colouring by secondary structure shows whether the MDS axes correlate
# with helix/sheet content — a good embedding should show clear separation.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
color_labels = ["Alpha-helical content", "Anti-beta content", "Para-beta content"]
color_cols   = ["alpha_rmsd", "antibeta_rmsd", "parabeta_rmsd"]

for ax, col, label in zip(axes, color_cols, color_labels):
    sc = ax.scatter(df["MDS1"], df["MDS2"],
                    c=df[col], cmap="viridis", s=8, alpha=0.7)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(label, fontsize=9)
    ax.set_xlabel("MDS1", fontsize=11)
    ax.set_ylabel("MDS2", fontsize=11)
    ax.set_title(f"MDS projection\n(colour = {label})", fontsize=10)

fig.tight_layout()
png_path = os.path.join(OUT_DIR, "mds_scatter.png")
fig.savefig(png_path, dpi=150)
plt.close(fig)
print(f"Saved: {png_path}")

print(f"\nSummary: {n} frames | MDS1 [{df['MDS1'].min():.3f}, {df['MDS1'].max():.3f}] "
      f"| MDS2 [{df['MDS2'].min():.3f}, {df['MDS2'].max():.3f}]")
print("Done with MDS section.")
