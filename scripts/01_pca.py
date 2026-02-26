#!/usr/bin/env python3
"""
PCA dimensionality reduction on the BHP protein trajectory.

Physical context:
  The trajectory (traj.pdb) contains a short MD simulation of a small protein.
  PCA finds the directions of greatest variance in the space of heavy-atom
  positions after alignment (removing translation/rotation).  The top two
  principal components (PC1, PC2) capture the dominant conformational motions.
  Projecting each frame onto the PC1/PC2 plane gives a 2D "conformational map"
  that clusters structurally similar frames together.

Steps:
  1. Run PLUMED driver with plumed_ex2.dat to:
       - Collect all heavy-atom positions (COLLECT_FRAMES)
       - Compute PCA eigenvectors (PCA action) and write pca_proj.pdb
       - Project all frames onto PC1/PC2 (DUMPVECTOR -> pca_data)
       - Compute secondary structure content (ALPHARMSD, etc.) -> secondary_structure_data
  2. Read the output files
  3. Save projections as CSV to outputs/
  4. Generate PC1/PC2 scatter plot coloured by alpha-helical content -> outputs/
"""

import subprocess
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — no GUI
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(PROJECT, "data")
OUT_DIR   = os.path.join(PROJECT, "outputs")
WORK_DIR  = os.path.join(PROJECT, "work")
PLUMED    = os.path.join(os.environ.get("CONDA_PREFIX",
              "/home/jakob/miniforge3/envs/plumed21-6"), "bin", "plumed")

os.makedirs(OUT_DIR, exist_ok=True)

# ── Step 1: Write the PLUMED input file for PCA ───────────────────────────────
# This is the completed version of the exercise (plumed_ex2.dat), using paths
# relative to the scratch directory where we run plumed driver.
PLUMED_PCA = """\
# Read the template PDB to define the @nonhydrogens group and MOLINFO
MOLINFO STRUCTURE=bhp.pdb MOLTYPE=protein

# Collect heavy-atom (non-hydrogen) positions from every trajectory frame.
# These stored frames are the input data for the PCA algorithm.
cc: COLLECT_FRAMES ATOMS=@nonhydrogens

# PCA: compute the covariance matrix of the collected positions, diagonalise it,
# and project each frame onto the top NLOW_DIM=2 eigenvectors.
# METRIC=OPTIMAL removes rigid-body rotation/translation before computing covariance.
pca: PCA USE_OUTPUT_DATA_FROM=cc METRIC=OPTIMAL NLOW_DIM=2

# Project all frames onto the PCA eigenvectors found above.
dat: PROJECT_ALL_ANALYSIS_DATA USE_OUTPUT_DATA_FROM=cc PROJECTION=pca

# Write the 2-column projection (PC1, PC2) for all frames
OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=dat ARG=dat.* FILE=pca_data

# Secondary-structure content per frame — used to colour the projection plot.
# ALPHARMSD: how much does each frame resemble an alpha-helix?
# ANTIBETARMSD / PARABETARMSD: beta-sheet content.
alpha: ALPHARMSD RESIDUES=all
abeta: ANTIBETARMSD RESIDUES=all STRANDS_CUTOFF=1.0
pbeta: PARABETARMSD RESIDUES=all STRANDS_CUTOFF=1.0

# Collect and dump the secondary-structure data
cc2: COLLECT_FRAMES ARG=alpha,abeta,pbeta
OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=cc2 ARG=cc2.* FILE=secondary_structure_data
"""

# ── Step 2: Run plumed driver in a scratch directory ──────────────────────────
scratch = os.path.join(PROJECT, "work", "pca_run")
os.makedirs(scratch, exist_ok=True)

# Symlink the data files so relative paths in the PLUMED input work
for fname in ["bhp.pdb", "traj.pdb"]:
    dst = os.path.join(scratch, fname)
    if not os.path.exists(dst):
        os.symlink(os.path.join(DATA_DIR, fname), dst)

plumed_input_path = os.path.join(scratch, "plumed_pca.dat")
with open(plumed_input_path, "w") as fh:
    fh.write(PLUMED_PCA)

print("Running PLUMED driver for PCA ...")
result = subprocess.run(
    [PLUMED, "driver", "--mf_pdb", "traj.pdb", "--plumed", "plumed_pca.dat"],
    cwd=scratch, capture_output=True, text=True
)
if result.returncode != 0:
    print("STDERR:", result.stderr[-3000:])
    raise RuntimeError(f"plumed driver failed (exit {result.returncode})")
print("PLUMED driver finished successfully.")

# ── Step 3: Load outputs ───────────────────────────────────────────────────────
# pca_data: whitespace-separated, columns = PC1, PC2 (one row per frame,
# PLUMED skips frame 0 for analysis actions so we have nframes-1 rows)
pca_data_path = os.path.join(scratch, "pca_data")
ss_data_path  = os.path.join(scratch, "secondary_structure_data")

print(f"Loading PCA projections from {pca_data_path}")
pca_proj = np.loadtxt(pca_data_path)  # shape (N, 2) — PC1, PC2 per frame
print(f"  {pca_proj.shape[0]} frames, 2 PCs")

print(f"Loading secondary structure data from {ss_data_path}")
ss_data = np.loadtxt(ss_data_path)    # shape (N, 3) — alpha, antibeta, parabeta
print(f"  {ss_data.shape}")

# ── Step 4: Save CSV to outputs/ ──────────────────────────────────────────────
n = pca_proj.shape[0]
df = pd.DataFrame({
    "frame":    np.arange(1, n + 1),   # frame 0 is skipped by PLUMED analysis
    "PC1":      pca_proj[:, 0],
    "PC2":      pca_proj[:, 1],
    "alpha_rmsd":    ss_data[:, 0],
    "antibeta_rmsd": ss_data[:, 1],
    "parabeta_rmsd": ss_data[:, 2],
})
csv_path = os.path.join(OUT_DIR, "pca_projections.csv")
df.to_csv(csv_path, index=False, float_format="%.6f")
print(f"Saved: {csv_path}")

# ── Step 5: PC1/PC2 scatter plot coloured by alpha-helical content ─────────────
# Physical meaning: points near each other in PC1/PC2 space have similar
# heavy-atom configurations.  Colour shows secondary structure, helping us
# interpret what physical changes each PC axis represents.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

color_labels = ["Alpha-helical content", "Anti-beta content", "Para-beta content"]
color_cols   = ["alpha_rmsd", "antibeta_rmsd", "parabeta_rmsd"]

for ax, col, label in zip(axes, color_cols, color_labels):
    sc = ax.scatter(df["PC1"], df["PC2"],
                    c=df[col], cmap="viridis", s=8, alpha=0.7)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(label, fontsize=9)
    ax.set_xlabel("PC1", fontsize=11)
    ax.set_ylabel("PC2", fontsize=11)
    ax.set_title(f"PCA projection\n(colour = {label})", fontsize=10)

fig.tight_layout()
png_path = os.path.join(OUT_DIR, "pca_scatter.png")
fig.savefig(png_path, dpi=150)
plt.close(fig)
print(f"Saved: {png_path}")

print("Done with PCA section.")
print(f"\nSummary: {n} frames projected; PC1 range [{df['PC1'].min():.3f}, {df['PC1'].max():.3f}], "
      f"PC2 range [{df['PC2'].min():.3f}, {df['PC2'].max():.3f}]")
