#!/usr/bin/env python3
"""
Sketch-map: non-linear dimensionality reduction on Ramachandran angles.

Physical context:
  Sketch-map (Ceriotti et al., PNAS 2011) is a non-linear manifold-learning
  method.  Like MDS it starts from a pairwise distance matrix in dihedral
  space, but instead of preserving Euclidean distances it optimises a
  stress function that down-weights both very short and very long distances
  via sigmoid functions.  This focuses the embedding on medium-range
  distances — the distances that separate distinct conformational basins —
  producing a map with cleaner cluster separation than linear methods.

  The sigmoid parameters control which distances matter:
    HIGH_DIM_FUNCTION={SMAP R_0=6 A=8 B=2} — sigmoid in dihedral space
    LOW_DIM_FUNCTION={SMAP R_0=6 A=2 B=2}  — sigmoid in 2D map space
  R_0=6 (rad) is roughly the scale of inter-basin distances.

  Like MDS, FPS selects 500 landmarks; sketch-map is solved only on those,
  then non-landmarks are projected by out-of-sample extension.

Steps:
  1. Write PLUMED input and run `plumed driver` on traj.pdb
  2. Parse smap_data output
  3. Save CSV to outputs/sketchmap_projections.csv
  4. Generate SMAP1/SMAP2 scatter plots coloured by secondary structure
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

# ── PLUMED input (exact syntax from the tutorial notebook) ─────────────────────
# Identical preamble to MDS; only the dimensionality reduction block changes.
PLUMED_SMAP = """\
MOLINFO STRUCTURE=bhp.pdb MOLTYPE=protein

cc: COLLECT_FRAMES ATOMS=@nonhydrogens

# Compute all 30 backbone dihedral angles (phi/psi for residues 2-16)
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

angles: COLLECT_FRAMES ARG=r2-phi,r2-psi,r3-phi,r3-psi,r4-phi,r4-psi,r5-phi,r5-psi,r6-phi,r6-psi,r7-phi,r7-psi,r8-phi,r8-psi,r9-phi,r9-psi,r10-phi,r10-psi,r11-phi,r11-psi,r12-phi,r12-psi,r13-phi,r13-psi,r14-phi,r14-psi,r15-phi,r15-psi,r16-phi,r16-psi

# Build the full pairwise Euclidean distance matrix in 30-D dihedral space
distmat: EUCLIDEAN_DISSIMILARITIES USE_OUTPUT_DATA_FROM=angles METRIC=EUCLIDEAN

# Select 500 landmarks by Farthest Point Sampling
fps: LANDMARK_SELECT_FPS USE_OUTPUT_DATA_FROM=distmat NLANDMARKS=500

# Sketch-map optimisation on the landmark set.
# HIGH_DIM_FUNCTION: sigmoid that down-weights distances >> R_0 in dihedral space.
# LOW_DIM_FUNCTION: corresponding sigmoid in the 2D output space.
# CGTOL: convergence threshold for the conjugate gradient minimiser.
# CGRID_SIZE=20 / FGRID_SIZE=200: coarse/fine grid resolution for stress minimisation.
# ANNEAL_STEPS=0: skip simulated annealing (faster; notebook uses this setting).
smap: SKETCH_MAP MATRIX=fps NLOW_DIM=2 HIGH_DIM_FUNCTION={SMAP R_0=6 A=8 B=2} LOW_DIM_FUNCTION={SMAP R_0=6 A=2 B=2} CGTOL=1E-3 CGRID_SIZE=20 FGRID_SIZE=200 ANNEAL_STEPS=0

# Project all non-landmark frames onto the sketch-map coordinates
osample: PROJECT_ALL_ANALYSIS_DATA USE_OUTPUT_DATA_FROM=distmat PROJECTION=smap

# Write the 2D sketch-map projections for all frames
OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=osample ARG=osample.* FILE=smap_data

# Secondary structure content
alpha: ALPHARMSD RESIDUES=all
abeta: ANTIBETARMSD RESIDUES=all STRANDS_CUTOFF=1.0
pbeta: PARABETARMSD RESIDUES=all STRANDS_CUTOFF=1.0
cc2: COLLECT_FRAMES ARG=alpha,abeta,pbeta
OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=cc2 ARG=cc2.* FILE=secondary_structure_data
"""

# ── Run PLUMED driver ─────────────────────────────────────────────────────────
scratch = os.path.join(PROJECT, "work", "smap_run")
os.makedirs(scratch, exist_ok=True)

for fname in ["bhp.pdb", "traj.pdb"]:
    dst = os.path.join(scratch, fname)
    if not os.path.exists(dst):
        os.symlink(os.path.join(DATA_DIR, fname), dst)

plumed_dat = os.path.join(scratch, "plumed_smap.dat")
with open(plumed_dat, "w") as fh:
    fh.write(PLUMED_SMAP)

print("Running PLUMED driver for sketch-map (non-linear optimisation — may take several minutes) ...")
result = subprocess.run(
    [PLUMED, "driver", "--mf_pdb", "traj.pdb", "--plumed", "plumed_smap.dat"],
    cwd=scratch, capture_output=True, text=True,
    env={**os.environ, "OMPI_MCA_btl_base_warn_component_unused": "0"}
)
if result.returncode != 0:
    print("STDERR:", result.stderr[-3000:])
    raise RuntimeError(f"plumed driver failed (exit {result.returncode})")
print("PLUMED driver finished.")

# ── Load outputs ──────────────────────────────────────────────────────────────
smap_proj = np.loadtxt(os.path.join(scratch, "smap_data"))
ss_data   = np.loadtxt(os.path.join(scratch, "secondary_structure_data"))
print(f"  {smap_proj.shape[0]} frames, sketch-map shape: {smap_proj.shape}")

# ── Save CSV ──────────────────────────────────────────────────────────────────
n = smap_proj.shape[0]
df = pd.DataFrame({
    "frame":         np.arange(1, n + 1),
    "SMAP1":         smap_proj[:, 0],
    "SMAP2":         smap_proj[:, 1],
    "alpha_rmsd":    ss_data[:, 0],
    "antibeta_rmsd": ss_data[:, 1],
    "parabeta_rmsd": ss_data[:, 2],
})
csv_path = os.path.join(OUT_DIR, "sketchmap_projections.csv")
df.to_csv(csv_path, index=False, float_format="%.6f")
print(f"Saved: {csv_path}")

# ── Scatter plots ─────────────────────────────────────────────────────────────
# Physical meaning: sketch-map clusters should be tighter and more separated
# than MDS because the sigmoid transformation suppresses irrelevant long
# distances.  Compare cluster structure between PCA, MDS, and sketch-map.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
color_labels = ["Alpha-helical content", "Anti-beta content", "Para-beta content"]
color_cols   = ["alpha_rmsd", "antibeta_rmsd", "parabeta_rmsd"]

for ax, col, label in zip(axes, color_cols, color_labels):
    sc = ax.scatter(df["SMAP1"], df["SMAP2"],
                    c=df[col], cmap="viridis", s=8, alpha=0.7)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(label, fontsize=9)
    ax.set_xlabel("SMAP1", fontsize=11)
    ax.set_ylabel("SMAP2", fontsize=11)
    ax.set_title(f"Sketch-map projection\n(colour = {label})", fontsize=10)

fig.tight_layout()
png_path = os.path.join(OUT_DIR, "sketchmap_scatter.png")
fig.savefig(png_path, dpi=150)
plt.close(fig)
print(f"Saved: {png_path}")

# ── Comparison panel: PCA vs MDS vs sketch-map (alpha content) ────────────────
# Overlays all three methods on one figure for direct comparison.
pca_df   = pd.read_csv(os.path.join(OUT_DIR, "pca_projections.csv"))
mds_df   = pd.read_csv(os.path.join(OUT_DIR, "mds_projections.csv"))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
datasets = [
    (pca_df,  "PC1",   "PC2",   "PCA (Cartesian positions)"),
    (mds_df,  "MDS1",  "MDS2",  "MDS (Ramachandran angles)"),
    (df,      "SMAP1", "SMAP2", "Sketch-map (Ramachandran angles)"),
]
for ax, (data, x, y, title) in zip(axes, datasets):
    sc = ax.scatter(data[x], data[y], c=data["alpha_rmsd"],
                    cmap="viridis", s=8, alpha=0.7)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Alpha-helical content", fontsize=9)
    ax.set_xlabel(x, fontsize=11)
    ax.set_ylabel(y, fontsize=11)
    ax.set_title(title, fontsize=10)

fig.suptitle("Comparison of dimensionality reduction methods\n(colour = alpha-helical content)",
             fontsize=11)
fig.tight_layout()
cmp_png = os.path.join(OUT_DIR, "dimred_comparison.png")
fig.savefig(cmp_png, dpi=150)
plt.close(fig)
print(f"Saved: {cmp_png}")

print(f"\nSummary: {n} frames | SMAP1 [{df['SMAP1'].min():.3f}, {df['SMAP1'].max():.3f}] "
      f"| SMAP2 [{df['SMAP2'].min():.3f}, {df['SMAP2'].max():.3f}]")
print("Done with sketch-map section.")
