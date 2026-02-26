#!/usr/bin/env python3
"""
Path collective variables (PATH CVs) for the alanine dipeptide transition.

Physical context:
  Alanine dipeptide has two stable conformations in the Ramachandran plane:
    C7eq (phi~-80, psi~+160) and C7ax (phi~+70, psi~-60).
  The file alanine-transformation.pdb contains a sequence of structures
  that trace the transition path between C7ax and C7eq.
  The file alanine-path.pdb defines the reference path nodes (N = 14 frames).

  The PATH CV (Branduardi et al., J. Chem. Phys. 2007) defines two coordinates:
    S(X) — progress along the path (0 = start, N = end)
    Z(X) — distance from the path (0 = exactly on path)

  Using py-plumed Python bindings to compute phi, psi, and PATH s/z
  for each frame of alanine-transformation.pdb without subprocess calls.

Steps:
  1. Set up py-plumed with MOLINFO + phi/psi + PATH action
  2. Loop over alanine-transformation.pdb and compute CVs frame-by-frame
  3. Save CSV with columns: frame, phi, psi, s, z
  4. Generate time-series plot of s and z (shows the transition)
  5. Generate phi/psi scatter coloured by s (Ramachandran path map)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plumed
import ase
import ase.io

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT, "data")
OUT_DIR  = os.path.join(PROJECT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

TRAJ_FILE = os.path.join(DATA_DIR, "alanine-transformation.pdb")   # transition path
PATH_FILE = os.path.join(DATA_DIR, "alanine-path.pdb")             # reference path nodes

# ── Step 1: Read trajectory ────────────────────────────────────────────────────
print(f"Reading trajectory: {TRAJ_FILE}")
traj = ase.io.read(TRAJ_FILE, ':')
natoms = len(traj[0].positions)
print(f"  {len(traj)} frames, {natoms} atoms")

# ── Step 2: Set up py-plumed ──────────────────────────────────────────────────
# py-plumed allows calling PLUMED directly from Python without writing files.
# The PDB input units are Angstrom; PLUMED uses nm, so setMDLengthUnits=0.1.
p = plumed.Plumed()
p.cmd("setMDEngine", "python")
p.cmd("setMDLengthUnits", 0.1)   # convert A -> nm
p.cmd("setTimestep", 1.)
p.cmd("setKbT", 1.)
p.cmd("setNatoms", natoms)
p.cmd("setLogFile", os.path.join(OUT_DIR, "path_plumed.log"))
p.cmd("init")

# Helper: register a scalar PLUMED variable and return its shared memory buffer
def make_var(name, cmd):
    p.cmd("readInputLine", f"{name}: {cmd}")
    shape = np.zeros(1, dtype=np.int_)
    p.cmd(f"getDataRank {name}", shape)
    buf = np.zeros(1)
    p.cmd(f"setMemoryForData {name}", buf)
    return buf

# Phi and psi backbone torsion angles (IUPAC atom numbering in the PDB)
# Atoms 5,7,9,15 = C-N-CA-C for phi-2; atoms 7,9,15,17 = N-CA-C-N for psi-2
phi_buf = make_var("phi", "TORSION ATOMS=5,7,9,15")
psi_buf = make_var("psi", "TORSION ATOMS=7,9,15,17")

# PATH CV: progress S and distance Z along the reference path
# LAMBDA=15100 is chosen so that exp(-lambda * mean_sq_dist) ~ 0 for non-adjacent frames.
# TYPE=OPTIMAL: fit each frame to path nodes by optimal rigid-body alignment.
p.cmd("readInputLine",
      f"path: PATH REFERENCE={PATH_FILE} TYPE=OPTIMAL LAMBDA=15100.")
shape = np.zeros(1, dtype=np.int_)
p.cmd("getDataRank path.spath", shape)
s_buf = np.zeros(1)
p.cmd("setMemoryForData path.spath", s_buf)
p.cmd("getDataRank path.zpath", shape)
z_buf = np.zeros(1)
p.cmd("setMemoryForData path.zpath", z_buf)

# ── Step 3: Loop over trajectory frames ───────────────────────────────────────
box = np.array([[100., 0, 0], [0, 100., 0], [0, 0, 100.]])  # large box (no PBC)
charges = np.zeros(natoms, dtype=np.float64)
forces  = np.zeros([natoms, 3])
virial  = np.zeros((3, 3), dtype=np.float64)

frames, phi_vals, psi_vals, s_vals, z_vals = [], [], [], [], []

print("Computing PATH CVs for each frame ...")
for nfram, ts in enumerate(traj):
    pos = np.array(ts.get_positions(), dtype=np.float64)
    p.cmd("setStep", nfram)
    p.cmd("setBox", box)
    p.cmd("setMasses", ts.get_masses())
    p.cmd("setCharges", charges)
    p.cmd("setPositions", pos)
    p.cmd("setForces", forces)
    p.cmd("setVirial", virial)
    p.cmd("calc")

    frames.append(nfram)
    phi_vals.append(phi_buf[0])
    psi_vals.append(psi_buf[0])
    s_vals.append(s_buf[0])
    z_vals.append(z_buf[0])

print(f"  Processed {len(frames)} frames")

# ── Step 4: Save CSV ───────────────────────────────────────────────────────────
df = pd.DataFrame({
    "frame": frames,
    "phi_rad": phi_vals,
    "psi_rad": psi_vals,
    "s_path":  s_vals,
    "z_path":  z_vals,
})
csv_path = os.path.join(OUT_DIR, "path_cvs.csv")
df.to_csv(csv_path, index=False, float_format="%.6f")
print(f"Saved: {csv_path}")
print(f"  S range: [{df['s_path'].min():.3f}, {df['s_path'].max():.3f}]")
print(f"  Z range: [{df['z_path'].min():.4f}, {df['z_path'].max():.4f}]")

# ── Step 5a: S and Z time series ───────────────────────────────────────────────
# Physical meaning: S increases monotonically from 1 (C7ax end) to N (C7eq end),
# confirming the trajectory traces the full transition.
# Z stays near 0, confirming the frames lie close to the defined path.
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

axes[0].plot(df["frame"], df["s_path"], 'b-', lw=1.2)
axes[0].set_ylabel("S (progress along path)", fontsize=12)
axes[0].set_title("Path CV time series — alanine dipeptide C7ax→C7eq transition", fontsize=12)
axes[0].grid(True, alpha=0.3)

axes[1].plot(df["frame"], df["z_path"], 'r-', lw=1.2)
axes[1].set_ylabel("Z (distance from path)", fontsize=12)
axes[1].set_xlabel("Trajectory frame", fontsize=12)
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
ts_png = os.path.join(OUT_DIR, "path_cvs_timeseries.png")
fig.savefig(ts_png, dpi=150)
plt.close(fig)
print(f"Saved: {ts_png}")

# ── Step 5b: Ramachandran plot coloured by S ────────────────────────────────────
# Shows the path in phi/psi space; colour encodes progress (S).
# The C7ax basin is at (phi~+70, psi~-60), C7eq at (phi~-80, psi~+160).
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(np.degrees(df["phi_rad"]), np.degrees(df["psi_rad"]),
                c=df["s_path"], cmap="plasma", s=20, alpha=0.8)
cb = fig.colorbar(sc, ax=ax)
cb.set_label("S — progress along path", fontsize=10)
ax.set_xlabel(r"$\phi$ (degrees)", fontsize=12)
ax.set_ylabel(r"$\psi$ (degrees)", fontsize=12)
ax.set_title("Alanine dipeptide transition: Ramachandran plot coloured by path progress S", fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
rama_png = os.path.join(OUT_DIR, "path_cvs_ramachandran.png")
fig.savefig(rama_png, dpi=150)
plt.close(fig)
print(f"Saved: {rama_png}")

print("Done with PATH CVs section.")
