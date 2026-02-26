#!/usr/bin/env python3
"""
PATHS section — RMSD distances from C7ax and C7eq via GROMACS MD.

REQUIRES: gmx_mpi (GROMACS compiled with MPI + PLUMED patch)

Install GROMACS for this tutorial:
    mamba install --channel-priority flexible \
        -c plumed/label/masterclass-mpi -c conda-forge \
        gromacs

Physical context:
  Run short MD simulations of alanine dipeptide at 300 K and 1000 K.
  At each step compute RMSD distance from the C7ax and C7eq reference
  structures.  This tests whether RMSD from a single reference is a
  useful reaction coordinate.

PLUMED input (plumed_ex5.dat):
    c7ax: RMSD REFERENCE=../data/c7ax.pdb TYPE=OPTIMAL
    c7eq: RMSD REFERENCE=../data/c7eq.pdb TYPE=OPTIMAL
    PRINT ARG=c7ax,c7eq FILE=colvar STRIDE=100

MD setup:
    - Starting configs drawn at random from data/startpoints.pdb
    - Topology: data/topol.top
    - MDP template: data/md.mdp (replace SEED, NSTEPS, TEMP placeholders)
    - nsteps = 500000 at 300 K and 1000 K

Expected outputs:
    outputs/rmsd_300K.csv    — time, c7ax, c7eq columns
    outputs/rmsd_1000K.csv
    outputs/rmsd_distances.png — Ramachandran + RMSD projections (4-panel)
"""

# TODO: uncomment and run once gmx_mpi is installed in the conda env
# Run first: mamba install --channel-priority flexible \
#                -c plumed/label/masterclass-mpi -c conda-forge gromacs

raise NotImplementedError(
    "GROMACS (gmx_mpi) is not yet installed. "
    "Run: mamba install --channel-priority flexible "
    "-c plumed/label/masterclass-mpi -c conda-forge gromacs"
)

import subprocess, os, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ase.io as io

PROJECT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT, "data")
OUT_DIR  = os.path.join(PROJECT, "outputs")
WORK_DIR = os.path.join(PROJECT, "work")
PLUMED   = "/home/jakob/miniforge3/envs/plumed21-6/bin/plumed"
GMX      = "/home/jakob/miniforge3/envs/plumed21-6/bin/gmx_mpi"
ENV      = {**os.environ, "OMPI_MCA_btl_base_warn_component_unused": "0"}

PLUMED_RMSD = """\
c7ax: RMSD REFERENCE=../data/c7ax.pdb TYPE=OPTIMAL
c7eq: RMSD REFERENCE=../data/c7eq.pdb TYPE=OPTIMAL
PRINT ARG=c7ax,c7eq FILE=colvar STRIDE=100
"""

def run_gromacs_md(run_dir, temp, nsteps=500000):
    os.makedirs(run_dir, exist_ok=True)
    # Pick a random starting configuration from the pool
    allc = io.read(os.path.join(DATA_DIR, "startpoints.pdb"), ':')
    io.write(os.path.join(run_dir, "conf.pdb"), allc[np.random.randint(len(allc))])
    shutil.copy(os.path.join(DATA_DIR, "topol.top"), os.path.join(run_dir, "topol.top"))
    # Fill MDP template
    with open(os.path.join(DATA_DIR, "md.mdp")) as f:
        mdp = f.read()
    mdp = mdp.replace("SEED", str(np.random.randint(0, 1000000)))
    mdp = mdp.replace("NSTEPS", str(nsteps))
    mdp = mdp.replace("TEMP", str(temp))
    with open(os.path.join(run_dir, "md.mdp"), "w") as f:
        f.write(mdp)
    with open(os.path.join(run_dir, "plumed.dat"), "w") as f:
        f.write(PLUMED_RMSD)
    subprocess.run([GMX, "grompp", "-f", "md.mdp", "-c", "conf.pdb",
                    "-p", "topol.top", "-maxwarn", "2"],
                   cwd=run_dir, capture_output=True, env=ENV, check=True)
    subprocess.run([GMX, "mdrun", "--plumed", "plumed.dat"],
                   cwd=run_dir, capture_output=True, env=ENV, check=True)

for temp, label in [(300, "300K"), (1000, "1000K")]:
    run_dir = os.path.join(WORK_DIR, f"rmsd_{label}")
    print(f"Running GROMACS MD at {temp} K ...")
    run_gromacs_md(run_dir, temp)
    data = np.loadtxt(os.path.join(run_dir, "colvar"), comments='#')
    df = pd.DataFrame({"time": data[:,0], "c7ax_rmsd": data[:,1], "c7eq_rmsd": data[:,2]})
    df.to_csv(os.path.join(OUT_DIR, f"rmsd_{label}.csv"), index=False, float_format="%.6f")
    print(f"  Saved: outputs/rmsd_{label}.csv")
