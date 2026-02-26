#!/usr/bin/env python3
"""
PATHS section — Isocommittor analysis via GROMACS MD.

REQUIRES: gmx_mpi (GROMACS compiled with MPI + PLUMED patch)

Install GROMACS for this tutorial:
    mamba install --channel-priority flexible \
        -c plumed/label/masterclass-mpi -c conda-forge \
        gromacs

Physical context:
  The isocommittor tests whether a CV gives a good description of the
  transition state ensemble (TSE).  From each starting configuration,
  launch many short MD trajectories (nsteps=10_000_000, T=300 K).
  Record which basin (C7eq or C7ax) each trajectory commits to first,
  using a COMMITTOR action.

  For a perfect reaction coordinate, the probability of committing to
  C7eq (p_eq) should be exactly 0.5 at the saddle point.  A good CV
  will show a sharp sigmoidal p_eq vs CV curve.

  The tutorial runs 10 batches of 500 trajectories (5000 total) and
  computes p_eq ± standard error.

PLUMED input (plumed_ex9.dat):
    phi: TORSION ATOMS=5,7,9,15
    psi: TORSION ATOMS=7,9,15,17
    pca: PCAVARS REFERENCE=../data/pca-reference.pdb TYPE=OPTIMAL
    path: PATH REFERENCE=../data/alanine-path.pdb TYPE=OPTIMAL LAMBDA=15100
    PRINT ARG=phi,psi,pca.eig-1,path.spath FILE=colvar STRIDE=1
    COMMITTOR ARG=phi STRIDE=1 BASIN_LL1=-3 BASIN_UL1=-1 BASIN_LL2=1 BASIN_UL2=2 FILE=basin

Strategy:
  1. Run 10 batches × 500 trajectories each
  2. For each trajectory, read 'basin' file to determine which state was reached
  3. Histogram CV values for trajectories that committed to C7eq vs all
  4. p_eq(cv) = hist_c7eq / hist_all
  5. Mean and SEM across the 10 batches

Expected outputs:
    outputs/isocommittor_phi.png
    outputs/isocommittor_path.png
    outputs/isocommittor_pca.png
    outputs/isocommittor_data.csv  — mean ± SEM for each CV

Note: this is computationally expensive (5000 × 10 M step trajectories).
      Reduce ntraj or nsteps for a quick test run.
"""

raise NotImplementedError(
    "GROMACS (gmx_mpi) is not yet installed. "
    "Run: mamba install --channel-priority flexible "
    "-c plumed/label/masterclass-mpi -c conda-forge gromacs"
)

# TODO: implement after GROMACS install.
# The gen_trajectories and get_isocommittor helper functions from the
# tutorial notebook (path-cvs-exercise-4.ipynb) can be used directly.
# Key concern: this is slow — consider running in a tmux session.
