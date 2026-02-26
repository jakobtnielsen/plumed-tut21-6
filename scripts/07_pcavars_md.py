#!/usr/bin/env python3
"""
PATHS section — PCAVARS collective variable via GROMACS MD.

REQUIRES: gmx_mpi (GROMACS compiled with MPI + PLUMED patch)

Install GROMACS for this tutorial:
    mamba install --channel-priority flexible \
        -c plumed/label/masterclass-mpi -c conda-forge \
        gromacs

Physical context:
  Instead of two separate RMSD distances, project each configuration onto
  the vector connecting C7eq to C7ax in 3N-dimensional atomic position
  space.  PCAVARS gives a single coordinate s (progress along the vector)
  and z (perpendicular distance from it).  This is the "PCA collective
  variable" — a linear combination of atomic displacements.

  Exercises covered:
    Ex 6: One PCAVARS from pca-reference.pdb  (2-structure reference)
    Ex 7: Two PCAvars from pca2-reference.pdb (3-structure reference,
          defines a plane rather than a line)

PLUMED input (plumed_ex6.dat):
    p: PCAVARS REFERENCE=../data/pca-reference.pdb TYPE=OPTIMAL
    PRINT ARG=p.* FILE=colvar

MD setup: same as 06_rmsd_md.py (300 K and 1000 K unbiased MD)

Expected outputs:
    outputs/pcavars1_300K.csv, outputs/pcavars1_1000K.csv
    outputs/pcavars2_300K.csv, outputs/pcavars2_1000K.csv
    outputs/pcavars_transitions.png
"""

raise NotImplementedError(
    "GROMACS (gmx_mpi) is not yet installed. "
    "Run: mamba install --channel-priority flexible "
    "-c plumed/label/masterclass-mpi -c conda-forge gromacs"
)

# TODO: implement after GROMACS install.
# Structure is identical to 06_rmsd_md.py — swap PLUMED input only.
# plumed_ex6: p: PCAVARS REFERENCE=../data/pca-reference.pdb TYPE=OPTIMAL
# plumed_ex7: p: PCAVARS REFERENCE=../data/pca2-reference.pdb TYPE=OPTIMAL
