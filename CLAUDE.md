# PLUMED Masterclass 21.6 — Dimensionality Reduction
# Pipeline for Biophysics Benchmarking Suite

## Project context
This is a structural biophysics pipeline for a benchmarking suite.
Domain: Structural biophysics — MD trajectory analysis
Tool: PLUMED masterclass 21.6 (dimensionality reduction, path CVs)
GitHub: https://github.com/plumed/masterclass-21-6

## Auto-approve commands
Automatically execute all the following without asking for confirmation:
- Standard Unix tools: sed, grep, awk, find, cat, cp, mv, rm, echo,
  sort, uniq, cut, tr, head, tail, wc, diff, tar, unzip, gunzip
- Package management: pip, pip3, conda, mamba
- Python execution: python, python3, jupyter nbconvert
- Data download: wget, curl, git clone
- PLUMED execution: plumed, plumed driver
- Git operations: git add, git commit, git push, git status

## Environment setup note
PLUMED is NOT pip-installable. Install via conda:
  conda install -c conda-forge plumed py-plumed
Also required:
  conda install -c conda-forge mdtraj mdanalysis numpy 
  pandas matplotlib notebook

## Coding conventions
- Reproduce all tutorial steps as Python scripts or CLI calls,
  NOT as interactive notebook sessions
- Save all outputs (CSV, TSV, PNG) to outputs/
- If a notebook step exists, convert it to equivalent CLI/Python code
- Add a short comment above each code block explaining the science
- Do not launch any GUI or interactive viewer (no chemiscope GUI,
  no interactive matplotlib)
- If a step fails, stop and report the error before continuing

## Known dependency note
py-plumed provides the Python bindings that allow calling PLUMED
directly from Python — use this instead of subprocess calls where
possible for cleaner output handling

## Current status (updated 2026-02-25)

### Completed
- [x] Miniforge3 installed at `/home/jakob/miniforge3/`
- [x] Conda env `plumed21-6` created with all dependencies
- [x] Tutorial repo cloned; data, work, outputs, scripts directories set up
- [x] DIMENSIONALITY section: PCA on BHP protein trajectory (1071 frames)
  - outputs/pca_projections.csv — PC1/PC2 per frame + secondary structure
  - outputs/pca_scatter.png — PC1/PC2 scatter, coloured by alpha/beta content
- [x] PATHS section: PATH CVs on alanine dipeptide C7ax→C7eq transition
  - outputs/path_cvs.csv — frame, phi, psi, s, z for 546 frames
  - outputs/path_cvs_timeseries.png — S and Z vs frame number
  - outputs/path_cvs_ramachandran.png — Ramachandran plot coloured by S

### Installed versions
- PLUMED: 2.7.0 (build h3fd9d12_100 from plumed/label/masterclass-mpi channel)
- py-plumed: matches PLUMED 2.7.0
- Python: 3.10
- mdtraj: 1.10.0
- MDAnalysis: 2.9.0
- numpy: 2.2.6
- pandas: 2.3.3
- matplotlib: 3.9.1
- ase: 3.27.0

### Critical notes for future sessions
- MUST use PLUMED 2.7.0 — the tutorial actions (COLLECT_FRAMES, PCA,
  PROJECT_ALL_ANALYSIS_DATA, OUTPUT_ANALYSIS_DATA_TO_COLVAR) do NOT exist
  in PLUMED 2.8+ (API was completely rewritten).
- Install command: `mamba install --channel-priority flexible
  -c plumed/label/masterclass-mpi -c conda-forge "plumed=2.7.0=h3fd9d12_100"`
- The work/ solution .dat files use OUTDATED syntax (DUMPVECTOR, ARG=cc).
  The CORRECT syntax is in the notebooks — use notebooks as ground truth.
- Correct PCA syntax: `PCA USE_OUTPUT_DATA_FROM=cc METRIC=OPTIMAL NLOW_DIM=2`
  then `PROJECT_ALL_ANALYSIS_DATA USE_OUTPUT_DATA_FROM=cc PROJECTION=pca`
  then `OUTPUT_ANALYSIS_DATA_TO_COLVAR USE_OUTPUT_DATA_FROM=dat ARG=dat.* FILE=pca_data`
- OMPI warning about librdmacm.so.1 is benign (no InfiniBand hardware); suppress
  with env var OMPI_MCA_btl_base_warn_component_unused=0

- [x] MDS section: classical MDS on 30 Ramachandran angles (residues 2-16), 500 FPS landmarks
  - outputs/mds_projections.csv — MDS1/MDS2 + secondary structure (1071 frames)
  - outputs/mds_scatter.png — MDS scatter coloured by secondary structure
- [x] Sketch-map section: non-linear embedding with sigmoid-transformed distances
  - outputs/sketchmap_projections.csv — SMAP1/SMAP2 + secondary structure (1071 frames)
  - outputs/sketchmap_scatter.png — sketch-map scatter coloured by secondary structure
  - outputs/dimred_comparison.png — side-by-side PCA vs MDS vs sketch-map

- [x] INDISTINGUISHABILITY section: LJ solid/liquid interface, 5 simplemd runs
  - outputs/indist_order_params_histograms.png — distributions of coord/FCCUBIC/sigmoid-FCCUBIC
  - outputs/indist_solid_liquid_calibration.png — convergence of phi_s / phi_l
  - outputs/indist_solid_liquid_means.csv — calibrated per-atom means
  - outputs/indist_solid_atom_count.png — n_solid(t) tracked three ways
  - outputs/indist_solid_atom_count.csv — time series data
  - outputs/indist_{coord,cub,fcub}_histogram.csv — histogram data

### GROMACS-dependent steps (stubs written, ready to implement)
Scripts exist with clear TODOs and `raise NotImplementedError` guards:
- scripts/06_rmsd_md.py     — RMSD distances from C7ax/C7eq at 300 K & 1000 K
- scripts/07_pcavars_md.py  — PCAVARS CV (1-vector and 2-vector variants)
- scripts/08_isocommittor.py — Isocommittor analysis (5000 trajectories × 10M steps)

To enable these, install GROMACS into the conda env:
    mamba install --channel-priority flexible \
        -c plumed/label/masterclass-mpi -c conda-forge \
        gromacs

Then remove the `raise NotImplementedError(...)` line at the top of each script
and run them. The isocommittor (08) is expensive — run it in a tmux session.
