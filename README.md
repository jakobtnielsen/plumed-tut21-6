# PLUMED Masterclass 21.6 — Dimensionality Reduction Pipeline

Reproducible Python pipeline for the structural biophysics benchmarking suite,
based on [PLUMED Masterclass 21.6](https://github.com/plumed/masterclass-21-6).

Covers three techniques applied to MD trajectory analysis:
1. **Dimensionality reduction** — PCA, classical MDS, sketch-map
2. **Path collective variables** — progress (S) and distance (Z) along a conformational transition
3. **Indistinguishable particles** — order parameters for solid/liquid classification in a Lennard-Jones system

---

## Environment setup

```bash
# Install miniforge (if not already installed)
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3

# Create the conda environment
# PLUMED 2.7.0 is required — the analysis actions used here were removed in 2.8+
~/miniforge3/bin/mamba create -n plumed21-6 python=3.10 -y
~/miniforge3/bin/mamba install -n plumed21-6 --channel-priority flexible \
    -c plumed/label/masterclass-mpi -c conda-forge \
    "plumed=2.7.0=h3fd9d12_100" -y
~/miniforge3/bin/mamba install -n plumed21-6 -c conda-forge \
    py-plumed numpy pandas matplotlib notebook mdtraj mdanalysis ase -y

# Verify
~/miniforge3/envs/plumed21-6/bin/plumed info --version   # should print 2.7
```

## Get the large trajectory file

`data/traj.pdb` (21 MB) is excluded from this repo. Download it from the upstream tutorial:

```bash
wget -P data/ https://raw.githubusercontent.com/plumed/masterclass-21-6/master/data/traj.pdb
```

Or clone the full upstream repo and copy:

```bash
git clone https://github.com/plumed/masterclass-21-6 /tmp/mc21-6
cp /tmp/mc21-6/data/traj.pdb data/
```

---

## Running the pipeline

All scripts are in `scripts/` and write outputs to `outputs/`.

```bash
ENV=/home/jakob/miniforge3/envs/plumed21-6/bin/python
OMPI_MCA_btl_base_warn_component_unused=0

# 1. PCA on BHP protein heavy-atom positions
$ENV scripts/01_pca.py

# 2. Path CVs (S and Z) on alanine dipeptide C7ax→C7eq transition
$ENV scripts/02_path_cvs.py

# 3. Classical MDS on Ramachandran angles
$ENV scripts/03_mds.py

# 4. Sketch-map on Ramachandran angles
$ENV scripts/04_sketchmap.py

# 5. Solid/liquid order parameters for Lennard-Jones interface
$ENV scripts/05_indistinguishability.py
```

Scripts 06–08 require GROMACS (`gmx_mpi`) — see **GROMACS steps** below.

---

## Outputs

| File | Description |
|---|---|
| `outputs/pca_projections.csv` | PC1/PC2 per frame + secondary structure content |
| `outputs/pca_scatter.png` | PC1/PC2 scatter coloured by α/β content |
| `outputs/mds_projections.csv` | MDS1/MDS2 per frame + secondary structure |
| `outputs/mds_scatter.png` | MDS scatter coloured by secondary structure |
| `outputs/sketchmap_projections.csv` | SMAP1/SMAP2 per frame + secondary structure |
| `outputs/sketchmap_scatter.png` | Sketch-map scatter |
| `outputs/dimred_comparison.png` | PCA vs MDS vs sketch-map side-by-side |
| `outputs/path_cvs.csv` | frame, φ, ψ, S, Z for alanine dipeptide transition |
| `outputs/path_cvs_timeseries.png` | S and Z vs frame number |
| `outputs/path_cvs_ramachandran.png` | Ramachandran plot coloured by S |
| `outputs/indist_order_params_histograms.png` | Distributions of coord/FCCUBIC/sigmoid-FCCUBIC |
| `outputs/indist_solid_liquid_calibration.png` | Convergence of φ_s and φ_l |
| `outputs/indist_solid_liquid_means.csv` | Calibrated per-atom means |
| `outputs/indist_solid_atom_count.png` | n_solid(t) tracked by three order parameters |
| `outputs/indist_solid_atom_count.csv` | n_solid time series data |

---

## GROMACS steps (not yet implemented)

Scripts `06_rmsd_md.py`, `07_pcavars_md.py`, `08_isocommittor.py` are stubs that
require GROMACS. To enable them:

```bash
~/miniforge3/bin/mamba install --channel-priority flexible \
    -c plumed/label/masterclass-mpi -c conda-forge \
    gromacs
```

Then remove the `raise NotImplementedError(...)` line from each script.

---

## Question bank

`QUESTIONS.md` contains 50 questions in three tiers:
- **Part A** — original tutorial tasks (rephrased)
- **Part B** — deep analysis questions that require examining the CSV outputs
- **Part C** — advanced researcher questions (implement PLUMED-equivalent analysis from scratch in Python, no PLUMED knowledge needed)

---

## Key technical notes

- **PLUMED 2.7.0 is required.** The `COLLECT_FRAMES`, `PCA`, `PROJECT_ALL_ANALYSIS_DATA`, and `OUTPUT_ANALYSIS_DATA_TO_COLVAR` actions do not exist in PLUMED 2.8+.
- The solution `.dat` files in `work/` use outdated syntax. The Jupyter notebooks in the upstream repo are the correct reference.
- Suppress the benign MPI/InfiniBand warning with `OMPI_MCA_btl_base_warn_component_unused=0`.

---

## References

- Tutorial: [plumed/masterclass-21-6](https://github.com/plumed/masterclass-21-6)
- Sketch-map: Ceriotti et al., PNAS 2011, doi:10.1073/pnas.1108486108
- PATH CVs: Branduardi et al., J. Chem. Phys. 2007, doi:10.1063/1.2432340
- PLUMED: Tribello et al., Comput. Phys. Commun. 2014, doi:10.1016/j.cpc.2013.09.018
