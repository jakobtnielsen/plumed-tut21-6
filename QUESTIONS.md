# Question Bank — PLUMED Masterclass 21.6

Three tiers: original tutorial tasks (rephrased), deep analysis questions
(require examining the outputs we produced), and advanced researcher questions
(require implementing PLUMED-equivalent analysis from scratch in Python/numpy).

---

## Part A — Original Tutorial Questions (Rephrased)

### A1. Running PLUMED from Python (INSTRUCTIONS1.md)

1. The example script computes φ on residue 2 as a function of simulation
   step.  Extend it to compute both φ and ψ for residue 2 simultaneously
   and produce a Ramachandran scatter plot (φ on x-axis, ψ on y-axis).

2. Using py-plumed, compute all backbone torsion angles for every residue
   in BHP.  Generate a chemiscope-compatible JSON.gz file where each
   trajectory frame is a structure and each torsion angle is a scalar
   property.  What is the minimum number of torsion angles whose
   chemiscope plot shows visible clustering?

### A2. Dimensionality Reduction (DIMENSIONALITY.md)

3. Fill in and run the `COLLECT_FRAMES` / `OUTPUT_ANALYSIS_DATA_TO_COLVAR`
   input to store all 30 backbone dihedral angles.  How does the
   resulting file differ from the PCA output file in structure?

4. Run PCA on the BHP trajectory using PLUMED.  Colour the PC1/PC2 scatter
   plot first by alpha-helical content, then by anti-parallel beta content.
   Do the two secondary-structure properties separate cleanly in PC space?

5. Run classical MDS using Ramachandran angles as input.  Compare the
   cluster structure of the MDS map to the PCA map.  Are the same
   conformational families visible in both?

6. Run sketch-map on the same Ramachandran angle data.  Compare the
   separation between clusters in the PCA, MDS, and sketch-map
   embeddings.  Which method produces the sharpest cluster boundaries?

### A3. Path Collective Variables (PATHS.md)

7. Compute φ and ψ for all frames in `alanine-transformation.pdb` and
   plot both torsions vs frame number.  At what frame does the protein
   pass through the transition state (where neither φ nor ψ has settled
   into its final value)?

8. Compute the RMSD distance from the C7ax and C7eq reference structures
   for every frame in `alanine-transformation.pdb`.  Plot the two RMSD
   values against each other.  Why do some frames lie far from both
   references simultaneously?

9. Implement the PCAVARS coordinate: project each frame in
   `alanine-transformation.pdb` onto the vector connecting C7eq to C7ax
   in (φ, ψ) space.  What value of the projection corresponds to the
   transition state?

10. Compute PATH CVs (S and Z) for `alanine-transformation.pdb`.  Verify
    that S increases monotonically from 1 to N and that Z stays near zero.
    What does a large Z value mean physically?

### A4. Indistinguishable Particles (INDISTINGUISHABILITY.md)

11. Run `plumed simplemd` on `interface.xyz` and use `DUMPMULTICOLVAR` to
    produce per-atom FCCUBIC values.  Parse the output and histogram the
    per-atom values for solid-like vs liquid-like regions.  Which order
    parameter (coordination number, FCCUBIC, sigmoid-FCCUBIC) most clearly
    separates the two phases?

12. Run the calibration simulations on `solid.xyz` and `liquid.xyz`.
    Produce a convergence plot showing the running average of each order
    parameter over time.  How many steps are needed before the running
    average stabilises to within 1% of its final value?

13. Using the calibrated φ_s and φ_l values, track n_solid(t) in the
    interface simulation using all three order parameters.  Which estimator
    is least noisy?  Explain the connection between discriminator quality
    and noise in n_solid(t).

---

## Part B — Deep Analysis Questions
### (Require examining outputs in outputs/)

### B1. PCA outputs (`pca_projections.csv`)

14. **Variance explained.**  The PLUMED PCA output does not report
    eigenvalues directly.  Estimate the relative importance of PC1 vs PC2
    by comparing the spread (variance) of the projections:
    `Var(PC1) / (Var(PC1) + Var(PC2))`.  What fraction of sampled
    variance does PC1 alone capture?

15. **Free energy estimate.**  The 2D PC projection is proportional to
    a probability density.  Estimate the free energy surface as
    F(PC1, PC2) = −kT ln P(PC1, PC2) using a 2D kernel density
    estimate (kBT = 1 in simulation units).  How many distinct free
    energy basins are visible?  What is the approximate barrier height
    in kT units between the two most populated basins?

16. **Secondary structure correlation.**  Compute the Pearson correlation
    coefficient between PC1 and alpha-helical RMSD, and between PC2 and
    alpha-helical RMSD.  Which PC encodes the helix-forming motion?
    Does either PC correlate significantly with beta-sheet content?

17. **Trajectory time structure.**  Colour the PC1/PC2 scatter plot by
    frame number (time).  Does the trajectory show diffusive exploration
    of the PC space, or does it oscillate between a small number of
    visited regions?  What would this imply about the sampling quality?

### B2. MDS outputs (`mds_projections.csv`)

18. **MDS vs PCA topology.**  Overlay the PCA and MDS projections by
    normalising both to zero mean and unit variance.  Do the same
    conformational clusters appear at similar relative positions?
    If not, what does this tell you about the non-linearity of the
    conformational landscape?

19. **Landmark coverage.**  MDS used 500 FPS landmarks from ~1071 frames.
    What fraction of frames are landmarks?  Reduce NLANDMARKS to 50
    and re-run.  How much do the projections change?  What is the
    minimum number of landmarks that gives a stable embedding?

20. **Distance preservation.**  For a random sample of 50 frame pairs,
    compute the Euclidean distance in the original 30-dimensional
    dihedral space and the distance in the MDS 2D space.  Plot one
    against the other (Shepard diagram).  Is MDS preserving short
    distances, long distances, or both equally?

### B3. Sketch-map outputs (`sketchmap_projections.csv`)

21. **Non-linearity gain.**  Compare the Shepard diagram for sketch-map
    (question B2.20 method) to the one for MDS.  The sketch-map sigmoid
    deliberately down-weights very short and very long distances.  Which
    range of distances is best preserved?  Does this match the physical
    length scale of conformational transitions?

22. **Cluster sharpness.**  Apply k-means clustering (k=3) to the 2D
    embeddings from PCA, MDS, and sketch-map.  Compute the
    Davies–Bouldin index for each.  Which method produces the most
    compact and well-separated clusters?

23. **Sensitivity to sigmoid parameters.**  The sketch-map uses
    R_0=6 (rad) as the characteristic distance scale.  Given the
    distribution of pairwise Ramachandran distances from your 30-D
    dihedral data, is R_0=6 reasonable?  What fraction of pairwise
    distances are smaller than R_0?  Larger?

### B4. PATH CV outputs (`path_cvs.csv`)

24. **Reaction coordinate quality.**  Plot Z vs S for the
    `alanine-transformation.pdb` trajectory.  An ideal reaction
    coordinate would have Z ≈ 0 throughout.  At which value of S
    does Z reach its maximum?  What does this tell you about the
    geometry of the transition near the saddle point?

25. **Lambda sensitivity.**  The PATH CV uses LAMBDA=15100.  Lambda
    controls the width of the Gaussian weights: λ ≈ 1 / (2 σ²) where
    σ is the expected frame-to-frame RMSD along the path.
    From the inter-frame RMSDs in `alanine-path.pdb`, estimate the
    appropriate λ from first principles.  Compare to 15100.

26. **Path completeness.**  S ranges from ~1 to ~21 for 21 path nodes.
    Plot dS/dt (finite difference of S vs frame number).  Are there
    frames where dS/dt ≈ 0 (the system is stalled at a particular node)?
    What does this indicate about the reference path density?

### B5. Indistinguishability outputs (`indist_solid_atom_count.csv`)

27. **Noise analysis.**  Compute the standard deviation of n_solid(t)
    for each of the three estimators (coord, cub, sigmoid-cub) after
    the system has equilibrated.  By what factor does the sigmoid-cub
    estimator reduce the noise relative to the raw coordination number
    estimator?  Is this consistent with the width of the bimodal peaks
    in `indist_cub_histogram.csv`?

28. **Surface excess.**  The formula n_s = (Φ − φ_l N) / (φ_s − φ_l)
    assumes zero surface excess.  Estimate the magnitude of this
    assumption's error: run two independent interface simulations and
    compare their n_solid(t) trajectories.  Does the mean n_solid agree
    between runs?  Does the variance?

29. **Gibbs dividing surface.**  The n_solid estimate gives the total
    number of solid atoms but not their spatial distribution.  Using the
    per-atom sigmoid-FCCUBIC values from Run 1, compute the density
    profile of the solid-order parameter along the z-axis of the
    simulation box.  At what z position does the interface occur?
    How sharp is it (in units of the LJ length scale)?

---

## Part C — Advanced Researcher Questions
### (For someone who knows biophysics / data analysis but not PLUMED)
### (Answerable with Python, numpy, sklearn, MDAnalysis, or mdtraj)

---

### C1. Conformational Analysis of a Protein Trajectory

> *Context: You are given the file `data/traj.pdb`, a 1072-frame MD
> trajectory of a small protein.  You have no access to PLUMED.*

30. **Implement PCA from scratch on the trajectory.**
    Load `traj.pdb` with MDAnalysis or MDTraj.  Extract the 3N Cartesian
    coordinates of all non-hydrogen atoms after RMSD alignment of each
    frame to the first frame.  Compute the covariance matrix and
    diagonalise it.  Project all frames onto the top 2 eigenvectors.
    Compare your result to `outputs/pca_projections.csv`.
    *What difference do you expect, and why might results differ from
    PLUMED's METRIC=OPTIMAL which uses the Kabsch optimal alignment?*

31. **How many degrees of freedom matter?**
    Plot the fraction of variance explained by the top k principal
    components for k = 1, …, 20.  At what k does the cumulative
    explained variance reach 80%?  90%?  Compare this to the
    intrinsic dimensionality of the dihedral angle space.

32. **Implement MDS on Ramachandran angles.**
    Extract all φ/ψ pairs for residues 2–16 using MDAnalysis or MDTraj.
    Compute the pairwise Euclidean distance matrix in 30-D dihedral
    space.  Apply `sklearn.manifold.MDS` with n_components=2.  Compare
    your cluster structure to `outputs/mds_projections.csv`.
    *Why is the overall scale and orientation likely to differ?*

33. **Implement t-SNE and UMAP on the same dihedral data.**
    Apply `sklearn.manifold.TSNE` and `umap.UMAP` to the 30-D dihedral
    matrix.  Compare cluster sharpness to MDS and sketch-map.
    The sketch-map sigmoid with R_0=6 rad emphasises distances in a
    specific range — what range does t-SNE emphasise (think about the
    perplexity parameter)?

34. **Quantify the quality of each 2D embedding.**
    For each method (PCA, MDS, sketch-map, t-SNE), compute the
    *trustworthiness* score from `sklearn.manifold` using k=10 nearest
    neighbours.  Which method best preserves local neighbourhood
    structure?  Which preserves global structure?

35. **Estimate the free energy surface.**
    Using your PCA projection, estimate F(PC1, PC2) = −kT ln P(PC1, PC2)
    via 2D kernel density estimation (`scipy.stats.gaussian_kde`).
    Identify the free energy basins and estimate the barriers between
    them.  What secondary structure does each basin correspond to
    (cross-reference with `alpha_rmsd` column in `pca_projections.csv`)?

36. **Cluster the trajectory and identify representative structures.**
    Apply k-means (k = 3 to 6) to the PCA 2D projection.  For each
    cluster, identify the frame closest to the cluster centroid as the
    representative structure.  Report the alpha-helical RMSD for each
    representative.  Do the clusters correspond to distinct secondary
    structure types?

---

### C2. Path Collective Variables — Reaction Coordinate Analysis

> *Context: You are given `data/alanine-transformation.pdb` (546 frames
> of the C7ax→C7eq transition) and `data/alanine-path.pdb` (21 reference
> frames).  You have never heard of PATH CVs.*

37. **Identify the transition state from φ/ψ dynamics.**
    Extract φ (atoms 5,7,9,15) and ψ (atoms 7,9,15,17) for all 546
    frames using py-plumed or MDAnalysis.  The C7ax state is at
    (φ ≈ +70°, ψ ≈ −60°) and C7eq at (φ ≈ −80°, ψ ≈ +160°).
    Identify the frame at which the system crosses the transition state
    (half-way between the two basins).  What is special about this frame?

38. **Implement a discrete path variable.**
    For each of the 546 frames, compute the RMSD to each of the 21
    reference frames in `alanine-path.pdb`.  The discrete path index
    is the reference frame with the smallest RMSD.  Plot this discrete
    index vs frame number.  How does it compare to the continuous S
    variable in `outputs/path_cvs.csv`?

39. **Implement the S and Z PATH CVs from scratch.**
    Given RMSD distances d_i from each frame to reference node i
    (i = 1…N), the continuous S and Z variables are:
    ```
    S = sum(i * exp(-λ * d_i²)) / sum(exp(-λ * d_i²))
    Z = -(1/λ) * log(sum(exp(-λ * d_i²)))
    ```
    Implement these in numpy using λ = 15100 and all-heavy-atom RMSD.
    Reproduce the curves in `outputs/path_cvs.csv`.

40. **Is S a better reaction coordinate than φ alone?**
    Plot the histogram of φ for frames with S < 5 (C7ax region) vs
    frames with S > 16 (C7eq region) vs frames in between.
    Do the same for S itself (trivially perfect separation by construction)
    and for RMSD-from-C7eq.  Compute the overlap coefficient between
    the C7ax-region and C7eq-region distributions for each coordinate.
    Which CV achieves the best state separation?

41. **Effect of path node density.**
    Subsample the 21-node path to 5 evenly-spaced nodes and recompute S.
    How much does the S(t) curve change?  What does this tell you about
    the necessary resolution of the reference path?

---

### C3. Solid/Liquid Classification — Order Parameter Design

> *Context: You are given per-atom FCCUBIC values for a 5184-atom
> Lennard-Jones slab (from `work/indist_first_run/cub.xyz`) and
> histogram data in `outputs/indist_*.csv`.  You do not know what
> FCCUBIC is, only that it is a number between −1 and +1 per atom.*

42. **Find the optimal hard threshold.**
    The cub histogram (`indist_cub_histogram.csv`) is bimodal.  Fit two
    Gaussians to the distribution (solid peak and liquid peak) using
    `scipy.optimize.curve_fit`.  Find the optimal classification
    threshold that minimises the total misclassification rate assuming
    equal class priors.  How does n_solid estimated by this threshold
    compare to the calibration-based estimate in
    `indist_solid_atom_count.csv`?

43. **Compare hard-threshold vs soft-counting.**
    Hard threshold: n_solid = number of atoms with cub > threshold.
    Soft counting: n_solid = (Φ − φ_l N) / (φ_s − φ_l) (our method).
    Implement both and compare their noise over time.  Analytically,
    why should the soft-counting method be less noisy?
    (Hint: consider what happens when an atom fluctuates near the threshold.)

44. **Design your own order parameter.**
    Given the per-atom local environment data (coordination number +
    FCCUBIC), train a logistic regression classifier on the pure solid
    and pure liquid calibration data to predict solid/liquid label.
    Use the classifier's predicted probability as a continuous order
    parameter.  Does it outperform sigmoid-FCCUBIC?  What features did
    it weight most heavily?

45. **Spatial profile of the interface.**
    From `work/indist_first_run/cub.xyz`, extract atom z-coordinates and
    their FCCUBIC values.  Bin atoms by z-position and compute the mean
    FCCUBIC per bin.  Fit a sigmoid (tanh) profile to find the interface
    position and width.  How does interface width compare to the atomic
    radius (~0.5 in reduced units)?  Is this a sharp or diffuse interface?

46. **Order parameter transferability.**
    The threshold calibrated on a 10000-step run (`indist_solid_liquid_means.csv`)
    used φ_s ≈ 0.968 and φ_l ≈ 0.010 for sigmoid-FCCUBIC.
    Re-run the calibration with only 1000 steps.  How much do φ_s and
    φ_l change?  What is the fractional error in n_solid that results
    from using under-converged calibration constants?

---

### C4. Comparative and Cross-Cutting Questions

47. **Which method would you use for a new protein system?**
    You have a 10 μs trajectory of a 100-residue protein with unknown
    folding intermediates.  Rank PCA, MDS, and sketch-map by:
    (a) computational cost as a function of N_frames,
    (b) sensitivity to poor sampling (sparse trajectories),
    (c) ability to discover non-linear structure.
    Justify each ranking quantitatively where possible.

48. **The landmark bottleneck.**
    MDS and sketch-map both used 500 FPS landmarks from 1071 frames.
    If you had 100,000 frames (a realistic MD dataset), what would
    change?  Estimate the memory and time cost of the 500×500
    landmark distance matrix vs the 100,000×100,000 full matrix.
    At what N_frames does FPS+out-of-sample projection become
    necessary rather than optional?

49. **Periodic boundary conditions and torsion angles.**
    The MDS Euclidean distance in dihedral space ignores periodicity.
    Two frames with φ = −179° and φ = +179° have a Euclidean distance
    of 358° but a true circular distance of 2°.  Implement a geodesic
    (circular) distance on the torus and recompute the MDS.  How
    different is the resulting embedding?  For which proteins would
    this correction matter most?

50. **Dimensionality reduction as a CV selection tool.**
    The tutorial argues that low-dimensional projections can guide
    the choice of CVs for enhanced sampling.  Given the 2D sketch-map
    projection in `sketchmap_projections.csv`, suppose you want to
    define a PLUMED CV that drives transitions between the two most
    populated clusters.  What functional form would you choose?
    Write pseudocode for a custom PLUMED action that implements it.

---

*Questions A1–A13 are suitable for masterclass participants following
the tutorial step by step.  Questions B14–B29 are suitable for a
journal-club or post-tutorial session reviewing the numerical outputs.
Questions C30–C50 are designed for experienced researchers being
introduced to PLUMED-style analysis for the first time — they require
equivalent mathematical work but can be done purely in Python without
PLUMED knowledge.*
