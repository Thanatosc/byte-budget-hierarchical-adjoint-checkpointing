# Reproduction guide

Run from the repository root with `python -B`. Windows physical workers pin
four physical P-cores and verify OpenMP worker affinity. Planner-only examples
do not require a native helper.

## Static matrices

`python -B run_benchmark_v2.py` generates the primary 2e-5 matrix in a fresh
directory. It prepares reference targets, independently calibrates candidate
H slots, and writes five cyclic blocks across seven methods.
`python -B run_benchmark_accuracy_v2.py` generates the distinct 1e-5 arm.
It uses independent names and profiles rather than replacing primary records.
Both require the supplied Overthrust input and, for
the Marmousi case, `inputs/MarmousiVP_3d.raw` obtained from the source repository.

## Controlled FWI

`python -B interior_fwi_v3.py` creates the independent lossless protocol,
directional-derivative checks, masks, preconditioner, and 40-step recovery test.
The physical-interior error-reduction gate is >=10%, with objective <=0.5.
`python -B run_formal_fwi_v3.py` first reuses/preserves the precheck and assets,
then runs full, cached H, Byte cost1, and retained methods in three cyclic
blocks. Completed JSON workers are reused; interrupted files are preserved.
Formal compression tolerance and gradient threshold are both 1e-5, but only
three model states per compressed worker undergo post-optimization audits.
Model-recovery and sampled-gradient criteria are reported separately.

## Output and interpretation

`results/` contains protocols and complete JSON worker records; `data/`
contains targets, velocity arrays, masks, and accepted parameter trajectories.
`logs/` retains stdout/stderr, including interrupted outputs. Data objectives
are normalized by each worker's initial value; model errors use explicit
physical, active, and global masks. Relative final-model Linf is maximum
absolute model difference divided by maximum absolute full-reference velocity.
Capacity refers to active encoded checkpoint streams; temporary candidate,
decoded pair, replay ring, planner, and full-reference allocations are separate.

Calibration profiles stay frozen. Initial/middle/final profile observations
quantify drift and do not retune. Raw timing pairs with failed audit quality
must be described as convergence timings, not qualified acceleration.
For plotting and complete archived analyses use the companion dataset package.

## Archived evidence

The version 1.1.0 dataset is available at https://doi.org/10.5281/zenodo.24749228. Extract
its `dataset/` directory beside the software directory and run
`python dataset/analysis/verify_dataset.py`. The verification checks file hashes,
static quality counts and final FWI residual arrays without rerunning a solver.
The included Overthrust input has the same hash in both archives.
