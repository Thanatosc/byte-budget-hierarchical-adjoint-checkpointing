# Byte-budget hierarchical adjoint checkpointing

Version 1.1.0. Python software and reproduction examples for compressed
three-dimensional acoustic adjoint checkpointing and controlled full-waveform
inversion. Repository: https://github.com/Thanatosc/byte-budget-hierarchical-adjoint-checkpointing
Software DOI: https://doi.org/10.5281/zenodo.24749227
Companion dataset: https://doi.org/10.5281/zenodo.24749228.

The main method is Byte-HRevolve-Cost: one independent measured profile, G=64,
a versioned one-slot decoded cache shared with H-Revolve, and actual-byte
refusal with local continuation. The budget limits active compressed streams,
not total process memory. The planner minimizes modeled cost within the stated
integer-bucket nested-tree model. Runtime outputs record capacity, timing and
gradient quality separately. Performance depends on horizon, budget and the
calibrated byte/cost profile; the numerical examples check application accuracy
against a lossless reference.

## Installation and computing requirements

Tested experiment platform: native Windows x64, CPython 3.13, Intel
i7-13700HX, MSYS2 UCRT64 GCC/OpenMP. Install Python dependencies in a fresh
virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Ensure the MSYS2 `ucrt64/bin` directory containing gcc, g++, and libgomp is
on PATH. Pinned dependencies are listed in `requirements.txt`; observed package
versions are recorded in `environment_lock.txt`. The planner and numerical smoke
checks passed in a fresh CPython virtual environment on the tested Windows/MSYS2
host. The planner example is platform independent; the physical driver and native
affinity checks are Windows-specific.

Build the small affinity helper from this directory:

```powershell
New-Item -ItemType Directory -Force cache | Out-Null
g++ -O2 -shared -fopenmp src/omp_affinity_probe.cpp -o cache/omp_affinity_probe.dll
python -B examples/planner_example.py
python -B tests/check_planner.py
python -B tests/check_numerical.py
```

Compile the helper locally using the command above. Generated DLLs and the
`cache/` directory are ignored by Git and excluded from the software archive.

The planner example is small. The numerical smoke uses a 16x16x12 float64
grid and 64 steps. Formal FWI uses 51x51x18, eight shots, and 40 accepted
iterations; a full trajectory and post-optimization audits require additional
memory. Static 1024-step and large Marmousi references are memory-gated.
Allow several GiB of free memory for large experiments. Runtime snapshots
record available memory and allocations for each run.

## Reproduction

See `USER_GUIDE.md` for independent commands and output schemas. The included
Overthrust crop permits the controlled FWI protocol. Marmousi3D must be
obtained separately. Every experiment writes new files with exclusive creation;
reuse completed results or start in a fresh working copy. Choose a separate
output directory to preserve earlier results. Costs, planning, first JIT, failed
work, solver time, capacity, and gradient quality are reported separately.

## License and citation

Author source is licensed under MIT; see `LICENSE`. Third-party code and model
attribution are listed in `THIRD_PARTY_NOTICES.md`. Cite the software using
`CITATION.cff` and the version DOI when available.
