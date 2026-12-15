# lbm-cfd

**Lattice Boltzmann CFD on CUDA — a D2Q9 solver built reference-first, ported to the GPU bit-exactly, and validated against the classics of the field.**

![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Precision](https://img.shields.io/badge/fp64-bit--identical_GPU%2FCPU-blue)
![Performance](https://img.shields.io/badge/Tesla_V100-9.25_GLUPS_fp32-orange)
![License](https://img.shields.io/badge/license-MIT-green)

![Karman vortex street](docs/figures/vortex_vorticity.gif)

*Karman vortex street behind a circular cylinder at Re = 100: normalized vorticity, D2Q9 BGK on a 1200 x 640 lattice, simulated on a Tesla V100.*

## Highlights

| | |
|---|---|
| **Bit-identity contract** | the CUDA binary (fp64, `-fmad=false`) reproduces the NumPy reference solver exactly — max abs diff **0.0** across 7 test cases, open boundaries included |
| **Ghia 1982 benchmark** | lid-driven cavity at Re 100/400/1000: centerline profiles within **0.9%** of the canonical tables (tolerance 3%) |
| **Strouhal validation** | cylinder at Re = 100: **St = 0.172** vs 0.165 unbounded reference (Fey et al. 1998), grid-consistent at D = 16 and D = 40 |
| **Verified order of convergence** | second order in the bulk (Taylor-Green p = 2.00) and on straight walls (Poiseuille p = 2.00), with the cavity's observed p ~ 1 traced to the benchmark's corner singularity by six controlled series — see the [verification report](docs/verification.md) |
| **Performance** | **9.25 GLUPS** fp32 / 3.13 GLUPS fp64 on a Tesla V100, both at their byte-model rooflines closed quantitatively with Nsight Compute — see the [performance report](docs/performance.md) |
| **Power study** | measured knee at 150 W (fp64) / 200 W (fp32): the factory 250 W limit buys nothing for this memory-bound workload; energy optimum 18.9 J per Gcell-update |
| **One source, two builds** | `solver.cu` compiles with nvcc (GPU) and g++ (serial CPU) from the same cell functions, so the port logic is verifiable without a GPU |
| **Found a 1982 misprint** | the solver independently confirms the documented outlier in Ghia's Table II (Re 400, x = 0.9063) |

## Table of contents

- [Physics and numerics](#physics-and-numerics)
- [Validation](#validation)
  - [Analytic tests](#analytic-tests)
  - [Lid-driven cavity vs Ghia et al. 1982](#lid-driven-cavity-vs-ghia-et-al-1982)
  - [Cylinder vortex street](#cylinder-vortex-street)
- [Bit-identity contract](#bit-identity-contract)
- [Performance](#performance)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)
- [References](#references)
- [License](#license)

## Physics and numerics

D2Q9 lattice, BGK (single relaxation time) collision, lattice units with
cs² = 1/3 and ν = cs²(τ − ½). Walls are half-way bounce-back (fused into streaming) with the
no-slip plane at half-link; moving walls use the Ladd momentum correction;
body forces use the Guo (2002) forcing scheme; open domains use a Zou/He
velocity inlet and a first-order outflow. Everything is fp64.

The project is built reference-first: `lbm_ref.py` (NumPy) is the ground
truth, `solver.cu` is its line-by-line CUDA port, and every physics
feature lands in both simultaneously so the equality contract never
breaks.

## Validation

### Analytic tests

| Test | Checks | Error |
|---|---|---|
| Uniform equilibrium | streaming + collision consistency | exact 0 |
| Taylor-Green vortex decay | effective viscosity of the scheme | 0.025% |
| Poiseuille (body-force driven) | Guo forcing + wall placement | 0.033% |
| Couette (moving wall) | Ladd correction | ~1e-12 (exact) |

Mass is conserved to < 1e-12 relative over 20,000 steps.

### Lid-driven cavity vs Ghia et al. 1982

![Cavity centerline profiles](docs/figures/cavity_profiles.png)

*Centerline velocity profiles (lines) vs the Ghia, Ghia, Shin (1982)
tables (circles) at Re = 100, 400, 1000.*

| Case | Grid | u-profile max/rms | v-profile max/rms |
|---|---|---|---|
| Re 100 | 128² | 0.0052 / 0.0025 | 0.0059 / 0.0030 |
| Re 400 | 128² | 0.0082 / 0.0036 | 0.0073 / 0.0049 |
| Re 1000 | 256² | 0.0055 / 0.0028 | 0.0091 / 0.0045 |

Velocities normalized by the lid speed; all cases pass the 3% / 1.5%
(max/rms) acceptance with a wide margin. The known misprint in the
original Table II (Re 400, x = 0.9063, v = −0.23827) is excluded from the
metrics; this solver gives −0.377 there, exactly on the trend of the
neighboring points.

### Cylinder vortex street

![Strouhal analysis](docs/figures/strouhal.png)

*Wake transverse velocity at x = xc + 3D and its spectrum: a clean
single-peak shedding signal.*

Flow past a circular cylinder at Re = 100 in an open domain (Zou/He
inlet, outflow, periodic in y, height 16 D):

| Run | St | vs unbounded 0.1648 |
|---|---|---|
| D = 16, 480 x 256 (CPU build) | 0.1710 | +3.8% |
| D = 40, 1200 x 640 (V100) | 0.1721 | +4.5% |

The two resolutions agree to 0.6%; the systematic +4–5% offset against
the unbounded-flow correlation is the documented bias of the finite
periodic channel, the staircase cylinder and Ma = 0.17.

## Bit-identity contract

The same discipline that worked in
[leman-tsunami](https://github.com/maltsev-andrey/leman-tsunami): the GPU
build must equal the Python reference bit-for-bit, so numerical
differences can never masquerade as physics. Ingredients:

- fp64 everywhere, `-fmad=false` on the GPU, `-ffp-contract=off` on the
  CPU build
- fixed accumulation order in all macroscopic sums
- every expression ported with the same parse tree as its NumPy line
- no atomics, no reductions inside the time step

`compare_vs_ref.py` verifies 7 cases (equilibrium, Taylor-Green,
Poiseuille, Couette, cavity, open channel, cylinder) and reports
`max|diff| = 0.000e+00` for each — first on the serial C++ build of the
same source, then on the V100.

## Performance

| Implementation | Hardware | MLUPS |
|---|---|---|
| NumPy reference (fp64) | 1 CPU core | ~3 |
| Serial C++ (same source as CUDA, fp64) | 1 CPU core | ~19 |
| CUDA fp64, split 2-kernel (contract config) | Tesla V100 16GB | 2712 (87% roofline) |
| CUDA fp64, fused + maxrregcount=85 | Tesla V100 16GB | 3130 |
| CUDA fp32, fused (throughput config) | Tesla V100 16GB | **9254** (84% roofline) |

Both kernel variants (split and the single-pass push-fused kernel) stay
inside the bit-identity contract; the fp32 build is verified against
the fp64 reference by tolerance (max 4.6e-5 over the suite). The full
story — exact byte-model validation (290 B/cell measured to 0.03%),
the Nsight diagnosis of why fp64 fusion underdelivers (occupancy +
store sector splits), the tested register-cap fix, and a 125–250 W
power-limit study with energy-per-update curves — is in
[docs/performance.md](docs/performance.md).

## Reproducing the results

All scripts are meant to be run from `src/`; run outputs land in
`runs/` at the repository root (gitignored).

```bash
# 1. environment
python3.11 -m venv ~/lbm-cfd && ~/lbm-cfd/bin/pip install numpy matplotlib imageio-ffmpeg
cd src

# 2. reference solver self-test (CPU, ~15 s)
python lbm_ref.py

# 3. Ghia cavity suite (CPU, ~1 h for Re 1000 at 256^2)
python cavity.py

# 4. CUDA build and bit-identity check
make                             # sm_60 + sm_70, CUDA 12.4
python compare_vs_ref.py --bin ./lbm_solver

# 5. cylinder production run + Strouhal + video
python prepare_cylinder.py
./lbm_solver ../runs/cylinder_re100      # ~48 s on a V100
python analyze_cylinder.py ../runs/cylinder_re100
python render_video.py ../runs/cylinder_re100 --gif
```

No GPU? `make lbm_solver_cpu` builds the serial binary that runs the
entire pipeline, including the quick cylinder case
(`prepare_cylinder.py --quick`, ~3 min).

## Repository layout

```
src/        solvers and scripts (lbm_ref.py, solver.cu, Makefile,
            cavity.py, compare_vs_ref.py, prepare_cylinder.py,
            analyze_cylinder.py, render_video.py)
docs/
  figures/  validation figures and the hero GIF
runs/       (gitignored) run directories, frames, binaries
```

## Roadmap

- [x] Scientific verification report: order-of-convergence studies with
      controlled error sources, St bias budget —
      [docs/verification.md](docs/verification.md)
- [x] GPU performance report: fused kernel, fp32 build, Nsight roofline
      closure, power-limit and energy study —
      [docs/performance.md](docs/performance.md) (P100 section pending)
- [ ] D3Q19 extension: 3D lid-driven cavity validation
- [ ] v1.0 release

## References

- Ghia U., Ghia K.N., Shin C.T. (1982), *High-Re solutions for
  incompressible flow using the Navier-Stokes equations and a multigrid
  method*, J. Comput. Phys. 48(3), 387-411
- Qian Y.H., d'Humieres D., Lallemand P. (1992), *Lattice BGK models for
  the Navier-Stokes equation*, EPL 17(6)
- Zou Q., He X. (1997), *On pressure and velocity boundary conditions for
  the lattice Boltzmann BGK model*, Phys. Fluids 9(6)
- Guo Z., Zheng C., Shi B. (2002), *Discrete lattice effects on the
  forcing term in the lattice Boltzmann method*, Phys. Rev. E 65
- Ladd A.J.C. (1994), *Numerical simulations of particulate suspensions
  via a discretized Boltzmann equation*, J. Fluid Mech. 271
- Fey U., Koenig M., Eckelmann H. (1998), *A new Strouhal-Reynolds-number
  relationship for the circular cylinder in the range 47 < Re < 2e5*,
  Phys. Fluids 10(7)

## License

MIT — see [LICENSE](LICENSE).
