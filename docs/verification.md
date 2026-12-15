# 06 · Scientific verification report

Verification of the lbm-cfd D2Q9 BGK solver: exact reproducibility,
analytic accuracy, observed order of convergence with controlled error
sources, and quantified bias of the cylinder benchmark. All production
numbers in this report come from one run of `verification.py all` on
the Tesla V100 (CUDA 12.4, driver 550, fp64, -fmad=false), 2026-12-14;
the suite is deterministic, so the run is repeatable bit-for-bit.

## Verdict summary

| Question | Study | Verdict |
|---|---|---|
| Is the GPU port exact? | bit-identity harness, 7 cases | max abs diff 0.0 (GPU = C++ = NumPy) |
| Is the bulk scheme 2nd order? | Taylor-Green, diffusive scaling | p = 2.01 / 2.00 / 2.00 |
| Are straight walls 2nd order? | Poiseuille, fixed tau | p = 2.02 / 2.00 / 2.00 |
| Why does the cavity show p ~ 1? | 3 series x 4 observables | geometric corner singularity of the benchmark, not the scheme |
| Is the cylinder St grid-converged? | D = 20/40/80 | 0.1703 / 0.1720 / 0.1725 (+-0.0002), p = 1.8 |
| Where does the +4.5% St offset come from? | Ma sensitivity + grid study | ~0.001 compressibility + ~0.006 lateral confinement (16D periodic) |
| Is mass conserved? | analytic suite | relative drift < 1e-12 over 20k steps |

## 1. Methodology

- **Exact reproduction as the baseline.** The CUDA binary is
  bit-identical to the NumPy reference (fp64, -fmad=false, fixed
  accumulation order), so every number below is independent of which
  implementation produced it. Verified on 7 cases covering every code
  path, including open boundaries and moving walls.
- **Observed order** from three-grid Richardson analysis,
  p = log2(|q1-q2| / |q2-q3|), on scalar observables refined by
  3-point parabolic interpolation where they are extrema.
- **Error-source control by scaling.** Each order study is run in
  acoustic scaling (velocity fixed, Ma and tau artifacts visible) and
  diffusive scaling (velocity ~ 1/N, tau fixed, Ma shrinking with
  resolution). Comparing the two separates the scheme's spatial order
  from compressibility and relaxation-time artifacts.
- **Strouhal numbers** from the mean period between linearly
  interpolated zero crossings of the wake probe signal (14-15 shedding
  periods per run, resolution ~0.001 in St), not from the FFT bin,
  whose resolution (~0.01) is insufficient for grid-convergence work.

## 2. Taylor-Green: bulk order and the Ma floor

Decaying vortex, no walls; nu_eff measured from the exponential decay
at a probe, against nominal nu = 0.1 (tau = 0.8).

| N | acoustic (u0 = 0.04) | diffusive (u0 ~ 1/N) |
|---|---|---|
| 32 | 1.043e-03 | 1.043e-03 |
| 64 | 1.695e-04 | 2.599e-04 |
| 128 | 5.503e-05 | 6.492e-05 |
| 256 | 1.166e-04 | 1.624e-05 |
| observed order | 2.62 / 1.62 / **-1.08** | 2.01 / **2.00 / 2.00** |

At fixed u0 the spatial error falls as 1/N^2 until the
O(Ma^2) compressibility error, constant across grids, takes over - the
error *rises* again at N = 256. Diffusive scaling removes the floor and
exposes clean second order.

![Taylor-Green effective-viscosity convergence: acoustic vs diffusive scaling](figures/verification/tg_order.png)

*Taylor-Green effective-viscosity convergence: acoustic vs diffusive scaling.*

## 3. Poiseuille: straight-wall order

Force-driven channel at fixed tau = 0.596, u_max ~ 1/N, error against
the analytic parabola with the no-slip plane at half-link:

| N | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| max rel error | 1.509e-02 | 3.729e-03 | 9.295e-04 | 2.322e-04 |

Observed order 2.02 / 2.00 / 2.00: the half-way bounce-back boundary is
second-order accurate on straight walls.

## 4. Lid-driven cavity: the benchmark's corner limit

Re = 100, N = 64/128/256, four scalar observables (centerline extrema
and the geometric-center velocity). Three series were run to eliminate
candidate causes one by one:

| Series | Controls for | p_obs (4 observables) |
|---|---|---|
| acoustic (u = 0.1, tau varies) | baseline | 0.97 - 1.08 |
| diffusive (u ~ 1/N, tau = 0.692 fixed) | tau-dependent wall offset, Ma | 0.99 - 1.15 |
| regularized lid 16x^2(1-x)^2 (diffusive) | lid-velocity discontinuity | 0.98 - 1.04 |

The first-order convergence survives fixing tau, shrinking Ma, and
smoothing the lid - and it also survived swapping the bounce-back
variant (full-way vs half-way agree to the 5th decimal in steady
state). Combined with sections 2 and 3 (bulk and straight walls both
cleanly 2nd order), the remaining cause is the geometry itself: the
cavity corners limit the regularity of the solution (Moffatt-type
corner behavior; second derivatives unbounded), and point observables
inherit ~first-order convergence. This is a property of the benchmark,
not of the solver.

Richardson-extrapolated values (diffusive series) for reference:
u_min = -0.2141, v_min = -0.2536, v_max = 0.1795, u_center = -0.2092.
Note these are true profile extrema (parabola-refined), not values
sampled at Ghia's fixed grid points, so they are not directly
comparable to Table I/II entries; the Ghia comparison of the solver
lives in the phase 2 suite (max deviation 0.9% of U_lid, all cases
PASS).

![Cavity Re=100: centerline profiles across grids vs Ghia points](figures/verification/cavity_convergence.png)

*Cavity Re=100: centerline profiles across grids vs Ghia points.*

## 5. Cylinder: St grid convergence and bias budget

Re = 100, domain 30D x 16D (periodic in y), Zou/He inlet, 150 D/U per
run, St from zero crossings over 14-15 shedding periods:

| D (cells) | grid | St | wake amplitude |
|---|---|---|---|
| 20 | 600 x 320 | 0.1703 +- 0.0002 | 51.7% U |
| 40 | 1200 x 640 | 0.1720 +- 0.0002 | 50.1% U |
| 80 | 2400 x 1280 | 0.1725 +- 0.0002 | 49.7% U |

Observed order 1.8 (indicative - the staircase geometry itself changes
between grids); Richardson limit ~0.173. Grid error at the production
resolution D = 40 is ~0.0005.

Mach sensitivity at D = 40: St(Ma = 0.087) = 0.1711,
St(Ma = 0.173) = 0.1720. Quadratic extrapolation to Ma = 0 gives
St ~ 0.1708.

Bias budget against the unbounded-flow reference St = 0.1648
(Fey-Koenig-Eckelmann 1998) at the production point (D = 40,
Ma = 0.173, St = 0.1720, offset +0.0072):

| Source | Contribution |
|---|---|
| finite grid (D = 40 vs D -> inf) | +0.0005 |
| compressibility (Ma = 0.173 vs 0) | +0.0012 |
| lateral confinement, 16D periodic domain | ~ +0.006 (remainder) |

The dominant term is the periodic lateral confinement - physically an
infinite row of cylinders rather than an isolated one - which is known
to raise St. The offset is therefore explained, stable across grids,
and documented rather than tuned away.

## 6. Conservation and exactness

- Mass: relative drift < 1e-12 over 20,000 steps in every closed-box
  test (bounce-back permutes populations; the Ladd term is
  mass-neutral by construction).
- Uniform equilibrium is a fixed point to machine zero.
- Couette reproduces the linear profile to 1e-12 (exact for half-way
  bounce-back).
- The analytic suite (Taylor-Green nu_eff 0.025%, Poiseuille 0.033%)
  is unchanged by the half-way upgrade.

## 7. Scheme note: full-way to half-way bounce-back

The first cavity results (p ~ 1) initially pointed at the full-way
bounce-back, which is formally first-order in time for boundary
reflections. Both solvers were upgraded to half-way bounce-back fused
into the streaming step (a population whose pull source is solid is
replaced by the node's own reflected post-collision population with
the Ladd term). Findings:

- steady-state results are unchanged to the 5th decimal - for steady
  flows the two variants differ only by a one-step reflection delay,
  so this was *not* the cause of the cavity order (section 4);
- the half-way variant is kept as the better scheme (time-accurate
  reflection, no dead state stored at solid nodes, one kernel fewer);
- the full regression suite (phase 1-4) was re-run and is green:
  bit-identity 7/7 at 0.0, Ghia PASS, St(D=16) = 0.1708 unchanged.

A performance correction surfaced during re-verification: the earlier
"962 MLUPS" production figure was end-to-end including ~30 s of frame
writes to NFS. Compute-only throughput of the current two-kernel fp64
build on the V100 is 2078 / 2526 / 2651 MLUPS at D = 20/40/80 (grid
saturation), i.e. ~87% of the card's theoretical memory bandwidth at
~290 B per cell-update. The dedicated performance report (next
milestone) starts from this baseline.

## 8. Reproducibility

- One command regenerates everything:
  `python verification.py all --bin ./lbm_solver`
  (CSV + figures in runs/verification/). Subcommands: tg, poiseuille,
  cavity, cylinder, ma.
- The solver is deterministic and bit-identical across NumPy, serial
  C++ (g++ -O2 -ffp-contract=off) and CUDA (nvcc -O3 -fmad=false), so
  results do not depend on the backend.
- Environment: Tesla V100 16GB (sm_70), CUDA 12.4, driver 550, RHEL
  9.5, Python 3.11, NumPy fp64 throughout.

## References

- Ghia, Ghia, Shin (1982), J. Comput. Phys. 48(3)
- Fey, Koenig, Eckelmann (1998), Phys. Fluids 10(7)
- Guo, Zheng, Shi (2002), Phys. Rev. E 65
- Zou, He (1997), Phys. Fluids 9(6)
- Ladd (1994), J. Fluid Mech. 271
- Moffatt (1964), J. Fluid Mech. 18 (corner eddies / regularity)
- Kruger et al. (2017), The Lattice Boltzmann Method, Springer
  (bounce-back variants, scalings)

