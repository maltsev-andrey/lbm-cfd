# 07 · GPU performance report

Performance engineering of the lbm-cfd solver on the Tesla V100: kernel
variants under the bit-identity contract, fp32 builds, roofline
analysis quantitatively closed with Nsight Compute, and a power-limit
study with energy-per-update measurements. All numbers from
`bench.py` (warmup + median of 3 repeats, compute-only timing) on the
Tesla V100-PCIE-16GB, CUDA 12.4, driver 550, 2026-12-14/15.

## Headline results

| Build | Kernel | Best GLUPS | % of byte-model roofline |
|---|---|---|---|
| fp64 (-fmad=false, contract) | split (2 kernels) | 2.71 | 87% |
| fp64 (-fmad=false, contract) | fused (1 kernel) | 2.96 | 51% |
| fp64 + maxrregcount=85 | fused | **3.13** | 54% |
| fp32 | split | 5.12 | 83% |
| fp32 | fused | **9.25** | 84% |

Against the project's starting points: 9.25 GLUPS is ~3100x the NumPy
reference (3 MLUPS) and ~490x the serial C++ build (19 MLUPS) on one
CPU core.

![Grid-size sweep: all variants and precisions, Tesla V100, PL 250 W](figures/performance/perf_sweep.png)

*Grid-size sweep: all variants and precisions, Tesla V100, PL 250 W.*

## 1. Measurement methodology

- MLUPS timed inside the binary around the step loop only: device
  allocation, host-device transfers and all file I/O are excluded.
  Lesson learned the hard way: an earlier end-to-end figure of "962
  MLUPS" for this very code included ~30 s of video-frame writes to
  NFS and understated the kernels by 2.7x. Benchmarks must separate
  compute from I/O explicitly.
- Each measurement: one warmup run, then 3 timed runs, median
  reported; run-to-run spread is below 0.5% in all saturated cases.
- Case: periodic box, Taylor-Green initial state, no solid mask -
  pure collide+stream throughput. Fixed work budget of 2e10
  cell-updates per measurement.
- Power sampled via `nvidia-smi -lms 100` restricted to the compute
  plateau (samples >= 60% of the window maximum), so idle I/O phases
  do not dilute the mean. Energy per update J/Gcell = W / GLUPS.

## 2. Kernel variants and byte models

Both variants live inside the bit-identity contract (page 03): the
fused kernel is written in push form, where every destination slot
has exactly one writer, so it reproduces the split path bit-for-bit
(compare_vs_ref.py: 7/7 at 0.0 for both variants on the V100).

| Variant | Structure | Model, B/cell-update (fp64) |
|---|---|---|
| split | k_collide (in place) + k_stream_bb (pull + half-way BB) | 2 x (72R + 72W) + solid ~ 290 |
| fused | k_fused: collide in registers + push streaming + BB | 72R + 72W + solid ~ 154 |

fp32 halves the population traffic: 146 / 82 B.

## 3. Roofline closure with Nsight Compute

ncu on the 2048^2 case (per-kernel, --section SpeedOfLight /
MemoryWorkloadAnalysis / Occupancy):

| Kernel | DRAM util | Achieved GB/s | Occupancy (ach/theor) | Measured B/cell | Model B/cell |
|---|---|---|---|---|---|
| k_collide (fp64) | 88.5% | 791 | 22% / 25% | 289.9 (both split kernels together) | 290 |
| k_stream_bb (fp64) | 88.6% | 793 | 66% / 75% | - | - |
| k_fused (fp64) | 77.4% | 695 | 22% / 25% | 225 | 154 |
| k_fused (fp32) | 79.9% | 705 | 44% / 50% | 77 | 82 |

Three findings close the analysis:

1. **The split model is exact.** Measured traffic of the two split
   kernels together is 289.9 B/cell vs 290 modeled (0.03%), at 88%
   DRAM utilization - the split fp64 path is simply
   bandwidth-saturated, and the byte model is validated.
2. **Why fp64 fused missed its roofline** (+9% measured vs +88%
   modeled): two compounding effects. Register pressure caps
   occupancy at 25% theoretical (Block Limit Registers = 2), which
   drops DRAM utilization to 77%; and the misaligned 8-byte push
   stores split sectors, inflating real traffic to 225 B/cell (1.46x
   model). (77/88.5) x (154/225) explains the observed ratio almost
   exactly.
3. **Why fp32 fused achieves its roofline:** halved register
   footprint doubles occupancy to 44%, and 4-byte stores of
   neighboring warps coalesce in L2 so well that measured traffic
   (77 B/cell) lands below the model (82).

**Tested fix:** rebuilding the fp64 fused kernel with
`-maxrregcount=85` lifts theoretical occupancy to 37.5% at the price
of register spills - and wins: 2.95 -> 3.13 GLUPS (+6%). The
remaining gap to the 154 B roofline is structural (store sector
splits) and would need a layout change (e.g. AA-pattern or
shared-memory staging), noted as future work.

## 4. Power-limit study

Fused kernel, 2048^2, power limit swept 125-250 W
(`nvidia-smi -pl`), measured draw and energy per update:

| PL | fp64 GLUPS (% of max) | fp64 J/Gcell | fp32 GLUPS (% of max) | fp32 J/Gcell |
|---|---|---|---|---|
| 125 W | 2.58 (88%) | 48.4 | 6.28 (68%) | 20.2 |
| 150 W | 2.94 (99.8%) | 50.9 | 8.05 (87%) | **18.9** |
| 175 W | 2.95 (100%) | 58.9 | 9.08 (98%) | 19.4 |
| 200 W | 2.95 (100%) | 61.9 | 9.23 (99.7%) | 21.6 |
| 225 W | 2.95 (100%) | 62.7 | 9.25 (100%) | 24.2 |
| 250 W | 2.95 (100%) | 63.3 | 9.25 (100%) | 25.0 |

![Power-limit study: throughput and energy per update, fused kernel, 2048x2048](figures/performance/perf_power.png)

*Power-limit study: throughput and energy per update, fused kernel, 2048x2048.*

Conclusions:

- The card never draws its 250 W budget on this workload: saturation
  at ~187 W (fp64) and ~232 W (fp32).
- **fp64 knee at 150 W**: 99.8% of peak throughput at 20% less energy
  per update than at 250 W. The host's long-standing 150 W cap (set
  for noise and thermals) was, for fp64 LBM, measurably optimal.
- **fp32 knee at 200 W** (99.7% of peak); the energy optimum for both
  precisions sits at 150 W, where fp32 delivers 8.05 GLUPS at 18.9
  J/Gcell - the best energy efficiency measured in the project.
- Practical setting: 150 W "quiet mode" for fp64 work and long runs,
  200 W when fp32 throughput matters; the factory 250 W limit buys
  nothing here.

## 5. Precision trade-off

The fp32 build is verified against the fp64 reference by tolerance
(compare_vs_ref.py --tol): max state deviation 4.6e-5 after 1000
cavity steps, <= 3e-6 on the other six cases - orders below the
physical accuracy of the scheme at these resolutions. In exchange:
3.1x throughput and 2.6x energy efficiency over fp64 at saturation.
For production physics with the bit-identity guarantee, fp64 split
remains the reference configuration; fp32 fused is the throughput
configuration.

## 6. Pending

- Tesla P100 sweep (same harness, --bw 732): waiting for a window on
  the card, which currently serves the RAG stack; the section will be
  appended with the same tables.

## 7. Reproducibility

```
make gpu                              # lbm_solver + lbm_solver_fp32
python compare_vs_ref.py --bin ./lbm_solver --variant fused
python bench.py --bin ./lbm_solver      --variants split,fused --label v100-fp64 --bw 900 --power --gpu 1
python bench.py --bin ./lbm_solver_fp32 --variants split,fused --label v100-fp32 --bw 900 --power --gpu 1
# power sweep: loop `nvidia-smi -pl` over 125..250 with --sizes 2048
# profiling: ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy
```

Raw data committed with the repo: docs/data/bench_results.csv and the
three ncu logs (ncu_fp64_split.txt, ncu_fp64_fused.txt,
ncu_fp32_fused.txt); live runs accumulate in runs/bench/ (gitignored).

